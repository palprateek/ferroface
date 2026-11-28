//! Session gates and lockouts — the rules that decide whether a scan may even
//! start. Every refusal here ends in a password prompt, never a lockout of
//! the machine.

use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::config::Config;
use crate::logind::{self, SessionInfo, SessionSource};
use crate::{Error, Result};

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// The three places a face may be offered. The lock screen is a convenience;
/// sudo and polkit approve privileged actions and get a stricter threshold.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lane {
    Lock,
    Sudo,
    Polkit,
}

impl Lane {
    pub fn of(service: &str) -> Self {
        match service {
            "sudo" => Self::Sudo,
            "polkit-1" => Self::Polkit,
            _ => Self::Lock,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Lock => "lock",
            Self::Sudo => "sudo",
            Self::Polkit => "polkit",
        }
    }
}

/// What the lane policy says about one match. `StepUp` is a password prompt,
/// never a denial: the PAM helper treats it exactly like a miss.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decision {
    Allow,
    StepUp,
    Refuse,
}

/// A scored match and how long ago it happened. A privileged lane refuses a
/// match that is older than `max_match_age`, so a cached score cannot approve
/// an action later in the same scan.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MatchEvidence {
    pub score: f32,
    pub age_ms: u64,
}

impl MatchEvidence {
    pub fn new(score: f32, age_ms: u64) -> Self {
        Self { score, age_ms }
    }
}

/// Evaluate the per-lane policy after the match streak is satisfied. The base
/// threshold is the convenience gate; `threshold_sudo` and `threshold_polkit`
/// are the privileged gates. A visible-light camera's higher base threshold
/// still applies on every lane.
pub fn evaluate(lane: Lane, cfg: &Config, is_ir: bool, evidence: MatchEvidence) -> Decision {
    if !evidence.score.is_finite() {
        return Decision::Refuse;
    }
    let base = if is_ir {
        cfg.threshold
    } else {
        cfg.threshold_rgb
    };
    if evidence.score < base {
        return Decision::Refuse;
    }
    if lane == Lane::Lock {
        return Decision::Allow;
    }
    if evidence.age_ms > u64::from(cfg.max_match_age_s) * 1000 {
        return Decision::Refuse;
    }
    let strong = evidence.score >= cfg.threshold_for(lane_service(lane), is_ir);
    match lane {
        Lane::Sudo => {
            if strong {
                Decision::Allow
            } else {
                Decision::StepUp
            }
        }
        // `polkit_step_up=on` is deliberately conservative: the PAM helper
        // cannot see the polkit action id, so every polkit prompt steps up
        // rather than guessing which actions are `auth_admin`.
        Lane::Polkit if cfg.polkit_step_up => Decision::StepUp,
        Lane::Polkit => {
            if strong {
                Decision::Allow
            } else {
                Decision::StepUp
            }
        }
        Lane::Lock => Decision::Allow,
    }
}

fn lane_service(lane: Lane) -> &'static str {
    match lane {
        Lane::Lock => "faceid-lock",
        Lane::Sudo => "sudo",
        Lane::Polkit => "polkit-1",
    }
}

/// A face belongs to the person sitting at the machine. Refuse remote
/// sessions, ssh ancestry, a closed lid, disabled services, and — when
/// `require_session` is on — a context with no active local logind seat.
pub fn session_gate(
    service: &str,
    cfg: &Config,
    uid: Option<u32>,
) -> std::result::Result<(), &'static str> {
    session_gate_with(service, cfg, uid, &logind::SystemSessions)
}

/// Same gate with an injectable logind, so the policy can be tested without
/// a seat. The order matters: cheap, unambiguous refusals come first, and a
/// missing seat is only consulted after the remote checks.
pub fn session_gate_with(
    service: &str,
    cfg: &Config,
    uid: Option<u32>,
    sessions: &dyn SessionSource,
) -> std::result::Result<(), &'static str> {
    if !cfg.enabled_for(service) {
        return Err("disabled");
    }
    if let Ok(rhost) = std::env::var("PAM_RHOST")
        && !rhost.is_empty()
    {
        return Err("remote");
    }
    if std::env::var("SSH_CONNECTION").is_ok() || std::env::var("SSH_TTY").is_ok() {
        return Err("remote");
    }
    if matches!(service, "sshd" | "remote" | "login") {
        return Err("remote");
    }
    for ancestor in ancestors() {
        let comm = ancestor.to_ascii_lowercase();
        if comm.starts_with("sshd")
            || comm.starts_with("mosh-server")
            || comm.starts_with("telnetd")
            || comm.starts_with("in.telnetd")
            || comm.starts_with("tailscaled")
        {
            return Err("remote");
        }
    }
    if lid_closed() {
        return Err("lid-closed");
    }
    seat_gate(service, cfg, uid, sessions)
}

/// The logind half of the gate, split out so it can be tested without the
/// process environment deciding whether the shell is remote.
fn seat_gate(
    service: &str,
    cfg: &Config,
    uid: Option<u32>,
    sessions: &dyn SessionSource,
) -> std::result::Result<(), &'static str> {
    if !cfg.require_session {
        return Ok(());
    }
    // At SDDM the user's session does not exist yet, so any active local
    // seat session is the proof of presence. Everywhere else the face must
    // belong to the account that owns an active local session.
    let target = if service == "sddm" {
        None
    } else {
        match uid {
            Some(uid) => Some(uid),
            // A uid we could not resolve must not turn into "any seat": this
            // is the gate that stops an unnamed account from borrowing an
            // active local session.
            None => return Err("no-local-session"),
        }
    };
    if sessions.active_local(target).is_none() {
        return Err("no-local-session");
    }
    Ok(())
}

fn ancestors() -> Vec<String> {
    let mut out = Vec::new();
    let mut pid = unsafe { libc::getppid() };
    for _ in 0..64 {
        if pid <= 1 {
            break;
        }
        let path = format!("/proc/{pid}/stat");
        let Ok(text) = std::fs::read_to_string(&path) else {
            break;
        };
        let Some(open) = text.find('(') else {
            break;
        };
        let Some(close) = text.rfind(')') else {
            break;
        };
        out.push(text[open + 1..close].to_string());
        let rest = &text[close + 1..];
        let mut fields = rest.split_whitespace();
        let _state = fields.next();
        pid = fields.next().and_then(|p| p.parse().ok()).unwrap_or(1);
    }
    out
}

/// Read the first lid switch exposed by the kernel. A laptop with its lid
/// shut cannot show a face to the camera.
pub fn lid_closed() -> bool {
    let Ok(entries) = std::fs::read_dir("/proc/acpi/button/lid") else {
        return false;
    };
    for entry in entries.flatten() {
        let state = std::fs::read_to_string(entry.path().join("state")).unwrap_or_default();
        if state.to_ascii_lowercase().contains("closed") {
            return true;
        }
    }
    false
}

fn default_is_ir() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct Lockout {
    pub failures: u32,
    pub until: u64,
    pub last_password_at: u64,
    /// Which lane produced the failures. Older files default to IR, which is
    /// the fixed-duration lockout and the safe reading for a display state.
    #[serde(default = "default_is_ir")]
    pub is_ir: bool,
}

fn lockout_path(user: &str) -> Result<PathBuf> {
    if !crate::store::valid_user(user) {
        return Err(Error::Policy("invalid user".into()));
    }
    Ok(crate::runtime_dir().join(format!("{user}.lockout.json")))
}

impl Lockout {
    pub fn load(user: &str) -> Self {
        let Ok(path) = lockout_path(user) else {
            return Self::default();
        };
        Self::load_at(&path)
    }

    pub fn save(&self, user: &str) -> Result<()> {
        self.save_at(&lockout_path(user)?)
    }

    fn load_at(path: &Path) -> Self {
        std::fs::read_to_string(path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default()
    }

    fn save_at(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let tmp = path.with_extension("new");
        std::fs::write(&tmp, serde_json::to_vec(self)?)?;
        std::fs::rename(tmp, path)?;
        Ok(())
    }

    /// Serialize a read-modify-write against concurrent scans for the same
    /// user. Without this, two brokers could both load `failures = 4`, each
    /// write 5, and one failure would disappear from the lockout.
    fn update_locked<F: FnOnce(&mut Self)>(path: &Path, update: F) -> Result<Self> {
        let _guard = Self::lock(path)?;
        let mut lockout = Self::load_at(path);
        update(&mut lockout);
        lockout.save_at(path)?;
        Ok(lockout)
    }

    fn lock(path: &Path) -> Result<std::fs::File> {
        let lock_path = path.with_extension("lock");
        if let Some(parent) = lock_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut options = std::fs::OpenOptions::new();
        options.create(true).write(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let file = options.open(&lock_path)?;
        let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX) };
        if rc != 0 {
            return Err(std::io::Error::last_os_error().into());
        }
        Ok(file)
    }

    /// Record a failure and save under the per-user lock.
    pub fn record_failure_locked(user: &str, cfg: &Config, is_ir: bool) -> Result<Self> {
        Self::update_locked(&lockout_path(user)?, |l| l.record_failure(cfg, is_ir))
    }

    /// Clear the lockout and save under the per-user lock.
    pub fn clear_locked(user: &str) -> Result<Self> {
        Self::update_locked(&lockout_path(user)?, |l| l.clear())
    }

    /// Webcam failures pause face auth until a password is used; IR failures
    /// pause for a fixed number of seconds (see config).
    pub fn active(&self, cfg: &Config, is_ir: bool) -> bool {
        if is_ir {
            self.failures >= cfg.max_failures && now() < self.until
        } else {
            self.failures >= 3 && self.last_password_at < self.until
        }
    }

    pub fn record_failure(&mut self, cfg: &Config, is_ir: bool) {
        self.failures = self.failures.saturating_add(1);
        self.is_ir = is_ir;
        if is_ir {
            if self.failures >= cfg.max_failures {
                self.until = now() + cfg.lockout_s;
            }
        } else {
            // A webcam lockout is cleared by a successful password, which the
            // lock screen records with `faceid reset`.
            self.until = now();
        }
    }

    /// Mode-agnostic display state for `status.json`: is face auth paused
    /// right now, and until when? The actual gate still uses `active()` with
    /// the live camera kind; this is only for the glyph and the doctor.
    pub fn paused(&self, cfg: &Config) -> bool {
        if self.failures == 0 {
            return false;
        }
        if self.is_ir {
            self.failures >= cfg.max_failures && now() < self.until
        } else {
            self.failures >= 3 && self.last_password_at < self.until
        }
    }

    pub fn clear(&mut self) {
        *self = Self {
            last_password_at: now(),
            ..Self::default()
        };
    }

    pub fn note_password(&mut self) {
        self.clear();
    }
}

/// Ask-first consent handed over by the polkit dialog. The QML plugin cannot
/// reach the PAM helper's socket, so it writes a short-lived file that the
/// root scanner picks up. The file lives under the scanner's own runtime dir,
/// not `/run/user/<uid>`: the polkit helper runs with `ProtectSystem=strict`,
/// which leaves `/run/user` inaccessible to the PAM child. The scanner creates
/// the file owned by the target user with mode 0644, so the dialog can write it
/// and no other unprivileged user can. A fresh answer is consumed on read so a
/// stale "face" answer can never approve a later request; the empty slot stays
/// for the dialog.
pub fn consent_path(uid: u32) -> PathBuf {
    crate::runtime_dir().join(format!("consent-{uid}"))
}

/// Create the per-user consent slot before asking the dialog. The *PAM helper*
/// calls this: it runs as root with the usual capabilities, so it can hand the
/// file to the user. The scanner service is sandboxed with an empty capability
/// bounding set, so a `chown` from there fails silently and would leave the
/// slot owned by root — the dialog (running as the user) then cannot answer it
/// at all and every polkit prompt dies in `timeout-choose`.
///
/// Mode 0644, owner = the user: the user's dialog writes it, the scanner reads
/// it, and no other unprivileged user can write it.
pub fn prepare_consent(user: &str) {
    let Some(uid) = uid_of(user) else { return };
    let path = consent_path(uid);
    if let Some(parent) = path.parent()
        && std::fs::create_dir_all(parent).is_err()
    {
        return;
    }
    // A slot already handed to this user is theirs: clear a stale answer if we
    // have the privileges to, but never replace it (replacing it as the
    // sandboxed scanner would make it root-owned and unwritable again).
    #[cfg(unix)]
    if let Ok(meta) = std::fs::metadata(&path) {
        use std::os::unix::fs::MetadataExt;
        if meta.uid() == uid {
            let _ = std::fs::OpenOptions::new()
                .write(true)
                .truncate(true)
                .open(&path);
            return;
        }
    }
    let _ = std::fs::remove_file(&path);
    let mut options = std::fs::OpenOptions::new();
    options.create(true).write(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o644);
    }
    let Ok(file) = options.open(&path) else {
        return;
    };
    drop(file);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644));
        let _ = std::os::unix::fs::chown(&path, Some(uid), None);
    }
}

/// Resolve a user through the system NSS database. Reading `/etc/passwd`
/// directly skipped LDAP/SSSD accounts, which made the broker's peer check
/// unable to name the target and therefore unable to refuse the request.
pub fn uid_of(user: &str) -> Option<u32> {
    let name = std::ffi::CString::new(user).ok()?;
    let mut size = 4096usize;
    loop {
        let mut pwd: libc::passwd = unsafe { std::mem::zeroed() };
        let mut buf = vec![0u8; size];
        let mut result: *mut libc::passwd = std::ptr::null_mut();
        let rc = unsafe {
            libc::getpwnam_r(
                name.as_ptr(),
                &mut pwd,
                buf.as_mut_ptr().cast(),
                size,
                &mut result,
            )
        };
        if rc == libc::ERANGE && size < 1 << 20 {
            size *= 2;
            continue;
        }
        if rc != 0 || result.is_null() {
            return None;
        }
        return Some(pwd.pw_uid);
    }
}

/// Resolve a peer uid back to the account whose lockout file it owns. The
/// request never names a user: the socket peer is the only identity that
/// matters. Uses NSS for the same reason as `uid_of`.
pub fn user_of_uid(uid: u32) -> Option<String> {
    let mut size = 4096usize;
    loop {
        let mut pwd: libc::passwd = unsafe { std::mem::zeroed() };
        let mut buf = vec![0u8; size];
        let mut result: *mut libc::passwd = std::ptr::null_mut();
        let rc =
            unsafe { libc::getpwuid_r(uid, &mut pwd, buf.as_mut_ptr().cast(), size, &mut result) };
        if rc == libc::ERANGE && size < 1 << 20 {
            size *= 2;
            continue;
        }
        if rc != 0 || result.is_null() || pwd.pw_name.is_null() {
            return None;
        }
        let name = unsafe { std::ffi::CStr::from_ptr(pwd.pw_name) }
            .to_str()
            .ok()?
            .to_string();
        return crate::store::valid_user(&name).then_some(name);
    }
}

/// Who may clear a lockout? Only the unprivileged peer that owns the
/// counter, and only from an active local seat when that requirement is on.
/// Root has no face lockout of its own, so a root `RESET` is refused rather
/// than guessed at.
pub fn reset_peer(
    peer: Option<u32>,
    require_session: bool,
    sessions: &dyn SessionSource,
) -> std::result::Result<u32, &'static str> {
    let uid = peer.ok_or("no-peer")?;
    if uid == 0 {
        return Err("root");
    }
    if require_session && sessions.active_local(Some(uid)).is_none() {
        return Err("no-local-session");
    }
    Ok(uid)
}

/// Record the dialog's answer. Returns false when the answer could not be
/// written — a silent failure here is what makes a prompt look dead, so the
/// caller reports it instead of pretending the face was asked for.
pub fn write_consent(_user: &str, choice: crate::protocol::Choice) -> bool {
    let uid = unsafe { libc::getuid() };
    if uid == 0 {
        return false;
    } // never let a root process forge a user's consent
    let path = consent_path(uid);
    let word = match choice {
        crate::protocol::Choice::Face => "face",
        crate::protocol::Choice::Password => "password",
    };
    let body = serde_json::json!({ "choice": word, "at": now() }).to_string();
    std::fs::write(&path, body).is_ok()
}

pub fn take_consent(user: &str) -> Option<crate::protocol::Choice> {
    if !crate::store::valid_user(user) {
        return None;
    }
    let path = consent_path(uid_of(user)?);
    let text = std::fs::read_to_string(&path).ok()?;
    // The scanner creates this slot empty before emitting STATUS choose. Do
    // not delete an empty or half-written slot: the dialog (running as the
    // user) may not be able to create it again under /run/faceid.
    if text.trim().is_empty() {
        return None;
    }
    let value: serde_json::Value = serde_json::from_str(&text).ok()?;
    let at = value.get("at")?.as_u64()?;
    if now().saturating_sub(at) > 5 {
        let _ = std::fs::remove_file(&path);
        return None; // stale
    }
    let choice = match value.get("choice")?.as_str()? {
        "face" => Some(crate::protocol::Choice::Face),
        "password" => Some(crate::protocol::Choice::Password),
        _ => None,
    };
    // Only consume a well-formed, fresh answer.
    if choice.is_some() {
        let _ = std::fs::remove_file(&path);
    }
    choice
}

/// The marker a user can drop to stop their own enrollment. It lives in the
/// user's runtime directory, so cancelling needs no privileged helper; the
/// scanner (root) reads and removes it between frames.
pub fn enroll_cancel_path(uid: u32) -> PathBuf {
    PathBuf::from(format!("/run/user/{uid}/faceid-enroll-cancel"))
}

pub fn enroll_cancelled(uid: u32) -> bool {
    enroll_cancel_path(uid).exists()
}

/// Append one attempt to the root-only audit log. This is deliberately a
/// line-oriented JSON append: `tail`/`jq` work, no rotation daemon is needed,
/// and a failed write can never change a verdict. It records *what was
/// decided* (service, user, mode, verdict, duration) — never a frame, a
/// template or a match score.
///
/// The file is created `0600` under the root-owned state directory. On a
/// failure (read-only filesystem, full disk, wrong owner) the scan proceeds
/// exactly as if auditing were disabled.
pub fn audit(service: &str, user: &str, mode: &str, verdict: &str, elapsed_ms: u128) {
    use std::io::Write;
    let path = crate::state_dir().join("audit.log");
    let Some(parent) = path.parent() else { return };
    let _ = std::fs::create_dir_all(parent);
    let mut options = std::fs::OpenOptions::new();
    options.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let Ok(mut file) = options.open(&path) else {
        return;
    };
    let line = serde_json::json!({
        "at": now(),
        "event": "auth",
        "service": service,
        "user": user,
        "mode": mode,
        "verdict": verdict,
        "ms": elapsed_ms.min(u128::from(u64::MAX)) as u64,
    });
    let _ = writeln!(file, "{line}");
}

/// A tiny, non-sensitive status file the QML plugin polls to animate the
/// glyph. It carries no embedding, no image and no user-identifying detail
/// beyond the service name, the session id and the seat — which is what the
/// doctor needs to explain a refused scan.
pub fn publish_status(service: &str, state: &str, score: f32) {
    publish_status_for(service, "", state, score, &Config::default());
}

/// The camera the current scan opened, for `status.json`. A process-global
/// rather than a parameter because `finish` is reached from a dozen places
/// that have no business knowing about cameras; the scanner handles exactly
/// one request per process, and the pipeline clears it before anything else.
static ACTIVE_CAMERA: std::sync::Mutex<Option<serde_json::Value>> = std::sync::Mutex::new(None);

pub fn set_active_camera(camera: Option<serde_json::Value>) {
    if let Ok(mut slot) = ACTIVE_CAMERA.lock() {
        *slot = camera;
    }
}

fn active_camera() -> Option<serde_json::Value> {
    ACTIVE_CAMERA.lock().ok().and_then(|slot| slot.clone())
}

pub fn publish_status_for(service: &str, user: &str, state: &str, score: f32, cfg: &Config) {
    let lockout = if user.is_empty() {
        Lockout::default()
    } else {
        Lockout::load(user)
    };
    let session = if user.is_empty() {
        None
    } else {
        logind::active_session(uid_of(user))
    };
    let body = serde_json::json!({
        "plugin": crate::PLUGIN_ID,
        "service": service,
        "state": state,
        "score": score,
        "lockedOut": lockout.paused(cfg),
        "lockedUntil": lockout.until,
        "policy": {
            "lane": Lane::of(service).name(),
            "thresholdSudo": cfg.threshold_sudo,
            "thresholdPolkit": cfg.threshold_polkit,
            "polkitStepUp": cfg.polkit_step_up,
            "maxMatchAge": cfg.max_match_age_s,
        },
        "session": session.as_ref().map(|s| s.id.clone()),
        "seat": session.as_ref().map(|s| s.seat.clone()),
        "camera": active_camera(),
        // The mode, not the per-frame outcome: "advisory" is allowed to
        // degrade to head pose, "strict" is not.
        "attention": if !cfg.attention { "off" }
                     else if cfg.attention_strict { "strict" } else { "advisory" },
        "at": now(),
    });
    write_status(&crate::status_path(), &body.to_string());
}

/// Write the status atomically with an explicit 0644 mode. The broker runs
/// with `UMask=0077`, so without the chmod the unprivileged shell could not
/// read the glyph state: a polkit dialog that fell back to the password kept
/// animating a scan that was already over. Nothing in the file is secret
/// (service, verdict, session id, camera, policy thresholds).
fn write_status(path: &Path, body: &str) {
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let tmp = path.with_extension("new");
    if std::fs::write(&tmp, body).is_ok() {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o644));
        let _ = std::fs::rename(tmp, path);
    }
}

/// The session/seat diagnostics shared by `status.json`, `faceid status` and
/// `faceid doctor`. `uid = None` means "any active local seat".
pub fn session_label(uid: Option<u32>) -> String {
    match logind::active_session(uid) {
        Some(SessionInfo { id, seat, .. }) => format!("{id} on {seat}"),
        None => "no active local session".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Seats(bool);
    impl SessionSource for Seats {
        fn active_local(&self, _uid: Option<u32>) -> Option<SessionInfo> {
            self.0.then(|| SessionInfo {
                id: "2".into(),
                seat: "seat0".into(),
                uid: 1000,
            })
        }
    }

    #[test]
    fn disabled_service_never_scans() {
        let cfg = Config {
            sudo: false,
            ..Config::default()
        };
        let seats = Seats(true);
        assert_eq!(
            session_gate_with("sudo", &cfg, Some(1000), &seats),
            Err("disabled")
        );
        // The environment may still mark this shell remote; either answer is
        // a fall-through, never an acceptance.
        let _ = session_gate_with("faceid-lock", &cfg, Some(1000), &seats);
    }

    #[test]
    fn a_missing_seat_falls_through_to_the_password() {
        let cfg = Config::default();
        assert_eq!(
            seat_gate("sudo", &cfg, Some(1000), &Seats(false)),
            Err("no-local-session")
        );
        // The escape hatch for unusual seats must not weaken the remote
        // checks above it.
        let mut relaxed = cfg.clone();
        relaxed.require_session = false;
        assert!(seat_gate("sudo", &relaxed, Some(1000), &Seats(false)).is_ok());
        // The login lane asks for any local seat, because the user's own
        // session does not exist until after authentication.
        struct AnySeat;
        impl SessionSource for AnySeat {
            fn active_local(&self, uid: Option<u32>) -> Option<SessionInfo> {
                assert_eq!(uid, None, "SDDM must not look for the user's session");
                Some(SessionInfo {
                    id: "1".into(),
                    seat: "seat0".into(),
                    uid: 0,
                })
            }
        }
        assert!(seat_gate("sddm", &cfg, Some(1000), &AnySeat).is_ok());
    }

    #[test]
    fn reset_belongs_to_the_socket_peer_not_a_named_user() {
        let seats = Seats(true);
        assert_eq!(reset_peer(Some(1000), true, &seats), Ok(1000));
        assert_eq!(
            reset_peer(Some(1000), true, &Seats(false)),
            Err("no-local-session")
        );
        assert_eq!(reset_peer(Some(0), false, &seats), Err("root"));
        assert_eq!(reset_peer(None, false, &seats), Err("no-peer"));
    }

    #[test]
    fn lane_policy_steps_up_but_never_grants() {
        let cfg = Config::default();
        let ev = |score: f32| MatchEvidence::new(score, 0);
        // Below the convenience gate: a miss on every lane.
        assert_eq!(evaluate(Lane::Lock, &cfg, true, ev(0.50)), Decision::Refuse);
        assert_eq!(evaluate(Lane::Sudo, &cfg, true, ev(0.50)), Decision::Refuse);
        // Above the lock threshold but below the sudo threshold: the lock
        // opens, sudo asks for the password.
        assert_eq!(evaluate(Lane::Lock, &cfg, true, ev(0.58)), Decision::Allow);
        assert_eq!(evaluate(Lane::Sudo, &cfg, true, ev(0.58)), Decision::StepUp);
        // A strong match clears sudo, but polkit has its own stricter gate.
        assert_eq!(evaluate(Lane::Sudo, &cfg, true, ev(0.70)), Decision::Allow);
        assert_eq!(
            evaluate(Lane::Polkit, &cfg, true, ev(0.70)),
            Decision::Allow
        );
        assert_eq!(
            evaluate(Lane::Polkit, &cfg, true, ev(0.63)),
            Decision::StepUp
        );
        // A stale match cannot approve a privileged action.
        let stale = MatchEvidence::new(0.99, (cfg.max_match_age_s as u64 + 1) * 1000);
        assert_eq!(evaluate(Lane::Sudo, &cfg, true, stale), Decision::Refuse);
        assert_eq!(evaluate(Lane::Polkit, &cfg, true, stale), Decision::Refuse);
        // A visible-light base threshold is never lowered by a lane value.
        let mut rgb = cfg.clone();
        rgb.threshold_rgb = 0.72;
        assert_eq!(
            evaluate(Lane::Sudo, &rgb, false, ev(0.70)),
            Decision::Refuse
        );
        assert_eq!(
            evaluate(Lane::Lock, &rgb, false, ev(0.70)),
            Decision::Refuse
        );
        // polkit_step_up refuses to approve on the face alone.
        let mut stepped = cfg.clone();
        stepped.polkit_step_up = true;
        assert_eq!(
            evaluate(Lane::Polkit, &stepped, true, ev(0.99)),
            Decision::StepUp
        );
        assert_eq!(
            evaluate(Lane::Sudo, &stepped, true, ev(0.99)),
            Decision::Allow
        );
        // NaN can never become an acceptance.
        assert_eq!(
            evaluate(Lane::Lock, &cfg, true, ev(f32::NAN)),
            Decision::Refuse
        );
    }

    #[test]
    fn lane_names_are_stable() {
        assert_eq!(Lane::of("faceid-lock").name(), "lock");
        assert_eq!(Lane::of("sudo").name(), "sudo");
        assert_eq!(Lane::of("polkit-1").name(), "polkit");
    }

    #[test]
    fn lockout_behaviour() {
        let cfg = Config::default();
        let mut l = Lockout::default();
        for _ in 0..cfg.max_failures {
            l.record_failure(&cfg, true);
        }
        assert!(l.active(&cfg, true));
        assert!(l.paused(&cfg));
        l.note_password();
        assert!(!l.active(&cfg, true));
        assert!(!l.paused(&cfg));

        let mut l = Lockout::default();
        for _ in 0..3 {
            l.record_failure(&cfg, false);
        }
        assert!(l.active(&cfg, false));
        assert!(l.paused(&cfg));
        l.note_password();
        assert!(!l.active(&cfg, false));
        assert!(!l.paused(&cfg));
    }

    #[test]
    fn unresolved_users_never_borrow_a_seat() {
        let cfg = Config::default();
        assert_eq!(
            seat_gate("sudo", &cfg, None, &Seats(true)),
            Err("no-local-session"),
        );
        // The login lane is different: SDDM must ask for any local seat
        // because the user's own session does not exist yet.
        assert!(seat_gate("sddm", &cfg, None, &Seats(true)).is_ok());
    }

    #[test]
    fn user_lookup_uses_the_system_database() {
        assert_eq!(uid_of("root"), Some(0));
        assert_eq!(user_of_uid(0).as_deref(), Some("root"));
        assert_eq!(uid_of("faceid-no-such-user-xyz"), None);
        assert_eq!(user_of_uid(u32::MAX), None);
    }

    fn nss_wrapper_library() -> Option<PathBuf> {
        if let Some(path) = std::env::var_os("NSS_WRAPPER_LIB") {
            let path = PathBuf::from(path);
            if path.is_file() {
                return Some(path);
            }
        }
        [
            "/usr/lib/libnss_wrapper.so",
            "/usr/lib64/libnss_wrapper.so",
            "/usr/lib/x86_64-linux-gnu/libnss_wrapper.so",
            "/usr/lib/aarch64-linux-gnu/libnss_wrapper.so",
        ]
        .into_iter()
        .map(PathBuf::from)
        .find(|path| path.is_file())
    }

    /// `/etc/passwd` is only one NSS source. Re-exec this test under
    /// nss_wrapper with a passwd that contains an account the host does not
    /// have, proving the lookup really goes through NSS rather than a file.
    #[test]
    fn nss_wrapper_accounts_resolve_through_nss() {
        const USER: &str = "faceidnss";
        if std::env::var_os("FACEID_NSS_WRAPPER_CHILD").is_some() {
            assert_eq!(uid_of(USER), Some(4242));
            assert_eq!(user_of_uid(4242).as_deref(), Some(USER));
            if let Some(sentinel) = std::env::var_os("FACEID_NSS_WRAPPER_SENTINEL") {
                std::fs::write(sentinel, b"ok").unwrap();
            }
            return;
        }
        let Some(lib) = nss_wrapper_library() else {
            let required = std::env::var("FACEID_REQUIRE_NSS_WRAPPER").ok().as_deref() == Some("1");
            assert!(
                !required,
                "FACEID_REQUIRE_NSS_WRAPPER=1 but libnss_wrapper.so was not found",
            );
            eprintln!("skip: libnss_wrapper.so is not installed");
            return;
        };
        let dir = std::env::temp_dir().join(format!("faceid-nss-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let passwd = dir.join("passwd");
        let group = dir.join("group");
        std::fs::write(
            &passwd,
            format!("{USER}:x:4242:4242:NSS Test:/nonexistent:/usr/sbin/nologin\n"),
        )
        .unwrap();
        std::fs::write(&group, format!("{USER}:x:4242:\n")).unwrap();
        let sentinel = dir.join("resolved");
        // Capture the child's harness output: `docs.sh` counts `test result`
        // lines in `cargo test` stdout, and an inherited child result would be
        // counted as a second test.
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .arg("--exact")
            .arg("policy::tests::nss_wrapper_accounts_resolve_through_nss")
            .env("LD_PRELOAD", &lib)
            .env("NSS_WRAPPER_PASSWD", &passwd)
            .env("NSS_WRAPPER_GROUP", &group)
            .env("FACEID_NSS_WRAPPER_CHILD", "1")
            .env("FACEID_NSS_WRAPPER_SENTINEL", &sentinel)
            .output()
            .unwrap();
        let resolved = sentinel.exists();
        let _ = std::fs::remove_dir_all(&dir);
        assert!(
            output.status.success(),
            "nss_wrapper child failed: {}\n{}\n{}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
        assert!(resolved, "the NSS wrapper child did not reach the lookup");
    }

    #[test]
    fn lockout_lock_file_is_private() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("faceid-lock-mode-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("user.lockout.json");
        Lockout::update_locked(&path, |l| l.record_failure(&Config::default(), true)).unwrap();
        let lock = path.with_extension("lock");
        let mode = std::fs::metadata(&lock).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "lock file mode was {mode:o}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn corrupt_lockout_state_loads_as_default() {
        let dir =
            std::env::temp_dir().join(format!("faceid-lockout-corrupt-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("user.lockout.json");
        for body in ["", "{", "{\"failures\":", "[]", "null"] {
            std::fs::write(&path, body).unwrap();
            let lockout = Lockout::load_at(&path);
            assert_eq!(lockout.failures, 0, "corrupt body {body:?}");
            assert_eq!(lockout.until, 0, "corrupt body {body:?}");
            assert_eq!(lockout.last_password_at, 0, "corrupt body {body:?}");
            assert!(!lockout.is_ir, "corrupt body {body:?}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn concurrent_failure_updates_keep_every_count() {
        let dir = std::env::temp_dir().join(format!("faceid-lockout-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("user.lockout.json");
        let cfg = Config::default();
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    Lockout::update_locked(&path, |l| l.record_failure(&cfg, true)).unwrap();
                });
            }
        });
        assert_eq!(Lockout::load_at(&path).failures, 8);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn publish_status_is_best_effort_not_fatal() {
        use std::os::unix::fs::PermissionsExt;
        // Should never panic even when /run is not writable.
        publish_status("sudo", "scanning", 0.61);
        // The broker runs with UMask=0077; the unprivileged QML still has to
        // read the glyph state, so the writer sets 0644 explicitly.
        let dir = std::env::temp_dir().join(format!("faceid-status-mode-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("run/status.json");
        write_status(&path, r#"{"state":"unavailable camera-covered"}"#);
        let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o644, "status mode was {mode:o}");
        // A later publish replaces the file and keeps the mode.
        write_status(&path, r#"{"state":"ok"}"#);
        let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o644, "status mode after update was {mode:o}");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), r#"{"state":"ok"}"#);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn enrollment_cancel_marker_is_per_user() {
        assert!(enroll_cancel_path(1000).ends_with("run/user/1000/faceid-enroll-cancel"));
        assert_ne!(enroll_cancel_path(1000), enroll_cancel_path(1001));
    }

    #[cfg(feature = "test-hooks")]
    #[test]
    fn consent_slot_survives_empty_and_consumes_a_fresh_answer() {
        let root = std::env::temp_dir().join(format!("faceid-consent-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        unsafe {
            std::env::set_var("FACEID_STATE_DIR", &root);
        }
        let user = std::env::var("USER").unwrap();
        prepare_consent(&user);
        let path = consent_path(uid_of(&user).unwrap());
        assert!(path.exists());
        assert_eq!(take_consent(&user), None);
        assert!(path.exists(), "the empty slot must stay for the dialog");
        // A slot already owned by the user is cleared, not replaced: replacing
        // it (as the capability-less scanner would) hands it back to root and
        // the dialog can no longer answer.
        if unsafe { libc::getuid() } != 0 {
            assert!(write_consent(&user, crate::protocol::Choice::Face));
            prepare_consent(&user);
            assert_eq!(std::fs::read_to_string(&path).unwrap(), "");
            assert_eq!(take_consent(&user), None);
            assert!(path.exists());
        }
        std::fs::write(
            &path,
            serde_json::json!({"choice":"face","at":now()}).to_string(),
        )
        .unwrap();
        assert_eq!(take_consent(&user), Some(crate::protocol::Choice::Face));
        assert!(!path.exists());
        unsafe {
            std::env::remove_var("FACEID_STATE_DIR");
        }
        let _ = std::fs::remove_dir_all(&root);
    }
}
