//! Fixed-path root transaction. Only the marked Rust instructions are
//! removed on teardown; unrelated PAM edits and legacy data are never removed.

use std::fs::{self, File};
use std::io::{self, Write};
use std::os::unix::fs::{DirBuilderExt, FileTypeExt, MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use rustix::fs::{FlockOperation, fchown, flock};
use rustix::process::{Gid, Uid};
use serde::{Deserialize, Serialize};

use super::mutate::{LOGIN_DROP_IN, replace_key, theme_configuration};
use crate::public_cli::{CONFIG, engine, native_engine, on, prefix, status_user};

const STATE: &str = "/var/lib/omafaze";
const LEDGER: &str = "/var/lib/omafaze/rust-install";
const RECORD: &str = "/var/lib/omafaze/rust-install/state.json";
const RUST_GALLERY: &str = "/var/lib/omafaze/rust";
const PAM_LOCK: &str = "/etc/pam.d/omafaze-lock";
const VENDOR_POLKIT: &str = "/usr/lib/pam.d/polkit-1";
const SYSUSERS: &str = "/usr/lib/sysusers.d/omafaze.conf";
const TMPFILES: &str = "/usr/lib/tmpfiles.d/omafaze.conf";
const BEGIN: &str = "# BEGIN Omafaze v1\n";
const END: &str = "# END Omafaze v1\n";
const LOCK_MARK: &str = "# Managed by Omafaze v1\n";
const THEME_MARK: &str =
    "# Omafaze login theme (omafaze disable login reverts to Omarchy's theme)\n";
const UNITS: [&str; 2] = ["omafaze-scan.socket", "omafaze.socket"];
const SERVICES: [&str; 2] = ["omafaze@*.service", "omafaze-scan@*.service"];

#[derive(Clone, Debug, PartialEq, Eq)]
struct Snapshot {
    bytes: Vec<u8>,
    mode: u32,
    gid: u32,
}

impl Snapshot {
    fn new(bytes: impl Into<Vec<u8>>, mode: u32) -> Self {
        Self {
            bytes: bytes.into(),
            mode,
            gid: 0,
        }
    }

    fn text(&self) -> Result<&str, String> {
        std::str::from_utf8(&self.bytes).map_err(|_| "configuration is not UTF-8".into())
    }

    fn with_text(&self, text: String) -> Self {
        Self {
            bytes: text.into_bytes(),
            ..self.clone()
        }
    }
}

fn io_context(path: &Path, e: impl std::fmt::Display) -> String {
    format!("{}: {e}", path.display())
}

fn snapshot(path: &Path) -> Result<Option<Snapshot>, String> {
    let meta = match fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(io_context(path, e)),
    };
    if !meta.is_file() || meta.uid() != 0 || meta.mode() & 0o022 != 0 || meta.len() > 1024 * 1024 {
        return Err(io_context(path, "not a trusted regular file"));
    }
    let bytes = fs::read(path).map_err(|e| io_context(path, e))?;
    Ok(Some(Snapshot {
        bytes,
        mode: meta.mode() & 0o777,
        gid: meta.gid(),
    }))
}

fn require(path: &Path) -> Result<Snapshot, String> {
    snapshot(path)?.ok_or_else(|| io_context(path, "missing"))
}

fn safe_dir(path: &Path, mode: u32) -> Result<(), String> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.is_dir() && meta.uid() == 0 && meta.mode() & 0o022 == 0 => Ok(()),
        Ok(_) => Err(io_context(path, "not a trusted directory")),
        Err(e) if e.kind() == io::ErrorKind::NotFound => fs::DirBuilder::new()
            .mode(mode)
            .create(path)
            .and_then(|()| fs::set_permissions(path, fs::Permissions::from_mode(mode)))
            .map_err(|e| io_context(path, e)),
        Err(e) => Err(io_context(path, e)),
    }
}

fn existing_dir(path: &Path) -> Result<(), String> {
    let meta = fs::symlink_metadata(path).map_err(|e| io_context(path, e))?;
    if meta.is_dir() && meta.uid() == 0 && meta.mode() & 0o022 == 0 {
        Ok(())
    } else {
        Err(io_context(path, "not a trusted directory"))
    }
}

fn persist(path: &Path, value: Option<&Snapshot>) -> Result<(), String> {
    let Some(value) = value else {
        return match fs::remove_file(path) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(io_context(path, e)),
        };
    };
    let parent = path
        .parent()
        .ok_or_else(|| io_context(path, "invalid target"))?;
    existing_dir(parent)?;
    let mut tmp = tempfile::NamedTempFile::new_in(parent).map_err(|e| io_context(path, e))?;
    tmp.write_all(&value.bytes)
        .map_err(|e| io_context(path, e))?;
    fchown(
        tmp.as_file(),
        Some(Uid::ROOT),
        Some(Gid::from_raw(value.gid)),
    )
    .map_err(|e| io_context(path, e))?;
    tmp.as_file()
        .set_permissions(fs::Permissions::from_mode(value.mode))
        .map_err(|e| io_context(path, e))?;
    tmp.as_file().sync_all().map_err(|e| io_context(path, e))?;
    tmp.persist(path).map_err(|e| io_context(path, e))?;
    Ok(())
}

struct Change {
    path: PathBuf,
    before: Option<Snapshot>,
    after: Option<Snapshot>,
}

#[derive(Default)]
struct Transaction {
    planned: Vec<Change>,
    applied: usize,
}

impl Transaction {
    fn add(&mut self, path: impl Into<PathBuf>, before: Option<Snapshot>, after: Option<Snapshot>) {
        if before != after {
            self.planned.push(Change {
                path: path.into(),
                before,
                after,
            });
        }
    }

    fn apply(&mut self) -> Result<(), String> {
        self.apply_through(self.planned.len())
    }

    fn apply_through(&mut self, limit: usize) -> Result<(), String> {
        for change in &self.planned[self.applied..limit] {
            if snapshot(&change.path)? != change.before {
                return Err(io_context(
                    &change.path,
                    "changed during preflight; not overwritten",
                ));
            }
            persist(&change.path, change.after.as_ref())?;
            self.applied += 1;
        }
        Ok(())
    }

    fn rollback(&self) -> Vec<String> {
        self.planned[..self.applied]
            .iter()
            .rev()
            .filter_map(|c| {
                let result = if snapshot(&c.path).is_ok_and(|now| now == c.after) {
                    persist(&c.path, c.before.as_ref())
                } else {
                    Err(io_context(
                        &c.path,
                        "changed after publication; kept rather than overwritten",
                    ))
                };
                result.err()
            })
            .collect()
    }
}

#[derive(Default, Deserialize, Serialize)]
struct State {
    active: bool,
    config_owned: bool,
    polkit_created: bool,
}

fn read_state() -> Result<(Option<Snapshot>, State), String> {
    let existing = snapshot(Path::new(RECORD))?;
    let state = match &existing {
        Some(file) => {
            serde_json::from_slice(&file.bytes).map_err(|e| io_context(Path::new(RECORD), e))?
        }
        None => State::default(),
    };
    Ok((existing, state))
}

fn record(tx: &mut Transaction, before: Option<Snapshot>, state: &State) -> Result<(), String> {
    let after = serde_json::to_vec(state).map_err(|e| e.to_string())?;
    tx.add(RECORD, before, Some(Snapshot::new(after, 0o600)));
    Ok(())
}

#[derive(Clone, Copy)]
enum Lane {
    Sudo,
    Polkit,
    Sddm,
}

impl Lane {
    fn file(self) -> &'static str {
        match self {
            Self::Sudo => "/etc/pam.d/sudo",
            Self::Polkit => "/etc/pam.d/polkit-1",
            Self::Sddm => "/etc/pam.d/sddm",
        }
    }

    fn asset(self) -> &'static str {
        match self {
            Self::Sudo => "sudo.auth",
            Self::Polkit => "polkit-1.auth",
            Self::Sddm => "sddm.auth",
        }
    }

    fn is_anchor(self, line: &str) -> bool {
        let mut words = line
            .split_ascii_whitespace()
            .take_while(|w| !w.starts_with('#'));
        matches!(
            (words.next(), words.next(), words.next(), self),
            (
                Some("auth"),
                Some("include" | "substack"),
                Some("system-auth"),
                Self::Sudo | Self::Polkit,
            ) | (
                Some("auth"),
                Some("required"),
                Some("pam_unix.so"),
                Self::Sudo | Self::Polkit
            ) | (
                Some("auth"),
                Some("include" | "substack"),
                Some("system-login"),
                Self::Sddm
            )
        )
    }

    fn rendered(self) -> Result<String, String> {
        rendered(self.asset())
    }
}

fn rendered(name: &str) -> Result<String, String> {
    let path = prefix().join("share/omafaze/pam").join(name);
    let bytes = require(&path)?;
    Ok(bytes
        .text()?
        .replace("@PREFIX@", &prefix().to_string_lossy()))
}

fn has_external_face(stack: &str) -> bool {
    stack.lines().any(|line| {
        line.split_ascii_whitespace()
            .take_while(|w| !w.starts_with('#'))
            .any(|w| matches!(w.rsplit('/').next(), Some("omafaze-pam" | "pam_omafaze.so")))
    })
}

fn strip(stack: &str, fragment: &str) -> Result<String, String> {
    if !stack.contains(BEGIN.trim_end()) && !stack.contains(END.trim_end()) {
        return if has_external_face(stack) {
            Err("existing Omafaze PAM instructions are unmanaged; remove them with the previous installation first".into())
        } else {
            Ok(stack.into())
        };
    }
    let block = format!("{BEGIN}{fragment}{END}");
    let Some((head, tail)) = stack.split_once(&block) else {
        return Err("managed PAM instructions changed; not overwritten".into());
    };
    let restored = format!("{head}{tail}");
    if (!head.is_empty() && !head.ends_with('\n'))
        || restored.contains(BEGIN.trim_end())
        || restored.contains(END.trim_end())
        || has_external_face(&restored)
    {
        return Err("multiple or unmanaged Omafaze PAM instructions; not overwritten".into());
    }
    Ok(restored)
}

fn populated(lane: Lane, text: &str, fragment: &str) -> Result<String, String> {
    let clean = strip(text, fragment)?;
    let mut anchors = clean
        .match_indices('\n')
        .map(|(n, _)| n + 1)
        .chain(std::iter::once(0))
        .filter(|&pos| lane.is_anchor(clean[pos..].lines().next().unwrap_or_default()));
    let Some(anchor) = anchors.next().filter(|_| anchors.next().is_none()) else {
        return Err(format!(
            "{} has a layout Omafaze does not recognize; nothing was changed",
            lane.file()
        ));
    };
    Ok(format!(
        "{}{BEGIN}{fragment}{END}{}",
        &clean[..anchor],
        &clean[anchor..]
    ))
}

fn draft(lane: Lane) -> Result<(Option<Snapshot>, Snapshot), String> {
    let path = Path::new(lane.file());
    let before = snapshot(path)?;
    let source = match &before {
        Some(content) => content.clone(),
        None if matches!(lane, Lane::Polkit) => require(Path::new(VENDOR_POLKIT))?,
        None => return Err(io_context(path, "missing")),
    };
    let after = populated(lane, source.text()?, &lane.rendered()?)?;
    Ok((before, source.with_text(after)))
}

pub(super) fn sddm_in_use() -> bool {
    fs::canonicalize("/etc/systemd/system/display-manager.service")
        .is_ok_and(|p| p.file_name().is_some_and(|name| name == "sddm.service"))
}

pub(super) fn acceptable_login() -> Result<(), String> {
    draft(Lane::Sddm)?;
    require(Path::new("/usr/share/sddm/themes/omafaze/Main.qml"))?;
    Ok(())
}

pub(super) fn preflight_pam(login: bool) -> Result<(), String> {
    existing_dir(Path::new("/etc/pam.d"))?;
    for path in ["/etc/pam.d/sudo", "/etc/pam.d/polkit-1", "/etc/pam.d/sddm"] {
        if let Some(stack) = snapshot(Path::new(path))?
            && stack.text()?.lines().any(|line| {
                line.split_ascii_whitespace()
                    .take_while(|word| !word.starts_with('#'))
                    .any(|word| {
                        matches!(
                            word.rsplit('/').next(),
                            Some("omaface-pam" | "pam_omaface.so")
                        )
                    })
            })
        {
            return Err(format!(
                "{path} still uses omaFace. Run `omaface uninstall --keep-data` before setting up Omafaze."
            ));
        }
    }
    if Path::new("/etc/sddm.conf.d/20-omaface.conf").exists() {
        return Err(
            "omaFace still manages the SDDM theme. Run `omaface uninstall --keep-data` first."
                .into(),
        );
    }
    draft(Lane::Sudo)?;
    draft(Lane::Polkit)?;
    if login {
        acceptable_login()?;
    }
    lock_stack()?;
    Ok(())
}

pub(super) fn check_payload() -> Result<(), String> {
    for file in [
        prefix().join("lib/omafaze/omafaze-engine"),
        prefix().join("lib/omafaze/omafaze-pam"),
        prefix().join("lib/omafaze/pam_omafaze.so"),
        prefix().join("share/omafaze/config"),
        prefix().join("share/omafaze/hooks/post-update"),
        PathBuf::from("/usr/lib/security/pam_exec.so"),
        PathBuf::from(SYSUSERS),
        PathBuf::from(TMPFILES),
    ] {
        // Executables and libraries exceed the size cap used for config text.
        if !fs::symlink_metadata(&file)
            .is_ok_and(|m| m.is_file() && m.uid() == 0 && m.mode() & 0o022 == 0)
        {
            return Err(io_context(&file, "missing or not owned by the package"));
        }
    }
    for name in [
        "omafaze.socket",
        "omafaze@.service",
        "omafaze-scan.socket",
        "omafaze-scan@.service",
    ] {
        require(&Path::new("/usr/lib/systemd/system").join(name))?;
    }
    Ok(())
}

fn lock_stack() -> Result<(Option<Snapshot>, Snapshot), String> {
    let before = snapshot(Path::new(PAM_LOCK))?;
    let after = format!("{LOCK_MARK}{}", rendered("omafaze-lock")?);
    if before
        .as_ref()
        .is_some_and(|current| current.bytes != after.as_bytes())
    {
        return Err(format!(
            "{PAM_LOCK} is not the managed Rust stack; not overwritten"
        ));
    }
    Ok((before, Snapshot::new(after, 0o644)))
}

fn configure_command(tool: &str, args: &[&str]) -> bool {
    Command::new("/usr/bin/timeout")
        .args(["30", tool])
        .args(args)
        .env_clear()
        .env("PATH", "/usr/bin")
        .env("LC_ALL", "C")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|status| status.success())
}

fn ctl(args: &[&str]) -> bool {
    configure_command("/usr/bin/systemctl", args)
}

#[derive(Clone, Copy)]
struct UnitState {
    active: bool,
    enabled: bool,
}

fn unit_state(name: &str) -> UnitState {
    UnitState {
        active: ctl(&["is-active", "--quiet", name]),
        enabled: ctl(&["is-enabled", "--quiet", name]),
    }
}

fn restore_units(before: [UnitState; 2]) -> Vec<String> {
    let mut errors = Vec::new();
    for (name, old) in UNITS.into_iter().zip(before).rev() {
        let now = unit_state(name);
        if now.enabled != old.enabled
            && !ctl(&[if old.enabled { "enable" } else { "disable" }, name])
        {
            errors.push(format!("could not restore enable state of {name}"));
        }
        if now.active != old.active && !ctl(&[if old.active { "start" } else { "stop" }, name]) {
            errors.push(format!("could not restore activity of {name}"));
        }
    }
    errors
}

fn failure(message: String, tx: &Transaction, prior_units: [UnitState; 2]) -> String {
    let mut errors = tx.rollback();
    errors.extend(restore_units(prior_units));
    if errors.is_empty() {
        message
    } else {
        format!("{message}; rollback incomplete: {}", errors.join("; "))
    }
}

fn socket_ready(path: &str, mode: u32) -> bool {
    fs::symlink_metadata(path)
        .is_ok_and(|s| s.file_type().is_socket() && s.mode() & 0o777 == mode && s.uid() == 0)
}

fn installed_invocation() -> Result<(), String> {
    if std::env::current_exe().is_ok_and(|path| path == prefix().join("bin/omafaze")) {
        Ok(())
    } else {
        Err("refusing system changes from a worktree; use the installed omafaze command".into())
    }
}

fn lock() -> Result<File, String> {
    safe_dir(Path::new(STATE), 0o755)?;
    safe_dir(Path::new(LEDGER), 0o700)?;
    let lock = File::open(LEDGER).map_err(|e| io_context(Path::new(LEDGER), e))?;
    flock(&lock, FlockOperation::NonBlockingLockExclusive)
        .map_err(|e| format!("another setup or uninstall may be running: {e}"))?;
    Ok(lock)
}

fn backups(tx: &Transaction) -> Result<(), String> {
    let dir = Path::new(LEDGER).join("backups");
    safe_dir(&dir, 0o700)?;
    for c in &tx.planned {
        if c.path.parent() == Some(Path::new("/etc/pam.d"))
            && let (Some(old), Some(name)) = (&c.before, c.path.file_name())
        {
            let backup = dir.join(name);
            if snapshot(&backup)?.is_none() {
                persist(&backup, Some(&Snapshot::new(old.bytes.clone(), 0o600)))?;
            }
        }
    }
    Ok(())
}

fn draft_setup(login: bool, webcam: bool) -> Result<(Transaction, String), String> {
    let mut tx = Transaction::default();
    let config = snapshot(Path::new(CONFIG))?;
    let default = require(&prefix().join("share/omafaze/config"))?;
    let base = config.as_ref().unwrap_or(&default);
    let mut settings = base.text()?.to_owned();
    if !login {
        settings = replace_key(&settings, "login", "off");
    }
    if webcam && !on(&settings, "rgb_fallback") {
        settings = replace_key(&settings, "rgb_fallback", "on");
    }
    tx.add(
        CONFIG,
        config.clone(),
        Some(base.with_text(settings.clone())),
    );
    for lane in [Lane::Sudo, Lane::Polkit] {
        let (before, after) = draft(lane)?;
        tx.add(lane.file(), before, Some(after));
    }
    let (before, after) = lock_stack()?;
    tx.add(PAM_LOCK, before, Some(after));
    if login {
        let (before, after) = draft(Lane::Sddm)?;
        tx.add(Lane::Sddm.file(), before, Some(after));
    } else if let Some(before) = snapshot(Path::new(Lane::Sddm.file()))?
        && before.text()?.contains(BEGIN)
    {
        let after = before.with_text(strip(before.text()?, &Lane::Sddm.rendered()?)?);
        tx.add(Lane::Sddm.file(), Some(before), Some(after));
        if let Some(before) = owned_theme()? {
            tx.add(LOGIN_DROP_IN, Some(before), None);
        }
    }
    Ok((tx, settings))
}

pub(super) fn preview_setup(login: bool, webcam: bool) -> Result<(), String> {
    let (tx, settings) = draft_setup(login, webcam)?;
    if tx.planned.is_empty() {
        println!("  PAM and config already match the proposed file changes.");
    }
    for change in &tx.planned {
        let action = match (&change.before, &change.after) {
            (None, _) => "Create",
            (_, None) => "Remove",
            _ => "Update",
        };
        println!("  {action} {}", change.path.display());
    }
    if !login {
        println!("  SDDM face login is unsupported on this layout; set login=off.");
    } else if on(&settings, "login") {
        println!("  Set {LOGIN_DROP_IN} only if the user already has a Rust enrollment.");
    } else {
        println!("  Leave the SDDM theme unchanged (face login is off).");
    }
    if webcam {
        println!("  Use rgb_fallback=on.");
    }
    println!("  Back up any existing PAM files that change under {LEDGER}/backups.");
    println!("  Record setup state in {RECORD}.");
    println!("  Prepare scanner account and runtime directories with sysusers and tmpfiles.");
    println!(
        "  Reload systemd and enable/start {} and {}.",
        UNITS[0], UNITS[1]
    );
    Ok(())
}

pub(super) fn setup(login: bool, webcam: bool) -> Result<(), String> {
    installed_invocation()?;
    check_payload()?;
    if !native_engine(&engine()) {
        return Err("setup requires the Rust Omafaze package".into());
    }
    if login && !sddm_in_use() {
        return Err("SDDM is not the active display manager".into());
    }
    preflight_pam(login)?;
    let _lock = lock()?;
    let (before_state, mut state) = read_state()?;
    let config_dir = Path::new("/etc/omafaze");
    safe_dir(config_dir, 0o755)?;
    // Repair installs created under a restrictive sudo umask. The scanner
    // and desktop clients need to traverse this directory to read config.
    fs::set_permissions(config_dir, fs::Permissions::from_mode(0o755))
        .map_err(|e| io_context(config_dir, e))?;
    let (mut tx, settings) = draft_setup(login, webcam)?;
    for change in tx.planned.iter().filter(|change| change.before.is_none()) {
        state.config_owned |= change.path == Path::new(CONFIG);
        state.polkit_created |= change.path == Path::new(Lane::Polkit.file());
    }
    if login
        && on(&settings, "login")
        && status_user()
            .ok()
            .is_some_and(|user| !crate::public_cli::appearances(&engine(), &user).is_empty())
        && let Some(content) = theme_configuration()?
    {
        safe_dir(Path::new("/etc/sddm.conf.d"), 0o755)?;
        let before = owned_theme()?;
        tx.add(LOGIN_DROP_IN, before, Some(Snapshot::new(content, 0o644)));
    }
    state.active = true;
    let pre_state = tx.planned.len();
    record(&mut tx, before_state, &state)?;
    let publish_marker = if tx.planned.len() > pre_state {
        tx.planned.rotate_right(1);
        1
    } else {
        0
    };
    backups(&tx)?;

    let before = UNITS.map(unit_state);
    let result = (|| {
        // Leave a recognizable cleanup marker even if the process is killed
        // between activation and publishing all PAM files.
        tx.apply_through(publish_marker)?;
        if !configure_command("/usr/bin/systemd-sysusers", &[SYSUSERS])
            || !configure_command("/usr/bin/systemd-tmpfiles", &["--create", TMPFILES])
            || !ctl(&["daemon-reload"])
        {
            return Err("could not prepare scanner services; PAM was not changed".into());
        }
        for unit in UNITS {
            if !ctl(&["enable", "--now", unit]) || !unit_state(unit).active {
                return Err(format!("could not start {unit}; PAM was not changed"));
            }
        }
        if !socket_ready("/run/omafaze.sock", 0o666)
            || !socket_ready("/run/omafaze-scan.sock", 0o600)
        {
            return Err("socket ownership or permissions do not match the package".into());
        }
        tx.apply()
    })();
    result.map_err(|error| failure(error, &tx, before))?;
    println!("  system setup complete");
    Ok(())
}

fn owned_theme() -> Result<Option<Snapshot>, String> {
    let before = snapshot(Path::new(LOGIN_DROP_IN))?;
    if before
        .as_ref()
        .is_some_and(|file| !file.bytes.starts_with(THEME_MARK.as_bytes()))
    {
        return Err(format!(
            "{LOGIN_DROP_IN} is not the managed Omafaze theme; not overwritten"
        ));
    }
    Ok(before)
}

pub(super) fn teardown(keep: bool) -> Result<(), String> {
    installed_invocation()?;
    match fs::symlink_metadata(LEDGER) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            println!("No Rust system setup to remove.");
            return Ok(());
        }
        Ok(_) => {}
        Err(e) => return Err(io_context(Path::new(LEDGER), e)),
    }
    let _lock = lock()?;
    let (before_state, mut state) = read_state()?;
    if before_state.is_none() {
        println!("No Rust system setup to remove.");
        return Ok(());
    }
    let mut tx = Transaction::default();
    if state.active {
        for lane in [Lane::Sudo, Lane::Polkit, Lane::Sddm] {
            let path = lane.file();
            let Some(before) = snapshot(Path::new(path))? else {
                continue;
            };
            let restored = strip(before.text()?, &lane.rendered()?)?;
            if before.text()?.contains(BEGIN) && !restored.lines().any(|line| lane.is_anchor(line))
            {
                return Err(format!(
                    "{path} has lost its password fallback; not overwritten"
                ));
            }
            let vendor = matches!(lane, Lane::Polkit)
                && state.polkit_created
                && snapshot(Path::new(VENDOR_POLKIT))?
                    .is_some_and(|v| v.bytes == restored.as_bytes());
            let after = (!vendor).then(|| before.with_text(restored));
            tx.add(path, Some(before), after);
        }
        if let (Some(before), _) = lock_stack()? {
            tx.add(PAM_LOCK, Some(before), None);
        }
        if let Some(before) = owned_theme()? {
            tx.add(LOGIN_DROP_IN, Some(before), None);
        }
        state.polkit_created = false;
    }
    if !keep && state.config_owned {
        tx.add(CONFIG, snapshot(Path::new(CONFIG))?, None);
        state.config_owned = false;
    }
    let was_active = state.active;
    state.active = false;
    let pre_state = tx.planned.len();
    record(&mut tx, before_state, &state)?;
    let before = UNITS.map(unit_state);
    let result = (|| {
        tx.apply_through(pre_state)?;
        if was_active {
            for unit in UNITS.into_iter().rev() {
                if !ctl(&["disable", "--now", unit])
                    || unit_state(unit).active
                    || unit_state(unit).enabled
                {
                    return Err(format!("could not stop {unit}"));
                }
            }
            // A socket stop prevents new starts. Also stop existing broker
            // and scanner instances before touching template data.
            if !ctl(&["stop", SERVICES[0], SERVICES[1]]) {
                return Err("could not stop the active Omafaze instances".into());
            }
        }
        tx.apply()
    })();
    result.map_err(|error| failure(error, &tx, before))?;
    if !keep {
        let path = Path::new(RUST_GALLERY);
        match fs::symlink_metadata(path) {
            Ok(_) => {
                existing_dir(path)?;
                fs::remove_dir_all(path).map_err(|e| io_context(path, e))?;
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(io_context(path, e)),
        }
        println!("Deleted the Rust gallery and any configuration created by Rust setup.");
    } else {
        println!("Kept the Rust gallery and /etc/omafaze/config.");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const FRAGMENT: &str = "auth sufficient /usr/lib/omafaze/pam_omafaze.so\n";

    #[test]
    fn pam_edit_is_idempotent_and_preserves_stock_bytes() {
        let stock = "# comment\r\nauth sufficient pam_fprintd.so\r\n\
                     auth\tinclude\tsystem-auth   # password\r\n";
        let installed = populated(Lane::Sudo, stock, FRAGMENT).unwrap();
        assert!(installed.contains(&format!("{FRAGMENT}{END}auth\tinclude")));
        assert_eq!(
            populated(Lane::Sudo, &installed, FRAGMENT).unwrap(),
            installed
        );
        assert_eq!(strip(&installed, FRAGMENT).unwrap(), stock);
    }

    #[test]
    fn refusing_ambiguous_or_unmanaged_pam_stacks() {
        for stack in [
            "auth include system-auth\nauth required pam_unix.so\n",
            "auth required pam_unknown.so\n",
            "auth sufficient pam_exec.so /usr/lib/omafaze/omafaze-pam\nauth include system-auth\n",
            "# BEGIN Omafaze v1\nauth required pam_unix.so\n",
        ] {
            assert!(populated(Lane::Sudo, stack, FRAGMENT).is_err(), "{stack}");
        }
    }
}
