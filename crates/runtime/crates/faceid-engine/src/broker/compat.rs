//! The public omaFace protocol. The private scanner keeps its own protocol;
//! only this broker can turn a scanner observation into an auth verdict.

use std::fs::{self, File, OpenOptions, Permissions};
use std::io::{self, Write};
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::os::unix::net::UnixDatagram;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use faceid_core::logind::{SessionSource, SystemSessions};
use faceid_core::protocol::Choice;
use faceid_core::runtime_dir;
use faceid_core::store::valid_user;

use super::*;

enum PublicRequest {
    Verify {
        user: String,
        service: String,
        mode: Mode,
    },
    UnknownService(String),
    Metadata(String),
    Choose(Choice),
    Reset,
}

fn request(line: &str) -> std::result::Result<PublicRequest, &'static str> {
    match line.split_ascii_whitespace().collect::<Vec<_>>().as_slice() {
        ["CHOOSE", "face"] => Ok(PublicRequest::Choose(Choice::Face)),
        ["CHOOSE", "password"] => Ok(PublicRequest::Choose(Choice::Password)),
        ["RESET"] => Ok(PublicRequest::Reset),
        ["META", user] if valid_user(user) => Ok(PublicRequest::Metadata((*user).into())),
        ["VERIFY", user, service] if valid_user(user) => match *service {
            "omaface-lock" | "sddm" | "sudo" | "polkit-1" | "omaface-test" => {
                Ok(PublicRequest::Verify {
                    user: (*user).into(),
                    service: (*service).into(),
                    mode: if *service == "omaface-test" {
                        Mode::Test
                    } else {
                        Mode::Verify
                    },
                })
            }
            _ => Ok(PublicRequest::UnknownService((*user).into())),
        },
        _ => Err("error bad-request"),
    }
}

pub(super) fn serve() -> Result<i32> {
    let line = wire::read_first_line(255, Duration::from_secs(3));
    let mut client = ClientChannel::new();
    let parsed = line
        .as_deref()
        .map_err(|_| "error bad-request")
        .and_then(request);
    let peer = wire::peer_uid();
    let started = Instant::now();
    let reply = match parsed {
        Err(reason) => reason,
        Ok(_) if peer.is_none() => "error no-peer",
        Ok(PublicRequest::UnknownService(user)) => verify_peer(peer, &user, false)
            .err()
            .unwrap_or("disabled unknown-service"),
        Ok(PublicRequest::Metadata(user)) => match verify_peer(peer, &user, false) {
            Ok(_) => {
                let data = crate::product_gallery::metadata(&user)?;
                client.emit_line(&format!("META {data}"))?;
                return Ok(0);
            }
            Err(reason) => reason,
        },
        Ok(PublicRequest::Verify {
            user,
            service,
            mode,
        }) => match verify_peer(peer, &user, privileged(&service)) {
            Ok(_) => {
                let cfg = match Config::load(config_path()) {
                    Ok(cfg) => cfg,
                    Err(error) => {
                        eprintln!("omaface-engine: {error}");
                        client.emit_line("RESULT error config")?;
                        return Ok(1);
                    }
                };
                client.diagnostic = mode == Mode::Test;
                run_scan(&cfg, mode, &user, &service, "default", &mut client, started)?;
                return Ok(i32::from(!client.success));
            }
            Err(reason) => reason,
        },
        Ok(PublicRequest::Choose(choice)) => match active_peer(peer, &SystemSessions) {
            Ok(uid) => match Prompt::answer(&runtime_dir(), uid, choice) {
                Ok(()) => "ok",
                Err(e)
                    if matches!(
                        e.kind(),
                        io::ErrorKind::NotFound | io::ErrorKind::ConnectionRefused
                    ) =>
                {
                    "declined no-prompt"
                }
                Err(_) => "error write",
            },
            Err(reason) => reason,
        },
        Ok(PublicRequest::Reset) => match active_peer(peer, &SystemSessions) {
            Ok(uid) => match policy::user_of_uid(uid) {
                Some(user) if Lockout::clear_locked(&user).is_ok() => {
                    policy::audit("reset", &user, "reset", "ok", started.elapsed().as_millis());
                    "ok"
                }
                Some(_) => "error write",
                None => "error unknown-user",
            },
            Err(reason) => reason,
        },
    };
    client.emit_line(&format!("RESULT {reply}"))?;
    Ok(i32::from(!client.success))
}

fn privileged(service: &str) -> bool {
    matches!(service, "sudo" | "polkit-1" | "sddm")
}

fn verify_peer(
    peer: Option<u32>,
    user: &str,
    root_only: bool,
) -> std::result::Result<u32, &'static str> {
    let peer = peer.ok_or("error no-peer")?;
    let uid = wire::uid_of(user).ok_or("error unknown-user")?;
    if peer == 0 || (!root_only && peer == uid) {
        Ok(uid)
    } else {
        Err("denied peer")
    }
}

fn active_peer(
    peer: Option<u32>,
    sessions: &dyn SessionSource,
) -> std::result::Result<u32, &'static str> {
    let uid = peer.ok_or("error no-peer")?;
    if uid == 0 || sessions.active_local(Some(uid)).is_none() {
        return Err("denied no-local-session");
    }
    Ok(uid)
}

/// Broker-only Unix datagram endpoint. It lives for one polkit attempt to
/// relay password cancellation even after capture starts. A lock covers
/// bind, use and unlink; acquiring it also
/// lets a new broker recover an inode left by a killed predecessor.
struct Prompt {
    socket: UnixDatagram,
    path: PathBuf,
    _lock: File,
}

impl Prompt {
    fn open(dir: &Path, uid: u32) -> io::Result<Self> {
        let lock = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .mode(0o600)
            .open(dir.join(format!("prompt-{uid}.lock")))?;
        lock.try_lock().map_err(io::Error::from)?;
        let path = Self::path(dir, uid);
        match fs::remove_file(&path) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e),
        }
        let prompt = Self {
            socket: UnixDatagram::bind(&path)?,
            path,
            _lock: lock,
        };
        fs::set_permissions(&prompt.path, Permissions::from_mode(0o600))?;
        prompt.socket.set_nonblocking(true)?;
        Ok(prompt)
    }

    fn path(dir: &Path, uid: u32) -> PathBuf {
        dir.join(format!("choice-{uid}.sock"))
    }

    fn answer(dir: &Path, uid: u32, choice: Choice) -> io::Result<()> {
        let socket = UnixDatagram::unbound()?;
        socket.set_nonblocking(true)?;
        socket.send_to(
            if choice == Choice::Face { b"f" } else { b"p" },
            Self::path(dir, uid),
        )?;
        Ok(())
    }

    fn take(&self) -> io::Result<Option<Choice>> {
        let mut buf = [0; 2];
        let choice = match self.socket.recv(&mut buf) {
            Ok(1) if buf[0] == b'f' => Some(Choice::Face),
            Ok(1) if buf[0] == b'p' => Some(Choice::Password),
            Ok(_) => None,
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => None,
            Err(e) => return Err(e),
        };
        Ok(choice)
    }
}

impl Drop for Prompt {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

pub(super) struct Consent<'a> {
    service: &'a str,
    uid: Option<u32>,
    asked: bool,
    approved: bool,
    cancelled: bool,
    prompt: Option<Prompt>,
}

impl<'a> Consent<'a> {
    pub(super) fn new(service: &'a str, uid: Option<u32>) -> Self {
        Self {
            service,
            uid,
            asked: false,
            approved: false,
            cancelled: false,
            prompt: None,
        }
    }

    pub(super) fn attach(&mut self, dir: &Path) -> Result<()> {
        if self.service == "polkit-1" {
            let uid = self
                .uid
                .ok_or_else(|| Error::Policy("missing prompt uid".into()))?;
            self.prompt = Some(Prompt::open(dir, uid)?);
        }
        Ok(())
    }

    pub(super) fn observe(&mut self, status: &Status) -> Result<()> {
        if *status == Status::Choose && matches!(self.service, "sudo" | "polkit-1") {
            // Discard early face answers and keep a pending password choice.
            self.receive_cancellation()?;
            self.asked = true;
            self.approved = false;
        }
        Ok(())
    }

    pub(super) fn control(&mut self, line: &str, scanner: &mut ScannerSession) -> Result<()> {
        match (self.service, line) {
            (_, "CANCEL") | ("sudo", "CHOICE password") => self.cancelled = true,
            ("sudo", "CHOICE face") if self.asked && !self.approved => {
                self.accept(Choice::Face, scanner)?;
            }
            _ => {}
        }
        Ok(())
    }

    pub(super) fn receive(&mut self, scanner: &mut ScannerSession) -> Result<()> {
        let face = self.read_answers()?;
        if face && self.asked && !self.approved {
            self.accept(Choice::Face, scanner)?;
        }
        Ok(())
    }

    pub(super) fn receive_cancellation(&mut self) -> Result<()> {
        self.read_answers().map(|_| ())
    }

    fn read_answers(&mut self) -> Result<bool> {
        let mut face = false;
        if let Some(prompt) = &self.prompt {
            // Bound work per relay tick. On overflow cancel rather than
            // allowing a queue of face choices to hide a password choice.
            for _ in 0..32 {
                match prompt.take()? {
                    Some(Choice::Face) => face = true,
                    Some(Choice::Password) => {
                        self.cancelled = true;
                        return Ok(false);
                    }
                    None => return Ok(face),
                }
            }
            self.cancelled = true;
        }
        Ok(false)
    }

    fn accept(&mut self, choice: Choice, scanner: &mut ScannerSession) -> Result<()> {
        if self.cancelled {
            return Ok(());
        }
        if choice == Choice::Password {
            self.cancelled = true;
        } else {
            scanner.send(&Request::Choose(choice))?;
            self.approved = true;
        }
        Ok(())
    }

    pub(super) fn cancelled(&self) -> bool {
        self.cancelled
    }

    pub(super) fn check_outcome(&self, cfg: &Config, mut outcome: Outcome) -> Outcome {
        if self.cancelled
            || (outcome.verdict == Verdict::Ok
                && (self.asked || cfg.needs_confirmation(self.service, outcome.is_ir))
                && !self.approved)
        {
            outcome.verdict = Verdict::Cancelled;
        }
        outcome
    }
}

fn result(verdict: &Verdict) -> String {
    match verdict {
        Verdict::NoTemplate => "unavailable not-enrolled".into(),
        Verdict::ChooseTimeout => "timeout choose".into(),
        Verdict::Cancelled => "declined".into(),
        Verdict::Unavailable(reason) if reason == "not-enrolled no-face-seen" => {
            "unavailable not-enrolled no-face-seen".into()
        }
        Verdict::Unavailable(reason) if reason == "no-ir-camera" => "unavailable no-camera".into(),
        Verdict::Unavailable(reason) if reason == "models" => "error models".into(),
        Verdict::Unavailable(reason)
            if !reason.is_empty()
                && reason.len() <= 64
                && reason.bytes().all(|b| b.is_ascii_lowercase() || b == b'-') =>
        {
            format!("unavailable {reason}")
        }
        Verdict::Unavailable(_) => "unavailable scanner".into(),
        _ => wire::verdict_word(verdict),
    }
}

pub(super) fn status_for_verdict(verdict: &Verdict) -> String {
    match verdict {
        Verdict::ChooseTimeout | Verdict::Cancelled => "idle".into(),
        _ => result(verdict)
            .split_ascii_whitespace()
            .next()
            .unwrap_or("unavailable")
            .into(),
    }
}

impl ClientChannel {
    pub(super) fn emit_compat(&mut self, reply: &Reply) -> Result<()> {
        let status = match reply {
            Reply::Verdict(verdict) => {
                return self.emit_line(&format!("RESULT {}", result(verdict)));
            }
            Reply::Status(Status::TurnCentre) => "STATUS turn-back".into(),
            Reply::Status(Status::Liveness(_)) => "STATUS notlive".into(),
            Reply::Status(Status::Frame { seen, .. }) => match seen {
                0 => "STATUS noface".into(),
                1 => "STATUS face".into(),
                _ => "STATUS nomatch".into(),
            },
            Reply::Status(Status::DiagnosticScore {
                score,
                width,
                attention,
                live,
            }) if self.diagnostic => {
                return self.emit_line(&format!(
                    "SCORE {:.3} width {width} attention {attention} live {:.2}",
                    f64::from(*score) / 1000.0,
                    f64::from(*live) / 1000.0
                ));
            }
            Reply::Status(
                Status::Score(_)
                | Status::Pad(_)
                | Status::DiagnosticScore { .. }
                | Status::Enroll { .. }
                | Status::Hint(_)
                | Status::Preview { .. }
                | Status::EnrollArt { .. }
                | Status::CandidateEnroll { .. },
            ) => return Ok(()),
            Reply::Status(status) => status.wire(),
        };
        // Each ask opens a new consent round, even if the preceding status
        // happened to be another ask. Suppress duplicate frame states only.
        if self.last_status != status || status == "STATUS choose" {
            self.emit_line(&status)?;
            self.last_status = status;
        }
        Ok(())
    }
}

pub(super) fn publish_status(service: &str, state: &str) {
    let service = match service {
        "omaface-lock" => "lock",
        "sddm" => "login",
        "polkit-1" => "polkit",
        "omaface-test" => "test",
        "sudo" => "sudo",
        _ => return,
    };
    let dir = runtime_dir();
    let _ = publish_at(&dir, service, state);
}

fn publish_at(dir: &Path, service: &str, state: &str) -> io::Result<()> {
    static SEQ: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let seq = SEQ.get_or_init(|| now * 1000 + u64::from(std::process::id() % 1000));
    let body = serde_json::json!({ "service": service, "state": state, "seq": seq, "at": now });
    let mut file = tempfile::NamedTempFile::new_in(dir)?;
    file.as_file()
        .set_permissions(Permissions::from_mode(0o644))?;
    writeln!(file, "{body}")?;
    file.persist(dir.join("status"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use faceid_core::logind::SessionInfo;
    use std::io::Read;

    #[test]
    fn requests_keep_diagnostics_and_control_out_of_authentication() {
        assert!(matches!(
            request("VERIFY root omaface-test"),
            Ok(PublicRequest::Verify {
                mode: Mode::Test,
                ..
            })
        ));
        for service in ["omaface-lock", "sddm", "sudo", "polkit-1"] {
            assert!(matches!(
                request(&format!("VERIFY root {service}")),
                Ok(PublicRequest::Verify {
                    mode: Mode::Verify,
                    ..
                })
            ));
        }
        assert!(matches!(
            request("VERIFY root login"),
            Ok(PublicRequest::UnknownService(_))
        ));
        assert!(matches!(
            request("CHOOSE face"),
            Ok(PublicRequest::Choose(Choice::Face))
        ));
        assert!(matches!(request("RESET"), Ok(PublicRequest::Reset)));
        for line in [
            "CHOICE face",
            "TEST root",
            "STATUS",
            "RESET root",
            "VERIFY root",
            "VERIFY .. sudo",
        ] {
            assert!(request(line).is_err(), "{line}");
        }
    }

    struct OneSeat(u32);
    impl SessionSource for OneSeat {
        fn active_local(&self, uid: Option<u32>) -> Option<SessionInfo> {
            (uid == Some(self.0)).then(|| SessionInfo {
                id: "fixture".into(),
                seat: "seat0".into(),
                uid: self.0,
            })
        }
    }

    #[test]
    fn peer_and_seat_decisions_use_kernel_identity() {
        assert_eq!(verify_peer(None, "root", false), Err("error no-peer"));
        assert_eq!(
            verify_peer(Some(0), "omaface-no-such-user-fixture", false),
            Err("error unknown-user")
        );
        assert_eq!(verify_peer(Some(1001), "root", false), Err("denied peer"));
        assert_eq!(verify_peer(Some(0), "root", true), Ok(0));
        let uid = 1001;
        let seat = OneSeat(uid);
        assert_eq!(active_peer(Some(uid), &seat), Ok(uid));
        assert_eq!(
            active_peer(Some(uid + 1), &seat),
            Err("denied no-local-session")
        );
        assert_eq!(active_peer(Some(0), &seat), Err("denied no-local-session"));
    }

    #[test]
    fn polkit_consent_exists_only_for_one_live_ask() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        let uid = 1001;
        let path = dir.path();
        assert_eq!(
            Prompt::answer(path, uid, Choice::Face).unwrap_err().kind(),
            io::ErrorKind::NotFound
        );
        // Recover a dead broker's socket without accepting an earlier answer.
        drop(UnixDatagram::bind(Prompt::path(path, uid))?);
        let slot = Prompt::open(path, uid)?;
        assert_eq!(slot.take()?, None);
        assert!(Prompt::open(path, uid).is_err());
        assert!(Prompt::answer(path, uid + 1, Choice::Face).is_err());
        assert_eq!(
            fs::metadata(Prompt::path(path, uid))?.permissions().mode() & 0o777,
            0o600
        );
        Prompt::answer(path, uid, Choice::Face)?;
        assert_eq!(slot.take()?, Some(Choice::Face));
        Prompt::answer(path, uid, Choice::Face)?;
        drop(slot);
        assert!(Prompt::answer(path, uid, Choice::Face).is_err());
        let slot = Prompt::open(path, uid)?;
        assert_eq!(slot.take()?, None, "a previous ask cannot supply consent");
        Prompt::answer(path, uid, Choice::Password)?;
        assert_eq!(slot.take()?, Some(Choice::Password));
        Ok(())
    }

    #[test]
    fn sudo_requires_a_face_choice_after_the_ask_even_with_confirm_off() -> Result<()> {
        let mut consent = Consent::new("sudo", Some(1001));
        let (broker, mut scanner) = UnixStream::pair()?;
        scanner.set_read_timeout(Some(FIRST_LINE_TIMEOUT))?;
        let mut session = ScannerSession::from_stream(broker);
        let cfg = Config {
            confirm: false,
            ..Config::default()
        };
        let outcome = Outcome::new(Verdict::Ok, 0.9, true);
        consent.control("CHOICE face", &mut session)?;
        assert_eq!(
            consent.check_outcome(&cfg, outcome.clone()).verdict,
            Verdict::Cancelled
        );
        consent.observe(&Status::Choose)?;
        assert_eq!(
            consent.check_outcome(&cfg, outcome.clone()).verdict,
            Verdict::Cancelled
        );
        consent.control("CHOICE face", &mut session)?;
        let mut message = [0; 12];
        scanner.read_exact(&mut message)?;
        assert_eq!(&message, b"CHOICE face\n");
        assert_eq!(
            consent.check_outcome(&cfg, outcome.clone()).verdict,
            Verdict::Ok
        );
        consent.control("CHOICE password", &mut session)?;
        assert_eq!(
            consent.check_outcome(&cfg, outcome).verdict,
            Verdict::Cancelled
        );
        Ok(())
    }

    #[test]
    fn polkit_rechecks_consent_and_never_takes_sudo_in_band_choice() -> Result<()> {
        let mut consent = Consent::new("polkit-1", Some(1001));
        let (broker, _scanner) = UnixStream::pair()?;
        let mut session = ScannerSession::from_stream(broker);
        consent.control("CHOICE face", &mut session)?;
        let cfg = Config {
            confirm: false,
            ..Config::default()
        };
        let ir = Outcome::new(Verdict::Ok, 0.9, true);
        let rgb = Outcome::new(Verdict::Ok, 0.9, false);
        assert_eq!(consent.check_outcome(&cfg, ir.clone()).verdict, Verdict::Ok);
        assert_eq!(consent.check_outcome(&cfg, rgb).verdict, Verdict::Cancelled);
        assert_eq!(
            consent.check_outcome(&Config::default(), ir).verdict,
            Verdict::Cancelled
        );
        Ok(())
    }

    #[test]
    fn polkit_password_choice_cancels_even_after_face_was_accepted() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let uid = 1001;
        let mut consent = Consent::new("polkit-1", Some(uid));
        consent.attach(dir.path())?;
        let (broker, mut scanner) = UnixStream::pair()?;
        scanner.set_read_timeout(Some(FIRST_LINE_TIMEOUT))?;
        let mut session = ScannerSession::from_stream(broker);
        let choice = |c| Prompt::answer(dir.path(), uid, c);
        let cfg = Config::default();
        let outcome = Outcome::new(Verdict::Ok, 0.9, true);
        choice(Choice::Face)?;
        consent.observe(&Status::Choose)?;
        consent.receive(&mut session)?;
        assert_eq!(
            consent.check_outcome(&cfg, outcome.clone()).verdict,
            Verdict::Cancelled
        );
        choice(Choice::Face)?;
        consent.receive(&mut session)?;
        let mut message = [0; 12];
        scanner.read_exact(&mut message)?;
        assert_eq!(&message, b"CHOICE face\n");
        assert_eq!(
            consent.check_outcome(&cfg, outcome.clone()).verdict,
            Verdict::Ok
        );
        choice(Choice::Password)?;
        consent.receive_cancellation()?;
        assert_eq!(
            consent.check_outcome(&cfg, outcome).verdict,
            Verdict::Cancelled
        );
        Ok(())
    }

    #[test]
    fn replies_cannot_include_extra_result_lines() {
        assert_eq!(
            result(&Verdict::Unavailable("scanner\nRESULT ok".into())),
            "unavailable scanner"
        );
        assert_eq!(result(&Verdict::NoTemplate), "unavailable not-enrolled");
        assert_eq!(result(&Verdict::ChooseTimeout), "timeout choose");
        assert_eq!(result(&Verdict::Cancelled), "declined");
    }

    #[test]
    fn desktop_state_contains_only_public_fields() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        let status = dir.path().join("status");
        publish_at(dir.path(), "polkit", "choose")?;
        let first: serde_json::Value = serde_json::from_slice(&fs::read(&status)?)?;
        publish_at(dir.path(), "polkit", "scanning")?;
        let next: serde_json::Value = serde_json::from_slice(&fs::read(&status)?)?;
        assert_eq!(next.as_object().unwrap().len(), 4);
        assert_eq!(next["service"], "polkit");
        assert_eq!(next["state"], "scanning");
        assert_eq!(next["seq"], first["seq"]);
        assert_eq!(fs::metadata(status)?.permissions().mode() & 0o777, 0o644);
        Ok(())
    }
}
