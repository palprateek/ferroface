//! The root broker: one process per accepted client connection.
//!
//! It owns the socket, the template store, the lockout and the audit log. It
//! checks `SO_PEERCRED`, the seat gate and the lockout *before* a scan starts,
//! then hands the unprivileged scanner a read-only snapshot over a private
//! socket. The scanner is trusted to measure the match; the broker enforces
//! lane policy and owns state writes. Raw scanner `RESULT` lines aren't relayed.

use std::io::Write;
use std::os::fd::AsRawFd;
use std::os::unix::net::UnixStream;
use std::time::{Duration, Instant};

use faceid_core::config::{Config, StorageMode};
#[cfg(not(feature = "candidate-scanner"))]
use faceid_core::pipeline::Channel;
use faceid_core::pipeline::{AGING_MAX_DISTANCE, Mode, Outcome, ScanJob};
use faceid_core::policy::{self, Decision, Lane, Lockout, MatchEvidence};
use faceid_core::protocol::{Reply, Request, Status, Verdict};
use faceid_core::seal::SystemdCredsSealer;
use faceid_core::store::TemplateStore;
use faceid_core::{Error, Result, config_path, scan_socket_path};

#[cfg(not(feature = "candidate-scanner"))]
use crate::PrintChannel;
use crate::wire::{self, LineBuffer};

#[cfg(feature = "omaface-compat")]
mod compat;

/// The client request is tiny; the scanner's status lines are bounded too.
/// A process that never sends a newline is cut off rather than buffered.
const MAX_CLIENT_LINE: usize = 4096;
#[cfg(feature = "candidate-scanner")]
const MAX_SCANNER_LINE: usize = 256 * 1024;
#[cfg(not(feature = "candidate-scanner"))]
const MAX_SCANNER_LINE: usize = 64 * 1024;
/// The template snapshot can carry three appearances of three 128-float
/// vectors; a megabyte is far above that and still a hard bound. The
/// candidate path adds a separate gallery payload to the same job.
#[cfg(feature = "candidate-scanner")]
const MAX_JOB_LINE: usize = 2 * 1024 * 1024;
#[cfg(not(feature = "candidate-scanner"))]
const MAX_JOB_LINE: usize = 1024 * 1024;
/// The PAM helper gives up at 130 s; stop relaying before it does.
const RELAY_DEADLINE: Duration = Duration::from_secs(140);
/// A client that connects and says nothing must not pin one of the eight
/// broker slots until `RuntimeMaxSec`. The PAM helper and the panel send at
/// once; five seconds is far above their latency.
const FIRST_LINE_TIMEOUT: Duration = Duration::from_secs(5);
/// A candidate job is larger; a socket-activated scanner still reads it at
/// once, but do not cut a 2 MiB write short on a slow start.
#[cfg(feature = "candidate-scanner")]
const JOB_WRITE_TIMEOUT: Duration = Duration::from_secs(FIRST_LINE_TIMEOUT.as_secs() * 3);
#[cfg(not(feature = "candidate-scanner"))]
const JOB_WRITE_TIMEOUT: Duration = FIRST_LINE_TIMEOUT;

/// Lanes present in the candidate gallery the broker loaded. The broker
/// decodes the snapshot itself, so a scanner cannot claim a lane it lacks.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct CandidateEvidence {
    pub(crate) ir: bool,
    pub(crate) rgb: bool,
}

impl CandidateEvidence {
    fn has(self, is_ir: bool) -> bool {
        if is_ir { self.ir } else { self.rgb }
    }
}

pub fn serve() -> Result<i32> {
    #[cfg(feature = "omaface-compat")]
    return compat::serve();

    #[cfg(not(feature = "omaface-compat"))]
    serve_donor().map(|_| 0)
}

#[cfg(not(feature = "omaface-compat"))]
fn serve_donor() -> Result<()> {
    set_read_timeout(0, FIRST_LINE_TIMEOUT);
    let line = wire::read_line_blocking(MAX_CLIENT_LINE)?;
    let request = Request::parse(&line)?;
    let peer = wire::peer_uid();
    let cfg = Config::load(config_path())?;
    let started = Instant::now();
    let mut client = ClientChannel::new();

    match request {
        Request::Status => {
            client.emit(&Reply::Verdict(Verdict::Ok))?;
        }
        Request::Reset => reset(&cfg, peer, &mut client, started)?,
        Request::Verify { user, service } => {
            check_peer(peer, &user)?;
            run_scan(
                &cfg,
                Mode::Verify,
                &user,
                &service,
                "default",
                &mut client,
                started,
            )?;
        }
        Request::Test { user } => {
            check_peer(peer, &user)?;
            run_scan(
                &cfg,
                Mode::Test,
                &user,
                "test",
                "default",
                &mut client,
                started,
            )?;
        }
        // Enrollment is a root CLI operation, never a socket request.
        Request::Enroll { .. } | Request::Choose(_) | Request::Cancel => {
            client.emit(&Reply::Verdict(Verdict::Fail))?;
        }
    }
    Ok(())
}

/// Root may verify on anyone's behalf (sudo/polkit run pam_exec as root). A
/// user process (Quickshell's PamContext) may only verify itself.
#[cfg(any(test, not(feature = "omaface-compat")))]
fn check_peer(peer: Option<u32>, user: &str) -> Result<()> {
    let peer = peer.ok_or_else(|| Error::Policy("no peer credentials".into()))?;
    if peer == 0 {
        return Ok(());
    }
    match wire::uid_of(user) {
        Some(target) if target == peer => Ok(()),
        Some(_) => Err(Error::Policy("peer uid does not match PAM_USER".into())),
        // Fail closed: an account we cannot resolve is not proof that the
        // peer is that account. This used to skip the check entirely.
        None => Err(Error::Policy("unknown user".into())),
    }
}

#[cfg(not(feature = "omaface-compat"))]
fn reset(
    cfg: &Config,
    peer: Option<u32>,
    client: &mut ClientChannel,
    started: Instant,
) -> Result<()> {
    // The peer uid is the identity. Root has no lockout of its own, and a
    // request may not name somebody else.
    match policy::reset_peer(
        peer,
        cfg.require_session,
        &faceid_core::logind::SystemSessions,
    ) {
        Ok(target) => match policy::user_of_uid(target) {
            Some(user) => match Lockout::clear_locked(&user) {
                Ok(_) => {
                    policy::audit("reset", &user, "reset", "ok", started.elapsed().as_millis());
                    client.emit(&Reply::Verdict(Verdict::Ok))
                }
                Err(_) => client.emit(&Reply::Verdict(Verdict::Fail)),
            },
            None => client.emit(&Reply::Verdict(Verdict::Fail)),
        },
        Err(reason) => {
            policy::audit("reset", "", "reset", reason, started.elapsed().as_millis());
            client.emit(&Reply::Verdict(Verdict::Unavailable(reason.to_string())))
        }
    }
}

fn run_scan(
    cfg: &Config,
    mode: Mode,
    user: &str,
    service: &str,
    label: &str,
    client: &mut ClientChannel,
    started: Instant,
) -> Result<()> {
    #[cfg(feature = "omaface-compat")]
    if mode == Mode::Test && policy::lid_closed() {
        let verdict = Verdict::Unavailable("lid-closed".into());
        publish_verdict(service, user, &verdict, 0.0, cfg);
        return client.emit(&Reply::Verdict(verdict));
    }
    if mode == Mode::Verify
        && let Err(reason) = policy::session_gate(service, cfg, wire::uid_of(user))
    {
        let verdict = if reason == "disabled" {
            Verdict::Disabled
        } else {
            Verdict::Unavailable(reason.to_string())
        };
        publish_verdict(service, user, &verdict, 0.0, cfg);
        audit(service, user, mode, &verdict, started);
        return client.emit(&Reply::Verdict(verdict));
    }

    #[cfg(feature = "candidate-scanner")]
    let mut candidate_snapshot: Option<String> = None;
    #[cfg(feature = "candidate-scanner")]
    let mut candidate_evidence: Option<CandidateEvidence> = None;
    #[cfg(not(feature = "candidate-scanner"))]
    let candidate_snapshot: Option<String> = None;
    #[cfg(not(feature = "candidate-scanner"))]
    let candidate_evidence: Option<CandidateEvidence> = None;

    // A candidate build verifies against the candidate gallery only. Missing
    // means no-template; a broken or unreadable gallery falls back to the
    // password, never a denial.
    #[cfg(feature = "candidate-scanner")]
    if matches!(mode, Mode::Verify | Mode::Test) {
        match crate::candidate_gallery::load(cfg, user) {
            Ok(Some(gallery)) => {
                candidate_snapshot = Some(gallery.snapshot);
                candidate_evidence = Some(gallery.evidence);
            }
            Ok(None) => return client.emit(&Reply::Verdict(Verdict::NoTemplate)),
            Err(reason) => {
                let verdict = Verdict::Unavailable(reason.into());
                publish_verdict(service, user, &verdict, 0.0, cfg);
                audit(service, user, mode, &verdict, started);
                return client.emit(&Reply::Verdict(verdict));
            }
        }
    }
    let candidate_mode = candidate_snapshot.is_some();

    let store = if candidate_mode {
        // The candidate path never reads the product store.
        TemplateStore::default()
    } else {
        match TemplateStore::load(user) {
            Ok(s) => s,
            Err(Error::TemplateKey(_)) => {
                // The store exists but cannot be opened on this machine. That is
                // a password prompt, never a denial.
                let verdict = Verdict::Unavailable("template-key".into());
                publish_verdict(service, user, &verdict, 0.0, cfg);
                audit(service, user, mode, &verdict, started);
                return client.emit(&Reply::Verdict(verdict));
            }
            Err(e) => return Err(e),
        }
    };
    #[cfg(feature = "omaface-compat")]
    if mode == Mode::Verify && !candidate_mode && store.templates.is_empty() {
        return client.emit(&Reply::Verdict(Verdict::NoTemplate));
    }
    let lockout = Lockout::load(user);

    let job = ScanJob {
        mode,
        user: user.to_string(),
        service: service.to_string(),
        label: label.to_string(),
        templates: store.clone(),
        lockout: lockout.clone(),
        candidate_gallery: candidate_snapshot,
    };
    let mut session = match ScannerSession::start(&job) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("faceid: scanner unavailable: {e}");
            let verdict = Verdict::Unavailable("scanner".into());
            publish_verdict(service, user, &verdict, 0.0, cfg);
            audit(service, user, mode, &verdict, started);
            return client.emit(&Reply::Verdict(verdict));
        }
    };

    let mut last_score = 0.0f32;
    let mut scanning = false;
    let deadline = Instant::now() + RELAY_DEADLINE;
    #[cfg(feature = "omaface-compat")]
    let mut consent = {
        let mut c = compat::Consent::new(service, wire::uid_of(user));
        c.attach(&faceid_core::runtime_dir())?;
        c
    };

    while Instant::now() < deadline && session.outcome().is_none() {
        let mut fds = [
            libc::pollfd {
                fd: 0,
                events: libc::POLLIN,
                revents: 0,
            },
            libc::pollfd {
                fd: session.fd(),
                events: libc::POLLIN,
                revents: 0,
            },
        ];
        // SAFETY: `fds` is initialized and valid for the two entries passed.
        let rc = unsafe { libc::poll(fds.as_mut_ptr(), 2, 100) };
        if rc < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            break;
        }

        if fds[0].revents & (libc::POLLIN | libc::POLLHUP | libc::POLLERR) != 0 {
            let lines = client.read()?;
            if client.closed() {
                break;
            }
            for line in lines {
                #[cfg(feature = "omaface-compat")]
                consent.control(&line, &mut session)?;
                #[cfg(not(feature = "omaface-compat"))]
                match Request::parse(&line) {
                    Ok(Request::Choose(choice)) => {
                        let _ = session.send(&Request::Choose(choice));
                    }
                    Ok(Request::Cancel) => {
                        let _ = session.send(&Request::Cancel);
                    }
                    _ => {}
                }
            }
        }

        #[cfg(feature = "omaface-compat")]
        {
            consent.receive(&mut session)?;
            if consent.cancelled() {
                drop(session);
                let verdict = Verdict::Cancelled;
                publish_verdict(service, user, &verdict, 0.0, cfg);
                audit(service, user, mode, &verdict, started);
                return client.emit(&Reply::Verdict(verdict));
            }
        }

        if fds[1].revents & (libc::POLLIN | libc::POLLHUP | libc::POLLERR) != 0 {
            for status in session.read()? {
                #[cfg(feature = "omaface-compat")]
                consent.observe(&status)?;
                match &status {
                    Status::Score(v) => last_score = *v as f32 / 1000.0,
                    Status::Scanning if !scanning => {
                        scanning = true;
                        publish_state(service, user, "scanning", last_score, cfg);
                    }
                    Status::Policy { .. } => {
                        publish_state(service, user, "step-up", last_score, cfg)
                    }
                    // The scanner is waiting for another click, not ending the
                    // conversation: the dialog must show a covered camera
                    // instead of a dead password fallback.
                    Status::Covered => publish_state(service, user, "covered", last_score, cfg),
                    #[cfg(feature = "omaface-compat")]
                    Status::Choose => publish_state(service, user, "choose", last_score, cfg),
                    #[cfg(feature = "omaface-compat")]
                    Status::Attention => publish_state(service, user, "attention", last_score, cfg),
                    #[cfg(feature = "omaface-compat")]
                    Status::TurnLeft => publish_state(service, user, "turn-left", last_score, cfg),
                    #[cfg(feature = "omaface-compat")]
                    Status::TurnRight => {
                        publish_state(service, user, "turn-right", last_score, cfg)
                    }
                    #[cfg(feature = "omaface-compat")]
                    Status::TurnCentre => {
                        publish_state(service, user, "turn-back", last_score, cfg)
                    }
                    _ => {}
                }
                #[cfg(feature = "omaface-compat")]
                {
                    client.emit(&Reply::Status(status))?;
                }
                #[cfg(not(feature = "omaface-compat"))]
                {
                    let _ = client.emit(&Reply::Status(status));
                }
            }
        }
        if session.closed() {
            break;
        }
    }

    let Some(outcome) = session.outcome().cloned() else {
        #[cfg(feature = "omaface-compat")]
        if client.closed() {
            publish_state(service, user, "idle", 0.0, cfg);
        }
        if client.closed() {
            return Ok(());
        }
        let verdict = Verdict::Unavailable("scanner".into());
        publish_verdict(service, user, &verdict, 0.0, cfg);
        audit(service, user, mode, &verdict, started);
        return client.emit(&Reply::Verdict(verdict));
    };
    #[cfg(feature = "omaface-compat")]
    let outcome = {
        consent.receive_cancellation()?;
        consent.check_outcome(cfg, outcome)
    };
    apply(
        cfg,
        mode,
        user,
        service,
        label,
        store,
        lockout,
        candidate_evidence.as_ref(),
        outcome,
        client,
        started,
    )
}

/// The broker's own decision. The scanner's `Ok` is only a proposal: without
/// a finite match score it becomes a failure, and the lane policy is
/// re-evaluated here. The broker also re-checks the lockout and the template
/// lane from the camera kind the scanner reported, so a compromised scanner
/// cannot grant while a lane is paused or has no templates. It never upgrades
/// a `StepUp`.
fn authorize(
    cfg: &Config,
    mode: Mode,
    service: &str,
    store: &TemplateStore,
    lockout: &Lockout,
    candidate: Option<&CandidateEvidence>,
    outcome: &Outcome,
) -> Verdict {
    // Enrollment is a CLI operation. A scanner answering a verify request
    // with "enrolled" is either confused or compromised; it must never reach
    // the template writer.
    if outcome.verdict == Verdict::Enrolled && mode != Mode::Enroll {
        return Verdict::Fail;
    }
    if outcome.verdict != Verdict::Ok {
        return outcome.verdict.clone();
    }
    if mode == Mode::Verify {
        #[cfg(feature = "omaface-compat")]
        if !cfg.rgb_fallback && !outcome.is_ir {
            return Verdict::Unavailable("ir-required".into());
        }
        if lockout.active(cfg, outcome.is_ir) {
            return Verdict::LockedOut;
        }
        let has_lane = match candidate {
            Some(evidence) => evidence.has(outcome.is_ir),
            None => store.matching(outcome.is_ir).next().is_some(),
        };
        if !has_lane {
            return Verdict::NoTemplate;
        }
    }
    let Some(score) = outcome.matched.filter(|s| (0.0..=1.0).contains(s)) else {
        return Verdict::Fail;
    };
    let lane = if mode == Mode::Test {
        Lane::Lock
    } else {
        Lane::of(service)
    };
    match policy::evaluate(lane, cfg, outcome.is_ir, MatchEvidence::new(score, 0)) {
        Decision::Allow => Verdict::Ok,
        Decision::StepUp => Verdict::StepUp,
        Decision::Refuse => Verdict::Fail,
    }
}

#[allow(clippy::too_many_arguments)]
fn apply(
    cfg: &Config,
    mode: Mode,
    user: &str,
    service: &str,
    label: &str,
    mut store: TemplateStore,
    lockout: Lockout,
    candidate: Option<&CandidateEvidence>,
    outcome: Outcome,
    client: &mut ClientChannel,
    started: Instant,
) -> Result<()> {
    let mut verdict = authorize(cfg, mode, service, &store, &lockout, candidate, &outcome);

    match verdict.clone() {
        Verdict::Ok if mode == Mode::Verify => {
            let _ = Lockout::clear_locked(user);
            // A plaintext store loaded while sealed storage is configured is
            // rewritten now, after a real match.
            if !cfg!(feature = "omaface-compat")
                && store.needs_migration
                && cfg.template_storage != StorageMode::Plain
            {
                let _ = store.save_with(user, cfg.template_storage, &SystemdCredsSealer);
            }
            // Aging is off by default until the benchmark proves it; when on,
            // only a frame at least as good as the enrollment frame may move
            // a bounded centroid.
            if !cfg!(feature = "omaface-compat")
                && cfg.template_aging
                && let Some(age) = &outcome.age
                && store.age(
                    outcome.is_ir,
                    &age.embedding,
                    age.quality,
                    AGING_MAX_DISTANCE,
                )
            {
                let _ = store.save_with(user, cfg.template_storage, &SystemdCredsSealer);
            }
        }
        Verdict::Fail | Verdict::Timeout | Verdict::Attention
            if mode == Mode::Verify && outcome.identity_fail =>
        {
            let _ = Lockout::record_failure_locked(user, cfg, outcome.is_ir);
        }
        Verdict::Enrolled => {
            verdict = write_enrollment(cfg, user, label, &mut store, &outcome);
        }
        _ => {}
    }

    policy::set_active_camera(outcome.camera.clone());
    publish_verdict(service, user, &verdict, outcome.best, cfg);
    audit(service, user, mode, &verdict, started);
    client.emit(&Reply::Verdict(verdict))
}

/// Stage an enrollment the scanner selected. The broker re-checks the
/// appearance limit and owns the write; a failed save is reported, never
/// presented as a successful enrollment.
fn stage_enrollment(
    store: &mut TemplateStore,
    label: &str,
    outcome: &Outcome,
) -> std::result::Result<(), Verdict> {
    let Some(enrollment) = &outcome.enrollment else {
        return Err(Verdict::Unavailable("enrollment".into()));
    };
    if !store.can_add_group(outcome.is_ir, label) {
        return Err(Verdict::Unavailable("appearance-limit".into()));
    }
    store.remove_group(label);
    for t in &enrollment.templates {
        store.add_with_quality(&t.label, t.embedding.clone(), outcome.is_ir, t.quality);
    }
    if let Some(baseline) = &enrollment.attention {
        store.attention = Some(baseline.clone());
    }
    Ok(())
}

fn write_enrollment(
    cfg: &Config,
    user: &str,
    label: &str,
    store: &mut TemplateStore,
    outcome: &Outcome,
) -> Verdict {
    if let Err(verdict) = stage_enrollment(store, label, outcome) {
        return verdict;
    }
    match store.save_with(user, cfg.template_storage, &SystemdCredsSealer) {
        Ok(()) => Verdict::Enrolled,
        Err(e) => {
            eprintln!("faceid: {e}");
            Verdict::Unavailable("storage".into())
        }
    }
}

/// Bound a blocking read. `setsockopt` is ignored when fd 0 is not a socket;
/// the installed broker always receives the accepted socket as fd 0.
#[cfg(any(test, not(feature = "omaface-compat")))]
fn set_read_timeout(fd: i32, timeout: Duration) {
    let tv = libc::timeval {
        tv_sec: timeout.as_secs() as libc::time_t,
        tv_usec: timeout.subsec_micros() as libc::suseconds_t,
    };
    unsafe {
        libc::setsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_RCVTIMEO,
            &tv as *const libc::timeval as *const libc::c_void,
            std::mem::size_of::<libc::timeval>() as libc::socklen_t,
        );
    }
}

fn publish_state(service: &str, user: &str, state: &str, score: f32, cfg: &Config) {
    #[cfg(feature = "omaface-compat")]
    {
        let _ = (user, score, cfg);
        compat::publish_status(service, state);
    }
    #[cfg(not(feature = "omaface-compat"))]
    policy::publish_status_for(service, user, state, score, cfg);
}

fn publish_verdict(service: &str, user: &str, verdict: &Verdict, score: f32, cfg: &Config) {
    #[cfg(feature = "omaface-compat")]
    let state = &compat::status_for_verdict(verdict);
    #[cfg(not(feature = "omaface-compat"))]
    let state = &wire::verdict_word(verdict);
    publish_state(service, user, state, score, cfg);
}

fn audit(service: &str, user: &str, mode: Mode, verdict: &Verdict, started: Instant) {
    policy::audit(
        service,
        user,
        mode_word(mode),
        &wire::verdict_word(verdict),
        started.elapsed().as_millis(),
    );
}

fn mode_word(mode: Mode) -> &'static str {
    match mode {
        Mode::Verify => "verify",
        Mode::Test => "test",
        Mode::Enroll => "enroll",
    }
}

/// The client side of the accepted connection. Reads are non-blocking; the
/// writes are the broker's only output and go to the same socket on fd 1.
struct ClientChannel {
    buf: LineBuffer,
    #[cfg(feature = "omaface-compat")]
    success: bool,
    #[cfg(feature = "omaface-compat")]
    diagnostic: bool,
    #[cfg(feature = "omaface-compat")]
    last_status: String,
}

impl ClientChannel {
    fn new() -> Self {
        unsafe {
            libc::fcntl(0, libc::F_SETFL, libc::O_NONBLOCK);
        }
        Self {
            buf: LineBuffer::new(),
            #[cfg(feature = "omaface-compat")]
            success: false,
            #[cfg(feature = "omaface-compat")]
            diagnostic: false,
            #[cfg(feature = "omaface-compat")]
            last_status: String::new(),
        }
    }

    fn read(&mut self) -> Result<Vec<String>> {
        self.buf.read(0, MAX_CLIENT_LINE)?;
        let mut out = Vec::new();
        while let Some(line) = self.buf.take_line() {
            if !line.is_empty() {
                out.push(line);
            }
        }
        Ok(out)
    }

    fn closed(&self) -> bool {
        self.buf.closed()
    }

    fn emit(&mut self, reply: &Reply) -> Result<()> {
        #[cfg(feature = "omaface-compat")]
        return self.emit_compat(reply);
        #[cfg(not(feature = "omaface-compat"))]
        self.emit_line(&reply.wire())
    }

    fn emit_line(&mut self, line: &str) -> Result<()> {
        let mut out = std::io::stdout().lock();
        writeln!(out, "{line}")?;
        out.flush()?;
        #[cfg(feature = "omaface-compat")]
        if line == "RESULT ok" {
            self.success = true;
        }
        Ok(())
    }
}

/// One connection to a `faceid-scan@.service` instance. The scanner receives
/// the job as its first line, then emits `STATUS` lines and one `OUTCOME`.
pub struct ScannerSession {
    stream: UnixStream,
    buf: LineBuffer,
    outcome: Option<Outcome>,
    failed: bool,
}

impl ScannerSession {
    pub fn start(job: &ScanJob) -> Result<Self> {
        let json = serde_json::to_string(job)?;
        let line = format!("JOB {json}\n");
        if line.len() > MAX_JOB_LINE {
            return Err(Error::Protocol("scan job too large".into()));
        }
        let mut stream = UnixStream::connect(scan_socket_path())?;
        stream.set_write_timeout(Some(JOB_WRITE_TIMEOUT))?;
        stream.write_all(line.as_bytes())?;
        stream.flush()?;
        stream.set_nonblocking(true)?;
        Ok(Self::from_stream(stream))
    }

    fn from_stream(stream: UnixStream) -> Self {
        Self {
            stream,
            buf: LineBuffer::new(),
            outcome: None,
            failed: false,
        }
    }

    pub fn fd(&self) -> i32 {
        self.stream.as_raw_fd()
    }

    pub fn send(&mut self, request: &Request) -> Result<()> {
        self.stream.write_all(request.wire().as_bytes())?;
        self.stream.flush()?;
        Ok(())
    }

    /// Read what is available. Only `STATUS` lines are returned for relaying;
    /// `OUTCOME` is consumed here, and anything else — including a scanner's
    /// own `RESULT` — is ignored. That is what stops a compromised scanner
    /// from answering the client directly.
    pub fn read(&mut self) -> Result<Vec<Status>> {
        self.buf.read(self.fd(), MAX_SCANNER_LINE)?;
        let mut out = Vec::new();
        while let Some(line) = self.buf.take_line() {
            if let Some(rest) = line.strip_prefix("OUTCOME ") {
                if self.outcome.is_some() {
                    self.failed = true;
                    continue;
                }
                match serde_json::from_str::<Outcome>(rest) {
                    Ok(outcome) => self.outcome = Some(outcome),
                    Err(e) => {
                        eprintln!("faceid: malformed scanner outcome: {e}");
                        self.failed = true;
                    }
                }
                continue;
            }
            match Reply::parse(&line) {
                Ok(Reply::Status(status)) => out.push(status),
                Ok(Reply::Verdict(_)) => {
                    // A scanner has no business emitting a verdict.
                    eprintln!("faceid: ignored a RESULT from the scanner");
                }
                Err(_) => {}
            }
        }
        Ok(out)
    }

    pub fn outcome(&self) -> Option<&Outcome> {
        if self.failed {
            None
        } else {
            self.outcome.as_ref()
        }
    }

    pub fn closed(&self) -> bool {
        self.buf.closed() || self.failed
    }
}

/// `faceid-engine enroll`: the CLI is the broker for an enrollment. It loads
/// the store, asks the scanner for the selected templates, relays the
/// guidance to the terminal, and performs the one state write itself.
#[cfg(not(feature = "candidate-scanner"))]
pub fn enroll(args: &[String]) -> Result<()> {
    crate::require_root()?;
    let user = args
        .get(2)
        .ok_or_else(|| Error::Policy("enroll needs <user> <label>".into()))?;
    let label = args.get(3).map(String::as_str).unwrap_or("default");
    if !faceid_core::store::valid_label(label) {
        return Err(Error::Policy(
            "label must be 1..32 chars of letters, digits, space, '.', '_' or '-'".into(),
        ));
    }
    let cfg = Config::load(config_path())?;
    let mut store = TemplateStore::load(user)?;
    let uid = wire::uid_of(user);

    // A marker left by a previous cancel must not stop this run before it
    // starts; the panel writes a fresh one if the person cancels again.
    if let Some(uid) = uid {
        let _ = std::fs::remove_file(policy::enroll_cancel_path(uid));
    }

    let job = ScanJob {
        mode: Mode::Enroll,
        user: user.to_string(),
        service: "enroll".into(),
        label: label.to_string(),
        templates: store.clone(),
        lockout: Lockout::default(),
        candidate_gallery: None,
    };
    let mut session = ScannerSession::start(&job)?;
    let mut channel = PrintChannel;
    let started = Instant::now();
    let deadline = Instant::now() + RELAY_DEADLINE;

    while Instant::now() < deadline && session.outcome().is_none() {
        if let Some(uid) = uid
            && policy::enroll_cancelled(uid)
        {
            let _ = std::fs::remove_file(policy::enroll_cancel_path(uid));
            let _ = session.send(&Request::Cancel);
        }
        let mut fds = [libc::pollfd {
            fd: session.fd(),
            events: libc::POLLIN,
            revents: 0,
        }];
        let rc = unsafe { libc::poll(fds.as_mut_ptr(), 1, 100) };
        if rc < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            break;
        }
        if fds[0].revents & (libc::POLLIN | libc::POLLHUP | libc::POLLERR) != 0 {
            for status in session.read()? {
                channel.emit(&Reply::Status(status))?;
            }
        }
        if session.closed() {
            break;
        }
    }

    let Some(outcome) = session.outcome().cloned() else {
        return Err(Error::Policy("the scanner did not answer".into()));
    };
    let verdict = if outcome.verdict == Verdict::Enrolled {
        write_enrollment(&cfg, user, label, &mut store, &outcome)
    } else {
        outcome.verdict.clone()
    };

    policy::set_active_camera(outcome.camera.clone());
    publish_verdict("enroll", user, &verdict, outcome.best, &cfg);
    policy::audit(
        "enroll",
        user,
        "enroll",
        &wire::verdict_word(&verdict),
        started.elapsed().as_millis(),
    );
    if let Some(uid) = uid {
        let _ = std::fs::remove_file(policy::enroll_cancel_path(uid));
    }
    channel.emit(&Reply::Verdict(verdict.clone()))?;
    if verdict != Verdict::Enrolled {
        std::process::exit(1);
    }
    Ok(())
}

/// A candidate build has no product enrollment path: the candidate gallery is
/// provisioned by the candidate tooling, and a product write would be
/// invisible to every later candidate scan.
#[cfg(feature = "candidate-scanner")]
pub fn enroll(_args: &[String]) -> Result<()> {
    Err(Error::Policy(
        "candidate build: enrollment is disabled; use the candidate tooling".into(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use faceid_core::pipeline::Enrollment;

    fn outcome(verdict: Verdict, matched: Option<f32>, identity_fail: bool) -> Outcome {
        let mut o = Outcome::new(verdict, 0.6, true);
        o.matched = matched;
        o.identity_fail = identity_fail;
        o
    }

    fn store_with_template(ir: bool) -> TemplateStore {
        let mut store = TemplateStore::default();
        store.add("default", vec![1.0, 0.0], ir);
        store
    }

    fn locked_out() -> Lockout {
        Lockout {
            failures: 5,
            until: u64::MAX,
            last_password_at: 0,
            is_ir: true,
        }
    }

    #[test]
    fn an_ok_without_a_matching_score_is_not_a_grant() {
        let cfg = Config::default();
        let store = store_with_template(true);
        let lockout = Lockout::default();
        assert_eq!(
            authorize(
                &cfg,
                Mode::Verify,
                "sudo",
                &store,
                &lockout,
                None,
                &outcome(Verdict::Ok, None, false)
            ),
            Verdict::Fail,
        );
        assert_eq!(
            authorize(
                &cfg,
                Mode::Verify,
                "sudo",
                &store,
                &lockout,
                None,
                &outcome(Verdict::Ok, Some(f32::NAN), false)
            ),
            Verdict::Fail,
        );
    }

    #[test]
    fn the_broker_re_evaluates_the_lane_instead_of_trusting_the_scanner() {
        let cfg = Config::default();
        let store = store_with_template(true);
        let lockout = Lockout::default();
        // Above the lock threshold, below sudo: the scanner says Ok, the
        // broker downgrades it to a password prompt.
        assert_eq!(
            authorize(
                &cfg,
                Mode::Verify,
                "sudo",
                &store,
                &lockout,
                None,
                &outcome(Verdict::Ok, Some(0.58), false)
            ),
            Verdict::StepUp,
        );
        assert_eq!(
            authorize(
                &cfg,
                Mode::Verify,
                "sudo",
                &store,
                &lockout,
                None,
                &outcome(Verdict::Ok, Some(0.70), false)
            ),
            Verdict::Ok,
        );
        // A scanner that says StepUp is never upgraded, even with a strong
        // score.
        assert_eq!(
            authorize(
                &cfg,
                Mode::Verify,
                "sudo",
                &store,
                &lockout,
                None,
                &outcome(Verdict::StepUp, Some(0.99), false)
            ),
            Verdict::StepUp,
        );
        // A non-Ok verdict passes through unchanged.
        assert_eq!(
            authorize(
                &cfg,
                Mode::Verify,
                "sudo",
                &store,
                &lockout,
                None,
                &outcome(Verdict::Fail, None, true)
            ),
            Verdict::Fail,
        );
    }

    #[test]
    fn an_ok_while_the_lane_is_locked_out_is_not_a_grant() {
        let cfg = Config::default();
        let store = store_with_template(true);
        assert_eq!(
            authorize(
                &cfg,
                Mode::Verify,
                "sudo",
                &store,
                &locked_out(),
                None,
                &outcome(Verdict::Ok, Some(0.99), false)
            ),
            Verdict::LockedOut,
        );
    }

    #[test]
    fn an_ok_without_a_template_for_that_lane_is_not_a_grant() {
        let cfg = Config::default();
        // Only an RGB template exists; the scanner reports an IR match.
        let store = store_with_template(false);
        assert_eq!(
            authorize(
                &cfg,
                Mode::Verify,
                "sudo",
                &store,
                &Lockout::default(),
                None,
                &outcome(Verdict::Ok, Some(0.99), false)
            ),
            Verdict::NoTemplate,
        );
    }

    #[test]
    fn candidate_evidence_replaces_the_product_store_for_the_lane_check() {
        let cfg = Config::default();
        let empty = TemplateStore::default();
        let ir = CandidateEvidence {
            ir: true,
            rgb: false,
        };
        assert_eq!(
            authorize(
                &cfg,
                Mode::Verify,
                "sudo",
                &empty,
                &Lockout::default(),
                Some(&ir),
                &outcome(Verdict::Ok, Some(0.70), false)
            ),
            Verdict::Ok,
            "an empty product store must not hide a candidate IR gallery",
        );
        let mut rgb = outcome(Verdict::Ok, Some(0.70), false);
        rgb.is_ir = false;
        assert_eq!(
            authorize(
                &cfg,
                Mode::Verify,
                "sudo",
                &empty,
                &Lockout::default(),
                Some(&ir),
                &rgb
            ),
            Verdict::NoTemplate,
            "an IR gallery cannot authorize an RGB match",
        );
    }

    #[test]
    fn test_mode_uses_the_convenience_gate_not_a_privileged_one() {
        let cfg = Config::default();
        let store = store_with_template(true);
        let lockout = Lockout::default();
        assert_eq!(
            authorize(
                &cfg,
                Mode::Test,
                "test",
                &store,
                &lockout,
                None,
                &outcome(Verdict::Ok, Some(0.58), false)
            ),
            Verdict::Ok,
        );
        assert_eq!(
            authorize(
                &cfg,
                Mode::Test,
                "test",
                &store,
                &lockout,
                None,
                &outcome(Verdict::Ok, Some(0.50), false)
            ),
            Verdict::Fail,
        );
    }

    #[test]
    fn a_scanner_cannot_inject_a_result_or_an_enrollment() {
        let (broker_end, mut scanner_end) = UnixStream::pair().unwrap();
        broker_end.set_nonblocking(true).unwrap();
        let mut session = ScannerSession::from_stream(broker_end);
        let mut o = Outcome::new(Verdict::Fail, 0.1, true);
        o.identity_fail = true;
        scanner_end
            .write_all(b"STATUS scanning\nRESULT ok\nOUTCOME ")
            .unwrap();
        scanner_end
            .write_all(serde_json::to_string(&o).unwrap().as_bytes())
            .unwrap();
        scanner_end.write_all(b"\n").unwrap();
        let statuses = session.read().unwrap();
        assert_eq!(
            statuses,
            vec![Status::Scanning],
            "a RESULT is never relayed"
        );
        assert_eq!(session.outcome().unwrap().verdict, Verdict::Fail);

        // Even a forged "enrolled" answer on a verify request cannot reach
        // the template writer.
        let cfg = Config::default();
        assert_eq!(
            authorize(
                &cfg,
                Mode::Verify,
                "sudo",
                &store_with_template(true),
                &Lockout::default(),
                None,
                &Outcome::new(Verdict::Enrolled, 0.0, true)
            ),
            Verdict::Fail,
        );
    }

    #[test]
    fn a_non_root_peer_must_match_a_resolvable_user() {
        assert!(
            check_peer(Some(0), "faceid-no-such-user-xyz").is_ok(),
            "root may verify on anyone's behalf",
        );
        assert!(
            check_peer(Some(1000), "faceid-no-such-user-xyz").is_err(),
            "an unresolved account fails closed",
        );
        assert!(
            check_peer(None, "root").is_err(),
            "missing peer credentials fail closed"
        );
        assert!(
            check_peer(Some(1000), "root").is_err(),
            "a user cannot verify another account"
        );
        let uid = unsafe { libc::getuid() };
        if uid != 0
            && let Some(me) = faceid_core::policy::user_of_uid(uid)
        {
            assert!(check_peer(Some(uid), &me).is_ok());
        }
    }

    #[test]
    fn a_silent_peer_times_out_on_the_first_line() {
        let (a, _b) = UnixStream::pair().unwrap();
        set_read_timeout(a.as_raw_fd(), Duration::from_millis(100));
        let mut byte = [0u8; 1];
        let start = Instant::now();
        let n = unsafe { libc::read(a.as_raw_fd(), byte.as_mut_ptr().cast(), 1) };
        assert_eq!(n, -1, "the silent peer must not block forever");
        assert!(start.elapsed() < Duration::from_secs(2));
    }

    #[test]
    fn an_unterminated_flood_closes_the_scanner_instead_of_growing() {
        let (a, mut b) = UnixStream::pair().unwrap();
        a.set_nonblocking(true).unwrap();
        b.write_all(&vec![b'x'; 8192]).unwrap();
        let mut buf = LineBuffer::new();
        buf.read(a.as_raw_fd(), 1024).unwrap();
        assert!(buf.closed(), "an overlong unterminated line is a dead peer");
    }

    #[test]
    fn enrollment_writes_templates_and_keeps_the_appearance_limit() {
        let mut store = TemplateStore::default();
        let mut o = Outcome::new(Verdict::Enrolled, 0.0, true);
        o.enrollment = Some(Enrollment {
            templates: vec![faceid_core::pipeline::EnrollmentTemplate {
                label: "default".into(),
                embedding: vec![1.0, 0.0],
                quality: Some(0.9),
            }],
            attention: None,
        });
        assert_eq!(stage_enrollment(&mut store, "default", &o), Ok(()));
        assert_eq!(store.templates.len(), 1);
        assert_eq!(store.templates[0].label, "default");

        // Three groups are the limit; a fourth is refused before any write.
        store.add("glasses", vec![1.0, 0.0], true);
        store.add("hat", vec![1.0, 0.0], true);
        let mut fourth = Outcome::new(Verdict::Enrolled, 0.0, true);
        fourth.enrollment = Some(Enrollment {
            templates: vec![faceid_core::pipeline::EnrollmentTemplate {
                label: "beard".into(),
                embedding: vec![1.0, 0.0],
                quality: None,
            }],
            attention: None,
        });
        assert_eq!(
            stage_enrollment(&mut store, "beard", &fourth),
            Err(Verdict::Unavailable("appearance-limit".into())),
        );
        assert!(!store.has_group("beard"));
    }
}
