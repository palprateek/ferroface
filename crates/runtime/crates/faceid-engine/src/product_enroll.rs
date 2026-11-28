//! Enrollment over the private scanner socket. Closing the GUI pipe cancels
//! capture and prevents publication; the scanner never writes the gallery.

#[cfg(feature = "candidate-scanner")]
use std::io::IsTerminal;
use std::io::{self, Write};
use std::os::unix::fs::FileTypeExt;
use std::time::{Duration, Instant};

use faceid_core::config::Config;
use faceid_core::pipeline::{Mode, Outcome, ScanJob};
use faceid_core::policy::Lockout;
use faceid_core::protocol::{Status, Verdict};
#[cfg(not(feature = "candidate-scanner"))]
use faceid_core::seal::SystemdCredsSealer;
use faceid_core::store::TemplateStore;
use faceid_core::{Error, Result, config_path};
use serde_json::json;

use crate::{broker::ScannerSession, product_gallery as gallery};

const POSES: [&str; 5] = ["up", "right", "centre", "down", "left"];

pub(crate) fn enroll(user: &str, args: &[String]) -> Result<i32> {
    crate::require_root()?;
    gallery::check_account(user)?;
    let mut ui = false;
    let mut name = None;
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--ui" if !ui => ui = true,
            "--name" if name.is_none() => {
                name = Some(
                    args.next()
                        .ok_or_else(|| Error::Policy("--name needs a value".into()))?
                        .as_str(),
                );
            }
            _ => return Err(Error::Policy("invalid enrollment arguments".into())),
        }
    }
    let mut client = Client::new(ui);
    match capture(user, name.unwrap_or_default(), &mut client) {
        Ok(summary) => {
            #[cfg(feature = "candidate-scanner")]
            if !ui {
                client.finish_terminal_progress()?;
            }
            client.event(
                json!({"type":"done","samples":summary.samples,"appearances":summary.count,"eyes":summary.eyes}),
                &format!("Omafaze: enrolled \"{}\" ({} samples).", summary.name, summary.samples),
            )?;
            Ok(0)
        }
        Err(error) => {
            let message = match error {
                Error::Policy(message) => message,
                other => other.to_string(),
            };
            // The departing caller cannot read an error; do not write to a
            // dead pipe. The error path must never report completion.
            if !client.gone() {
                client.event(
                    json!({"type":"error","message":message}),
                    &format!("Omafaze: {message}"),
                )?;
            }
            Ok(1)
        }
    }
}

struct Summary {
    samples: usize,
    count: usize,
    eyes: bool,
    name: String,
}

#[cfg(not(feature = "candidate-scanner"))]
fn capture(user: &str, name: &str, client: &mut Client) -> Result<Summary> {
    if client.gone() {
        return Err(cancelled());
    }
    let _lock = gallery::lock(user)?;
    let cfg = Config::load(config_path())?;
    let mut store = TemplateStore::load(user)?;
    let (key, name) = gallery::new_appearance(&store, name)?;
    let job = ScanJob {
        mode: Mode::Enroll,
        user: user.into(),
        service: "enroll".into(),
        label: key.clone(),
        // Enrollment does not match against existing users. The writer owns
        // the gallery and rechecks the cap under the lock before publishing.
        templates: TemplateStore::default(),
        lockout: Lockout::default(),
        candidate_gallery: None,
    };
    let outcome = wait(ScannerSession::start(&job)?, client)?;
    if outcome.verdict != Verdict::Enrolled {
        return Err(Error::Policy(failure(&outcome.verdict).into()));
    }
    if !outcome.is_ir && !cfg.rgb_fallback {
        return Err(Error::Policy("IR camera required".into()));
    }
    let enrollment = outcome
        .enrollment
        .ok_or_else(|| Error::Policy("scanner did not return samples".into()))?;
    let samples = enrollment.templates.len();
    let invalid = || Error::Policy("invalid enrollment samples".into());
    if !(1..=3).contains(&samples) {
        return Err(invalid());
    }
    for (i, sample) in enrollment.templates.into_iter().enumerate() {
        let expect = if i == 0 {
            key.clone()
        } else {
            format!("{key}~{}", i + 1)
        };
        let norm: f64 = sample.embedding.iter().map(|x| f64::from(*x).powi(2)).sum();
        if sample.label != expect
            || sample.embedding.len() != 128
            || !(0.98..=1.02).contains(&norm)
            || sample.quality.is_some_and(|q| !(0.0..=1.0).contains(&q))
        {
            return Err(invalid());
        }
        store.add_with_quality(
            &sample.label,
            sample.embedding,
            outcome.is_ir,
            sample.quality,
        );
    }
    let eyes = enrollment
        .attention
        .as_ref()
        .is_some_and(|a| a.samples >= 4);
    if let Some(attention) = enrollment.attention {
        store.attention = Some(attention);
    }
    store.display_names.insert(key, name.clone());
    if client.gone() {
        return Err(cancelled());
    }
    store.save_guarded(user, cfg.template_storage, &SystemdCredsSealer, || {
        !client.gone()
    })?;
    let _ = Lockout::clear_locked(user);
    Ok(Summary {
        samples,
        count: gallery::count(&store),
        eyes,
        name,
    })
}

#[cfg(feature = "candidate-scanner")]
fn capture(user: &str, name: &str, client: &mut Client) -> Result<Summary> {
    use crate::candidate_gallery;
    use omafaze_candidate_scanner::{Camera, Gallery};
    use std::time::{SystemTime, UNIX_EPOCH};

    if client.gone() {
        return Err(cancelled());
    }
    let _lock = gallery::lock(user)?;
    let cfg = Config::load(config_path())?;
    let store = candidate_gallery::store(&cfg, user)?;
    let count = candidate_gallery::read_gallery(&store)?.appearances().len();
    if count >= faceid_core::store::MAX_APPEARANCES {
        return Err(Error::Policy(
            "already 3 appearances, remove one first".into(),
        ));
    }
    let name = match gallery::clean_name(name) {
        name if !name.is_empty() => name,
        _ if count == 0 => "Face".into(),
        _ => format!("Appearance {}", count + 1),
    };
    let job = ScanJob {
        mode: Mode::Enroll,
        user: user.into(),
        service: "enroll".into(),
        label: String::new(),
        templates: TemplateStore::default(),
        lockout: Lockout::default(),
        candidate_gallery: None,
    };
    let outcome = wait(ScannerSession::start(&job)?, client)?;
    if outcome.verdict != Verdict::Enrolled {
        return Err(Error::Policy(failure(&outcome.verdict).into()));
    }
    if !outcome.is_ir && !cfg.rgb_fallback {
        return Err(Error::Policy("IR camera required".into()));
    }
    let invalid = || Error::Protocol("invalid candidate enrollment".into());
    let proposal = outcome.candidate_enrollment.ok_or_else(invalid)?;
    let proposed = Gallery::decode(proposal.as_bytes()).map_err(|_| invalid())?;
    let appearance = proposed.appearances().first().ok_or_else(invalid)?;
    if (appearance.camera() == Camera::Ir) != outcome.is_ir {
        return Err(invalid());
    }
    let samples = appearance.samples().len();
    let eyes = appearance.gaze().is_some();
    let capture = proposed.into_capture().map_err(|_| invalid())?;
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|_| Error::Policy("system clock is before the Unix epoch".into()))?
        .as_secs();
    let index = store
        .append(capture, &name, &gallery::local_iso(created), || {
            !client.gone()
        })
        .map_err(candidate_gallery::store_error)?;
    let _ = Lockout::clear_locked(user);
    Ok(Summary {
        samples,
        count: index + 1,
        eyes,
        name,
    })
}

fn wait(mut scanner: ScannerSession, client: &mut Client) -> Result<Outcome> {
    let deadline = Instant::now() + Duration::from_secs(75);
    while Instant::now() < deadline {
        if client.gone() {
            return Err(cancelled());
        }
        let events = poll(scanner.fd(), libc::POLLIN, 50)?;
        if events != 0 {
            for event in scanner.read()? {
                client.progress(event)?;
            }
            if client.gone() {
                return Err(cancelled());
            }
            if let Some(outcome) = scanner.outcome() {
                return Ok(outcome.clone());
            }
            if scanner.closed() {
                break;
            }
        }
    }
    Err(Error::Policy("scanner did not complete enrollment".into()))
}

fn failure(verdict: &Verdict) -> &'static str {
    match verdict {
        Verdict::Unavailable(reason) => match reason.as_str() {
            "no-camera" | "no-ir-camera" => "no IR camera found",
            "ir-required" => "IR camera required",
            "enroll-centre" => "could not see your face clearly, try again in better position",
            "enroll-motion" => "not enough head movement captured, try again",
            "camera-covered" => "camera is covered",
            "models" => "cannot run the face models",
            _ => "camera or models unavailable",
        },
        Verdict::Busy => "camera busy",
        Verdict::Cancelled => "cancelled",
        _ => "could not see your face clearly, try again in better position",
    }
}

fn cancelled() -> Error {
    Error::Policy("cancelled".into())
}

fn poll(fd: i32, events: i16, wait: i32) -> io::Result<i16> {
    let mut fds = libc::pollfd {
        fd,
        events,
        revents: 0,
    };
    // SAFETY: the initialized pollfd is writable for one entry.
    if unsafe { libc::poll(&mut fds, 1, wait) } < 0 {
        let error = io::Error::last_os_error();
        if error.kind() != io::ErrorKind::Interrupted {
            return Err(error);
        }
    }
    Ok(fds.revents)
}

struct Client {
    ui: bool,
    #[cfg(feature = "candidate-scanner")]
    progress_ui: TerminalProgress,
    progress_visible: bool,
    watch_input: bool,
    socket_output: bool,
    sent_start: bool,
    filled: [u8; 5],
    frontal: u32,
    face: bool,
    preview: Vec<String>,
    last_hint: String,
}

impl Client {
    fn new(ui: bool) -> Self {
        let kind = |fd| {
            std::fs::metadata(format!("/proc/self/fd/{fd}"))
                .ok()
                .map(|m| m.file_type())
        };
        let watch_input = ui && kind(0).is_some_and(|f| f.is_fifo() || f.is_socket());
        Self {
            ui,
            #[cfg(feature = "candidate-scanner")]
            progress_ui: TerminalProgress::new(io::stdout().is_terminal(), Instant::now()),
            progress_visible: false,
            watch_input,
            socket_output: kind(1).is_some_and(|f| f.is_socket()),
            sent_start: false,
            filled: [0; 5],
            frontal: 0,
            face: false,
            preview: Vec::new(),
            last_hint: String::new(),
        }
    }

    fn gone(&self) -> bool {
        const CLOSED: i16 = libc::POLLERR | libc::POLLHUP | libc::POLLNVAL | libc::POLLRDHUP;
        let closed = |fd| poll(fd, libc::POLLRDHUP, 0).map_or(true, |r| r & CLOSED != 0);
        (self.watch_input && closed(0)) || closed(1)
    }

    fn event(&mut self, value: serde_json::Value, message: &str) -> Result<()> {
        let line = if self.ui {
            format!("{value}\n")
        } else if !message.is_empty() {
            let separator = if std::mem::take(&mut self.progress_visible) {
                "\n"
            } else {
                ""
            };
            format!("{separator}{message}\n")
        } else {
            return Ok(());
        };
        self.write_output(&line)
    }

    fn write_output(&self, line: &str) -> Result<()> {
        // One bounded line fits atomically in a Linux pipe.
        if line.len() > 4096 || self.gone() || poll(1, libc::POLLOUT, 1000)? & libc::POLLOUT == 0 {
            return Err(cancelled());
        }
        if self.socket_output {
            // SAFETY: the string is valid for the byte count passed to send.
            let n = unsafe {
                libc::send(
                    1,
                    line.as_ptr().cast(),
                    line.len(),
                    libc::MSG_DONTWAIT | libc::MSG_NOSIGNAL,
                )
            };
            if n != line.len() as isize {
                return Err(cancelled());
            }
        } else {
            let mut out = io::stdout().lock();
            out.write_all(line.as_bytes())?;
            out.flush()?;
        }
        Ok(())
    }

    #[cfg(feature = "candidate-scanner")]
    fn finish_terminal_progress(&mut self) -> Result<()> {
        if let Some(chunk) = self.progress_ui.complete() {
            self.write_output(&chunk)?;
        }
        self.progress_visible = false;
        Ok(())
    }

    fn progress(&mut self, status: Status) -> Result<()> {
        match status {
            Status::Scanning if !self.sent_start => {
                self.sent_start = true;
                #[cfg(feature = "candidate-scanner")]
                let segments = omafaze_candidate_scanner::SEGMENTS;
                #[cfg(not(feature = "candidate-scanner"))]
                let segments = POSES.len();
                self.event(
                    json!({"type":"start","segments":segments}),
                    "Omafaze: look straight at the screen, then slowly move your head in a circle.",
                )?;
                return Ok(());
            }
            Status::Enroll { pose, .. } => {
                if let Some(index) = POSES.iter().position(|&name| name == pose) {
                    self.filled[index] = 1;
                    if pose == "centre" {
                        self.frontal += 1;
                    }
                }
            }
            Status::EnrollArt { face, rows } => {
                self.face = face;
                self.preview = rows;
            }
            #[cfg(feature = "candidate-scanner")]
            Status::CandidateEnroll {
                face,
                filled,
                frontal,
                hint,
            } => {
                const SEGMENTS: usize = omafaze_candidate_scanner::SEGMENTS;
                if !self.ui {
                    if let Some(chunk) = self.progress_ui.advance(
                        frontal,
                        filled.count_ones(),
                        SEGMENTS as u32,
                        &hint,
                        Instant::now(),
                    ) {
                        self.write_output(&chunk)?;
                        if self.progress_ui.terminal {
                            self.progress_visible = true;
                        }
                    }
                    return Ok(());
                }
                let filled: [u8; SEGMENTS] = std::array::from_fn(|i| ((filled >> i) & 1) as u8);
                return self.event(
                    json!({"type":"frame","face":face,"hint":hint,"filled":filled,
                           "frontal":frontal,"preview":[]}),
                    &hint,
                );
            }
            Status::Hint(hint) if hint == "closer" => {
                return self.frame_event("Move a little closer");
            }
            _ => return Ok(()),
        }
        let hint = if !self.face {
            "Position your face in front of the camera"
        } else if self.frontal < 4 {
            "Look straight at the screen"
        } else if self.filled.contains(&0) {
            "Slowly move your head in a small circle"
        } else {
            "Hold still"
        };
        self.frame_event(hint)
    }

    fn set_hint_changed(&mut self, hint: &str) -> bool {
        if self.last_hint == hint {
            return false;
        }
        self.last_hint.clear();
        self.last_hint.push_str(hint);
        true
    }

    fn frame_event(&mut self, hint: &str) -> Result<()> {
        if !self.ui && !self.set_hint_changed(hint) {
            return Ok(());
        }
        self.event(
            json!({"type":"frame","face":self.face,"hint":hint,"filled":self.filled,
            "frontal":self.frontal,"preview":self.preview}),
            hint,
        )
    }
}

#[cfg(feature = "candidate-scanner")]
struct TerminalProgress {
    terminal: bool,
    max_percent: u32,
    shown_hint: &'static str,
    shown_since: Option<Instant>,
    pending_hint: &'static str,
    pending_since: Option<Instant>,
    last_draw: Option<Instant>,
    last_drawn: Option<(u32, &'static str)>,
}

#[cfg(feature = "candidate-scanner")]
impl TerminalProgress {
    const DRAW_INTERVAL: Duration = Duration::from_millis(65);
    const MIN_DWELL: Duration = Duration::from_millis(900);
    const CORRECTION_DELAY: Duration = Duration::from_millis(450);
    const BLUR_DELAY: Duration = Duration::from_millis(650);
    const PHASE_DELAY: Duration = Duration::from_millis(180);
    const BAR_WIDTH: usize = 20;

    fn new(terminal: bool, now: Instant) -> Self {
        let _ = now;
        Self {
            terminal,
            max_percent: 0,
            shown_hint: "",
            shown_since: None,
            pending_hint: "",
            pending_since: None,
            last_draw: None,
            last_drawn: None,
        }
    }

    fn normalize_hint(raw: &str) -> &'static str {
        match raw {
            "Position your face in front of the camera" => "Position your face in view",
            "Only one face, please" => "Only one face in frame",
            "Move into the middle of the view" => "Center your face in view",
            "Move a little closer" => "Move slightly closer",
            "Hold still" => "Hold steady",
            "Open your eyes and look at the screen" => "Open your eyes and look ahead",
            "Look straight at the screen" => "Look straight ahead",
            "Slowly move your head in a circle" | "Keep going" => {
                "Slowly turn your head in a circle"
            }
            "Not so far" => "Turn slightly less",
            _ => "Slowly turn your head in a circle",
        }
    }

    fn scaled_percent(frontal: u32, filled_count: u32, segments: u32) -> u32 {
        let angle_target = (segments * 3 / 4).max(1);
        let center_target = 6;
        let total = center_target + angle_target;
        let done = frontal.min(center_target) + filled_count.min(angle_target);
        ((done * 100) / total).min(99)
    }

    fn format_bar(percent: u32, hint: &str) -> String {
        let pct = percent.min(100) as usize;
        let filled = (pct * Self::BAR_WIDTH + 50) / 100;
        let empty = Self::BAR_WIDTH.saturating_sub(filled);
        format!(
            "  [{}{}] {:>3}%  {hint}",
            "█".repeat(filled),
            "░".repeat(empty),
            pct
        )
    }

    fn smooth_hint(&mut self, raw: &str, now: Instant) -> &'static str {
        let candidate = Self::normalize_hint(raw);
        let Some(shown_since) = self.shown_since else {
            self.shown_hint = candidate;
            self.shown_since = Some(now);
            return candidate;
        };
        if candidate == self.shown_hint {
            self.pending_hint = "";
            self.pending_since = None;
            return self.shown_hint;
        }
        if self.pending_hint != candidate {
            self.pending_hint = candidate;
            self.pending_since = Some(now);
            return self.shown_hint;
        }
        let held = now.saturating_duration_since(shown_since);
        let pending_for = self
            .pending_since
            .map_or(Duration::ZERO, |t| now.saturating_duration_since(t));
        // Advance promptly from initial center alignment to circle capture,
        // while requiring brief motion blurs / positioning blips to persist.
        let (min_dwell, min_pending) = if self.shown_hint == "Look straight ahead"
            && candidate == "Slowly turn your head in a circle"
        {
            (Duration::from_millis(200), Self::PHASE_DELAY)
        } else if candidate == "Hold steady" {
            (Self::MIN_DWELL, Self::BLUR_DELAY)
        } else {
            (Self::MIN_DWELL, Self::CORRECTION_DELAY)
        };
        if held >= min_dwell && pending_for >= min_pending {
            self.shown_hint = candidate;
            self.shown_since = Some(now);
            self.pending_hint = "";
            self.pending_since = None;
        }
        self.shown_hint
    }

    fn advance(
        &mut self,
        frontal: u32,
        filled_count: u32,
        segments: u32,
        raw_hint: &str,
        now: Instant,
    ) -> Option<String> {
        let percent = self
            .max_percent
            .max(Self::scaled_percent(frontal, filled_count, segments));
        self.max_percent = percent;
        let hint = self.smooth_hint(raw_hint, now);
        let changed = self.last_drawn != Some((percent, hint));
        if !changed {
            return None;
        }
        if self.terminal {
            let hint_changed = self
                .last_drawn
                .is_some_and(|(_, prev_hint)| prev_hint != hint);
            let due = self
                .last_draw
                .is_none_or(|last| now.saturating_duration_since(last) >= Self::DRAW_INTERVAL);
            if !hint_changed && !due {
                return None;
            }
            self.last_draw = Some(now);
            self.last_drawn = Some((percent, hint));
            Some(format!("\r{}\x1b[K", Self::format_bar(percent, hint)))
        } else {
            let milestone_step = percent / 25;
            let prev_step = self.last_drawn.map(|(p, _)| p / 25);
            let hint_changed = self.last_drawn.is_none_or(|(_, h)| h != hint);
            if !hint_changed && prev_step == Some(milestone_step) {
                return None;
            }
            self.last_draw = Some(now);
            self.last_drawn = Some((percent, hint));
            Some(format!("{}\n", Self::format_bar(percent, hint)))
        }
    }

    fn complete(&mut self) -> Option<String> {
        let bar = Self::format_bar(100, "Saved");
        self.last_drawn = Some((100, "Saved"));
        if self.terminal {
            Some(format!("\r{bar}\x1b[K\n"))
        } else {
            Some(format!("{bar}\n"))
        }
    }
}

#[cfg(all(test, feature = "candidate-scanner"))]
mod tests {
    use super::*;

    #[test]
    fn transient_frame_blips_do_not_flicker_terminal_hint() {
        let t0 = Instant::now();
        let mut ui = TerminalProgress::new(true, t0);

        let first = ui
            .advance(6, 4, 24, "Slowly move your head in a circle", t0)
            .unwrap();
        assert!(first.starts_with('\r'));
        assert!(first.ends_with("\x1b[K"));
        assert!(!first.contains("\x1b[2K"));
        assert!(first.contains("Slowly turn your head in a circle"));

        // Alternating between "Circle" and "Keep going" emits nothing at the same %.
        assert!(
            ui.advance(6, 4, 24, "Keep going", t0 + Duration::from_millis(80))
                .is_none()
        );
        // Brief "Hold still" blur blips must not flicker into the output.
        assert!(
            ui.advance(6, 4, 24, "Hold still", t0 + Duration::from_millis(160))
                .is_none()
        );
        assert!(
            ui.advance(6, 4, 24, "Hold still", t0 + Duration::from_millis(240))
                .is_none()
        );
        // Recovery back to turning stays completely calm.
        assert!(
            ui.advance(6, 4, 24, "Keep going", t0 + Duration::from_millis(320))
                .is_none()
        );

        // Sustained "Hold still" past dwell + blur delay updates calmly once.
        let _ = ui.advance(6, 4, 24, "Hold still", t0 + Duration::from_millis(950));
        let updated = ui
            .advance(6, 4, 24, "Hold still", t0 + Duration::from_millis(1650))
            .unwrap();
        assert!(updated.contains("Hold steady"));
    }

    #[test]
    fn completion_reaches_100_percent_and_progress_never_regresses() {
        let t0 = Instant::now();
        let mut ui = TerminalProgress::new(true, t0);
        let a = ui
            .advance(6, 12, 24, "Keep going", t0)
            .unwrap();
        assert!(a.contains("75%"));
        // Regressing frontal/filled never decreases displayed percentage.
        let b = ui
            .advance(2, 0, 24, "Keep going", t0 + Duration::from_millis(100))
            .is_none();
        assert!(b);
        let done = ui.complete().unwrap();
        assert!(done.contains("100%  Saved"));
        assert!(done.ends_with("\x1b[K\n"));
    }
}
