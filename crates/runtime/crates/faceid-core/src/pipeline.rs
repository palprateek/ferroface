//! The scan itself: camera -> frame -> detection -> liveness -> embedding ->
//! comparison. One place, one decision, one verdict.
//!
//! `Channel` is the only I/O abstraction, so the whole state machine can be
//! unit-tested with an in-memory channel and a synthetic frame source.

use std::collections::BTreeSet;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::attention::{self, AttentionBaseline, AttentionSignals, AttentionState};
use crate::camera::{self, CameraInfo, Capture};
use crate::caps::{self, Profile};
use crate::config::Config;
use crate::dark::{self, DarkFilter, ShutterWatch};
use crate::emitter;
use crate::frame::Grey;
use crate::fusion;
use crate::geometry::{Face, Rect};
use crate::liveness;
use crate::meter::Metering;
use crate::models::{AnchorConfig, ModelSet};
use crate::policy::{self, Decision, Lane, Lockout, MatchEvidence};
use crate::protocol::{Choice, Reply, Status, Verdict};
use crate::store::TemplateStore;
use crate::{Error, Result, model_dir};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChannelEvent {
    Choice(Choice),
    Cancel,
}

pub trait Channel {
    fn emit(&mut self, reply: &Reply) -> Result<()>;
    /// Non-blocking; returns None when nothing arrived yet.
    fn poll(&mut self) -> Option<ChannelEvent>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Mode {
    Verify,
    Test,
    Enroll,
}

/// Optional RGB-mode liveness challenge: the user must turn their head in a
/// short unpredictable sequence. A recording of the user cannot follow a
/// sequence it does not know. Only used on visible-light cameras; IR mode is
/// already protected by the physical checks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TurnChallenge {
    /// -1 = look left, +1 = look right, 0 = face the screen again.
    steps: Vec<i8>,
    index: usize,
    /// Consecutive frames spent at the pose currently being asked for.
    held: u32,
}

/// Each pose must be held for this many consecutive frames. A single noisy
/// frame at the right yaw must not advance the challenge.
const TURN_HOLD_FRAMES: u32 = 2;

/// Every ordering of left, right and centre. Six orders is still a small
/// space, but it is three bits instead of the old one, and the pipeline seeds
/// it from `/dev/urandom`. This is an opt-in RGB mitigation, not a defence
/// against a targeted attacker who can observe the screen.
const TURN_ORDERS: [[i8; 3]; 6] = [
    [-1, 1, 0],
    [-1, 0, 1],
    [1, -1, 0],
    [1, 0, -1],
    [0, -1, 1],
    [0, 1, -1],
];

impl TurnChallenge {
    pub fn new(seed: u64) -> Self {
        let steps = TURN_ORDERS[(seed % TURN_ORDERS.len() as u64) as usize].to_vec();
        Self {
            steps,
            index: 0,
            held: 0,
        }
    }

    pub fn complete(&self) -> bool {
        self.index >= self.steps.len()
    }

    /// Status for the step we are currently waiting on.
    pub fn prompt(&self) -> Option<Status> {
        match self.steps.get(self.index).copied()? {
            -1 => Some(Status::TurnLeft),
            1 => Some(Status::TurnRight),
            _ => Some(Status::TurnCentre),
        }
    }

    /// Feed the observed yaw in degrees. Returns true when the pose advanced
    /// the sequence. A miss resets only the hold count — the user just keeps
    /// trying, and the sequence itself never resets.
    pub fn observe(&mut self, yaw: f32) -> bool {
        let Some(&want) = self.steps.get(self.index) else {
            return false;
        };
        let ok = match want {
            -1 => yaw < -12.0,
            1 => yaw > 12.0,
            _ => yaw.abs() < 8.0,
        };
        if !ok {
            self.held = 0;
            return false;
        }
        self.held += 1;
        if self.held >= TURN_HOLD_FRAMES {
            self.index += 1;
            self.held = 0;
            true
        } else {
            false
        }
    }
}

pub struct ScanContext<'a> {
    pub cfg: &'a Config,
    pub service: &'a str,
    pub user: &'a str,
    pub mode: Mode,
    pub label: &'a str,
    /// A read-only snapshot loaded by the broker. The scanner never opens the
    /// template store, the lockout file or the audit log itself.
    pub templates: &'a TemplateStore,
    /// The broker's lockout snapshot for this user. The scanner checks it
    /// against the lane it actually opened; the broker re-checks the reported
    /// lane before it grants anything.
    pub lockout: &'a Lockout,
}

/// What one scan observed. The scanner returns this over the private pipe;
/// the root broker decides the grant and performs every state write. Nothing
/// in here is a permission — `matched` is evidence the broker re-evaluates
/// against the lane policy.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Outcome {
    /// The verdict the pipeline reached. The broker may only make it more
    /// conservative (an `Ok` without a matching score becomes `Fail`).
    pub verdict: Verdict,
    pub best: f32,
    pub is_ir: bool,
    /// A scored face was below the threshold, so the broker may count a
    /// failure against the lockout.
    pub identity_fail: bool,
    /// Fused score of a completed match, the evidence for `Ok`/`StepUp`.
    pub matched: Option<f32>,
    /// Templates selected by an enrollment; the broker writes them.
    pub enrollment: Option<Enrollment>,
    /// Candidate enrollment on the private scanner socket only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_enrollment: Option<String>,
    /// The frame that unlocked, for optional template aging.
    pub age: Option<Ageing>,
    /// Non-sensitive camera description for `status.json`.
    pub camera: Option<serde_json::Value>,
}

impl Outcome {
    pub fn new(verdict: Verdict, best: f32, is_ir: bool) -> Self {
        Self {
            verdict,
            best,
            is_ir,
            identity_fail: false,
            matched: None,
            enrollment: None,
            candidate_enrollment: None,
            age: None,
            camera: None,
        }
    }
}

/// The templates an enrollment selected. Labels and embeddings only; no
/// image ever leaves the scanner.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Enrollment {
    pub templates: Vec<EnrollmentTemplate>,
    pub attention: Option<AttentionBaseline>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EnrollmentTemplate {
    pub label: String,
    pub embedding: Vec<f32>,
    pub quality: Option<f32>,
}

/// A successful frame offered for template aging. The broker applies it to
/// its own store; the scanner cannot change a template.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Ageing {
    pub embedding: Vec<f32>,
    pub quality: f32,
}

/// Everything the broker hands the scanner: one request plus the snapshot it
/// may read. The scanner has no path to the real state directory.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScanJob {
    pub mode: Mode,
    pub user: String,
    pub service: String,
    pub label: String,
    pub templates: TemplateStore,
    pub lockout: Lockout,
    /// Encoded candidate gallery for the feature-gated verification path.
    /// The broker decodes it for authorization; the scanner only measures.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_gallery: Option<String>,
}

/// What the scan accumulates for the broker. Not a decision: the broker
/// re-checks every grant and owns the lockout and template writes.
#[derive(Default)]
struct Report {
    best: f32,
    is_ir: bool,
    identity_fail: bool,
    camera: Option<serde_json::Value>,
}

/// Run one verification. Returns what was observed; only the broker may turn
/// an `Ok` into a grant. The pipeline itself writes no state.
pub fn run<C: Channel>(ctx: &ScanContext<'_>, channel: &mut C) -> Result<Outcome> {
    let cfg = ctx.cfg;
    let service = ctx.service;
    let store = ctx.templates;
    let mut report = Report::default();

    let product = if cfg!(feature = "omaface-compat") && crate::test_frame().is_none() {
        let (_, selected) = camera::product_cameras(cfg, false);
        let Some(selected) = selected else {
            return finish(channel, Verdict::Unavailable("no-camera".into()), &report);
        };
        if selected.info.is_ir != selected.info.preferred.is_ir_native() {
            return finish(
                channel,
                Verdict::Unavailable("camera-format".into()),
                &report,
            );
        }
        Some(selected)
    } else {
        None
    };
    let camera = match &product {
        Some(selected) => selected.info.clone(),
        None => match camera::pick(cfg) {
            Ok(c) => c,
            Err(e) => return finish(channel, Verdict::Unavailable(camera_reason(&e)), &report),
        },
    };
    let is_ir = camera.is_ir;
    let diagnostic = cfg!(feature = "omaface-compat") && ctx.mode == Mode::Test;
    report.is_ir = is_ir;
    if !is_ir
        && !cfg.rgb_fallback
        && (ctx.mode == Mode::Verify
            || cfg!(feature = "omaface-compat") && ctx.mode == Mode::Enroll)
    {
        return finish(channel, Verdict::Unavailable("ir-required".into()), &report);
    }

    let confirming = ctx.mode == Mode::Verify && cfg.needs_confirmation(service, is_ir);
    if ctx.mode == Mode::Verify {
        if store.matching(is_ir).next().is_none() {
            return finish(channel, Verdict::NoTemplate, &report);
        }
        if ctx.lockout.active(cfg, is_ir) {
            return finish(channel, Verdict::LockedOut, &report);
        }
        if confirming {
            match wait_for_choice(channel, cfg.timeout_choose_s)? {
                ChoiceOutcome::Face => {}
                ChoiceOutcome::Password => return finish(channel, Verdict::Cancelled, &report),
                ChoiceOutcome::Timeout => return finish(channel, Verdict::ChooseTimeout, &report),
                ChoiceOutcome::Cancel => return finish(channel, Verdict::Cancelled, &report),
            }
        }
    }

    // Open the camera before loading models: a closed shutter must fall back
    // without paying for ONNX setup or emitting STATUS scanning. The probe is
    // a few frames, not a scan: no face detection or embedding runs here.
    // Opt-in only: a write to the wrong control can hang a sensor. `auto`
    // (the default) is read-only diagnostics.
    let _ = emitter::apply_for_capture(&camera, &cfg.emitter);
    let profile = Profile::load_for(&camera);
    let mut covered_retries = 0u32;
    let mut capture = loop {
        let mut capture = match product
            .as_ref()
            .map_or_else(|| Capture::open(&camera), Capture::open_product)
        {
            Ok(c) => c,
            Err(Error::Busy(e)) => {
                // Another scan owns the camera. That is not a failed attempt:
                // the password prompt is the whole answer, and nothing counts
                // against the lockout.
                eprintln!("faceid: {e}");
                return finish(channel, Verdict::Busy, &report);
            }
            Err(e) => {
                eprintln!("faceid: {e}");
                return finish(channel, Verdict::Unavailable("camera".into()), &report);
            }
        };
        // Record the camera before the probe: a covered verdict still names
        // the device it could not see through.
        let (frame_width, frame_height) = capture.size();
        report.camera = Some(serde_json::json!({
            "profile": profile.as_ref().map(|p| p.key.clone()),
            "format": format!("{:?}", capture.format()),
            "width": frame_width,
            "height": frame_height,
            "ir": capture.is_ir(),
        }));
        if cfg.preflight_frames > 0 {
            match camera::probe_covered(&mut capture, cfg.preflight_frames) {
                Ok(Some(true)) => {
                    // A closed shutter is transient, not a failed face. During
                    // ask-first the dialog is still ours: tell it the camera
                    // is covered and wait for another click instead of ending
                    // the PAM conversation at the password.
                    drop(capture);
                    if may_retry_covered(confirming, covered_retries)
                        && (!cfg!(feature = "omaface-compat") || service == "polkit-1")
                    {
                        covered_retries += 1;
                        eprintln!(
                            "faceid: the camera view is dark (shutter closed or lens covered); asking again"
                        );
                        channel.emit(&Reply::Status(Status::Covered))?;
                        match wait_for_choice(channel, cfg.timeout_choose_s)? {
                            ChoiceOutcome::Face => continue,
                            ChoiceOutcome::Password => {
                                return finish(channel, Verdict::Cancelled, &report);
                            }
                            ChoiceOutcome::Timeout => {
                                return finish(channel, Verdict::ChooseTimeout, &report);
                            }
                            ChoiceOutcome::Cancel => {
                                return finish(channel, Verdict::Cancelled, &report);
                            }
                        }
                    }
                    eprintln!(
                        "faceid: the camera view is dark (shutter closed or lens covered); not scanning"
                    );
                    return finish(
                        channel,
                        Verdict::Unavailable("camera-covered".into()),
                        &report,
                    );
                }
                Ok(Some(false)) | Ok(None) => {}
                Err(e) => {
                    eprintln!("faceid: {e}");
                    return finish(channel, Verdict::Unavailable("camera".into()), &report);
                }
            }
        }
        break capture;
    };
    let ir_in_stream = capture.is_ir();
    if cfg!(feature = "omaface-compat") && ir_in_stream != is_ir {
        // Consent and template selection used the probed lane. A driver
        // negotiating a different kind must not silently change those rules.
        return finish(
            channel,
            Verdict::Unavailable("camera-format".into()),
            &report,
        );
    }
    let (frame_width, frame_height) = capture.size();

    let models = match ModelSet::open(&model_dir()) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("faceid: model unavailable: {e}");
            return finish(channel, Verdict::Unavailable("models".into()), &report);
        }
    };
    let mut models = models;
    let anchors = load_anchor_config();

    // The RGB lane is the weaker one: no depth, passive liveness only. If the
    // learned detector is switched on but its models are missing, unverified
    // or fail to load, do not fall back to the old heuristic silently — ask
    // for the password. Enrollment is exempt: it grants nothing.
    let pad_required = !ir_in_stream && cfg.rgb_pad && ctx.mode != Mode::Enroll;
    if pad_required && !models.has_pad() {
        eprintln!(
            "faceid: RGB anti-spoofing unavailable: {}",
            models.pad_error().unwrap_or("models not installed")
        );
        return finish(channel, Verdict::Unavailable("pad-models".into()), &report);
    }

    // attention=strict turns a mesh it cannot read into a rejection instead of
    // a fallback to head pose. Without the model that gate would silently
    // disappear, so refuse the scan rather than claim a check that is not
    // running. Enrollment is exempt: it grants nothing.
    if cfg.attention_strict && ctx.mode != Mode::Enroll && !models.has_attention() {
        eprintln!("faceid: attention=strict but the face-landmarker model is not installed");
        return finish(
            channel,
            Verdict::Unavailable("attention-model".into()),
            &report,
        );
    }

    // Best effort: a device without the UVC ROI controls scans exactly as
    // before. Never a reason to fail the scan.
    let mut metering = (cfg.roi_metering && profile.as_ref().is_none_or(|p| p.roi_metering))
        .then(|| Metering::open(&camera, frame_width, frame_height))
        .flatten();
    let min_face = caps::min_face_width(cfg.min_face_width, frame_width);
    let mut dark = match &profile {
        Some(p) if p.lit_mean > 0.0 => DarkFilter::with_level(p.lit_mean),
        _ => DarkFilter::new(),
    };
    let mut shutter = ShutterWatch::default();
    let mut last_face_seen = Instant::now();
    let mut search_step = 0u8;
    // The box of the last frame that matched, and the end of a stranger hold.
    // Both only ever *delay* a match; neither can grant one.
    let mut run_box: Option<Rect> = None;
    let mut stranger_until: Option<Instant> = None;

    channel.emit(&Reply::Status(Status::Scanning))?;

    let mut turns = (ctx.mode == Mode::Verify && cfg.head_turns && !ir_in_stream)
        .then(|| TurnChallenge::new(entropy_seed()));
    if let Some(t) = turns.as_ref()
        && let Some(prompt) = t.prompt()
    {
        channel.emit(&Reply::Status(prompt))?;
    }

    let deadline = Instant::now() + Duration::from_secs(scan_timeout(ctx) as u64);
    let required = if ir_in_stream {
        let floor = if cfg!(feature = "omaface-compat") && cfg.attention {
            3
        } else {
            1
        };
        cfg.match_frames.max(floor)
    } else {
        cfg.match_frames_rgb
    };
    let base_threshold = if ir_in_stream {
        cfg.threshold
    } else {
        cfg.threshold_rgb
    };
    let lane = Lane::of(service);
    let mut streak = 0u32;
    let mut pad_streak = 0u32;
    let mut saw_face = false;
    let mut saw_attention = false;
    // A match that cleared the convenience gate but not the lane's step-up
    // gate. The scan keeps looking for a stronger frame; if none arrives the
    // verdict is a password prompt, not a denial.
    let mut stepped_up: Option<&'static str> = None;
    // Only a face that was scored and rejected may count against the lockout.
    // A legitimate attention miss must never pause face unlock.
    let mut last_match: Option<Instant> = None;
    // Recent frames, oldest first. IR liveness compares against the oldest one
    // in this window; RGB liveness against the previous frame.
    let mut burst: Vec<Grey> = Vec::with_capacity(liveness::IR_BURST_WINDOW + 1);
    let mut samples: Vec<EnrollSample> = Vec::new();
    let mut attention_samples: Vec<AttentionSignals> = Vec::new();
    let mut poses_seen: BTreeSet<&'static str> = BTreeSet::new();
    let mut pose_counts = std::collections::BTreeMap::new();
    // The best few embeddings of this scan, with the quality of their frames.
    let mut fusion_buffer: Vec<(Vec<f32>, f32)> = Vec::new();
    // Enrollment prints a braille preview at most twice a second.
    let mut last_preview: Option<Instant> = None;

    while Instant::now() < deadline {
        match channel.poll() {
            Some(ChannelEvent::Cancel) | Some(ChannelEvent::Choice(Choice::Password)) => {
                return finish(channel, Verdict::Cancelled, &report);
            }
            _ => {}
        }
        let frame = match capture.next_frame() {
            Ok(f) => f,
            Err(e) => {
                eprintln!("faceid: {e}");
                return finish(channel, Verdict::Unavailable("camera".into()), &report);
            }
        };
        let grey = match frame.grey() {
            Ok(g) => g,
            Err(_) => continue,
        };
        let mean = dark::grid_mean(&grey);
        // Some IR sensors emit a nearly black frame between lit ones, and in
        // ambient light an "unlit" frame is not nearly black at all. The
        // filter compares against a rolling lit level instead of a fixed
        // floor, so the alternation is recognised either way. Running
        // detection on such a frame only burns CPU, and it must not break a
        // match streak that is still inside the continuity window.
        let rejected = ir_in_stream && dark.reject(mean);
        // A closed shutter has no usable frame, so there is nothing to wait
        // for. Give the exposure/emitter a moment, then fall back instead of
        // holding the lock screen for the whole scan timeout. A lit frame
        // resets the timer, so IR lit/unlit alternation cannot trip it.
        if shutter.observe(dark::dim_frame(mean) || rejected, Instant::now()) {
            eprintln!("faceid: the camera view stayed dark (shutter closed or lens covered)");
            return finish(
                channel,
                Verdict::Unavailable("camera-covered".into()),
                &report,
            );
        }
        if rejected {
            if !streak_alive(last_match) {
                streak = 0;
                pad_streak = 0;
                last_match = None;
            }
            channel.emit(&Reply::Status(Status::Frame {
                seen: 0,
                matched: streak,
            }))?;
            continue;
        }
        // Remember this frame before any branch can `continue`, so the next
        // iteration's liveness sees a continuous burst, not just matched ones.
        burst.push(grey.clone());
        if burst.len() > liveness::IR_BURST_WINDOW + 1 {
            burst.remove(0);
        }
        let history = &burst[..burst.len().saturating_sub(1)];
        let faces = match models.detect(&grey, &anchors) {
            Ok(f) => f,
            Err(e) => {
                eprintln!("faceid: {e}");
                return finish(channel, Verdict::Unavailable("models".into()), &report);
            }
        };

        // Metering is best effort and must never change a verdict. Follow a
        // single face; when the face is lost on a blown-out (or absurdly
        // small) region, step through two wider regions so a white blob
        // cannot capture the exposure.
        if let Some(m) = metering.as_mut() {
            if faces.len() == 1 {
                m.follow(faces[0].rect);
                last_face_seen = Instant::now();
                search_step = 0;
            } else if last_face_seen.elapsed() >= METER_SEARCH_AFTER && m.should_search(&grey) {
                search_step = if search_step >= 2 { 1 } else { search_step + 1 };
                m.search(search_step);
                last_face_seen = Instant::now();
            }
        }

        if cfg!(feature = "omaface-compat")
            && ctx.mode == Mode::Enroll
            && last_preview.is_none_or(|t| t.elapsed() >= Duration::from_millis(330))
        {
            let rect = faces.first().map(|face| face.rect);
            let art = crate::preview::frame(&grey, rect);
            channel.emit(&Reply::Status(Status::EnrollArt {
                face: rect.is_some(),
                rows: art,
            }))?;
            last_preview = Some(Instant::now());
        }
        // Two people in view. The frame can never count (the rule below), and
        // a face that is not the owner must not hand the run to the person
        // behind them the moment it flickers out of the detector. Score every
        // face large enough to be the person at the camera and hold matching
        // for a second when one of them is a stranger.
        if faces.len() >= 2 {
            let mut scored: Vec<(Rect, f32)> = Vec::with_capacity(faces.len());
            for f in &faces {
                if f.rect.w < min_face {
                    continue;
                }
                if let Some(score) = face_score(&mut models, store, &grey, f, ir_in_stream) {
                    scored.push((f.rect, score));
                }
            }
            if sees_a_stranger(&scored) {
                if stranger_until.is_none_or(|t| Instant::now() >= t) {
                    channel.emit(&Reply::Status(Status::Stranger))?;
                }
                stranger_until = Some(Instant::now() + STRANGER_HOLD);
                streak = 0;
                pad_streak = 0;
                last_match = None;
                run_box = None;
                // A stranger's vector must not sit in the median waiting for
                // the owner to come back.
                fusion_buffer.clear();
            }
        }

        // Exactly one face in view. A second person behind the user, or a
        // stranger's face that just left the frame, must not unlock.
        if faces.len() != 1 {
            // IR cameras on some laptops alternate lit frames with nearly
            // black ones. A blank frame means "no observation", not "the
            // person changed", so let a recent streak survive it. Expire it
            // after a short window so a face that left cannot pair with one
            // that appears much later.
            if !streak_alive(last_match) {
                streak = 0;
                pad_streak = 0;
                last_match = None;
            }
            channel.emit(&Reply::Status(Status::Frame {
                seen: faces.len() as u32,
                matched: streak,
            }))?;
            continue;
        }
        let face = &faces[0];
        if !cfg!(feature = "omaface-compat")
            && ctx.mode == Mode::Enroll
            && last_preview.is_none_or(|t| t.elapsed() >= Duration::from_millis(500))
        {
            last_preview = Some(Instant::now());
            let (x, y, w, h) = crate::preview::permille(
                face.rect.x,
                face.rect.y,
                face.rect.w,
                face.rect.h,
                frame_width,
                frame_height,
            );
            if w > 0 && h > 0 {
                channel.emit(&Reply::Status(Status::Preview { x, y, w, h }))?;
            }
        }
        if face.rect.w < min_face {
            if ctx.mode == Mode::Enroll {
                channel.emit(&Reply::Status(Status::Hint("closer".into())))?;
            }
            streak = 0;
            pad_streak = 0;
            last_match = None;
            continue;
        }
        saw_face = true;
        if diagnostic && store.matching(ir_in_stream).next().is_none() {
            channel.emit(&Reply::Status(Status::Frame {
                seen: 1,
                matched: 0,
            }))?;
            return finish(channel, Verdict::NoTemplate, &report);
        }
        if stranger_until.is_some_and(|t| Instant::now() < t) {
            // A second person was in view less than a second ago, and this
            // face may be them. A match now could be a match on a stranger.
            streak = 0;
            pad_streak = 0;
            last_match = None;
            run_box = None;
            channel.emit(&Reply::Status(Status::Stranger))?;
            continue;
        }

        if cfg.attention || ctx.mode != Mode::Verify {
            let att = liveness::attention(face, 28.0, 22.0);
            if !att.live {
                saw_attention = true;
                streak = 0;
                pad_streak = 0;
                last_match = None;
                channel.emit(&Reply::Status(Status::Attention))?;
                continue;
            }
        }

        // Eyes-open and gaze, when the optional landmarker is installed. A
        // low-confidence mesh is an unknown, not a rejection: the pose gate
        // above still applies. Gaze is only enforced against a personal
        // baseline gathered at enrollment. `attention_strict` opts into
        // rejecting both the unknown state and an unreadable frame.
        let mut frame_attention = None;
        let mut diagnostic_attention = if cfg.attention { "unknown" } else { "off" };
        if cfg.attention {
            match models.attention_signals(&grey, face) {
                Some(signals) => {
                    frame_attention = Some(signals);
                    if diagnostic {
                        diagnostic_attention = match attention::judge(
                            &signals,
                            store.attention.as_ref(),
                            cfg.attention_ear,
                            cfg.attention_gaze,
                        ) {
                            AttentionState::EyesClosed => "eyes",
                            AttentionState::GazeAway => "away",
                            AttentionState::Unknown => "unknown",
                            AttentionState::Ok => "ok",
                        };
                    }
                    if ctx.mode == Mode::Verify {
                        let state = attention::judge(
                            &signals,
                            store.attention.as_ref(),
                            cfg.attention_ear,
                            cfg.attention_gaze,
                        );
                        if attention_rejects(state, cfg.attention_strict) {
                            saw_attention = true;
                            streak = 0;
                            pad_streak = 0;
                            last_match = None;
                            channel.emit(&Reply::Status(Status::Attention))?;
                            continue;
                        }
                    }
                }
                None if cfg.attention_strict && ctx.mode == Mode::Verify => {
                    // The model loaded but this frame produced no usable
                    // mesh. Strict means that is a miss, not a free pass.
                    saw_attention = true;
                    streak = 0;
                    pad_streak = 0;
                    last_match = None;
                    channel.emit(&Reply::Status(Status::Attention))?;
                    continue;
                }
                None => {}
            }
        }

        if let Some(challenge) = turns.as_mut()
            && !challenge.complete()
        {
            let (yaw, _) = crate::geometry::head_pose(face);
            if challenge.observe(yaw)
                && let Some(prompt) = challenge.prompt()
            {
                channel.emit(&Reply::Status(prompt))?;
            }
            continue; // no matching frame counts until the sequence is done
        }

        let live = if ir_in_stream {
            liveness::ir_check_burst(&grey, face, history)
        } else {
            liveness::rgb_check(&grey, face, history.last())
        };
        if !live.live {
            // A rejected frame is otherwise invisible in the protocol: the
            // scan ends with a bare `RESULT fail` and no clue which physical
            // check said no. The reason is a stable token, not user data.
            channel.emit(&Reply::Status(Status::Liveness(live.reason.to_string())))?;
            streak = 0;
            pad_streak = 0;
            last_match = None;
            continue;
        }

        // Learned RGB anti-spoofing. Runs after the physical checks and before
        // the recognizer, so a spoofed frame never produces an embedding. A
        // low score is a liveness rejection, not an identity failure: it must
        // not count against the lockout.
        let mut pad_value = -1000;
        if pad_required {
            let rgb = match frame.rgb() {
                Ok(r) => r,
                Err(e) => {
                    eprintln!("faceid: {e}");
                    return finish(channel, Verdict::Unavailable("camera".into()), &report);
                }
            };
            let pad = match models.pad_live(&rgb, face) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("faceid: {e}");
                    return finish(channel, Verdict::Unavailable("pad-models".into()), &report);
                }
            };
            pad_value = (pad * 1000.0) as i32;
            channel.emit(&Reply::Status(Status::Pad(pad_value)))?;
            if pad < cfg.rgb_pad_threshold {
                channel.emit(&Reply::Status(Status::Liveness("pad".into())))?;
                streak = 0;
                pad_streak = 0;
                last_match = None;
                continue;
            }
            pad_streak += 1;
        }

        let crop = crate::geometry::align(&grey, face, models.align_size());
        let embedding = match models.embed(&crop) {
            Ok(e) => e,
            Err(_) => {
                streak = 0;
                pad_streak = 0;
                last_match = None;
                continue;
            }
        };

        if ctx.mode == Mode::Enroll {
            let (yaw, _) = crate::geometry::head_pose(face);
            let pose = pose_bucket(yaw, crate::geometry::head_pitch(face));
            let count = pose_counts.entry(pose).or_insert(0);
            if cfg!(feature = "omaface-compat") && *count >= 4 {
                continue;
            }
            *count += 1;
            let r = face.rect.clamp(grey.width, grey.height);
            let sharpness = grey.sharpness(
                r.x as u32,
                r.y as u32,
                (r.x + r.w) as u32,
                (r.y + r.h) as u32,
            );
            let quality = fusion::frame_quality(&grey, face, min_face);
            samples.push(EnrollSample {
                embedding,
                yaw,
                sharpness,
                quality,
            });
            // Calibrate only from frames that also passed liveness and produced
            // an embedding, so a blink or a bad crop cannot skew the baseline.
            if let Some(signals) = frame_attention {
                // Collect open-eye samples even if they are below the absolute
                // floor: the personal median is what makes a narrow-eyed user
                // pass. Near-zero EAR is a blink and is excluded.
                if signals.confidence >= 0.5 && signals.ear >= 0.05 {
                    attention_samples.push(signals);
                }
            }
            poses_seen.insert(pose);
            channel.emit(&Reply::Status(Status::Enroll {
                pose: pose.to_string(),
                filled: poses_seen.len() as u32,
                total: 5,
            }))?;
            if cfg!(feature = "omaface-compat") {
                if poses_seen.len() == 5 && pose_counts.get("centre").copied().unwrap_or(0) >= 4 {
                    break;
                }
            } else if samples.len() >= 12 {
                break;
            }
            continue;
        }

        let quality = fusion::frame_quality(&grey, face, min_face);
        if quality >= fusion::QUALITY_FLOOR {
            fusion_buffer.push((embedding.clone(), quality));
            let limit = cfg.fusion_frames as usize;
            if fusion_buffer.len() > limit {
                fusion_buffer.remove(0);
            }
        }
        let score = store
            .matching(ir_in_stream)
            .map(|t| t.score(&embedding))
            .fold(0.0f32, f32::max);
        report.best = report.best.max(score);
        channel.emit(&Reply::Status(Status::Score((score * 1000.0) as i32)))?;
        if diagnostic {
            channel.emit(&Reply::Status(Status::DiagnosticScore {
                score: (score * 1000.0).round() as i32,
                width: face.rect.w.round() as u32,
                attention: diagnostic_attention.into(),
                live: pad_value,
            }))?;
            if score >= base_threshold && !matches!(diagnostic_attention, "ok" | "off") {
                saw_attention = true;
                streak = 0;
                pad_streak = 0;
                last_match = None;
                fusion_buffer.clear();
                channel.emit(&Reply::Status(Status::Attention))?;
                continue;
            }
        }
        if score >= base_threshold {
            // A different face appearing where the owner's was must not
            // continue the run, even if it happens to score above the
            // threshold. The limit is a third of the face width; normal head
            // movement between two consecutive frames stays well inside it.
            if streak_alive(last_match)
                && let Some(prev) = run_box
                && jumped(prev, face.rect)
            {
                streak = 0;
                pad_streak = 0;
                fusion_buffer.clear();
            }
            streak += 1;
            run_box = Some(face.rect);
            last_match = Some(Instant::now());
            channel.emit(&Reply::Status(Status::Frame {
                seen: 1,
                matched: streak,
            }))?;
            if ctx.mode == Mode::Test && !diagnostic && (!pad_required || pad_streak >= PAD_STREAK)
            {
                let mut out = finish(channel, Verdict::Ok, &report)?;
                out.matched = Some(score);
                return Ok(out);
            }
            if streak >= required && (!pad_required || pad_streak >= PAD_STREAK) {
                // The final score comes from the median of the best frames,
                // not the last one. Every frame in the streak already passed
                // the threshold, so a fused vector below it is a reason to
                // keep looking, never a failure.
                let verdict_score =
                    fused_score(store, ir_in_stream, &fusion_buffer, cfg.fusion_frames)
                        .unwrap_or(score);
                if verdict_score < base_threshold {
                    continue;
                }
                match policy::evaluate(
                    lane,
                    cfg,
                    ir_in_stream,
                    MatchEvidence::new(verdict_score, 0),
                ) {
                    Decision::Allow => {
                        // The broker clears the lockout, migrates a plaintext
                        // store and ages the centroid; the scanner only
                        // reports what it saw.
                        let mut out = finish(channel, Verdict::Ok, &report)?;
                        out.matched = Some(verdict_score);
                        out.age = Some(Ageing { embedding, quality });
                        return Ok(out);
                    }
                    Decision::StepUp => {
                        let reason = if lane == Lane::Polkit && cfg.polkit_step_up {
                            "step-up"
                        } else {
                            "threshold"
                        };
                        if stepped_up.is_none() {
                            channel.emit(&Reply::Status(Status::Policy {
                                lane: lane.name().into(),
                                reason: reason.into(),
                            }))?;
                        }
                        stepped_up = Some(reason);
                        // A forced polkit step-up cannot be improved by more
                        // frames; a threshold miss might be, so keep looking.
                        if lane == Lane::Polkit && cfg.polkit_step_up {
                            let mut out = finish(channel, Verdict::StepUp, &report)?;
                            out.matched = Some(verdict_score);
                            return Ok(out);
                        }
                    }
                    Decision::Refuse => {}
                }
            }
        } else {
            streak = 0;
            pad_streak = 0;
            last_match = None;
            fusion_buffer.clear();
            report.identity_fail = true;
            channel.emit(&Reply::Status(Status::NoMatch))?;
        }
    }

    if ctx.mode == Mode::Enroll {
        if cfg!(feature = "omaface-compat") {
            if pose_counts.get("centre").copied().unwrap_or(0) < 4 {
                return finish(
                    channel,
                    Verdict::Unavailable("enroll-centre".into()),
                    &report,
                );
            }
            if poses_seen.len() < 3 {
                return finish(
                    channel,
                    Verdict::Unavailable("enroll-motion".into()),
                    &report,
                );
            }
        }
        let templates = select_enrollment_templates(&samples);
        if samples.len() >= 4 && !templates.is_empty() {
            if !store.can_add_group(ir_in_stream, ctx.label) {
                eprintln!(
                    "faceid: three appearances are already enrolled for this camera; \
                     remove one with `faceid remove <label>` first"
                );
                return finish(
                    channel,
                    Verdict::Unavailable("appearance-limit".into()),
                    &report,
                );
            }
            let mut out = finish(channel, Verdict::Enrolled, &report)?;
            out.enrollment = Some(Enrollment {
                templates: templates
                    .iter()
                    .enumerate()
                    .map(|(i, sample)| EnrollmentTemplate {
                        label: if i == 0 {
                            ctx.label.to_string()
                        } else {
                            format!("{}~{}", ctx.label, i + 1)
                        },
                        embedding: sample.embedding.clone(),
                        quality: Some(sample.quality),
                    })
                    .collect(),
                attention: AttentionBaseline::from_samples(&attention_samples),
            });
            return Ok(out);
        }
        return finish(channel, Verdict::Timeout, &report);
    }

    if diagnostic {
        let verdict = if store.matching(ir_in_stream).next().is_none() && !saw_face {
            Verdict::Unavailable("not-enrolled no-face-seen".into())
        } else if saw_attention {
            Verdict::Attention
        } else if saw_face {
            Verdict::Fail
        } else {
            Verdict::Timeout
        };
        return finish(channel, verdict, &report);
    }
    if ctx.mode == Mode::Test {
        return finish(channel, Verdict::Fail, &report);
    }

    // A face that cleared the convenience gate but not the privileged one is
    // a password prompt, never a failure that counts against the lockout.
    if let Some(_reason) = stepped_up {
        return finish(channel, Verdict::StepUp, &report);
    }

    // The broker counts a failure only when this flag is set; an attention
    // miss, a partial face, a liveness failure or a dark room must not
    // punish the user.
    let verdict = if saw_attention {
        Verdict::Attention
    } else if saw_face {
        Verdict::Fail
    } else {
        Verdict::Timeout
    };
    finish(channel, verdict, &report)
}

fn finish<C: Channel>(channel: &mut C, verdict: Verdict, report: &Report) -> Result<Outcome> {
    channel.emit(&Reply::Verdict(verdict.clone()))?;
    let mut out = Outcome::new(verdict, report.best, report.is_ir);
    out.identity_fail = report.identity_fail;
    out.camera = report.camera.clone();
    Ok(out)
}

/// How recently a matched frame must have arrived for a single dropped or
/// nearly-black frame not to reset the `match_frames` counter.
const MATCH_STREAK_WINDOW: Duration = Duration::from_millis(1200);

/// A face scoring below this on a multi-face frame is a stranger. It is
/// below the RGB lane's threshold, so such a face could never unlock.
const STRANGER_SCORE: f32 = 0.40;

/// How long a stranger in view pauses matching after they leave the detector.
const STRANGER_HOLD: Duration = Duration::from_secs(1);

/// Two boxes this similar are the same person reported twice, not two people.
const SAME_PLACE_IOU: f32 = 0.5;

/// How long a face may be missing before the metering region is widened in
/// search of a usable exposure. Long enough not to fight a blink or a turn,
/// short enough that an over-exposed face at arm's length is recovered inside
/// the lock-screen timeout.
const METER_SEARCH_AFTER: Duration = Duration::from_millis(1200);

/// Whether the face centre moved more than a third of its width since the
/// last matched frame. A settling box or a small head movement stays inside
/// that; a different face taking the owner's place does not.
fn jumped(prev: Rect, next: Rect) -> bool {
    let (px, py) = (prev.x + prev.w / 2.0, prev.y + prev.h / 2.0);
    let (cx, cy) = (next.x + next.w / 2.0, next.y + next.h / 2.0);
    (cx - px).hypot(cy - py) > prev.w.max(next.w) / 3.0
}

/// Score one face against the enrolled templates, for the stranger check.
/// `None` means the face could not be embedded; an unknown face never sets
/// the hold, because a model error must not delay a real user.
fn face_score(
    models: &mut ModelSet,
    store: &TemplateStore,
    grey: &Grey,
    face: &Face,
    ir: bool,
) -> Option<f32> {
    let crop = crate::geometry::align(grey, face, models.align_size());
    let embedding = models.embed(&crop).ok()?;
    Some(
        store
            .matching(ir)
            .map(|t| crate::geometry::cosine(&embedding, &t.embedding))
            .fold(0.0f32, f32::max),
    )
}

/// Which of the five enrollment poses a frame shows. The larger angle wins,
/// so a turned and tilted head counts once; ±12° is the dead zone around
/// centre. Guidance only: no security decision uses this.
fn pose_bucket(yaw: f32, pitch: f32) -> &'static str {
    if yaw.abs() >= pitch.abs() {
        if yaw < -12.0 {
            "left"
        } else if yaw > 12.0 {
            "right"
        } else {
            "centre"
        }
    } else if pitch > 12.0 {
        "up"
    } else if pitch < -12.0 {
        "down"
    } else {
        "centre"
    }
}

/// How far an aged centroid may drift from the enrolled vector, in cosine
/// distance. Below any lane's threshold by a wide margin, so a drifting
/// centroid can never turn an impostor into a match. Applied by the broker.
pub const AGING_MAX_DISTANCE: f32 = 0.05;

/// Score the fused embedding against every template in the lane. `None` when
/// fusion is off (`limit <= 1`) or there is nothing usable to fuse.
fn fused_score(
    store: &TemplateStore,
    ir: bool,
    samples: &[(Vec<f32>, f32)],
    limit: u32,
) -> Option<f32> {
    if limit <= 1 {
        return None;
    }
    let fused = fusion::fuse(samples, limit as usize)?;
    Some(
        store
            .matching(ir)
            .map(|t| t.score(&fused))
            .fold(0.0f32, f32::max),
    )
}

/// Whether an attention verdict must reject the frame. Closed eyes and a
/// visible look-away always do; an unreadable mesh only in strict mode, where
/// the caller opted out of the head-pose fallback.
fn attention_rejects(state: AttentionState, strict: bool) -> bool {
    match state {
        AttentionState::EyesClosed | AttentionState::GazeAway => true,
        AttentionState::Unknown => strict,
        AttentionState::Ok => false,
    }
}

/// Whether a frame with two or more scored faces shows someone who is not the
/// owner. A low score on a box that sits on top of another face is the owner
/// reported twice (or their box settling), not a second person.
fn sees_a_stranger(scored: &[(Rect, f32)]) -> bool {
    if scored.len() < 2 {
        return false;
    }
    scored.iter().enumerate().any(|(i, (rect, score))| {
        *score < STRANGER_SCORE
            && !scored
                .iter()
                .enumerate()
                .any(|(j, (other, _))| i != j && rect.iou(other) >= SAME_PLACE_IOU)
    })
}

/// Consecutive RGB frames that must clear the learned anti-spoofing gate
/// before a match can count. Eight frames is a fraction of a second at a
/// webcam's frame rate and much longer than any single lucky photo frame.
const PAD_STREAK: u32 = 8;

fn streak_alive(last_match: Option<Instant>) -> bool {
    last_match.is_some_and(|t| t.elapsed() <= MATCH_STREAK_WINDOW)
}

fn scan_timeout(ctx: &ScanContext<'_>) -> u32 {
    match ctx.mode {
        Mode::Verify => ctx.cfg.timeout_for(ctx.service),
        Mode::Test if cfg!(feature = "omaface-compat") => 8,
        Mode::Test => 15,
        Mode::Enroll if cfg!(feature = "omaface-compat") => 45,
        Mode::Enroll => 20,
    }
}

/// One accepted enrollment frame. Enrollment keeps the embedding, the head
/// yaw it was taken at and a blur score, then chooses one sharp sample per
/// pose bucket. Averaging a frontal and a turned frame into one vector used to
/// produce a template that matched neither well.
#[derive(Debug, Clone)]
struct EnrollSample {
    embedding: Vec<f32>,
    yaw: f32,
    sharpness: f32,
    quality: f32,
}

/// Up to three templates: left, centre and right. The store's scorer already
/// takes the maximum over templates, so more than one appearance can only
/// help — and each is a real observation rather than a blurred average.
fn select_enrollment_templates(samples: &[EnrollSample]) -> Vec<&EnrollSample> {
    let usable: Vec<&EnrollSample> = samples
        .iter()
        .filter(|s| s.yaw.is_finite() && s.yaw.abs() <= 30.0 && !s.embedding.is_empty())
        .collect();
    // If every frame was taken at an extreme angle, keep the sharpest overall
    // rather than failing enrollment that otherwise saw a good face.
    let source: Vec<&EnrollSample> = if usable.is_empty() {
        samples.iter().filter(|s| !s.embedding.is_empty()).collect()
    } else {
        usable
    };
    let mut best: [Option<&EnrollSample>; 3] = [None, None, None];
    for sample in source {
        let bucket = if sample.yaw < -12.0 {
            0
        } else if sample.yaw > 12.0 {
            2
        } else {
            1
        };
        match best[bucket] {
            Some(current) if current.sharpness >= sample.sharpness => {}
            _ => best[bucket] = Some(sample),
        }
    }
    best.iter().flatten().copied().collect()
}

/// A challenge order must not be predictable from the clock. `/dev/urandom`
/// is read without a dependency; the fallback still mixes the pid and a
/// monotonic component, which is strictly better than the old sub-second bits.
fn entropy_seed() -> u64 {
    use std::io::Read;
    if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
        let mut bytes = [0u8; 8];
        if f.read_exact(&mut bytes).is_ok() {
            return u64::from_le_bytes(bytes);
        }
    }
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    nanos ^ ((std::process::id() as u64) << 32) ^ 0x9E37_79B9_7F4A_7C15
}

fn load_anchor_config() -> AnchorConfig {
    let path = model_dir().join("yunet.json");
    std::fs::read_to_string(path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

fn camera_reason(e: &Error) -> String {
    let text = e.to_string();
    if text.contains("no IR camera") {
        "no-ir-camera".into()
    } else if text.contains("not found") || text.contains("no camera found") {
        "no-camera".into()
    } else {
        "camera".into()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChoiceOutcome {
    Face,
    Password,
    Timeout,
    Cancel,
}

/// Extra asks a covered camera may trigger during ask-first. Each retry waits
/// for a fresh click, so this bounds dialog churn rather than polling.
const COVERED_RETRIES: u32 = 2;

/// A dark frame during ask-first is not a failed face: the dialog is still
/// ours, so it can say "Camera covered" and wait for the shutter to open.
/// The lock screen, sudo and an unconfirmed polkit attempt have no such
/// prompt, so there the dark frame is the password fallback.
pub fn may_retry_covered(confirming: bool, retries: u32) -> bool {
    confirming && retries < COVERED_RETRIES
}

/// Ask the dialog for a face-or-password choice. Shared by the product
/// pipeline and the candidate verification path so both wait identically.
pub fn wait_for_choice<C: Channel>(channel: &mut C, seconds: u32) -> Result<ChoiceOutcome> {
    // The answer only travels over the socket: the PAM helper creates the
    // consent slot (it has the capabilities to hand it to the user), reads the
    // dialog's answer and relays it as a CHOICE request. This service is
    // sandboxed without capabilities, so it must never create or replace that
    // slot itself.
    channel.emit(&Reply::Status(Status::Choose))?;
    let deadline = Instant::now() + Duration::from_secs(seconds as u64);
    while Instant::now() < deadline {
        match channel.poll() {
            Some(ChannelEvent::Choice(Choice::Face)) => return Ok(ChoiceOutcome::Face),
            Some(ChannelEvent::Choice(Choice::Password)) => return Ok(ChoiceOutcome::Password),
            Some(ChannelEvent::Cancel) => return Ok(ChoiceOutcome::Cancel),
            None => std::thread::sleep(Duration::from_millis(25)),
        }
    }
    Ok(ChoiceOutcome::Timeout)
}

/// Camera details for `faceid cameras` / the settings overlay.
pub fn camera_report(cfg: &Config) -> Result<(Vec<CameraInfo>, Option<CameraInfo>)> {
    let all = camera::enumerate()?;
    let chosen = camera::pick(cfg).ok();
    Ok((all, chosen))
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fake {
        replies: Vec<Reply>,
        events: Vec<ChannelEvent>,
    }
    impl Channel for Fake {
        fn emit(&mut self, reply: &Reply) -> Result<()> {
            self.replies.push(reply.clone());
            Ok(())
        }
        fn poll(&mut self) -> Option<ChannelEvent> {
            if self.events.is_empty() {
                None
            } else {
                Some(self.events.remove(0))
            }
        }
    }

    #[test]
    fn a_job_without_a_candidate_gallery_keeps_the_old_wire_shape() {
        let job = ScanJob {
            mode: Mode::Verify,
            user: "u".into(),
            service: "polkit-1".into(),
            label: String::new(),
            templates: TemplateStore::default(),
            lockout: Lockout::default(),
            candidate_gallery: None,
        };
        let json = serde_json::to_string(&job).unwrap();
        assert!(!json.contains("candidate_gallery"), "{json}");
        let old: ScanJob = serde_json::from_str(&json).unwrap();
        assert_eq!(old.candidate_gallery, None);
        let job = ScanJob {
            candidate_gallery: Some("{}".into()),
            ..job
        };
        let json = serde_json::to_string(&job).unwrap();
        assert!(json.contains(r#""candidate_gallery":"{}""#), "{json}");
    }

    #[test]
    fn a_covered_camera_only_reasks_while_the_dialog_waits() {
        assert!(may_retry_covered(true, 0));
        assert!(may_retry_covered(true, COVERED_RETRIES - 1));
        assert!(!may_retry_covered(true, COVERED_RETRIES));
        assert!(!may_retry_covered(false, 0), "no dialog, no second ask");
    }

    #[test]
    fn a_fourth_appearance_is_refused_but_re_enrolling_is_not() {
        let mut store = TemplateStore::default();
        assert!(store.can_add_group(true, "default"));
        store.add("default", vec![1.0], true);
        store.add("glasses", vec![1.0], true);
        store.add("hat", vec![1.0], true);
        assert!(
            store.can_add_group(true, "default"),
            "re-enroll is a replace"
        );
        assert!(!store.can_add_group(true, "beard"));
        assert!(
            store.can_add_group(false, "beard"),
            "lanes count separately"
        );
    }

    #[test]
    fn enrollment_poses_cover_five_buckets() {
        assert_eq!(pose_bucket(0.0, 0.0), "centre");
        assert_eq!(pose_bucket(-20.0, 5.0), "left");
        assert_eq!(pose_bucket(20.0, 5.0), "right");
        assert_eq!(pose_bucket(5.0, 20.0), "up");
        assert_eq!(pose_bucket(5.0, -20.0), "down");
        assert_eq!(
            pose_bucket(8.0, -8.0),
            "centre",
            "small moves are not a pose"
        );
    }

    #[test]
    fn fusion_scores_the_median_not_the_last_frame() {
        let mut store = TemplateStore::default();
        store.add("default", vec![1.0, 0.0, 0.0], true);
        let samples = vec![
            (vec![0.99, 0.10, 0.0], 0.9),
            (vec![0.98, -0.10, 0.0], 0.8),
            (vec![-0.40, 0.90, 0.0], 0.1), // a blurred outlier
        ];
        let fused = fused_score(&store, true, &samples, 3).unwrap();
        assert!(fused > 0.99, "the outlier must not drag the score: {fused}");
        assert!(
            fused_score(&store, true, &samples, 1).is_none(),
            "fusion_frames=1 keeps the old single-frame path"
        );
        assert_eq!(
            fused_score(&store, false, &samples, 3),
            Some(0.0),
            "an IR template never scores an RGB scan"
        );
        let impostor: Vec<(Vec<f32>, f32)> = (0..3).map(|_| (vec![0.0, 1.0, 0.0], 1.0)).collect();
        assert!(
            fused_score(&store, true, &impostor, 3).unwrap() < 0.40,
            "fusion cannot lift an impostor over the gate"
        );
    }

    #[test]
    fn strict_attention_rejects_an_unreadable_mesh() {
        assert!(attention_rejects(AttentionState::EyesClosed, false));
        assert!(attention_rejects(AttentionState::GazeAway, false));
        // Advisory attention degrades to head pose; strict does not.
        assert!(!attention_rejects(AttentionState::Unknown, false));
        assert!(attention_rejects(AttentionState::Unknown, true));
        assert!(!attention_rejects(AttentionState::Ok, true));
    }

    #[test]
    fn turn_challenge_requires_the_whole_sequence_and_a_held_pose() {
        let mut c = TurnChallenge::new(1);
        assert!(!c.complete());
        assert!(c.prompt().is_some());
        for _ in 0..3 {
            let yaw = match c.prompt() {
                Some(Status::TurnLeft) => -20.0,
                Some(Status::TurnRight) => 20.0,
                Some(Status::TurnCentre) => 0.0,
                _ => 0.0,
            };
            // One frame is not enough: the pose must be held, and a wrong
            // frame resets the hold without resetting the sequence.
            assert!(!c.observe(yaw));
            let wrong = if yaw > 0.0 { -20.0 } else { 20.0 };
            assert!(!c.observe(wrong));
            assert!(!c.observe(yaw));
            assert!(c.observe(yaw));
        }
        assert!(c.complete());
        assert!(c.prompt().is_none());
    }

    #[test]
    fn turn_challenge_has_six_orders_and_uses_each_pose_once() {
        let mut seen = std::collections::BTreeSet::new();
        for seed in 0..6 {
            let c = TurnChallenge::new(seed);
            let mut sorted = c.steps.clone();
            sorted.sort_unstable();
            assert_eq!(sorted, vec![-1, 0, 1]);
            seen.insert(c.steps.clone());
        }
        assert_eq!(seen.len(), 6, "every permutation must be reachable");
    }

    #[test]
    fn enrollment_picks_the_sharpest_frame_per_pose() {
        let s = |yaw: f32, sharpness: f32, v: f32| EnrollSample {
            embedding: vec![v, 0.0],
            yaw,
            sharpness,
            quality: fusion::quality(sharpness, 140.0, yaw, 70.0),
        };
        let samples = vec![
            s(0.0, 10.0, 1.0),
            s(2.0, 50.0, 2.0),   // sharper centre wins
            s(-20.0, 30.0, 3.0), // left
            s(25.0, 20.0, 4.0),  // right
            s(45.0, 99.0, 5.0),  // too far turned: ignored
        ];
        let chosen = select_enrollment_templates(&samples);
        assert_eq!(chosen.len(), 3);
        assert_eq!(chosen[0].embedding, vec![3.0, 0.0]);
        assert_eq!(chosen[1].embedding, vec![2.0, 0.0]);
        assert_eq!(chosen[2].embedding, vec![4.0, 0.0]);
        assert!(
            chosen[1].quality > chosen[0].quality,
            "quality travels with the sample"
        );
        // Fewer than four samples still selects, but `run` refuses to save.
        assert_eq!(select_enrollment_templates(&samples[1..2]).len(), 1);
    }

    #[test]
    fn choice_wait_obeys_timeout_and_answers() {
        let mut ch = Fake {
            replies: vec![],
            events: vec![],
        };
        // A zero-second timeout still emits STATUS choose first.
        assert_eq!(wait_for_choice(&mut ch, 0).unwrap(), ChoiceOutcome::Timeout);
        assert_eq!(ch.replies, vec![Reply::Status(Status::Choose)]);

        let mut ch = Fake {
            replies: vec![],
            events: vec![ChannelEvent::Choice(Choice::Password)],
        };
        assert_eq!(
            wait_for_choice(&mut ch, 5).unwrap(),
            ChoiceOutcome::Password
        );
    }

    #[test]
    fn dropped_frames_keep_a_recent_match_but_not_an_old_one() {
        assert!(!streak_alive(None));
        assert!(streak_alive(Some(Instant::now())));
        assert!(!streak_alive(Some(
            Instant::now() - MATCH_STREAK_WINDOW - Duration::from_millis(1)
        )));
    }

    #[test]
    fn a_stranger_holds_matching_only_when_a_second_person_is_there() {
        let owner = Rect {
            x: 200.0,
            y: 150.0,
            w: 120.0,
            h: 120.0,
        };
        let stranger = Rect {
            x: 420.0,
            y: 160.0,
            w: 110.0,
            h: 110.0,
        };
        // One face is never a stranger hold, however low it scores: that is
        // the owner looking away, and it must not delay their next frame.
        assert!(!sees_a_stranger(&[(owner, 0.20)]));
        // Owner + someone else who does not match.
        assert!(sees_a_stranger(&[(owner, 0.82), (stranger, 0.18)]));
        // Two unrecognised faces are still two people.
        assert!(sees_a_stranger(&[(owner, 0.20), (stranger, 0.18)]));
        // Owner + their own box settling: the same place, not a second person.
        let settling = Rect {
            x: 204.0,
            y: 152.0,
            w: 124.0,
            h: 118.0,
        };
        assert!(!sees_a_stranger(&[(owner, 0.82), (settling, 0.55)]));
        // A low-scoring box that overlaps the owner is not "somewhere else".
        let overlapping = Rect {
            x: 230.0,
            y: 160.0,
            w: 120.0,
            h: 120.0,
        };
        assert!(!sees_a_stranger(&[(owner, 0.82), (overlapping, 0.10)]));
    }

    #[test]
    fn a_jump_of_more_than_a_third_of_the_face_width_breaks_the_run() {
        let a = Rect {
            x: 200.0,
            y: 150.0,
            w: 120.0,
            h: 120.0,
        };
        // Exposure settling: a few pixels.
        assert!(!jumped(
            a,
            Rect {
                x: 206.0,
                y: 153.0,
                w: 121.0,
                h: 119.0
            }
        ));
        // Exactly a third is still the same run; past it is a new face.
        assert!(!jumped(
            a,
            Rect {
                x: 240.0,
                y: 150.0,
                w: 120.0,
                h: 120.0
            }
        ));
        assert!(jumped(
            a,
            Rect {
                x: 241.0,
                y: 150.0,
                w: 120.0,
                h: 120.0
            }
        ));
        // Diagonal movement counts too.
        assert!(jumped(
            a,
            Rect {
                x: 235.0,
                y: 180.0,
                w: 120.0,
                h: 120.0
            }
        ));
    }

    #[test]
    fn camera_failures_map_to_stable_reasons() {
        assert_eq!(
            camera_reason(&Error::Camera("no IR camera found".into())),
            "no-ir-camera"
        );
        assert_eq!(
            camera_reason(&Error::Camera("configured camera /dev/x not found".into())),
            "no-camera"
        );
        assert_eq!(
            camera_reason(&Error::Camera("mmap stream: busy".into())),
            "camera"
        );
    }
}
