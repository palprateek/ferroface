//! Candidate capture and verification inside the unprivileged `scan` process.
//!
//! Feature-gated (`candidate-scanner`). The broker still loads the gallery,
//! authorizes the result and owns every state write; this module only mirrors
//! the donor pre-scan order and drives the candidate scanner.

use std::io;
use std::path::Path;
use std::time::Duration;

use faceid_core::camera::product_cameras;
use faceid_core::caps::Profile;
use faceid_core::config::Config;
use faceid_core::pipeline::{
    Channel as ProductChannel, ChannelEvent, ChoiceOutcome, Mode, Outcome, ScanJob,
    may_retry_covered, wait_for_choice,
};
use faceid_core::protocol::{Choice, Reply, Status as ProductStatus, Verdict};
use faceid_core::{Error, Result};
use omafaze_candidate_scanner::camera::{Source, V4lCapture};
use omafaze_candidate_scanner::{
    AttentionVerdict, Camera, Channel as CandidateChannel, Config as DonorConfig, Control,
    Error as CandidateError, Event, Gallery, LivenessFailure, Outcome as DonorOutcome,
    Status as DonorStatus, Stop, Verification, enroll, lanes, verify_scored,
};

/// Return observations or a capture; only the broker authorizes or writes it.
pub fn run(job: &ScanJob, cfg: &Config, channel: &mut impl ProductChannel) -> Result<Outcome> {
    let enrolling = job.mode == Mode::Enroll;
    let snapshot = job.candidate_gallery.as_deref();
    if !enrolling && snapshot.is_none() {
        return Err(Error::Protocol("candidate job without a gallery".into()));
    }

    let (_, selected) = product_cameras(cfg, false);
    let Some(selected) = selected else {
        return Ok(finish(
            Verdict::Unavailable("no-camera".into()),
            false,
            None,
        ));
    };
    let is_ir = selected.info.is_ir;
    if !is_ir && !cfg.rgb_fallback {
        return Ok(finish(
            Verdict::Unavailable("ir-required".into()),
            is_ir,
            None,
        ));
    }
    let camera = if is_ir { Camera::Ir } else { Camera::Rgb };
    if let Some(snapshot) = snapshot {
        let gallery_lanes = lanes(snapshot.as_bytes())
            .map_err(|_| Error::Protocol("candidate gallery is invalid".into()))?;
        if !gallery_lanes.has(camera) {
            return Ok(finish(Verdict::NoTemplate, is_ir, None));
        }
        if job.mode == Mode::Verify && job.lockout.active(cfg, is_ir) {
            return Ok(finish(Verdict::LockedOut, is_ir, None));
        }
    }

    let confirming = job.mode == Mode::Verify && cfg.needs_confirmation(&job.service, is_ir);
    if confirming {
        match wait_for_choice(channel, cfg.timeout_choose_s)? {
            ChoiceOutcome::Face => {}
            ChoiceOutcome::Password | ChoiceOutcome::Cancel => {
                return Ok(finish(Verdict::Cancelled, is_ir, None));
            }
            ChoiceOutcome::Timeout => {
                return Ok(finish(Verdict::ChooseTimeout, is_ir, None));
            }
        }
    }

    let _ = faceid_core::emitter::apply_for_capture(&selected.info, &cfg.emitter);
    let profile = Profile::load_for(&selected.info);
    let mut donor = donor_config(cfg, &job.service, camera);
    if job.mode == Mode::Test {
        donor.timeout = Duration::from_secs(8);
        donor.diagnostic = true;
        donor.head_turns = false;
    }
    let model_dir = faceid_core::model_dir();

    let mut covered = 0;
    loop {
        let source = match V4lCapture::open(cfg) {
            Ok(source) => source,
            Err(error) => return Ok(error_outcome(error, is_ir, None)),
        };
        // The device may have changed between enumeration and open. The lane
        // was checked against the gallery before consent; re-check it now.
        if source.lane() != camera {
            return Ok(finish(Verdict::Unavailable("camera".into()), is_ir, None));
        }
        let (width, height) = source.size();
        let report = serde_json::json!({
            "profile": profile.as_ref().map(|p| p.key.clone()),
            "format": format!("{:?}", source.format()),
            "width": width,
            "height": height,
            "ir": is_ir,
        });

        if enrolling {
            channel.emit(&Reply::Status(ProductStatus::Scanning))?;
            let mut adapter = Adapter { inner: channel };
            return match enroll(
                source,
                cfg.preflight_frames,
                donor,
                &model_dir,
                &mut adapter,
            ) {
                Ok(capture) => {
                    let invalid = || Error::Protocol("invalid candidate capture".into());
                    let mut gallery = Gallery::default();
                    gallery
                        .append(capture, "Capture", "pending")
                        .map_err(|_| invalid())?;
                    let encoded = gallery.encode().map_err(|_| invalid())?;
                    let mut outcome = finish(Verdict::Enrolled, is_ir, Some(report));
                    outcome.candidate_enrollment =
                        Some(String::from_utf8(encoded).map_err(|_| invalid())?);
                    Ok(outcome)
                }
                Err(error) => Ok(error_outcome(error, is_ir, Some(report))),
            };
        }

        let snapshot =
            snapshot.ok_or_else(|| Error::Protocol("candidate gallery missing".into()))?;
        let result = {
            let mut adapter = Adapter { inner: channel };
            verify_scored(
                source,
                cfg.preflight_frames,
                donor,
                snapshot.as_bytes(),
                &model_dir,
                &mut adapter,
            )
        };
        match result {
            Ok(verification) => return Ok(map_outcome(verification, is_ir, Some(report))),
            Err(CandidateError::Stopped(Stop::Covered))
                if may_retry_covered(confirming, covered) && job.service == "polkit-1" =>
            {
                covered += 1;
                channel.emit(&Reply::Status(ProductStatus::Covered))?;
                match wait_for_choice(channel, cfg.timeout_choose_s)? {
                    ChoiceOutcome::Face => continue,
                    ChoiceOutcome::Password | ChoiceOutcome::Cancel => {
                        return Ok(finish(Verdict::Cancelled, is_ir, Some(report)));
                    }
                    ChoiceOutcome::Timeout => {
                        return Ok(finish(Verdict::ChooseTimeout, is_ir, Some(report)));
                    }
                }
            }
            Err(error) => return Ok(error_outcome(error, is_ir, Some(report))),
        }
    }
}

fn donor_config(cfg: &Config, service: &str, camera: Camera) -> DonorConfig {
    DonorConfig {
        camera,
        timeout: Duration::from_secs(u64::from(cfg.timeout_for(service))),
        threshold: f64::from(if camera == Camera::Ir {
            cfg.threshold
        } else {
            cfg.threshold_rgb
        }),
        min_face_width: cfg.min_face_width,
        // The donor needs 8 RGB frames regardless; its `match_frames` field
        // only tunes the IR lane. Keep it inside the donor's accepted range.
        match_frames: cfg.match_frames.clamp(1, 5) as u8,
        attention: cfg.attention,
        head_turns: cfg.head_turns,
        diagnostic: false,
    }
}

pub(crate) fn check_models(dir: &Path) -> Result<()> {
    // RGB with attention loads all candidate models, including RGB PAD.
    let mut cfg = donor_config(&Config::default(), "omafaze-test", Camera::Rgb);
    cfg.attention = true;
    omafaze_candidate_scanner::check_models(dir, cfg)
        .map_err(|_| Error::Model("candidate scanner models failed to load".into()))
}

fn finish(verdict: Verdict, is_ir: bool, camera: Option<serde_json::Value>) -> Outcome {
    let mut outcome = Outcome::new(verdict, 0.0, is_ir);
    outcome.camera = camera;
    outcome
}

fn error_outcome(error: CandidateError, is_ir: bool, camera: Option<serde_json::Value>) -> Outcome {
    let verdict = match error {
        CandidateError::Camera(faceid_core::Error::Busy(e)) => {
            eprintln!("faceid: {e}");
            Verdict::Busy
        }
        CandidateError::Camera(e) => {
            eprintln!("faceid: {e}");
            Verdict::Unavailable("camera".into())
        }
        CandidateError::Stopped(Stop::Covered) => Verdict::Unavailable("camera-covered".into()),
        CandidateError::Stopped(Stop::Declined | Stop::Cancelled) => Verdict::Cancelled,
        CandidateError::NoCamera => Verdict::Unavailable("camera".into()),
        CandidateError::Models => Verdict::Unavailable("models".into()),
        CandidateError::Gallery(_) => Verdict::Unavailable("candidate-gallery".into()),
        CandidateError::InvalidConfig => Verdict::Unavailable("config".into()),
        CandidateError::Enrollment(error) => {
            let reason = match error.text() {
                "not enough head movement captured, try again" => "enroll-motion",
                _ => "enroll-centre",
            };
            Verdict::Unavailable(reason.into())
        }
        CandidateError::Io(_) => Verdict::Unavailable("scanner".into()),
    };
    finish(verdict, is_ir, camera)
}

fn map_outcome(
    verification: Verification,
    is_ir: bool,
    camera: Option<serde_json::Value>,
) -> Outcome {
    let (verdict, identity_fail, matched) = match verification.outcome {
        DonorOutcome::Match => match verification.score.filter(|s| s.is_finite()) {
            Some(score) => (Verdict::Ok, false, Some(score as f32)),
            // The broker would reject an Ok without evidence; fail closed
            // here and never count it against the lockout.
            None => (Verdict::Fail, false, None),
        },
        DonorOutcome::Rejected | DonorOutcome::Liveness(LivenessFailure::Identity) => {
            (Verdict::Fail, true, None)
        }
        DonorOutcome::Liveness(_) => (Verdict::Fail, false, None),
        DonorOutcome::Declined | DonorOutcome::Gone => (Verdict::Cancelled, false, None),
        DonorOutcome::Models => (Verdict::Unavailable("models".into()), false, None),
        DonorOutcome::NotEnrolled => (Verdict::NoTemplate, false, None),
        DonorOutcome::NotEnrolledNoFace => (
            Verdict::Unavailable("not-enrolled no-face-seen".into()),
            false,
            None,
        ),
        DonorOutcome::Timeout | DonorOutcome::Crowd | DonorOutcome::Unsettled => {
            (Verdict::Timeout, false, None)
        }
        DonorOutcome::Attention => (Verdict::Attention, false, None),
    };
    let best = verification
        .score
        .filter(|s| s.is_finite())
        .map_or(0.0, |s| s as f32);
    let mut outcome = Outcome::new(verdict, best, is_ir);
    outcome.identity_fail = identity_fail;
    outcome.matched = matched;
    outcome.camera = camera;
    outcome
}

fn map_status(status: DonorStatus) -> ProductStatus {
    match status {
        DonorStatus::NoFace => ProductStatus::Frame {
            seen: 0,
            matched: 0,
        },
        DonorStatus::Face => ProductStatus::Frame {
            seen: 1,
            matched: 0,
        },
        DonorStatus::NoMatch => ProductStatus::NoMatch,
        DonorStatus::Attention => ProductStatus::Attention,
        DonorStatus::NotLive => ProductStatus::Liveness("pad".into()),
        DonorStatus::TurnLeft => ProductStatus::TurnLeft,
        DonorStatus::TurnRight => ProductStatus::TurnRight,
        DonorStatus::TurnBack => ProductStatus::TurnCentre,
        DonorStatus::Scanning => ProductStatus::Scanning,
    }
}

/// Translate the candidate channel onto the product wire channel. The broker
/// relays statuses and decides what the client sees; verdicts never travel
/// from here.
struct Adapter<'a, C: ProductChannel> {
    inner: &'a mut C,
}

impl<C: ProductChannel> Adapter<'_, C> {
    fn emit(&mut self, status: ProductStatus) -> io::Result<()> {
        self.inner
            .emit(&Reply::Status(status))
            .map_err(|e| io::Error::other(e.to_string()))
    }
}

impl<C: ProductChannel> CandidateChannel for Adapter<'_, C> {
    fn poll(&mut self) -> Control {
        match self.inner.poll() {
            Some(ChannelEvent::Choice(Choice::Face)) => Control::Continue,
            Some(ChannelEvent::Choice(Choice::Password)) => Control::Password,
            Some(ChannelEvent::Cancel) => Control::Cancel,
            None => Control::Continue,
        }
    }

    fn update(&mut self, event: Event) -> io::Result<()> {
        let update = match event {
            Event::Verify(update) => update,
            Event::Enroll(progress) => {
                let filled = progress
                    .filled
                    .iter()
                    .enumerate()
                    .fold(0, |mask, (i, &filled)| mask | (u32::from(filled) << i));
                return self.emit(ProductStatus::CandidateEnroll {
                    face: progress.face,
                    filled,
                    frontal: progress.frontal as u32,
                    hint: progress.hint.text().to_owned(),
                });
            }
        };
        if let Some(score) = update.score {
            self.emit(ProductStatus::Score((score * 1000.0).round() as i32))?;
        }
        if let Some(status) = update.status {
            self.emit(map_status(status))?;
        }
        if let Some(diag) = update.diagnostic {
            let attention = match diag.attention {
                Some(AttentionVerdict::Attentive) => "ok",
                Some(AttentionVerdict::HeadTurned) => "head",
                Some(AttentionVerdict::EyesClosed) => "eyes",
                Some(AttentionVerdict::EyesUnconfirmed) => "unknown",
                Some(AttentionVerdict::GazeAway) => "away",
                None => "off",
            };
            self.emit(ProductStatus::DiagnosticScore {
                score: (diag.score * 1000.0).round() as i32,
                width: diag.width.round() as u32,
                attention: attention.into(),
                live: (diag.live.unwrap_or(0.0) * 1000.0).round() as i32,
            })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn verification(outcome: DonorOutcome, score: Option<f64>) -> Verification {
        Verification {
            outcome,
            strike: omafaze_candidate_scanner::Strike::Unchanged,
            score,
        }
    }

    #[test]
    fn a_match_needs_a_finite_score() {
        let matched = map_outcome(verification(DonorOutcome::Match, Some(0.82)), true, None);
        assert_eq!(matched.verdict, Verdict::Ok);
        assert_eq!(matched.matched, Some(0.82));
        assert!(!matched.identity_fail);

        let unscored = map_outcome(verification(DonorOutcome::Match, None), true, None);
        assert_eq!(unscored.verdict, Verdict::Fail);
        assert_eq!(unscored.matched, None);
        assert!(!unscored.identity_fail);
    }

    #[test]
    fn only_identity_failures_count_against_the_lockout() {
        assert!(map_outcome(verification(DonorOutcome::Rejected, None), true, None).identity_fail);
        assert!(
            map_outcome(
                verification(DonorOutcome::Liveness(LivenessFailure::Identity), None),
                true,
                None
            )
            .identity_fail
        );
        for outcome in [
            DonorOutcome::Liveness(LivenessFailure::Spoof),
            DonorOutcome::Timeout,
            DonorOutcome::Crowd,
            DonorOutcome::Attention,
            DonorOutcome::Declined,
        ] {
            assert!(
                !map_outcome(verification(outcome, None), true, None).identity_fail,
                "{outcome:?} must not count",
            );
        }
    }

    #[test]
    fn terminal_verdicts_keep_their_product_meaning() {
        let cases = [
            (DonorOutcome::Declined, Verdict::Cancelled),
            (DonorOutcome::Gone, Verdict::Cancelled),
            (DonorOutcome::Models, Verdict::Unavailable("models".into())),
            (DonorOutcome::NotEnrolled, Verdict::NoTemplate),
            (DonorOutcome::Timeout, Verdict::Timeout),
            (DonorOutcome::Unsettled, Verdict::Timeout),
            (DonorOutcome::Attention, Verdict::Attention),
        ];
        for (donor, product) in cases {
            assert_eq!(
                map_outcome(verification(donor, None), true, None).verdict,
                product
            );
        }
    }

    #[test]
    fn statuses_translate_to_the_compat_tokens() {
        assert_eq!(
            map_status(DonorStatus::NoFace),
            ProductStatus::Frame {
                seen: 0,
                matched: 0
            }
        );
        assert_eq!(
            map_status(DonorStatus::Face),
            ProductStatus::Frame {
                seen: 1,
                matched: 0
            }
        );
        assert_eq!(map_status(DonorStatus::NoMatch), ProductStatus::NoMatch);
        assert_eq!(
            map_status(DonorStatus::NotLive),
            ProductStatus::Liveness("pad".into())
        );
        assert_eq!(map_status(DonorStatus::TurnBack), ProductStatus::TurnCentre);
        assert_eq!(map_status(DonorStatus::Scanning), ProductStatus::Scanning);
    }
}
