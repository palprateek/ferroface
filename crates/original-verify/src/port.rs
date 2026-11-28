//! Original scanner verification decisions, driven by timestamped frames.
//! The caller owns capture, consent, fallback, and durable strike updates.

mod challenge;
mod models;

pub use models::VerificationModels;
pub use omaface_original_attention::{Assessment, Verdict};
pub use omaface_original_scorer::Camera;

use challenge::{Challenge, Progress};
use omaface_original_frame::Frame;
use omaface_original_recognition::{Detection, Face};
use omaface_original_scorer::Match;
use std::time::Duration;

#[cfg(test)]
mod oracle;

const STRANGER: f64 = 0.40;
const HOLD: Duration = Duration::from_secs(1);

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub camera: Camera,
    pub timeout: Duration,
    pub threshold: f64,
    pub min_face_width: u32,
    pub match_frames: u8,
    pub attention: bool,
    pub head_turns: bool,
    pub diagnostic: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidConfig,
    Models,
}

impl Config {
    pub fn min_width(self, capture_width: usize) -> f32 {
        let width = if capture_width == 0 {
            640
        } else {
            capture_width
        };
        ((u64::from(self.min_face_width).saturating_mul(width as u64) / 640).max(30)) as f32
    }

    fn needed(self) -> u8 {
        match (self.camera, self.attention) {
            (Camera::Rgb, _) => 8,
            (Camera::Ir, true) => self.match_frames.max(3),
            (Camera::Ir, false) => self.match_frames,
        }
    }
}

/// Measurements are requested lazily, in the original order. Production
/// wiring uses `VerificationModels`; the oracle supplies scripted readings.
pub trait Measurements {
    fn camera(&self) -> Camera;
    fn enrolled(&self) -> bool;
    fn detect(&mut self, frame: &Frame, count_width: f32) -> Result<Detection, Error>;
    fn identity(&mut self, frame: &Frame, face: &Face) -> Result<Match, Error>;
    fn attention(
        &mut self,
        frame: &Frame,
        face: &Face,
        appearance: Option<usize>,
    ) -> Result<Assessment, Error>;
    fn live(&mut self, frame: &Frame, face: &Face) -> Result<f32, Error>;
    fn attention_and_live(
        &mut self,
        frame: &Frame,
        face: &Face,
        appearance: Option<usize>,
    ) -> Result<(Assessment, f32), Error> {
        let assessment = self.attention(frame, face, appearance)?;
        let live = self.live(frame, face)?;
        Ok((assessment, live))
    }
}

pub enum Input<'a> {
    /// Already passed the camera's exposure/dark-frame qualification.
    Frame(&'a Frame),
    /// Capture failed or the frame was unsuitable; it does not reset a streak.
    Unusable,
    Password,
    Disconnected,
    Deadline,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    NoFace,
    NoMatch,
    Face,
    Attention,
    NotLive,
    TurnLeft,
    TurnRight,
    TurnBack,
    Scanning,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LivenessFailure {
    Spoof,
    Wrong,
    Slow,
    Early,
    Lost,
    Identity,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    Match,
    Declined,
    Gone,
    Models,
    NotEnrolled,
    NotEnrolledNoFace,
    Timeout,
    Crowd,
    Unsettled,
    Attention,
    Rejected,
    Liveness(LivenessFailure),
}

impl Outcome {
    /// Result body for the scanner protocol, if the client is still present.
    pub fn result(self) -> Option<&'static str> {
        use LivenessFailure::*;
        Some(match self {
            Self::Match => "ok",
            Self::Declined => "declined",
            Self::Gone => return None,
            Self::Models => "error models",
            Self::NotEnrolled => "unavailable not-enrolled",
            Self::NotEnrolledNoFace => "unavailable not-enrolled no-face-seen",
            Self::Timeout => "timeout",
            Self::Crowd => "timeout crowd",
            Self::Unsettled => "timeout unsettled",
            Self::Attention => "attention",
            Self::Rejected => "fail",
            Self::Liveness(Spoof) => "fail liveness spoof",
            Self::Liveness(Wrong) => "fail liveness wrong",
            Self::Liveness(Slow) => "fail liveness slow",
            Self::Liveness(Early) => "fail liveness early",
            Self::Liveness(Lost) => "fail liveness lost",
            Self::Liveness(Identity) => "fail liveness identity",
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Strike {
    Unchanged,
    Clear,
    Add { sticky: bool },
}

#[derive(Clone, Copy, Debug)]
pub struct Diagnostic {
    pub score: f64,
    pub width: f32,
    pub attention: Option<Verdict>,
    pub live: Option<f32>,
    pub gaze: [f32; 2],
    pub eyes: f32,
}

#[derive(Default, Debug)]
pub struct Update {
    pub status: Option<Status>,
    pub diagnostic: Option<Diagnostic>,
    /// Largest detection (or its absence) on a qualified pre-challenge frame.
    /// The camera can meter before the next dequeue, even if this face was
    /// too small, out of view, or part of a crowd.
    pub metering: Option<MeteringTarget>,
    /// The score of this update's identity call, when one ran. The broker
    /// needs it as evidence for a completed match; the worker only logs it.
    pub score: Option<f64>,
    pub finished: Option<(Outcome, Strike)>,
}

#[derive(Clone, Copy, Debug)]
pub enum MeteringTarget {
    Face(Face),
    Search,
}

pub struct Scan {
    cfg: Config,
    last_time: Duration,
    status: Status,
    streak: u8,
    rejected: bool,
    inattentive: u64,
    not_live: u64,
    crowd: Option<Duration>,
    stranger: Option<(Duration, [f32; 4])>,
    last_box: [f32; 4],
    last_eyes: f32,
    last_gaze: [f32; 2],
    challenge: Option<Challenge>,
    finished: bool,
}

impl Scan {
    /// The active challenge has its own deadlines after the initial match.
    pub fn in_challenge(&self) -> bool {
        self.challenge.is_some() && !self.finished
    }

    pub fn new(cfg: Config) -> Result<Self, Error> {
        if !(0.30..=0.95).contains(&cfg.threshold)
            || !(30..=300).contains(&cfg.min_face_width)
            || !(1..=5).contains(&cfg.match_frames)
            || cfg.timeout.is_zero()
        {
            return Err(Error::InvalidConfig);
        }
        Ok(Self {
            cfg,
            last_time: Duration::ZERO,
            status: Status::Scanning,
            streak: 0,
            rejected: false,
            inattentive: 0,
            not_live: 0,
            crowd: None,
            stranger: None,
            last_box: [0.0; 4],
            last_eyes: 0.0,
            last_gaze: [0.0; 2],
            challenge: None,
            finished: false,
        })
    }

    /// `at` is elapsed from scan start; `width` is the negotiated capture width.
    /// Terminal effects are returned once, so replaying a terminal input cannot
    /// apply duplicate strikes. Each `Scan` belongs to one request.
    pub fn observe(
        &mut self,
        at: Duration,
        width: usize,
        input: Input<'_>,
        models: &mut impl Measurements,
    ) -> Update {
        self.advance(at, width, input, models, &mut |bytes| {
            getrandom::fill(bytes).is_ok()
        })
    }

    fn advance(
        &mut self,
        at: Duration,
        width: usize,
        input: Input<'_>,
        models: &mut impl Measurements,
        entropy: &mut impl FnMut(&mut [u8]) -> bool,
    ) -> Update {
        let mut out = Update::default();
        if self.finished {
            return out;
        }
        let result = self.step(at, width, input, models, entropy, &mut out);
        if let Some(outcome) = result.unwrap_or(Some(Outcome::Models)) {
            self.finished = true;
            let strike = match (self.cfg.diagnostic, outcome) {
                (false, Outcome::Match) => Strike::Clear,
                (false, Outcome::Rejected | Outcome::Liveness(_)) => Strike::Add {
                    sticky: self.cfg.camera == Camera::Rgb,
                },
                _ => Strike::Unchanged,
            };
            out.finished = Some((outcome, strike));
        }
        out
    }

    fn step(
        &mut self,
        at: Duration,
        width: usize,
        input: Input<'_>,
        models: &mut impl Measurements,
        entropy: &mut impl FnMut(&mut [u8]) -> bool,
        out: &mut Update,
    ) -> Result<Option<Outcome>, Error> {
        match input {
            Input::Disconnected => return Ok(Some(Outcome::Gone)),
            Input::Password => return Ok(Some(Outcome::Declined)),
            _ => {}
        }
        if at < self.last_time || models.camera() != self.cfg.camera {
            return Err(Error::Models);
        }
        self.last_time = at;
        if !self.cfg.diagnostic && !models.enrolled() {
            return Ok(Some(Outcome::NotEnrolled));
        }
        let min_width = self.cfg.min_width(width);
        if let Some(challenge) = &mut self.challenge {
            let progress = challenge.observe(at, min_width, input, models, entropy)?;
            return Ok(match progress {
                Progress::Wait => None,
                Progress::Prompt(status) => {
                    out.status = Some(status);
                    None
                }
                Progress::End(Outcome::Match) => {
                    out.status = Some(Status::Scanning);
                    out.score = challenge.score();
                    Some(Outcome::Match)
                }
                Progress::End(outcome) => Some(outcome),
            });
        }
        if at >= self.cfg.timeout || matches!(input, Input::Deadline) {
            return Ok(Some(self.expired(models.enrolled())));
        }
        let Input::Frame(frame) = input else {
            return Ok(None);
        };
        let found = models.detect(frame, min_width)?;
        out.metering = Some(
            found
                .largest
                .map_or(MeteringTarget::Search, MeteringTarget::Face),
        );
        let Some(face) = found
            .largest
            .filter(|face| face.bounds[2] >= min_width && face_in_view(face, frame.size()))
        else {
            self.streak = 0;
            self.set_status(out, Status::NoFace);
            return Ok(None);
        };
        if found.count > 1 {
            self.streak = 0;
            self.crowd = Some(at);
            self.set_status(out, Status::NoMatch);
            return Ok(None);
        }
        let bounds = face.bounds;
        if self.streak > 0 && moved(bounds, self.last_box) {
            self.streak = 0;
        }
        self.last_box = bounds;
        if !models.enrolled() {
            self.set_status(out, Status::Face);
            return Ok(Some(Outcome::NotEnrolled));
        }
        let Match { score, appearance } = models.identity(frame, &face)?;
        if !score.is_finite() {
            return Err(Error::Models);
        }
        out.score = Some(score);
        let record_assessment =
            |state: &mut Self, assessment: Assessment| -> Result<Verdict, Error> {
                if assessment.eyes.is_some_and(|v| !v.is_finite())
                    || assessment
                        .gaze
                        .is_some_and(|v| !v.iter().all(|v| v.is_finite()))
                {
                    return Err(Error::Models);
                }
                state.last_eyes = assessment.eyes.unwrap_or(state.last_eyes);
                state.last_gaze = assessment.gaze.unwrap_or(state.last_gaze);
                Ok(assessment.verdict)
            };
        let (attention, live) = if score >= self.cfg.threshold || self.cfg.diagnostic {
            if self.cfg.attention && self.cfg.camera == Camera::Rgb {
                let (assessment, live) = models.attention_and_live(frame, &face, appearance)?;
                let verdict = record_assessment(self, assessment)?;
                if !(0.0..=1.0).contains(&live) {
                    return Err(Error::Models);
                }
                (Some(verdict), Some(live))
            } else {
                let attention = if self.cfg.attention {
                    // The original scorer uses slot zero when every score is -1.
                    let assessment = models.attention(frame, &face, appearance)?;
                    Some(record_assessment(self, assessment)?)
                } else {
                    None
                };
                let live = if self.cfg.camera == Camera::Rgb {
                    let live = models.live(frame, &face)?;
                    if !(0.0..=1.0).contains(&live) {
                        return Err(Error::Models);
                    }
                    Some(live)
                } else {
                    None
                };
                (attention, live)
            }
        } else {
            (None, None)
        };
        if self.cfg.diagnostic {
            out.diagnostic = Some(Diagnostic {
                score,
                width: bounds[2],
                attention,
                live,
                gaze: self.last_gaze,
                eyes: self.last_eyes,
            });
        }
        if score < self.cfg.threshold {
            self.rejected = true;
            self.streak = 0;
            if score < STRANGER {
                self.stranger = Some((at, bounds));
            }
            self.set_status(out, Status::NoMatch);
        } else if self.crowd.is_some_and(|then| at - then < HOLD)
            || self
                .stranger
                .is_some_and(|(then, old)| at - then < HOLD && moved(bounds, old))
        {
            self.streak = 0;
            self.set_status(out, Status::NoMatch);
        } else if let Some(verdict) = attention.filter(|v| *v != Verdict::Attentive) {
            if verdict != Verdict::GazeAway {
                self.streak = 0;
            }
            self.inattentive = self.inattentive.saturating_add(1);
            self.set_status(out, Status::Attention);
        } else if live.is_some_and(|v| v < omaface_original_attention::RgbLiveness::THRESHOLD) {
            self.streak = 0;
            self.not_live = self.not_live.saturating_add(1);
            self.set_status(out, Status::NotLive);
        } else {
            self.streak += 1;
            if self.streak < self.cfg.needed() {
                self.set_status(out, Status::Face);
            } else if self.cfg.camera == Camera::Rgb && self.cfg.head_turns {
                let Some(challenge) = Challenge::begin(at, face, self.cfg.threshold, entropy)?
                else {
                    return Ok(Some(Outcome::Liveness(LivenessFailure::Lost)));
                };
                self.challenge = Some(challenge);
            } else {
                return Ok(Some(Outcome::Match));
            }
        }
        Ok(None)
    }

    fn set_status(&mut self, out: &mut Update, status: Status) {
        if self.status != status {
            self.status = status;
            out.status = Some(status);
        }
    }

    fn expired(&self, enrolled: bool) -> Outcome {
        if self.cfg.camera == Camera::Rgb
            && self.not_live >= u64::from(self.cfg.needed())
            && self.not_live > self.inattentive
        {
            Outcome::Liveness(LivenessFailure::Spoof)
        } else if self.inattentive > 0 {
            Outcome::Attention
        } else if self.rejected {
            Outcome::Rejected
        } else if self.crowd.is_some() {
            Outcome::Crowd
        } else if !enrolled {
            Outcome::NotEnrolledNoFace
        } else {
            Outcome::Timeout
        }
    }
}

fn separation([x, y, w, h]: [f32; 4], [u, v, p, q]: [f32; 4]) -> f32 {
    (x + w / 2.0 - (u + p / 2.0)).hypot(y + h / 2.0 - (v + q / 2.0))
}

fn moved(a: [f32; 4], b: [f32; 4]) -> bool {
    separation(a, b) > b[2] / 3.0
}

pub fn face_in_view(face: &Face, (width, height): (usize, usize)) -> bool {
    let [x, y, w, _] = face.bounds;
    let mouth = face.landmarks[3][1].max(face.landmarks[4][1]);
    x >= 8.0 && y >= 8.0 && x + w <= width as f32 - 8.0 && mouth <= height as f32 - 8.0
}
