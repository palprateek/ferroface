//! A separate scanner worker and its broker-owned candidate gallery.

pub mod broker;
pub mod camera;
pub mod mesh_eyes;
mod metering;

use camera::{CAPTURE_WAIT, Frames, Qualification, Read, Source};
pub use omafaze_original_attention::Verdict as AttentionVerdict;
use omafaze_original_attention::{Attention, Lane, head_pose};
pub use omafaze_original_enrollment::{Capture, Gallery, GalleryError, SEGMENTS};
use omafaze_original_enrollment::{
    Enrollment, EnrollmentError, EyeReading, Observation, Pose, Progress,
};
use omafaze_original_frame::Frame;
use omafaze_original_recognition::{Face, Recognition, shared_cpu_environment};
pub use omafaze_original_verify::{Camera, Config, LivenessFailure, Outcome, Status, Strike};
use omafaze_original_verify::{
    Input, Measurements, MeteringTarget, Scan, Update, VerificationModels,
};
use ort::environment::Environment;
use std::{cell::Cell, path::Path, sync::Mutex, time::Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Control {
    Continue,
    Password,
    Cancel,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stop {
    Covered,
    Declined,
    Cancelled,
}

impl Control {
    fn stop(self) -> Option<Stop> {
        match self {
            Self::Continue => None,
            Self::Password => Some(Stop::Declined),
            Self::Cancel => Some(Stop::Cancelled),
        }
    }
}

#[derive(Debug)]
pub enum Error {
    InvalidConfig,
    NoCamera,
    Camera(faceid_core::Error),
    Gallery(GalleryError),
    Stopped(Stop),
    Models,
    Enrollment(EnrollmentError),
    Io(std::io::Error),
}

pub trait Channel {
    fn poll(&mut self) -> Control;
    fn update(&mut self, update: Event) -> std::io::Result<()>;
}

#[derive(Debug)]
pub enum Event {
    Verify(Update),
    Enroll(Progress),
}

pub fn check_models(model_dir: &Path, cfg: Config) -> Result<(), Error> {
    let env = inference_runtime()?;
    VerificationModels::open(&env, model_dir, cfg, &Gallery::default())
        .map(|_| ())
        .map_err(|_| Error::Models)
}

/// The worker receives a validated gallery snapshot only. The return value
/// is a proposal; the broker decides what may reach the client or disk.
pub fn verify(
    source: impl Source,
    preflight_frames: u32,
    cfg: Config,
    snapshot: &[u8],
    model_dir: &Path,
    channel: &mut impl Channel,
) -> Result<(Outcome, Strike), Error> {
    verify_scored(source, preflight_frames, cfg, snapshot, model_dir, channel)
        .map(|v| (v.outcome, v.strike))
}

/// Like [`verify`], but also returns the last finite identity score. The
/// product broker needs that score as evidence for a completed match.
pub fn verify_scored(
    source: impl Source,
    preflight_frames: u32,
    cfg: Config,
    snapshot: &[u8],
    model_dir: &Path,
    channel: &mut impl Channel,
) -> Result<Verification, Error> {
    verify_inner(
        source,
        preflight_frames,
        cfg,
        snapshot,
        model_dir,
        channel,
        false,
    )
}

/// Opt-in, isolated evaluation of the independent RGB eyelid veto.
pub fn verify_with_mesh_eyes(
    source: impl Source,
    preflight_frames: u32,
    cfg: Config,
    snapshot: &[u8],
    model_dir: &Path,
    channel: &mut impl Channel,
) -> Result<(Outcome, Strike), Error> {
    if cfg.camera != Camera::Rgb || !cfg.attention {
        return Err(Error::InvalidConfig);
    }
    verify_inner(
        source,
        preflight_frames,
        cfg,
        snapshot,
        model_dir,
        channel,
        true,
    )
    .map(|result| (result.outcome, result.strike))
}

fn verify_inner(
    source: impl Source,
    preflight_frames: u32,
    cfg: Config,
    snapshot: &[u8],
    model_dir: &Path,
    channel: &mut impl Channel,
    require_mesh: bool,
) -> Result<Verification, Error> {
    let gallery = Gallery::decode(snapshot).map_err(Error::Gallery)?;
    check_control(channel)?;
    if !cfg.diagnostic
        && !gallery
            .appearances()
            .iter()
            .any(|a| a.camera() == cfg.camera)
    {
        return Ok(Verification {
            outcome: Outcome::NotEnrolled,
            strike: Strike::Unchanged,
            score: None,
        });
    }
    verify_with(source, preflight_frames, cfg, channel, || {
        let env = inference_runtime()?;
        if require_mesh {
            let (models, mut mesh) = std::thread::scope(|scope| {
                let h_e =
                    scope.spawn(|| mesh_eyes::MeshEyes::open(&env, model_dir).ok_or(Error::Models));
                let models = VerificationModels::open(&env, model_dir, cfg, &gallery)
                    .map_err(|_| Error::Models);
                let mesh = h_e.join().map_err(|_| Error::Models)?;
                Ok::<_, Error>((models?, mesh?))
            })?;
            Ok(models.with_eye_confirmation(move |frame, face| mesh.confirms(frame, face)))
        } else {
            VerificationModels::open(&env, model_dir, cfg, &gallery).map_err(|_| Error::Models)
        }
    })
}

/// What one verification observed. The score is the last finite identity
/// score; it is evidence, not a permission.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Verification {
    pub outcome: Outcome,
    pub strike: Strike,
    pub score: Option<f64>,
}

/// Which camera lanes an encoded gallery can verify. The broker decodes the
/// snapshot it sends, so a compromised scanner cannot claim a lane the
/// gallery does not contain.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Lanes {
    pub ir: bool,
    pub rgb: bool,
}

impl Lanes {
    pub fn has(self, camera: Camera) -> bool {
        match camera {
            Camera::Ir => self.ir,
            Camera::Rgb => self.rgb,
        }
    }
}

pub fn lanes(snapshot: &[u8]) -> Result<Lanes, Error> {
    let gallery = Gallery::decode(snapshot).map_err(Error::Gallery)?;
    let mut lanes = Lanes::default();
    for appearance in gallery.appearances() {
        match appearance.camera() {
            Camera::Ir => lanes.ir = true,
            Camera::Rgb => lanes.rgb = true,
        }
    }
    Ok(lanes)
}

fn verify_with<M: Measurements>(
    source: impl Source,
    preflight_frames: u32,
    cfg: Config,
    channel: &mut impl Channel,
    load: impl FnOnce() -> Result<M, Error>,
) -> Result<Verification, Error> {
    let mut scan = Scan::new(cfg).map_err(|_| Error::InvalidConfig)?;
    let mut frames = Frames::new(source)?;
    if frames.lane() != cfg.camera {
        return Err(Error::InvalidConfig);
    }
    preflight(&mut frames, preflight_frames, channel)?;
    let width = frames.source.width();
    let mut models = load()?;
    if !cfg.diagnostic && !models.enrolled() {
        check_control(channel)?;
        return Ok(Verification {
            outcome: Outcome::NotEnrolled,
            strike: Strike::Unchanged,
            score: None,
        });
    }
    channel
        .update(Event::Verify(Update {
            status: Some(Status::Scanning),
            ..Update::default()
        }))
        .map_err(Error::Io)?;
    let start = Instant::now();
    let mut qualification = Qualification::default();
    let mut last_score = None;
    loop {
        check_control(channel)?;
        let packet = if scan.in_challenge() {
            frames.read(CAPTURE_WAIT)?
        } else {
            let remaining = cfg.timeout.saturating_sub(start.elapsed());
            if remaining.is_zero() {
                Read::Deadline
            } else {
                frames.read_until(remaining)?
            }
        };
        check_control(channel)?;
        let input = match &packet {
            Read::Frame(frame) if qualification.usable(frame, cfg.camera) => Input::Frame(frame),
            Read::Frame(_) | Read::Unusable => Input::Unusable,
            Read::End | Read::Deadline => Input::Deadline,
        };
        let mut update = scan.observe(start.elapsed(), width, input, &mut models);
        check_control(channel)?;
        if let (Read::Frame(frame), Some(target)) = (&packet, update.metering.take()) {
            let face = match target {
                MeteringTarget::Face(face) => Some(face),
                MeteringTarget::Search => None,
            };
            frames.source.meter_frame(frame, face);
        }
        let finished = update.finished.take();
        if let Some(score) = update.score {
            last_score = Some(score);
        }
        if update.status.is_some() || update.diagnostic.is_some() {
            channel.update(Event::Verify(update)).map_err(Error::Io)?;
        }
        if let Some((outcome, strike)) = finished {
            check_control(channel)?;
            return Ok(Verification {
                outcome,
                strike,
                score: last_score,
            });
        }
    }
}

/// Capture a new appearance without opening or modifying a gallery. The
/// broker rechecks cancellation at publication, independently of this check.
pub fn enroll(
    source: impl Source,
    preflight_frames: u32,
    cfg: Config,
    model_dir: &Path,
    channel: &mut impl Channel,
) -> Result<Capture, Error> {
    let _ = Scan::new(cfg).map_err(|_| Error::InvalidConfig)?;
    let mut frames = Frames::new(source)?;
    if frames.lane() != cfg.camera {
        return Err(Error::InvalidConfig);
    }
    preflight(&mut frames, preflight_frames, channel)?;
    let env = inference_runtime()?;
    let mut recognition = Recognition::open(&env, model_dir).map_err(|_| Error::Models)?;
    let mut attention = match Attention::open(&env, model_dir) {
        Ok(attention) => Some(attention),
        Err(_) if !cfg.attention => None,
        Err(_) => return Err(Error::Models),
    };
    let min_width = cfg.min_width(frames.source.width()) as u32;
    let mut enrollment = Enrollment::new(cfg.camera, min_width, attention.is_some());
    let start = Instant::now();
    let mut qualification = Qualification::default();
    let finished_at = loop {
        check_control(channel)?;
        let remaining = omafaze_original_enrollment::LIMIT.saturating_sub(start.elapsed());
        if remaining.is_zero() {
            break start.elapsed();
        }
        let packet = frames.read_until(remaining)?;
        check_control(channel)?;
        let elapsed = start.elapsed();
        if elapsed >= omafaze_original_enrollment::LIMIT {
            break elapsed;
        }
        let frame = match packet {
            Read::Frame(frame) if qualification.usable(&frame, cfg.camera) => frame,
            Read::End => break elapsed,
            Read::Deadline => break omafaze_original_enrollment::LIMIT,
            _ => continue,
        };
        let found = recognition.detect(&frame, 0.0).map_err(|_| Error::Models)?;
        frames.source.meter_frame(&frame, found.largest);
        let observations = Observation {
            face: found
                .largest
                .map(|face| enrollment_face(&frame, face))
                .transpose()?,
            count: found.count,
        };
        let invalid_eyes = Cell::new(false);
        let progress = enrollment
            .observe(
                elapsed,
                observations,
                || {
                    let result =
                        eye_reading(attention.as_mut()?, &frame, &found.largest?, cfg.camera);
                    if result.is_err() {
                        invalid_eyes.set(true);
                    }
                    result.ok()
                },
                || recognition.embed(&frame, &found.largest?).ok(),
            )
            .map_err(Error::Enrollment)?;
        if invalid_eyes.get() {
            return Err(Error::Models);
        }
        check_control(channel)?;
        if let Some(progress) = progress {
            let ready = progress.ready;
            channel.update(Event::Enroll(progress)).map_err(Error::Io)?;
            if ready {
                break start.elapsed();
            }
        }
    };
    check_control(channel)?;
    enrollment
        .finish(finished_at, false)
        .map_err(Error::Enrollment)
}

fn enrollment_face(frame: &Frame, face: Face) -> Result<omafaze_original_enrollment::Face, Error> {
    let [yaw, pitch] = head_pose(&face).map_err(|_| Error::Models)?;
    Ok(omafaze_original_enrollment::Face {
        in_view: omafaze_original_verify::face_in_view(&face, frame.size()),
        width: face.bounds[2],
        confidence: face.score,
        pose: Pose { yaw, pitch },
    })
}

fn eye_reading(
    attention: &mut Attention,
    frame: &Frame,
    face: &Face,
    camera: Camera,
) -> Result<EyeReading, Error> {
    let openness = attention
        .eyes_open(frame, face)
        .map_err(|_| Error::Models)?;
    let lane = if camera == Camera::Rgb {
        Lane::Rgb
    } else {
        Lane::Ir
    };
    let gaze = if openness >= lane.eyes_open_at() {
        let [yaw, pitch] = attention.gaze(frame, face).map_err(|_| Error::Models)?;
        Pose { yaw, pitch }
    } else {
        Pose::default()
    };
    Ok(EyeReading { openness, gaze })
}

fn preflight<S: Source>(
    frames: &mut Frames<S>,
    count: u32,
    channel: &mut impl Channel,
) -> Result<(), Error> {
    check_control(channel)?;
    if let Some(stop) = frames.preflight(count, &mut || channel.poll())? {
        return Err(Error::Stopped(stop));
    }
    check_control(channel)
}

fn check_control(channel: &mut impl Channel) -> Result<(), Error> {
    channel
        .poll()
        .stop()
        .map_or(Ok(()), |stop| Err(Error::Stopped(stop)))
}

fn inference_runtime() -> Result<Environment, Error> {
    // ONNX Runtime allows one environment per process. Both operations
    // acquire it lazily, after the shutter probe has passed.
    static RUNTIME: Mutex<Option<Environment>> = Mutex::new(None);
    let mut runtime = RUNTIME.lock().map_err(|_| Error::Models)?;
    if let Some(env) = runtime.as_ref() {
        return Ok(env.clone());
    }
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(4));
    let env = shared_cpu_environment("omafaze-candidate", threads).map_err(|_| Error::Models)?;
    *runtime = Some(env.clone());
    Ok(env)
}

#[cfg(test)]
mod tests;
