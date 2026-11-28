//! Offline port of original omaFace's attention and RGB liveness models.

mod image;
mod iris;

#[cfg(test)]
use image::eye_input;
#[cfg(test)]
use image::gaze_input;
#[cfg(test)]
use image::pad_input;
use image::{GazeScratch, Rect, eye_geometry, eye_patch_into, gaze_input_into, pad_input_nhwc};
use iris::{CompiledIris, IrisWs, compile_iris};
use omaface_original_frame::{
    Frame, FrameError,
    cnn::shared_pool,
    onnx::{OnnxCompiled, OnnxWs, compile_onnx},
};
use omaface_original_recognition::Face;
use ort::{environment::Environment, session::Session, value::TensorRef};
use sha2::{Digest, Sha256};
use std::{
    path::Path,
    sync::{
        Mutex,
        atomic::{AtomicUsize, Ordering},
    },
};

#[cfg(test)]
mod oracle;

#[cfg(test)]
mod corpus;

const IRIS: &str = "iris_landmark.tflite";
const GAZE: &str = "mobileone_s0_gaze.onnx";
const PAD: [(&str, f64); 2] = [("MiniFASNetV2.onnx", 2.7), ("MiniFASNetV1SE.onnx", 4.0)];
const PINS: &str = include_str!("../../../packaging/models/SHA256SUMS.candidate");

#[derive(Debug)]
pub enum Error {
    Frame(FrameError),
    InvalidGeometry,
    InvalidOutput(&'static str),
    ModelPin(&'static str),
    Io(std::io::Error),
    Onnx(ort::Error),
    Iris(&'static str),
}

impl From<ort::Error> for Error {
    fn from(error: ort::Error) -> Self {
        Self::Onnx(error)
    }
}

impl From<FrameError> for Error {
    fn from(error: FrameError) -> Self {
        Self::Frame(error)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lane {
    Ir,
    Rgb,
}

impl Lane {
    pub fn eyes_open_at(self) -> f32 {
        match self {
            Self::Ir => 0.22,
            Self::Rgb => 0.18,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Calibration {
    pub head_yaw: f32,
    pub head_pitch: f32,
    pub gaze: Option<[f32; 2]>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Attentive,
    HeadTurned,
    EyesClosed,
    EyesUnconfirmed,
    GazeAway,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GazeAxis {
    NegativeYaw,
    PositiveYaw,
    PitchDown,
    PitchUp,
}

/// Directions outside the original limits, relative to enrollment.
pub fn gaze_axes([yaw, pitch]: [f32; 2]) -> [Option<GazeAxis>; 2] {
    let horizontal = if yaw < -30.0 {
        Some(GazeAxis::NegativeYaw)
    } else if yaw > 30.0 {
        Some(GazeAxis::PositiveYaw)
    } else {
        None
    };
    let vertical = if pitch < -20.0 {
        Some(GazeAxis::PitchDown)
    } else if pitch > 18.0 {
        Some(GazeAxis::PitchUp)
    } else {
        None
    };
    [horizontal, vertical]
}

#[derive(Clone, Copy, Debug)]
pub struct Assessment {
    pub verdict: Verdict,
    /// Only populated if the head check passed and both eyes were measured.
    pub eyes: Option<f32>,
    /// Degrees relative to enrollment, only if the eyes passed the threshold.
    pub gaze: Option<[f32; 2]>,
}

pub struct Attention {
    iris: CompiledIris,
    iris_ws: Mutex<[IrisWs; 2]>,
    gaze: Session,
    gaze_buf: Vec<f32>,
    gaze_scratch: GazeScratch,
}

impl Attention {
    pub fn open(env: &Environment, models: &Path) -> Result<Self, Error> {
        let (iris, gaze) = std::thread::scope(|scope| {
            let h_iris = scope.spawn(|| {
                let bytes = pinned(models, IRIS)?;
                compile_iris(&bytes).map_err(Error::Iris)
            });
            let h_gaze = scope.spawn(|| onnx(env, models, GAZE));
            let iris = h_iris
                .join()
                .map_err(|_| Error::Iris("iris load panicked"))??;
            let gaze = h_gaze
                .join()
                .map_err(|_| Error::Iris("gaze load panicked"))??;
            Ok::<_, Error>((iris, gaze))
        })?;
        let ws = [iris.new_ws(), iris.new_ws()];
        Ok(Self {
            iris,
            iris_ws: Mutex::new(ws),
            gaze,
            gaze_buf: Vec::new(),
            gaze_scratch: GazeScratch::default(),
        })
    }

    pub fn check(
        &mut self,
        frame: &Frame,
        face: &Face,
        calibration: Calibration,
        lane: Lane,
    ) -> Result<Assessment, Error> {
        assess(
            head_pose(face)?[0],
            calibration,
            lane,
            self,
            |models| models.eyes_open(frame, face),
            |models| models.gaze(frame, face),
        )
    }

    #[doc(hidden)]
    pub fn check_with_liveness(
        &mut self,
        frame: &Frame,
        face: &Face,
        calibration: Calibration,
        lane: Lane,
        liveness: &mut RgbLiveness,
    ) -> Result<(Assessment, f32), Error> {
        let yaw = head_pose(face)?[0];
        let mut live_out = None;
        let assessment = {
            let mut state = (self, &mut *liveness, &mut live_out);
            assess(
                yaw,
                calibration,
                lane,
                &mut state,
                |(att, live, slot)| {
                    let (eyes, score) = att.eyes_open_with_liveness(frame, face, live)?;
                    **slot = Some(score);
                    Ok(eyes)
                },
                |(att, _, _)| att.gaze(frame, face),
            )?
        };
        let live = match live_out {
            Some(score) => score,
            None => liveness.score(frame, face)?,
        };
        Ok((assessment, live))
    }

    pub fn eyes_open(&self, frame: &Frame, face: &Face) -> Result<f32, Error> {
        let geom = eye_geometry(face)?;
        let pool = shared_pool();
        let mut ws = self.iris_ws.lock().map_err(|_| Error::Iris("ws lock"))?;
        let (ws_r, ws_l) = {
            let (a, b) = ws.split_at_mut(1);
            (&mut a[0], &mut b[0])
        };
        if pool.num_threads() >= 2 {
            let next = AtomicUsize::new(0);
            let r_cell = Mutex::new(ws_r);
            let l_cell = Mutex::new(ws_l);
            let r_res = Mutex::new(Err(Error::InvalidOutput(IRIS)));
            let l_res = Mutex::new(Err(Error::InvalidOutput(IRIS)));
            pool.scope_run(&|_, _| {
                let task = next.fetch_add(1, Ordering::Relaxed);
                if task == 0 {
                    let mut g = r_cell.lock().unwrap_or_else(|e| e.into_inner());
                    *r_res.lock().unwrap_or_else(|e| e.into_inner()) =
                        self.run_eye_patch(frame, geom.right_inv, false, *g);
                } else if task == 1 {
                    let mut g = l_cell.lock().unwrap_or_else(|e| e.into_inner());
                    *l_res.lock().unwrap_or_else(|e| e.into_inner()) =
                        self.run_eye_patch(frame, geom.left_inv, true, *g);
                }
            });
            let r = r_res.into_inner().map_err(|_| Error::Iris("r lock"))??;
            let l = l_res.into_inner().map_err(|_| Error::Iris("l lock"))??;
            Ok(r.min(l))
        } else {
            let rc = self.run_eye_patch(frame, geom.right_inv, false, ws_r)?;
            let lc = self.run_eye_patch(frame, geom.left_inv, true, ws_l)?;
            Ok(rc.min(lc))
        }
    }

    #[doc(hidden)]
    pub fn eyes_open_with_liveness(
        &self,
        frame: &Frame,
        face: &Face,
        liveness: &mut RgbLiveness,
    ) -> Result<(f32, f32), Error> {
        let pool = shared_pool();
        if pool.num_threads() < 4 {
            let eyes = self.eyes_open(frame, face)?;
            let live = liveness.score(frame, face)?;
            return Ok((eyes, live));
        }
        let geom = eye_geometry(face)?;
        let bounds = Rect::face_bounds(face)?;
        let mut ws = self.iris_ws.lock().map_err(|_| Error::Iris("ws lock"))?;
        let (ws_r, ws_l) = {
            let (a, b) = ws.split_at_mut(1);
            (&mut a[0], &mut b[0])
        };
        let (m0, m1) = {
            let (a, b) = liveness.models.split_at_mut(1);
            (&mut a[0], &mut b[0])
        };
        let r_cell = Mutex::new(ws_r);
        let l_cell = Mutex::new(ws_l);
        let m0_cell = Mutex::new(m0);
        let m1_cell = Mutex::new(m1);
        let r_res = Mutex::new(Err(Error::InvalidOutput(IRIS)));
        let l_res = Mutex::new(Err(Error::InvalidOutput(IRIS)));
        let p0_res = Mutex::new(Err(Error::InvalidOutput(PAD[0].0)));
        let p1_res = Mutex::new(Err(Error::InvalidOutput(PAD[1].0)));

        pool.scope_run(&|tid, _| match tid {
            0 => {
                let mut g = r_cell.lock().unwrap_or_else(|e| e.into_inner());
                *r_res.lock().unwrap_or_else(|e| e.into_inner()) =
                    self.run_eye_patch(frame, geom.right_inv, false, *g);
            }
            1 => {
                let mut g = l_cell.lock().unwrap_or_else(|e| e.into_inner());
                *l_res.lock().unwrap_or_else(|e| e.into_inner()) =
                    self.run_eye_patch(frame, geom.left_inv, true, *g);
            }
            2 => {
                let mut g = m0_cell.lock().unwrap_or_else(|e| e.into_inner());
                *p0_res.lock().unwrap_or_else(|e| e.into_inner()) =
                    score_pad_model(*g, frame, bounds, PAD[0].0, PAD[0].1, None);
            }
            3 => {
                let mut g = m1_cell.lock().unwrap_or_else(|e| e.into_inner());
                *p1_res.lock().unwrap_or_else(|e| e.into_inner()) =
                    score_pad_model(*g, frame, bounds, PAD[1].0, PAD[1].1, None);
            }
            _ => {}
        });

        let r = r_res.into_inner().map_err(|_| Error::Iris("r lock"))??;
        let l = l_res.into_inner().map_err(|_| Error::Iris("l lock"))??;
        let p0 = p0_res
            .into_inner()
            .map_err(|_| Error::InvalidOutput(PAD[0].0))??;
        let p1 = p1_res
            .into_inner()
            .map_err(|_| Error::InvalidOutput(PAD[1].0))??;
        Ok((r.min(l), (p0 + p1) * 0.5))
    }

    #[inline]
    fn run_eye_patch(
        &self,
        frame: &Frame,
        inv: [f64; 6],
        mirror: bool,
        ws: &mut IrisWs,
    ) -> Result<f32, Error> {
        eye_patch_into(frame, inv, mirror, self.iris.input_mut(ws))?;
        let contour = self.iris.run_contour_in_place(None, ws);
        contour_open(&contour)
    }

    pub fn gaze(&mut self, frame: &Frame, face: &Face) -> Result<[f32; 2], Error> {
        gaze_input_into(frame, face, &mut self.gaze_buf, &mut self.gaze_scratch)?;
        Self::run_gaze_angles(&mut self.gaze, &self.gaze_buf)
    }

    #[cfg_attr(not(test), allow(dead_code))]
    fn contour(&self, input: &[f32]) -> Result<Vec<f32>, Error> {
        let mut ws = self.iris_ws.lock().map_err(|_| Error::Iris("ws lock"))?;
        self.iris
            .run_contour(None, &mut ws[0], input)
            .map_err(Error::Iris)
    }

    #[cfg(test)]
    fn gaze_logits(&mut self, input: Vec<f32>) -> Result<[Vec<f32>; 2], Error> {
        let view = TensorRef::from_array_view(([1usize, 3, 448, 448], input.as_slice()))?;
        let outputs = self.gaze.run(ort::inputs![view])?;
        let logits = |name: &str| {
            let (_, values) = outputs
                .get(name)
                .ok_or(Error::InvalidOutput(GAZE))?
                .try_extract_tensor::<f32>()?;
            Ok::<_, Error>(values.to_vec())
        };
        Ok([logits("yaw")?, logits("pitch")?])
    }

    fn run_gaze_angles(gaze: &mut Session, input: &[f32]) -> Result<[f32; 2], Error> {
        let input = TensorRef::from_array_view(([1usize, 3, 448, 448], input))?;
        let outputs = gaze.run(ort::inputs![input])?;
        let axis_angle = |name: &str| {
            let (_, values) = outputs
                .get(name)
                .ok_or(Error::InvalidOutput(GAZE))?
                .try_extract_tensor::<f32>()?;
            angle(values)
        };
        Ok([axis_angle("yaw")?, axis_angle("pitch")?])
    }
}

fn score_pad_model(
    model: &mut PadModel,
    frame: &Frame,
    bounds: Rect,
    name: &'static str,
    scale: f64,
    pool: Option<&omaface_original_frame::cnn::FastPool>,
) -> Result<f32, Error> {
    pad_input_nhwc(frame, bounds, scale, model.net.input_mut(&mut model.ws))?;
    let logits = model.net.run_nhwc_in_place(pool, &mut model.ws);
    Ok(softmax(&logits, 3, name, |index| if index == 1 { 1.0 } else { 0.0 })? as f32)
}

pub(crate) struct PadModel {
    net: OnnxCompiled,
    ws: OnnxWs,
}

pub struct RgbLiveness {
    models: [PadModel; 2],
}

impl RgbLiveness {
    pub const THRESHOLD: f32 = 0.85;

    pub fn open(_env: &Environment, dir: &Path) -> Result<Self, Error> {
        fn load_pad(dir: &Path, name: &'static str) -> Result<PadModel, Error> {
            let bytes = pinned(dir, name)?;
            let net = compile_onnx(&bytes, 80, 80, 3, &["output"])
                .map_err(|_| Error::InvalidOutput(name))?;
            let ws = net.new_ws();
            Ok(PadModel { net, ws })
        }
        let (m0, m1) = std::thread::scope(|scope| {
            let h0 = scope.spawn(|| load_pad(dir, PAD[0].0));
            let h1 = scope.spawn(|| load_pad(dir, PAD[1].0));
            let r0 = h0.join().map_err(|_| Error::InvalidOutput(PAD[0].0))??;
            let r1 = h1.join().map_err(|_| Error::InvalidOutput(PAD[1].0))??;
            Ok::<_, Error>((r0, r1))
        })?;
        Ok(Self { models: [m0, m1] })
    }

    pub fn score(&mut self, frame: &Frame, face: &Face) -> Result<f32, Error> {
        let bounds = Rect::face_bounds(face)?;
        let pool = shared_pool();
        let mut scores = [0.0; 2];
        for ((model, &(name, scale)), score) in self.models.iter_mut().zip(&PAD).zip(&mut scores) {
            *score = score_pad_model(model, frame, bounds, name, scale, Some(pool))?;
        }
        Ok((scores[0] + scores[1]) * 0.5)
    }
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn pad_logits(
    model: &mut PadModel,
    input: Vec<f32>,
    _name: &'static str,
) -> Result<Vec<f32>, Error> {
    let hw = 80 * 80;
    let dst = model.net.input_mut(&mut model.ws);
    for (p, d) in dst.as_chunks_mut::<3>().0.iter_mut().enumerate() {
        *d = [input[p], input[hw + p], input[2 * hw + p]];
    }
    Ok(model
        .net
        .run_nhwc_in_place(Some(shared_pool()), &mut model.ws))
}

/// Yaw and pitch from the original five YuNet points (pitch is a ratio).
pub fn head_pose(face: &Face) -> Result<[f32; 2], Error> {
    image::validate_landmarks(face)?;
    let [[rx, ry], [lx, ly], [nx, ny], [_, my], [_, ny_mouth]] = face.landmarks;
    let eye_mid_x = (rx + lx) * 0.5;
    let eye_mid_y = (ry + ly) * 0.5;
    let mouth_mid_y = (my + ny_mouth) * 0.5;
    let iod = (lx - rx).hypot(ly - ry).max(1.0);
    Ok([
        (nx - eye_mid_x) / iod,
        (ny - eye_mid_y) / (mouth_mid_y - eye_mid_y).max(1.0),
    ])
}

fn assess<T>(
    head_yaw: f32,
    calibration: Calibration,
    lane: Lane,
    models: &mut T,
    read_eyes: impl FnOnce(&mut T) -> Result<f32, Error>,
    read_gaze: impl FnOnce(&mut T) -> Result<[f32; 2], Error>,
) -> Result<Assessment, Error> {
    let facing = if calibration.head_pitch > 0.0 {
        calibration.head_yaw
    } else {
        0.0
    };
    let turn = head_yaw - facing;
    if !turn.is_finite() {
        return Err(Error::InvalidGeometry);
    }
    if turn.abs() > 0.2 {
        return Ok(Assessment {
            verdict: Verdict::HeadTurned,
            eyes: None,
            gaze: None,
        });
    }
    let eyes = read_eyes(models)?;
    if !eyes.is_finite() {
        return Err(Error::InvalidOutput(IRIS));
    }
    if eyes < lane.eyes_open_at() {
        return Ok(Assessment {
            verdict: Verdict::EyesClosed,
            eyes: Some(eyes),
            gaze: None,
        });
    }
    let [yaw, pitch] = read_gaze(models)?;
    let [base_yaw, base_pitch] = calibration.gaze.unwrap_or_default();
    let (yaw, pitch) = (yaw - base_yaw, pitch - base_pitch);
    if !(yaw.is_finite() && pitch.is_finite()) {
        return Err(Error::InvalidOutput(GAZE));
    }
    let verdict = if gaze_axes([yaw, pitch]).iter().any(Option::is_some) {
        Verdict::GazeAway
    } else {
        Verdict::Attentive
    };
    Ok(Assessment {
        verdict,
        eyes: Some(eyes),
        gaze: Some([yaw, pitch]),
    })
}

fn contour_open(contour: &[f32]) -> Result<f32, Error> {
    if contour.len() != 213 || !contour.iter().all(|v| v.is_finite()) {
        return Err(Error::InvalidOutput(IRIS));
    }
    let mut lo = [f32::INFINITY; 2];
    let mut hi = [f32::NEG_INFINITY; 2];
    for &[x, y, _] in &contour.as_chunks::<3>().0[..16] {
        lo = [lo[0].min(x), lo[1].min(y)];
        hi = [hi[0].max(x), hi[1].max(y)];
    }
    let openness = (hi[1] - lo[1]) / (hi[0] - lo[0]).max(1e-3);
    if !openness.is_finite() {
        return Err(Error::InvalidOutput(IRIS));
    }
    Ok(openness)
}

fn angle(logits: &[f32]) -> Result<f32, Error> {
    Ok((softmax(logits, 90, GAZE, |i| i as f32)? * 4.0 - 180.0) as f32)
}

fn softmax(
    logits: &[f32],
    len: usize,
    name: &'static str,
    weight: impl Fn(usize) -> f32,
) -> Result<f64, Error> {
    if logits.len() != len || !logits.iter().all(|v| v.is_finite()) {
        return Err(Error::InvalidOutput(name));
    }
    let top = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let (mut sum, mut expected) = (0.0, 0.0);
    for (i, &v) in logits.iter().enumerate() {
        let e = (v - top).exp();
        sum += f64::from(e);
        expected += f64::from(e * weight(i));
    }
    Ok(expected / sum)
}

fn onnx(env: &Environment, models: &Path, name: &'static str) -> Result<Session, Error> {
    Ok(Session::builder(env)?.commit_from_memory(&pinned(models, name)?)?)
}

fn pinned(dir: &Path, name: &'static str) -> Result<Vec<u8>, Error> {
    let digest = PINS
        .lines()
        .find_map(|line| {
            let (sum, file) = line.split_once("  ")?;
            (file == name).then_some(sum)
        })
        .ok_or(Error::ModelPin(name))?;
    let bytes = std::fs::read(dir.join(name)).map_err(Error::Io)?;
    if format!("{:x}", Sha256::digest(&bytes)) != digest {
        return Err(Error::ModelPin(name));
    }
    Ok(bytes)
}
