//! Original-scanner alignment, detection and embedding. No V4L2 or auth I/O.

mod align;
mod detect;
mod shape;

pub use align::align_crop;
pub use detect::{Detection, Face, Head, decode_heads};
use omaface_original_frame::{
    Frame, FrameError,
    cnn::shared_pool,
    onnx::{OnnxCompiled, OnnxWs, compile_onnx},
};
use omaface_original_scorer::Embedding;
use ort::environment::{Environment, GlobalThreadPoolOptions};
use ort::session::{Session, SessionOutputs};
use ort::value::TensorRef;
use sha2::{Digest, Sha256};
use std::path::Path;

const YUNET: &str = "face_detection_yunet_2023mar.onnx";
const SFACE: &str = "face_recognition_sface_2021dec.onnx";
const PINS: &str = include_str!("../../../packaging/models/SHA256SUMS.candidate");
const NAMES: [[&str; 4]; 3] = [
    ["cls_8", "obj_8", "bbox_8", "kps_8"],
    ["cls_16", "obj_16", "bbox_16", "kps_16"],
    ["cls_32", "obj_32", "bbox_32", "kps_32"],
];

/// Share a single bounded CPU pool across the model sessions in this worker.
/// One frame runs the models sequentially, so idle pools should not spin.
pub fn shared_cpu_environment(name: &str, threads: usize) -> Result<Environment, ort::Error> {
    let builder = ort::init().with_name(name);
    let pool = GlobalThreadPoolOptions::default()
        .with_intra_threads(threads)?
        .with_inter_threads(1)?
        .with_spin_control(false)?;
    builder.with_global_thread_pool(pool).build()
}

#[cfg(test)]
mod oracle;

#[derive(Debug)]
pub enum Error {
    Frame(FrameError),
    Alignment,
    ModelShape(&'static str),
    ModelPin(&'static str),
    Io(std::io::Error),
    Runtime(ort::Error),
}

impl From<ort::Error> for Error {
    fn from(error: ort::Error) -> Self {
        Self::Runtime(error)
    }
}

impl From<FrameError> for Error {
    fn from(error: FrameError) -> Self {
        Self::Frame(error)
    }
}

pub struct Recognition {
    detector: Session,
    recognizer: OnnxCompiled,
    recognizer_ws: OnnxWs,
    yunet_buf: Vec<f32>,
}

impl Recognition {
    pub fn open(env: &Environment, models: &Path) -> Result<Self, Error> {
        let (det, rec) = std::thread::scope(|scope| {
            let h_det = scope.spawn(|| {
                let detector = shape::dynamic_yunet(&read_pinned(models, YUNET)?)?;
                Ok::<_, Error>(Session::builder(env)?.commit_from_memory(&detector)?)
            });
            let h_rec = scope.spawn(|| {
                let bytes = read_pinned(models, SFACE)?;
                let compiled =
                    compile_onnx(&bytes, 112, 112, 3, &["fc1"]).map_err(Error::ModelShape)?;
                let ws = compiled.new_ws();
                Ok::<_, Error>((compiled, ws))
            });
            let det = h_det
                .join()
                .map_err(|_| Error::ModelShape("detector load panicked"))??;
            let rec = h_rec
                .join()
                .map_err(|_| Error::ModelShape("recognizer load panicked"))??;
            Ok::<_, Error>((det, rec))
        })?;
        Ok(Self {
            detector: det,
            recognizer: rec.0,
            recognizer_ws: rec.1,
            yunet_buf: Vec::new(),
        })
    }

    pub fn detect(&mut self, frame: &Frame, min_width: f32) -> Result<Detection, Error> {
        let shape = frame.write_yunet_nchw(&mut self.yunet_buf)?;
        let [_, _, height, width] = shape;
        let tensor = TensorRef::from_array_view((shape, self.yunet_buf.as_slice()))?;
        let outputs = self.detector.run(ort::inputs![tensor])?;
        let heads = read_heads(&outputs, width, height)?;
        Ok(Detection::new(
            decode_heads(width, height, &heads)?,
            min_width,
        ))
    }

    pub fn embed(&mut self, frame: &Frame, face: &Face) -> Result<Embedding, Error> {
        let inv = align::inverse_similarity(&face.landmarks)?;
        omaface_original_frame::warp_bgr_to_rgb_f32(
            frame,
            112,
            inv,
            omaface_original_frame::Border::Black,
            1.0,
            false,
            self.recognizer.input_mut(&mut self.recognizer_ws),
        )?;
        let values = self
            .recognizer
            .run_nhwc_in_place(Some(shared_pool()), &mut self.recognizer_ws);
        let sample: Embedding = values
            .as_slice()
            .try_into()
            .map_err(|_| Error::ModelShape("SFace length"))?;
        let norm = sample
            .iter()
            .map(|&v| f64::from(v).powi(2))
            .sum::<f64>()
            .sqrt();
        if norm <= 0.0 || !norm.is_finite() {
            return Err(Error::ModelShape("invalid SFace vector"));
        }
        Ok(sample.map(|v| v * (1.0 / norm) as f32))
    }
}

#[cfg(test)]
fn tensor(tensor: omaface_original_frame::Tensor) -> Result<ort::value::Tensor<f32>, Error> {
    Ok(ort::value::Tensor::from_array((
        tensor.shape,
        tensor.values,
    ))?)
}

fn read_heads<'a>(
    outputs: &'a SessionOutputs<'_>,
    width: usize,
    height: usize,
) -> Result<[Head<'a>; 3], Error> {
    let head = |i: usize, stride| {
        let cells = width / stride * (height / stride);
        let values = |name: &str, features| {
            let value = outputs
                .get(name)
                .ok_or(Error::ModelShape("missing YuNet output"))?;
            let (dims, vals) = value.try_extract_tensor::<f32>()?;
            if dims[..] != [1, cells as i64, features] {
                return Err(Error::ModelShape("YuNet head dimensions"));
            }
            Ok(vals)
        };
        let [class, object, boxes, landmarks] = NAMES[i];
        Ok::<_, Error>(Head {
            stride,
            class: values(class, 1)?,
            object: values(object, 1)?,
            boxes: values(boxes, 4)?,
            landmarks: values(landmarks, 10)?,
        })
    };
    Ok([head(0, 8)?, head(1, 16)?, head(2, 32)?])
}

fn read_pinned(dir: &Path, name: &'static str) -> Result<Vec<u8>, Error> {
    let expected = PINS
        .lines()
        .find_map(|line| {
            let (digest, file) = line.split_once("  ")?;
            (file == name).then_some(digest)
        })
        .ok_or(Error::ModelPin(name))?;
    let data = std::fs::read(dir.join(name)).map_err(Error::Io)?;
    if format!("{:x}", Sha256::digest(&data)) != expected {
        return Err(Error::ModelPin(name));
    }
    Ok(data)
}
