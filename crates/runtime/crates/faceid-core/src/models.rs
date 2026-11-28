//! ONNX inference: YuNet detection + SFace recognition.
//!
//! ONNX Runtime is loaded with `dlopen` at run time (`load-dynamic`), so the
//! plugin never links against a particular runtime build and the AUR package
//! can depend on Arch's `onnxruntime` package. If the library or a model is
//! missing, every caller falls through to the password; nothing panics in the
//! PAM path.
//!
//! Two YuNet export shapes are supported:
//!   * `PreDecoded` — one `[1, N, 15]` output (NMS inside the graph). Preferred.
//!   * `RawHeads`   — `cls_8/bbox_8/kps_8` etc. from OpenCV Zoo, decoded here.

use std::path::{Path, PathBuf};

use ort::environment::Environment;
use ort::session::Session;
use ort::value::Tensor;
use sha2::{Digest, Sha256};

use crate::attention::{self, AttentionModel, AttentionSignals};
use crate::frame::{Grey, Rgb};
use crate::geometry::{self, Face, Point, Rect};
use crate::pad::PadModel;
use crate::{Error, Result};

const YUNET: &str = "face_detection_yunet_2023mar.onnx";
const SFACE: &str = "face_recognition_sface_2021dec.onnx";
const CHECKSUMS: &str = "SHA256SUMS";

/// Fallbacks only. The real input sizes are read from each session's first
/// input tensor in `ModelSet::open` — the pinned OpenCV Zoo YuNet export is
/// 640x640, not the 320x320 variant many ports assume.
const DET_W_FALLBACK: u32 = 640;
const DET_H_FALLBACK: u32 = 640;
const REC_W_FALLBACK: u32 = 112;
const REC_H_FALLBACK: u32 = 112;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DetectorKind {
    PreDecoded,
    RawHeads,
}

pub struct ModelSet {
    _env: Environment,
    detector: Session,
    recognizer: Session,
    /// Optional eyes-open/gaze model. `None` keeps the pose-only gate.
    attention: Option<AttentionModel>,
    /// Optional learned RGB anti-spoofing pair. `None` is fatal for the RGB
    /// lane only when `rgb_pad=on`; the reason is kept for doctor/probe.
    pad: Option<PadModel>,
    pad_error: Option<String>,
    kind: DetectorKind,
    det_w: u32,
    det_h: u32,
    rec_w: u32,
    rec_h: u32,
}

/// One anchor per (cell, anchor index), generated from the model's strides.
#[derive(Debug, Clone, Copy)]
struct Anchor {
    cx: f32,
    cy: f32,
    size: f32,
}

/// Decoder settings for the OpenCV Zoo YuNet 12-head export. Overridable via
/// `yunet.json`. Every field is optional so a partial config still loads.
///
/// `min_sizes` is retained only for compatibility with older configs: this
/// export has exactly one anchor per cell and scales predictions by the
/// stride, so anchor sizes are not used.
#[derive(Debug, Clone, serde::Deserialize)]
pub struct AnchorConfig {
    #[serde(default = "default_strides")]
    pub strides: Vec<u32>,
    #[serde(default)]
    pub min_sizes: Vec<Vec<f32>>,
    #[serde(default = "default_score")]
    pub score_threshold: f32,
    #[serde(default = "default_nms")]
    pub nms_threshold: f32,
}

fn default_strides() -> Vec<u32> {
    vec![8, 16, 32]
}
fn default_score() -> f32 {
    0.6
}
fn default_nms() -> f32 {
    0.3
}

impl Default for AnchorConfig {
    fn default() -> Self {
        Self {
            strides: vec![8, 16, 32],
            min_sizes: vec![vec![10.0, 16.0], vec![24.0, 32.0], vec![48.0, 96.0]],
            score_threshold: 0.6,
            nms_threshold: 0.3,
        }
    }
}

fn ort_lib() -> PathBuf {
    if cfg!(feature = "omaface-compat") && !cfg!(feature = "test-hooks") {
        return PathBuf::from("/usr/lib/libonnxruntime.so");
    }
    std::env::var_os("ORT_DYLIB_PATH")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("libonnxruntime.so"))
}

fn session(env: &Environment, path: &Path) -> Result<Session> {
    let mut builder =
        Session::builder(env).map_err(|e| Error::Model(format!("{}: {e}", path.display())))?;
    builder
        .commit_from_file(path)
        .map_err(|e| Error::Model(format!("{}: {e}", path.display())))
}

/// Read the H/W of a session's first input from the model itself. A dynamic
/// dimension (-1) falls back to the documented default rather than guessing.
fn input_hw(session: &Session, fallback_w: u32, fallback_h: u32) -> (u32, u32) {
    let Some(inlet) = session.inputs().first() else {
        return (fallback_w, fallback_h);
    };
    if let ort::value::ValueType::Tensor { shape, .. } = inlet.dtype() {
        let d: &[i64] = shape;
        if d.len() == 4 && d[2] > 0 && d[3] > 0 {
            return (d[3] as u32, d[2] as u32);
        }
    }
    (fallback_w, fallback_h)
}

impl ModelSet {
    pub fn open(dir: &Path) -> Result<Self> {
        let det_path = dir.join(YUNET);
        let rec_path = dir.join(SFACE);
        for p in [&det_path, &rec_path] {
            if !p.is_file() {
                return Err(Error::Model(format!("missing model {}", p.display())));
            }
        }
        verify_checksums(dir)?;

        let env = ort::init_from(ort_lib())
            .map_err(|e| Error::Model(format!("cannot load ONNX Runtime: {e}")))?
            .with_name("faceid")
            .build()
            .map_err(|e| Error::Model(format!("ONNX Runtime environment: {e}")))?;

        let detector = session(&env, &det_path)?;
        let recognizer = session(&env, &rec_path)?;
        let names: Vec<String> = detector
            .outputs()
            .iter()
            .map(|o| o.name().to_string())
            .collect();
        let kind = if names.len() == 1 {
            DetectorKind::PreDecoded
        } else if names.iter().any(|n| n.starts_with("cls_")) {
            DetectorKind::RawHeads
        } else {
            return Err(Error::Model(format!(
                "unrecognised YuNet output set: {names:?}"
            )));
        };
        let (det_w, det_h) = input_hw(&detector, DET_W_FALLBACK, DET_H_FALLBACK);
        let (rec_w, rec_h) = input_hw(&recognizer, REC_W_FALLBACK, REC_H_FALLBACK);
        // Optional: missing or unverified landmarker disables attention only.
        let attention = AttentionModel::open(&env, dir);
        // Optional too: the pipeline decides whether a missing PAD pair is
        // fatal for this lane (RGB with `rgb_pad=on`) or irrelevant (IR).
        let (pad, pad_error) = match PadModel::open(&env, dir) {
            Ok(p) => (Some(p), None),
            Err(e) => (None, Some(e.to_string())),
        };
        Ok(Self {
            _env: env,
            detector,
            recognizer,
            attention,
            pad,
            pad_error,
            kind,
            det_w,
            det_h,
            rec_w,
            rec_h,
        })
    }

    /// Size of the aligned crop the recognizer expects (SFace: 112).
    pub fn align_size(&self) -> u32 {
        self.rec_w
    }

    /// Whether the optional eye/gaze model was loaded.
    pub fn has_attention(&self) -> bool {
        self.attention.is_some()
    }

    /// Eyes-open and gaze signals, or `None` when the model is absent or the
    /// mesh could not be read. Never an authentication error: callers fall
    /// back to the five-point pose gate.
    pub fn attention_signals(&mut self, grey: &Grey, face: &Face) -> Option<AttentionSignals> {
        self.attention.as_mut()?.analyze(grey, face).ok()
    }

    /// Whether both anti-spoofing models loaded and verified.
    pub fn has_pad(&self) -> bool {
        self.pad.is_some()
    }

    /// Why the PAD pair is unavailable, if it is. Stable enough for doctor.
    pub fn pad_error(&self) -> Option<&str> {
        self.pad_error.as_deref()
    }

    /// Real-class probability from the MiniFASNet pair. Never a silent 0.0:
    /// an unloaded pair or a broken session is an error, and the caller fails
    /// the RGB lane closed.
    pub fn pad_live(&mut self, rgb: &Rgb, face: &Face) -> Result<f32> {
        match self.pad.as_mut() {
            Some(p) => p.live(rgb, face),
            None => Err(Error::Model(
                self.pad_error
                    .clone()
                    .unwrap_or_else(|| "pad: models not loaded".into()),
            )),
        }
    }

    /// Detect faces in a frame. Coordinates are scaled back to the original
    /// frame, so callers never need to know the model's input size.
    pub fn detect(&mut self, grey: &Grey, cfg: &AnchorConfig) -> Result<Vec<Face>> {
        let (input, sx, sy) = grey.nchw_padded(self.det_w, self.det_h);
        let tensor =
            Tensor::from_array((vec![1i64, 3, self.det_h as i64, self.det_w as i64], input))
                .map_err(|e| Error::Model(format!("detector input: {e}")))?;
        let outputs = self
            .detector
            .run(ort::inputs![tensor])
            .map_err(|e| Error::Model(format!("detector run: {e}")))?;
        let mut faces = match self.kind {
            DetectorKind::PreDecoded => {
                let name = outputs
                    .keys()
                    .next()
                    .ok_or_else(|| Error::Model("no detector output".into()))?;
                let value = outputs
                    .get(name)
                    .ok_or_else(|| Error::Model("no detector output".into()))?;
                let (shape, data) = value
                    .try_extract_tensor::<f32>()
                    .map_err(|e| Error::Model(format!("detector output: {e}")))?;
                decode_rows(data, &dims(shape), sx, sy, cfg.score_threshold)?
            }
            DetectorKind::RawHeads => decode_heads(&outputs, cfg, sx, sy, self.det_w, self.det_h)?,
        };
        faces.retain(|f| f.rect.w >= 12.0 && f.rect.h >= 12.0);
        Ok(geometry::nms(faces, cfg.nms_threshold))
    }

    /// Produce an L2-normalised 128-float SFace embedding from an aligned crop.
    pub fn embed(&mut self, crop: &[f32]) -> Result<Vec<f32>> {
        let mut chw = Vec::with_capacity(crop.len() * 3);
        chw.extend_from_slice(crop);
        chw.extend_from_slice(crop);
        chw.extend_from_slice(crop);
        let tensor = Tensor::from_array((vec![1i64, 3, self.rec_h as i64, self.rec_w as i64], chw))
            .map_err(|e| Error::Model(format!("recognizer input: {e}")))?;
        let outputs = self
            .recognizer
            .run(ort::inputs![tensor])
            .map_err(|e| Error::Model(format!("recognizer run: {e}")))?;
        let name = outputs
            .keys()
            .next()
            .ok_or_else(|| Error::Model("no recognizer output".into()))?;
        let value = outputs
            .get(name)
            .ok_or_else(|| Error::Model("no recognizer output".into()))?;
        let (_, data) = value
            .try_extract_tensor::<f32>()
            .map_err(|e| Error::Model(format!("recognizer output: {e}")))?;
        if data.is_empty() || data.len() > 4096 {
            return Err(Error::Model("unexpected embedding size".into()));
        }
        let mut out = data.to_vec();
        geometry::normalize(&mut out);
        Ok(out)
    }

    pub fn embedding_len(&self) -> usize {
        128
    }

    /// Run both sessions on a blank tensor and report every input/output name,
    /// shape and a few values. Used by `faceid probe` to verify a model
    /// variant is the one the decoder expects — no guessing from filenames.
    pub fn inspect(&mut self) -> Result<String> {
        // Collect names up front: SessionOutputs holds a &mut borrow of the
        // session, so inputs() cannot be called while it is alive.
        let det_inputs: Vec<String> = self
            .detector
            .inputs()
            .iter()
            .map(|i| i.name().to_string())
            .collect();
        let rec_inputs: Vec<String> = self
            .recognizer
            .inputs()
            .iter()
            .map(|i| i.name().to_string())
            .collect();
        let mut out = String::new();
        out.push_str(&format!("detector inputs: {}\n", det_inputs.join(" | ")));

        let det_input = Tensor::from_array((
            vec![1i64, 3, self.det_h as i64, self.det_w as i64],
            vec![0.0f32; (3 * self.det_w * self.det_h) as usize],
        ))
        .map_err(|e| Error::Model(format!("probe input: {e}")))?;
        {
            let det_out = self
                .detector
                .run(ort::inputs![det_input])
                .map_err(|e| Error::Model(format!("detector probe: {e}")))?;
            out.push_str("detector outputs:\n");
            for name in det_out.keys() {
                if let Some(v) = det_out.get(name)
                    && let Ok((shape, data)) = v.try_extract_tensor::<f32>()
                {
                    out.push_str(&format!(
                        "  {name:<18} shape={:?} len={} head={:?}\n",
                        dims(shape),
                        data.len(),
                        &data[..data.len().min(4)]
                    ));
                }
            }
        }

        if let Some(model) = &self.attention {
            out.push_str(&format!("attention model: {}\n", attention::MODEL));
            out.push_str(&model.describe());
        } else {
            out.push_str("attention model: not installed (pose-only attention)\n");
        }

        match (&self.pad, &self.pad_error) {
            (Some(model), _) => out.push_str(&model.describe()),
            (None, Some(e)) => out.push_str(&format!("pad models: not usable ({e})\n")),
            (None, None) => out.push_str("pad models: not installed\n"),
        }

        out.push_str(&format!("recognizer inputs: {}\n", rec_inputs.join(" | ")));
        let rec_input = Tensor::from_array((
            vec![1i64, 3, self.rec_h as i64, self.rec_w as i64],
            vec![0.0f32; (3 * self.rec_w * self.rec_h) as usize],
        ))
        .map_err(|e| Error::Model(format!("probe input: {e}")))?;
        let rec_out = self
            .recognizer
            .run(ort::inputs![rec_input])
            .map_err(|e| Error::Model(format!("recognizer probe: {e}")))?;
        out.push_str("recognizer outputs:\n");
        for name in rec_out.keys() {
            if let Some(v) = rec_out.get(name)
                && let Ok((shape, data)) = v.try_extract_tensor::<f32>()
            {
                out.push_str(&format!(
                    "  {name:<18} shape={:?} len={} head={:?}\n",
                    dims(shape),
                    data.len(),
                    &data[..data.len().min(4)]
                ));
            }
        }
        Ok(out)
    }
}

fn dims(shape: &ort::value::Shape) -> Vec<usize> {
    shape.iter().map(|&d| d.max(0) as usize).collect()
}

/// FaceDetectorYN-style `[1, N, 15]` rows.
fn decode_rows(
    data: &[f32],
    shape: &[usize],
    sx: f32,
    sy: f32,
    threshold: f32,
) -> Result<Vec<Face>> {
    if shape.len() < 2 {
        return Err(Error::Model("bad detection tensor rank".into()));
    }
    let stride = *shape.last().unwrap_or(&0);
    if stride < 15 || !data.len().is_multiple_of(stride) {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for row in data.chunks_exact(stride) {
        let score = row[14];
        if score < threshold {
            continue;
        }
        let rect = Rect {
            x: row[0] * sx,
            y: row[1] * sy,
            w: row[2] * sx,
            h: row[3] * sy,
        };
        let mut landmarks: [Point; 5] = [(0.0, 0.0); 5];
        for i in 0..5 {
            landmarks[i] = (row[4 + i * 2] * sx, row[5 + i * 2] * sy);
        }
        out.push(Face {
            rect,
            landmarks,
            score,
        });
    }
    Ok(out)
}

/// Raw YuNet heads, as actually exported by OpenCV Zoo 2023mar:
///   cls_{s}  [1, N, 1]   object class score (sigmoid already applied)
///   obj_{s}  [1, N, 1]   objectness score
///   bbox_{s} [1, N, 4]   distances to the left/top/right/bottom edge, in
///                        units of the stride (SCRFD-style)
///   kps_{s}  [1, N, 10]  5 landmark offsets from the anchor centre, also in
///                        stride units
/// N is the number of grid cells (one anchor per cell for this export). The
/// network input is 640x640, so stride 8 yields 80x80 = 6400 anchors.
fn decode_heads(
    outputs: &ort::session::SessionOutputs<'_>,
    cfg: &AnchorConfig,
    sx: f32,
    sy: f32,
    det_w: u32,
    det_h: u32,
) -> Result<Vec<Face>> {
    let mut out = Vec::new();
    for &stride in &cfg.strides {
        let cls_name = format!("cls_{stride}");
        let obj_name = format!("obj_{stride}");
        let bbox_name = format!("bbox_{stride}");
        let kps_name = format!("kps_{stride}");
        let (Some(cls), Some(bbox), Some(kps)) = (
            outputs.get(cls_name.as_str()),
            outputs.get(bbox_name.as_str()),
            outputs.get(kps_name.as_str()),
        ) else {
            continue;
        };
        let (_, cls_data) = cls
            .try_extract_tensor::<f32>()
            .map_err(|e| Error::Model(format!("{cls_name}: {e}")))?;
        let (_, bbox_data) = bbox
            .try_extract_tensor::<f32>()
            .map_err(|e| Error::Model(format!("{bbox_name}: {e}")))?;
        let (_, kps_data) = kps
            .try_extract_tensor::<f32>()
            .map_err(|e| Error::Model(format!("{kps_name}: {e}")))?;
        let obj_data: Option<&[f32]> = outputs
            .get(obj_name.as_str())
            .and_then(|v| v.try_extract_tensor::<f32>().ok())
            .map(|(_, d)| d);
        out.extend(decode_one_head(
            cls_data,
            obj_data,
            bbox_data,
            kps_data,
            stride,
            det_w,
            det_h,
            sx,
            sy,
            cfg.score_threshold,
        ));
    }
    Ok(geometry::nms(out, cfg.nms_threshold))
}

/// Pure tensor arithmetic, split out so the decoder can be tested without
/// ONNX Runtime or a camera.
#[allow(clippy::too_many_arguments)] // tensor strides and scales travel together
fn decode_one_head(
    cls: &[f32],
    obj: Option<&[f32]>,
    bbox: &[f32],
    kps: &[f32],
    stride: u32,
    det_w: u32,
    det_h: u32,
    sx: f32,
    sy: f32,
    threshold: f32,
) -> Vec<Face> {
    let cols = det_w.div_ceil(stride).max(1);
    let rows = det_h.div_ceil(stride).max(1);
    let cells = (cols * rows) as usize;
    if cls.is_empty() || cells == 0 {
        return Vec::new();
    }
    // Usually 1. A two-anchor export would simply have 2*cells entries.
    let per_cell = (cls.len() / cells).max(1) as u32;
    let anchors = gen_anchors(det_w, det_h, stride, per_cell);
    if std::env::var_os("FACEID_DEBUG_HEADS").is_some() {
        let mut top: Vec<(usize, f32)> = cls
            .iter()
            .copied()
            .enumerate()
            .map(|(i, c)| {
                (
                    i,
                    (c.clamp(0.0, 1.0)
                        * obj
                            .and_then(|o| o.get(i))
                            .copied()
                            .unwrap_or(1.0)
                            .clamp(0.0, 1.0))
                    .sqrt(),
                )
            })
            .collect();
        top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        for (i, score) in top.into_iter().take(5) {
            let a = anchors.get(i).copied();
            let b = bbox.get(i * 4..i * 4 + 4).unwrap_or(&[]);
            eprintln!("head s={stride} i={i} score={score:.3} anchor={a:?} bbox={b:?}");
        }
    }
    let mut faces = Vec::new();
    for (i, &raw_cls) in cls.iter().enumerate() {
        let Some(anchor) = anchors.get(i) else { break };
        let cls_score = raw_cls.clamp(0.0, 1.0);
        let obj_score = obj
            .and_then(|o| o.get(i))
            .copied()
            .unwrap_or(1.0)
            .clamp(0.0, 1.0);
        // YuNet combines class and objectness geometrically; on a blank frame
        // obj is ~1e-6, so this is what suppresses thousands of phantom boxes.
        let score = (cls_score * obj_score).sqrt();
        if score < threshold {
            continue;
        }
        let b = i * 4;
        let k = i * 10;
        if b + 3 >= bbox.len() || k + 9 >= kps.len() {
            continue;
        }
        let s = anchor.size; // == stride
        // OpenCV's face_detect.cpp: bbox[0..2] are centre offsets in cell
        // units, bbox[2..4] are LOG box dimensions in stride units.
        let cx = (anchor.cx / s + bbox[b]) * s;
        let cy = (anchor.cy / s + bbox[b + 1]) * s;
        let w = bbox[b + 2].exp() * s;
        let h = bbox[b + 3].exp() * s;
        if !w.is_finite()
            || !h.is_finite()
            || w <= 0.0
            || h <= 0.0
            || w > det_w as f32 * 2.0
            || h > det_h as f32 * 2.0
        {
            continue;
        }
        let x = (cx - w / 2.0) * sx;
        let y = (cy - h / 2.0) * sy;
        let mut landmarks: [Point; 5] = [(0.0, 0.0); 5];
        for l in 0..5 {
            landmarks[l] = (
                (anchor.cx / s + kps[k + l * 2]) * s * sx,
                (anchor.cy / s + kps[k + l * 2 + 1]) * s * sy,
            );
        }
        faces.push(Face {
            rect: Rect {
                x,
                y,
                w: w * sx,
                h: h * sy,
            },
            landmarks,
            score,
        });
    }
    faces
}

/// Anchor centres for a stride. Kept as a named helper so the grid geometry
/// is unit-testable independently of ONNX output decoding.
fn gen_anchors(width: u32, height: u32, stride: u32, per_cell: u32) -> Vec<Anchor> {
    let cols = width.div_ceil(stride);
    let rows = height.div_ceil(stride);
    let mut out = Vec::with_capacity((cols * rows * per_cell.max(1)) as usize);
    for y in 0..rows {
        for x in 0..cols {
            // OpenCV anchors sit at c*stride, NOT (c+0.5)*stride: the model's
            // centre offsets are relative to the cell's top-left corner.
            for _ in 0..per_cell.max(1) {
                out.push(Anchor {
                    cx: x as f32 * stride as f32,
                    cy: y as f32 * stride as f32,
                    size: stride as f32,
                });
            }
        }
    }
    out
}

/// Verify every model against the pinned `SHA256SUMS` file. A truncated or
/// swapped model must never be loaded into an authentication path.
pub fn verify_checksums(dir: &Path) -> Result<()> {
    let sums = std::fs::read_to_string(dir.join(CHECKSUMS))
        .map_err(|e| Error::Model(format!("missing {CHECKSUMS}: {e}")))?;
    let mut checked = 0;
    let mut required = [false; 2];
    for line in sums.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut fields = line.split_whitespace();
        let (Some(hex), Some(name)) = (fields.next(), fields.next()) else {
            if cfg!(feature = "omaface-compat") {
                return Err(Error::Model("invalid SHA256SUMS entry".into()));
            }
            continue;
        };
        let name = name.trim_start_matches('*');
        if cfg!(feature = "omaface-compat")
            && (hex.len() != 64
                || !hex.bytes().all(|b| b.is_ascii_hexdigit())
                || name.is_empty()
                || matches!(name, "." | "..")
                || name.contains('/')
                || fields.next().is_some())
        {
            return Err(Error::Model("invalid SHA256SUMS entry".into()));
        }
        let path = dir.join(name);
        let bytes =
            std::fs::read(&path).map_err(|e| Error::Model(format!("{}: {e}", path.display())))?;
        let digest = format!("{:x}", Sha256::digest(&bytes));
        if !digest.eq_ignore_ascii_case(hex) {
            return Err(Error::Model(format!(
                "{}: checksum mismatch",
                path.display()
            )));
        }
        checked += 1;
        for (found, pin) in required.iter_mut().zip([YUNET, SFACE]) {
            *found |= name == pin;
        }
    }
    if cfg!(feature = "omaface-compat") {
        for (found, name) in required.into_iter().zip([YUNET, SFACE]) {
            if !found {
                return Err(Error::Model(format!("SHA256SUMS has no entry for {name}")));
            }
        }
    }
    if checked == 0 {
        return Err(Error::Model("no checksums found".into()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "omaface-compat")]
    #[test]
    fn readiness_and_scanner_require_both_base_pins() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path();
        for name in [YUNET, SFACE] {
            std::fs::write(path.join(name), b"fixture").unwrap();
        }
        let hash = format!("{:x}", Sha256::digest(b"fixture"));
        std::fs::write(path.join(CHECKSUMS), format!("{hash}  {YUNET}\n")).unwrap();
        assert!(verify_checksums(path).is_err());
        std::fs::write(
            path.join(CHECKSUMS),
            format!("{hash}  {YUNET}\n{hash}  {SFACE}\n"),
        )
        .unwrap();
        assert!(verify_checksums(path).is_ok());
        std::fs::write(
            path.join(CHECKSUMS),
            format!("{hash}  {YUNET}\n{hash}  {SFACE}\n{hash} ../model\n"),
        )
        .unwrap();
        assert!(verify_checksums(path).is_err());
    }

    #[test]
    fn anchors_cover_the_640_feature_maps() {
        // The pinned YuNet export has exactly one anchor per cell.
        assert_eq!(gen_anchors(640, 640, 8, 1).len(), 80 * 80);
        assert_eq!(gen_anchors(640, 640, 16, 1).len(), 40 * 40);
        assert_eq!(gen_anchors(640, 640, 32, 1).len(), 20 * 20);
        let a = gen_anchors(640, 640, 8, 1);
        assert_eq!((a[0].cx, a[0].cy, a[0].size), (0.0, 0.0, 8.0));
        assert_eq!((a[1].cx, a[1].cy), (8.0, 0.0));
        assert_eq!(gen_anchors(640, 640, 8, 2).len(), 80 * 80 * 2);
    }

    #[test]
    fn raw_head_decoding_matches_the_real_tensor_contract() {
        // One stride-8 cell on a 640x640 input: 80x80 = 6400 anchors.
        let n = 80 * 80;
        let mut cls = vec![0.0f32; n];
        let mut obj = vec![0.0f32; n];
        let mut bbox = vec![0.0f32; n * 4];
        let mut kps = vec![0.0f32; n * 10];
        // OpenCV decode: centre = (cell + offset) * stride,
        // size = exp(log_size) * stride. A 0.5 cell offset puts the centre at
        // 4 px; exp(ln 4) * 8 gives a 32 px box, so x1/y1 = 4 - 16 = -12.
        cls[0] = 0.95;
        obj[0] = 0.95;
        let ln4 = 4.0f32.ln();
        bbox[0] = 0.5;
        bbox[1] = 0.5;
        bbox[2] = ln4;
        bbox[3] = ln4;
        for v in kps.iter_mut().take(10) {
            *v = 0.5;
        }
        let faces = decode_one_head(&cls, Some(&obj), &bbox, &kps, 8, 640, 640, 1.0, 1.0, 0.6);
        assert_eq!(faces.len(), 1, "exactly one high-score anchor must survive");
        let r = faces[0].rect;
        assert!(
            (r.x + 12.0).abs() < 1e-3 && (r.y + 12.0).abs() < 1e-3,
            "{r:?}"
        );
        assert!(
            (r.w - 32.0).abs() < 1e-3 && (r.h - 32.0).abs() < 1e-3,
            "{r:?}"
        );
        assert!((faces[0].score - 0.95).abs() < 1e-5);
        assert_eq!(faces[0].landmarks[0], (4.0, 4.0));
        // A high class score with negligible objectness must NOT be a face.
        obj[0] = 1e-6;
        assert!(
            decode_one_head(&cls, Some(&obj), &bbox, &kps, 8, 640, 640, 1.0, 1.0, 0.6).is_empty()
        );
        // Missing obj tensor (older export) falls back to cls alone.
        cls[0] = 0.9;
        let faces = decode_one_head(&cls, None, &bbox, &kps, 8, 640, 640, 1.0, 1.0, 0.6);
        assert_eq!(faces.len(), 1);
    }

    #[test]
    fn decode_scales_back_to_the_original_frame() {
        let mut cls = vec![0.0; 4];
        let obj = vec![1.0; 4];
        let mut bbox = vec![0.0; 16];
        let kps = vec![0.0; 40];
        cls[0] = 1.0;
        // exp(0) * stride == one stride of box width/height.
        bbox[0] = 0.0;
        bbox[1] = 0.0;
        bbox[2] = 0.0;
        bbox[3] = 0.0;
        // 16x16 detector input, stride 8 => 2x2 cells. Frame is 320x180,
        // so sx=20, sy=11.25.
        let faces = decode_one_head(&cls, Some(&obj), &bbox, &kps, 8, 16, 16, 20.0, 11.25, 0.5);
        assert_eq!(faces.len(), 1);
        assert_eq!(faces[0].rect.w, 160.0); // 1 * 8 * 20
        assert_eq!(faces[0].rect.h, 90.0); // 1 * 8 * 11.25
    }

    #[test]
    fn pre_decoded_rows_scale_and_filter() {
        let mut row = vec![0.0f32; 15];
        row[0] = 10.0;
        row[1] = 20.0;
        row[2] = 30.0;
        row[3] = 40.0;
        row[4] = 15.0;
        row[5] = 25.0;
        row[14] = 0.9;
        let faces = decode_rows(&row, &[1, 1, 15], 2.0, 2.0, 0.6).unwrap();
        assert_eq!(faces.len(), 1);
        assert_eq!(
            faces[0].rect,
            Rect {
                x: 20.0,
                y: 40.0,
                w: 60.0,
                h: 80.0
            }
        );
        assert_eq!(faces[0].landmarks[0], (30.0, 50.0));
        // Below threshold produces nothing.
        row[14] = 0.1;
        assert!(
            decode_rows(&row, &[1, 1, 15], 2.0, 2.0, 0.6)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn anchor_config_defaults_are_consistent() {
        let c = AnchorConfig::default();
        assert_eq!(c.strides.len(), c.min_sizes.len());
    }
}
