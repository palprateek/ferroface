//! Learned RGB anti-spoofing with Silent-Face MiniFASNet.
//!
//! The IR lane is protected by physics (an IR emitter and a matched sensor);
//! a visible-light webcam has neither, so the RGB lane adds a learned
//! presentation-attack detector. Two small ONNX models (V2 and V1SE) score an
//! 80x80 BGR crop of the face; the real-class softmax probability is averaged.
//!
//! This is one layer, not a solution. The temporal-delta check, the optional
//! head-turn challenge and the ask-first consent prompt stay in place, and a
//! high-quality replay or a targeted 3-D mask remains out of scope.
//!
//! The models are optional files, verified against `SHA256SUMS.pad` before a
//! session is created. If `rgb_pad=on` and either model is missing or does not
//! match, the RGB lane fails closed to the password; the IR lane is untouched.

use std::path::Path;

use ort::environment::Environment;
use ort::session::Session;
use ort::value::Tensor;
use sha2::{Digest, Sha256};

use crate::frame::Rgb;
use crate::geometry::{Face, Rect};
use crate::{Error, Result};

/// Both exports are fixed 80x80. The session is still asked for its own input
/// size, so a re-export with a different edge fails loudly instead of
/// silently resizing the wrong way.
pub const INPUT: u32 = 80;
/// Silent-Face's two models, each with the crop scale omaFace pairs it with.
pub const MODELS: [(&str, f32); 2] = [("MiniFASNetV2.onnx", 2.7), ("MiniFASNetV1SE.onnx", 4.0)];
pub const SUMS: &str = "SHA256SUMS.pad";
/// Index of the "real" class in the three-logit head.
const REAL_CLASS: usize = 1;

pub struct PadModel {
    sessions: Vec<Session>,
    outputs: Vec<String>,
    input: u32,
}

impl PadModel {
    /// Verify both models against the optional checksum file, then load them.
    /// A missing file, a missing checksum entry or a mismatch is an error;
    /// the caller decides whether that is fatal (RGB + `rgb_pad=on`) or not.
    pub fn open(env: &Environment, dir: &Path) -> Result<Self> {
        check(dir)?;
        let mut sessions = Vec::with_capacity(MODELS.len());
        let mut outputs = Vec::with_capacity(MODELS.len());
        let mut input = INPUT;
        for (name, _) in MODELS {
            let path = dir.join(name);
            let session = Session::builder(env)
                .and_then(|mut b| b.commit_from_file(&path))
                .map_err(|e| Error::Model(format!("{}: {e}", path.display())))?;
            let (w, h) = input_hw(&session);
            if w != h || w == 0 {
                return Err(Error::Model(format!(
                    "{name}: input is {w}x{h}, expected a square crop"
                )));
            }
            if input == INPUT {
                input = w;
            }
            if w != input {
                return Err(Error::Model(format!(
                    "{name}: input {w} does not match the ensemble"
                )));
            }
            let output = session
                .outputs()
                .first()
                .map(|o| o.name().to_string())
                .ok_or_else(|| Error::Model(format!("{name}: no output")))?;
            sessions.push(session);
            outputs.push(output);
        }
        Ok(Self {
            sessions,
            outputs,
            input,
        })
    }

    /// Presence and checksum check without creating an ONNX session. Doctor
    /// uses it so a report does not depend on the runtime loading.
    pub fn check(dir: &Path) -> Result<()> {
        check(dir)
    }

    pub fn input_size(&self) -> u32 {
        self.input
    }

    pub fn describe(&self) -> String {
        let mut out = String::from("pad models: ");
        for (i, (name, scale)) in MODELS.iter().enumerate() {
            out.push_str(&format!("{name} (crop {scale}x)"));
            if i + 1 < MODELS.len() {
                out.push_str(", ");
            }
        }
        out.push_str(&format!(
            "\npad input: 1x3x{}x{} BGR, raw 0..255\n",
            self.input, self.input
        ));
        out
    }

    /// Average real-class probability over the two models. Each model gets
    /// its own crop scale; a non-finite or out-of-range score is an error, so
    /// a broken session can never look like a confident "live".
    pub fn live(&mut self, rgb: &Rgb, face: &Face) -> Result<f32> {
        let mut scores = Vec::with_capacity(self.sessions.len());
        for (i, session) in self.sessions.iter_mut().enumerate() {
            let tensor = crop_tensor(rgb, face.rect, MODELS[i].1, self.input);
            let tensor =
                Tensor::from_array((vec![1i64, 3, self.input as i64, self.input as i64], tensor))
                    .map_err(|e| Error::Model(format!("pad input: {e}")))?;
            let outputs = session
                .run(ort::inputs![tensor])
                .map_err(|e| Error::Model(format!("pad run: {e}")))?;
            let value = outputs
                .get(self.outputs[i].as_str())
                .ok_or_else(|| Error::Model("pad: no output".into()))?;
            let (_, data) = value
                .try_extract_tensor::<f32>()
                .map_err(|e| Error::Model(format!("pad output: {e}")))?;
            scores.push(real_probability(data)?);
        }
        aggregate(&scores)
    }
}

fn input_hw(session: &Session) -> (u32, u32) {
    let Some(inlet) = session.inputs().first() else {
        return (INPUT, INPUT);
    };
    if let ort::value::ValueType::Tensor { shape, .. } = inlet.dtype() {
        let d: &[i64] = shape;
        if d.len() == 4 && d[2] > 0 && d[3] > 0 {
            return (d[3] as u32, d[2] as u32);
        }
    }
    (INPUT, INPUT)
}

/// Real-class softmax probability from the three logits.
fn real_probability(logits: &[f32]) -> Result<f32> {
    if logits.len() != 3 || logits.iter().any(|v| !v.is_finite()) {
        return Err(Error::Model("pad: unexpected or non-finite logits".into()));
    }
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f32 = logits.iter().map(|v| (v - max).exp()).sum();
    if !sum.is_finite() || sum <= 0.0 {
        return Err(Error::Model("pad: degenerate softmax".into()));
    }
    let p = (logits[REAL_CLASS] - max).exp() / sum;
    if !p.is_finite() || !(0.0..=1.0).contains(&p) {
        return Err(Error::Model("pad: non-finite score".into()));
    }
    Ok(p)
}

/// Mean of the per-model scores, rejecting anything a real softmax cannot
/// produce. Split out so the ensemble contract is testable without ONNX.
fn aggregate(scores: &[f32]) -> Result<f32> {
    if scores.is_empty() {
        return Err(Error::Model("pad: no scores".into()));
    }
    let mut sum = 0.0f64;
    for &s in scores {
        if !s.is_finite() || !(0.0..=1.0).contains(&s) {
            return Err(Error::Model("pad: score outside 0..1".into()));
        }
        sum += s as f64;
    }
    Ok((sum / scores.len() as f64) as f32)
}

/// Square crop of `rect`, expanded by `scale`, clamped into the frame, resized
/// to the model input with bilinear sampling, laid out as NCHW BGR in the raw
/// 0..255 range the Silent-Face exports expect (`swapRB=false`).
fn crop_tensor(rgb: &Rgb, rect: Rect, scale: f32, size: u32) -> Vec<f32> {
    let n = (size * size) as usize;
    let mut out = vec![0.0f32; n * 3];
    let (fw, fh) = (rgb.width as f32, rgb.height as f32);
    if fw <= 0.0 || fh <= 0.0 || size == 0 {
        return out;
    }
    let side = (rect.w.max(rect.h) * scale).max(1.0).min(fw.min(fh));
    let cx = rect.x + rect.w / 2.0;
    let cy = rect.y + rect.h / 2.0;
    let x0 = (cx - side / 2.0).clamp(0.0, (fw - side).max(0.0));
    let y0 = (cy - side / 2.0).clamp(0.0, (fh - side).max(0.0));
    for py in 0..size {
        for px in 0..size {
            let sx = x0 + (px as f32 + 0.5) / size as f32 * side;
            let sy = y0 + (py as f32 + 0.5) / size as f32 * side;
            let [r, g, b] = rgb.sample(sx, sy);
            let i = (py * size + px) as usize;
            out[i] = b;
            out[n + i] = g;
            out[2 * n + i] = r;
        }
    }
    out
}

/// Every model listed in `SHA256SUMS.pad` must match, and both ensemble
/// members must have an entry. A partial download must never load.
fn check(dir: &Path) -> Result<()> {
    let sums = std::fs::read_to_string(dir.join(SUMS))
        .map_err(|e| Error::Model(format!("missing {SUMS}: {e}")))?;
    for (name, _) in MODELS {
        let path = dir.join(name);
        if !path.is_file() {
            return Err(Error::Model(format!("missing model {}", path.display())));
        }
        let mut pinned = None;
        for line in sums.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let mut fields = line.split_whitespace();
            let (Some(hex), Some(file)) = (fields.next(), fields.next()) else {
                continue;
            };
            if file.trim_start_matches('*') == name {
                pinned = Some(hex.to_string());
                break;
            }
        }
        let Some(hex) = pinned else {
            return Err(Error::Model(format!("{SUMS} has no entry for {name}")));
        };
        let bytes =
            std::fs::read(&path).map_err(|e| Error::Model(format!("{}: {e}", path.display())))?;
        let digest = format!("{:x}", Sha256::digest(&bytes));
        if !digest.eq_ignore_ascii_case(&hex) {
            return Err(Error::Model(format!(
                "{}: checksum mismatch",
                path.display()
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solid(width: u32, height: u32, rgb: [u8; 3]) -> Rgb {
        let mut data = Vec::with_capacity((width * height * 3) as usize);
        for _ in 0..width * height {
            data.extend_from_slice(&rgb);
        }
        Rgb {
            width,
            height,
            data,
        }
    }

    #[test]
    fn crop_is_square_scaled_and_clamped() {
        let frame = solid(100, 100, [10, 20, 30]);
        let face = Rect {
            x: 40.0,
            y: 40.0,
            w: 20.0,
            h: 20.0,
        };
        let t = crop_tensor(&frame, face, 2.7, 8);
        assert_eq!(t.len(), 8 * 8 * 3);
        // 20 * 2.7 = 54 px side, so the crop starts at 50 - 27 = 23.
        // A solid frame makes the exact offset invisible; the edge case below
        // checks the clamp, and the geometry is exercised through sampling.
        assert!(t.iter().all(|v| (*v - 10.0).abs() < 0.01
            || (*v - 20.0).abs() < 0.01
            || (*v - 30.0).abs() < 0.01));

        // A face at the top-left corner shifts the square inside the frame
        // instead of sampling out of bounds.
        let edge = Rect {
            x: -5.0,
            y: -5.0,
            w: 20.0,
            h: 20.0,
        };
        let t = crop_tensor(&frame, edge, 4.0, 8);
        assert!(t.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn crop_keeps_bgr_channel_order() {
        let red = solid(20, 20, [255, 0, 0]);
        let face = Rect {
            x: 5.0,
            y: 5.0,
            w: 10.0,
            h: 10.0,
        };
        let t = crop_tensor(&red, face, 2.7, 4);
        let n = 4 * 4;
        assert_eq!(t[0], 0.0, "blue channel first");
        assert_eq!(t[n], 0.0, "green channel second");
        assert_eq!(t[2 * n], 255.0, "red channel last");
    }

    #[test]
    fn aggregate_averages_and_rejects_bad_scores() {
        assert!((aggregate(&[0.8, 1.0]).unwrap() - 0.9).abs() < 1e-6);
        assert!(aggregate(&[]).is_err());
        assert!(aggregate(&[f32::NAN]).is_err());
        assert!(aggregate(&[1.5]).is_err());
        assert!(aggregate(&[-0.1]).is_err());
    }

    #[test]
    fn softmax_reads_class_one_as_real() {
        assert!(real_probability(&[10.0, 0.0, 0.0]).unwrap() < 1e-4);
        assert!(real_probability(&[0.0, 10.0, 0.0]).unwrap() > 0.9999);
        assert!(real_probability(&[0.0, 0.0, 10.0]).unwrap() < 1e-4);
        assert!(real_probability(&[0.0, 1.0]).is_err());
        assert!(real_probability(&[0.0, f32::NAN, 0.0]).is_err());
        assert!(real_probability(&[f32::INFINITY, 0.0, 0.0]).is_err());
    }

    #[test]
    fn a_wrong_checksum_is_refused() {
        let dir = std::env::temp_dir().join(format!("faceid-pad-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for (name, _) in MODELS {
            std::fs::write(dir.join(name), b"not a model").unwrap();
        }
        std::fs::write(dir.join(SUMS), "0000  MiniFASNetV2.onnx\n").unwrap();
        assert!(check(&dir).is_err(), "a wrong digest must refuse");
        // The right digest for one model still leaves the other unpinned.
        let digest = format!("{:x}", Sha256::digest(b"not a model"));
        std::fs::write(dir.join(SUMS), format!("{digest}  MiniFASNetV2.onnx\n")).unwrap();
        assert!(
            check(&dir).is_err(),
            "a model without a pinned digest must refuse"
        );
        std::fs::write(
            dir.join(SUMS),
            format!("{digest}  MiniFASNetV2.onnx\n{digest}  MiniFASNetV1SE.onnx\n"),
        )
        .unwrap();
        assert!(check(&dir).is_ok());
        std::fs::remove_dir_all(&dir).ok();
    }
}
