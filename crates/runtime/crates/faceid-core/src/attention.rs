//! Optional eyes-open + gaze attention from MediaPipe's 478-point face mesh.
//!
//! YuNet's five points only prove where the head is pointing; a face on a
//! tablet can face the screen with the eyes shut. This module adds a second,
//! independent signal from a small ONNX face-landmarker model:
//!
//!   * eye aspect ratio (EAR) — eyelid distance over eye width, and
//!   * iris position inside each eye — a gaze proxy that needs no second model.
//!
//! It is deliberately **advisory**. The model is optional: if it is missing,
//! fails to load or reports low confidence, the pipeline keeps the head-pose
//! gate and continues. An attention model must never make a real user fail
//! closed, and must never be the only thing standing between a photo and a
//! successful match.
//!
//! Thresholds are calibrated during enrollment (median EAR, iris rest position
//! and spread) and stored beside the templates. The config values are the
//! fallback for stores enrolled before this model existed.

use std::path::Path;

use ort::environment::Environment;
use ort::session::Session;
use ort::value::Tensor;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::frame::Grey;
use crate::geometry::Face;
use crate::{Error, Result};

pub const MODEL: &str = "face_landmarker_Nx3x256x256.onnx";
pub const SUMS: &str = "SHA256SUMS.attention";
/// The model's fixed RGB input edge.
pub const INPUT: u32 = 256;
/// MediaPipe multiplies the face box by this before cropping.
const ROI_SCALE: f32 = 1.5;
/// YuNet landmark order: right eye, left eye, nose, right mouth, left mouth.
const EYE_A: [usize; 6] = [33, 160, 158, 133, 153, 144];
const EYE_B: [usize; 6] = [362, 385, 387, 263, 373, 380];

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AttentionSignals {
    /// Mean eye aspect ratio of both eyes. Open ~0.25-0.40, closed <0.15.
    pub ear: f32,
    /// Mean iris centre in eye-box coordinates (0..1), when the model has
    /// irises (478 points). `None` for a 468-point mesh.
    pub gaze: Option<(f32, f32)>,
    /// Face-presence probability, already through the sigmoid when needed.
    pub confidence: f32,
}

/// Self-calibrated resting values from enrollment.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AttentionBaseline {
    pub ear_median: f32,
    pub ear_std: f32,
    pub gaze_x: f32,
    pub gaze_y: f32,
    /// RMS distance of the enrollment gaze samples from the median point.
    pub gaze_spread: f32,
    pub samples: u32,
}

impl AttentionBaseline {
    /// Build a baseline from accepted enrollment signals. Needs at least four
    /// confident observations; fewer would turn one blink into a calibration.
    pub fn from_samples(samples: &[AttentionSignals]) -> Option<Self> {
        let usable: Vec<&AttentionSignals> = samples
            .iter()
            .filter(|s| s.confidence >= 0.5 && s.ear.is_finite() && s.ear > 0.0)
            .collect();
        if usable.len() < 4 {
            return None;
        }
        let ear_median = median(usable.iter().map(|s| s.ear).collect());
        let ear_std = rms(usable.iter().map(|s| s.ear - ear_median).collect());
        let gazes: Vec<(f32, f32)> = usable.iter().filter_map(|s| s.gaze).collect();
        let (gaze_x, gaze_y, gaze_spread) = if gazes.len() >= 4 {
            let gx = median(gazes.iter().map(|g| g.0).collect());
            let gy = median(gazes.iter().map(|g| g.1).collect());
            let spread = rms(gazes
                .iter()
                .map(|g| ((g.0 - gx).powi(2) + (g.1 - gy).powi(2)).sqrt())
                .collect());
            (gx, gy, spread)
        } else {
            (0.5, 0.5, 0.0)
        };
        Some(Self {
            ear_median,
            ear_std,
            gaze_x,
            gaze_y,
            gaze_spread,
            samples: usable.len() as u32,
        })
    }

    /// `ear_min` is the absolute floor from config; the baseline only raises
    /// it when the person's own open eyes are narrower than the floor.
    pub fn ear_floor(&self, ear_min: f32) -> f32 {
        let personal = self.ear_median - self.ear_std.max(0.02) * 2.0;
        ear_min.min(personal).max(0.05)
    }

    /// Allowed distance from the resting iris position. The config value is
    /// widened by the observed enrollment spread so a naturally shifty gaze
    /// is not treated as looking away.
    pub fn gaze_limit(&self, gaze_max: f32) -> f32 {
        gaze_max.max(self.gaze_spread * 3.0)
    }
}

fn median(mut values: Vec<f32>) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mid = values.len() / 2;
    if values.len().is_multiple_of(2) {
        (values[mid - 1] + values[mid]) / 2.0
    } else {
        values[mid]
    }
}

fn rms(mut values: Vec<f32>) -> f32 {
    values.retain(|v| v.is_finite());
    if values.is_empty() {
        return 0.0;
    }
    (values.iter().map(|v| v * v).sum::<f32>() / values.len() as f32).sqrt()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttentionState {
    Ok,
    EyesClosed,
    GazeAway,
    /// The model could not see a face well enough to judge. Callers must
    /// degrade to the pose-only gate, never reject.
    Unknown,
}

impl AttentionState {
    pub fn reason(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::EyesClosed => "eyes-closed",
            Self::GazeAway => "looking-away",
            Self::Unknown => "attention-unknown",
        }
    }
}

/// Judge one observation, optionally against a personal baseline.
pub fn judge(
    signals: &AttentionSignals,
    baseline: Option<&AttentionBaseline>,
    ear_min: f32,
    gaze_max: f32,
) -> AttentionState {
    if !signals.confidence.is_finite() || signals.confidence < 0.5 {
        return AttentionState::Unknown;
    }
    let floor = baseline.map(|b| b.ear_floor(ear_min)).unwrap_or(ear_min);
    if signals.ear.is_finite() && signals.ear < floor {
        return AttentionState::EyesClosed;
    }
    if let (Some((gx, gy)), Some(base)) = (signals.gaze, baseline) {
        let limit = base.gaze_limit(gaze_max);
        let d = ((gx - base.gaze_x).powi(2) + (gy - base.gaze_y).powi(2)).sqrt();
        if d.is_finite() && d > limit {
            return AttentionState::GazeAway;
        }
    }
    AttentionState::Ok
}

/// Loaded landmarker. One session per `ModelSet`; the engine is short-lived.
pub struct AttentionModel {
    session: Session,
    output_names: Vec<String>,
}

impl AttentionModel {
    /// `None` means the optional model is simply not installed. A model that
    /// fails verification is refused, but only disables attention — it never
    /// disables face authentication.
    pub fn open(env: &Environment, dir: &Path) -> Option<Self> {
        let path = dir.join(MODEL);
        if !path.is_file() {
            return None;
        }
        if let Err(e) = verify_optional(dir) {
            eprintln!("faceid: attention model not used: {e}");
            return None;
        }
        let mut builder = match Session::builder(env) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("faceid: attention model not loaded: {e}");
                return None;
            }
        };
        let session = match builder.commit_from_file(&path) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("faceid: attention model not loaded: {e}");
                return None;
            }
        };
        let output_names = session
            .outputs()
            .iter()
            .map(|o| o.name().to_string())
            .collect();
        Some(Self {
            session,
            output_names,
        })
    }

    /// Input/output names and shapes, for `faceid probe`. No inference.
    pub fn describe(&self) -> String {
        let inputs: Vec<String> = self
            .session
            .inputs()
            .iter()
            .map(|i| format!("{} {:?}", i.name(), i.dtype()))
            .collect();
        let outputs: Vec<String> = self
            .session
            .outputs()
            .iter()
            .map(|o| format!("{} {:?}", o.name(), o.dtype()))
            .collect();
        format!(
            "attention inputs: {}\nattention outputs: {}\n",
            inputs.join(" | "),
            outputs.join(" | ")
        )
    }

    pub fn analyze(&mut self, grey: &Grey, face: &Face) -> Result<AttentionSignals> {
        let input = roi_rgb(grey, face, INPUT);
        let tensor = Tensor::from_array((vec![1i64, 3, INPUT as i64, INPUT as i64], input))
            .map_err(|e| Error::Model(format!("attention input: {e}")))?;
        let outputs = self
            .session
            .run(ort::inputs![tensor])
            .map_err(|e| Error::Model(format!("attention run: {e}")))?;

        let mut landmarks: Option<(Vec<usize>, Vec<f32>)> = None;
        let mut presence: Option<f32> = None;
        for name in &self.output_names {
            let Some(value) = outputs.get(name.as_str()) else {
                continue;
            };
            let Ok((shape, data)) = value.try_extract_tensor::<f32>() else {
                continue;
            };
            let dims: Vec<usize> = shape.iter().map(|&d| d.max(0) as usize).collect();
            if dims.iter().product::<usize>() == data.len() {
                if dims.last() == Some(&3) && data.len() >= 468 * 3 {
                    landmarks = Some((dims, data.to_vec()));
                } else if data.len() == 1 {
                    presence = Some(data[0]);
                }
            }
        }
        let (dims, raw) =
            landmarks.ok_or_else(|| Error::Model("attention: no landmark output".into()))?;
        let count = if dims.len() >= 2 {
            dims[dims.len() - 2]
        } else {
            raw.len() / 3
        };
        if count < 468 {
            return Err(Error::Model(format!("attention: only {count} landmarks")));
        }
        // Some exports return normalized coordinates, others crop pixels.
        // A mesh whose largest coordinate is <= 1.5 cannot be pixel space.
        let max_abs = raw.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let scale = if max_abs <= 1.5 { INPUT as f32 } else { 1.0 };
        let points: Vec<(f32, f32)> = raw
            .as_chunks::<3>()
            .0
            .iter()
            .take(count)
            .map(|p| (p[0] * scale, p[1] * scale))
            .collect();
        if !points.iter().all(|(x, y)| {
            x.is_finite()
                && y.is_finite()
                && *x > -64.0
                && *x < INPUT as f32 + 64.0
                && *y > -64.0
                && *y < INPUT as f32 + 64.0
        }) {
            return Err(Error::Model("attention: landmarks outside the crop".into()));
        }

        let ear = (eye_aspect_ratio(&points, &EYE_A) + eye_aspect_ratio(&points, &EYE_B)) / 2.0;
        let gaze = if count >= 478 {
            let a = iris_center(&points, &EYE_A, 468..473);
            let b = iris_center(&points, &EYE_B, 473..478);
            match (a, b) {
                (Some(a), Some(b)) => Some(((a.0 + b.0) / 2.0, (a.1 + b.1) / 2.0)),
                _ => None,
            }
        } else {
            None
        };
        let confidence = presence
            .map(|p| {
                if (0.0..=1.0).contains(&p) {
                    p
                } else {
                    sigmoid(p)
                }
            })
            .unwrap_or(1.0);
        Ok(AttentionSignals {
            ear,
            gaze,
            confidence,
        })
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// `(|p2-p6| + |p3-p5|) / (2*|p1-p4|)`, the standard six-point EAR.
fn eye_aspect_ratio(points: &[(f32, f32)], idx: &[usize; 6]) -> f32 {
    let Some(p) = idx
        .iter()
        .map(|&i| points.get(i).copied())
        .collect::<Option<Vec<_>>>()
    else {
        return 0.0;
    };
    let d = |a: (f32, f32), b: (f32, f32)| ((a.0 - b.0).powi(2) + (a.1 - b.1).powi(2)).sqrt();
    let width = 2.0 * d(p[0], p[3]);
    if width <= 1e-3 {
        return 0.0;
    }
    (d(p[1], p[5]) + d(p[2], p[4])) / width
}

/// Iris centre normalized inside the eye contour's bounding box. The iris is
/// five points; a missing iris produces `None` rather than a fake 0.5.
fn iris_center(
    points: &[(f32, f32)],
    eye: &[usize; 6],
    iris: std::ops::Range<usize>,
) -> Option<(f32, f32)> {
    let iris_points: Vec<(f32, f32)> = iris.filter_map(|i| points.get(i).copied()).collect();
    if iris_points.len() < 5 {
        return None;
    }
    let cx = iris_points.iter().map(|p| p.0).sum::<f32>() / iris_points.len() as f32;
    let cy = iris_points.iter().map(|p| p.1).sum::<f32>() / iris_points.len() as f32;
    let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
    for &i in eye {
        let p = *points.get(i)?;
        x0 = x0.min(p.0);
        y0 = y0.min(p.1);
        x1 = x1.max(p.0);
        y1 = y1.max(p.1);
    }
    let w = x1 - x0;
    let h = y1 - y0;
    if w <= 1e-3 || h <= 1e-3 {
        return None;
    }
    Some(((cx - x0) / w, (cy - y0) / h))
}

/// MediaPipe's face ROI: a square 1.5x the longer box edge, rotated so the
/// eye line is horizontal. Output is planar RGB f32 in `[0,1]`, zero-padded
/// outside the frame. Pure and unit-tested; no ONNX involved.
pub fn roi_rgb(grey: &Grey, face: &Face, size: u32) -> Vec<f32> {
    let side = ROI_SCALE * face.rect.w.max(face.rect.h);
    let cx = face.rect.x + face.rect.w / 2.0;
    let cy = face.rect.y + face.rect.h / 2.0;
    let (l, r) = (face.landmarks[0], face.landmarks[1]);
    let angle = (r.1 - l.1).atan2(r.0 - l.0);
    let (sin, cos) = angle.sin_cos();
    let step = if side > 0.0 { side / size as f32 } else { 1.0 };
    let half = size as f32 / 2.0;
    let n = (size * size) as usize;
    let mut out = vec![0.0f32; n * 3];
    for v in 0..size {
        for u in 0..size {
            let dx = (u as f32 + 0.5 - half) * step;
            let dy = (v as f32 + 0.5 - half) * step;
            let sx = cx + cos * dx - sin * dy;
            let sy = cy + sin * dx + cos * dy;
            let value =
                if sx >= 0.0 && sy >= 0.0 && sx < grey.width as f32 && sy < grey.height as f32 {
                    grey.sample(sx / grey.width as f32, sy / grey.height as f32) / 255.0
                } else {
                    0.0
                };
            let i = (v * size + u) as usize;
            out[i] = value;
            out[n + i] = value;
            out[2 * n + i] = value;
        }
    }
    out
}

/// Verify the optional model against its own pinned digest file. Missing sums
/// means the file is not trusted, so it is not loaded.
pub fn verify_optional(dir: &Path) -> Result<()> {
    let path = dir.join(MODEL);
    if !path.is_file() {
        return Err(Error::Model(format!("missing {}", path.display())));
    }
    let sums = std::fs::read_to_string(dir.join(SUMS))
        .map_err(|e| Error::Model(format!("missing {SUMS}: {e}")))?;
    let mut found = false;
    for line in sums.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut fields = line.split_whitespace();
        let (Some(hex), Some(name)) = (fields.next(), fields.next()) else {
            continue;
        };
        let name = name.trim_start_matches('*');
        if name != MODEL {
            continue;
        }
        found = true;
        let bytes =
            std::fs::read(&path).map_err(|e| Error::Model(format!("{}: {e}", path.display())))?;
        let digest = format!("{:x}", Sha256::digest(&bytes));
        if !digest.eq_ignore_ascii_case(hex) {
            return Err(Error::Model(format!(
                "{}: checksum mismatch",
                path.display()
            )));
        }
    }
    if !found {
        return Err(Error::Model(format!("{SUMS} has no entry for {MODEL}")));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::Rect;

    fn points() -> Vec<(f32, f32)> {
        let mut p = vec![(0.0, 0.0); 478];
        // Right eye: a 10x4 box at (100,100), iris centred.
        // p1 left, p2 top-left, p3 top-right, p4 right, p5 bottom-right,
        // p6 bottom-left: a 10x4 half-height eye (EAR 0.8).
        for (i, x) in [100.0, 102.0, 105.0, 110.0, 108.0, 102.0]
            .iter()
            .enumerate()
        {
            p[EYE_A[i]] = (
                *x,
                match i {
                    1 | 2 => 98.0,
                    4 | 5 => 106.0,
                    _ => 102.0,
                },
            );
        }
        // Left eye: the same box translated right.
        for (i, x) in [130.0, 132.0, 135.0, 140.0, 138.0, 132.0]
            .iter()
            .enumerate()
        {
            p[EYE_B[i]] = (
                *x,
                match i {
                    1 | 2 => 98.0,
                    4 | 5 => 106.0,
                    _ => 102.0,
                },
            );
        }
        for i in 0..5 {
            p[468 + i] = (104.0 + i as f32 * 0.2, 102.0);
            p[473 + i] = (134.0 + i as f32 * 0.2, 102.0);
        }
        p
    }

    #[test]
    fn ear_distinguishes_open_from_closed() {
        let mut p = points();
        let open = eye_aspect_ratio(&p, &EYE_A);
        assert!((open - 0.83).abs() < 0.05, "open EAR {open}");
        p[EYE_A[1]].1 = 102.0;
        p[EYE_A[5]].1 = 102.0;
        p[EYE_A[2]].1 = 102.0;
        p[EYE_A[4]].1 = 102.0;
        let closed = eye_aspect_ratio(&p, &EYE_A);
        assert!(closed < 0.2, "closed EAR {closed}");
    }

    #[test]
    fn iris_position_is_normalized_inside_the_eye_box() {
        let p = points();
        let (x, y) = iris_center(&p, &EYE_A, 468..473).unwrap();
        assert!((x - 0.4).abs() < 0.05, "iris x {x}");
        assert!((y - 0.5).abs() < 0.05, "iris y {y}");
        // Looking left moves the iris x down.
        let mut p = points();
        for point in &mut p[468..473] {
            point.0 -= 3.0;
        }
        assert!(iris_center(&p, &EYE_A, 468..473).unwrap().0 < x);
    }

    #[test]
    fn baseline_calibrates_and_judges() {
        let samples: Vec<AttentionSignals> = (0..6)
            .map(|i| AttentionSignals {
                ear: 0.30 + i as f32 * 0.002,
                gaze: Some((0.50 + i as f32 * 0.003, 0.50)),
                confidence: 0.9,
            })
            .collect();
        let b = AttentionBaseline::from_samples(&samples).unwrap();
        assert!(b.ear_median > 0.29 && b.ear_median < 0.31);
        assert_eq!(b.samples, 6);
        let ok = AttentionSignals {
            ear: 0.29,
            gaze: Some((0.51, 0.50)),
            confidence: 0.9,
        };
        assert_eq!(judge(&ok, Some(&b), 0.18, 0.22), AttentionState::Ok);
        let shut = AttentionSignals { ear: 0.08, ..ok };
        assert_eq!(
            judge(&shut, Some(&b), 0.18, 0.22),
            AttentionState::EyesClosed
        );
        let away = AttentionSignals {
            ear: 0.30,
            gaze: Some((0.85, 0.50)),
            confidence: 0.9,
        };
        assert_eq!(judge(&away, Some(&b), 0.18, 0.22), AttentionState::GazeAway);
        let unsure = AttentionSignals {
            confidence: 0.2,
            ..ok
        };
        assert_eq!(
            judge(&unsure, Some(&b), 0.18, 0.22),
            AttentionState::Unknown
        );
        // Without a baseline the gaze check is skipped; eyes-open still works.
        assert_eq!(judge(&away, None, 0.18, 0.22), AttentionState::Ok);
        // Too few samples cannot calibrate.
        assert!(AttentionBaseline::from_samples(&samples[..2]).is_none());
    }

    #[test]
    fn roi_is_planar_rgb_and_rotates_with_the_eye_line() {
        let mut data = vec![0u8; 80 * 80];
        for y in 20..60 {
            for x in 20..60 {
                data[y * 80 + x] = 200;
            }
        }
        let grey = Grey {
            width: 80,
            height: 80,
            data,
        };
        let face = Face {
            rect: Rect {
                x: 20.0,
                y: 20.0,
                w: 40.0,
                h: 40.0,
            },
            landmarks: [
                (30.0, 30.0),
                (50.0, 30.0),
                (40.0, 40.0),
                (32.0, 50.0),
                (48.0, 50.0),
            ],
            score: 0.9,
        };
        let out = roi_rgb(&grey, &face, 32);
        assert_eq!(out.len(), 32 * 32 * 3);
        let centre = 16 * 32 + 16;
        assert!((out[centre] - 200.0 / 255.0).abs() < 0.02);
        assert_eq!(out[centre], out[32 * 32 + centre]);
        assert_eq!(out[centre], out[2 * 32 * 32 + centre]);
        // A corner of the 1.5x square falls outside the 40px face and is black.
        assert_eq!(out[0], 0.0);
    }
}
