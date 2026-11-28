//! Small, dependency-free geometry used by detection and recognition.
//!
//! Everything here is pure arithmetic so it can be unit-tested without a
//! camera, a model, or a running ONNX Runtime.

pub type Point = (f32, f32);

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl Rect {
    pub fn area(&self) -> f32 {
        self.w.max(0.0) * self.h.max(0.0)
    }
    pub fn iou(&self, other: &Rect) -> f32 {
        let x0 = self.x.max(other.x);
        let y0 = self.y.max(other.y);
        let x1 = (self.x + self.w).min(other.x + other.w);
        let y1 = (self.y + self.h).min(other.y + other.h);
        let inter = (x1 - x0).max(0.0) * (y1 - y0).max(0.0);
        let union = self.area() + other.area() - inter;
        if union <= 0.0 { 0.0 } else { inter / union }
    }
    pub fn clamp(&self, width: u32, height: u32) -> Self {
        let x = self.x.clamp(0.0, width as f32 - 1.0);
        let y = self.y.clamp(0.0, height as f32 - 1.0);
        let w = self.w.min(width as f32 - x).max(1.0);
        let h = self.h.min(height as f32 - y).max(1.0);
        Self { x, y, w, h }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Face {
    pub rect: Rect,
    /// YuNet's five landmarks: right eye, left eye, nose, right mouth, left mouth.
    pub landmarks: [Point; 5],
    pub score: f32,
}

/// Keep the strongest box per overlapping cluster (standard greedy NMS).
pub fn nms(mut faces: Vec<Face>, threshold: f32) -> Vec<Face> {
    faces.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut kept: Vec<Face> = Vec::new();
    for face in faces {
        if kept.iter().any(|k| k.rect.iou(&face.rect) > threshold) {
            continue;
        }
        kept.push(face);
    }
    kept
}

/// Cosine similarity of two L2-normalised embeddings. Returns 0 on a
/// degenerate input — a zero vector must never be able to match anyone.
pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (x, y) in a.iter().zip(b) {
        dot += (*x as f64) * (*y as f64);
        na += (*x as f64) * (*x as f64);
        nb += (*y as f64) * (*y as f64);
    }
    if na <= f64::EPSILON || nb <= f64::EPSILON {
        return 0.0;
    }
    (dot / (na.sqrt() * nb.sqrt())) as f32
}

pub fn normalize(v: &mut [f32]) {
    let n = v
        .iter()
        .map(|x| (*x as f64) * (*x as f64))
        .sum::<f64>()
        .sqrt();
    if n > f64::EPSILON {
        for x in v.iter_mut() {
            *x = (*x as f64 / n) as f32;
        }
    }
}

/// Canonical SFace landmark positions for a 112x112 crop (OpenCV Zoo).
pub const SFACE_DST: [Point; 5] = [
    (38.2946, 51.6963),
    (73.5318, 51.5014),
    (56.0252, 71.7366),
    (41.5493, 92.3655),
    (70.7299, 92.2041),
];

/// Least-squares similarity transform (scale, rotation, translation) from the
/// five detected landmarks onto `SFACE_DST`. Solving the 2x2 normal equations
/// avoids bringing a linear-algebra crate into the privileged path.
pub fn similarity_transform(src: &[Point; 5], dst: &[Point; 5]) -> Option<[f32; 6]> {
    let n = src.len() as f64;
    let mut sx = 0.0;
    let mut sy = 0.0;
    let mut dx = 0.0;
    let mut dy = 0.0;
    for ((x, y), (u, v)) in src.iter().zip(dst) {
        sx += *x as f64;
        sy += *y as f64;
        dx += *u as f64;
        dy += *v as f64;
    }
    let (sx, sy, dx, dy) = (sx / n, sy / n, dx / n, dy / n);
    let mut sxx = 0.0;
    let mut syy = 0.0;
    let mut sxd = 0.0;
    let mut syd = 0.0;
    for ((x, y), (u, v)) in src.iter().zip(dst) {
        let (px, py) = (*x as f64 - sx, *y as f64 - sy);
        let (qx, qy) = (*u as f64 - dx, *v as f64 - dy);
        sxx += px * px;
        syy += py * py;
        sxd += px * qx + py * qy;
        syd += px * qy - py * qx;
    }
    let denom = sxx + syy;
    if denom <= f64::EPSILON {
        return None;
    }
    let (a, b) = (sxd / denom, syd / denom); // [a -b; b a]
    let tx = dx - a * sx + b * sy;
    let ty = dy - b * sx - a * sy;
    Some([
        a as f32, -b as f32, tx as f32, b as f32, a as f32, ty as f32,
    ])
}

/// Warp a greyscale plane into a fixed-size aligned face crop. The returned
/// vector is one channel of **raw [0,255] pixels** (duplicated into three by
/// the caller). OpenCV's `FaceRecognizerSF::feature` uses
/// `blobFromImage(..., scalefactor=1)`, so SFace expects 0..255, not 0..1.
pub fn align(grey: &crate::frame::Grey, face: &Face, size: u32) -> Vec<f32> {
    let Some(m) = similarity_transform(&face.landmarks, &SFACE_DST) else {
        return vec![0.0; (size * size) as usize];
    };
    let mut out = vec![0.0f32; (size * size) as usize];
    for y in 0..size {
        for x in 0..size {
            // Inverse map: destination -> source.
            let (u, v) = (x as f32, y as f32);
            let det = m[0] * m[4] - m[1] * m[3];
            if det.abs() < 1e-6 {
                continue;
            }
            let px = u - m[2];
            let py = v - m[5];
            let sx = (m[4] * px - m[1] * py) / det;
            let sy = (-m[3] * px + m[0] * py) / det;
            out[(y * size + x) as usize] =
                grey.sample(sx / grey.width as f32, sy / grey.height as f32);
        }
    }
    out
}

/// Head yaw/pitch proxy from the five landmarks. The eye line and the
/// eye-nose geometry give a usable "is the head facing the screen" gate
/// without an extra model. Values are in degrees, roughly.
pub fn head_pose(face: &Face) -> (f32, f32) {
    let (re, le, nose, rm, lm) = (
        face.landmarks[0],
        face.landmarks[1],
        face.landmarks[2],
        face.landmarks[3],
        face.landmarks[4],
    );
    let eye_mid = ((re.0 + le.0) / 2.0, (re.1 + le.1) / 2.0);
    let mouth_mid = ((rm.0 + lm.0) / 2.0, (rm.1 + lm.1) / 2.0);
    let eye_span = (le.0 - re.0).abs().max(1.0);
    // Nose displaced sideways from the vertical face axis => yaw.
    let axis_x = (eye_mid.0 + mouth_mid.0) / 2.0;
    let yaw = ((nose.0 - axis_x) / eye_span * 90.0).clamp(-90.0, 90.0);
    let roll = (le.1 - re.1).atan2(le.0 - re.0).to_degrees();
    (yaw, roll)
}

/// A coarse pitch from the five points: the nose sitting above the midpoint
/// between the eyes and the mouth means the head is tilted up. This is only
/// used for enrollment guidance, never for a security decision.
pub fn head_pitch(face: &Face) -> f32 {
    let (re, le, nose, rm, lm) = (
        face.landmarks[0],
        face.landmarks[1],
        face.landmarks[2],
        face.landmarks[3],
        face.landmarks[4],
    );
    let eye_y = (re.1 + le.1) / 2.0;
    let mouth_y = (rm.1 + lm.1) / 2.0;
    let span = (mouth_y - eye_y).abs().max(1.0);
    (((eye_y + mouth_y) / 2.0 - nose.1) / span * 90.0).clamp(-90.0, 90.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn face(x: f32, score: f32) -> Face {
        Face {
            rect: Rect {
                x,
                y: 0.0,
                w: 10.0,
                h: 10.0,
            },
            landmarks: [(0.0, 0.0); 5],
            score,
        }
    }

    #[test]
    fn iou_basics() {
        let a = Rect {
            x: 0.0,
            y: 0.0,
            w: 10.0,
            h: 10.0,
        };
        assert_eq!(a.iou(&a), 1.0);
        assert_eq!(a.iou(&Rect { x: 10.0, ..a }), 0.0);
        assert!((a.iou(&Rect { x: 5.0, ..a }) - 1.0 / 3.0).abs() < 1e-5);
    }

    #[test]
    fn pitch_reads_the_nose_above_or_below_the_midline() {
        let mut f = Face {
            rect: Rect {
                x: 0.0,
                y: 0.0,
                w: 20.0,
                h: 50.0,
            },
            landmarks: [(0.0, 0.0); 5],
            score: 0.9,
        };
        f.landmarks[0] = (40.0, 100.0); // right eye
        f.landmarks[1] = (60.0, 100.0); // left eye
        f.landmarks[3] = (45.0, 140.0); // right mouth
        f.landmarks[4] = (55.0, 140.0); // left mouth
        f.landmarks[2] = (50.0, 120.0);
        assert!(head_pitch(&f).abs() < 1.0, "nose on the midline is level");
        f.landmarks[2] = (50.0, 110.0);
        assert!(head_pitch(&f) > 15.0, "a high nose means looking up");
        f.landmarks[2] = (50.0, 130.0);
        assert!(head_pitch(&f) < -15.0, "a low nose means looking down");
    }

    #[test]
    fn nms_keeps_best() {
        let kept = nms(vec![face(0.0, 0.7), face(1.0, 0.9), face(30.0, 0.5)], 0.4);
        assert_eq!(kept.len(), 2);
        assert_eq!(kept[0].score, 0.9);
        assert_eq!(kept[1].score, 0.5);
    }

    #[test]
    fn cosine_and_zero_vector() {
        assert!((cosine(&[1.0, 0.0], &[1.0, 0.0]) - 1.0).abs() < 1e-6);
        assert!((cosine(&[1.0, 0.0], &[0.0, 1.0])).abs() < 1e-6);
        assert_eq!(cosine(&[0.0, 0.0], &[1.0, 0.0]), 0.0);
        assert_eq!(cosine(&[1.0], &[1.0, 2.0]), 0.0);
    }

    #[test]
    fn similarity_transform_maps_landmarks() {
        // A translated/scaled version of the canonical landmarks.
        let src: [Point; 5] = SFACE_DST.map(|(x, y)| (x * 2.0 + 30.0, y * 2.0 + 10.0));
        let m = similarity_transform(&src, &SFACE_DST).unwrap();
        for (s, d) in src.iter().zip(SFACE_DST) {
            let x = m[0] * s.0 + m[1] * s.1 + m[2];
            let y = m[3] * s.0 + m[4] * s.1 + m[5];
            assert!((x - d.0).abs() < 0.01, "x {x} vs {}", d.0);
            assert!((y - d.1).abs() < 0.01, "y {y} vs {}", d.1);
        }
    }

    #[test]
    fn align_keeps_the_raw_pixel_range_for_sface() {
        use crate::frame::Grey;
        let g = Grey {
            width: 16,
            height: 16,
            data: vec![200; 256],
        };
        let f = Face {
            rect: Rect {
                x: 2.0,
                y: 2.0,
                w: 12.0,
                h: 12.0,
            },
            landmarks: [
                (6.0, 6.0),
                (10.0, 6.0),
                (8.0, 9.0),
                (6.0, 12.0),
                (10.0, 12.0),
            ],
            score: 0.9,
        };
        let crop = align(&g, &f, 8);
        assert_eq!(crop.len(), 64);
        assert!(crop.iter().all(|v| (0.0..=255.0).contains(v)));
        assert!(
            crop[0] > 100.0,
            "SFace takes 0..255; a [0,1] crop breaks recognition"
        );
    }

    #[test]
    fn head_pose_is_zero_for_symmetric_face() {
        let f = Face {
            rect: Rect {
                x: 0.0,
                y: 0.0,
                w: 100.0,
                h: 100.0,
            },
            landmarks: [
                (30.0, 40.0),
                (70.0, 40.0),
                (50.0, 60.0),
                (35.0, 80.0),
                (65.0, 80.0),
            ],
            score: 0.9,
        };
        let (yaw, roll) = head_pose(&f);
        assert!(yaw.abs() < 1.0);
        assert!(roll.abs() < 1.0);
    }
}
