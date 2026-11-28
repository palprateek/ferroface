use super::Error;

const SCORE: f32 = 0.80;
const NMS: f32 = 0.30;
const TOP_K: usize = 5;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Face {
    /// Unclipped left, top, width, height in camera pixels.
    pub bounds: [f32; 4],
    pub landmarks: [[f32; 2]; 5],
    pub score: f32,
}

#[derive(Debug)]
pub struct Detection {
    pub faces: Vec<Face>,
    pub count: usize,
    pub largest: Option<Face>,
}

impl Detection {
    pub fn new(faces: Vec<Face>, min_width: f32) -> Self {
        let mut largest: Option<Face> = None;
        let mut count = 0;
        for &face in &faces {
            count += usize::from(face.bounds[2] >= min_width);
            if largest.is_none_or(|prev| face.bounds[2] > prev.bounds[2]) {
                largest = Some(face);
            }
        }
        Self {
            faces,
            count,
            largest,
        }
    }
}

pub struct Head<'a> {
    pub stride: usize,
    pub class: &'a [f32],
    pub object: &'a [f32],
    pub boxes: &'a [f32],
    pub landmarks: &'a [f32],
}

/// YuNet's OpenCV postprocessor: stride, row and column order before a
/// stable score sort; integer rectangles for NMS only.
pub fn decode_heads(width: usize, height: usize, heads: &[Head<'_>]) -> Result<Vec<Face>, Error> {
    let valid_grid =
        width > 0 && height > 0 && width.is_multiple_of(32) && height.is_multiple_of(32);
    if !valid_grid || heads.len() != 3 {
        return Err(Error::ModelShape("YuNet padded grid"));
    }
    let mut faces = Vec::new();
    for (head, stride) in heads.iter().zip([8, 16, 32]) {
        let cols = width / stride;
        let cells = cols
            .checked_mul(height / stride)
            .ok_or(Error::ModelShape("YuNet grid overflow"))?;
        if head.stride != stride
            || head.class.len() != cells
            || head.object.len() != cells
            || head.boxes.len().checked_div(4) != Some(cells)
            || !head.boxes.len().is_multiple_of(4)
            || head.landmarks.len().checked_div(10) != Some(cells)
            || !head.landmarks.len().is_multiple_of(10)
        {
            return Err(Error::ModelShape("YuNet head lengths"));
        }
        for i in 0..cells {
            let (class, object) = (head.class[i], head.object[i]);
            if !class.is_finite() || !object.is_finite() {
                return Err(Error::ModelShape("nonfinite YuNet confidence"));
            }
            let score = (class.clamp(0.0, 1.0) * object.clamp(0.0, 1.0)).sqrt();
            if score < SCORE {
                continue;
            }
            let (x, y, s) = ((i % cols) as f32, (i / cols) as f32, stride as f32);
            let b = &head.boxes[i * 4..][..4];
            let (w, h) = (b[2].exp() * s, b[3].exp() * s);
            let bounds = [(x + b[0]) * s - w * 0.5, (y + b[1]) * s - h * 0.5, w, h];
            let landmarks = std::array::from_fn(|k| {
                [
                    (head.landmarks[i * 10 + k * 2] + x) * s,
                    (head.landmarks[i * 10 + k * 2 + 1] + y) * s,
                ]
            });
            // Do not send invalid coordinates into integer NMS or alignment.
            if !bounds
                .iter()
                .chain(landmarks.iter().flatten())
                .all(|v| v.is_finite() && v.abs() < 16384.0)
                || w <= 0.0
                || h <= 0.0
            {
                return Err(Error::ModelShape("invalid YuNet coordinates"));
            }
            faces.push(Face {
                bounds,
                landmarks,
                score,
            });
        }
    }
    Ok(suppress(faces))
}

fn suppress(mut faces: Vec<Face>) -> Vec<Face> {
    if faces.len() <= 1 {
        return faces;
    }
    // OpenCV's single-row fast path keeps == SCORE; its NMS filters strictly.
    faces.retain(|f| f.score > SCORE);
    faces.sort_by(|a, b| b.score.total_cmp(&a.score));
    faces.truncate(TOP_K);
    let mut kept: Vec<Face> = Vec::with_capacity(faces.len());
    for face in faces {
        if kept.iter().all(|f| overlap(f.bounds, face.bounds) <= NMS) {
            kept.push(face);
        }
    }
    kept
}

fn overlap(a: [f32; 4], b: [f32; 4]) -> f32 {
    let [x, y, w, h] = a.map(|v| v as i64);
    let [u, v, p, q] = b.map(|v| v as i64);
    let area = w * h + p * q;
    if area == 0 {
        return 1.0;
    }
    let intersection =
        ((x + w).min(u + p) - x.max(u)).max(0) * ((y + h).min(v + q) - y.max(v)).max(0);
    // Rect2i NMS casts the distance to float before subtracting from 1.
    let distance = 1.0 - intersection as f64 / (area - intersection) as f64;
    1.0 - distance as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn face(x: f32, w: f32, score: f32) -> Face {
        Face {
            bounds: [x, 0.0, w, 13.0],
            landmarks: [[0.0; 2]; 5],
            score,
        }
    }

    #[test]
    fn nms_preserves_single_threshold_and_top_k_before_suppression() {
        let threshold = face(90.0, 13.0, SCORE);
        let first = face(0.0, 13.0, 0.99);
        assert_eq!(suppress(vec![threshold]), vec![threshold]);
        assert_eq!(suppress(vec![threshold, first]), vec![first]);
        let tail = face(50.0, 13.0, 0.95);
        assert_eq!(
            suppress(vec![first, first, first, first, first, tail]),
            vec![first]
        );
    }

    #[test]
    fn nms_uses_truncated_rectangles_and_stable_score_ties() {
        let first = face(-0.75, 13.9, 0.90);
        let overlap_at_limit = face(7.1, 13.2, 0.90);
        let overlap_above_limit = face(6.99, 13.99, 0.90);
        assert_eq!(overlap(first.bounds, overlap_at_limit.bounds), NMS);
        assert_eq!(
            suppress(vec![first, overlap_at_limit, overlap_above_limit]),
            vec![first, overlap_at_limit],
        );
        let same_width = face(30.0, 13.9, 0.90);
        let found = Detection::new(vec![first, same_width], first.bounds[2]);
        assert_eq!(found.count, 2);
        assert_eq!(found.largest, Some(first));
        let found = Detection::new(vec![first], 14.0);
        assert_eq!(found.count, 0);
        assert_eq!(found.largest, Some(first));
    }

    #[test]
    fn decodes_unclipped_anchors_and_checks_head_lengths() {
        let mut class = [0.0; 16];
        class[5] = 2.0; // Clamp before taking the geometric mean.
        let object = [0.81; 16];
        let mut boxes = [0.0; 64];
        boxes[20] = -2.0;
        let keypoints = [0.5; 160];
        let heads = [
            Head {
                stride: 8,
                class: &class,
                object: &object,
                boxes: &boxes,
                landmarks: &keypoints,
            },
            Head {
                stride: 16,
                class: &[0.0; 4],
                object: &[0.0; 4],
                boxes: &[0.0; 16],
                landmarks: &[0.0; 40],
            },
            Head {
                stride: 32,
                class: &[0.0],
                object: &[0.0],
                boxes: &[0.0; 4],
                landmarks: &[0.0; 10],
            },
        ];
        let found = decode_heads(32, 32, &heads).unwrap();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].bounds, [-12.0, 4.0, 8.0, 8.0]);
        assert_eq!(found[0].landmarks, [[12.0, 12.0]; 5]);
        assert_eq!(found[0].score, 0.90);
        assert!(matches!(
            decode_heads(64, 32, &heads),
            Err(Error::ModelShape(_))
        ));
    }
}
