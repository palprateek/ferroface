//! Quality-gated frame fusion.
//!
//! One frame's embedding is noisy: motion blur, a half-blink or a harsh IR
//! exposure can move the vector enough to lose a match the next frame would
//! win. Fusion keeps the embeddings from the best few frames of a scan and
//! scores their per-dimension median instead of a single frame.
//!
//! The quality score only decides which frames enter the buffer. It never
//! rejects a frame: a poor frame can still extend a streak, it just cannot
//! vote on the final vector. That keeps a low-quality frame from delaying a
//! real user beyond the ordinary match window.

use crate::frame::Grey;
use crate::geometry::{self, Face};

/// Below this a frame may still match and extend the streak, but it does not
/// enter the fusion buffer. Deliberately low: blur and a turned head are
/// normal, and a false reject is worse than a slightly noisier median.
pub const QUALITY_FLOOR: f32 = 0.20;

/// A 0..1 score from sharpness, face width and yaw. The weights favour
/// sharpness because it is the signal that actually moves an embedding.
pub fn quality(sharpness: f32, face_width: f32, yaw: f32, min_face_width: f32) -> f32 {
    let sharp = if sharpness.is_finite() && sharpness > 0.0 {
        sharpness / (sharpness + 40.0)
    } else {
        0.0
    };
    let width = if min_face_width > 0.0 {
        (face_width / (min_face_width * 2.0)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let frontal = 1.0 - (yaw.abs() / 28.0).clamp(0.0, 1.0);
    (0.5 * sharp + 0.3 * width + 0.2 * frontal).clamp(0.0, 1.0)
}

/// Quality of one observation, measured on the face box.
pub fn frame_quality(grey: &Grey, face: &Face, min_face_width: f32) -> f32 {
    let r = face.rect.clamp(grey.width, grey.height);
    let sharpness = grey.sharpness(
        r.x as u32,
        r.y as u32,
        (r.x + r.w) as u32,
        (r.y + r.h) as u32,
    );
    let (yaw, _) = geometry::head_pose(face);
    quality(sharpness, face.rect.w, yaw, min_face_width)
}

/// Per-dimension median of the best `limit` samples by quality. `None` when
/// there is nothing usable; a single sample is returned unchanged, so
/// `fusion_frames=1` is the old behaviour.
pub fn fuse(samples: &[(Vec<f32>, f32)], limit: usize) -> Option<Vec<f32>> {
    let len = samples.first()?.0.len();
    if len == 0 || samples.iter().any(|(e, _)| e.len() != len) {
        return None;
    }
    let mut order: Vec<usize> = (0..samples.len()).collect();
    order.sort_by(|a, b| {
        samples[*b]
            .1
            .partial_cmp(&samples[*a].1)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    order.truncate(limit.max(1));
    let mut fused = Vec::with_capacity(len);
    for dim in 0..len {
        let mut values: Vec<f32> = order.iter().map(|i| samples[*i].0[dim]).collect();
        values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let mid = values.len() / 2;
        fused.push(if values.len().is_multiple_of(2) {
            (values[mid - 1] + values[mid]) / 2.0
        } else {
            values[mid]
        });
    }
    Some(fused)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cos(a: &[f32], b: &[f32]) -> f32 {
        geometry::cosine(a, b)
    }

    #[test]
    fn quality_rewards_sharp_wide_frontal_faces() {
        let base = quality(80.0, 140.0, 0.0, 70.0);
        assert!(base > 0.7, "a sharp frontal face should score high: {base}");
        assert!(quality(5.0, 140.0, 0.0, 70.0) < base, "blur must lower it");
        assert!(
            quality(80.0, 90.0, 0.0, 70.0) < base,
            "a narrow box must lower it"
        );
        assert!(
            quality(80.0, 140.0, 25.0, 70.0) < base,
            "a turned head must lower it"
        );
        assert_eq!(quality(f32::NAN, 0.0, f32::INFINITY, 0.0), 0.0);
    }

    #[test]
    fn fusion_ignores_a_blurred_outlier() {
        let truth = [1.0, 0.0, 0.0];
        let good_a = vec![0.99, 0.10, 0.0];
        let good_b = vec![0.98, -0.10, 0.0];
        let outlier = vec![-0.40, 0.90, 0.0];
        let fused = fuse(
            &[
                (good_a.clone(), 0.9),
                (good_b.clone(), 0.8),
                (outlier.clone(), 0.1),
            ],
            3,
        )
        .unwrap();
        let fused_score = cos(&fused, &truth);
        assert!(
            fused_score > 0.99,
            "median should stay near the truth: {fused_score}"
        );
        assert!(fused_score > cos(&outlier, &truth));
        assert!(fused_score >= cos(&good_a, &truth).min(cos(&good_b, &truth)));
    }

    #[test]
    fn the_lowest_quality_sample_is_dropped_first() {
        let truth = [1.0, 0.0];
        let good = vec![0.99, 0.01];
        let outlier = vec![0.0, 1.0];
        let fused = fuse(&[(outlier, 0.1), (good.clone(), 0.9)], 1).unwrap();
        assert!(
            cos(&fused, &truth) > 0.99,
            "limit=1 must keep the best frame"
        );
    }

    #[test]
    fn one_sample_is_returned_unchanged_and_mismatched_lengths_are_refused() {
        let one = vec![0.5, 0.5, 0.5];
        assert_eq!(fuse(&[(one.clone(), 0.3)], 3).unwrap(), one);
        assert!(fuse(&[(vec![1.0, 0.0], 0.5), (vec![1.0], 0.5)], 3).is_none());
        assert!(fuse(&[], 3).is_none());
    }
}
