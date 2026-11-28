use super::{Error, Frame};
use omaface_original_frame::{Border, warp_bgr};

// SFace's five-point template and the mean used in OpenCV 5's implementation.
const DEST: [[f32; 2]; 5] = [
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
];
const MEAN: [f32; 2] = [56.0262, 71.9008];
const SIDE: usize = 112;

/// Reproduce FaceRecognizerSF's similarity alignment and OpenCV 5's accurate
/// float bilinear warp. Landmarks are in the original YuNet five-point order.
pub fn align_crop(frame: &Frame, points: &[[f32; 2]; 5]) -> Result<Frame, Error> {
    let output = warp_bgr(frame, SIDE, inverse_similarity(points)?, Border::Black)?;
    Ok(Frame::from_bgr(SIDE, SIDE, output)?)
}

pub(super) fn inverse_similarity(src: &[[f32; 2]; 5]) -> Result<[f64; 6], Error> {
    if !src.iter().flatten().all(|p| p.is_finite()) {
        return Err(Error::Alignment);
    }
    // The proper-rotation scaled 2D Procrustes solution in closed form.
    // OpenCV accumulates products of f32-centered points in doubles.
    let center: [f32; 2] =
        std::array::from_fn(|axis| src.iter().map(|p| p[axis]).sum::<f32>() / 5.0);
    let centered: [[f32; 2]; 5] = src.map(|p| [p[0] - center[0], p[1] - center[1]]);
    let cov = |i: usize, j: usize| {
        DEST.iter()
            .zip(centered)
            .map(|(p, q)| f64::from((p[i] - MEAN[i]) * q[j]))
            .sum::<f64>()
            / 5.0
    };
    let variance = |i: usize| centered.iter().map(|p| f64::from(p[i] * p[i])).sum::<f64>() / 5.0;
    let var = variance(0) + variance(1);
    if var <= 0.0 || !var.is_finite() {
        return Err(Error::Alignment);
    }
    let (a, b) = ((cov(0, 0) + cov(1, 1)) / var, (cov(1, 0) - cov(0, 1)) / var);
    let det = a * a + b * b;
    if det <= 0.0 || !det.is_finite() {
        return Err(Error::Alignment);
    }
    let (tx, ty) = (
        f64::from(MEAN[0]) - (a * f64::from(center[0]) - b * f64::from(center[1])),
        f64::from(MEAN[1]) - (b * f64::from(center[0]) + a * f64::from(center[1])),
    );
    let (a, b) = (a / det, b / det);
    Ok([a, b, -a * tx - b * ty, -b, a, b * tx - a * ty])
}
