use super::{Error, Face, Frame};
use omaface_original_frame::{Border, warp_bgr, warp_bgr_to_rgb_f32};

pub(super) fn validate_landmarks(face: &Face) -> Result<(), Error> {
    if face
        .landmarks
        .iter()
        .flatten()
        .all(|v| v.is_finite() && v.abs() < 16384.0)
    {
        Ok(())
    } else {
        Err(Error::InvalidGeometry)
    }
}

#[derive(Clone, Copy)]
pub(super) struct Rect {
    x: f64,
    y: f64,
    w: f64,
    h: f64,
}

impl Rect {
    pub(super) fn face_bounds(face: &Face) -> Result<Self, Error> {
        let [x, y, w, h] = face.bounds;
        if !face
            .bounds
            .iter()
            .all(|v| v.is_finite() && v.abs() < 16384.0)
            || w <= 0.0
            || h <= 0.0
        {
            return Err(Error::InvalidGeometry);
        }
        let [x, y, w, h] = [x, y, w, h].map(f64::from);
        Ok(Self { x, y, w, h })
    }
}

pub(super) struct EyeGeometry {
    pub(super) right_inv: [f64; 6],
    pub(super) left_inv: [f64; 6],
}

pub(super) fn eye_geometry(face: &Face) -> Result<EyeGeometry, Error> {
    validate_landmarks(face)?;
    let [right, left, ..] = face.landmarks;
    let [dx, dy] = [left[0] - right[0], left[1] - right[1]];
    let scale = 64.0 / f64::from(dx.hypot(dy).max(1.0));
    let angle = f64::from(dy.atan2(dx));
    let (sin, cos) = angle.sin_cos();
    let (a, b) = (scale * cos, scale * sin);
    let idet = 1.0 / (a * a + b * b);
    let (ia, ib) = (a * idet, b * idet);
    let inv = |eye: [f32; 2]| {
        let [x, y] = eye.map(f64::from);
        let tx = (1.0 - a) * x - b * y + 32.0 - x;
        let ty = b * x + (1.0 - a) * y + 32.0 - y;
        [ia, -ib, -ia * tx + ib * ty, ib, ia, -ib * tx - ia * ty]
    };
    let right_inv = inv(right);
    let left_inv = inv(left);
    if !right_inv.iter().chain(&left_inv).all(|v| v.is_finite()) {
        return Err(Error::InvalidGeometry);
    }
    Ok(EyeGeometry {
        right_inv,
        left_inv,
    })
}

pub(super) fn eye_patch_into(
    frame: &Frame,
    inv: [f64; 6],
    mirror: bool,
    out: &mut [f32],
) -> Result<(), Error> {
    warp_bgr_to_rgb_f32(frame, 64, inv, Border::Replicate, 1.0 / 255.0, mirror, out)?;
    Ok(())
}

#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn eye_input(frame: &Frame, face: &Face) -> Result<[Vec<f32>; 2], Error> {
    let geom = eye_geometry(face)?;
    let mut right = vec![0.0; 64 * 64 * 3];
    let mut left = vec![0.0; 64 * 64 * 3];
    eye_patch_into(frame, geom.right_inv, false, &mut right)?;
    eye_patch_into(frame, geom.left_inv, true, &mut left)?;
    let _ = warp_bgr;
    Ok([right, left])
}

#[cfg(test)]
pub(super) fn gaze_input(frame: &Frame, face: &Face) -> Result<Vec<f32>, Error> {
    let mut out = Vec::new();
    let mut scratch = GazeScratch::default();
    gaze_input_into(frame, face, &mut out, &mut scratch)?;
    Ok(out)
}

#[derive(Default)]
pub(super) struct GazeScratch {
    vertical: Vec<(usize, usize, [i32; 2])>,
    horizontal: Vec<(usize, usize, [i32; 2])>,
    h_off0: Vec<i32>,
    h_off1: Vec<i32>,
    h_a0: Vec<i32>,
    h_a1: Vec<i32>,
    cache_a: Vec<i32>,
    cache_b: Vec<i32>,
}

pub(super) fn gaze_input_into(
    frame: &Frame,
    face: &Face,
    out: &mut Vec<f32>,
    scratch: &mut GazeScratch,
) -> Result<(), Error> {
    let Rect { x, y, w, h } = Rect::face_bounds(face)?;
    let (width, height) = frame.size();
    let (x, y) = (x as i64, y as i64);
    let (x1, y1) = (x.max(0), y.max(0));
    let (x2, y2) = (
        (x + w as i64).min(width as i64),
        (y + h as i64).min(height as i64),
    );
    if x2 - x1 < 8 || y2 - y1 < 8 {
        return Err(Error::InvalidGeometry);
    }
    let roi = Roi {
        x: x1 as usize,
        y: y1 as usize,
        w: (x2 - x1) as usize,
        h: (y2 - y1) as usize,
    };
    resize_gaze_into(frame, roi, 448, out, scratch);
    Ok(())
}

fn pad_roi(frame: &Frame, bounds: Rect, scale: f64) -> Result<Roi, Error> {
    let Rect { x, y, w, h } = bounds;
    let (w, h) = (w.max(1.0), h.max(1.0));
    let (width, height) = frame.size();
    let scale = scale
        .min((width - 1) as f64 / w)
        .min((height - 1) as f64 / h);
    let (cx, cy) = (x + w / 2.0, y + h / 2.0);
    let (x1, y1) = (
        ((cx - w * scale / 2.0) as i64).max(0),
        ((cy - h * scale / 2.0) as i64).max(0),
    );
    let (x2, y2) = (
        ((cx + w * scale / 2.0) as i64).min(width as i64 - 1),
        ((cy + h * scale / 2.0) as i64).min(height as i64 - 1),
    );
    if x1 >= width as i64 || y1 >= height as i64 || x2 < 0 || y2 < 0 {
        return Err(Error::InvalidGeometry);
    }
    Ok(Roi {
        x: x1 as usize,
        y: y1 as usize,
        w: (x2 - x1 + 1).max(1) as usize,
        h: (y2 - y1 + 1).max(1) as usize,
    })
}

#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn pad_input(frame: &Frame, bounds: Rect, scale: f64) -> Result<Vec<f32>, Error> {
    let roi = pad_roi(frame, bounds, scale)?;
    Ok(resize_pad_nchw(frame, roi, 80))
}

pub(super) fn pad_input_nhwc(
    frame: &Frame,
    bounds: Rect,
    scale: f64,
    out: &mut [f32],
) -> Result<(), Error> {
    let roi = pad_roi(frame, bounds, scale)?;
    resize_pad_nhwc(frame, roi, 80, out);
    Ok(())
}

struct Roi {
    x: usize,
    y: usize,
    w: usize,
    h: usize,
}

fn gaze_luts() -> [[f32; 256]; 3] {
    let mean = [0.485_f32, 0.456, 0.406];
    let std = [0.229_f32, 0.224, 0.225];
    let mut luts = [[0.0f32; 256]; 3];
    for ch in 0..3 {
        for (v, dst) in luts[ch].iter_mut().enumerate() {
            *dst = (f32::from(v as u8) * (1.0 / 255.0) - mean[ch]) / std[ch];
        }
    }
    luts
}

struct HorizCache {
    a: Vec<i32>,
    b: Vec<i32>,
    y_a: usize,
    y_b: usize,
}

impl HorizCache {
    fn new(side: usize) -> Self {
        Self {
            a: vec![0i32; side * 4],
            b: vec![0i32; side * 4],
            y_a: usize::MAX,
            y_b: usize::MAX,
        }
    }

    fn rows(
        &mut self,
        bgr: &[u8],
        img_w: usize,
        roi: &Roi,
        horizontal: &[(usize, usize, [i32; 2])],
        sy: usize,
        ty: usize,
    ) -> (&[i32], &[i32]) {
        let compute_h = |src_y: usize, hdst: &mut [i32]| {
            let row = &bgr[((roi.y + src_y) * img_w + roi.x) * 3..];
            for (x, &(sx, tx, [a0, a1])) in horizontal.iter().enumerate() {
                let s0 = sx * 3;
                let s1 = tx * 3;
                let p0 = &row[s0..s0 + 3];
                let p1 = &row[s1..s1 + 3];
                hdst[x * 4] = (i32::from(p0[0]) * a0 + i32::from(p1[0]) * a1) >> 4;
                hdst[x * 4 + 1] = (i32::from(p0[1]) * a0 + i32::from(p1[1]) * a1) >> 4;
                hdst[x * 4 + 2] = (i32::from(p0[2]) * a0 + i32::from(p1[2]) * a1) >> 4;
            }
        };
        if sy == self.y_a && ty == self.y_b {
            (&self.a, &self.b)
        } else if sy == self.y_b {
            self.a.swap_with_slice(&mut self.b);
            std::mem::swap(&mut self.y_a, &mut self.y_b);
            if ty != self.y_b {
                if ty == self.y_a {
                    self.b.copy_from_slice(&self.a);
                } else {
                    compute_h(ty, &mut self.b);
                }
                self.y_b = ty;
            }
            (&self.a, &self.b)
        } else {
            if sy != self.y_a {
                compute_h(sy, &mut self.a);
                self.y_a = sy;
            }
            if ty == self.y_a {
                (&self.a, &self.a)
            } else {
                if ty != self.y_b {
                    compute_h(ty, &mut self.b);
                    self.y_b = ty;
                }
                (&self.a, &self.b)
            }
        }
    }
}

fn resize_gaze_into(
    frame: &Frame,
    roi: Roi,
    side: usize,
    output: &mut Vec<f32>,
    scratch: &mut GazeScratch,
) {
    fill_axis(roi.h, side, false, &mut scratch.vertical);
    fill_axis(roi.w, side, true, &mut scratch.horizontal);
    let half = roi.w == 2 * side && roi.h == 2 * side;
    let plane = side * side;
    let need = 3 * plane;
    if output.len() != need {
        output.resize(need, 0.0);
    }
    let width = frame.size().0;
    let height = frame.size().1;
    let bgr = frame.bgr();

    if half {
        let lt = gaze_luts();
        let (p0, rest) = output.split_at_mut(plane);
        let (p1, p2) = rest.split_at_mut(plane);
        for (y, &(sy, ty, _)) in scratch.vertical.iter().enumerate() {
            let r_s = &bgr[((roi.y + sy) * width + roi.x) * 3..];
            let r_t = &bgr[((roi.y + ty) * width + roi.x) * 3..];
            let off = y * side;
            for (x, &(sx, tx, _)) in scratch.horizontal.iter().enumerate() {
                let s0 = sx * 3;
                let s1 = tx * 3;
                let pb = ((i32::from(r_s[s0])
                    + i32::from(r_s[s1])
                    + i32::from(r_t[s0])
                    + i32::from(r_t[s1])
                    + 2)
                    >> 2) as u8 as usize;
                let pg = ((i32::from(r_s[s0 + 1])
                    + i32::from(r_s[s1 + 1])
                    + i32::from(r_t[s0 + 1])
                    + i32::from(r_t[s1 + 1])
                    + 2)
                    >> 2) as u8 as usize;
                let pr = ((i32::from(r_s[s0 + 2])
                    + i32::from(r_s[s1 + 2])
                    + i32::from(r_t[s0 + 2])
                    + i32::from(r_t[s1 + 2])
                    + 2)
                    >> 2) as u8 as usize;
                p0[off + x] = lt[0][pr];
                p1[off + x] = lt[1][pg];
                p2[off + x] = lt[2][pb];
            }
        }
        return;
    }

    scratch.h_off0.clear();
    scratch.h_off1.clear();
    scratch.h_a0.clear();
    scratch.h_a1.clear();
    let mut safe_edge = 0usize;
    let mut still_safe = true;
    for &(sx, tx, [a0, a1]) in &scratch.horizontal {
        scratch.h_off0.push((sx * 3) as i32);
        scratch.h_off1.push((tx * 3) as i32);
        scratch.h_a0.push(a0);
        scratch.h_a1.push(a1);
        if still_safe && roi.x + sx.max(tx) + 1 < width {
            safe_edge += 1;
        } else {
            still_safe = false;
        }
    }
    let planar_len = side * 3;
    if scratch.cache_a.len() != planar_len {
        scratch.cache_a.resize(planar_len, 0);
        scratch.cache_b.resize(planar_len, 0);
    }
    let (mut y_a, mut y_b) = (usize::MAX, usize::MAX);
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    let compute_h = |src_y: usize, hdst: &mut [i32]| {
        let abs_y = roi.y + src_y;
        let row = &bgr[(abs_y * width + roi.x) * 3..];
        let (hb, rest) = hdst.split_at_mut(side);
        let (hg, hr) = rest.split_at_mut(side);
        let safe_x = if abs_y + 1 < height { side } else { safe_edge };
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            // SAFETY: runtime check confirms AVX2 and safe_x prevents reading past frame bgr tail.
            unsafe {
                gaze_horiz_planar_avx2(
                    row,
                    &scratch.h_off0,
                    &scratch.h_off1,
                    &scratch.h_a0,
                    &scratch.h_a1,
                    safe_x,
                    side,
                    hb,
                    hg,
                    hr,
                );
            }
            return;
        }
        let _ = safe_x;
        for (x, &(sx, tx, [a0, a1])) in scratch.horizontal.iter().enumerate() {
            let s0 = sx * 3;
            let s1 = tx * 3;
            hb[x] = (i32::from(row[s0]) * a0 + i32::from(row[s1]) * a1) >> 4;
            hg[x] = (i32::from(row[s0 + 1]) * a0 + i32::from(row[s1 + 1]) * a1) >> 4;
            hr[x] = (i32::from(row[s0 + 2]) * a0 + i32::from(row[s1 + 2]) * a1) >> 4;
        }
    };

    let (p0, rest) = output.split_at_mut(plane);
    let (p1, p2) = rest.split_at_mut(plane);
    let mut lt_opt: Option<[[f32; 256]; 3]> = None;

    for (y, &(sy, ty, [b0, b1])) in scratch.vertical.iter().enumerate() {
        let (ra, rb): (&[i32], &[i32]) = if sy == y_a && ty == y_b {
            (&scratch.cache_a, &scratch.cache_b)
        } else if sy == y_b {
            scratch.cache_a.swap_with_slice(&mut scratch.cache_b);
            std::mem::swap(&mut y_a, &mut y_b);
            if ty != y_b {
                if ty == y_a {
                    scratch.cache_b.copy_from_slice(&scratch.cache_a);
                } else {
                    compute_h(ty, &mut scratch.cache_b);
                }
                y_b = ty;
            }
            (&scratch.cache_a, &scratch.cache_b)
        } else {
            if sy != y_a {
                compute_h(sy, &mut scratch.cache_a);
                y_a = sy;
            }
            if ty == y_a {
                (&scratch.cache_a, &scratch.cache_a)
            } else {
                if ty != y_b {
                    compute_h(ty, &mut scratch.cache_b);
                    y_b = ty;
                }
                (&scratch.cache_a, &scratch.cache_b)
            }
        };
        let off = y * side;
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            // SAFETY: runtime check confirms AVX2 and FMA; ra/rb have length 3*side.
            unsafe {
                gaze_vert_planar_avx2(
                    ra,
                    rb,
                    b0,
                    b1,
                    side,
                    p0[off..off + side].as_mut_ptr(),
                    p1[off..off + side].as_mut_ptr(),
                    p2[off..off + side].as_mut_ptr(),
                );
            }
            continue;
        }
        let lt = lt_opt.get_or_insert_with(gaze_luts);
        for x in 0..side {
            let cb = ((((b0 * ra[x]) >> 16) + ((b1 * rb[x]) >> 16) + 2) >> 2) as u8 as usize;
            let cg = ((((b0 * ra[side + x]) >> 16) + ((b1 * rb[side + x]) >> 16) + 2) >> 2) as u8
                as usize;
            let cr = ((((b0 * ra[2 * side + x]) >> 16) + ((b1 * rb[2 * side + x]) >> 16) + 2) >> 2)
                as u8 as usize;
            p0[off + x] = lt[0][cr];
            p1[off + x] = lt[1][cg];
            p2[off + x] = lt[2][cb];
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn gaze_horiz_planar_avx2(
    row: &[u8],
    off0: &[i32],
    off1: &[i32],
    a0: &[i32],
    a1: &[i32],
    safe_x: usize,
    side: usize,
    hb: &mut [i32],
    hg: &mut [i32],
    hr: &mut [i32],
) {
    use std::arch::x86_64::*;
    unsafe {
        let src_ptr = row.as_ptr().cast::<i32>();
        let vff = _mm256_set1_epi32(0xff);
        let mut x = 0usize;
        while x + 8 <= safe_x {
            let voff0 = _mm256_loadu_si256(off0.as_ptr().add(x).cast::<__m256i>());
            let voff1 = _mm256_loadu_si256(off1.as_ptr().add(x).cast::<__m256i>());
            let va0 = _mm256_loadu_si256(a0.as_ptr().add(x).cast::<__m256i>());
            let va1 = _mm256_loadu_si256(a1.as_ptr().add(x).cast::<__m256i>());
            let p0 = _mm256_i32gather_epi32::<1>(src_ptr, voff0);
            let p1 = _mm256_i32gather_epi32::<1>(src_ptr, voff1);

            let b = _mm256_srai_epi32(
                _mm256_add_epi32(
                    _mm256_mullo_epi32(_mm256_and_si256(p0, vff), va0),
                    _mm256_mullo_epi32(_mm256_and_si256(p1, vff), va1),
                ),
                4,
            );
            let g = _mm256_srai_epi32(
                _mm256_add_epi32(
                    _mm256_mullo_epi32(_mm256_and_si256(_mm256_srli_epi32(p0, 8), vff), va0),
                    _mm256_mullo_epi32(_mm256_and_si256(_mm256_srli_epi32(p1, 8), vff), va1),
                ),
                4,
            );
            let r = _mm256_srai_epi32(
                _mm256_add_epi32(
                    _mm256_mullo_epi32(_mm256_and_si256(_mm256_srli_epi32(p0, 16), vff), va0),
                    _mm256_mullo_epi32(_mm256_and_si256(_mm256_srli_epi32(p1, 16), vff), va1),
                ),
                4,
            );
            _mm256_storeu_si256(hb.as_mut_ptr().add(x).cast::<__m256i>(), b);
            _mm256_storeu_si256(hg.as_mut_ptr().add(x).cast::<__m256i>(), g);
            _mm256_storeu_si256(hr.as_mut_ptr().add(x).cast::<__m256i>(), r);
            x += 8;
        }
        while x < side {
            let s0 = off0[x] as usize;
            let s1 = off1[x] as usize;
            let k0 = a0[x];
            let k1 = a1[x];
            hb[x] = (i32::from(row[s0]) * k0 + i32::from(row[s1]) * k1) >> 4;
            hg[x] = (i32::from(row[s0 + 1]) * k0 + i32::from(row[s1 + 1]) * k1) >> 4;
            hr[x] = (i32::from(row[s0 + 2]) * k0 + i32::from(row[s1 + 2]) * k1) >> 4;
            x += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn gaze_vert_planar_avx2(
    ra: &[i32],
    rb: &[i32],
    b0: i32,
    b1: i32,
    side: usize,
    dst_r: *mut f32,
    dst_g: *mut f32,
    dst_b: *mut f32,
) {
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn vert_plane(
        pa: *const i32,
        pb: *const i32,
        dst: *mut f32,
        x: usize,
        vb0: __m256i,
        vb1: __m256i,
        v2: __m256i,
        v255: __m256i,
        vinv: __m256,
        mean: __m256,
        inv_std: __m256,
    ) {
        unsafe {
            let va = _mm256_loadu_si256(pa.add(x).cast::<__m256i>());
            let vb = _mm256_loadu_si256(pb.add(x).cast::<__m256i>());
            let sa = _mm256_srai_epi32(_mm256_mullo_epi32(va, vb0), 16);
            let sb = _mm256_srai_epi32(_mm256_mullo_epi32(vb, vb1), 16);
            let px = _mm256_and_si256(
                _mm256_srai_epi32(_mm256_add_epi32(_mm256_add_epi32(sa, sb), v2), 2),
                v255,
            );
            let f = _mm256_mul_ps(_mm256_cvtepi32_ps(px), vinv);
            _mm256_storeu_ps(dst.add(x), _mm256_mul_ps(_mm256_sub_ps(f, mean), inv_std));
        }
    }

    unsafe {
        let vb0 = _mm256_set1_epi32(b0);
        let vb1 = _mm256_set1_epi32(b1);
        let v2 = _mm256_set1_epi32(2);
        let v255 = _mm256_set1_epi32(255);
        let vinv = _mm256_set1_ps(1.0 / 255.0);
        let mr = _mm256_set1_ps(0.485);
        let sr = _mm256_set1_ps(1.0 / 0.229);
        let mg = _mm256_set1_ps(0.456);
        let sg = _mm256_set1_ps(1.0 / 0.224);
        let mb = _mm256_set1_ps(0.406);
        let sb = _mm256_set1_ps(1.0 / 0.225);

        let pa_b = ra.as_ptr();
        let pb_b = rb.as_ptr();
        let pa_g = pa_b.add(side);
        let pb_g = pb_b.add(side);
        let pa_r = pa_g.add(side);
        let pb_r = pb_g.add(side);

        let mut x = 0usize;
        while x + 8 <= side {
            vert_plane(pa_r, pb_r, dst_r, x, vb0, vb1, v2, v255, vinv, mr, sr);
            vert_plane(pa_g, pb_g, dst_g, x, vb0, vb1, v2, v255, vinv, mg, sg);
            vert_plane(pa_b, pb_b, dst_b, x, vb0, vb1, v2, v255, vinv, mb, sb);
            x += 8;
        }
        while x < side {
            let cb = ((((b0 * ra[x]) >> 16) + ((b1 * rb[x]) >> 16) + 2) >> 2) as u8;
            let cg = ((((b0 * ra[side + x]) >> 16) + ((b1 * rb[side + x]) >> 16) + 2) >> 2) as u8;
            let cr = ((((b0 * ra[2 * side + x]) >> 16) + ((b1 * rb[2 * side + x]) >> 16) + 2) >> 2)
                as u8;
            *dst_r.add(x) = (f32::from(cr) * (1.0 / 255.0) - 0.485) / 0.229;
            *dst_g.add(x) = (f32::from(cg) * (1.0 / 255.0) - 0.456) / 0.224;
            *dst_b.add(x) = (f32::from(cb) * (1.0 / 255.0) - 0.406) / 0.225;
            x += 1;
        }
    }
}

#[cfg_attr(not(test), allow(dead_code))]
fn resize_pad_nchw(frame: &Frame, roi: Roi, side: usize) -> Vec<f32> {
    let vertical = axis(roi.h, side, false);
    let horizontal = axis(roi.w, side, true);
    let half = roi.w == 2 * side && roi.h == 2 * side;
    let mut output = vec![0.0; 3 * side * side];
    let width = frame.size().0;
    let bgr = frame.bgr();
    let plane = side * side;
    let (p0, rest) = output.split_at_mut(plane);
    let (p1, p2) = rest.split_at_mut(plane);

    if half {
        for (y, &(sy, ty, _)) in vertical.iter().enumerate() {
            let r_s = &bgr[((roi.y + sy) * width + roi.x) * 3..];
            let r_t = &bgr[((roi.y + ty) * width + roi.x) * 3..];
            let off = y * side;
            for (x, &(sx, tx, _)) in horizontal.iter().enumerate() {
                let s0 = sx * 3;
                let s1 = tx * 3;
                p0[off + x] = f32::from(
                    ((i32::from(r_s[s0])
                        + i32::from(r_s[s1])
                        + i32::from(r_t[s0])
                        + i32::from(r_t[s1])
                        + 2)
                        >> 2) as u8,
                );
                p1[off + x] = f32::from(
                    ((i32::from(r_s[s0 + 1])
                        + i32::from(r_s[s1 + 1])
                        + i32::from(r_t[s0 + 1])
                        + i32::from(r_t[s1 + 1])
                        + 2)
                        >> 2) as u8,
                );
                p2[off + x] = f32::from(
                    ((i32::from(r_s[s0 + 2])
                        + i32::from(r_s[s1 + 2])
                        + i32::from(r_t[s0 + 2])
                        + i32::from(r_t[s1 + 2])
                        + 2)
                        >> 2) as u8,
                );
            }
        }
        return output;
    }

    let mut cache = HorizCache::new(side);
    for (y, &(sy, ty, [b0, b1])) in vertical.iter().enumerate() {
        let (ra, rb) = cache.rows(bgr, width, &roi, &horizontal, sy, ty);
        let off = y * side;
        for x in 0..side {
            let idx = x * 4;
            p0[off + x] =
                f32::from(((((b0 * ra[idx]) >> 16) + ((b1 * rb[idx]) >> 16) + 2) >> 2) as u8);
            p1[off + x] = f32::from(
                ((((b0 * ra[idx + 1]) >> 16) + ((b1 * rb[idx + 1]) >> 16) + 2) >> 2) as u8,
            );
            p2[off + x] = f32::from(
                ((((b0 * ra[idx + 2]) >> 16) + ((b1 * rb[idx + 2]) >> 16) + 2) >> 2) as u8,
            );
        }
    }
    output
}

fn resize_pad_nhwc(frame: &Frame, roi: Roi, side: usize, output: &mut [f32]) {
    let vertical = axis(roi.h, side, false);
    let horizontal = axis(roi.w, side, true);
    let half = roi.w == 2 * side && roi.h == 2 * side;
    let width = frame.size().0;
    let bgr = frame.bgr();

    if half {
        for (y, &(sy, ty, _)) in vertical.iter().enumerate() {
            let r_s = &bgr[((roi.y + sy) * width + roi.x) * 3..];
            let r_t = &bgr[((roi.y + ty) * width + roi.x) * 3..];
            let dst = output[y * side * 3..(y + 1) * side * 3]
                .as_chunks_mut::<3>()
                .0;
            for (x, &(sx, tx, _)) in horizontal.iter().enumerate() {
                let s0 = sx * 3;
                let s1 = tx * 3;
                dst[x] = [
                    f32::from(
                        ((i32::from(r_s[s0])
                            + i32::from(r_s[s1])
                            + i32::from(r_t[s0])
                            + i32::from(r_t[s1])
                            + 2)
                            >> 2) as u8,
                    ),
                    f32::from(
                        ((i32::from(r_s[s0 + 1])
                            + i32::from(r_s[s1 + 1])
                            + i32::from(r_t[s0 + 1])
                            + i32::from(r_t[s1 + 1])
                            + 2)
                            >> 2) as u8,
                    ),
                    f32::from(
                        ((i32::from(r_s[s0 + 2])
                            + i32::from(r_s[s1 + 2])
                            + i32::from(r_t[s0 + 2])
                            + i32::from(r_t[s1 + 2])
                            + 2)
                            >> 2) as u8,
                    ),
                ];
            }
        }
        return;
    }

    let mut cache = HorizCache::new(side);
    for (y, &(sy, ty, [b0, b1])) in vertical.iter().enumerate() {
        let (ra, rb) = cache.rows(bgr, width, &roi, &horizontal, sy, ty);
        let dst = output[y * side * 3..(y + 1) * side * 3]
            .as_chunks_mut::<3>()
            .0;
        for (x, px) in dst.iter_mut().enumerate() {
            let idx = x * 4;
            *px = [
                f32::from(((((b0 * ra[idx]) >> 16) + ((b1 * rb[idx]) >> 16) + 2) >> 2) as u8),
                f32::from(
                    ((((b0 * ra[idx + 1]) >> 16) + ((b1 * rb[idx + 1]) >> 16) + 2) >> 2) as u8,
                ),
                f32::from(
                    ((((b0 * ra[idx + 2]) >> 16) + ((b1 * rb[idx + 2]) >> 16) + 2) >> 2) as u8,
                ),
            ];
        }
    }
}

fn fill_axis(
    source: usize,
    dest: usize,
    horizontal: bool,
    out: &mut Vec<(usize, usize, [i32; 2])>,
) {
    out.clear();
    let scale = 1.0 / (dest as f64 / source as f64);
    let edge = source as i64 - 1;
    out.extend((0..dest).map(|i| {
        let coord = ((i as f64 + 0.5) * scale - 0.5) as f32;
        let left = coord.floor() as i64;
        let weight = if horizontal && !(0..edge).contains(&left) {
            0.0
        } else {
            coord - left as f32
        };
        let coeff = [1.0 - weight, weight].map(|v| (v * 2048.0).round_ties_even() as i32);
        (
            left.clamp(0, edge) as usize,
            (left + 1).clamp(0, edge) as usize,
            coeff,
        )
    }));
}

fn axis(source: usize, dest: usize, horizontal: bool) -> Vec<(usize, usize, [i32; 2])> {
    let mut out = Vec::with_capacity(dest);
    fill_axis(source, dest, horizontal, &mut out);
    out
}
