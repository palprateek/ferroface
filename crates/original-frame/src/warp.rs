use super::{Frame, FrameError, pixel_count};

#[derive(Clone, Copy)]
pub enum Border {
    Black,
    Replicate,
}

trait WarpSink {
    fn write_black(&mut self, idx: usize);
    fn write_pixel(&mut self, y: usize, x: usize, side: usize, b: u8, g: u8, r: u8);
    #[cfg(target_arch = "x86_64")]
    unsafe fn write_8(
        &mut self,
        y: usize,
        x: usize,
        side: usize,
        b: std::arch::x86_64::__m256i,
        g: std::arch::x86_64::__m256i,
        r: std::arch::x86_64::__m256i,
    );
}

struct BgrU8Sink<'a>(&'a mut [u8]);

impl WarpSink for BgrU8Sink<'_> {
    #[inline(always)]
    fn write_black(&mut self, idx: usize) {
        self.0[idx] = 0;
        self.0[idx + 1] = 0;
        self.0[idx + 2] = 0;
    }

    #[inline(always)]
    fn write_pixel(&mut self, y: usize, x: usize, side: usize, b: u8, g: u8, r: u8) {
        let idx = (y * side + x) * 3;
        self.0[idx] = b;
        self.0[idx + 1] = g;
        self.0[idx + 2] = r;
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn write_8(
        &mut self,
        y: usize,
        x: usize,
        side: usize,
        b: std::arch::x86_64::__m256i,
        g: std::arch::x86_64::__m256i,
        r: std::arch::x86_64::__m256i,
    ) {
        use std::arch::x86_64::*;
        unsafe {
            let mut bs = [0i32; 8];
            let mut gs = [0i32; 8];
            let mut rs = [0i32; 8];
            _mm256_storeu_si256(bs.as_mut_ptr().cast::<__m256i>(), b);
            _mm256_storeu_si256(gs.as_mut_ptr().cast::<__m256i>(), g);
            _mm256_storeu_si256(rs.as_mut_ptr().cast::<__m256i>(), r);
            let out = self.0.as_mut_ptr().add((y * side + x) * 3);
            for k in 0..8 {
                *out.add(k * 3) = bs[k] as u8;
                *out.add(k * 3 + 1) = gs[k] as u8;
                *out.add(k * 3 + 2) = rs[k] as u8;
            }
        }
    }
}

struct RgbF32Sink<'a> {
    dst: &'a mut [f32],
    scale: f32,
    mirror_x: bool,
}

impl WarpSink for RgbF32Sink<'_> {
    #[inline(always)]
    fn write_black(&mut self, idx: usize) {
        self.dst[idx] = 0.0;
        self.dst[idx + 1] = 0.0;
        self.dst[idx + 2] = 0.0;
    }

    #[inline(always)]
    fn write_pixel(&mut self, y: usize, x: usize, side: usize, b: u8, g: u8, r: u8) {
        let dx = if self.mirror_x { side - 1 - x } else { x };
        let idx = (y * side + dx) * 3;
        self.dst[idx] = f32::from(r) * self.scale;
        self.dst[idx + 1] = f32::from(g) * self.scale;
        self.dst[idx + 2] = f32::from(b) * self.scale;
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn write_8(
        &mut self,
        y: usize,
        x: usize,
        side: usize,
        b: std::arch::x86_64::__m256i,
        g: std::arch::x86_64::__m256i,
        r: std::arch::x86_64::__m256i,
    ) {
        use std::arch::x86_64::*;
        unsafe {
            let vscale = _mm256_set1_ps(self.scale);
            let vr = _mm256_mul_ps(_mm256_cvtepi32_ps(r), vscale);
            let vg = _mm256_mul_ps(_mm256_cvtepi32_ps(g), vscale);
            let vb = _mm256_mul_ps(_mm256_cvtepi32_ps(b), vscale);
            let mut rs = [0.0f32; 8];
            let mut gs = [0.0f32; 8];
            let mut bs = [0.0f32; 8];
            _mm256_storeu_ps(rs.as_mut_ptr(), vr);
            _mm256_storeu_ps(gs.as_mut_ptr(), vg);
            _mm256_storeu_ps(bs.as_mut_ptr(), vb);
            if self.mirror_x {
                let base = self.dst.as_mut_ptr().add((y * side + (side - 1 - x)) * 3);
                for k in 0..8 {
                    let p = base.sub(k * 3);
                    *p = rs[k];
                    *p.add(1) = gs[k];
                    *p.add(2) = bs[k];
                }
            } else {
                let base = self.dst.as_mut_ptr().add((y * side + x) * 3);
                for k in 0..8 {
                    let p = base.add(k * 3);
                    *p = rs[k];
                    *p.add(1) = gs[k];
                    *p.add(2) = bs[k];
                }
            }
        }
    }
}

/// OpenCV 5's accurate 8-bit color affine warp, using destination-to-source
/// coefficients in row-major order. Shared by the face and eye crops.
pub fn warp_bgr(
    frame: &Frame,
    side: usize,
    inverse: [f64; 6],
    border: Border,
) -> Result<Vec<u8>, FrameError> {
    let n = pixel_count(side, side)? * 3;
    let mut output = vec![0u8; n];
    warp_impl(
        frame,
        side,
        inverse,
        border,
        false,
        &mut BgrU8Sink(&mut output),
    )?;
    Ok(output)
}

#[doc(hidden)]
pub fn warp_bgr_to_rgb_f32(
    frame: &Frame,
    side: usize,
    inverse: [f64; 6],
    border: Border,
    scale: f32,
    mirror_x: bool,
    out_rgb: &mut [f32],
) -> Result<(), FrameError> {
    let n = pixel_count(side, side)? * 3;
    if out_rgb.len() != n {
        return Err(FrameError::InvalidDimensions);
    }
    warp_impl(
        frame,
        side,
        inverse,
        border,
        mirror_x,
        &mut RgbF32Sink {
            dst: out_rgb,
            scale,
            mirror_x,
        },
    )
}

fn warp_impl<S: WarpSink>(
    frame: &Frame,
    side: usize,
    inverse: [f64; 6],
    border: Border,
    mirror_x: bool,
    sink: &mut S,
) -> Result<(), FrameError> {
    let inv = inverse.map(|v| v as f32);
    if !inv.iter().all(|v| v.is_finite()) {
        return Err(FrameError::InvalidTransform);
    }
    if side == 0 {
        return Ok(());
    }
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: runtime check confirms AVX2 and FMA.
        return unsafe { warp_impl_avx2(frame, side, inv, border, mirror_x, sink) };
    }
    let (width, height) = frame.size();
    let bgr = frame.bgr();
    for y in 0..side {
        let x_start = y as f32 * inv[1] + inv[2];
        let y_start = y as f32 * inv[4] + inv[5];
        for x in 0..side {
            warp_scalar_pixel(
                bgr, width, height, side, inv, border, mirror_x, x, y, x_start, y_start, sink,
            )?;
        }
    }
    Ok(())
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn warp_scalar_pixel<S: WarpSink>(
    bgr: &[u8],
    width: usize,
    height: usize,
    side: usize,
    inv: [f32; 6],
    border: Border,
    mirror_x: bool,
    x: usize,
    y: usize,
    x_start: f32,
    y_start: f32,
    sink: &mut S,
) -> Result<(), FrameError> {
    let mut px = (x as f32).mul_add(inv[0], x_start);
    let mut py = (x as f32).mul_add(inv[3], y_start);
    if !(px.is_finite() && py.is_finite()) {
        return Err(FrameError::InvalidTransform);
    }
    match border {
        Border::Replicate => {
            px = px.clamp(0.0, (width - 1) as f32);
            py = py.clamp(0.0, (height - 1) as f32);
        }
        Border::Black if px < -1.0 || py < -1.0 || px >= width as f32 || py >= height as f32 => {
            let dx = if mirror_x { side - 1 - x } else { x };
            sink.write_black((y * side + dx) * 3);
            return Ok(());
        }
        Border::Black => {}
    }
    let sample = |sx: i64, sy: i64| -> [u8; 3] {
        if sx < 0 || sy < 0 || sx >= width as i64 || sy >= height as i64 {
            return [0; 3];
        }
        let i = (sy as usize * width + sx as usize) * 3;
        [bgr[i], bgr[i + 1], bgr[i + 2]]
    };
    let (sx, sy) = (px.floor(), py.floor());
    let (u, v) = (px - sx, py - sy);
    let (sx, sy) = (sx as i64, sy as i64);
    let pixels = [
        sample(sx, sy),
        sample(sx + 1, sy),
        sample(sx, sy + 1),
        sample(sx + 1, sy + 1),
    ];
    let mut out = [0u8; 3];
    for c in 0..3 {
        let [p00, p01, p10, p11] = pixels.map(|p| f32::from(p[c]));
        let top = u.mul_add(p01 - p00, p00);
        let bottom = u.mul_add(p11 - p10, p10);
        out[c] = v.mul_add(bottom - top, top).round_ties_even() as u8;
    }
    sink.write_pixel(y, x, side, out[0], out[1], out[2]);
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn warp_impl_avx2<S: WarpSink>(
    frame: &Frame,
    side: usize,
    inv: [f32; 6],
    border: Border,
    mirror_x: bool,
    sink: &mut S,
) -> Result<(), FrameError> {
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn interp_ch(
        quad: [__m256i; 4],
        shift: u32,
        vff: __m256i,
        uv: [__m256; 2],
        clamp: [__m256i; 2],
    ) -> __m256i {
        unsafe {
            let [ptop0, ptop1, pbot0, pbot1] = quad;
            let [vu, vv] = uv;
            let [v0i, v255] = clamp;
            let mask_extract = |v: __m256i| -> __m256 {
                let s = match shift {
                    0 => v,
                    8 => _mm256_srli_epi32(v, 8),
                    _ => _mm256_srli_epi32(v, 16),
                };
                _mm256_cvtepi32_ps(_mm256_and_si256(s, vff))
            };
            let f00 = mask_extract(ptop0);
            let f01 = mask_extract(ptop1);
            let f10 = mask_extract(pbot0);
            let f11 = mask_extract(pbot1);
            let top = _mm256_fmadd_ps(vu, _mm256_sub_ps(f01, f00), f00);
            let bot = _mm256_fmadd_ps(vu, _mm256_sub_ps(f11, f10), f10);
            let val = _mm256_fmadd_ps(vv, _mm256_sub_ps(bot, top), top);
            let rnd = _mm256_round_ps(val, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            _mm256_min_epi32(_mm256_max_epi32(_mm256_cvttps_epi32(rnd), v0i), v255)
        }
    }

    let (width, height) = frame.size();
    let bgr = frame.bgr();
    let can_interior = width >= 3 && height >= 2;
    let max_x = (width.saturating_sub(2)) as f32;
    let max_y = (height.saturating_sub(1)) as f32;
    let row_stride = width * 3;
    let src_ptr = bgr.as_ptr().cast::<i32>();

    unsafe {
        let v_offsets = _mm256_setr_ps(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0);
        let v_inv0 = _mm256_set1_ps(inv[0]);
        let v_inv3 = _mm256_set1_ps(inv[3]);
        let v0 = _mm256_setzero_ps();
        let v0i = _mm256_setzero_si256();
        let vmax_x = _mm256_set1_ps(max_x);
        let vmax_y = _mm256_set1_ps(max_y);
        let v_w = _mm256_set1_epi32(width as i32);
        let v_3 = _mm256_set1_epi32(3);
        let vff = _mm256_set1_epi32(0xff);
        let v255 = _mm256_set1_epi32(255);

        for y in 0..side {
            let x_start = y as f32 * inv[1] + inv[2];
            let y_start = y as f32 * inv[4] + inv[5];
            let vx_start = _mm256_set1_ps(x_start);
            let vy_start = _mm256_set1_ps(y_start);
            let mut x = 0usize;
            if can_interior {
                while x + 8 <= side {
                    let vx = _mm256_add_ps(_mm256_set1_ps(x as f32), v_offsets);
                    let vpx = _mm256_fmadd_ps(vx, v_inv0, vx_start);
                    let vpy = _mm256_fmadd_ps(vx, v_inv3, vy_start);
                    let ok = _mm256_and_ps(
                        _mm256_and_ps(
                            _mm256_cmp_ps(vpx, v0, _CMP_GE_OQ),
                            _mm256_cmp_ps(vpx, vmax_x, _CMP_LT_OQ),
                        ),
                        _mm256_and_ps(
                            _mm256_cmp_ps(vpy, v0, _CMP_GE_OQ),
                            _mm256_cmp_ps(vpy, vmax_y, _CMP_LT_OQ),
                        ),
                    );
                    if _mm256_movemask_ps(ok) == 0xff {
                        let vsx = _mm256_floor_ps(vpx);
                        let vsy = _mm256_floor_ps(vpy);
                        let vu = _mm256_sub_ps(vpx, vsx);
                        let vv = _mm256_sub_ps(vpy, vsy);
                        let isx = _mm256_cvttps_epi32(vsx);
                        let isy = _mm256_cvttps_epi32(vsy);
                        let voff = _mm256_mullo_epi32(
                            _mm256_add_epi32(_mm256_mullo_epi32(isy, v_w), isx),
                            v_3,
                        );
                        let ptop0 = _mm256_i32gather_epi32::<1>(src_ptr, voff);
                        let ptop1 = _mm256_i32gather_epi32::<1>(src_ptr.byte_add(3), voff);
                        let pbot0 = _mm256_i32gather_epi32::<1>(src_ptr.byte_add(row_stride), voff);
                        let pbot1 =
                            _mm256_i32gather_epi32::<1>(src_ptr.byte_add(row_stride + 3), voff);
                        let quad = [ptop0, ptop1, pbot0, pbot1];
                        let vb = interp_ch(quad, 0, vff, [vu, vv], [v0i, v255]);
                        let vg = interp_ch(quad, 8, vff, [vu, vv], [v0i, v255]);
                        let vr = interp_ch(quad, 16, vff, [vu, vv], [v0i, v255]);
                        sink.write_8(y, x, side, vb, vg, vr);
                        x += 8;
                        continue;
                    }
                    for k in 0..8 {
                        warp_scalar_pixel(
                            bgr,
                            width,
                            height,
                            side,
                            inv,
                            border,
                            mirror_x,
                            x + k,
                            y,
                            x_start,
                            y_start,
                            sink,
                        )?;
                    }
                    x += 8;
                }
            }
            while x < side {
                warp_scalar_pixel(
                    bgr, width, height, side, inv, border, mirror_x, x, y, x_start, y_start, sink,
                )?;
                x += 1;
            }
        }
    }
    Ok(())
}
