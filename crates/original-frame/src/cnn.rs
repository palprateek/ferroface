//! Shared pure-Rust AVX2+FMA fused NHWC CNN execution kernels and worker pool.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

#[derive(Clone)]
pub enum Activation {
    None,
    Relu,
    PRelu(Vec<f32>),
}

#[derive(Clone)]
pub struct PackedConv1x1 {
    pub ci: usize,
    pub co: usize,
    pub w_packed: Vec<f32>,
    pub bias: Vec<f32>,
    pub act: Activation,
}

#[derive(Clone)]
pub struct PackedConvKxK {
    pub ci: usize,
    pub co: usize,
    pub kh: usize,
    pub kw: usize,
    pub stride_h: usize,
    pub stride_w: usize,
    pub pad_top: usize,
    pub pad_left: usize,
    pub w_packed: Vec<f32>,
    pub bias: Vec<f32>,
    pub act: Activation,
}

#[derive(Clone)]
pub struct PackedDwConv {
    pub c: usize,
    pub kh: usize,
    pub kw: usize,
    pub stride_h: usize,
    pub stride_w: usize,
    pub pad_top: usize,
    pub pad_left: usize,
    pub w_khwc: Vec<f32>,
    pub w_blocked8: Vec<f32>,
    pub bias: Vec<f32>,
    pub act: Activation,
}

/// Low-overhead persistent worker pool (Condvar sleep when idle, brief spin between layers).
pub struct FastPool {
    num_threads: usize,
    state: Arc<FastPoolState>,
    handles: Vec<std::thread::JoinHandle<()>>,
}

struct FastPoolState {
    num_threads: usize,
    epoch: AtomicUsize,
    finished: AtomicUsize,
    sleepers: AtomicUsize,
    stop: AtomicBool,
    active: AtomicBool,
    fn_ptr: AtomicPtr<()>,
    ctx_ptr: AtomicPtr<()>,
    mu: Mutex<()>,
    cv: Condvar,
}

pub fn shared_pool() -> &'static FastPool {
    static POOL: OnceLock<FastPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(4));
        FastPool::new(threads)
    })
}

impl FastPool {
    pub fn new(num_threads: usize) -> Self {
        let num_threads = num_threads.max(1);
        let state = Arc::new(FastPoolState {
            num_threads,
            epoch: AtomicUsize::new(0),
            finished: AtomicUsize::new(0),
            sleepers: AtomicUsize::new(0),
            stop: AtomicBool::new(false),
            active: AtomicBool::new(false),
            fn_ptr: AtomicPtr::new(std::ptr::null_mut()),
            ctx_ptr: AtomicPtr::new(std::ptr::null_mut()),
            mu: Mutex::new(()),
            cv: Condvar::new(),
        });
        let mut handles = Vec::new();
        for tid in 1..num_threads {
            let st = Arc::clone(&state);
            handles.push(std::thread::spawn(move || {
                let mut seen = 0usize;
                loop {
                    let mut spins = 0u32;
                    loop {
                        let ep = st.epoch.load(Ordering::Acquire);
                        if ep != seen {
                            seen = ep;
                            break;
                        }
                        if st.stop.load(Ordering::Acquire) {
                            return;
                        }
                        spins += 1;
                        let spin_cap = if st.active.load(Ordering::Relaxed) {
                            150_000
                        } else {
                            15_000
                        };
                        if spins < spin_cap {
                            std::hint::spin_loop();
                        } else {
                            let mut g = st.mu.lock().unwrap_or_else(|e| e.into_inner());
                            st.sleepers.fetch_add(1, Ordering::SeqCst);
                            while st.epoch.load(Ordering::Acquire) == seen
                                && !st.stop.load(Ordering::Acquire)
                            {
                                g = st.cv.wait(g).unwrap_or_else(|e| e.into_inner());
                            }
                            st.sleepers.fetch_sub(1, Ordering::SeqCst);
                            drop(g);
                            if st.stop.load(Ordering::Acquire) {
                                return;
                            }
                            spins = 0;
                        }
                    }
                    if st.stop.load(Ordering::Acquire) {
                        return;
                    }
                    let f_raw = st.fn_ptr.load(Ordering::Relaxed);
                    let ctx = st.ctx_ptr.load(Ordering::Relaxed);
                    let f: unsafe fn(*mut (), usize, usize) = unsafe { std::mem::transmute(f_raw) };
                    unsafe { f(ctx, tid, st.num_threads) };
                    st.finished.fetch_add(1, Ordering::Release);
                }
            }));
        }
        Self {
            num_threads,
            state,
            handles,
        }
    }

    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    pub fn set_active(&self, active: bool) {
        if self.num_threads <= 1 {
            return;
        }
        self.state.active.store(active, Ordering::SeqCst);
        if active && self.state.sleepers.load(Ordering::SeqCst) > 0 {
            let _g = self.state.mu.lock().unwrap_or_else(|e| e.into_inner());
            self.state.cv.notify_all();
        }
    }

    #[inline(always)]
    pub fn scope_run<F: Fn(usize, usize) + Sync>(&self, f: &F) {
        if self.num_threads <= 1 {
            f(0, 1);
            return;
        }
        unsafe fn trampoline<F: Fn(usize, usize) + Sync>(ctx: *mut (), tid: usize, n: usize) {
            let f = unsafe { &*(ctx as *const F) };
            f(tid, n);
        }
        let fp: unsafe fn(*mut (), usize, usize) = trampoline::<F>;
        self.state.fn_ptr.store(fp as *mut (), Ordering::Relaxed);
        self.state
            .ctx_ptr
            .store((f as *const F).cast_mut().cast(), Ordering::Relaxed);
        self.state.finished.store(0, Ordering::Release);
        self.state.epoch.fetch_add(1, Ordering::SeqCst);
        if self.state.sleepers.load(Ordering::SeqCst) > 0 {
            let _g = self.state.mu.lock().unwrap_or_else(|e| e.into_inner());
            self.state.cv.notify_all();
        }
        f(0, self.num_threads);
        let mut wait_spins = 0u32;
        while self.state.finished.load(Ordering::Acquire) < self.num_threads - 1 {
            wait_spins += 1;
            if wait_spins >= 200_000 {
                std::thread::yield_now();
                wait_spins = 0;
            } else {
                std::hint::spin_loop();
            }
        }
    }
}

impl Drop for FastPool {
    fn drop(&mut self) {
        self.state.stop.store(true, Ordering::SeqCst);
        self.state.active.store(false, Ordering::Release);
        {
            let _g = self.state.mu.lock().unwrap_or_else(|e| e.into_inner());
            self.state.epoch.fetch_add(1, Ordering::SeqCst);
            self.state.cv.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = (bits >> 10) & 0x1f;
    let frac = u32::from(bits & 0x03ff);
    let out = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut e = 127 - 14;
            let mut f = frac;
            while (f & 0x0400) == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x03ff;
            sign | ((e as u32) << 23) | (f << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (frac << 13)
    } else {
        sign | ((u32::from(exp) + (127 - 15)) << 23) | (frac << 13)
    };
    f32::from_bits(out)
}

pub fn decode_f32_bytes(bytes: &[u8], is_f16: bool) -> Vec<f32> {
    if is_f16 {
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f16_to_f32(u16::from_le_bytes(*c)))
            .collect()
    } else {
        let n = bytes.len() / 4;
        let mut out = vec![0.0f32; n];
        #[cfg(target_endian = "little")]
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), out.as_mut_ptr().cast::<u8>(), n * 4);
        }
        #[cfg(not(target_endian = "little"))]
        for (dst, c) in out.iter_mut().zip(bytes.as_chunks::<4>().0) {
            *dst = f32::from_le_bytes(*c);
        }
        out
    }
}

/// Pack weights `[co, k]` into `16`-col strips followed by `<= 8`-col tail strips,
/// using `elem(oc, kk)` to supply each scaled coefficient directly.
fn pack_weights_with(co: usize, k: usize, elem: impl Fn(usize, usize) -> f32) -> Vec<f32> {
    let mut packed = vec![0.0f32; co.next_multiple_of(8) * k];
    let mut off = 0;
    let mut c = 0;
    while c + 16 <= co {
        for kk in 0..k {
            for oc in 0..16 {
                packed[off + kk * 16 + oc] = elem(c + oc, kk);
            }
        }
        off += k * 16;
        c += 16;
    }
    while c < co {
        let rem = (co - c).min(8);
        for kk in 0..k {
            for oc in 0..rem {
                packed[off + kk * 8 + oc] = elem(c + oc, kk);
            }
        }
        off += k * 8;
        c += rem;
    }
    packed
}

/// Pack weight matrix `[co, k]` directly into 16-col strips followed by `<= 8`-col tail strips,
/// optionally multiplying per-channel `scale` into weights in the same pass.
pub fn pack_weights_co_k_scaled(w: &[f32], co: usize, k: usize, scale: Option<&[f32]>) -> Vec<f32> {
    pack_weights_with(co, k, |oc, kk| {
        let s = scale.map_or(1.0, |sc| sc[oc]);
        w[oc * k + kk] * s
    })
}

/// Pack `[co, ci, hw]` weights directly into `[co/16, hw*ci, 16]` strips with input & output scaling.
pub fn pack_weights_co_nchw_to_nhwc_scaled(
    w: &[f32],
    co: usize,
    ci: usize,
    hw: usize,
    scale_in: &[f32],
    scale_out: &[f32],
) -> Vec<f32> {
    let k = hw * ci;
    pack_weights_with(co, k, |oc, kk| {
        let p = kk / ci;
        let ic = kk % ci;
        w[oc * k + ic * hw + p] * (scale_in[ic] * scale_out[oc])
    })
}

pub fn pack_weights_co_k(w: &[f32], co: usize, k: usize) -> Vec<f32> {
    pack_weights_co_k_scaled(w, co, k, None)
}

pub fn pack_dw_blocked8(w_khwc: &[f32], kh: usize, kw: usize, c: usize) -> Vec<f32> {
    if !c.is_multiple_of(8) {
        return Vec::new();
    }
    let k_tot = kh * kw;
    let mut out = vec![0.0f32; c * k_tot];
    for cb in 0..(c / 8) {
        for tap in 0..k_tot {
            for i in 0..8 {
                out[(cb * k_tot + tap) * 8 + i] = w_khwc[tap * c + cb * 8 + i];
            }
        }
    }
    out
}

#[inline(always)]
fn apply_act_scalar(v: f32, c: usize, act: &Activation) -> f32 {
    match act {
        Activation::None => v,
        Activation::Relu => v.max(0.0),
        Activation::PRelu(alpha) => {
            if v >= 0.0 {
                v
            } else {
                v * alpha[c]
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn finish_8(
    mut acc: __m256,
    bias_ptr: *const f32,
    act: &Activation,
    co_offset: usize,
) -> __m256 {
    unsafe {
        acc = _mm256_add_ps(acc, _mm256_loadu_ps(bias_ptr.add(co_offset)));
        match act {
            Activation::None => acc,
            Activation::Relu => _mm256_max_ps(acc, _mm256_setzero_ps()),
            Activation::PRelu(alpha) => {
                let z = _mm256_setzero_ps();
                let sl = _mm256_loadu_ps(alpha.as_ptr().add(co_offset));
                _mm256_fmadd_ps(_mm256_min_ps(acc, z), sl, _mm256_max_ps(acc, z))
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn run_gemm_act(
    pool: Option<&FastPool>,
    x: &[f32],
    m: usize,
    k: usize,
    w_packed: &[f32],
    co: usize,
    bias: &[f32],
    act: &Activation,
    y: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        let work = m * k * co;
        if let Some(p) = pool.filter(|p| p.num_threads > 1 && work >= 65_536) {
            let mt = if m >= 196 {
                24
            } else if m >= 48 {
                18
            } else if m >= 12 {
                12
            } else {
                m.max(1)
            };
            let mut ct = 64usize;
            if m.div_ceil(mt) * co.div_ceil(ct) < p.num_threads() * 3 && co >= 32 {
                ct = 32;
            }
            if (m == 1 || m.div_ceil(mt) * co.div_ceil(ct) < p.num_threads() * 2) && co >= 16 {
                ct = 16;
            }
            let nmt = m.div_ceil(mt);
            let nct = co.div_ceil(ct);
            let total_tiles = nmt * nct;
            if total_tiles >= 2 {
                let next = AtomicUsize::new(0);
                let x_ptr = x.as_ptr() as usize;
                let y_ptr = y.as_mut_ptr() as usize;
                p.scope_run(&|_, _| loop {
                    let tidx = next.fetch_add(1, Ordering::Relaxed);
                    if tidx >= total_tiles {
                        break;
                    }
                    let mi = tidx / nct;
                    let ci = tidx % nct;
                    let m0 = mi * mt;
                    let m1 = (m0 + mt).min(m);
                    let c0 = ci * ct;
                    let c1 = (c0 + ct).min(co);
                    if m0 < m1 && c0 < c1 {
                        unsafe {
                            let xs = std::slice::from_raw_parts(
                                (x_ptr as *const f32).add(m0 * k),
                                (m1 - m0) * k,
                            );
                            let ys = std::slice::from_raw_parts_mut(
                                (y_ptr as *mut f32).add(m0 * co),
                                (m1 - m0) * co,
                            );
                            run_gemm_act_avx2_range(
                                xs,
                                m1 - m0,
                                k,
                                w_packed,
                                co,
                                bias,
                                act,
                                ys,
                                c0,
                                c1,
                            );
                        }
                    }
                });
                return;
            }
        }
        unsafe { run_gemm_act_avx2_range(x, m, k, w_packed, co, bias, act, y, 0, co) };
        return;
    }

    run_gemm_act_scalar(x, m, k, w_packed, co, bias, act, y);
}

#[allow(clippy::too_many_arguments)]
fn run_gemm_act_scalar(
    x: &[f32],
    m: usize,
    k: usize,
    w_packed: &[f32],
    co: usize,
    bias: &[f32],
    act: &Activation,
    y: &mut [f32],
) {
    let mut w_off = 0usize;
    let mut c = 0usize;
    while c < co {
        let strip = if c + 16 <= co { 16 } else { 8 };
        let rem = (co - c).min(strip);
        for r in 0..m {
            let xr = &x[r * k..][..k];
            let yr = &mut y[r * co + c..][..rem];
            yr.copy_from_slice(&bias[c..c + rem]);
            for (kk, &xv) in xr.iter().enumerate() {
                let wp = &w_packed[w_off + kk * strip..][..rem];
                for (dst, &wv) in yr.iter_mut().zip(wp) {
                    *dst += xv * wv;
                }
            }
            for (oc, dst) in yr.iter_mut().enumerate() {
                *dst = apply_act_scalar(*dst, c + oc, act);
            }
        }
        w_off += k * strip;
        c += rem;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn run_gemm_act_avx2_range(
    x: &[f32],
    m: usize,
    k: usize,
    w_packed: &[f32],
    co: usize,
    bias: &[f32],
    act: &Activation,
    y: &mut [f32],
    c_start: usize,
    c_end: usize,
) {
    unsafe {
        let mut bias_pad = [0.0f32; 8];
        let mut slope_pad = [0.0f32; 8];
        let w_start_off = (c_start / 16) * 16 * k;

        let m_block = if c_end - c_start <= 32 {
            64
        } else if m > 48 {
            48
        } else {
            m
        };
        for mb in (0..m).step_by(m_block.max(1)) {
            let m_end = (mb + m_block).min(m);
            let mut w_off = w_start_off;
            let mut c = c_start;
            while c + 16 <= c_end {
                let w_panel = w_packed.as_ptr().add(w_off);
                let mut r = mb;
                while r + 6 <= m_end {
                    let x0 = x.as_ptr().add(r * k);
                    let x1 = x0.add(k);
                    let x2 = x1.add(k);
                    let x3 = x2.add(k);
                    let x4 = x3.add(k);
                    let x5 = x4.add(k);
                    let z = _mm256_setzero_ps();
                    let mut c00 = z;
                    let mut c01 = z;
                    let mut c10 = z;
                    let mut c11 = z;
                    let mut c20 = z;
                    let mut c21 = z;
                    let mut c30 = z;
                    let mut c31 = z;
                    let mut c40 = z;
                    let mut c41 = z;
                    let mut c50 = z;
                    let mut c51 = z;
                    let mut wp = w_panel;
                    let k2 = k & !1;
                    let mut kk = 0;
                    while kk < k2 {
                        _mm_prefetch(wp.add(64) as *const i8, _MM_HINT_T0);
                        let w0 = _mm256_loadu_ps(wp);
                        let w1 = _mm256_loadu_ps(wp.add(8));
                        let a0 = _mm256_broadcast_ss(&*x0.add(kk));
                        c00 = _mm256_fmadd_ps(a0, w0, c00);
                        c01 = _mm256_fmadd_ps(a0, w1, c01);
                        let a1 = _mm256_broadcast_ss(&*x1.add(kk));
                        c10 = _mm256_fmadd_ps(a1, w0, c10);
                        c11 = _mm256_fmadd_ps(a1, w1, c11);
                        let a2 = _mm256_broadcast_ss(&*x2.add(kk));
                        c20 = _mm256_fmadd_ps(a2, w0, c20);
                        c21 = _mm256_fmadd_ps(a2, w1, c21);
                        let a3 = _mm256_broadcast_ss(&*x3.add(kk));
                        c30 = _mm256_fmadd_ps(a3, w0, c30);
                        c31 = _mm256_fmadd_ps(a3, w1, c31);
                        let a4 = _mm256_broadcast_ss(&*x4.add(kk));
                        c40 = _mm256_fmadd_ps(a4, w0, c40);
                        c41 = _mm256_fmadd_ps(a4, w1, c41);
                        let a5 = _mm256_broadcast_ss(&*x5.add(kk));
                        c50 = _mm256_fmadd_ps(a5, w0, c50);
                        c51 = _mm256_fmadd_ps(a5, w1, c51);

                        let w0b = _mm256_loadu_ps(wp.add(16));
                        let w1b = _mm256_loadu_ps(wp.add(24));
                        let b0a = _mm256_broadcast_ss(&*x0.add(kk + 1));
                        c00 = _mm256_fmadd_ps(b0a, w0b, c00);
                        c01 = _mm256_fmadd_ps(b0a, w1b, c01);
                        let b1a = _mm256_broadcast_ss(&*x1.add(kk + 1));
                        c10 = _mm256_fmadd_ps(b1a, w0b, c10);
                        c11 = _mm256_fmadd_ps(b1a, w1b, c11);
                        let b2a = _mm256_broadcast_ss(&*x2.add(kk + 1));
                        c20 = _mm256_fmadd_ps(b2a, w0b, c20);
                        c21 = _mm256_fmadd_ps(b2a, w1b, c21);
                        let b3a = _mm256_broadcast_ss(&*x3.add(kk + 1));
                        c30 = _mm256_fmadd_ps(b3a, w0b, c30);
                        c31 = _mm256_fmadd_ps(b3a, w1b, c31);
                        let b4a = _mm256_broadcast_ss(&*x4.add(kk + 1));
                        c40 = _mm256_fmadd_ps(b4a, w0b, c40);
                        c41 = _mm256_fmadd_ps(b4a, w1b, c41);
                        let b5a = _mm256_broadcast_ss(&*x5.add(kk + 1));
                        c50 = _mm256_fmadd_ps(b5a, w0b, c50);
                        c51 = _mm256_fmadd_ps(b5a, w1b, c51);

                        wp = wp.add(32);
                        kk += 2;
                    }
                    if kk < k {
                        let w0 = _mm256_loadu_ps(wp);
                        let w1 = _mm256_loadu_ps(wp.add(8));
                        let a0 = _mm256_broadcast_ss(&*x0.add(kk));
                        c00 = _mm256_fmadd_ps(a0, w0, c00);
                        c01 = _mm256_fmadd_ps(a0, w1, c01);
                        let a1 = _mm256_broadcast_ss(&*x1.add(kk));
                        c10 = _mm256_fmadd_ps(a1, w0, c10);
                        c11 = _mm256_fmadd_ps(a1, w1, c11);
                        let a2 = _mm256_broadcast_ss(&*x2.add(kk));
                        c20 = _mm256_fmadd_ps(a2, w0, c20);
                        c21 = _mm256_fmadd_ps(a2, w1, c21);
                        let a3 = _mm256_broadcast_ss(&*x3.add(kk));
                        c30 = _mm256_fmadd_ps(a3, w0, c30);
                        c31 = _mm256_fmadd_ps(a3, w1, c31);
                        let a4 = _mm256_broadcast_ss(&*x4.add(kk));
                        c40 = _mm256_fmadd_ps(a4, w0, c40);
                        c41 = _mm256_fmadd_ps(a4, w1, c41);
                        let a5 = _mm256_broadcast_ss(&*x5.add(kk));
                        c50 = _mm256_fmadd_ps(a5, w0, c50);
                        c51 = _mm256_fmadd_ps(a5, w1, c51);
                    }
                    let y0 = y.as_mut_ptr().add(r * co + c);
                    _mm256_storeu_ps(y0, finish_8(c00, bias.as_ptr(), act, c));
                    _mm256_storeu_ps(y0.add(8), finish_8(c01, bias.as_ptr(), act, c + 8));
                    let y1 = y0.add(co);
                    _mm256_storeu_ps(y1, finish_8(c10, bias.as_ptr(), act, c));
                    _mm256_storeu_ps(y1.add(8), finish_8(c11, bias.as_ptr(), act, c + 8));
                    let y2 = y1.add(co);
                    _mm256_storeu_ps(y2, finish_8(c20, bias.as_ptr(), act, c));
                    _mm256_storeu_ps(y2.add(8), finish_8(c21, bias.as_ptr(), act, c + 8));
                    let y3 = y2.add(co);
                    _mm256_storeu_ps(y3, finish_8(c30, bias.as_ptr(), act, c));
                    _mm256_storeu_ps(y3.add(8), finish_8(c31, bias.as_ptr(), act, c + 8));
                    let y4 = y3.add(co);
                    _mm256_storeu_ps(y4, finish_8(c40, bias.as_ptr(), act, c));
                    _mm256_storeu_ps(y4.add(8), finish_8(c41, bias.as_ptr(), act, c + 8));
                    let y5 = y4.add(co);
                    _mm256_storeu_ps(y5, finish_8(c50, bias.as_ptr(), act, c));
                    _mm256_storeu_ps(y5.add(8), finish_8(c51, bias.as_ptr(), act, c + 8));
                    r += 6;
                }
                while r < m_end {
                    let x0 = x.as_ptr().add(r * k);
                    let mut c00 = _mm256_setzero_ps();
                    let mut c01 = _mm256_setzero_ps();
                    let mut d00 = _mm256_setzero_ps();
                    let mut d01 = _mm256_setzero_ps();
                    let mut wp = w_panel;
                    let k4 = k & !3;
                    let mut kk = 0;
                    while kk < k4 {
                        _mm_prefetch(wp.add(128) as *const i8, _MM_HINT_T0);
                        let w0 = _mm256_loadu_ps(wp);
                        let w1 = _mm256_loadu_ps(wp.add(8));
                        let a0 = _mm256_broadcast_ss(&*x0.add(kk));
                        c00 = _mm256_fmadd_ps(a0, w0, c00);
                        c01 = _mm256_fmadd_ps(a0, w1, c01);

                        let w2 = _mm256_loadu_ps(wp.add(16));
                        let w3 = _mm256_loadu_ps(wp.add(24));
                        let a1 = _mm256_broadcast_ss(&*x0.add(kk + 1));
                        d00 = _mm256_fmadd_ps(a1, w2, d00);
                        d01 = _mm256_fmadd_ps(a1, w3, d01);

                        let w4 = _mm256_loadu_ps(wp.add(32));
                        let w5 = _mm256_loadu_ps(wp.add(40));
                        let a2 = _mm256_broadcast_ss(&*x0.add(kk + 2));
                        c00 = _mm256_fmadd_ps(a2, w4, c00);
                        c01 = _mm256_fmadd_ps(a2, w5, c01);

                        let w6 = _mm256_loadu_ps(wp.add(48));
                        let w7 = _mm256_loadu_ps(wp.add(56));
                        let a3 = _mm256_broadcast_ss(&*x0.add(kk + 3));
                        d00 = _mm256_fmadd_ps(a3, w6, d00);
                        d01 = _mm256_fmadd_ps(a3, w7, d01);

                        wp = wp.add(64);
                        kk += 4;
                    }
                    c00 = _mm256_add_ps(c00, d00);
                    c01 = _mm256_add_ps(c01, d01);
                    while kk < k {
                        let w0 = _mm256_loadu_ps(wp);
                        let w1 = _mm256_loadu_ps(wp.add(8));
                        wp = wp.add(16);
                        let a0 = _mm256_broadcast_ss(&*x0.add(kk));
                        c00 = _mm256_fmadd_ps(a0, w0, c00);
                        c01 = _mm256_fmadd_ps(a0, w1, c01);
                        kk += 1;
                    }
                    let y0 = y.as_mut_ptr().add(r * co + c);
                    _mm256_storeu_ps(y0, finish_8(c00, bias.as_ptr(), act, c));
                    _mm256_storeu_ps(y0.add(8), finish_8(c01, bias.as_ptr(), act, c + 8));
                    r += 1;
                }
                w_off += k * 16;
                c += 16;
            }
            while c < c_end {
                let rem = (c_end - c).min(8);
                let w_panel = w_packed.as_ptr().add(w_off);
                for oc in 0..rem {
                    bias_pad[oc] = bias[c + oc];
                    if let Activation::PRelu(sl) = act {
                        slope_pad[oc] = sl[c + oc];
                    }
                }
                for r in mb..m_end {
                    let x0 = x.as_ptr().add(r * k);
                    let mut c00 = _mm256_setzero_ps();
                    let mut wp = w_panel;
                    for kk in 0..k {
                        let w0 = _mm256_loadu_ps(wp);
                        wp = wp.add(8);
                        let a0 = _mm256_broadcast_ss(&*x0.add(kk));
                        c00 = _mm256_fmadd_ps(a0, w0, c00);
                    }
                    c00 = _mm256_add_ps(c00, _mm256_loadu_ps(bias_pad.as_ptr()));
                    c00 = match act {
                        Activation::None => c00,
                        Activation::Relu => _mm256_max_ps(c00, _mm256_setzero_ps()),
                        Activation::PRelu(_) => {
                            let z = _mm256_setzero_ps();
                            let sl = _mm256_loadu_ps(slope_pad.as_ptr());
                            _mm256_fmadd_ps(_mm256_min_ps(c00, z), sl, _mm256_max_ps(c00, z))
                        }
                    };
                    if rem == 8 {
                        _mm256_storeu_ps(y.as_mut_ptr().add(r * co + c), c00);
                    } else {
                        let mut tmp = [0.0f32; 8];
                        _mm256_storeu_ps(tmp.as_mut_ptr(), c00);
                        std::ptr::copy_nonoverlapping(
                            tmp.as_ptr(),
                            y.as_mut_ptr().add(r * co + c),
                            rem,
                        );
                    }
                }
                w_off += k * 8;
                c += rem;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn run_conv_kxk(
    pool: Option<&FastPool>,
    conv: &PackedConvKxK,
    x: &[f32],
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
    y: &mut [f32],
    im2col: &mut Vec<f32>,
) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && conv.ci == 3
        && conv.kh == 3
        && conv.kw == 3
        && conv.stride_h == 2
        && conv.stride_w == 2
        && conv.co.is_multiple_of(16)
        && conv.co > 0
        && out_h >= 1
    {
        if let Some(p) = pool.filter(|p| p.num_threads > 1 && out_h * out_w >= 4096 && out_h >= 4) {
            let chunk = (out_h / 12).max(1);
            let chunks = out_h.div_ceil(chunk);
            let next = AtomicUsize::new(0);
            let x_ptr = x.as_ptr() as usize;
            let y_ptr = y.as_mut_ptr() as usize;
            p.scope_run(&|_, _| loop {
                let cid = next.fetch_add(1, Ordering::Relaxed);
                if cid >= chunks {
                    break;
                }
                let oh0 = cid * chunk;
                let oh1 = (oh0 + chunk).min(out_h);
                unsafe {
                    let xs = std::slice::from_raw_parts(x_ptr as *const f32, in_h * in_w * 3);
                    let ys =
                        std::slice::from_raw_parts_mut(y_ptr as *mut f32, out_h * out_w * conv.co);
                    conv3x3_ci3_s2_avx2(conv, xs, in_h, in_w, oh0, oh1, out_w, ys);
                }
            });
        } else {
            unsafe { conv3x3_ci3_s2_avx2(conv, x, in_h, in_w, 0, out_h, out_w, y) };
        }
        return;
    }

    let k = conv.kh * conv.kw * conv.ci;
    let m = out_h * out_w;
    if im2col.len() < m * k {
        im2col.resize(m * k, 0.0);
    }
    let col = &mut im2col[..m * k];
    if let Some(p) = pool.filter(|p| p.num_threads > 1 && m * k >= 65_536 && out_h >= 4) {
        let x_ptr = x.as_ptr() as usize;
        let col_ptr = col.as_mut_ptr() as usize;
        p.scope_run(&|tid, n| {
            let oh0 = (out_h * tid) / n;
            let oh1 = (out_h * (tid + 1)) / n;
            if oh0 < oh1 {
                let xs = unsafe {
                    std::slice::from_raw_parts(x_ptr as *const f32, in_h * in_w * conv.ci)
                };
                let cs = unsafe {
                    std::slice::from_raw_parts_mut(
                        (col_ptr as *mut f32).add(oh0 * out_w * k),
                        (oh1 - oh0) * out_w * k,
                    )
                };
                im2col_rows(conv, xs, in_h, in_w, oh0, oh1, out_w, cs);
            }
        });
    } else {
        im2col_rows(conv, x, in_h, in_w, 0, out_h, out_w, col);
    }
    run_gemm_act(
        pool,
        col,
        m,
        k,
        &conv.w_packed,
        conv.co,
        &conv.bias,
        &conv.act,
        y,
    );
}

#[allow(clippy::too_many_arguments)]
fn im2col_rows(
    conv: &PackedConvKxK,
    x: &[f32],
    in_h: usize,
    in_w: usize,
    oh0: usize,
    oh1: usize,
    out_w: usize,
    col_slice: &mut [f32],
) {
    let k = conv.kh * conv.kw * conv.ci;
    let full_span = conv.kw * conv.ci;
    let has_bottom = oh1 > oh0 && (oh1 - 1) * conv.stride_h + conv.kh > in_h + conv.pad_top;
    let has_right = out_w > 0 && (out_w - 1) * conv.stride_w + conv.kw > in_w + conv.pad_left;
    if conv.pad_top != 0 || conv.pad_left != 0 || has_bottom || has_right {
        col_slice.fill(0.0);
    }
    for oh in oh0..oh1 {
        let base_iy = oh as isize * conv.stride_h as isize - conv.pad_top as isize;
        let row_col = &mut col_slice[(oh - oh0) * out_w * k..][..out_w * k];
        for ow in 0..out_w {
            let base_ix = ow as isize * conv.stride_w as isize - conv.pad_left as isize;
            let dst = &mut row_col[ow * k..][..k];
            if base_ix >= 0 && (base_ix as usize + conv.kw) <= in_w {
                for ky in 0..conv.kh {
                    let iy = base_iy + ky as isize;
                    if iy >= 0 && (iy as usize) < in_h {
                        let src_off = ((iy as usize) * in_w + base_ix as usize) * conv.ci;
                        let dst_off = ky * full_span;
                        dst[dst_off..dst_off + full_span]
                            .copy_from_slice(&x[src_off..src_off + full_span]);
                    }
                }
            } else {
                for ky in 0..conv.kh {
                    let iy = base_iy + ky as isize;
                    if iy >= 0 && (iy as usize) < in_h {
                        let y_row = (iy as usize) * in_w;
                        for kx in 0..conv.kw {
                            let ix = base_ix + kx as isize;
                            if ix >= 0 && (ix as usize) < in_w {
                                let src_off = (y_row + ix as usize) * conv.ci;
                                let dst_off = (ky * conv.kw + kx) * conv.ci;
                                dst[dst_off..dst_off + conv.ci]
                                    .copy_from_slice(&x[src_off..src_off + conv.ci]);
                            }
                        }
                    }
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn conv3x3_ci3_s2_avx2(
    conv: &PackedConvKxK,
    x: &[f32],
    in_h: usize,
    in_w: usize,
    oh0: usize,
    oh1: usize,
    out_w: usize,
    y: &mut [f32],
) {
    unsafe {
        let co = conv.co;
        let pt = conv.pad_top as isize;
        let pl = conv.pad_left as isize;
        let k = 27usize;
        let mut c = 0usize;
        let mut w_off = 0usize;
        while c + 16 <= co {
            let wp = conv.w_packed.as_ptr().add(w_off);
            for oh in oh0..oh1 {
                let base_iy = oh as isize * 2 - pt;
                let y_row = y.as_mut_ptr().add(oh * out_w * co + c);
                let full_y = base_iy >= 0 && (base_iy as usize + 2) < in_h;
                let ow_start = if full_y {
                    if pl > 0 { ((pl + 1) / 2) as usize } else { 0 }.min(out_w)
                } else {
                    out_w
                };
                let max_ix2 = (in_w as isize - 3) + pl;
                let ow_end = if full_y && max_ix2 >= 0 {
                    ((max_ix2 / 2) as usize + 1).min(out_w)
                } else {
                    ow_start
                }
                .max(ow_start);

                for ow in 0..ow_start {
                    let base_ix = ow as isize * 2 - pl;
                    let mut acc0 = _mm256_setzero_ps();
                    let mut acc1 = _mm256_setzero_ps();
                    for ky in 0..3isize {
                        let iy = base_iy + ky;
                        if iy < 0 || (iy as usize) >= in_h {
                            continue;
                        }
                        let row_p = x.as_ptr().add((iy as usize) * in_w * 3);
                        for kx in 0..3isize {
                            let ix = base_ix + kx;
                            if ix < 0 || (ix as usize) >= in_w {
                                continue;
                            }
                            let xp = row_p.add((ix as usize) * 3);
                            let tap = (ky as usize * 3 + kx as usize) * 3;
                            let wp0 = wp.add(tap * 16);
                            let a0 = _mm256_broadcast_ss(&*xp);
                            acc0 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(wp0), acc0);
                            acc1 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(wp0.add(8)), acc1);
                            let a1 = _mm256_broadcast_ss(&*xp.add(1));
                            acc0 = _mm256_fmadd_ps(a1, _mm256_loadu_ps(wp0.add(16)), acc0);
                            acc1 = _mm256_fmadd_ps(a1, _mm256_loadu_ps(wp0.add(24)), acc1);
                            let a2 = _mm256_broadcast_ss(&*xp.add(2));
                            acc0 = _mm256_fmadd_ps(a2, _mm256_loadu_ps(wp0.add(32)), acc0);
                            acc1 = _mm256_fmadd_ps(a2, _mm256_loadu_ps(wp0.add(40)), acc1);
                        }
                    }
                    let dst = y_row.add(ow * co);
                    _mm256_storeu_ps(dst, finish_8(acc0, conv.bias.as_ptr(), &conv.act, c));
                    _mm256_storeu_ps(
                        dst.add(8),
                        finish_8(acc1, conv.bias.as_ptr(), &conv.act, c + 8),
                    );
                }

                let mut ow = ow_start;
                if full_y {
                    let r0 = x.as_ptr().add((base_iy as usize) * in_w * 3);
                    let r1 = r0.add(in_w * 3);
                    let r2 = r1.add(in_w * 3);
                    while ow + 2 <= ow_end {
                        let ix0 = (ow as isize * 2 - pl) as usize * 3;
                        let ix1 = ix0 + 6;
                        let mut a00 = _mm256_setzero_ps();
                        let mut a01 = _mm256_setzero_ps();
                        let mut a10 = _mm256_setzero_ps();
                        let mut a11 = _mm256_setzero_ps();
                        for (rp, ky) in [(r0, 0usize), (r1, 1usize), (r2, 2usize)] {
                            for kx in 0..3usize {
                                let p0 = rp.add(ix0 + kx * 3);
                                let p1 = rp.add(ix1 + kx * 3);
                                let wp0 = wp.add((ky * 3 + kx) * 48);
                                for ch in 0..3usize {
                                    let w0 = _mm256_loadu_ps(wp0.add(ch * 16));
                                    let w1 = _mm256_loadu_ps(wp0.add(ch * 16 + 8));
                                    let s0 = _mm256_broadcast_ss(&*p0.add(ch));
                                    a00 = _mm256_fmadd_ps(s0, w0, a00);
                                    a01 = _mm256_fmadd_ps(s0, w1, a01);
                                    let s1 = _mm256_broadcast_ss(&*p1.add(ch));
                                    a10 = _mm256_fmadd_ps(s1, w0, a10);
                                    a11 = _mm256_fmadd_ps(s1, w1, a11);
                                }
                            }
                        }
                        let d0 = y_row.add(ow * co);
                        _mm256_storeu_ps(d0, finish_8(a00, conv.bias.as_ptr(), &conv.act, c));
                        _mm256_storeu_ps(
                            d0.add(8),
                            finish_8(a01, conv.bias.as_ptr(), &conv.act, c + 8),
                        );
                        let d1 = d0.add(co);
                        _mm256_storeu_ps(d1, finish_8(a10, conv.bias.as_ptr(), &conv.act, c));
                        _mm256_storeu_ps(
                            d1.add(8),
                            finish_8(a11, conv.bias.as_ptr(), &conv.act, c + 8),
                        );
                        ow += 2;
                    }
                }
                while ow < out_w {
                    let base_ix = ow as isize * 2 - pl;
                    let mut acc0 = _mm256_setzero_ps();
                    let mut acc1 = _mm256_setzero_ps();
                    for ky in 0..3isize {
                        let iy = base_iy + ky;
                        if iy < 0 || (iy as usize) >= in_h {
                            continue;
                        }
                        let row_p = x.as_ptr().add((iy as usize) * in_w * 3);
                        for kx in 0..3isize {
                            let ix = base_ix + kx;
                            if ix < 0 || (ix as usize) >= in_w {
                                continue;
                            }
                            let xp = row_p.add((ix as usize) * 3);
                            let tap = (ky as usize * 3 + kx as usize) * 3;
                            let wp0 = wp.add(tap * 16);
                            let a0 = _mm256_broadcast_ss(&*xp);
                            acc0 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(wp0), acc0);
                            acc1 = _mm256_fmadd_ps(a0, _mm256_loadu_ps(wp0.add(8)), acc1);
                            let a1 = _mm256_broadcast_ss(&*xp.add(1));
                            acc0 = _mm256_fmadd_ps(a1, _mm256_loadu_ps(wp0.add(16)), acc0);
                            acc1 = _mm256_fmadd_ps(a1, _mm256_loadu_ps(wp0.add(24)), acc1);
                            let a2 = _mm256_broadcast_ss(&*xp.add(2));
                            acc0 = _mm256_fmadd_ps(a2, _mm256_loadu_ps(wp0.add(32)), acc0);
                            acc1 = _mm256_fmadd_ps(a2, _mm256_loadu_ps(wp0.add(40)), acc1);
                        }
                    }
                    let dst = y_row.add(ow * co);
                    _mm256_storeu_ps(dst, finish_8(acc0, conv.bias.as_ptr(), &conv.act, c));
                    _mm256_storeu_ps(
                        dst.add(8),
                        finish_8(acc1, conv.bias.as_ptr(), &conv.act, c + 8),
                    );
                    ow += 1;
                }
            }
            w_off += k * 16;
            c += 16;
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn run_dw_conv(
    pool: Option<&FastPool>,
    dw: &PackedDwConv,
    x: &[f32],
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
    y: &mut [f32],
) {
    let work = out_h * out_w * dw.kh * dw.kw * dw.c;
    if let Some(p) = pool.filter(|p| p.num_threads > 1 && work >= 80_000 && out_h >= 4) {
        let chunk = (out_h / (p.num_threads * 4)).max(1);
        let chunks = out_h.div_ceil(chunk);
        let next = AtomicUsize::new(0);
        let x_ptr = x.as_ptr() as usize;
        let y_ptr = y.as_mut_ptr() as usize;
        p.scope_run(&|_, _| loop {
            let cid = next.fetch_add(1, Ordering::Relaxed);
            if cid >= chunks {
                break;
            }
            let oh0 = cid * chunk;
            let oh1 = (oh0 + chunk).min(out_h);
            if oh0 < oh1 {
                unsafe {
                    let xs = std::slice::from_raw_parts(x_ptr as *const f32, in_h * in_w * dw.c);
                    let ys =
                        std::slice::from_raw_parts_mut(y_ptr as *mut f32, out_h * out_w * dw.c);
                    run_dw_conv_rows(dw, xs, in_h, in_w, oh0, oh1, out_w, ys);
                }
            }
        });
        return;
    }
    run_dw_conv_rows(dw, x, in_h, in_w, 0, out_h, out_w, y);
}

#[allow(clippy::too_many_arguments)]
fn run_dw_conv_rows(
    dw: &PackedDwConv,
    x: &[f32],
    in_h: usize,
    in_w: usize,
    oh0: usize,
    oh1: usize,
    out_w: usize,
    y: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        if dw.kh == 3 && dw.kw == 3 && !dw.w_blocked8.is_empty() {
            unsafe { run_dw_3x3_blocked8_avx2(dw, x, in_h, in_w, oh0, oh1, out_w, y) };
            return;
        }
        unsafe { run_dw_conv_avx2_rows(dw, x, in_h, in_w, oh0, oh1, out_w, y) };
        return;
    }

    let c = dw.c;
    for oh in oh0..oh1 {
        let base_iy = oh as isize * dw.stride_h as isize - dw.pad_top as isize;
        for ow in 0..out_w {
            let base_ix = ow as isize * dw.stride_w as isize - dw.pad_left as isize;
            let dst = &mut y[(oh * out_w + ow) * c..][..c];
            dst.copy_from_slice(&dw.bias);
            for ky in 0..dw.kh {
                let iy = base_iy + ky as isize;
                if iy < 0 || (iy as usize) >= in_h {
                    continue;
                }
                for kx in 0..dw.kw {
                    let ix = base_ix + kx as isize;
                    if ix < 0 || (ix as usize) >= in_w {
                        continue;
                    }
                    let x_off = ((iy as usize) * in_w + ix as usize) * c;
                    let w_off = (ky * dw.kw + kx) * c;
                    for cc in 0..c {
                        dst[cc] += x[x_off + cc] * dw.w_khwc[w_off + cc];
                    }
                }
            }
            for (cc, d) in dst.iter_mut().enumerate() {
                *d = apply_act_scalar(*d, cc, &dw.act);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn run_dw_3x3_blocked8_avx2(
    dw: &PackedDwConv,
    x: &[f32],
    in_h: usize,
    in_w: usize,
    oh0: usize,
    oh1: usize,
    out_w: usize,
    y: &mut [f32],
) {
    unsafe {
        let c = dw.c;
        let in_row_stride = in_w * c;
        let out_row_stride = out_w * c;
        let z = _mm256_setzero_ps();
        let sh = dw.stride_h as isize;
        let sw = dw.stride_w as isize;
        let pt = dw.pad_top as isize;
        let pl = dw.pad_left as isize;

        for cb in 0..(c / 8) {
            let cc = cb * 8;
            let wb = dw.w_blocked8.as_ptr().add(cb * 9 * 8);
            let w00 = _mm256_loadu_ps(wb);
            let w01 = _mm256_loadu_ps(wb.add(8));
            let w02 = _mm256_loadu_ps(wb.add(16));
            let w10 = _mm256_loadu_ps(wb.add(24));
            let w11 = _mm256_loadu_ps(wb.add(32));
            let w12 = _mm256_loadu_ps(wb.add(40));
            let w20 = _mm256_loadu_ps(wb.add(48));
            let w21 = _mm256_loadu_ps(wb.add(56));
            let w22 = _mm256_loadu_ps(wb.add(64));
            let bias_v = _mm256_loadu_ps(dw.bias.as_ptr().add(cc));
            let slope_v = match &dw.act {
                Activation::PRelu(sl) => _mm256_loadu_ps(sl.as_ptr().add(cc)),
                _ => z,
            };

            for oh in oh0..oh1 {
                let iy0 = oh as isize * sh - pt;
                let iy1 = iy0 + 1;
                let iy2 = iy0 + 2;
                let full_y = iy0 >= 0 && iy2 < in_h as isize;
                let y_row = y.as_mut_ptr().add(oh * out_row_stride + cc);

                if full_y && (sw == 1 || sw == 2) {
                    let r0 = x.as_ptr().add((iy0 as usize) * in_row_stride + cc);
                    let r1 = r0.add(in_row_stride);
                    let r2 = r1.add(in_row_stride);
                    let ow_start = if pl > 0 {
                        ((pl + sw - 1) / sw) as usize
                    } else {
                        0
                    }
                    .min(out_w);
                    let max_ix2 = (in_w as isize - 3) + pl;
                    let ow_end = if max_ix2 >= 0 {
                        ((max_ix2 / sw) as usize + 1).min(out_w)
                    } else {
                        0
                    }
                    .max(ow_start);

                    for ow in 0..ow_start {
                        let base_ix = ow as isize * sw - pl;
                        let mut acc = bias_v;
                        if base_ix >= 0 && (base_ix as usize) < in_w {
                            let x_p = (base_ix as usize) * c;
                            acc = _mm256_fmadd_ps(_mm256_loadu_ps(r0.add(x_p)), w00, acc);
                            acc = _mm256_fmadd_ps(_mm256_loadu_ps(r1.add(x_p)), w10, acc);
                            acc = _mm256_fmadd_ps(_mm256_loadu_ps(r2.add(x_p)), w20, acc);
                        }
                        if base_ix + 1 >= 0 && ((base_ix + 1) as usize) < in_w {
                            let x_p = ((base_ix + 1) as usize) * c;
                            acc = _mm256_fmadd_ps(_mm256_loadu_ps(r0.add(x_p)), w01, acc);
                            acc = _mm256_fmadd_ps(_mm256_loadu_ps(r1.add(x_p)), w11, acc);
                            acc = _mm256_fmadd_ps(_mm256_loadu_ps(r2.add(x_p)), w21, acc);
                        }
                        if base_ix + 2 >= 0 && ((base_ix + 2) as usize) < in_w {
                            let x_p = ((base_ix + 2) as usize) * c;
                            acc = _mm256_fmadd_ps(_mm256_loadu_ps(r0.add(x_p)), w02, acc);
                            acc = _mm256_fmadd_ps(_mm256_loadu_ps(r1.add(x_p)), w12, acc);
                            acc = _mm256_fmadd_ps(_mm256_loadu_ps(r2.add(x_p)), w22, acc);
                        }
                        acc = match &dw.act {
                            Activation::None => acc,
                            Activation::Relu => _mm256_max_ps(acc, z),
                            Activation::PRelu(_) => _mm256_fmadd_ps(
                                _mm256_min_ps(acc, z),
                                slope_v,
                                _mm256_max_ps(acc, z),
                            ),
                        };
                        _mm256_storeu_ps(y_row.add(ow * c), acc);
                    }

                    let finish_dw = |acc: __m256| -> __m256 {
                        match &dw.act {
                            Activation::None => acc,
                            Activation::Relu => _mm256_max_ps(acc, z),
                            Activation::PRelu(_) => _mm256_fmadd_ps(
                                _mm256_min_ps(acc, z),
                                slope_v,
                                _mm256_max_ps(acc, z),
                            ),
                        }
                    };
                    let mut ow = ow_start;
                    if sw == 1 {
                        while ow + 4 <= ow_end {
                            let bx = (ow as isize - pl) as usize * c;
                            let mut acc0 = bias_v;
                            let mut acc1 = bias_v;
                            let mut acc2 = bias_v;
                            let mut acc3 = bias_v;

                            for (row_p, wa, wb, wc) in [
                                (r0, w00, w01, w02),
                                (r1, w10, w11, w12),
                                (r2, w20, w21, w22),
                            ] {
                                let t0 = _mm256_loadu_ps(row_p.add(bx));
                                let t1 = _mm256_loadu_ps(row_p.add(bx + c));
                                let t2 = _mm256_loadu_ps(row_p.add(bx + 2 * c));
                                acc0 = _mm256_fmadd_ps(t0, wa, acc0);
                                acc0 = _mm256_fmadd_ps(t1, wb, acc0);
                                acc0 = _mm256_fmadd_ps(t2, wc, acc0);
                                acc1 = _mm256_fmadd_ps(t1, wa, acc1);
                                acc1 = _mm256_fmadd_ps(t2, wb, acc1);
                                let t3 = _mm256_loadu_ps(row_p.add(bx + 3 * c));
                                acc1 = _mm256_fmadd_ps(t3, wc, acc1);
                                acc2 = _mm256_fmadd_ps(t2, wa, acc2);
                                acc2 = _mm256_fmadd_ps(t3, wb, acc2);
                                let t4 = _mm256_loadu_ps(row_p.add(bx + 4 * c));
                                acc2 = _mm256_fmadd_ps(t4, wc, acc2);
                                acc3 = _mm256_fmadd_ps(t3, wa, acc3);
                                acc3 = _mm256_fmadd_ps(t4, wb, acc3);
                                let t5 = _mm256_loadu_ps(row_p.add(bx + 5 * c));
                                acc3 = _mm256_fmadd_ps(t5, wc, acc3);
                            }

                            let dst = y_row.add(ow * c);
                            _mm256_storeu_ps(dst, finish_dw(acc0));
                            _mm256_storeu_ps(dst.add(c), finish_dw(acc1));
                            _mm256_storeu_ps(dst.add(2 * c), finish_dw(acc2));
                            _mm256_storeu_ps(dst.add(3 * c), finish_dw(acc3));
                            ow += 4;
                        }
                    } else {
                        while ow + 4 <= ow_end {
                            let bx0 = (ow as isize * 2 - pl) as usize * c;
                            let bx1 = bx0 + 2 * c;
                            let bx2 = bx0 + 4 * c;
                            let bx3 = bx0 + 6 * c;
                            let mut acc0 = bias_v;
                            let mut acc1 = bias_v;
                            let mut acc2 = bias_v;
                            let mut acc3 = bias_v;
                            for (row_p, wa, wb, wc) in [
                                (r0, w00, w01, w02),
                                (r1, w10, w11, w12),
                                (r2, w20, w21, w22),
                            ] {
                                acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(row_p.add(bx0)), wa, acc0);
                                acc0 =
                                    _mm256_fmadd_ps(_mm256_loadu_ps(row_p.add(bx0 + c)), wb, acc0);
                                let s01 = _mm256_loadu_ps(row_p.add(bx1));
                                acc0 = _mm256_fmadd_ps(s01, wc, acc0);
                                acc1 = _mm256_fmadd_ps(s01, wa, acc1);
                                acc1 =
                                    _mm256_fmadd_ps(_mm256_loadu_ps(row_p.add(bx1 + c)), wb, acc1);
                                let s12 = _mm256_loadu_ps(row_p.add(bx2));
                                acc1 = _mm256_fmadd_ps(s12, wc, acc1);
                                acc2 = _mm256_fmadd_ps(s12, wa, acc2);
                                acc2 =
                                    _mm256_fmadd_ps(_mm256_loadu_ps(row_p.add(bx2 + c)), wb, acc2);
                                let s23 = _mm256_loadu_ps(row_p.add(bx3));
                                acc2 = _mm256_fmadd_ps(s23, wc, acc2);
                                acc3 = _mm256_fmadd_ps(s23, wa, acc3);
                                acc3 =
                                    _mm256_fmadd_ps(_mm256_loadu_ps(row_p.add(bx3 + c)), wb, acc3);
                                acc3 = _mm256_fmadd_ps(
                                    _mm256_loadu_ps(row_p.add(bx3 + 2 * c)),
                                    wc,
                                    acc3,
                                );
                            }
                            let dst = y_row.add(ow * c);
                            _mm256_storeu_ps(dst, finish_dw(acc0));
                            _mm256_storeu_ps(dst.add(c), finish_dw(acc1));
                            _mm256_storeu_ps(dst.add(2 * c), finish_dw(acc2));
                            _mm256_storeu_ps(dst.add(3 * c), finish_dw(acc3));
                            ow += 4;
                        }
                        while ow + 2 <= ow_end {
                            let bx0 = (ow as isize * 2 - pl) as usize * c;
                            let bx1 = bx0 + 2 * c;
                            let mut acc0 = bias_v;
                            let mut acc1 = bias_v;
                            for (row_p, wa, wb, wc) in [
                                (r0, w00, w01, w02),
                                (r1, w10, w11, w12),
                                (r2, w20, w21, w22),
                            ] {
                                acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(row_p.add(bx0)), wa, acc0);
                                acc0 =
                                    _mm256_fmadd_ps(_mm256_loadu_ps(row_p.add(bx0 + c)), wb, acc0);
                                let shared = _mm256_loadu_ps(row_p.add(bx1));
                                acc0 = _mm256_fmadd_ps(shared, wc, acc0);
                                acc1 = _mm256_fmadd_ps(shared, wa, acc1);
                                acc1 =
                                    _mm256_fmadd_ps(_mm256_loadu_ps(row_p.add(bx1 + c)), wb, acc1);
                                acc1 = _mm256_fmadd_ps(
                                    _mm256_loadu_ps(row_p.add(bx1 + 2 * c)),
                                    wc,
                                    acc1,
                                );
                            }
                            let dst = y_row.add(ow * c);
                            _mm256_storeu_ps(dst, finish_dw(acc0));
                            _mm256_storeu_ps(dst.add(c), finish_dw(acc1));
                            ow += 2;
                        }
                    }
                    while ow < ow_end {
                        let base_x = (ow as isize * sw - pl) as usize * c;
                        let mut acc = bias_v;
                        acc = _mm256_fmadd_ps(_mm256_loadu_ps(r0.add(base_x)), w00, acc);
                        acc = _mm256_fmadd_ps(_mm256_loadu_ps(r0.add(base_x + c)), w01, acc);
                        acc = _mm256_fmadd_ps(_mm256_loadu_ps(r0.add(base_x + 2 * c)), w02, acc);
                        acc = _mm256_fmadd_ps(_mm256_loadu_ps(r1.add(base_x)), w10, acc);
                        acc = _mm256_fmadd_ps(_mm256_loadu_ps(r1.add(base_x + c)), w11, acc);
                        acc = _mm256_fmadd_ps(_mm256_loadu_ps(r1.add(base_x + 2 * c)), w12, acc);
                        acc = _mm256_fmadd_ps(_mm256_loadu_ps(r2.add(base_x)), w20, acc);
                        acc = _mm256_fmadd_ps(_mm256_loadu_ps(r2.add(base_x + c)), w21, acc);
                        acc = _mm256_fmadd_ps(_mm256_loadu_ps(r2.add(base_x + 2 * c)), w22, acc);
                        _mm256_storeu_ps(y_row.add(ow * c), finish_dw(acc));
                        ow += 1;
                    }

                    for ow in ow_end..out_w {
                        let base_ix = ow as isize * sw - pl;
                        let mut acc = bias_v;
                        if base_ix >= 0 && (base_ix as usize) < in_w {
                            let x_p = (base_ix as usize) * c;
                            acc = _mm256_fmadd_ps(_mm256_loadu_ps(r0.add(x_p)), w00, acc);
                            acc = _mm256_fmadd_ps(_mm256_loadu_ps(r1.add(x_p)), w10, acc);
                            acc = _mm256_fmadd_ps(_mm256_loadu_ps(r2.add(x_p)), w20, acc);
                        }
                        if base_ix + 1 >= 0 && ((base_ix + 1) as usize) < in_w {
                            let x_p = ((base_ix + 1) as usize) * c;
                            acc = _mm256_fmadd_ps(_mm256_loadu_ps(r0.add(x_p)), w01, acc);
                            acc = _mm256_fmadd_ps(_mm256_loadu_ps(r1.add(x_p)), w11, acc);
                            acc = _mm256_fmadd_ps(_mm256_loadu_ps(r2.add(x_p)), w21, acc);
                        }
                        if base_ix + 2 >= 0 && ((base_ix + 2) as usize) < in_w {
                            let x_p = ((base_ix + 2) as usize) * c;
                            acc = _mm256_fmadd_ps(_mm256_loadu_ps(r0.add(x_p)), w02, acc);
                            acc = _mm256_fmadd_ps(_mm256_loadu_ps(r1.add(x_p)), w12, acc);
                            acc = _mm256_fmadd_ps(_mm256_loadu_ps(r2.add(x_p)), w22, acc);
                        }
                        acc = match &dw.act {
                            Activation::None => acc,
                            Activation::Relu => _mm256_max_ps(acc, z),
                            Activation::PRelu(_) => _mm256_fmadd_ps(
                                _mm256_min_ps(acc, z),
                                slope_v,
                                _mm256_max_ps(acc, z),
                            ),
                        };
                        _mm256_storeu_ps(y_row.add(ow * c), acc);
                    }
                } else {
                    for ow in 0..out_w {
                        let base_ix = ow as isize * sw - pl;
                        let mut acc = bias_v;
                        let taps = [
                            (iy0, w00, w01, w02),
                            (iy1, w10, w11, w12),
                            (iy2, w20, w21, w22),
                        ];
                        for (iy, wa, wb_w, wc) in taps {
                            if iy < 0 || iy >= in_h as isize {
                                continue;
                            }
                            let r = x.as_ptr().add((iy as usize) * in_row_stride + cc);
                            if base_ix >= 0 && (base_ix as usize) < in_w {
                                acc = _mm256_fmadd_ps(
                                    _mm256_loadu_ps(r.add((base_ix as usize) * c)),
                                    wa,
                                    acc,
                                );
                            }
                            if base_ix + 1 >= 0 && ((base_ix + 1) as usize) < in_w {
                                acc = _mm256_fmadd_ps(
                                    _mm256_loadu_ps(r.add(((base_ix + 1) as usize) * c)),
                                    wb_w,
                                    acc,
                                );
                            }
                            if base_ix + 2 >= 0 && ((base_ix + 2) as usize) < in_w {
                                acc = _mm256_fmadd_ps(
                                    _mm256_loadu_ps(r.add(((base_ix + 2) as usize) * c)),
                                    wc,
                                    acc,
                                );
                            }
                        }
                        acc = match &dw.act {
                            Activation::None => acc,
                            Activation::Relu => _mm256_max_ps(acc, z),
                            Activation::PRelu(_) => _mm256_fmadd_ps(
                                _mm256_min_ps(acc, z),
                                slope_v,
                                _mm256_max_ps(acc, z),
                            ),
                        };
                        _mm256_storeu_ps(y_row.add(ow * c), acc);
                    }
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn run_dw_conv_avx2_rows(
    dw: &PackedDwConv,
    x: &[f32],
    in_h: usize,
    in_w: usize,
    oh0: usize,
    oh1: usize,
    out_w: usize,
    y: &mut [f32],
) {
    unsafe {
        let c = dw.c;
        for oh in oh0..oh1 {
            let base_iy = oh as isize * dw.stride_h as isize - dw.pad_top as isize;
            let full_y = base_iy >= 0 && (base_iy as usize + dw.kh) <= in_h;
            for ow in 0..out_w {
                let base_ix = ow as isize * dw.stride_w as isize - dw.pad_left as isize;
                let dst = y.as_mut_ptr().add((oh * out_w + ow) * c);
                let full_x = full_y && base_ix >= 0 && (base_ix as usize + dw.kw) <= in_w;
                let mut cc = 0;
                if full_x {
                    while cc + 8 <= c {
                        let mut acc = _mm256_loadu_ps(dw.bias.as_ptr().add(cc));
                        for ky in 0..dw.kh {
                            let row = (base_iy as usize + ky) * in_w;
                            for kx in 0..dw.kw {
                                let xp = x.as_ptr().add((row + base_ix as usize + kx) * c + cc);
                                let wp = dw.w_khwc.as_ptr().add((ky * dw.kw + kx) * c + cc);
                                acc =
                                    _mm256_fmadd_ps(_mm256_loadu_ps(xp), _mm256_loadu_ps(wp), acc);
                            }
                        }
                        let out = match &dw.act {
                            Activation::None => acc,
                            Activation::Relu => _mm256_max_ps(acc, _mm256_setzero_ps()),
                            Activation::PRelu(sl) => {
                                let z = _mm256_setzero_ps();
                                let slv = _mm256_loadu_ps(sl.as_ptr().add(cc));
                                _mm256_fmadd_ps(_mm256_min_ps(acc, z), slv, _mm256_max_ps(acc, z))
                            }
                        };
                        _mm256_storeu_ps(dst.add(cc), out);
                        cc += 8;
                    }
                    while cc < c {
                        let mut acc = dw.bias[cc];
                        for ky in 0..dw.kh {
                            let row = (base_iy as usize + ky) * in_w;
                            for kx in 0..dw.kw {
                                acc += x[(row + base_ix as usize + kx) * c + cc]
                                    * dw.w_khwc[(ky * dw.kw + kx) * c + cc];
                            }
                        }
                        *dst.add(cc) = apply_act_scalar(acc, cc, &dw.act);
                        cc += 1;
                    }
                } else {
                    while cc + 8 <= c {
                        let mut acc = _mm256_loadu_ps(dw.bias.as_ptr().add(cc));
                        for ky in 0..dw.kh {
                            let iy = base_iy + ky as isize;
                            if iy < 0 || (iy as usize) >= in_h {
                                continue;
                            }
                            let row = (iy as usize) * in_w;
                            for kx in 0..dw.kw {
                                let ix = base_ix + kx as isize;
                                if ix < 0 || (ix as usize) >= in_w {
                                    continue;
                                }
                                let xp = x.as_ptr().add((row + ix as usize) * c + cc);
                                let wp = dw.w_khwc.as_ptr().add((ky * dw.kw + kx) * c + cc);
                                acc =
                                    _mm256_fmadd_ps(_mm256_loadu_ps(xp), _mm256_loadu_ps(wp), acc);
                            }
                        }
                        let out = match &dw.act {
                            Activation::None => acc,
                            Activation::Relu => _mm256_max_ps(acc, _mm256_setzero_ps()),
                            Activation::PRelu(sl) => {
                                let z = _mm256_setzero_ps();
                                let slv = _mm256_loadu_ps(sl.as_ptr().add(cc));
                                _mm256_fmadd_ps(_mm256_min_ps(acc, z), slv, _mm256_max_ps(acc, z))
                            }
                        };
                        _mm256_storeu_ps(dst.add(cc), out);
                        cc += 8;
                    }
                    while cc < c {
                        let mut acc = dw.bias[cc];
                        for ky in 0..dw.kh {
                            let iy = base_iy + ky as isize;
                            if iy < 0 || (iy as usize) >= in_h {
                                continue;
                            }
                            let row = (iy as usize) * in_w;
                            for kx in 0..dw.kw {
                                let ix = base_ix + kx as isize;
                                if ix < 0 || (ix as usize) >= in_w {
                                    continue;
                                }
                                acc += x[(row + ix as usize) * c + cc]
                                    * dw.w_khwc[(ky * dw.kw + kx) * c + cc];
                            }
                        }
                        *dst.add(cc) = apply_act_scalar(acc, cc, &dw.act);
                        cc += 1;
                    }
                }
            }
        }
    }
}

pub fn run_add_act(a: &[f32], b: &[f32], c: usize, act: &Activation, y: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        unsafe { run_add_act_avx2(a, b, c, act, y) };
        return;
    }
    for (i, ((&av, &bv), out)) in a.iter().zip(b.iter()).zip(y.iter_mut()).enumerate() {
        *out = apply_act_scalar(av + bv, i % c, act);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn run_add_act_avx2(a: &[f32], b: &[f32], c: usize, act: &Activation, y: &mut [f32]) {
    unsafe {
        let len = y.len();
        let pixels = len / c;
        match act {
            Activation::None => {
                let mut i = 0;
                while i + 8 <= len {
                    let v = _mm256_add_ps(
                        _mm256_loadu_ps(a.as_ptr().add(i)),
                        _mm256_loadu_ps(b.as_ptr().add(i)),
                    );
                    _mm256_storeu_ps(y.as_mut_ptr().add(i), v);
                    i += 8;
                }
                while i < len {
                    y[i] = a[i] + b[i];
                    i += 1;
                }
            }
            Activation::Relu => {
                let z = _mm256_setzero_ps();
                let mut i = 0;
                while i + 8 <= len {
                    let v = _mm256_max_ps(
                        _mm256_add_ps(
                            _mm256_loadu_ps(a.as_ptr().add(i)),
                            _mm256_loadu_ps(b.as_ptr().add(i)),
                        ),
                        z,
                    );
                    _mm256_storeu_ps(y.as_mut_ptr().add(i), v);
                    i += 8;
                }
                while i < len {
                    y[i] = (a[i] + b[i]).max(0.0);
                    i += 1;
                }
            }
            Activation::PRelu(sl) => {
                let z = _mm256_setzero_ps();
                for p in 0..pixels {
                    let off = p * c;
                    let mut cc = 0;
                    while cc + 8 <= c {
                        let v = _mm256_add_ps(
                            _mm256_loadu_ps(a.as_ptr().add(off + cc)),
                            _mm256_loadu_ps(b.as_ptr().add(off + cc)),
                        );
                        let slv = _mm256_loadu_ps(sl.as_ptr().add(cc));
                        let o = _mm256_fmadd_ps(_mm256_min_ps(v, z), slv, _mm256_max_ps(v, z));
                        _mm256_storeu_ps(y.as_mut_ptr().add(off + cc), o);
                        cc += 8;
                    }
                    while cc < c {
                        let v = a[off + cc] + b[off + cc];
                        y[off + cc] = if v >= 0.0 { v } else { v * sl[cc] };
                        cc += 1;
                    }
                }
            }
        }
    }
}

pub fn run_gap(x: &[f32], pixels: usize, c: usize, y: &mut [f32]) {
    y.fill(0.0);
    for p in 0..pixels {
        let row = &x[p * c..][..c];
        for (dst, &src) in y.iter_mut().zip(row) {
            *dst += src;
        }
    }
    let scale = 1.0 / pixels as f32;
    for dst in y.iter_mut() {
        *dst *= scale;
    }
}

pub fn run_se_mul(x: &[f32], scale: &[f32], pixels: usize, c: usize, y: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        unsafe {
            for p in 0..pixels {
                let off = p * c;
                let mut cc = 0;
                while cc + 8 <= c {
                    let v = _mm256_mul_ps(
                        _mm256_loadu_ps(x.as_ptr().add(off + cc)),
                        _mm256_loadu_ps(scale.as_ptr().add(cc)),
                    );
                    _mm256_storeu_ps(y.as_mut_ptr().add(off + cc), v);
                    cc += 8;
                }
                while cc < c {
                    y[off + cc] = x[off + cc] * scale[cc];
                    cc += 1;
                }
            }
        }
        return;
    }
    for p in 0..pixels {
        let off = p * c;
        for cc in 0..c {
            y[off + cc] = x[off + cc] * scale[cc];
        }
    }
}

pub fn run_maxpool2x2(x: &[f32], in_h: usize, in_w: usize, c: usize, y: &mut [f32]) {
    let out_h = in_h / 2;
    let out_w = in_w / 2;
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && c.is_multiple_of(8) {
        unsafe {
            for oh in 0..out_h {
                let r0 = (oh * 2) * in_w * c;
                let r1 = (oh * 2 + 1) * in_w * c;
                for ow in 0..out_w {
                    let d = (oh * out_w + ow) * c;
                    let x00 = r0 + (ow * 2) * c;
                    let x01 = x00 + c;
                    let x10 = r1 + (ow * 2) * c;
                    let x11 = x10 + c;
                    let mut cc = 0;
                    while cc < c {
                        let v0 = _mm256_max_ps(
                            _mm256_loadu_ps(x.as_ptr().add(x00 + cc)),
                            _mm256_loadu_ps(x.as_ptr().add(x01 + cc)),
                        );
                        let v1 = _mm256_max_ps(
                            _mm256_loadu_ps(x.as_ptr().add(x10 + cc)),
                            _mm256_loadu_ps(x.as_ptr().add(x11 + cc)),
                        );
                        _mm256_storeu_ps(y.as_mut_ptr().add(d + cc), _mm256_max_ps(v0, v1));
                        cc += 8;
                    }
                }
            }
        }
        return;
    }
    for oh in 0..out_h {
        for ow in 0..out_w {
            let d = (oh * out_w + ow) * c;
            let p00 = ((oh * 2) * in_w + ow * 2) * c;
            let p01 = p00 + c;
            let p10 = p00 + in_w * c;
            let p11 = p10 + c;
            for cc in 0..c {
                y[d + cc] = x[p00 + cc]
                    .max(x[p01 + cc])
                    .max(x[p10 + cc])
                    .max(x[p11 + cc]);
            }
        }
    }
}

pub fn run_channel_pad_right(x: &[f32], pixels: usize, ci: usize, co: usize, y: &mut [f32]) {
    y.fill(0.0);
    for p in 0..pixels {
        y[p * co..p * co + ci].copy_from_slice(&x[p * ci..p * ci + ci]);
    }
}

pub fn run_resize2x_nearest(x: &[f32], ih: usize, iw: usize, c: usize, y: &mut [f32]) {
    let out_row = iw * 2 * c;
    for iy in 0..ih {
        let src_row = &x[iy * iw * c..(iy + 1) * iw * c];
        let (r0, r1) = y[(iy * 2) * out_row..(iy * 2 + 2) * out_row].split_at_mut(out_row);
        for ix in 0..iw {
            let px = &src_row[ix * c..ix * c + c];
            r0[ix * 2 * c..ix * 2 * c + c].copy_from_slice(px);
            r0[(ix * 2 + 1) * c..(ix * 2 + 2) * c].copy_from_slice(px);
        }
        r1.copy_from_slice(r0);
    }
}
