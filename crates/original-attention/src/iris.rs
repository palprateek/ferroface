//! Direct TFLite flatbuffer compiler and AVX2+FMA NHWC executor for `iris_landmark.tflite`.

use omaface_original_frame::cnn::{
    Activation, FastPool, PackedConv1x1, PackedConvKxK, PackedDwConv, decode_f32_bytes,
    pack_dw_blocked8, pack_weights_co_k, run_add_act, run_channel_pad_right, run_conv_kxk,
    run_dw_conv, run_gemm_act, run_maxpool2x2,
};
use std::collections::HashMap;
use tract_tflite::tflite::{self, BuiltinOperator, Padding, TensorType};

enum IrisStep {
    Conv1x1 {
        op: PackedConv1x1,
        in_buf: usize,
        out_buf: usize,
        h: usize,
        w: usize,
    },
    ConvKxK {
        op: PackedConvKxK,
        in_buf: usize,
        out_buf: usize,
        ih: usize,
        iw: usize,
        oh: usize,
        ow: usize,
    },
    DwConv {
        op: PackedDwConv,
        in_buf: usize,
        out_buf: usize,
        ih: usize,
        iw: usize,
        oh: usize,
        ow: usize,
    },
    Add {
        a_buf: usize,
        b_buf: usize,
        out_buf: usize,
        c: usize,
        act: Activation,
    },
    MaxPool2x2 {
        in_buf: usize,
        out_buf: usize,
        ih: usize,
        iw: usize,
        c: usize,
    },
    ChannelPadRight {
        in_buf: usize,
        out_buf: usize,
        pixels: usize,
        ci: usize,
        co: usize,
    },
    CopyAlias {
        in_buf: usize,
        out_buf: usize,
    },
}

pub(super) struct CompiledIris {
    ops: Vec<IrisStep>,
    buf_sizes: Vec<usize>,
    in_buf: usize,
    contour_buf: usize,
}

pub(super) struct IrisWs {
    bufs: Vec<Vec<f32>>,
    im2col: Vec<f32>,
}

impl CompiledIris {
    pub(super) fn new_ws(&self) -> IrisWs {
        IrisWs {
            bufs: self.buf_sizes.iter().map(|&n| vec![0.0; n]).collect(),
            im2col: Vec::new(),
        }
    }

    pub(super) fn input_mut<'a>(&self, ws: &'a mut IrisWs) -> &'a mut [f32] {
        &mut ws.bufs[self.in_buf]
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn run_contour(
        &self,
        pool: Option<&FastPool>,
        ws: &mut IrisWs,
        input: &[f32],
    ) -> Result<Vec<f32>, &'static str> {
        if input.len() != ws.bufs[self.in_buf].len() {
            return Err("iris input length mismatch");
        }
        ws.bufs[self.in_buf].copy_from_slice(input);
        Ok(self.run_contour_in_place(pool, ws))
    }

    pub(super) fn run_contour_in_place(
        &self,
        pool: Option<&FastPool>,
        ws: &mut IrisWs,
    ) -> Vec<f32> {
        for s in &self.ops {
            match s {
                IrisStep::Conv1x1 {
                    op,
                    in_buf,
                    out_buf,
                    h,
                    w,
                } => {
                    let (src, dst) = borrow_two(&mut ws.bufs, *in_buf, *out_buf);
                    run_gemm_act(
                        pool,
                        src,
                        h * w,
                        op.ci,
                        &op.w_packed,
                        op.co,
                        &op.bias,
                        &op.act,
                        dst,
                    );
                }
                IrisStep::ConvKxK {
                    op,
                    in_buf,
                    out_buf,
                    ih,
                    iw,
                    oh,
                    ow,
                } => {
                    let (src, dst) = borrow_two(&mut ws.bufs, *in_buf, *out_buf);
                    run_conv_kxk(pool, op, src, *ih, *iw, *oh, *ow, dst, &mut ws.im2col);
                }
                IrisStep::DwConv {
                    op,
                    in_buf,
                    out_buf,
                    ih,
                    iw,
                    oh,
                    ow,
                } => {
                    let (src, dst) = borrow_two(&mut ws.bufs, *in_buf, *out_buf);
                    run_dw_conv(pool, op, src, *ih, *iw, *oh, *ow, dst);
                }
                IrisStep::Add {
                    a_buf,
                    b_buf,
                    out_buf,
                    c,
                    act,
                } => {
                    let p = ws.bufs.as_mut_ptr();
                    unsafe {
                        run_add_act(
                            &*p.add(*a_buf),
                            &*p.add(*b_buf),
                            *c,
                            act,
                            &mut *p.add(*out_buf),
                        );
                    }
                }
                IrisStep::MaxPool2x2 {
                    in_buf,
                    out_buf,
                    ih,
                    iw,
                    c,
                } => {
                    let (src, dst) = borrow_two(&mut ws.bufs, *in_buf, *out_buf);
                    run_maxpool2x2(src, *ih, *iw, *c, dst);
                }
                IrisStep::ChannelPadRight {
                    in_buf,
                    out_buf,
                    pixels,
                    ci,
                    co,
                } => {
                    let (src, dst) = borrow_two(&mut ws.bufs, *in_buf, *out_buf);
                    run_channel_pad_right(src, *pixels, *ci, *co, dst);
                }
                IrisStep::CopyAlias { in_buf, out_buf } => {
                    let (src, dst) = borrow_two(&mut ws.bufs, *in_buf, *out_buf);
                    dst.copy_from_slice(src);
                }
            }
        }
        ws.bufs[self.contour_buf].clone()
    }
}

#[inline(always)]
fn borrow_two(bufs: &mut [Vec<f32>], src: usize, dst: usize) -> (&[f32], &mut [f32]) {
    assert_ne!(src, dst);
    if src < dst {
        let (l, r) = bufs.split_at_mut(dst);
        (&l[src], &mut r[0])
    } else {
        let (l, r) = bufs.split_at_mut(src);
        (&r[0], &mut l[dst])
    }
}

fn same_pad(in_dim: usize, stride: usize, k: usize) -> usize {
    let out_dim = in_dim.div_ceil(stride);
    ((out_dim - 1) * stride + k).saturating_sub(in_dim) / 2
}

pub(super) fn compile_iris(raw: &[u8]) -> Result<CompiledIris, &'static str> {
    let model = tflite::root_as_model(raw).map_err(|_| "invalid iris tflite flatbuffer")?;
    let opcodes = model.operator_codes().ok_or("missing iris opcodes")?;
    let sg = model.subgraphs().ok_or("missing iris subgraphs")?.get(0);
    let ops = sg.operators().ok_or("missing iris ops")?;
    let tensors = sg.tensors().ok_or("missing iris tensors")?;
    let buffers = model.buffers().ok_or("missing iris buffers")?;

    let read_t = |tid: usize| -> Result<Vec<f32>, &'static str> {
        let t = tensors.get(tid);
        let bytes = buffers
            .get(t.buffer() as usize)
            .data()
            .ok_or("missing iris tensor buffer")?
            .bytes();
        Ok(decode_f32_bytes(bytes, t.type_() == TensorType::FLOAT16))
    };
    let sh = |tid: usize| -> Result<Vec<usize>, &'static str> {
        Ok(tensors
            .get(tid)
            .shape()
            .ok_or("missing iris tensor shape")?
            .iter()
            .map(|d| d as usize)
            .collect())
    };

    let mut uses = vec![0usize; tensors.len()];
    for op in ops.iter() {
        for inp in op.inputs().ok_or("missing op inputs")?.iter() {
            if inp >= 0 {
                uses[inp as usize] += 1;
            }
        }
    }
    for out in sg.outputs().ok_or("missing sg outputs")?.iter() {
        uses[out as usize] += 1;
    }

    let mut prelu_at: HashMap<usize, (usize, Vec<f32>)> = HashMap::new();
    let mut skip = vec![false; ops.len()];
    for (i, op) in ops.iter().enumerate() {
        let code = opcodes.get(op.opcode_index() as usize);
        let b = if code.builtin_code().0 != 0 {
            code.builtin_code()
        } else {
            BuiltinOperator(i32::from(code.deprecated_builtin_code()))
        };
        if b == BuiltinOperator::PRELU {
            let ins = op.inputs().ok_or("missing prelu inputs")?;
            let in_tid = ins.get(0) as usize;
            if uses[in_tid] == 1 {
                let slope = read_t(ins.get(1) as usize)?;
                let out_tid = op.outputs().ok_or("missing prelu output")?.get(0) as usize;
                prelu_at.insert(in_tid, (out_tid, slope));
                skip[i] = true;
            }
        }
    }

    let mut tid_to_buf = HashMap::new();
    let mut buf_sizes = Vec::new();
    let alloc = |tid: usize,
                 shape: &[usize],
                 m: &mut HashMap<usize, usize>,
                 sz: &mut Vec<usize>|
     -> usize {
        if let Some(&b) = m.get(&tid) {
            return b;
        }
        let b = sz.len();
        sz.push(shape.iter().product());
        m.insert(tid, b);
        b
    };

    let in_tid = sg.inputs().ok_or("missing sg inputs")?.get(0) as usize;
    let in_buf = alloc(in_tid, &sh(in_tid)?, &mut tid_to_buf, &mut buf_sizes);

    let mut steps = Vec::new();
    for (i, op) in ops.iter().enumerate() {
        if skip[i] {
            continue;
        }
        let code = opcodes.get(op.opcode_index() as usize);
        let b = if code.builtin_code().0 != 0 {
            code.builtin_code()
        } else {
            BuiltinOperator(i32::from(code.deprecated_builtin_code()))
        };
        let ins = op.inputs().ok_or("missing op inputs")?;
        let raw_out = op.outputs().ok_or("missing op outputs")?.get(0) as usize;
        let (ft, act) = prelu_at
            .remove(&raw_out)
            .map_or((raw_out, Activation::None), |(t, s)| {
                (t, Activation::PRelu(s))
            });
        match b {
            BuiltinOperator::CONV_2D => {
                let opt = op
                    .builtin_options_as_conv_2_doptions()
                    .ok_or("missing Conv2D options")?;
                let (x, w, bi) = (
                    ins.get(0) as usize,
                    ins.get(1) as usize,
                    ins.get(2) as usize,
                );
                let (xsh, wsh, osh) = (sh(x)?, sh(w)?, sh(ft)?);
                let (ih, iw, ci, co, kh, kw, oh, ow) = (
                    xsh[1], xsh[2], xsh[3], wsh[0], wsh[1], wsh[2], osh[1], osh[2],
                );
                let (st_h, st_w) = (opt.stride_h() as usize, opt.stride_w() as usize);
                let in_b = tid_to_buf[&x];
                let out_b = alloc(ft, &osh, &mut tid_to_buf, &mut buf_sizes);
                let (wv, bv) = (read_t(w)?, read_t(bi)?);
                if kh == 1 && kw == 1 && st_h == 1 && st_w == 1 {
                    let w_packed = pack_weights_co_k(&wv, co, ci);
                    steps.push(IrisStep::Conv1x1 {
                        op: PackedConv1x1 {
                            ci,
                            co,
                            w_packed,
                            bias: bv,
                            act,
                        },
                        in_buf: in_b,
                        out_buf: out_b,
                        h: ih,
                        w: iw,
                    });
                } else {
                    let (pt, pl) = if opt.padding() == Padding::SAME {
                        (same_pad(ih, st_h, kh), same_pad(iw, st_w, kw))
                    } else {
                        (0, 0)
                    };
                    let w_packed = pack_weights_co_k(&wv, co, kh * kw * ci);
                    steps.push(IrisStep::ConvKxK {
                        op: PackedConvKxK {
                            ci,
                            co,
                            kh,
                            kw,
                            stride_h: st_h,
                            stride_w: st_w,
                            pad_top: pt,
                            pad_left: pl,
                            w_packed,
                            bias: bv,
                            act,
                        },
                        in_buf: in_b,
                        out_buf: out_b,
                        ih,
                        iw,
                        oh,
                        ow,
                    });
                }
            }
            BuiltinOperator::DEPTHWISE_CONV_2D => {
                let opt = op
                    .builtin_options_as_depthwise_conv_2_doptions()
                    .ok_or("missing DwConv options")?;
                let (x, w, bi) = (
                    ins.get(0) as usize,
                    ins.get(1) as usize,
                    ins.get(2) as usize,
                );
                let (xsh, wsh, osh) = (sh(x)?, sh(w)?, sh(ft)?);
                let (ih, iw, c, kh, kw, oh, ow) =
                    (xsh[1], xsh[2], xsh[3], wsh[1], wsh[2], osh[1], osh[2]);
                let (st_h, st_w) = (opt.stride_h() as usize, opt.stride_w() as usize);
                let (pt, pl) = if opt.padding() == Padding::SAME {
                    (same_pad(ih, st_h, kh), same_pad(iw, st_w, kw))
                } else {
                    (0, 0)
                };
                let in_b = tid_to_buf[&x];
                let out_b = alloc(ft, &osh, &mut tid_to_buf, &mut buf_sizes);
                let w_khwc = read_t(w)?;
                let w_blocked8 = pack_dw_blocked8(&w_khwc, kh, kw, c);
                steps.push(IrisStep::DwConv {
                    op: PackedDwConv {
                        c,
                        kh,
                        kw,
                        stride_h: st_h,
                        stride_w: st_w,
                        pad_top: pt,
                        pad_left: pl,
                        w_khwc,
                        w_blocked8,
                        bias: read_t(bi)?,
                        act,
                    },
                    in_buf: in_b,
                    out_buf: out_b,
                    ih,
                    iw,
                    oh,
                    ow,
                });
            }
            BuiltinOperator::ADD => {
                let osh = sh(ft)?;
                let (a, bb) = (
                    tid_to_buf[&(ins.get(0) as usize)],
                    tid_to_buf[&(ins.get(1) as usize)],
                );
                let out_b = alloc(ft, &osh, &mut tid_to_buf, &mut buf_sizes);
                steps.push(IrisStep::Add {
                    a_buf: a,
                    b_buf: bb,
                    out_buf: out_b,
                    c: osh[3],
                    act,
                });
            }
            BuiltinOperator::MAX_POOL_2D => {
                let x = ins.get(0) as usize;
                let (xsh, osh) = (sh(x)?, sh(ft)?);
                let in_b = tid_to_buf[&x];
                let out_b = alloc(ft, &osh, &mut tid_to_buf, &mut buf_sizes);
                steps.push(IrisStep::MaxPool2x2 {
                    in_buf: in_b,
                    out_buf: out_b,
                    ih: xsh[1],
                    iw: xsh[2],
                    c: xsh[3],
                });
            }
            BuiltinOperator::PAD => {
                let x = ins.get(0) as usize;
                let (xsh, osh) = (sh(x)?, sh(ft)?);
                let in_b = tid_to_buf[&x];
                let out_b = alloc(ft, &osh, &mut tid_to_buf, &mut buf_sizes);
                steps.push(IrisStep::ChannelPadRight {
                    in_buf: in_b,
                    out_buf: out_b,
                    pixels: xsh[1] * xsh[2],
                    ci: xsh[3],
                    co: osh[3],
                });
            }
            BuiltinOperator::RESHAPE => {
                let x = ins.get(0) as usize;
                let osh = sh(ft)?;
                let in_b = tid_to_buf[&x];
                let out_b = alloc(ft, &osh, &mut tid_to_buf, &mut buf_sizes);
                steps.push(IrisStep::CopyAlias {
                    in_buf: in_b,
                    out_buf: out_b,
                });
            }
            _ => return Err("unexpected op in iris_landmark"),
        }
    }

    let contour_tid = sg.outputs().ok_or("missing iris outputs")?.get(0) as usize;
    let contour_buf = *tid_to_buf
        .get(&contour_tid)
        .ok_or("missing iris contour buffer")?;
    Ok(CompiledIris {
        ops: steps,
        buf_sizes,
        in_buf,
        contour_buf,
    })
}
