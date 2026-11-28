//! Minimal zero-dependency ONNX graph compiler & NHWC runtime for PRelu/feed-forward CNNs.

use crate::cnn::{
    Activation, FastPool, PackedConv1x1, PackedConvKxK, PackedDwConv, decode_f32_bytes,
    pack_dw_blocked8, pack_weights_co_k, pack_weights_co_k_scaled,
    pack_weights_co_nchw_to_nhwc_scaled, run_add_act, run_conv_kxk, run_dw_conv, run_gap,
    run_gemm_act, run_maxpool2x2, run_resize2x_nearest, run_se_mul,
};
use std::collections::HashMap;

fn read_varint(data: &mut &[u8]) -> Result<u64, &'static str> {
    let mut v = 0;
    for s in (0..64).step_by(7) {
        let (&b, rest) = data.split_first().ok_or("unexpected EOF in varint")?;
        *data = rest;
        v |= u64::from(b & 127) << s;
        if b < 128 {
            return Ok(v);
        }
    }
    Err("varint overflow")
}

fn next_field<'a>(data: &mut &'a [u8]) -> Result<(u32, u8, &'a [u8]), &'static str> {
    let tag = read_varint(data)?;
    let wt = (tag & 7) as u8;
    let fn_id = (tag >> 3) as u32;
    let payload = match wt {
        0 => {
            let start = *data;
            read_varint(data)?;
            &start[..start.len() - data.len()]
        }
        1 => {
            let (a, b) = data.split_at_checked(8).ok_or("short fixed64")?;
            *data = b;
            a
        }
        2 => {
            let len = read_varint(data)? as usize;
            let (a, b) = data.split_at_checked(len).ok_or("short len-delimited")?;
            *data = b;
            a
        }
        5 => {
            let (a, b) = data.split_at_checked(4).ok_or("short fixed32")?;
            *data = b;
            a
        }
        _ => return Err("unsupported protobuf wire type"),
    };
    Ok((fn_id, wt, payload))
}

fn decode_varint_exact(mut s: &[u8]) -> Result<u64, &'static str> {
    read_varint(&mut s)
}

struct TensorInit<'a> {
    dims: Vec<usize>,
    raw: Option<&'a [u8]>,
    floats: Vec<f32>,
}

impl<'a> TensorInit<'a> {
    fn to_vec(&self) -> Vec<f32> {
        if let Some(r) = self.raw {
            decode_f32_bytes(r, false)
        } else {
            self.floats.clone()
        }
    }

    /// Borrow `&[f32]` zero-copy when little-endian and properly aligned (fallback to None).
    fn as_aligned_f32(&self) -> Option<&'a [f32]> {
        let r = self.raw?;
        if !cfg!(target_endian = "little") || r.len() % 4 != 0 {
            return None;
        }
        let ptr = r.as_ptr();
        if (ptr as usize).is_multiple_of(std::mem::align_of::<f32>()) {
            Some(unsafe { std::slice::from_raw_parts(ptr.cast::<f32>(), r.len() / 4) })
        } else {
            None
        }
    }
}

fn parse_tensor_proto<'a>(mut msg: &'a [u8]) -> Result<(String, TensorInit<'a>), &'static str> {
    let mut name = String::new();
    let mut dims = Vec::new();
    let mut raw: Option<&'a [u8]> = None;
    let mut floats = Vec::new();
    while !msg.is_empty() {
        let (fn_id, wt, p) = next_field(&mut msg)?;
        match fn_id {
            1 => dims.push(decode_varint_exact(p)? as usize),
            4 => {
                if wt == 5 {
                    let b: [u8; 4] = p.try_into().map_err(|_| "bad float")?;
                    floats.push(f32::from_le_bytes(b));
                } else {
                    for c in p.as_chunks::<4>().0 {
                        floats.push(f32::from_le_bytes(*c));
                    }
                }
            }
            8 => name = String::from_utf8_lossy(p).into_owned(),
            9 => raw = Some(p),
            _ => {}
        }
    }
    Ok((name, TensorInit { dims, raw, floats }))
}

struct OnnxNode {
    op: String,
    ins: Vec<String>,
    outs: Vec<String>,
    attrs: HashMap<String, AttrVal>,
}

enum AttrVal {
    Int(i64),
    Float(f32),
    Ints(Vec<i64>),
    Str(String),
}

fn parse_node_proto(mut msg: &[u8]) -> Result<OnnxNode, &'static str> {
    let mut op = String::new();
    let mut ins = Vec::new();
    let mut outs = Vec::new();
    let mut attrs = HashMap::new();
    while !msg.is_empty() {
        let (fn_id, _, p) = next_field(&mut msg)?;
        match fn_id {
            1 => ins.push(String::from_utf8_lossy(p).into_owned()),
            2 => outs.push(String::from_utf8_lossy(p).into_owned()),
            4 => op = String::from_utf8_lossy(p).into_owned(),
            5 => {
                let mut am = p;
                let mut aname = String::new();
                let mut ai = None;
                let mut af = None;
                let mut astr = None;
                let mut ais = Vec::new();
                while !am.is_empty() {
                    let (afn, awt, ap) = next_field(&mut am)?;
                    match afn {
                        1 => aname = String::from_utf8_lossy(ap).into_owned(),
                        2 => {
                            let b: [u8; 4] = ap.try_into().map_err(|_| "bad attr f")?;
                            af = Some(f32::from_le_bytes(b));
                        }
                        3 => ai = Some(decode_varint_exact(ap)? as i64),
                        4 => astr = Some(String::from_utf8_lossy(ap).into_owned()),
                        8 => {
                            if awt == 0 {
                                ais.push(decode_varint_exact(ap)? as i64);
                            } else {
                                let mut s = ap;
                                while !s.is_empty() {
                                    ais.push(read_varint(&mut s)? as i64);
                                }
                            }
                        }
                        _ => {}
                    }
                }
                if !ais.is_empty() {
                    attrs.insert(aname, AttrVal::Ints(ais));
                } else if let Some(v) = af {
                    attrs.insert(aname, AttrVal::Float(v));
                } else if let Some(v) = ai {
                    attrs.insert(aname, AttrVal::Int(v));
                } else if let Some(v) = astr {
                    attrs.insert(aname, AttrVal::Str(v));
                }
            }
            _ => {}
        }
    }
    Ok(OnnxNode {
        op,
        ins,
        outs,
        attrs,
    })
}

#[derive(Clone)]
pub enum OnnxStep {
    InputSubMul {
        in_buf: usize,
        out_buf: usize,
        sub: f32,
        mul: f32,
    },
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
    Gap {
        in_buf: usize,
        out_buf: usize,
        pixels: usize,
        c: usize,
    },
    MaxPool2x2 {
        in_buf: usize,
        out_buf: usize,
        ih: usize,
        iw: usize,
        c: usize,
    },
    Resize2x {
        in_buf: usize,
        out_buf: usize,
        ih: usize,
        iw: usize,
        c: usize,
    },
    Sigmoid {
        in_buf: usize,
        out_buf: usize,
    },
    SeMul {
        x_buf: usize,
        s_buf: usize,
        out_buf: usize,
        pixels: usize,
        c: usize,
    },
    Linear {
        op: PackedConv1x1,
        in_buf: usize,
        out_buf: usize,
    },
}

pub struct OnnxCompiled {
    pub steps: Vec<OnnxStep>,
    pub buf_sizes: Vec<usize>,
    pub in_buf: usize,
    pub out_bufs: Vec<usize>,
    pub in_h: usize,
    pub in_w: usize,
    pub in_c: usize,
}

pub struct OnnxWs {
    pub bufs: Vec<Vec<f32>>,
    pub im2col: Vec<f32>,
}

impl OnnxCompiled {
    pub fn new_ws(&self) -> OnnxWs {
        OnnxWs {
            bufs: self.buf_sizes.iter().map(|&n| vec![0.0; n]).collect(),
            im2col: Vec::new(),
        }
    }

    pub fn input_mut<'a>(&self, ws: &'a mut OnnxWs) -> &'a mut [f32] {
        &mut ws.bufs[self.in_buf]
    }

    pub fn run_nhwc_in_place(&self, pool: Option<&FastPool>, ws: &mut OnnxWs) -> Vec<f32> {
        self.exec_steps(pool, ws);
        ws.bufs[self.out_bufs[0]].clone()
    }

    pub fn run_nhwc_outputs_in_place(
        &self,
        pool: Option<&FastPool>,
        ws: &mut OnnxWs,
    ) -> Vec<Vec<f32>> {
        self.exec_steps(pool, ws);
        self.out_bufs.iter().map(|&b| ws.bufs[b].clone()).collect()
    }

    fn exec_steps(&self, pool: Option<&FastPool>, ws: &mut OnnxWs) {
        if let Some(p) = pool {
            p.set_active(true);
        }
        for s in &self.steps {
            match s {
                OnnxStep::InputSubMul {
                    in_buf,
                    out_buf,
                    sub,
                    mul,
                } => {
                    let (src, dst) = borrow_two(&mut ws.bufs, *in_buf, *out_buf);
                    for (d, &v) in dst.iter_mut().zip(src.iter()) {
                        *d = (v - *sub) * *mul;
                    }
                }
                OnnxStep::Conv1x1 {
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
                OnnxStep::ConvKxK {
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
                OnnxStep::DwConv {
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
                OnnxStep::Add {
                    a_buf,
                    b_buf,
                    out_buf,
                    c,
                    act,
                } => {
                    let ptr = ws.bufs.as_mut_ptr();
                    unsafe {
                        run_add_act(
                            &*ptr.add(*a_buf),
                            &*ptr.add(*b_buf),
                            *c,
                            act,
                            &mut *ptr.add(*out_buf),
                        );
                    }
                }
                OnnxStep::Gap {
                    in_buf,
                    out_buf,
                    pixels,
                    c,
                } => {
                    let (src, dst) = borrow_two(&mut ws.bufs, *in_buf, *out_buf);
                    run_gap(src, *pixels, *c, dst);
                }
                OnnxStep::MaxPool2x2 {
                    in_buf,
                    out_buf,
                    ih,
                    iw,
                    c,
                } => {
                    let (src, dst) = borrow_two(&mut ws.bufs, *in_buf, *out_buf);
                    run_maxpool2x2(src, *ih, *iw, *c, dst);
                }
                OnnxStep::Resize2x {
                    in_buf,
                    out_buf,
                    ih,
                    iw,
                    c,
                } => {
                    let (src, dst) = borrow_two(&mut ws.bufs, *in_buf, *out_buf);
                    run_resize2x_nearest(src, *ih, *iw, *c, dst);
                }
                OnnxStep::Sigmoid { in_buf, out_buf } => {
                    let (src, dst) = borrow_two(&mut ws.bufs, *in_buf, *out_buf);
                    for (d, &v) in dst.iter_mut().zip(src.iter()) {
                        *d = 1.0 / (1.0 + (-v).exp());
                    }
                }
                OnnxStep::SeMul {
                    x_buf,
                    s_buf,
                    out_buf,
                    pixels,
                    c,
                } => {
                    let ptr = ws.bufs.as_mut_ptr();
                    unsafe {
                        run_se_mul(
                            &*ptr.add(*x_buf),
                            &*ptr.add(*s_buf),
                            *pixels,
                            *c,
                            &mut *ptr.add(*out_buf),
                        );
                    }
                }
                OnnxStep::Linear {
                    op,
                    in_buf,
                    out_buf,
                } => {
                    let (src, dst) = borrow_two(&mut ws.bufs, *in_buf, *out_buf);
                    run_gemm_act(
                        pool,
                        src,
                        1,
                        op.ci,
                        &op.w_packed,
                        op.co,
                        &op.bias,
                        &op.act,
                        dst,
                    );
                }
            }
        }
        if let Some(p) = pool {
            p.set_active(false);
        }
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

fn bn_scale_shift(
    gamma: &[f32],
    beta: &[f32],
    mean: &[f32],
    var: &[f32],
    eps: f32,
) -> (Vec<f32>, Vec<f32>) {
    let mut scale = vec![0.0; gamma.len()];
    let mut shift = vec![0.0; gamma.len()];
    for i in 0..gamma.len() {
        let s = gamma[i] / (var[i] + eps).sqrt();
        scale[i] = s;
        shift[i] = beta[i] - mean[i] * s;
    }
    (scale, shift)
}

pub fn compile_onnx(
    raw: &[u8],
    in_h: usize,
    in_w: usize,
    in_c: usize,
    out_names: &[&str],
) -> Result<OnnxCompiled, &'static str> {
    let mut m = raw;
    let mut graph_bytes = None;
    while !m.is_empty() {
        let (fn_id, _, p) = next_field(&mut m)?;
        if fn_id == 7 {
            graph_bytes = Some(p);
            break;
        }
    }
    let mut g = graph_bytes.ok_or("missing ONNX graph")?;
    let mut inits: HashMap<String, TensorInit<'_>> = HashMap::new();
    let mut nodes: Vec<OnnxNode> = Vec::new();
    let mut graph_inputs: Vec<String> = Vec::new();
    while !g.is_empty() {
        let (fn_id, _, p) = next_field(&mut g)?;
        match fn_id {
            1 => nodes.push(parse_node_proto(p)?),
            5 => {
                let (n, t) = parse_tensor_proto(p)?;
                inits.insert(n, t);
            }
            11 => {
                let mut vi = p;
                while !vi.is_empty() {
                    let (vfn, _, vp) = next_field(&mut vi)?;
                    if vfn == 1 {
                        graph_inputs.push(String::from_utf8_lossy(vp).into_owned());
                        break;
                    }
                }
            }
            _ => {}
        }
    }
    let input_name = graph_inputs
        .into_iter()
        .find(|n| !inits.contains_key(n))
        .ok_or("missing graph input")?;

    let mut uses: HashMap<String, usize> = HashMap::new();
    for n in &nodes {
        for inp in &n.ins {
            *uses.entry(inp.clone()).or_default() += 1;
        }
    }
    for &on in out_names {
        *uses.entry(on.to_string()).or_default() += 1;
    }

    let mut shapes: HashMap<String, Vec<usize>> = HashMap::new();
    let mut name_to_buf: HashMap<String, usize> = HashMap::new();
    let mut buf_sizes: Vec<usize> = Vec::new();
    let alloc = |name: String,
                 sh: Vec<usize>,
                 name_to_buf: &mut HashMap<String, usize>,
                 buf_sizes: &mut Vec<usize>,
                 shapes: &mut HashMap<String, Vec<usize>>|
     -> usize {
        shapes.insert(name.clone(), sh.clone());
        let b = buf_sizes.len();
        buf_sizes.push(sh.iter().product());
        name_to_buf.insert(name, b);
        b
    };
    let in_buf = alloc(
        input_name.clone(),
        vec![1, in_h, in_w, in_c],
        &mut name_to_buf,
        &mut buf_sizes,
        &mut shapes,
    );

    let mut steps = Vec::new();
    let mut i = 0;
    let mut aliases: HashMap<String, String> = HashMap::new();
    let resolve = |s: &str, aliases: &HashMap<String, String>| -> String {
        let mut cur = s.to_string();
        while let Some(next) = aliases.get(&cur) {
            cur = next.clone();
        }
        cur
    };

    while i < nodes.len() {
        let n = &nodes[i];
        match n.op.as_str() {
            "Constant" => i += 1,
            "Sub" => {
                let sub = *inits
                    .get(&n.ins[1])
                    .ok_or("missing Sub init")?
                    .to_vec()
                    .first()
                    .ok_or("empty Sub init")?;
                let n2 = nodes.get(i + 1).ok_or("expected Mul after Sub")?;
                if n2.op != "Mul" {
                    return Err("expected Mul after Sub");
                }
                let mul = *inits
                    .get(&n2.ins[1])
                    .ok_or("missing Mul init")?
                    .to_vec()
                    .first()
                    .ok_or("empty Mul init")?;
                let x_name = resolve(&n.ins[0], &aliases);
                let sh = shapes[&x_name].clone();
                let x_buf = name_to_buf[&x_name];
                let out_buf = alloc(
                    n2.outs[0].clone(),
                    sh,
                    &mut name_to_buf,
                    &mut buf_sizes,
                    &mut shapes,
                );
                steps.push(OnnxStep::InputSubMul {
                    in_buf: x_buf,
                    out_buf,
                    sub,
                    mul,
                });
                i += 2;
            }
            "Conv" => {
                let x_name = resolve(&n.ins[0], &aliases);
                let x_sh = shapes[&x_name].clone();
                let (_, ih, iw, ci) = (x_sh[0], x_sh[1], x_sh[2], x_sh[3]);
                let x_buf = name_to_buf[&x_name];

                let w_init = inits.get(&n.ins[1]).ok_or("missing Conv weights")?;
                let (co, ci_g, kh, kw) = (
                    w_init.dims[0],
                    w_init.dims[1],
                    w_init.dims[2],
                    w_init.dims[3],
                );
                let mut bias = if n.ins.len() >= 3 && !n.ins[2].is_empty() {
                    inits[&n.ins[2]].to_vec()
                } else {
                    vec![0.0; co]
                };
                let grp = match n.attrs.get("group") {
                    Some(AttrVal::Int(v)) => *v as usize,
                    _ => 1,
                };
                let strides = match n.attrs.get("strides") {
                    Some(AttrVal::Ints(v)) => [v[0] as usize, v[1] as usize],
                    _ => [1, 1],
                };
                let pads = match n.attrs.get("pads") {
                    Some(AttrVal::Ints(v)) => {
                        [v[0] as usize, v[1] as usize, v[2] as usize, v[3] as usize]
                    }
                    _ => [0, 0, 0, 0],
                };
                let oh = (ih + pads[0] + pads[2] - kh) / strides[0] + 1;
                let ow = (iw + pads[1] + pads[3] - kw) / strides[1] + 1;

                let mut cur_out = n.outs[0].clone();
                let mut next_i = i + 1;
                let mut bn_scale: Option<Vec<f32>> = None;

                if next_i < nodes.len()
                    && uses.get(&cur_out) == Some(&1)
                    && nodes[next_i].op == "BatchNormalization"
                {
                    let bn = &nodes[next_i];
                    let eps = match bn.attrs.get("epsilon") {
                        Some(AttrVal::Float(v)) => *v,
                        _ => 1e-5,
                    };
                    let (scale, shift) = bn_scale_shift(
                        &inits[&bn.ins[1]].to_vec(),
                        &inits[&bn.ins[2]].to_vec(),
                        &inits[&bn.ins[3]].to_vec(),
                        &inits[&bn.ins[4]].to_vec(),
                        eps,
                    );
                    for oc in 0..co {
                        bias[oc] = bias[oc] * scale[oc] + shift[oc];
                    }
                    bn_scale = Some(scale);
                    cur_out = bn.outs[0].clone();
                    next_i += 1;
                }

                let mut act = Activation::None;
                if next_i < nodes.len() && uses.get(&cur_out) == Some(&1) {
                    if nodes[next_i].op == "Relu" {
                        act = Activation::Relu;
                        cur_out = nodes[next_i].outs[0].clone();
                        next_i += 1;
                    } else if nodes[next_i].op == "PRelu" {
                        let slope = inits[&nodes[next_i].ins[1]].to_vec();
                        act = Activation::PRelu(slope);
                        cur_out = nodes[next_i].outs[0].clone();
                        next_i += 1;
                    }
                }

                let out_buf = alloc(
                    cur_out,
                    vec![1, oh, ow, co],
                    &mut name_to_buf,
                    &mut buf_sizes,
                    &mut shapes,
                );

                let w_borrowed = w_init.as_aligned_f32();
                let w_owned;
                let w_slice = if let Some(s) = w_borrowed {
                    s
                } else {
                    w_owned = w_init.to_vec();
                    &w_owned
                };

                if (grp > 1 || (co == 1 && ci == 1 && (kh > 1 || kw > 1))) && ci_g == 1 && grp == co
                {
                    let mut w_khwc = vec![0.0; kh * kw * co];
                    for ky in 0..kh {
                        for kx in 0..kw {
                            for oc in 0..co {
                                let s = bn_scale.as_ref().map_or(1.0, |sc| sc[oc]);
                                w_khwc[(ky * kw + kx) * co + oc] =
                                    w_slice[oc * (kh * kw) + ky * kw + kx] * s;
                            }
                        }
                    }
                    let w_blocked8 = pack_dw_blocked8(&w_khwc, kh, kw, co);
                    steps.push(OnnxStep::DwConv {
                        op: PackedDwConv {
                            c: co,
                            kh,
                            kw,
                            stride_h: strides[0],
                            stride_w: strides[1],
                            pad_top: pads[0],
                            pad_left: pads[1],
                            w_khwc,
                            w_blocked8,
                            bias,
                            act,
                        },
                        in_buf: x_buf,
                        out_buf,
                        ih,
                        iw,
                        oh,
                        ow,
                    });
                } else if grp == 1 {
                    if kh == 1 && kw == 1 && strides == [1, 1] && pads == [0, 0, 0, 0] {
                        let w_packed =
                            pack_weights_co_k_scaled(w_slice, co, ci, bn_scale.as_deref());
                        steps.push(OnnxStep::Conv1x1 {
                            op: PackedConv1x1 {
                                ci,
                                co,
                                w_packed,
                                bias,
                                act,
                            },
                            in_buf: x_buf,
                            out_buf,
                            h: ih,
                            w: iw,
                        });
                    } else {
                        let k = kh * kw * ci;
                        let mut w_ohwi = vec![0.0; w_slice.len()];
                        for oc in 0..co {
                            let s = bn_scale.as_ref().map_or(1.0, |sc| sc[oc]);
                            for ic in 0..ci {
                                for ky in 0..kh {
                                    for kx in 0..kw {
                                        w_ohwi[oc * k + (ky * kw + kx) * ci + ic] =
                                            w_slice[((oc * ci + ic) * kh + ky) * kw + kx] * s;
                                    }
                                }
                            }
                        }
                        let w_packed = pack_weights_co_k(&w_ohwi, co, k);
                        steps.push(OnnxStep::ConvKxK {
                            op: PackedConvKxK {
                                ci,
                                co,
                                kh,
                                kw,
                                stride_h: strides[0],
                                stride_w: strides[1],
                                pad_top: pads[0],
                                pad_left: pads[1],
                                w_packed,
                                bias,
                                act,
                            },
                            in_buf: x_buf,
                            out_buf,
                            ih,
                            iw,
                            oh,
                            ow,
                        });
                    }
                } else {
                    return Err("unsupported group conv");
                }
                i = next_i;
            }
            "BatchNormalization" => {
                let x_name = resolve(&n.ins[0], &aliases);
                let x_sh = shapes[&x_name].clone();
                let eps = match n.attrs.get("epsilon") {
                    Some(AttrVal::Float(v)) => *v,
                    _ => 1e-5,
                };
                let (scale1, shift1) = bn_scale_shift(
                    &inits[&n.ins[1]].to_vec(),
                    &inits[&n.ins[2]].to_vec(),
                    &inits[&n.ins[3]].to_vec(),
                    &inits[&n.ins[4]].to_vec(),
                    eps,
                );
                if x_sh.len() == 4
                    && nodes.get(i + 1).map(|x| x.op.as_str()) == Some("Dropout")
                    && nodes.get(i + 2).map(|x| x.op.as_str()) == Some("Flatten")
                    && nodes.get(i + 3).map(|x| x.op.as_str()) == Some("Gemm")
                {
                    let gemm = &nodes[i + 3];
                    let w_raw = &inits[&gemm.ins[1]];
                    let (co, k_flat) = (w_raw.dims[0], w_raw.dims[1]);
                    let bias = inits[&gemm.ins[2]].to_vec();
                    let (_b, h, w, c) = (x_sh[0], x_sh[1], x_sh[2], x_sh[3]);
                    let hw = h * w;
                    if hw * c != k_flat {
                        return Err("SFace Gemm dimension mismatch");
                    }
                    let mut final_out = gemm.outs[0].clone();
                    let mut next_i = i + 4;
                    let mut scale2 = vec![1.0f32; co];
                    let mut shift2 = vec![0.0f32; co];
                    if nodes.get(next_i).map(|x| x.op.as_str()) == Some("BatchNormalization") {
                        let bn2 = &nodes[next_i];
                        let eps2 = match bn2.attrs.get("epsilon") {
                            Some(AttrVal::Float(v)) => *v,
                            _ => 1e-5,
                        };
                        (scale2, shift2) = bn_scale_shift(
                            &inits[&bn2.ins[1]].to_vec(),
                            &inits[&bn2.ins[2]].to_vec(),
                            &inits[&bn2.ins[3]].to_vec(),
                            &inits[&bn2.ins[4]].to_vec(),
                            eps2,
                        );
                        final_out = bn2.outs[0].clone();
                        next_i += 1;
                    }
                    let w_co_k = w_raw.to_vec();
                    let mut bias_folded = vec![0.0f32; co];
                    for oc in 0..co {
                        let s2 = scale2[oc];
                        let mut shift_acc = 0.0f64;
                        let src_row = &w_co_k[oc * k_flat..][..k_flat];
                        for ic in 0..c {
                            let sh1 = shift1[ic];
                            let sum_hw: f32 = src_row[ic * hw..][..hw].iter().copied().sum();
                            shift_acc += f64::from(sum_hw) * f64::from(sh1);
                        }
                        bias_folded[oc] = ((f64::from(bias[oc]) + shift_acc) * f64::from(s2)
                            + f64::from(shift2[oc]))
                            as f32;
                    }
                    let out_buf = alloc(
                        final_out,
                        vec![1, co],
                        &mut name_to_buf,
                        &mut buf_sizes,
                        &mut shapes,
                    );
                    let w_packed =
                        pack_weights_co_nchw_to_nhwc_scaled(&w_co_k, co, c, hw, &scale1, &scale2);
                    steps.push(OnnxStep::Linear {
                        op: PackedConv1x1 {
                            ci: k_flat,
                            co,
                            w_packed,
                            bias: bias_folded,
                            act: Activation::None,
                        },
                        in_buf: name_to_buf[&x_name],
                        out_buf,
                    });
                    i = next_i;
                } else if x_sh.len() == 2
                    && nodes.get(i + 1).map(|x| x.op.as_str()) == Some("MatMul")
                {
                    let mm = &nodes[i + 1];
                    let w_t = &inits[&mm.ins[1]];
                    let (k, co) = (w_t.dims[0], w_t.dims[1]);
                    let w_tv = w_t.to_vec();
                    let mut w_co_k = vec![0.0; co * k];
                    let mut bias = vec![0.0; co];
                    for oc in 0..co {
                        let mut sh_acc = 0.0f64;
                        for kk in 0..k {
                            let wv = w_tv[kk * co + oc];
                            w_co_k[oc * k + kk] = wv * scale1[kk];
                            sh_acc += f64::from(wv) * f64::from(shift1[kk]);
                        }
                        bias[oc] = sh_acc as f32;
                    }
                    let out_buf = alloc(
                        mm.outs[0].clone(),
                        vec![1, co],
                        &mut name_to_buf,
                        &mut buf_sizes,
                        &mut shapes,
                    );
                    let w_packed = pack_weights_co_k(&w_co_k, co, k);
                    steps.push(OnnxStep::Linear {
                        op: PackedConv1x1 {
                            ci: k,
                            co,
                            w_packed,
                            bias,
                            act: Activation::None,
                        },
                        in_buf: name_to_buf[&x_name],
                        out_buf,
                    });
                    i += 2;
                } else {
                    return Err("unhandled standalone BatchNormalization");
                }
            }
            "Add" => {
                let a_name = resolve(&n.ins[0], &aliases);
                let b_name = resolve(&n.ins[1], &aliases);
                let sh = shapes[&a_name].clone();
                let c = *sh.last().ok_or("empty shape")?;
                let out_buf = alloc(
                    n.outs[0].clone(),
                    sh,
                    &mut name_to_buf,
                    &mut buf_sizes,
                    &mut shapes,
                );
                steps.push(OnnxStep::Add {
                    a_buf: name_to_buf[&a_name],
                    b_buf: name_to_buf[&b_name],
                    out_buf,
                    c,
                    act: Activation::None,
                });
                i += 1;
            }
            "GlobalAveragePool" => {
                let x_name = resolve(&n.ins[0], &aliases);
                let x_sh = shapes[&x_name].clone();
                let (_b, h, w, c) = (x_sh[0], x_sh[1], x_sh[2], x_sh[3]);
                let out_buf = alloc(
                    n.outs[0].clone(),
                    vec![1, 1, 1, c],
                    &mut name_to_buf,
                    &mut buf_sizes,
                    &mut shapes,
                );
                steps.push(OnnxStep::Gap {
                    in_buf: name_to_buf[&x_name],
                    out_buf,
                    pixels: h * w,
                    c,
                });
                i += 1;
            }
            "Sigmoid" => {
                let x_name = resolve(&n.ins[0], &aliases);
                let sh = shapes[&x_name].clone();
                let out_buf = alloc(
                    n.outs[0].clone(),
                    sh,
                    &mut name_to_buf,
                    &mut buf_sizes,
                    &mut shapes,
                );
                steps.push(OnnxStep::Sigmoid {
                    in_buf: name_to_buf[&x_name],
                    out_buf,
                });
                i += 1;
            }
            "Mul" => {
                let a_name = resolve(&n.ins[0], &aliases);
                let b_name = resolve(&n.ins[1], &aliases);
                let x_sh = shapes[&a_name].clone();
                let (_b, h, w, c) = (x_sh[0], x_sh[1], x_sh[2], x_sh[3]);
                let out_buf = alloc(
                    n.outs[0].clone(),
                    x_sh,
                    &mut name_to_buf,
                    &mut buf_sizes,
                    &mut shapes,
                );
                steps.push(OnnxStep::SeMul {
                    x_buf: name_to_buf[&a_name],
                    s_buf: name_to_buf[&b_name],
                    out_buf,
                    pixels: h * w,
                    c,
                });
                i += 1;
            }
            "MaxPool" => {
                let x_name = resolve(&n.ins[0], &aliases);
                let x_sh = shapes[&x_name].clone();
                let (_, ih, iw, c) = (x_sh[0], x_sh[1], x_sh[2], x_sh[3]);
                let kh = match n.attrs.get("kernel_shape") {
                    Some(AttrVal::Ints(v)) if v.len() == 2 => [v[0] as usize, v[1] as usize],
                    _ => return Err("unsupported MaxPool kernel"),
                };
                let st = match n.attrs.get("strides") {
                    Some(AttrVal::Ints(v)) if v.len() == 2 => [v[0] as usize, v[1] as usize],
                    _ => [1, 1],
                };
                let pads = match n.attrs.get("pads") {
                    Some(AttrVal::Ints(v)) => v.iter().all(|&p| p == 0),
                    _ => true,
                };
                if kh != [2, 2]
                    || st != [2, 2]
                    || !pads
                    || !ih.is_multiple_of(2)
                    || !iw.is_multiple_of(2)
                {
                    return Err("unsupported MaxPool configuration");
                }
                let out_buf = alloc(
                    n.outs[0].clone(),
                    vec![1, ih / 2, iw / 2, c],
                    &mut name_to_buf,
                    &mut buf_sizes,
                    &mut shapes,
                );
                steps.push(OnnxStep::MaxPool2x2 {
                    in_buf: name_to_buf[&x_name],
                    out_buf,
                    ih,
                    iw,
                    c,
                });
                i += 1;
            }
            "Resize" => {
                let x_name = resolve(&n.ins[0], &aliases);
                let x_sh = shapes[&x_name].clone();
                let (_, ih, iw, c) = (x_sh[0], x_sh[1], x_sh[2], x_sh[3]);
                let mode = match n.attrs.get("mode") {
                    Some(AttrVal::Str(s)) => s.as_str(),
                    _ => "nearest",
                };
                if mode != "nearest" {
                    return Err("unsupported Resize interpolation mode");
                }
                let scales = n
                    .ins
                    .get(2)
                    .and_then(|k| inits.get(k))
                    .map(|t| t.to_vec())
                    .ok_or("missing Resize scales")?;
                if scales.as_slice() != [1.0, 1.0, 2.0, 2.0] {
                    return Err("unsupported Resize scales");
                }
                let out_buf = alloc(
                    n.outs[0].clone(),
                    vec![1, ih * 2, iw * 2, c],
                    &mut name_to_buf,
                    &mut buf_sizes,
                    &mut shapes,
                );
                steps.push(OnnxStep::Resize2x {
                    in_buf: name_to_buf[&x_name],
                    out_buf,
                    ih,
                    iw,
                    c,
                });
                i += 1;
            }
            "Transpose" => {
                let x_name = resolve(&n.ins[0], &aliases);
                let x_sh = shapes[&x_name].clone();
                let perm = match n.attrs.get("perm") {
                    Some(AttrVal::Ints(v)) => v.as_slice(),
                    _ => &[],
                };
                if perm != [0, 2, 3, 1] || x_sh.len() != 4 {
                    return Err("unsupported Transpose permutation");
                }
                aliases.insert(n.outs[0].clone(), x_name);
                shapes.insert(n.outs[0].clone(), x_sh);
                i += 1;
            }
            "Flatten" | "Reshape" => {
                let x_name = resolve(&n.ins[0], &aliases);
                let x_sh = shapes[&x_name].clone();
                if x_sh.len() == 4 && x_sh[1] * x_sh[2] == 1 {
                    aliases.insert(n.outs[0].clone(), x_name);
                    shapes.insert(n.outs[0].clone(), vec![1, x_sh[3]]);
                } else if x_sh.len() == 4 && n.op == "Reshape" {
                    aliases.insert(n.outs[0].clone(), x_name);
                    shapes.insert(n.outs[0].clone(), vec![1, x_sh[1] * x_sh[2], x_sh[3]]);
                } else {
                    return Err("unexpected Flatten/Reshape shape");
                }
                i += 1;
            }
            "MatMul" => {
                let x_name = resolve(&n.ins[0], &aliases);
                let w_t = &inits[&n.ins[1]];
                let (k, co) = (w_t.dims[0], w_t.dims[1]);
                let w_tv = w_t.to_vec();
                let mut w_co_k = vec![0.0; co * k];
                for oc in 0..co {
                    for kk in 0..k {
                        w_co_k[oc * k + kk] = w_tv[kk * co + oc];
                    }
                }
                let out_buf = alloc(
                    n.outs[0].clone(),
                    vec![1, co],
                    &mut name_to_buf,
                    &mut buf_sizes,
                    &mut shapes,
                );
                let w_packed = pack_weights_co_k(&w_co_k, co, k);
                steps.push(OnnxStep::Linear {
                    op: PackedConv1x1 {
                        ci: k,
                        co,
                        w_packed,
                        bias: vec![0.0; co],
                        act: Activation::None,
                    },
                    in_buf: name_to_buf[&x_name],
                    out_buf,
                });
                i += 1;
            }
            "Gemm" => {
                let x_name = resolve(&n.ins[0], &aliases);
                let w_init = &inits[&n.ins[1]];
                let trans_b = match n.attrs.get("transB") {
                    Some(AttrVal::Int(v)) => *v == 1,
                    _ => false,
                };
                if !trans_b {
                    return Err("expected transB=1");
                }
                let (co, k) = (w_init.dims[0], w_init.dims[1]);
                let bias = if n.ins.len() >= 3 {
                    inits[&n.ins[2]].to_vec()
                } else {
                    vec![0.0; co]
                };
                let out_buf = alloc(
                    n.outs[0].clone(),
                    vec![1, co],
                    &mut name_to_buf,
                    &mut buf_sizes,
                    &mut shapes,
                );
                let w_packed = pack_weights_co_k(&w_init.to_vec(), co, k);
                steps.push(OnnxStep::Linear {
                    op: PackedConv1x1 {
                        ci: k,
                        co,
                        w_packed,
                        bias,
                        act: Activation::None,
                    },
                    in_buf: name_to_buf[&x_name],
                    out_buf,
                });
                i += 1;
            }
            _ => return Err("unsupported ONNX op"),
        }
    }

    let mut out_bufs = Vec::with_capacity(out_names.len());
    for &on in out_names {
        let key = resolve(on, &aliases);
        out_bufs.push(*name_to_buf.get(&key).ok_or("missing graph output")?);
    }
    Ok(OnnxCompiled {
        steps,
        buf_sizes,
        in_buf,
        out_bufs,
        in_h,
        in_w,
        in_c,
    })
}
