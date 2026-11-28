//! A single camera frame, decoded to an 8-bit greyscale plane and, when the
//! camera has colour, to an RGB plane for the anti-spoofing model.
//!
//! FaceID never writes an image to disk. Frames live in memory for the
//! duration of one scan and are dropped when the socket closes. Recognizer
//! input is built from the grey plane by duplicating it into three channels,
//! which is what both YuNet and SFace expect for IR/greyscale sources. The
//! RGB plane is only used by the learned RGB liveness model; it is dropped
//! as soon as that score is computed.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PixelFormat {
    Grey8,
    Grey16LE,
    Yuyv,
    Nv12,
    Mjpeg,
    Rgb24,
    Bgr24,
    Unknown([u8; 4]),
}

impl PixelFormat {
    pub fn from_fourcc(cc: &[u8; 4]) -> Self {
        match cc {
            b"GREY" | b"Y800" | b"Y8  " | b"Y10 " | b"Y12 " => Self::Grey8,
            b"Y16 " | b"Y10P" | b"Y16B" | b"Z16 " => Self::Grey16LE,
            b"YUYV" | b"YUY2" | b"UYVY" => Self::Yuyv,
            b"NV12" => Self::Nv12,
            b"MJPG" | b"JPEG" => Self::Mjpeg,
            b"RGB3" | b"RGB4" => Self::Rgb24,
            b"BGR3" | b"BGR4" => Self::Bgr24,
            other => Self::Unknown(*other),
        }
    }

    /// Formats a genuine Windows Hello IR sensor offers. RGB cameras are
    /// deliberately absent: a photo attack should not silently be accepted.
    /// NV12 carries chroma, so it is never an IR-native format.
    pub fn is_ir_native(self) -> bool {
        matches!(self, Self::Grey8 | Self::Grey16LE)
    }
}

#[derive(Debug, Clone)]
pub struct Frame {
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub format: PixelFormat,
    pub bytes: Vec<u8>,
    /// For `Grey16LE`: the significant-bit depth chosen for this capture
    /// session (10, 12 or 16). Zero means "infer from this frame"; `Capture`
    /// holds the largest scale it has seen so a bright frame cannot rescale
    /// the stream mid-scan.
    pub y16_bits: u8,
}

impl Frame {
    pub fn new(width: u32, height: u32, format: PixelFormat, bytes: Vec<u8>) -> Self {
        let stride = if height > 0 {
            match format {
                // NV12 stores one and a half bytes per pixel; the row stride
                // is the Y-plane width, not the total divided by height.
                PixelFormat::Nv12 => (bytes.len() as u32).saturating_mul(2) / (height * 3),
                _ => (bytes.len() / height as usize) as u32,
            }
        } else {
            width
        };
        Self {
            width,
            height,
            stride,
            format,
            bytes,
            y16_bits: 0,
        }
    }

    /// Decode to one byte per pixel. `Mjpeg` uses a JPEG decoder; the others
    /// are direct conversions. Unsupported formats produce a clear error
    /// rather than garbage pixels that could be matched by accident.
    pub fn grey(&self) -> crate::Result<Grey> {
        let w = self.width as usize;
        let h = self.height as usize;
        let stride = self.stride as usize;
        let mut out = vec![0u8; w.saturating_mul(h)];
        if w == 0 || h == 0 {
            return Ok(Grey {
                width: self.width,
                height: self.height,
                data: out,
            });
        }

        match self.format {
            PixelFormat::Grey8 => {
                for y in 0..h {
                    let src = y * stride;
                    if src + w > self.bytes.len() {
                        break;
                    }
                    out[y * w..(y + 1) * w].copy_from_slice(&self.bytes[src..src + w]);
                }
            }
            PixelFormat::Grey16LE => {
                let bits = if self.y16_bits == 0 {
                    y16_bits_for(&self.bytes, w, h, stride)
                } else {
                    self.y16_bits
                };
                let full = ((1u32 << bits.min(16)) - 1) as f32;
                for y in 0..h {
                    for x in 0..w {
                        let i = y * stride + x * 2;
                        if i + 1 >= self.bytes.len() {
                            continue;
                        }
                        // 10/12-bit sensors are right-aligned; keeping the
                        // high byte alone turned them nearly black.
                        let v = u16::from_le_bytes([self.bytes[i], self.bytes[i + 1]]) as f32;
                        out[y * w + x] = ((v * 255.0 / full).round() as u32).min(255) as u8;
                    }
                }
            }
            PixelFormat::Yuyv => {
                // YUYV packs two pixels into four bytes: Y0 U Y1 V.
                for y in 0..h {
                    for x in 0..w {
                        let i = y * stride + (x / 2) * 4 + if x % 2 == 0 { 0 } else { 2 };
                        if i >= self.bytes.len() {
                            continue;
                        }
                        out[y * w + x] = self.bytes[i];
                    }
                }
            }
            PixelFormat::Nv12 => {
                nv12_check(w, h, stride, self.bytes.len())?;
                // The Y plane is a contiguous, stride-padded grey image.
                for y in 0..h {
                    let src = y * stride;
                    if src + w > self.bytes.len() {
                        break;
                    }
                    out[y * w..(y + 1) * w].copy_from_slice(&self.bytes[src..src + w]);
                }
            }
            PixelFormat::Rgb24 | PixelFormat::Bgr24 => {
                let b_offset = if self.format == PixelFormat::Bgr24 {
                    0
                } else {
                    2
                };
                for y in 0..h {
                    for x in 0..w {
                        let i = y * stride + x * 3;
                        if i + 2 >= self.bytes.len() {
                            continue;
                        }
                        let (r, g, b) = (
                            self.bytes[i + 2 - b_offset],
                            self.bytes[i + 1],
                            self.bytes[i + b_offset],
                        );
                        out[y * w + x] =
                            (0.299 * r as f32 + 0.587 * g as f32 + 0.114 * b as f32) as u8;
                    }
                }
            }
            PixelFormat::Mjpeg => {
                let mut decoder = jpeg_decoder::Decoder::new(std::io::Cursor::new(&self.bytes));
                let pixels = decoder
                    .decode()
                    .map_err(|e| crate::Error::Camera(format!("MJPEG decode failed: {e}")))?;
                let info = decoder
                    .info()
                    .ok_or_else(|| crate::Error::Camera("MJPEG header missing".into()))?;
                let (jw, jh) = (info.width as u32, info.height as u32);
                match info.pixel_format {
                    jpeg_decoder::PixelFormat::RGB24 => {
                        return Frame::new(jw, jh, PixelFormat::Rgb24, pixels).grey();
                    }
                    jpeg_decoder::PixelFormat::L8 => {
                        out = pixels;
                        return Ok(Grey {
                            width: jw,
                            height: jh,
                            data: out,
                        });
                    }
                    other => {
                        return Err(crate::Error::Camera(format!(
                            "unsupported JPEG pixel format {other:?}"
                        )));
                    }
                }
            }
            PixelFormat::Unknown(cc) => {
                return Err(crate::Error::Camera(format!(
                    "unsupported pixel format {:?}",
                    String::from_utf8_lossy(&cc)
                )));
            }
        }
        Ok(Grey {
            width: self.width,
            height: self.height,
            data: out,
        })
    }

    /// Decode to RGB24. Used only by the RGB anti-spoofing model, which was
    /// trained on colour crops; the grey plane above is still what detection
    /// and recognition consume. Grey-only sensors replicate their plane so
    /// the type is total, but the RGB lane never selects such a camera.
    pub fn rgb(&self) -> crate::Result<Rgb> {
        let w = self.width as usize;
        let h = self.height as usize;
        let stride = self.stride as usize;
        let mut out = vec![0u8; w.saturating_mul(h).saturating_mul(3)];
        if w == 0 || h == 0 {
            return Ok(Rgb {
                width: self.width,
                height: self.height,
                data: out,
            });
        }

        match self.format {
            PixelFormat::Grey8 | PixelFormat::Grey16LE => {
                // Reuse the grey decoder so a 10/12-bit Y16 frame is scaled
                // exactly as the detector sees it.
                let grey = self.grey()?;
                for (i, &v) in grey.data.iter().enumerate() {
                    let o = i * 3;
                    if o + 2 >= out.len() {
                        break;
                    }
                    out[o] = v;
                    out[o + 1] = v;
                    out[o + 2] = v;
                }
            }
            PixelFormat::Yuyv => {
                // BT.601 limited range, the format UVC webcams actually send.
                for y in 0..h {
                    for x in 0..w {
                        let i = y * stride + (x / 2) * 4;
                        if i + 3 >= self.bytes.len() {
                            continue;
                        }
                        let (yy, u, v) = (
                            self.bytes[i + if x % 2 == 0 { 0 } else { 2 }],
                            self.bytes[i + 1],
                            self.bytes[i + 3],
                        );
                        let (r, g, b) = yuv_to_rgb(yy, u, v);
                        let o = (y * w + x) * 3;
                        out[o] = r;
                        out[o + 1] = g;
                        out[o + 2] = b;
                    }
                }
            }
            PixelFormat::Nv12 => {
                nv12_check(w, h, stride, self.bytes.len())?;
                let uv_start = stride * h;
                for y in 0..h {
                    for x in 0..w {
                        let yi = y * stride + x;
                        let uvi = uv_start + (y / 2) * stride + (x / 2) * 2;
                        if yi >= self.bytes.len() || uvi + 1 >= self.bytes.len() {
                            continue;
                        }
                        let (r, g, b) =
                            yuv_to_rgb(self.bytes[yi], self.bytes[uvi], self.bytes[uvi + 1]);
                        let o = (y * w + x) * 3;
                        out[o] = r;
                        out[o + 1] = g;
                        out[o + 2] = b;
                    }
                }
            }
            PixelFormat::Rgb24 => {
                for y in 0..h {
                    for x in 0..w {
                        let src = y * stride + x * 3;
                        if src + 2 >= self.bytes.len() {
                            continue;
                        }
                        let o = (y * w + x) * 3;
                        out[o..o + 3].copy_from_slice(&self.bytes[src..src + 3]);
                    }
                }
            }
            PixelFormat::Bgr24 => {
                for y in 0..h {
                    for x in 0..w {
                        let src = y * stride + x * 3;
                        if src + 2 >= self.bytes.len() {
                            continue;
                        }
                        let o = (y * w + x) * 3;
                        out[o] = self.bytes[src + 2];
                        out[o + 1] = self.bytes[src + 1];
                        out[o + 2] = self.bytes[src];
                    }
                }
            }
            PixelFormat::Mjpeg => {
                let (jw, jh, pixels) = jpeg_rgb(&self.bytes)?;
                return Ok(Rgb {
                    width: jw,
                    height: jh,
                    data: pixels,
                });
            }
            PixelFormat::Unknown(cc) => {
                return Err(crate::Error::Camera(format!(
                    "unsupported pixel format {:?}",
                    String::from_utf8_lossy(&cc)
                )));
            }
        }
        Ok(Rgb {
            width: self.width,
            height: self.height,
            data: out,
        })
    }
}

/// BT.601 limited-range YUV to RGB, with the result clamped.
fn yuv_to_rgb(y: u8, u: u8, v: u8) -> (u8, u8, u8) {
    let c = y as i32 - 16;
    let d = u as i32 - 128;
    let e = v as i32 - 128;
    let r = ((298 * c + 409 * e + 128) >> 8).clamp(0, 255) as u8;
    let g = ((298 * c - 100 * d - 208 * e + 128) >> 8).clamp(0, 255) as u8;
    let b = ((298 * c + 516 * d + 128) >> 8).clamp(0, 255) as u8;
    (r, g, b)
}

/// NV12 has no odd dimensions and needs a full UV plane. A short buffer is a
/// driver bug; decode a clear error rather than reading past it.
fn nv12_check(w: usize, h: usize, stride: usize, len: usize) -> crate::Result<()> {
    if !w.is_multiple_of(2) || !h.is_multiple_of(2) {
        return Err(crate::Error::Camera(
            "NV12 requires even width and height".into(),
        ));
    }
    let need = stride.saturating_mul(h * 3 / 2 - 1).saturating_add(w);
    if len < need {
        return Err(crate::Error::Camera(format!(
            "NV12 buffer is {len} bytes, needs at least {need} for {w}x{h} stride {stride}"
        )));
    }
    Ok(())
}

/// Infer the significant-bit depth of a right-aligned Y16 frame from its
/// brightest sample. A 10-bit sensor tops out at 1023 and a 12-bit one at
/// 4095; anything larger is treated as full 16-bit. The caller holds the
/// largest scale seen for the session so one bright frame cannot rescale it.
pub(crate) fn y16_bits_for(bytes: &[u8], width: usize, height: usize, stride: usize) -> u8 {
    let mut max = 0u16;
    for y in 0..height {
        let row = y * stride;
        for x in 0..width {
            let i = row + x * 2;
            if i + 1 >= bytes.len() {
                break;
            }
            let v = u16::from_le_bytes([bytes[i], bytes[i + 1]]);
            if v > max {
                max = v;
            }
        }
    }
    match max {
        0 => 16,
        1..=1023 => 10,
        1024..=4095 => 12,
        _ => 16,
    }
}

/// Decode a JPEG to RGB24. Shared by `Frame::rgb` and `Rgb::from_jpeg`.
fn jpeg_rgb(bytes: &[u8]) -> crate::Result<(u32, u32, Vec<u8>)> {
    let mut decoder = jpeg_decoder::Decoder::new(std::io::Cursor::new(bytes));
    let pixels = decoder
        .decode()
        .map_err(|e| crate::Error::Camera(format!("JPEG decode failed: {e}")))?;
    let info = decoder
        .info()
        .ok_or_else(|| crate::Error::Camera("JPEG header missing".into()))?;
    let (w, h) = (info.width as u32, info.height as u32);
    match info.pixel_format {
        jpeg_decoder::PixelFormat::RGB24 => Ok((w, h, pixels)),
        jpeg_decoder::PixelFormat::L8 => {
            let mut rgb = vec![0u8; pixels.len() * 3];
            for (i, &v) in pixels.iter().enumerate() {
                rgb[i * 3] = v;
                rgb[i * 3 + 1] = v;
                rgb[i * 3 + 2] = v;
            }
            Ok((w, h, rgb))
        }
        jpeg_decoder::PixelFormat::CMYK32 => {
            let mut rgb = vec![0u8; (w as usize * h as usize) * 3];
            for (i, p) in pixels.as_chunks::<4>().0.iter().enumerate() {
                if i * 3 + 2 >= rgb.len() {
                    break;
                }
                let k = p[3] as f32 / 255.0;
                rgb[i * 3] = (255.0 * (1.0 - p[0] as f32 / 255.0) * (1.0 - k)) as u8;
                rgb[i * 3 + 1] = (255.0 * (1.0 - p[1] as f32 / 255.0) * (1.0 - k)) as u8;
                rgb[i * 3 + 2] = (255.0 * (1.0 - p[2] as f32 / 255.0) * (1.0 - k)) as u8;
            }
            Ok((w, h, rgb))
        }
        other => Err(crate::Error::Camera(format!(
            "unsupported JPEG pixel format {other:?}"
        ))),
    }
}

#[derive(Debug, Clone)]
pub struct Grey {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

impl Grey {
    /// Decode a JPEG into a greyscale plane. Used by `faceid probe --image`
    /// to verify detection offline, without a camera or a live session.
    pub fn from_jpeg(data: &[u8]) -> crate::Result<Grey> {
        let mut decoder = jpeg_decoder::Decoder::new(std::io::Cursor::new(data));
        let pixels = decoder
            .decode()
            .map_err(|e| crate::Error::Camera(format!("JPEG decode failed: {e}")))?;
        let info = decoder
            .info()
            .ok_or_else(|| crate::Error::Camera("JPEG header missing".into()))?;
        let (w, h) = (info.width as u32, info.height as u32);
        match info.pixel_format {
            jpeg_decoder::PixelFormat::L8 => Ok(Grey {
                width: w,
                height: h,
                data: pixels,
            }),
            jpeg_decoder::PixelFormat::RGB24 => {
                let mut data = vec![0u8; (w * h) as usize];
                for (i, rgb) in pixels.as_chunks::<3>().0.iter().enumerate() {
                    if i >= data.len() {
                        break;
                    }
                    data[i] = (0.299 * rgb[0] as f32
                        + 0.587 * rgb[1] as f32
                        + 0.114 * rgb[2] as f32) as u8;
                }
                Ok(Grey {
                    width: w,
                    height: h,
                    data,
                })
            }
            jpeg_decoder::PixelFormat::CMYK32 => {
                let mut data = vec![0u8; (w * h) as usize];
                for (i, cmyk) in pixels.as_chunks::<4>().0.iter().enumerate() {
                    if i >= data.len() {
                        break;
                    }
                    let k = cmyk[3] as f32 / 255.0;
                    data[i] = (255.0 * (1.0 - cmyk[0] as f32 / 255.0) * (1.0 - k)) as u8;
                }
                Ok(Grey {
                    width: w,
                    height: h,
                    data,
                })
            }
            other => Err(crate::Error::Camera(format!(
                "unsupported JPEG pixel format {other:?}"
            ))),
        }
    }

    #[inline]
    pub fn at(&self, x: u32, y: u32) -> u8 {
        if x >= self.width || y >= self.height {
            return 0;
        }
        self.data[(y * self.width + x) as usize]
    }

    /// Mean and fraction of near-saturated pixels over a rectangle. Used by
    /// the IR liveness checks; cheap enough to run on every frame.
    pub fn region_stats(&self, x0: u32, y0: u32, x1: u32, y1: u32) -> (f32, f32) {
        let mut sum = 0u64;
        let mut hot = 0u64;
        let mut n = 0u64;
        for y in y0.min(self.height)..y1.min(self.height) {
            for x in x0.min(self.width)..x1.min(self.width) {
                let v = self.at(x, y);
                sum += v as u64;
                if v > 245 {
                    hot += 1;
                }
                n += 1;
            }
        }
        if n == 0 {
            return (0.0, 0.0);
        }
        (sum as f32 / n as f32, hot as f32 / n as f32)
    }

    pub fn mean(&self) -> f32 {
        if self.data.is_empty() {
            return 0.0;
        }
        self.data.iter().map(|&v| v as u64).sum::<u64>() as f32 / self.data.len() as f32
    }

    /// Variance of the 4-neighbour Laplacian over a region: a standard,
    /// dependency-free blur score. A sharp face crop produces a high value; a
    /// frame captured mid-motion or out of focus produces a low one. Used to
    /// pick the best frames for enrollment, never as an authentication gate.
    pub fn sharpness(&self, x0: u32, y0: u32, x1: u32, y1: u32) -> f32 {
        let x0 = x0.min(self.width);
        let y0 = y0.min(self.height);
        let x1 = x1.min(self.width);
        let y1 = y1.min(self.height);
        if x1 <= x0 + 2 || y1 <= y0 + 2 {
            return 0.0;
        }
        let mut sum = 0.0f64;
        let mut sum_sq = 0.0f64;
        let mut n = 0u64;
        // Every pixel: a coarse stride aliases high-frequency texture (a
        // checkerboard sampled every second pixel can read as perfectly flat),
        // and a face region is only tens of thousands of pixels.
        for y in y0 + 1..y1 - 1 {
            for x in x0 + 1..x1 - 1 {
                let c = self.at(x, y) as f32;
                let lap = 4.0 * c
                    - self.at(x - 1, y) as f32
                    - self.at(x + 1, y) as f32
                    - self.at(x, y - 1) as f32
                    - self.at(x, y + 1) as f32;
                sum += lap as f64;
                sum_sq += (lap as f64) * (lap as f64);
                n += 1;
            }
        }
        if n == 0 {
            return 0.0;
        }
        let mean = sum / n as f64;
        (sum_sq / n as f64 - mean * mean).max(0.0) as f32
    }

    /// Bilinear sample in normalized [0,1] coordinates, clamped at the edge.
    pub fn sample(&self, x: f32, y: f32) -> f32 {
        let w = self.width as f32;
        let h = self.height as f32;
        let px = (x * w - 0.5).clamp(0.0, w - 1.0);
        let py = (y * h - 0.5).clamp(0.0, h - 1.0);
        let (x0, y0) = (px.floor(), py.floor());
        let (x1, y1) = ((x0 + 1.0).min(w - 1.0), (y0 + 1.0).min(h - 1.0));
        let (fx, fy) = (px - x0, py - y0);
        let a = self.at(x0 as u32, y0 as u32) as f32;
        let b = self.at(x1 as u32, y0 as u32) as f32;
        let c = self.at(x0 as u32, y1 as u32) as f32;
        let d = self.at(x1 as u32, y1 as u32) as f32;
        a * (1.0 - fx) * (1.0 - fy) + b * fx * (1.0 - fy) + c * (1.0 - fx) * fy + d * fx * fy
    }

    /// NCHW f32 tensor, three identical channels, values in [0,255].
    ///
    /// Two details matter for the OpenCV Zoo YuNet export:
    ///  * it takes **raw** BGR pixels (the graph normalises internally), so
    ///    feeding [0,1] makes every face invisible;
    ///  * OpenCV **pads** the image to the model's fixed size with zeros on
    ///    the bottom/right, it does not stretch it. Squashing changes the
    ///    apparent face size and breaks the learned box priors.
    ///
    /// Returns the tensor plus the x/y scale that maps detector coordinates
    /// back to this frame. Frames larger than the model input are scaled down
    /// uniformly; smaller frames are simply zero-padded.
    pub fn nchw_padded(&self, width: u32, height: u32) -> (Vec<f32>, f32, f32) {
        let scale = (width as f32 / self.width.max(1) as f32)
            .min(height as f32 / self.height.max(1) as f32)
            .min(1.0);
        let sw = ((self.width as f32 * scale).round() as u32)
            .max(1)
            .min(width);
        let sh = ((self.height as f32 * scale).round() as u32)
            .max(1)
            .min(height);
        let n = (width * height) as usize;
        let mut out = vec![0.0f32; n * 3];
        for y in 0..sh {
            for x in 0..sw {
                let v = self.sample((x as f32 + 0.5) / sw as f32, (y as f32 + 0.5) / sh as f32);
                let i = (y * width + x) as usize;
                out[i] = v;
                out[n + i] = v;
                out[2 * n + i] = v;
            }
        }
        (
            out,
            self.width as f32 / sw as f32,
            self.height as f32 / sh as f32,
        )
    }
}

/// An RGB24 plane. The anti-spoofing model needs colour; nothing else does.
#[derive(Debug, Clone)]
pub struct Rgb {
    pub width: u32,
    pub height: u32,
    /// Three bytes per pixel, row-major, no padding.
    pub data: Vec<u8>,
}

impl Rgb {
    /// Decode a JPEG into RGB24. `faceid probe --image` uses this so a
    /// printed photo can be scored offline, without a camera.
    pub fn from_jpeg(data: &[u8]) -> crate::Result<Rgb> {
        let (width, height, data) = jpeg_rgb(data)?;
        Ok(Rgb {
            width,
            height,
            data,
        })
    }

    #[inline]
    pub fn at(&self, x: u32, y: u32) -> [u8; 3] {
        if x >= self.width || y >= self.height {
            return [0, 0, 0];
        }
        let i = ((y * self.width + x) * 3) as usize;
        match self.data.get(i..i + 3) {
            Some(p) => [p[0], p[1], p[2]],
            None => [0, 0, 0],
        }
    }

    /// Bilinear sample in pixel coordinates, clamped at the edge.
    pub fn sample(&self, x: f32, y: f32) -> [f32; 3] {
        let w = self.width as f32;
        let h = self.height as f32;
        if w <= 0.0 || h <= 0.0 {
            return [0.0; 3];
        }
        let px = x.clamp(0.0, w - 1.0);
        let py = y.clamp(0.0, h - 1.0);
        let (x0, y0) = (px.floor(), py.floor());
        let (x1, y1) = ((x0 + 1.0).min(w - 1.0), (y0 + 1.0).min(h - 1.0));
        let (fx, fy) = (px - x0, py - y0);
        let a = self.at(x0 as u32, y0 as u32);
        let b = self.at(x1 as u32, y0 as u32);
        let c = self.at(x0 as u32, y1 as u32);
        let d = self.at(x1 as u32, y1 as u32);
        let mut out = [0.0f32; 3];
        for ch in 0..3 {
            let (a, b, c, d) = (a[ch] as f32, b[ch] as f32, c[ch] as f32, d[ch] as f32);
            out[ch] = a * (1.0 - fx) * (1.0 - fy)
                + b * fx * (1.0 - fy)
                + c * (1.0 - fx) * fy
                + d * fx * fy;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fourcc_classification() {
        assert!(PixelFormat::from_fourcc(b"GREY").is_ir_native());
        assert!(PixelFormat::from_fourcc(b"Y16 ").is_ir_native());
        assert!(!PixelFormat::from_fourcc(b"MJPG").is_ir_native());
        assert!(!PixelFormat::from_fourcc(b"YUYV").is_ir_native());
        assert_eq!(
            PixelFormat::from_fourcc(b"ZZZZ"),
            PixelFormat::Unknown(*b"ZZZZ")
        );
    }

    #[test]
    fn grey8_preserves_pixels_with_stride() {
        // 3x2, 4-byte rows with a padding byte.
        let f = Frame {
            width: 3,
            height: 2,
            stride: 4,
            format: PixelFormat::Grey8,
            bytes: vec![10, 20, 30, 99, 40, 50, 60, 99],
            y16_bits: 0,
        };
        assert_eq!(f.grey().unwrap().data, vec![10, 20, 30, 40, 50, 60]);
    }

    #[test]
    fn yuyv_takes_luma_only() {
        let f = Frame::new(4, 1, PixelFormat::Yuyv, vec![100, 1, 200, 2, 50, 3, 90, 4]);
        assert_eq!(f.grey().unwrap().data, vec![100, 200, 50, 90]);
    }

    #[test]
    fn region_stats_and_sample() {
        let g = Grey {
            width: 2,
            height: 2,
            data: vec![0, 100, 200, 255],
        };
        let (mean, hot) = g.region_stats(0, 0, 2, 2);
        assert!((mean - 138.75).abs() < 0.01);
        assert!((hot - 0.25).abs() < 0.01);
        assert_eq!(g.at(9, 9), 0); // out of bounds is black, never a panic
        assert!(g.sample(0.0, 0.0) >= 0.0);
        let (tensor, sx, sy) = g.nchw_padded(4, 4);
        assert_eq!(tensor.len(), 48);
        assert_eq!((sx, sy), (1.0, 1.0)); // no upscaling: 2x2 padded into 4x4
        // The bottom/right pad must stay black.
        assert_eq!(tensor[3 * 16 - 1], 0.0);
    }

    #[test]
    fn sharpness_ranks_texture_above_blur() {
        let flat = Grey {
            width: 16,
            height: 16,
            data: vec![128; 256],
        };
        assert_eq!(flat.sharpness(0, 0, 16, 16), 0.0);
        let mut checker = Grey {
            width: 16,
            height: 16,
            data: vec![0; 256],
        };
        for y in 0..16 {
            for x in 0..16 {
                checker.data[y * 16 + x] = if (x + y) % 2 == 0 { 0 } else { 255 };
            }
        }
        assert!(checker.sharpness(0, 0, 16, 16) > 1000.0);
        // A tiny region has no interior to measure.
        assert_eq!(checker.sharpness(0, 0, 2, 2), 0.0);
    }

    #[test]
    fn padded_tensor_downscales_when_frame_is_larger() {
        let g = Grey {
            width: 8,
            height: 4,
            data: vec![100; 32],
        };
        let (tensor, sx, sy) = g.nchw_padded(4, 4);
        assert_eq!(tensor.len(), 48);
        assert_eq!((sx, sy), (2.0, 2.0));
        assert_eq!(tensor[0], 100.0); // raw 0..255, not normalised
        assert_eq!(tensor[3 * 16 - 1], 0.0); // bottom-right pad stays black
    }

    #[test]
    fn rgb_reorders_bgr_and_replicates_grey() {
        let bgr = Frame::new(1, 1, PixelFormat::Bgr24, vec![10, 20, 30]);
        assert_eq!(bgr.rgb().unwrap().at(0, 0), [30, 20, 10]);
        let rgb = Frame::new(1, 1, PixelFormat::Rgb24, vec![10, 20, 30]);
        assert_eq!(rgb.rgb().unwrap().at(0, 0), [10, 20, 30]);
        let grey = Frame::new(2, 1, PixelFormat::Grey8, vec![7, 9]);
        let out = grey.rgb().unwrap();
        assert_eq!(out.at(0, 0), [7, 7, 7]);
        assert_eq!(out.at(1, 0), [9, 9, 9]);
        assert_eq!(
            out.at(9, 9),
            [0, 0, 0],
            "out of bounds is black, never a panic"
        );
    }

    #[test]
    fn yuyv_converts_limited_range_yuv_to_rgb() {
        // Y=82 U=90 V=240 is BT.601 limited-range red.
        let f = Frame::new(2, 1, PixelFormat::Yuyv, vec![82, 90, 82, 240]);
        let rgb = f.rgb().unwrap();
        let [r, g, b] = rgb.at(0, 0);
        assert!(r >= 250 && g <= 4 && b <= 4, "got ({r},{g},{b})");
        assert_eq!(
            rgb.at(0, 0),
            rgb.at(1, 0),
            "both pixels share the chroma pair"
        );
    }

    #[test]
    fn rgb_sampling_interpolates_and_clamps() {
        // 2x1: black then white. The midpoint is grey; edges clamp.
        let r = Rgb {
            width: 2,
            height: 1,
            data: vec![0, 0, 0, 255, 255, 255],
        };
        assert_eq!(r.sample(0.0, 0.0), [0.0, 0.0, 0.0]);
        assert_eq!(r.sample(1.0, 0.0), [255.0, 255.0, 255.0]);
        let mid = r.sample(0.5, 0.0);
        assert!((mid[0] - 127.5).abs() < 1.0, "{mid:?}");
        assert_eq!(r.sample(-5.0, 9.0), [0.0, 0.0, 0.0]);
    }

    #[test]
    fn nv12_decodes_grey_and_colour() {
        // 4x2, stride 4. Red for the left 2x2 block, blue for the right.
        let mut bytes = vec![82u8; 8]; // two Y rows
        bytes.extend_from_slice(&[90, 240, 240, 90]); // U0 V0 U1 V1
        let f = Frame::new(4, 2, PixelFormat::Nv12, bytes);
        assert_eq!(f.stride, 4, "stride is the Y-plane width");
        assert_eq!(f.grey().unwrap().data, vec![82; 8]);
        let rgb = f.rgb().unwrap();
        let [r, g, b] = rgb.at(0, 0);
        assert!(
            r >= 250 && g <= 4 && b <= 4,
            "left block is red, got ({r},{g},{b})"
        );
        let [r, g, b] = rgb.at(3, 1);
        assert!(
            r <= 30 && b >= 250,
            "right block is blue, got ({r},{g},{b})"
        );
    }

    #[test]
    fn nv12_refuses_odd_dimensions_and_short_buffers() {
        let odd = Frame::new(3, 2, PixelFormat::Nv12, vec![0; 9]);
        assert!(odd.grey().is_err());
        assert!(odd.rgb().is_err());
        // Explicit stride 4 with only the Y plane present: the UV plane is
        // truncated and must be refused, not read past the buffer.
        let short = Frame {
            width: 4,
            height: 2,
            stride: 4,
            format: PixelFormat::Nv12,
            bytes: vec![0; 8],
            y16_bits: 0,
        };
        assert!(short.grey().is_err());
        assert!(short.rgb().is_err());
    }

    #[test]
    fn y16_scales_right_aligned_10_and_12_bit_frames() {
        // 10-bit: 1023 and 512. The old high-byte decoder produced 3 and 2.
        let ten = Frame::new(2, 1, PixelFormat::Grey16LE, vec![0xFF, 0x03, 0x00, 0x02]);
        assert_eq!(ten.grey().unwrap().data, vec![255, 128]);
        // 12-bit: 4095 and 2048.
        let twelve = Frame::new(2, 1, PixelFormat::Grey16LE, vec![0xFF, 0x0F, 0x00, 0x08]);
        assert_eq!(twelve.grey().unwrap().data, vec![255, 128]);
        // 16-bit stays the full range.
        let full = Frame::new(2, 1, PixelFormat::Grey16LE, vec![0xFF, 0xFF, 0x00, 0x80]);
        assert_eq!(full.grey().unwrap().data, vec![255, 128]);
    }

    #[test]
    fn y16_depth_is_held_for_the_session() {
        assert_eq!(y16_bits_for(&[0xFF, 0x03], 1, 1, 2), 10);
        assert_eq!(y16_bits_for(&[0xFF, 0x0F], 1, 1, 2), 12);
        assert_eq!(y16_bits_for(&[0xFF, 0xFF], 1, 1, 2), 16);
        // A held 10-bit scale clips a later 12-bit value instead of
        // silently changing the mapping mid-scan.
        let held = Frame {
            width: 1,
            height: 1,
            stride: 2,
            format: PixelFormat::Grey16LE,
            bytes: vec![0xFF, 0x0F],
            y16_bits: 10,
        };
        assert_eq!(held.grey().unwrap().data, vec![255]);
    }
}
