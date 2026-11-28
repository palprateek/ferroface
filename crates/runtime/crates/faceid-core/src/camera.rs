//! V4L2 enumeration, IR discrimination and frame capture.
//!
//! A visible-light webcam is never mistaken for a Windows Hello IR sensor:
//! the classification uses word-bounded device names *and* the set of V4L2
//! pixel formats the device advertises. This mirrors the hardware probes in
//! omarchy#14110, but in Rust and without shelling out to `v4l2-ctl`.

use std::path::{Path, PathBuf};
use std::time::Duration;

use v4l::Device;
use v4l::buffer::Type;
use v4l::format::FourCC;
use v4l::io::mmap::Stream as MmapStream;
use v4l::io::traits::CaptureStream;
use v4l::video::Capture as CaptureDevice;

use crate::config::Config;
use crate::frame::{Frame, PixelFormat};
use crate::{Error, Result};

const SYSFS: &str = "/sys/class/video4linux";
const BY_ID: &str = "/dev/v4l/by-id";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CameraInfo {
    pub path: PathBuf,
    pub name: String,
    pub serial: String,
    pub is_ir: bool,
    pub formats: Vec<PixelFormat>,
    pub preferred: PixelFormat,
}

impl CameraInfo {
    pub fn label(&self) -> String {
        format!(
            "{} [{}] {}",
            self.path.display(),
            self.name,
            if self.is_ir { "IR" } else { "RGB" }
        )
    }
}

fn read_trim(path: &Path) -> String {
    std::fs::read_to_string(path)
        .map(|s| s.trim().to_string())
        .unwrap_or_default()
}

/// Word-bounded IR markers. Substring matches are unsafe: "Infrared" is fine,
/// but a device called "Cirrus" or "FirstCamera" is not an IR sensor.
fn name_says_ir(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|word| matches!(word, "ir" | "infrared" | "depth"))
        || lower.contains("windows hello")
}

/// A device is IR only when it advertises a greyscale/depth format *and* does
/// not advertise a consumer RGB format alongside it. Cameras that do both
/// (e.g. an RGB/IR combo) are treated as RGB unless the name says otherwise.
fn formats_say_ir(formats: &[PixelFormat], name: &str) -> bool {
    let grey = formats.iter().any(|f| f.is_ir_native());
    let rgb = formats.iter().any(|f| {
        matches!(
            f,
            PixelFormat::Rgb24 | PixelFormat::Bgr24 | PixelFormat::Nv12
        )
    });
    grey && (!rgb || name_says_ir(name))
}

/// Resolve `/dev/videoN` to its stable `/dev/v4l/by-id/...` symlink when one
/// exists. A bare `/dev/videoN` is renumbered across reboots and silently
/// breaks configs (see omarchy#8336 for the same bug in Howdy setups).
fn stable_path(node: &Path) -> PathBuf {
    let target = std::fs::canonicalize(node).unwrap_or_else(|_| node.to_path_buf());
    if let Ok(entries) = std::fs::read_dir(BY_ID) {
        for entry in entries.flatten() {
            if std::fs::canonicalize(entry.path()).ok().as_ref() == Some(&target) {
                return entry.path();
            }
        }
    }
    node.to_path_buf()
}

/// A V4L2 node as seen in sysfs, before anything is opened. Opening a camera
/// can light its privacy LED and wake the sensor, so the scan path decides
/// *which* node to probe from names first.
struct Node {
    devpath: PathBuf,
    name: String,
    serial: String,
}

fn nodes() -> Result<Vec<Node>> {
    let entries = match std::fs::read_dir(SYSFS) {
        Err(e) if cfg!(feature = "omaface-compat") && e.kind() == std::io::ErrorKind::NotFound => {
            return Ok(Vec::new());
        }
        other => other,
    };
    let mut paths: Vec<PathBuf> = entries
        .map_err(|e| Error::Camera(format!("{SYSFS}: {e}")))?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("video"))
        })
        .collect();
    paths.sort();
    Ok(paths
        .into_iter()
        .map(|sysnode| {
            let devpath = PathBuf::from("/dev").join(sysnode.file_name().unwrap_or_default());
            Node {
                devpath,
                name: read_trim(&sysnode.join("name")),
                serial: read_trim(&sysnode.join("device/serial")),
            }
        })
        .collect())
}

/// Open exactly one node and classify it. `None` means "not a camera for us".
fn probe(node: &Node) -> Option<CameraInfo> {
    let device = Device::with_path(&node.devpath).ok()?;
    let caps = device.query_caps().ok()?;
    if !caps
        .capabilities
        .contains(v4l::capability::Flags::VIDEO_CAPTURE)
    {
        return None;
    }
    let formats: Vec<PixelFormat> = device
        .enum_formats()
        .unwrap_or_default()
        .iter()
        .map(|d| PixelFormat::from_fourcc(&d.fourcc.repr))
        .collect();
    if formats.is_empty() {
        return None;
    }
    let is_ir = name_says_ir(&node.name) || formats_say_ir(&formats, &node.name);
    let preferred = choose_format(&formats, is_ir);
    Some(CameraInfo {
        path: stable_path(&node.devpath),
        name: node.name.clone(),
        serial: node.serial.clone(),
        is_ir,
        formats,
        preferred,
    })
}

pub fn enumerate() -> Result<Vec<CameraInfo>> {
    Ok(nodes()?.iter().filter_map(probe).collect())
}

/// IR-looking names are probed before the rest, so a laptop with both sensors
/// never opens (and flashes the LED of) its colour camera for a lock-screen
/// scan. Probed nodes are still classified from their actual formats.
fn sort_for_probe(nodes: &mut [Node]) {
    nodes.sort_by(|a, b| {
        (!name_says_ir(&a.name), &a.devpath).cmp(&(!name_says_ir(&b.name), &b.devpath))
    });
}

fn choose_format(formats: &[PixelFormat], is_ir: bool) -> PixelFormat {
    let order: &[PixelFormat] = if is_ir {
        &[
            PixelFormat::Grey8,
            PixelFormat::Grey16LE,
            PixelFormat::Yuyv,
            PixelFormat::Mjpeg,
            PixelFormat::Nv12,
        ]
    } else {
        // NV12 comes after the formats that were already working, so adding
        // Asahi/libcamera support never displaces an existing webcam.
        &[
            PixelFormat::Yuyv,
            PixelFormat::Mjpeg,
            PixelFormat::Nv12,
            PixelFormat::Grey8,
            PixelFormat::Rgb24,
            PixelFormat::Bgr24,
        ]
    };
    for want in order {
        if let Some(f) = formats
            .iter()
            .find(|f| std::mem::discriminant(*f) == std::mem::discriminant(want))
        {
            return *f;
        }
    }
    formats[0]
}

impl From<PixelFormat> for FourCC {
    fn from(value: PixelFormat) -> Self {
        let cc: &[u8; 4] = match value {
            PixelFormat::Grey8 => b"GREY",
            PixelFormat::Grey16LE => b"Y16 ",
            PixelFormat::Yuyv => b"YUYV",
            PixelFormat::Nv12 => b"NV12",
            PixelFormat::Mjpeg => b"MJPG",
            PixelFormat::Rgb24 => b"RGB3",
            PixelFormat::Bgr24 => b"BGR3",
            PixelFormat::Unknown(cc) => return FourCC::new(&cc),
        };
        FourCC::new(cc)
    }
}

/// Pick a camera according to config. IR always wins; a visible-light camera
/// is selected only when `rgb_fallback=on`.
pub fn pick(cfg: &Config) -> Result<CameraInfo> {
    // Under the test-only feature, a JPEG stands in for a webcam so the whole
    // pipeline (and the real PAM helper) can be exercised without hardware.
    if let Some(path) = crate::test_frame() {
        return Ok(CameraInfo {
            path,
            name: "FaceID test frame".into(),
            serial: String::new(),
            is_ir: false,
            formats: vec![PixelFormat::Rgb24],
            preferred: PixelFormat::Rgb24,
        });
    }
    let mut all = nodes()?;
    if cfg.device != "auto" {
        let wanted = Path::new(&cfg.device);
        // A device name can match more than one node (a UVC camera exposes a
        // capture node and a metadata node under the same name). Try every
        // match before calling the configured camera unusable.
        let mut matches = all
            .into_iter()
            .filter(|n| n.devpath == wanted || n.name == cfg.device)
            .collect::<Vec<_>>();
        if matches.is_empty() {
            return Err(Error::Camera(format!(
                "configured camera {} not found",
                cfg.device
            )));
        }
        matches.sort_by(|a, b| a.devpath.cmp(&b.devpath));
        return matches.iter().find_map(probe).ok_or_else(|| {
            Error::Camera(format!(
                "configured camera {} is not a usable capture device",
                cfg.device
            ))
        });
    }
    sort_for_probe(&mut all);
    let mut fallback = None;
    for node in &all {
        let Some(info) = probe(node) else { continue };
        if info.is_ir {
            return Ok(info);
        }
        if fallback.is_none() {
            fallback = Some(info);
        }
    }
    if cfg.rgb_fallback {
        fallback.ok_or_else(|| Error::Camera("no camera found".into()))
    } else {
        Err(Error::Camera(
            "no IR camera found and RGB fallback is off".into(),
        ))
    }
}

/// Product camera capabilities. Keep the driver's FourCCs in advertised order.
pub struct ProductNode {
    pub path: PathBuf,
    pub card: String,
    pub formats: Vec<[u8; 4]>,
}

impl ProductNode {
    fn format(&self, allow_colour: bool) -> Option<(PixelFormat, bool, u8)> {
        let (product, stream) = self.card.rsplit_once(':').unwrap_or(("", &self.card));
        let stream_ir = product_ir_word(stream);
        let product_ir = product_ir_word(product);
        let grey = self.formats.contains(b"GREY");
        let y16 = self.formats.contains(b"Y16 ");
        let yuyv = self.formats.contains(b"YUYV");
        let ir = grey || y16 || (yuyv && (stream_ir || product_ir));
        let format = if grey {
            PixelFormat::Grey8
        } else if y16 {
            PixelFormat::Grey16LE
        } else if yuyv && (ir || allow_colour) {
            PixelFormat::Yuyv
        } else if allow_colour && self.formats.contains(b"MJPG") {
            PixelFormat::Mjpeg
        } else if allow_colour && self.formats.contains(b"NV12") {
            PixelFormat::Nv12
        } else {
            return None;
        };
        let score = 4 * u8::from(grey || y16) + 2 * u8::from(stream_ir) + u8::from(product_ir);
        Some((format, ir, score))
    }

    pub fn is_ir_candidate(&self) -> bool {
        self.format(false).is_some()
    }
}

fn product_ir_word(name: &str) -> bool {
    name.split(|c: char| !c.is_ascii_alphanumeric())
        .any(|word| {
            word.eq_ignore_ascii_case("ir")
                || word.eq_ignore_ascii_case("infrared")
                || word
                    .get(..5)
                    .is_some_and(|prefix| prefix.eq_ignore_ascii_case("ircam"))
        })
}

pub struct ProductCamera {
    pub info: CameraInfo,
    pub size: (u32, u32),
    pub fourcc: [u8; 4],
}

impl ProductCamera {
    pub fn scan_compatible(&self, cfg: &Config) -> bool {
        self.info.is_ir == self.info.preferred.is_ir_native()
            && (self.info.is_ir || cfg.rgb_fallback)
    }
}

fn product_node(path: &Path) -> Option<ProductNode> {
    use v4l::capability::Flags;
    use v4l::v4l_sys::v4l2_capability;

    // Device::with_path uses CString internally; a malformed configured path
    // is an unusable camera, not a panic.
    if path.as_os_str().as_encoded_bytes().contains(&0) {
        return None;
    }
    let device = Device::with_path(path).ok()?;
    let mut caps = v4l2_capability {
        driver: [0; 16],
        card: [0; 32],
        bus_info: [0; 32],
        version: 0,
        capabilities: 0,
        device_caps: 0,
        reserved: [0; 3],
    };
    // SAFETY: QUERYCAP writes into a live, ABI-matched v4l2_capability and
    // `device` keeps the handle open. v4l's safe wrapper drops the legacy
    // capabilities field, which we need if DEVICE_CAPS is not set.
    unsafe {
        v4l::v4l2::ioctl(
            device.handle().fd(),
            v4l::v4l2::vidioc::VIDIOC_QUERYCAP,
            (&mut caps as *mut v4l2_capability).cast(),
        )
    }
    .ok()?;
    let flags = Flags::from(caps.capabilities);
    let effective = if flags.contains(Flags::DEVICE_CAPS) {
        Flags::from(caps.device_caps)
    } else {
        flags
    };
    if !effective.contains(Flags::VIDEO_CAPTURE | Flags::STREAMING) {
        return None;
    }
    let card = caps.card.split(|&b| b == 0).next().unwrap_or_default();
    Some(ProductNode {
        path: path.to_owned(),
        card: String::from_utf8_lossy(card).into_owned(),
        formats: device
            .enum_formats()
            .unwrap_or_default()
            .into_iter()
            .map(|desc| desc.fourcc.repr)
            .collect(),
    })
}

fn product_size(sizes: impl IntoIterator<Item = v4l::framesize::FrameSizeEnum>) -> (u32, u32) {
    use v4l::framesize::FrameSizeEnum::{Discrete, Stepwise};
    let (mut size, mut best) = ((640, 480), u32::MAX);
    for entry in sizes {
        match entry {
            Discrete(d) if d.width >= 240 && d.width.abs_diff(640) < best => {
                best = d.width.abs_diff(640);
                size = (d.width, d.height);
            }
            Stepwise(s) => {
                return (
                    640u32.max(s.min_width).min(s.max_width),
                    480u32.max(s.min_height).min(s.max_height),
                );
            }
            Discrete(_) => {}
        }
    }
    size
}

fn product_select(nodes: &[ProductNode], allow_colour: bool) -> Option<&ProductNode> {
    let mut best = None;
    for node in nodes {
        if let Some((_, _, score)) = node.format(false)
            && best.is_none_or(|(_, current)| score > current)
        {
            best = Some((node, score));
        }
    }
    if let Some((node, _)) = best {
        return Some(node);
    }
    if !allow_colour {
        return None;
    }
    let mut nv12 = None;
    for node in nodes {
        match node.format(true) {
            Some((PixelFormat::Nv12, _, _)) => {
                nv12.get_or_insert(node);
            }
            Some(_) => return Some(node),
            None => {}
        }
    }
    nv12
}

/// Inspect the product's `/dev/video0..63` list without starting capture or
/// changing controls. An explicit configured path can be outside that list.
pub fn product_cameras(cfg: &Config, list: bool) -> (Vec<ProductNode>, Option<ProductCamera>) {
    let nodes = if list || cfg.device == "auto" {
        (0..64)
            .filter_map(|i| product_node(Path::new(&format!("/dev/video{i}"))))
            .collect()
    } else {
        Vec::new()
    };
    let listed = nodes
        .iter()
        .find(|n| n.path.as_os_str() == cfg.device.as_str());
    let forced = if cfg.device != "auto" && listed.is_none() {
        product_node(Path::new(&cfg.device))
    } else {
        None
    };
    let node = if cfg.device == "auto" {
        product_select(&nodes, cfg.rgb_fallback)
    } else {
        listed.or(forced.as_ref())
    };
    let chosen = node.and_then(|node| {
        let (preferred, is_ir, _) = node.format(cfg.device != "auto" || cfg.rgb_fallback)?;
        let sizes = Device::with_path(&node.path)
            .ok()
            .and_then(|device| device.enum_framesizes(preferred.into()).ok())
            .unwrap_or_default();
        Some(ProductCamera {
            info: CameraInfo {
                path: node.path.clone(),
                name: node.card.clone(),
                serial: String::new(),
                is_ir,
                formats: node.formats.iter().map(PixelFormat::from_fourcc).collect(),
                preferred,
            },
            size: product_size(sizes.into_iter().map(|entry| entry.size)),
            fourcc: FourCC::from(preferred).repr,
        })
    });
    (nodes, chosen)
}

#[cfg(feature = "test-hooks")]
struct FakeFrame {
    a: Vec<u8>,
    b: Vec<u8>,
    count: u64,
}

/// Try to take the scan lock without streaming a frame. `faceid doctor` uses
/// this so "another process is scanning" is reported as `busy`, not as a
/// broken camera.
pub fn lock_probe(info: &CameraInfo) -> Result<()> {
    if crate::test_frame().is_some() {
        return Ok(());
    }
    let fd = crate::v4l2::open_node(&info.path)?;
    crate::v4l2::lock_node(fd.0, &info.path)
}

/// Read a short burst and decide whether the lens is covered. A frame that
/// cannot be decoded is `None` ("no verdict") so a transient decoder issue
/// does not turn into a shutter decision. The caller checks
/// `preflight_frames > 0`; five is the default.
pub fn probe_covered(capture: &mut Capture, frames: u32) -> Result<Option<bool>> {
    let mut probe = crate::dark::CoverProbe::with_frames(frames);
    while !probe.settled() {
        let frame = capture.next_frame()?;
        let Ok(grey) = frame.grey() else {
            return Ok(None);
        };
        probe.observe(crate::dark::grid_mean(&grey));
    }
    Ok(Some(probe.covered()))
}

enum Source {
    Device {
        _device: Device,
        stream: MmapStream<'static>,
    },
    #[cfg(feature = "test-hooks")]
    Fake(FakeFrame),
}

pub struct Capture {
    source: Source,
    width: u32,
    height: u32,
    stride: u32,
    format: PixelFormat,
    /// Largest Y16 scale seen this session (smallest bit depth). Zero until
    /// the first 16-bit frame is inspected.
    y16_bits: u8,
}

impl Capture {
    pub fn open(info: &CameraInfo) -> Result<Self> {
        Self::open_inner(info, (640, 480), false)
    }

    /// Negotiate the listed format exactly. No emitter or metering writes.
    pub fn open_product(camera: &ProductCamera) -> Result<Self> {
        Self::open_inner(&camera.info, camera.size, true)
    }

    fn open_inner(info: &CameraInfo, size: (u32, u32), product: bool) -> Result<Self> {
        if let Some(path) = crate::test_frame() {
            #[cfg(feature = "test-hooks")]
            {
                use crate::frame::Rgb;
                let bytes =
                    std::fs::read(&path).map_err(|e| Error::Camera(format!("test frame: {e}")))?;
                // Keep colour: the RGB anti-spoofing model is part of the
                // real decision path, so the fake camera must exercise it.
                let rgb = Rgb::from_jpeg(&bytes)?;
                let a = rgb.data;
                // Two slightly different frames give the temporal liveness
                // check something to measure, like a live sensor does.
                let b = a.iter().map(|v| v.saturating_add(8)).collect();
                return Ok(Self {
                    source: Source::Fake(FakeFrame { a, b, count: 0 }),
                    width: rgb.width,
                    height: rgb.height,
                    stride: rgb.width * 3,
                    format: PixelFormat::Rgb24,
                    y16_bits: 0,
                });
            }
            #[cfg(not(feature = "test-hooks"))]
            let _ = path;
        }
        let io_error = |e: std::io::Error, step: &str| {
            let message = format!("{}: {step}{e}", info.path.display());
            if product && e.raw_os_error() == Some(libc::EBUSY) {
                Error::Busy(message)
            } else {
                Error::Camera(message)
            }
        };
        let device = Device::with_path(&info.path).map_err(|e| io_error(e, ""))?;
        // Before the format is negotiated: a second scan of the same node
        // would otherwise fight this one for buffers and exposure, and both
        // would fail in confusing ways.
        crate::v4l2::lock_node(device.handle().fd(), &info.path)?;
        let wanted = FourCC::from(info.preferred);
        let mut fmt = v4l::Format::new(size.0, size.1, wanted);
        fmt = device
            .set_format(&fmt)
            .map_err(|e| io_error(e, "cannot set format: "))?;
        if product && fmt.fourcc != wanted {
            return Err(Error::Camera(format!(
                "{}: driver substituted the requested format",
                info.path.display()
            )));
        }
        // The driver may choose a different fourcc; trust what it reports,
        // but never let it silently switch between IR and visible light.
        // Templates are separated by camera kind, so a silent switch would
        // either compare against the wrong set or treat RGB frames as IR.
        let actual = PixelFormat::from_fourcc(&fmt.fourcc.repr);
        if !matches!(actual, PixelFormat::Unknown(_))
            && actual.is_ir_native() != info.preferred.is_ir_native()
        {
            return Err(Error::Camera(format!(
                "{}: driver switched {:?} -> {:?} (IR/RGB mismatch), refusing to guess",
                info.path.display(),
                info.preferred,
                actual
            )));
        }
        let format = if matches!(actual, PixelFormat::Unknown(_)) {
            info.preferred
        } else {
            actual
        };
        // NV12 stores chroma in 2x2 blocks; an odd edge cannot be decoded.
        if format == PixelFormat::Nv12
            && (!fmt.width.is_multiple_of(2) || !fmt.height.is_multiple_of(2))
        {
            return Err(Error::Camera(format!(
                "{}: NV12 needs even dimensions, got {}x{}",
                info.path.display(),
                fmt.width,
                fmt.height
            )));
        }
        let stream = MmapStream::with_buffers(&device, Type::VideoCapture, 4)
            .map_err(|e| io_error(e, "mmap stream: "))?;
        Ok(Self {
            source: Source::Device {
                _device: device,
                stream,
            },
            width: fmt.width,
            height: fmt.height,
            stride: if product
                && fmt.stride == 0
                && matches!(format, PixelFormat::Yuyv | PixelFormat::Grey16LE)
            {
                fmt.width.saturating_mul(2)
            } else {
                fmt.stride
            },
            format,
            y16_bits: 0,
        })
    }

    pub fn is_ir(&self) -> bool {
        self.format.is_ir_native()
    }

    /// The negotiated frame size. Metering and the scaled `min_face_width`
    /// both need it, and only the capture knows what the driver chose.
    pub fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    pub fn product_roi(&self) -> Option<crate::meter::ProductRoi> {
        match &self.source {
            Source::Device { _device, .. } => crate::meter::ProductRoi::open(_device.handle()),
            #[cfg(feature = "test-hooks")]
            Source::Fake(_) => None,
        }
    }

    /// The format the driver actually negotiated, which can differ from the
    /// one that was requested.
    pub fn format(&self) -> PixelFormat {
        self.format
    }

    /// Significant bits inferred for a Y16 stream, 0 for other formats.
    pub fn y16_bits(&self) -> u8 {
        self.y16_bits
    }

    pub fn next_frame(&mut self) -> Result<Frame> {
        self.read_frame(None)
    }

    /// Read with a bounded wait for the read-only emitter diagnostic. Stop
    /// after an error: the donor mmap stream cannot retry a failed dequeue
    /// without trying to queue the same buffer again.
    pub fn next_product_frame(&mut self, timeout: Duration) -> Result<Frame> {
        self.read_frame(Some(timeout.min(Duration::from_millis(2500))))
    }

    fn read_frame(&mut self, product_timeout: Option<Duration>) -> Result<Frame> {
        let bytes = match &mut self.source {
            Source::Device { stream, .. } => {
                if let Some(timeout) = product_timeout {
                    stream.set_timeout(timeout);
                }
                let (buf, meta) = stream.next().map_err(|e| {
                    if product_timeout.is_some() && e.raw_os_error() == Some(libc::EBUSY) {
                        Error::Busy(format!("frame capture: {e}"))
                    } else if product_timeout.is_some() && e.kind() == std::io::ErrorKind::TimedOut
                    {
                        Error::Io(std::io::Error::new(e.kind(), format!("frame capture: {e}")))
                    } else {
                        Error::Camera(format!("frame capture: {e}"))
                    }
                })?;
                if product_timeout.is_some()
                    && (meta.bytesused as usize > buf.len()
                        || meta.flags.contains(v4l::buffer::Flags::ERROR)
                        || !product_frame_is_complete(
                            self.format,
                            self.width,
                            self.height,
                            self.stride,
                            meta.bytesused,
                        ))
                {
                    // Empty bytes is an unusable diagnostic frame, but the
                    // stream dequeue succeeded so the next read can retry.
                    return Ok(Frame::new(0, 0, self.format, Vec::new()));
                }
                let used = (meta.bytesused as usize).min(buf.len());
                if used > 0 {
                    buf[..used].to_vec()
                } else {
                    buf.to_vec()
                }
            }
            #[cfg(feature = "test-hooks")]
            Source::Fake(fake) => {
                fake.count += 1;
                if fake.count % 2 == 0 {
                    fake.b.clone()
                } else {
                    fake.a.clone()
                }
            }
        };
        let stride = if self.stride > 0 {
            self.stride
        } else {
            self.width
        };
        if self.format == PixelFormat::Grey16LE {
            let inferred = crate::frame::y16_bits_for(
                &bytes,
                self.width as usize,
                self.height as usize,
                stride as usize,
            );
            self.y16_bits = if self.y16_bits == 0 {
                inferred
            } else {
                self.y16_bits.min(inferred)
            };
        }
        Ok(Frame {
            width: self.width,
            height: self.height,
            stride,
            format: self.format,
            bytes,
            y16_bits: self.y16_bits,
        })
    }
}

fn product_frame_is_complete(
    format: PixelFormat,
    width: u32,
    height: u32,
    stride: u32,
    bytes: u32,
) -> bool {
    if format == PixelFormat::Mjpeg {
        return bytes > 0;
    }
    let (width, height) = (u64::from(width), u64::from(height));
    let (row, rows) = match format {
        PixelFormat::Grey8 => (width, height),
        PixelFormat::Grey16LE | PixelFormat::Yuyv => (2 * width, height),
        PixelFormat::Nv12 => (width, height + height / 2),
        _ => return false,
    };
    let stride = if stride == 0 { row } else { u64::from(stride) };
    row != 0
        && rows != 0
        && stride >= row
        && (rows - 1).saturating_mul(stride).saturating_add(row) <= u64::from(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ir_names_are_word_bounded() {
        assert!(name_says_ir("Integrated IR Camera"));
        assert!(name_says_ir("Windows Hello Infrared"));
        assert!(!name_says_ir("Cirrus Logic Webcam"));
        assert!(!name_says_ir("FirstCamera HD"));
    }

    #[test]
    fn format_classification_needs_greyscale() {
        assert!(formats_say_ir(&[PixelFormat::Grey8], "IR Camera"));
        assert!(formats_say_ir(
            &[PixelFormat::Grey8, PixelFormat::Mjpeg],
            "Generic"
        ));
        assert!(!formats_say_ir(
            &[PixelFormat::Yuyv, PixelFormat::Mjpeg],
            "Generic"
        ));
        assert!(!formats_say_ir(
            &[PixelFormat::Grey8, PixelFormat::Rgb24],
            "Generic"
        ));
        assert!(formats_say_ir(
            &[PixelFormat::Grey8, PixelFormat::Rgb24],
            "IR Camera"
        ));
    }

    #[test]
    fn ir_named_nodes_are_probed_first() {
        let node = |name: &str, dev: &str| Node {
            devpath: PathBuf::from(dev),
            name: name.into(),
            serial: String::new(),
        };
        let mut all = vec![
            node("Integrated RGB Camera", "/dev/video0"),
            node("Integrated IR Camera", "/dev/video2"),
            node("Generic Webcam", "/dev/video4"),
        ];
        sort_for_probe(&mut all);
        assert_eq!(all[0].devpath, Path::new("/dev/video2"));
        assert_eq!(all[1].devpath, Path::new("/dev/video0"));
        assert_eq!(all[2].devpath, Path::new("/dev/video4"));
    }

    #[test]
    fn ir_prefers_greyscale_over_mjpeg() {
        let formats = vec![PixelFormat::Mjpeg, PixelFormat::Grey8, PixelFormat::Yuyv];
        assert_eq!(choose_format(&formats, true), PixelFormat::Grey8);
        assert_eq!(choose_format(&formats, false), PixelFormat::Yuyv);
    }

    #[test]
    fn product_camera_ranks_greyscale_then_ir_stream_then_product() {
        let node = |i, card: &str, formats: &[[u8; 4]]| ProductNode {
            path: PathBuf::from(format!("/dev/video{i}")),
            card: card.to_owned(),
            formats: formats.to_vec(),
        };
        let nodes = [
            node(0, "Ordinary: RGB", &[*b"NV12"]),
            node(1, "Ordinary: Cirrus Webcam", &[*b"YUYV", *b"MJPG"]),
            node(2, "IR Product: Colour", &[*b"YUYV"]),
            node(3, "Ordinary: IRCamera3", &[*b"YUYV"]),
            node(4, "Ordinary: Grey", &[*b"NV12", *b"GREY"]),
            node(5, "Ordinary: Grey", &[*b"Y16 "]),
        ];
        assert_eq!(
            product_select(&nodes, false).map(|n| &n.path),
            Some(&nodes[4].path)
        );
        assert_eq!(
            product_select(&nodes[..4], true).map(|n| &n.path),
            Some(&nodes[3].path)
        );
        assert_eq!(
            product_select(&nodes[..2], true).map(|n| &n.path),
            Some(&nodes[1].path)
        );
        assert!(product_select(&nodes[..2], false).is_none());
        assert_eq!(nodes[0].format(true), Some((PixelFormat::Nv12, false, 0)));
        assert!(!node(6, "IR Product: IR Stream", &[*b"MJPG"]).is_ir_candidate());
        assert!(node(7, "Ordinary", &[*b"Y800"]).format(true).is_none());
    }

    #[test]
    fn product_size_keeps_discrete_ties_and_prefers_clamped_stepwise() {
        use v4l::framesize::{Discrete, FrameSizeEnum, Stepwise};
        let discrete = |width, height| FrameSizeEnum::Discrete(Discrete { width, height });
        assert_eq!(product_size([]), (640, 480));
        assert_eq!(
            product_size([discrete(200, 100), discrete(600, 400), discrete(680, 500)]),
            (600, 400)
        );
        let stepwise = FrameSizeEnum::Stepwise(Stepwise {
            min_width: 800,
            max_width: 1200,
            step_width: 160,
            min_height: 200,
            max_height: 420,
            step_height: 160,
        });
        assert_eq!(product_size([discrete(640, 480), stepwise]), (800, 420));
    }

    #[test]
    fn product_diagnostic_skips_incomplete_frames() {
        assert!(product_frame_is_complete(PixelFormat::Yuyv, 4, 2, 0, 16));
        assert!(!product_frame_is_complete(PixelFormat::Yuyv, 4, 2, 0, 15));
        assert!(product_frame_is_complete(PixelFormat::Nv12, 4, 2, 8, 20));
        assert!(!product_frame_is_complete(PixelFormat::Nv12, 4, 2, 8, 19));
        assert!(!product_frame_is_complete(PixelFormat::Grey8, 4, 2, 3, 8));
    }
}
