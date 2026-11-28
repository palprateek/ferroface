//! IR emitter diagnostics and a guarded way to switch one on.
//!
//! Laptop IR cameras need their illuminator enabled before they can see
//! anything in a dark room. Some expose it as a V4L2 control; many expose
//! nothing at all and need a UVC extension-unit write (what
//! `linux-enable-ir-emitter` does). FaceID will:
//!
//!   * list every V4L2 control on every camera and point out the ones whose
//!     names look like an illuminator, and
//!   * with an explicit `--yes`, set only a recognised emitter control to its
//!     maximum value.
//!
//! It never writes a UVC extension unit, never writes an unrecognised control,
//! and never touches an RGB camera. A wrong blind write can hang or brick the
//! sensor; those are left to the dedicated tool that knows the device.

use std::path::{Path, PathBuf};

use crate::camera::CameraInfo;
use crate::v4l2;
use crate::{Error, Result};

const V4L2_CTRL_FLAG_NEXT_CTRL: u32 = 0x0010;
const V4L2_CTRL_FLAG_DISABLED: u32 = 0x0001;
const V4L2_CTRL_FLAG_READ_ONLY: u32 = 0x0004;
const V4L2_CTRL_FLAG_INACTIVE: u32 = 0x0008;

const VIDIOC_QUERYCTRL: libc::c_ulong = v4l2::iowr(36, std::mem::size_of::<QueryCtrl>());
const VIDIOC_G_CTRL: libc::c_ulong = v4l2::iowr(27, std::mem::size_of::<ControlValue>());
const VIDIOC_S_CTRL: libc::c_ulong = v4l2::iowr(28, std::mem::size_of::<ControlValue>());

#[repr(C)]
#[derive(Clone, Copy)]
struct QueryCtrl {
    id: u32,
    typ: u32,
    name: [u8; 32],
    minimum: i32,
    maximum: i32,
    step: i32,
    default_value: i32,
    flags: u32,
    reserved: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ControlValue {
    id: u32,
    value: i32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Control {
    pub id: u32,
    pub name: String,
    pub min: i32,
    pub max: i32,
    pub step: i32,
    pub flags: u32,
    pub value: Option<i32>,
}

impl Control {
    pub fn read_only(&self) -> bool {
        self.flags & V4L2_CTRL_FLAG_READ_ONLY != 0
    }
    pub fn inactive(&self) -> bool {
        self.flags & (V4L2_CTRL_FLAG_INACTIVE | V4L2_CTRL_FLAG_DISABLED) != 0
    }
}

#[derive(Debug, Clone)]
pub struct DeviceControls {
    pub path: PathBuf,
    pub name: String,
    pub is_ir: bool,
    pub controls: Vec<Control>,
}

/// Names that identify an illuminator rather than an IR-cut filter, an
/// exposure or some other "infrared" control. Kept word/pattern bounded.
pub fn is_emitter_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    [
        "ir emitter",
        "ir-emitter",
        "infrared emitter",
        "ir illuminator",
        "infrared illuminator",
        "illuminator",
        "illumination",
        "ir light",
        "ir lamp",
        "emitter",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
}

impl DeviceControls {
    pub fn emitters(&self) -> Vec<&Control> {
        self.controls
            .iter()
            .filter(|c| is_emitter_name(&c.name))
            .collect()
    }
}

fn query(fd: i32, id: u32) -> Option<QueryCtrl> {
    let mut q = QueryCtrl {
        id,
        typ: 0,
        name: [0; 32],
        minimum: 0,
        maximum: 0,
        step: 0,
        default_value: 0,
        flags: 0,
        reserved: [0; 2],
    };
    let rc = unsafe { libc::ioctl(fd, VIDIOC_QUERYCTRL, &mut q) };
    if rc == 0 { Some(q) } else { None }
}

fn value(fd: i32, id: u32) -> Option<i32> {
    let mut v = ControlValue { id, value: 0 };
    let rc = unsafe { libc::ioctl(fd, VIDIOC_G_CTRL, &mut v) };
    if rc == 0 { Some(v.value) } else { None }
}

/// Every standard V4L2 control class. Some older/compat kernels return EINVAL
/// for `V4L2_CTRL_FLAG_NEXT_CTRL`, so enumeration falls back to these ranges.
const CLASSES: &[(u32, u32)] = &[
    (0x0098_0900, 0x0098_0a00), // user
    (0x009a_0900, 0x009a_0a00), // camera
    (0x009b_0000, 0x009b_0100), // flash
    (0x009c_0000, 0x009c_0100), // JPEG
    (0x009d_0000, 0x009d_0100), // image source
    (0x009e_0000, 0x009e_0100), // image processing
    (0x009f_0000, 0x009f_0100), // digital video
    (0x0800_0000, 0x0800_0100), // private (vendor) controls
];

fn control(fd: i32, q: QueryCtrl) -> Control {
    Control {
        id: q.id,
        name: String::from_utf8_lossy(&q.name)
            .trim_end_matches('\0')
            .trim()
            .to_string(),
        min: q.minimum,
        max: q.maximum,
        step: q.step,
        flags: q.flags,
        value: value(fd, q.id),
    }
}

/// Enumerate all controls. Prefers the modern `V4L2_CTRL_FLAG_NEXT_CTRL` walk
/// so a private/extended control introduced by a driver is still visible; if
/// the kernel rejects it, walks the standard classes directly.
pub fn inspect(info: &CameraInfo) -> Result<DeviceControls> {
    let fd = v4l2::open_node(&info.path)?;
    let mut controls = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    let mut id = V4L2_CTRL_FLAG_NEXT_CTRL;
    // The extended query is required, not just nicer: a `VIDIOC_QUERYCTRL`
    // walk stops at the first array control (the UVC ROI rectangle), which
    // would hide every control after it — including the emitter.
    for _ in 0..4096 {
        let Some(q) = v4l2::query_ext(fd.0, id) else {
            break;
        };
        if seen.insert(q.id) {
            controls.push(Control {
                id: q.id,
                name: q.name(),
                min: q.minimum as i32,
                max: q.maximum as i32,
                step: q.step as i32,
                flags: q.flags,
                value: value(fd.0, q.id),
            });
        }
        if q.id == 0 || q.id == u32::MAX {
            break;
        }
        id = q.id | V4L2_CTRL_FLAG_NEXT_CTRL;
    }
    if controls.is_empty() {
        for &(base, end) in CLASSES {
            for id in base..end {
                if let Some(q) = query(fd.0, id) {
                    // A menu returns the parent id for every item; dedupe.
                    if seen.insert(q.id) {
                        controls.push(control(fd.0, q));
                    }
                }
            }
        }
    }
    Ok(DeviceControls {
        path: info.path.clone(),
        name: info.name.clone(),
        is_ir: info.is_ir,
        controls,
    })
}

/// The advice after an IR camera exposes no V4L2 emitter control. Kept pure
/// so the wording is testable without a UVC device.
pub fn no_control_hint(uvc: bool, tool: bool) -> String {
    if !uvc {
        return "no emitter control and the driver is not uvcvideo; check the hardware switch"
            .into();
    }
    if tool {
        "no V4L2 emitter control; this UVC camera may hide it behind an extension unit: \
         run `sudo linux-enable-ir-emitter` (FaceID never writes an XU)"
            .into()
    } else {
        "no V4L2 emitter control; install `linux-enable-ir-emitter` (AUR) and run it for this \
         UVC camera (FaceID never writes an XU)"
            .into()
    }
}

/// True when the kernel driver for this node is `uvcvideo`. Those cameras can
/// still have an emitter behind a UVC extension unit, which is not a V4L2
/// control; `linux-enable-ir-emitter` is the tool that writes it.
pub fn is_uvc(info: &CameraInfo) -> bool {
    let node = std::fs::canonicalize(&info.path)
        .ok()
        .and_then(|p| p.file_name().map(|n| n.to_string_lossy().to_string()));
    let Some(node) = node else { return false };
    let driver = PathBuf::from("/sys/class/video4linux")
        .join(node)
        .join("device/driver");
    std::fs::read_link(driver)
        .ok()
        .and_then(|p| p.file_name().map(|n| n.to_string_lossy().to_string()))
        .is_some_and(|name| name == "uvcvideo")
}

fn tool_installed() -> bool {
    [
        "/usr/bin/linux-enable-ir-emitter",
        "/usr/local/bin/linux-enable-ir-emitter",
    ]
    .iter()
    .any(|p| Path::new(p).is_file())
}

/// The exact next step for a camera with no V4L2 emitter control.
pub fn next_step(info: &CameraInfo) -> String {
    no_control_hint(is_uvc(info), tool_installed())
}

/// A plan for one camera. `action` is filled only for a write that is allowed.
#[derive(Debug, Clone)]
pub struct EmitterPlan {
    pub path: PathBuf,
    pub name: String,
    pub action: Option<(Control, i32)>,
    pub notes: Vec<String>,
}

/// Work out what `emitter=on` / `--enable` would do, without writing anything.
pub fn plan(info: &CameraInfo) -> Result<EmitterPlan> {
    let devices = inspect(info)?;
    let mut notes = Vec::new();
    if !info.is_ir {
        notes.push("visible-light camera: never touched".into());
        return Ok(EmitterPlan {
            path: devices.path.clone(),
            name: devices.name.clone(),
            action: None,
            notes,
        });
    }
    let path = devices.path.clone();
    let name = devices.name.clone();
    let emitters = devices.emitters();
    if emitters.is_empty() {
        notes.push(next_step(info));
        return Ok(EmitterPlan {
            path,
            name,
            action: None,
            notes,
        });
    }
    for c in emitters {
        if c.read_only() {
            notes.push(format!("{}: read-only, skipped", c.name));
            continue;
        }
        if c.inactive() {
            notes.push(format!("{}: inactive/disabled, skipped", c.name));
            continue;
        }
        if c.max <= c.min {
            notes.push(format!("{}: no usable range, skipped", c.name));
            continue;
        }
        let value = c.max;
        return Ok(EmitterPlan {
            path,
            name,
            action: Some((c.clone(), value)),
            notes,
        });
    }
    Ok(EmitterPlan {
        path,
        name,
        action: None,
        notes,
    })
}

/// Apply one planned write. Called by the root engine only.
pub fn apply(plan: &EmitterPlan) -> Result<String> {
    let Some((control, value)) = plan.action.as_ref() else {
        return Err(Error::Camera(
            "no recognised emitter control to enable".into(),
        ));
    };
    let fd = v4l2::open_node(&plan.path)?;
    let mut v = ControlValue {
        id: control.id,
        value: *value,
    };
    let rc = unsafe { libc::ioctl(fd.0, VIDIOC_S_CTRL, &mut v) };
    if rc != 0 {
        return Err(Error::Camera(format!(
            "{}: setting {} to {} failed: {}",
            plan.path.display(),
            control.name,
            value,
            std::io::Error::last_os_error()
        )));
    }
    Ok(format!(
        "{}: {} = {}",
        plan.path.display(),
        control.name,
        value
    ))
}

/// Apply the configured emitter mode before opening the camera. Only an
/// explicit `emitter=on` writes; `auto` and `off` are read-only.
pub fn apply_for_capture(info: &CameraInfo, mode: &str) -> Option<String> {
    if mode != "on" || !info.is_ir {
        return None;
    }
    match plan(info).and_then(|p| apply(&p)) {
        Ok(line) => Some(line),
        Err(e) => {
            eprintln!("faceid: IR emitter: {e}");
            None
        }
    }
}

/// Classify a burst of frame means as `dark`, `pulsing` or `steady`.
/// `pulsing` is the normal IR lit/unlit alternation and needs at least three
/// crossings of the midpoint with three frames on each side, so a single
/// exposure step or a slow drift is not mistaken for an emitter.
pub fn classify_means(means: &[f32]) -> &'static str {
    if means.is_empty() {
        return "dark";
    }
    let max = means.iter().copied().fold(0.0f32, f32::max);
    let min = means.iter().copied().fold(f32::INFINITY, f32::min);
    if max < 5.0 {
        return "dark";
    }
    if max - min <= (max * 0.20).max(2.0) {
        return "steady";
    }
    let mid = (max + min) / 2.0;
    let (mut high, mut low, mut crossings) = (0u32, 0u32, 0u32);
    let mut last = 0i8;
    for &m in means {
        let side = if m >= mid { 1 } else { -1 };
        if side == 1 {
            high += 1;
        } else {
            low += 1;
        }
        if last != 0 && side != last {
            crossings += 1;
        }
        last = side;
    }
    if high >= 3 && low >= 3 && crossings >= 3 {
        "pulsing"
    } else {
        "steady"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognizes_emitters_but_not_ir_cut_filters() {
        for good in [
            "IR Emitter",
            "Infrared Illuminator",
            "illumination",
            "IR light",
            "Emitter",
        ] {
            assert!(is_emitter_name(good), "{good}");
        }
        for bad in [
            "IR Cut Filter",
            "Infrared",
            "Exposure, Auto",
            "White Balance",
        ] {
            assert!(!is_emitter_name(bad), "{bad}");
        }
    }

    #[test]
    fn a_missing_control_points_at_the_uvc_tool_only_when_it_fits() {
        let uvc = no_control_hint(true, true);
        assert!(uvc.contains("linux-enable-ir-emitter"), "{uvc}");
        assert!(uvc.contains("extension unit"), "{uvc}");
        let install = no_control_hint(true, false);
        assert!(install.contains("install"), "{install}");
        let not_uvc = no_control_hint(false, true);
        assert!(not_uvc.contains("hardware switch"), "{not_uvc}");
        assert!(!not_uvc.contains("linux-enable-ir-emitter"), "{not_uvc}");
    }

    #[test]
    fn ioctl_structs_match_the_kernel_abi() {
        assert_eq!(std::mem::size_of::<QueryCtrl>(), 68);
        assert_eq!(std::mem::size_of::<ControlValue>(), 8);
        // VIDIOC_QUERYCTRL = _IOWR('V', 36, 68)
        assert_eq!(VIDIOC_QUERYCTRL, 0xc044_5624);
    }

    #[test]
    fn read_only_and_inactive_controls_are_visible() {
        let c = Control {
            id: 1,
            name: "IR Emitter".into(),
            min: 0,
            max: 1,
            step: 1,
            flags: V4L2_CTRL_FLAG_READ_ONLY,
            value: Some(1),
        };
        assert!(c.read_only());
        assert!(!c.inactive());
    }

    #[test]
    fn a_burst_of_frame_means_is_dark_pulsing_or_steady() {
        assert_eq!(classify_means(&[]), "dark");
        assert_eq!(classify_means(&[2.0, 1.5, 2.5]), "dark");
        assert_eq!(classify_means(&[100.0, 98.0, 101.0, 99.0]), "steady");
        assert_eq!(
            classify_means(&[10.0, 40.0, 9.0, 41.0, 10.0, 40.0]),
            "pulsing"
        );
        // One exposure step and a slow drift are not alternation.
        assert_eq!(
            classify_means(&[10.0, 10.0, 10.0, 40.0, 40.0, 40.0]),
            "steady"
        );
        assert_eq!(classify_means(&[20.0, 22.0, 25.0, 28.0, 31.0]), "steady");
    }
}
