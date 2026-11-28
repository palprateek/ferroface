//! UVC region-of-interest metering.
//!
//! A UVC 1.5 IR module can be told which part of the frame auto-exposure
//! should meter. Left at its power-up setting, a ThinkPad E14 metered a 1×1
//! spot and blew a face at arm's length out to pure white; the detector then
//! saw nothing and the scan timed out on a face that was right there.
//!
//! FaceID follows the face with the metering region and, when the face is
//! lost on a blown-out frame, searches a wider region so a white blob cannot
//! capture the exposure. Everything here is best effort: a device that does
//! not advertise the standard UVC ROI controls is metered exactly as before,
//! and no metering failure may fail a scan.
//!
//! Only the two UVC ROI controls are ever written, and only when the device
//! reports them by ID. The previous rectangle and auto mask are restored when
//! the scan ends, so the user's camera is left as it was found.

use std::time::{Duration, Instant};

use crate::camera::CameraInfo;
use crate::frame::Grey;
use crate::geometry::Rect;
use crate::v4l2::{self, QueryExtCtrl};
use std::sync::Arc;
use v4l::device::Handle;

/// `V4L2_CID_UVC_REGION_OF_INTEREST_RECT`: four u32 values — left, top,
/// right, bottom, in frame pixels, right/bottom exclusive.
pub const CID_ROI_RECT: u32 = 0x0098_1ae1;
/// `V4L2_CID_UVC_REGION_OF_INTEREST_AUTO`: bitmask; bit 0 applies the
/// rectangle to auto exposure.
pub const CID_ROI_AUTO: u32 = 0x0098_1ae2;
/// `V4L2_CID_EXPOSURE_AUTO`, read only, for diagnostics.
pub const CID_EXPOSURE_AUTO: u32 = 0x009a_0901;

const ROI_AUTO_EXPOSURE: i32 = 1;
/// `V4L2_EXPOSURE_MANUAL`; the ROI has no effect while exposure is manual.
const EXPOSURE_MANUAL: i32 = 1;

const V4L2_CTRL_TYPE_INTEGER: u32 = 1;
const V4L2_CTRL_TYPE_BITMASK: u32 = 8;
const V4L2_CTRL_TYPE_U32: u32 = 0x0102;
const V4L2_CTRL_TYPE_RECT: u32 = 0x0107;

const V4L2_CTRL_FLAG_DISABLED: u32 = 0x0001;
const V4L2_CTRL_FLAG_READ_ONLY: u32 = 0x0004;
const V4L2_CTRL_FLAG_INACTIVE: u32 = 0x0008;

const V4L2_CTRL_WHICH_CUR_VAL: u32 = 0;

/// The metering box is this much larger than the face box, so the exposure
/// follows the whole head rather than the centre of the cheeks.
const ROI_MARGIN: f32 = 1.8;
/// Never meter on less than this share of the frame; a spot is what caused
/// the E14 blowout in the first place.
const ROI_MIN_SHARE: f32 = 1.0 / 8.0;
const ROI_MIN_PX: f32 = 32.0;
/// Rewrite the rectangle at most this often while the face moves.
const WRITE_INTERVAL: Duration = Duration::from_millis(250);
/// A rectangle this similar is left alone between writes.
const WRITE_IOU: f32 = 0.85;
/// A frame this hot is over-exposed, not merely bright.
const BLOWN_HOT: f32 = 0.10;
const BLOWN_MEAN: f32 = 170.0;
/// A metering region smaller than 1/64 of the frame cannot be sensible.
const TINY_SHARE: f32 = 1.0 / 64.0;

const VIDIOC_G_EXT_CTRLS: libc::c_ulong = v4l2::iowr(71, std::mem::size_of::<ExtControls>());
const VIDIOC_S_EXT_CTRLS: libc::c_ulong = v4l2::iowr(72, std::mem::size_of::<ExtControls>());

#[repr(C, packed)]
#[derive(Clone, Copy)]
union Value {
    value: i32,
    value64: i64,
    ptr: *mut libc::c_void,
}

/// `struct v4l2_ext_control`, which is packed: 4 + 4 + 4 + 8 = 20 bytes.
#[repr(C, packed)]
#[derive(Clone, Copy)]
struct ExtControl {
    id: u32,
    size: u32,
    reserved2: u32,
    value: Value,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ExtControls {
    which: u32,
    count: u32,
    error_idx: u32,
    reserved: [u32; 2],
    controls: *mut ExtControl,
}

/// Read or write one scalar control through the extended-controls API.
fn ext_value(fd: i32, id: u32, write: Option<i32>) -> Option<i32> {
    let mut ctrl = ExtControl {
        id,
        size: 0,
        reserved2: 0,
        value: Value {
            value: write.unwrap_or(0),
        },
    };
    let mut controls = ExtControls {
        which: V4L2_CTRL_WHICH_CUR_VAL,
        count: 1,
        error_idx: 0,
        reserved: [0; 2],
        controls: &mut ctrl,
    };
    let req = if write.is_some() {
        VIDIOC_S_EXT_CTRLS
    } else {
        VIDIOC_G_EXT_CTRLS
    };
    let rc = unsafe { libc::ioctl(fd, req, &mut controls) };
    if rc != 0 {
        return None;
    }
    if write.is_some() {
        return write;
    }
    Some(unsafe { ctrl.value.value })
}

fn get_rect(fd: i32, id: u32) -> Option<[u32; 4]> {
    let mut px = [0u32; 4];
    ext_payload(fd, VIDIOC_G_EXT_CTRLS, id, &mut px).then_some(px)
}

fn set_rect(fd: i32, id: u32, mut px: [u32; 4]) -> bool {
    ext_payload(fd, VIDIOC_S_EXT_CTRLS, id, &mut px)
}

fn ext_payload<T>(fd: i32, request: libc::c_ulong, id: u32, payload: &mut T) -> bool {
    let mut ctrl = ExtControl {
        id,
        size: std::mem::size_of::<T>() as u32,
        reserved2: 0,
        value: Value {
            ptr: std::ptr::from_mut(payload).cast(),
        },
    };
    let mut controls = ExtControls {
        which: V4L2_CTRL_WHICH_CUR_VAL,
        count: 1,
        error_idx: 0,
        reserved: [0; 2],
        controls: &mut ctrl,
    };
    // SAFETY: the control array and its sized payload stay alive for the ioctl.
    unsafe { libc::ioctl(fd, request, &mut controls) == 0 }
}

fn usable(q: &QueryExtCtrl) -> bool {
    q.flags & (V4L2_CTRL_FLAG_READ_ONLY | V4L2_CTRL_FLAG_DISABLED | V4L2_CTRL_FLAG_INACTIVE) == 0
}

fn rect_usable(q: &QueryExtCtrl) -> bool {
    q.typ == V4L2_CTRL_TYPE_U32
        && q.elems == 4
        && q.elem_size == std::mem::size_of::<u32>() as u32
        && usable(q)
}

fn auto_usable(q: &QueryExtCtrl) -> bool {
    matches!(q.typ, V4L2_CTRL_TYPE_BITMASK | V4L2_CTRL_TYPE_INTEGER)
        && q.maximum >= ROI_AUTO_EXPOSURE as i64
        && usable(q)
}

/// The UVC RECT payload is left/top/width/height, unlike the legacy array.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct RoiRect {
    pub left: i32,
    pub top: i32,
    pub width: u32,
    pub height: u32,
}

/// Standard UVC controls on the capture's already-locked file description.
/// The driver retains the region between scans, as in original omaFace.
pub struct ProductRoi {
    handle: Arc<Handle>,
    metering_on: bool,
}

impl ProductRoi {
    pub(crate) fn open(handle: Arc<Handle>) -> Option<Self> {
        let fd = handle.fd();
        if !v4l2::query_ext(fd, CID_ROI_RECT).is_some_and(|q| {
            q.typ == V4L2_CTRL_TYPE_RECT
                && q.elems == 1
                && q.elem_size == std::mem::size_of::<RoiRect>() as u32
                && usable(&q)
        }) || !v4l2::query_ext(fd, CID_ROI_AUTO).is_some_and(|q| auto_usable(&q))
        {
            return None;
        }
        Some(Self {
            handle,
            metering_on: false,
        })
    }

    pub fn region(&self) -> Option<RoiRect> {
        let mut rect = RoiRect::default();
        ext_payload(
            self.handle.fd(),
            VIDIOC_G_EXT_CTRLS,
            CID_ROI_RECT,
            &mut rect,
        )
        .then_some(rect)
    }

    pub fn set_region(&mut self, mut rect: RoiRect) -> bool {
        let fd = self.handle.fd();
        if !ext_payload(fd, VIDIOC_S_EXT_CTRLS, CID_ROI_RECT, &mut rect) {
            return false;
        }
        if !self.metering_on {
            self.metering_on = ext_value(fd, CID_ROI_AUTO, Some(ROI_AUTO_EXPOSURE)).is_some();
        }
        true
    }
}

/// What a camera can do, for `faceid cameras`. Read-only.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Caps {
    pub roi: bool,
    pub auto_exposure: Option<i32>,
}

impl Caps {
    pub fn manual_exposure(&self) -> bool {
        self.auto_exposure == Some(EXPOSURE_MANUAL)
    }
}

pub fn caps(info: &CameraInfo) -> Caps {
    if crate::test_frame().is_some() {
        return Caps {
            roi: false,
            auto_exposure: None,
        };
    }
    let Ok(fd) = v4l2::open_node(&info.path) else {
        return Caps {
            roi: false,
            auto_exposure: None,
        };
    };
    let roi = v4l2::query_ext(fd.0, CID_ROI_RECT).is_some_and(|q| rect_usable(&q))
        && v4l2::query_ext(fd.0, CID_ROI_AUTO).is_some_and(|q| auto_usable(&q));
    Caps {
        roi,
        auto_exposure: ext_value(fd.0, CID_EXPOSURE_AUTO, None),
    }
}

/// The rectangle the camera should meter, for a face found in a frame of
/// `width` × `height`. Expanded around the face, given a floor in pixels, and
/// clamped to the frame.
pub fn face_roi(face: Rect, width: u32, height: u32) -> Rect {
    let w = (face.w * ROI_MARGIN)
        .max(width as f32 * ROI_MIN_SHARE)
        .max(ROI_MIN_PX);
    let h = (face.h * ROI_MARGIN)
        .max(height as f32 * ROI_MIN_SHARE)
        .max(ROI_MIN_PX);
    let cx = face.x + face.w / 2.0;
    let cy = face.y + face.h / 2.0;
    Rect {
        x: cx - w / 2.0,
        y: cy - h / 2.0,
        w,
        h,
    }
    .clamp(width, height)
}

/// Step 1 is the centre half of the frame, step 2 the whole frame. Whole-frame
/// metering is the safe end state: it is what the camera does by default, and
/// a face anywhere in view influences the exposure.
pub fn search_roi(step: u8, width: u32, height: u32) -> Rect {
    match step {
        1 => Rect {
            x: width as f32 * 0.25,
            y: height as f32 * 0.25,
            w: width as f32 * 0.5,
            h: height as f32 * 0.5,
        },
        _ => Rect {
            x: 0.0,
            y: 0.0,
            w: width as f32,
            h: height as f32,
        },
    }
}

/// A live ROI session. `Drop` restores the camera's previous rectangle and
/// auto mask.
pub struct Metering {
    fd: v4l2::Fd,
    rect_id: u32,
    auto_id: u32,
    width: u32,
    height: u32,
    rect: Rect,
    saved_rect: Option<[u32; 4]>,
    saved_auto: Option<i32>,
    last_write: Option<Instant>,
    pub writes: u32,
    pub failures: u32,
}

impl Metering {
    /// Open a metering session if the device advertises both ROI controls.
    /// Never fails a scan: every error is `None`.
    pub fn open(info: &CameraInfo, width: u32, height: u32) -> Option<Self> {
        if crate::test_frame().is_some() || width == 0 || height == 0 {
            return None;
        }
        let fd = v4l2::open_node(&info.path).ok()?;
        if !v4l2::query_ext(fd.0, CID_ROI_RECT).is_some_and(|q| rect_usable(&q)) {
            return None;
        }
        if !v4l2::query_ext(fd.0, CID_ROI_AUTO).is_some_and(|q| auto_usable(&q)) {
            return None;
        }
        let saved_rect = get_rect(fd.0, CID_ROI_RECT);
        let saved_auto = ext_value(fd.0, CID_ROI_AUTO, None);
        let full = Rect {
            x: 0.0,
            y: 0.0,
            w: width as f32,
            h: height as f32,
        };
        let known = saved_rect.and_then(|px| rect_from_px(px, width, height));
        let mut me = Self {
            fd,
            rect_id: CID_ROI_RECT,
            auto_id: CID_ROI_AUTO,
            width,
            height,
            rect: known.unwrap_or(full),
            saved_rect,
            saved_auto,
            last_write: None,
            writes: 0,
            failures: 0,
        };
        // Never enable ROI metering on a rectangle we cannot vouch for. A
        // module that power-ups on a 1×1 spot is exactly the failure this
        // code exists for, and turning the feature on would make it worse.
        // Write a whole-frame rectangle first when the saved one is missing
        // or unusable; if even that fails, leave the camera alone.
        let frame = width as f32 * height as f32;
        if known.is_none() || me.rect.area() < frame * TINY_SHARE {
            me.rect = full;
            if !me.write_rect(full) {
                return None;
            }
        }
        // Turn on ROI-based auto exposure while keeping whatever other
        // features the user or the driver had enabled.
        let auto = saved_auto.unwrap_or(0) | ROI_AUTO_EXPOSURE;
        // Dropping `me` restores whatever was written above.
        ext_value(me.fd.0, CID_ROI_AUTO, Some(auto))?;
        Some(me)
    }

    pub fn region(&self) -> Rect {
        self.rect
    }

    /// Follow a detected face. Throttled: rewriting a USB control on every
    /// frame is wasteful and the rectangle only needs to keep up with a head.
    pub fn follow(&mut self, face: Rect) {
        let want = face_roi(face, self.width, self.height);
        if let Some(t) = self.last_write
            && t.elapsed() < WRITE_INTERVAL
            && self.rect.iou(&want) >= WRITE_IOU
        {
            return;
        }
        self.write_rect(want);
    }

    /// Move the metering region to a search position.
    pub fn search(&mut self, step: u8) {
        let want = search_roi(step, self.width, self.height);
        self.write_rect(want);
    }

    /// Whether a lost face should trigger a search: a region too small to be
    /// sensible, or a region that is over-exposed.
    pub fn should_search(&self, grey: &Grey) -> bool {
        let frame = self.width as f32 * self.height as f32;
        if self.rect.area() < frame * TINY_SHARE {
            return true;
        }
        let r = self.rect.clamp(self.width, self.height);
        let (mean, hot) = grey.region_stats(
            r.x as u32,
            r.y as u32,
            (r.x + r.w) as u32,
            (r.y + r.h) as u32,
        );
        hot >= BLOWN_HOT || mean >= BLOWN_MEAN
    }

    fn write_rect(&mut self, r: Rect) -> bool {
        let px = [
            r.x as u32,
            r.y as u32,
            (r.x + r.w) as u32,
            (r.y + r.h) as u32,
        ];
        if !set_rect(self.fd.0, self.rect_id, px) {
            self.failures += 1;
            return false;
        }
        self.rect = r;
        self.writes += 1;
        self.last_write = Some(Instant::now());
        true
    }
}

fn rect_from_px(px: [u32; 4], width: u32, height: u32) -> Option<Rect> {
    let (l, t, r, b) = (px[0], px[1], px[2], px[3]);
    if r <= l || b <= t {
        return None;
    }
    Some(
        Rect {
            x: l as f32,
            y: t as f32,
            w: (r - l) as f32,
            h: (b - t) as f32,
        }
        .clamp(width, height),
    )
}

impl Drop for Metering {
    fn drop(&mut self) {
        // Put the camera back the way it was found. A failure here is not
        // worth reporting: the scan is already over.
        if let Some(px) = self.saved_rect {
            set_rect(self.fd.0, self.rect_id, px);
        }
        if let Some(v) = self.saved_auto {
            ext_value(self.fd.0, self.auto_id, Some(v));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ioctl_structs_match_the_kernel_abi() {
        assert_eq!(std::mem::size_of::<ExtControl>(), 20);
        assert_eq!(std::mem::size_of::<ExtControls>(), 32);
        assert_eq!(VIDIOC_G_EXT_CTRLS, 0xc020_5647);
        assert_eq!(VIDIOC_S_EXT_CTRLS, 0xc020_5648);
    }

    #[test]
    fn only_advertised_roi_controls_are_accepted() {
        let rect = QueryExtCtrl {
            id: CID_ROI_RECT,
            typ: V4L2_CTRL_TYPE_U32,
            elems: 4,
            elem_size: 4,
            ..QueryExtCtrl::default()
        };
        let auto = QueryExtCtrl {
            id: CID_ROI_AUTO,
            typ: V4L2_CTRL_TYPE_BITMASK,
            maximum: 0xff,
            ..QueryExtCtrl::default()
        };
        assert!(rect_usable(&rect));
        assert!(auto_usable(&auto));

        // Wrong type (a scalar where the rectangle should be).
        assert!(!rect_usable(&QueryExtCtrl {
            typ: V4L2_CTRL_TYPE_INTEGER,
            ..rect
        }));
        // Wrong element count.
        assert!(!rect_usable(&QueryExtCtrl { elems: 2, ..rect }));
        // Read-only, disabled or inactive: never written.
        for flag in [
            V4L2_CTRL_FLAG_READ_ONLY,
            V4L2_CTRL_FLAG_DISABLED,
            V4L2_CTRL_FLAG_INACTIVE,
        ] {
            assert!(!rect_usable(&QueryExtCtrl {
                flags: flag,
                ..rect
            }));
            assert!(!auto_usable(&QueryExtCtrl {
                flags: flag,
                ..auto
            }));
        }
        // A mask that cannot even select exposure is not the control we want.
        assert!(!auto_usable(&QueryExtCtrl { maximum: 0, ..auto }));
    }

    #[test]
    fn the_roi_follows_the_face_with_a_margin() {
        let r = face_roi(
            Rect {
                x: 300.0,
                y: 200.0,
                w: 100.0,
                h: 100.0,
            },
            640,
            480,
        );
        assert!((r.w - 180.0).abs() < 0.01, "{r:?}");
        assert!((r.h - 180.0).abs() < 0.01, "{r:?}");
        // Centred on the face.
        assert!(((r.x + r.w / 2.0) - 350.0).abs() < 0.01);
        assert!(((r.y + r.h / 2.0) - 250.0).abs() < 0.01);
    }

    #[test]
    fn the_roi_has_a_floor_and_is_clamped_to_the_frame() {
        // A small face at the top-left corner: the floor wins and the box
        // cannot extend past the frame.
        let r = face_roi(
            Rect {
                x: 0.0,
                y: 0.0,
                w: 20.0,
                h: 20.0,
            },
            640,
            480,
        );
        assert!(r.w >= 640.0 / 8.0);
        assert!(r.h >= 480.0 / 8.0);
        assert_eq!(r.x, 0.0);
        assert_eq!(r.y, 0.0);
        assert!(r.x + r.w <= 640.0);
        assert!(r.y + r.h <= 480.0);

        // A face box larger than the frame is clamped, not rejected.
        let r = face_roi(
            Rect {
                x: -100.0,
                y: -50.0,
                w: 900.0,
                h: 700.0,
            },
            640,
            480,
        );
        assert_eq!(
            r,
            Rect {
                x: 0.0,
                y: 0.0,
                w: 640.0,
                h: 480.0
            }
        );
    }

    #[test]
    fn search_regions_are_centre_then_whole_frame() {
        assert_eq!(
            search_roi(1, 640, 480),
            Rect {
                x: 160.0,
                y: 120.0,
                w: 320.0,
                h: 240.0
            }
        );
        assert_eq!(
            search_roi(2, 640, 480),
            Rect {
                x: 0.0,
                y: 0.0,
                w: 640.0,
                h: 480.0
            }
        );
    }

    #[test]
    fn a_saved_rectangle_is_parsed_and_degenerate_ones_are_refused() {
        assert_eq!(
            rect_from_px([100, 50, 300, 250], 640, 480),
            Some(Rect {
                x: 100.0,
                y: 50.0,
                w: 200.0,
                h: 200.0
            })
        );
        assert_eq!(rect_from_px([0, 0, 0, 0], 640, 480), None);
        assert_eq!(rect_from_px([300, 50, 100, 250], 640, 480), None);
    }
}
