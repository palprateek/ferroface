//! Thin, shared V4L2 control plumbing.
//!
//! Three callers need to open a camera node and talk to its controls: the
//! emitter diagnostics (`emitter`), the metering region (`meter`) and the
//! scan lock (`camera`). Keeping the ioctl encoding in one place means one
//! ABI test instead of three copies that can drift apart.

use std::ffi::CString;
use std::path::Path;

use crate::{Error, Result};

pub(crate) const fn iowr(nr: u32, size: usize) -> libc::c_ulong {
    // asm-generic _IOWR: dir 3, 8-bit type 'V', 14-bit size, 8-bit number.
    ((3u32 << 30) | ((size as u32) << 16) | (('V' as u32) << 8) | nr) as libc::c_ulong
}

/// `struct v4l2_query_ext_ctrl`. Unlike `v4l2_queryctrl`, this describes array
/// controls — the UVC ROI rectangle is one — and does not truncate a
/// `VIDIOC_CTRL_FLAG_NEXT_CTRL` walk when it meets one.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct QueryExtCtrl {
    pub id: u32,
    pub typ: u32,
    pub name: [u8; 32],
    pub minimum: i64,
    pub maximum: i64,
    pub step: u64,
    pub default_value: i64,
    pub flags: u32,
    pub elem_size: u32,
    pub elems: u32,
    pub nr_of_dims: u32,
    pub dims: [u32; 4],
    pub reserved: [u32; 32],
}

impl QueryExtCtrl {
    pub fn name(&self) -> String {
        String::from_utf8_lossy(&self.name)
            .trim_end_matches('\0')
            .trim()
            .to_string()
    }
}

pub(crate) const VIDIOC_QUERY_EXT_CTRL: libc::c_ulong =
    iowr(68, std::mem::size_of::<QueryExtCtrl>());

pub(crate) fn query_ext(fd: i32, id: u32) -> Option<QueryExtCtrl> {
    let mut q = QueryExtCtrl {
        id,
        ..QueryExtCtrl::default()
    };
    let rc = unsafe { libc::ioctl(fd, VIDIOC_QUERY_EXT_CTRL, &mut q) };
    (rc == 0).then_some(q)
}

/// A raw V4L2 node fd, closed on drop.
pub(crate) struct Fd(pub(crate) i32);

impl Drop for Fd {
    fn drop(&mut self) {
        if self.0 >= 0 {
            unsafe { libc::close(self.0) };
        }
    }
}

/// Open a node for control ioctls or locking. O_NONBLOCK keeps a broken
/// device from blocking the caller; write access is tried first because some
/// drivers refuse `VIDIOC_S_CTRL` on a read-only fd.
pub(crate) fn open_node(path: &Path) -> Result<Fd> {
    let cpath = CString::new(path.as_os_str().as_encoded_bytes())
        .map_err(|_| Error::Camera(format!("{}: invalid path", path.display())))?;
    for flags in [libc::O_RDWR, libc::O_RDONLY] {
        let fd = unsafe { libc::open(cpath.as_ptr(), flags | libc::O_CLOEXEC | libc::O_NONBLOCK) };
        if fd >= 0 {
            return Ok(Fd(fd));
        }
    }
    Err(Error::Camera(format!(
        "{}: cannot open: {}",
        path.display(),
        std::io::Error::last_os_error()
    )))
}

/// Take the exclusive advisory lock every scan holds. `flock` is per open
/// file description, so the lock lives exactly as long as the fd: two scans
/// of the same node cannot interleave, but a crashed scan never leaves a
/// stale lock behind.
pub(crate) fn lock_node(fd: i32, path: &Path) -> Result<()> {
    if unsafe { libc::flock(fd, libc::LOCK_EX | libc::LOCK_NB) } == 0 {
        return Ok(());
    }
    let err = std::io::Error::last_os_error();
    if err.raw_os_error() == Some(libc::EWOULDBLOCK) {
        Err(Error::Busy(format!(
            "{}: camera busy (another process holds it)",
            path.display()
        )))
    } else {
        Err(Error::Camera(format!(
            "{}: cannot lock: {err}",
            path.display()
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_query_struct_matches_the_kernel_abi() {
        assert_eq!(std::mem::size_of::<QueryExtCtrl>(), 232);
        // VIDIOC_QUERY_EXT_CTRL = _IOWR('V', 68, 232)
        assert_eq!(VIDIOC_QUERY_EXT_CTRL, 0xc0e8_5644);
    }
}
