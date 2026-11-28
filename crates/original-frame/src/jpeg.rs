//! Narrow Rust binding to the system libjpeg-turbo's packed-pixel ABI.

use super::{FrameError, MAX_PIXELS, pixel_count};
use std::ffi::{c_int, c_void};
use std::ptr::NonNull;

const DECOMPRESS: c_int = 1;
const BGR: c_int = 1;
const JPEG_WIDTH: c_int = 5;
const JPEG_HEIGHT: c_int = 6;

#[link(name = "turbojpeg")]
unsafe extern "C" {
    fn tj3Init(kind: c_int) -> *mut c_void;
    fn tj3Destroy(handle: *mut c_void);
    fn tj3Get(handle: *mut c_void, parameter: c_int) -> c_int;
    fn tj3DecompressHeader(handle: *mut c_void, jpeg: *const u8, len: usize) -> c_int;
    fn tj3Decompress8(
        handle: *mut c_void,
        jpeg: *const u8,
        len: usize,
        output: *mut u8,
        pitch: c_int,
        format: c_int,
    ) -> c_int;
}

struct Jpeg(NonNull<c_void>);

impl Drop for Jpeg {
    fn drop(&mut self) {
        // SAFETY: this is an owned live decompressor, destroyed only here.
        unsafe { tj3Destroy(self.0.as_ptr()) }
    }
}

pub(super) fn decode(bytes: &[u8]) -> Result<(usize, usize, Vec<u8>), FrameError> {
    if bytes.is_empty() || bytes.len() > MAX_PIXELS * 3 {
        return Err(FrameError::InvalidJpeg);
    }
    // SAFETY: DECOMPRESS is TJINIT_DECOMPRESS in the stable libturbojpeg API.
    let handle = Jpeg(NonNull::new(unsafe { tj3Init(DECOMPRESS) }).ok_or(FrameError::InvalidJpeg)?);
    let ptr = handle.0.as_ptr();
    // SAFETY: the live handle and input slice are valid for this call.
    if unsafe { tj3DecompressHeader(ptr, bytes.as_ptr(), bytes.len()) } != 0 {
        return Err(FrameError::InvalidJpeg);
    }
    // SAFETY: the live handle just read its header; these are integer getters.
    let (width, height) = unsafe { (tj3Get(ptr, JPEG_WIDTH), tj3Get(ptr, JPEG_HEIGHT)) };
    let pitch = width.checked_mul(3).ok_or(FrameError::InvalidDimensions)?;
    let (width, height) = (
        usize::try_from(width).map_err(|_| FrameError::InvalidDimensions)?,
        usize::try_from(height).map_err(|_| FrameError::InvalidDimensions)?,
    );
    let mut bgr = vec![0; pixel_count(width, height)? * 3];
    // SAFETY: a fresh handle uses 1:1 scaling and full-frame cropping. The
    // identical JPEG supplies the validated header dimensions, BGR is exactly
    // three bytes per pixel, and the output has pitch * height writable bytes.
    if unsafe {
        tj3Decompress8(
            ptr,
            bytes.as_ptr(),
            bytes.len(),
            bgr.as_mut_ptr(),
            pitch,
            BGR,
        )
    } != 0
    {
        return Err(FrameError::InvalidJpeg);
    }
    Ok((width, height, bgr))
}
