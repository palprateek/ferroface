//! "Is somebody actually sitting at this machine?"
//!
//! PAM knows *who* is asking; logind knows whether that person has an active,
//! local seat. A face belongs to the body in front of the camera, so a scan is
//! only offered when logind reports an active session on a real seat. The
//! check is deliberately read-only and short-lived: a handful of libsystemd
//! calls, no D-Bus event loop, no daemon.
//!
//! Every failure here means "password, please", never a lockout.

use std::ffi::{CStr, CString};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionInfo {
    pub id: String,
    pub seat: String,
    pub uid: u32,
}

/// Injectable so the policy gate can be unit-tested without logind.
pub trait SessionSource {
    /// The first active, non-remote session on a non-empty seat for `uid`,
    /// or any such session when `uid` is `None` (the SDDM/login lane, where
    /// the user's session does not exist yet).
    fn active_local(&self, uid: Option<u32>) -> Option<SessionInfo>;
}

/// The real logind, via libsystemd. No state is cached: the process is
/// short-lived and the answer must be current.
pub struct SystemSessions;

impl SessionSource for SystemSessions {
    fn active_local(&self, uid: Option<u32>) -> Option<SessionInfo> {
        for id in session_ids(uid) {
            if let Some(info) = inspect(&id, uid.unwrap_or(0)) {
                return Some(info);
            }
        }
        None
    }
}

/// Convenience for callers that only need a yes/no.
pub fn active_session(uid: Option<u32>) -> Option<SessionInfo> {
    SystemSessions.active_local(uid)
}

pub fn has_active_local_session(uid: Option<u32>) -> bool {
    active_session(uid).is_some()
}

fn session_ids(uid: Option<u32>) -> Vec<String> {
    let mut list: *mut *mut libc::c_char = std::ptr::null_mut();
    let rc = unsafe {
        match uid {
            // require_active = 1: a session that is merely "online" (for
            // example a lingering user manager) is not somebody at the
            // keyboard.
            Some(uid) => sd_uid_get_sessions(uid, 1, &mut list),
            None => sd_get_sessions(&mut list),
        }
    };
    if rc <= 0 || list.is_null() {
        return Vec::new();
    }

    let mut out = Vec::new();
    let mut index = 0isize;
    unsafe {
        loop {
            let item = *list.offset(index);
            if item.is_null() {
                break;
            }
            if let Ok(text) = CStr::from_ptr(item).to_str() {
                out.push(text.to_string());
            }
            index += 1;
        }
        // libsystemd returns a strv: free each string, then the array.
        let mut index = 0isize;
        loop {
            let item = *list.offset(index);
            if item.is_null() {
                break;
            }
            libc::free(item.cast());
            index += 1;
        }
        libc::free(list.cast());
    }
    out
}

fn inspect(id: &str, uid: u32) -> Option<SessionInfo> {
    let cid = CString::new(id).ok()?;
    // Active and local are separate questions; a remote session can be
    // active, and an inactive local session is not proof of presence.
    if unsafe { sd_session_is_active(cid.as_ptr()) } != 1 {
        return None;
    }
    // 1 is remote; a negative errno is an unknown, which fails closed.
    if unsafe { sd_session_is_remote(cid.as_ptr()) } != 0 {
        return None;
    }
    if session_state(&cid).as_deref() != Some("active") {
        return None;
    }
    let seat = session_seat(&cid)?;
    Some(SessionInfo {
        id: id.to_string(),
        seat,
        uid,
    })
}

fn session_state(id: &CString) -> Option<String> {
    let mut raw: *mut libc::c_char = std::ptr::null_mut();
    let rc = unsafe { sd_session_get_state(id.as_ptr(), &mut raw) };
    if rc < 0 || raw.is_null() {
        return None;
    }
    let value = unsafe { CStr::from_ptr(raw) }
        .to_str()
        .ok()
        .map(str::to_string);
    unsafe { libc::free(raw.cast()) };
    value
}

fn session_seat(id: &CString) -> Option<String> {
    let mut raw: *mut libc::c_char = std::ptr::null_mut();
    let rc = unsafe { sd_session_get_seat(id.as_ptr(), &mut raw) };
    if rc < 0 || raw.is_null() {
        return None;
    }
    let value = unsafe { CStr::from_ptr(raw) }
        .to_str()
        .ok()
        .map(str::to_string);
    unsafe { libc::free(raw.cast()) };
    value.filter(|seat| !seat.is_empty())
}

#[link(name = "systemd")]
unsafe extern "C" {
    fn sd_uid_get_sessions(
        uid: libc::uid_t,
        require_active: libc::c_int,
        sessions: *mut *mut *mut libc::c_char,
    ) -> libc::c_int;
    fn sd_get_sessions(sessions: *mut *mut *mut libc::c_char) -> libc::c_int;
    fn sd_session_is_active(session: *const libc::c_char) -> libc::c_int;
    fn sd_session_is_remote(session: *const libc::c_char) -> libc::c_int;
    fn sd_session_get_seat(
        session: *const libc::c_char,
        seat: *mut *mut libc::c_char,
    ) -> libc::c_int;
    fn sd_session_get_state(
        session: *const libc::c_char,
        state: *mut *mut libc::c_char,
    ) -> libc::c_int;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_sessions_are_not_presence() {
        // An impossible uid has no sessions. This also proves the FFI path
        // returns an empty list rather than a null dereference.
        assert!(SystemSessions.active_local(Some(u32::MAX)).is_none());
    }
}
