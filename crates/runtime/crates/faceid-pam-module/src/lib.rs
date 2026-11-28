//! `pam_faceid.so` — the ask-first sudo lane.
//!
//! `pam_exec` cannot ask first without consuming a typed character: it runs a
//! helper, and the helper owns the TTY. A conversation module can call
//! `pam_get_authtok` with its own prompt, keep a typed password in
//! `PAM_AUTHTOK` for `pam_unix`, and only start the scanner when the answer is
//! empty. That is the only design that asks first *and* never loses a
//! keystroke.
//!
//! This module never grants by itself. It returns `PAM_SUCCESS` only when the
//! helper exits 0, which happens only on a real `RESULT ok`. Every other path
//! is `PAM_IGNORE`, so the stack continues to the password. A panic is caught
//! and becomes `PAM_IGNORE`; the module is built with `panic = "unwind"` for
//! exactly that reason (see `[profile.pam]` in the workspace manifest).

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;

const PAM_SUCCESS: c_int = 0;
const PAM_IGNORE: c_int = 25;
const PAM_AUTHTOK: c_int = 6;
const PAM_SERVICE: c_int = 1;
const PAM_TTY: c_int = 3;
const PAM_RHOST: c_int = 4;
const HELPER_NAME: &str = if cfg!(feature = "omafaze-compat") {
    "omafaze-pam"
} else {
    "faceid-pam"
};
const APP_NAME: &str = if cfg!(feature = "omafaze-compat") {
    "omafaze"
} else {
    "faceid"
};

/// The prompt that replaces sudo's own password prompt on this lane. It must
/// say what Enter does; a bare "Password:" would hide the face option.
const PROMPT: &[u8] = b"Password, or Enter to use your face: \0";

type PamHandle = *mut c_void;

#[link(name = "pam")]
unsafe extern "C" {
    fn pam_get_user(pamh: PamHandle, user: *mut *const c_char, prompt: *const c_char) -> c_int;
    fn pam_get_item(pamh: PamHandle, item_type: c_int, item: *mut *const c_void) -> c_int;
    fn pam_get_authtok(
        pamh: PamHandle,
        item: c_int,
        authtok: *mut *const c_char,
        prompt: *const c_char,
    ) -> c_int;
    fn pam_set_item(pamh: PamHandle, item_type: c_int, item: *const c_void) -> c_int;
    fn pam_getenv(pamh: PamHandle, name: *const c_char) -> *const c_char;
}

#[repr(C)]
struct DlInfo {
    dli_fname: *const c_char,
    dli_fbase: *mut c_void,
    dli_sname: *const c_char,
    dli_saddr: *mut c_void,
}

unsafe extern "C" {
    fn dladdr(addr: *const c_void, info: *mut DlInfo) -> c_int;
}

#[unsafe(no_mangle)]
pub extern "C" fn pam_sm_authenticate(
    pamh: PamHandle,
    _flags: c_int,
    _argc: c_int,
    _argv: *const *const c_char,
) -> c_int {
    // A bug in this module must never abort sudo. `PAM_IGNORE` is the safe
    // answer: the password lane below it still runs.
    catch_unwind(AssertUnwindSafe(|| authenticate(pamh))).unwrap_or(PAM_IGNORE)
}

#[unsafe(no_mangle)]
pub extern "C" fn pam_sm_setcred(
    _pamh: PamHandle,
    _flags: c_int,
    _argc: c_int,
    _argv: *const *const c_char,
) -> c_int {
    // Setting credentials is not an authentication decision. Reporting
    // success here cannot grant anything: `pam_sm_authenticate` is the gate.
    PAM_SUCCESS
}

fn authenticate(pamh: PamHandle) -> c_int {
    if pamh.is_null() {
        return PAM_IGNORE;
    }
    let Some(service) = item_string(pamh, PAM_SERVICE) else {
        return PAM_IGNORE;
    };
    // Only the sudo lane. The lock screen and polkit keep `pam_exec`; if this
    // module is ever inserted elsewhere it must do nothing.
    if service != "sudo" {
        return PAM_IGNORE;
    }
    if remote(pamh) {
        return PAM_IGNORE;
    }

    let mut user_raw: *const c_char = std::ptr::null();
    if unsafe { pam_get_user(pamh, &mut user_raw, std::ptr::null()) } != PAM_SUCCESS
        || user_raw.is_null()
    {
        return PAM_IGNORE;
    }
    let user = match unsafe { CStr::from_ptr(user_raw) }.to_str() {
        // A later PAM call may replace the user item; own it before the
        // conversation rather than retaining a pointer into PAM storage.
        Ok(s) if valid_user(s) => s.to_owned(),
        _ => return PAM_IGNORE,
    };

    let mut prior: *const c_void = std::ptr::null();
    // SAFETY: Linux-PAM supplies a live handle; `prior` is a writable
    // out-parameter. A cached token is not a choice made at our prompt.
    if unsafe { pam_get_item(pamh, PAM_AUTHTOK, &mut prior) } != PAM_SUCCESS || !prior.is_null() {
        return PAM_IGNORE;
    }

    let mut token: *const c_char = std::ptr::null();
    if unsafe { pam_get_authtok(pamh, PAM_AUTHTOK, &mut token, PROMPT.as_ptr().cast()) }
        != PAM_SUCCESS
    {
        return PAM_IGNORE;
    }
    if token.is_null() {
        return PAM_IGNORE;
    }
    // SAFETY: `pam_get_authtok` succeeded and returned a non-null,
    // PAM-owned NUL-terminated token. Read only its first byte.
    if unsafe { *token } != 0 {
        // libpam already cached the typed token as PAM_AUTHTOK. Do not make
        // a copy or reset it: the password module below will consume it.
        return PAM_IGNORE;
    }
    // SAFETY: PAM passes a live handle to this module; setting a null item
    // clears the cached empty choice so a face miss can ask for a password.
    if unsafe { pam_set_item(pamh, PAM_AUTHTOK, std::ptr::null()) } != PAM_SUCCESS {
        return PAM_IGNORE;
    }

    run_scanner(pamh, &user, &service)
}

/// Refuse a remote context before showing a face prompt. The helper repeats
/// this check, but the prompt itself must not appear over SSH.
fn remote(pamh: PamHandle) -> bool {
    if item_string(pamh, PAM_RHOST).is_some_and(|host| !host.is_empty()) {
        return true;
    }
    for name in [c"SSH_CONNECTION", c"SSH_TTY"] {
        let value = unsafe { pam_getenv(pamh, name.as_ptr()) };
        if !value.is_null() && !unsafe { CStr::from_ptr(value) }.to_bytes().is_empty() {
            return true;
        }
    }
    false
}

fn item_string(pamh: PamHandle, item: c_int) -> Option<String> {
    let mut raw: *const c_void = std::ptr::null();
    if unsafe { pam_get_item(pamh, item, &mut raw) } != PAM_SUCCESS || raw.is_null() {
        return None;
    }
    unsafe { CStr::from_ptr(raw.cast()) }
        .to_str()
        .ok()
        .map(str::to_string)
}

fn valid_user(user: &str) -> bool {
    !user.is_empty()
        && user.len() <= 64
        && user
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
        && user != "."
        && user != ".."
        && !user.starts_with('.')
}

/// The helper lives next to this module (`<prefix>/lib/faceid/`). `dladdr`
/// finds our own path without hard-coding the install prefix; the two
/// conventional prefixes are a fallback for unusual loaders.
fn helper_path() -> Option<PathBuf> {
    let mut info = DlInfo {
        dli_fname: std::ptr::null(),
        dli_fbase: std::ptr::null_mut(),
        dli_sname: std::ptr::null(),
        dli_saddr: std::ptr::null_mut(),
    };
    let addr = pam_sm_authenticate as *const c_void;
    // SAFETY: `info` is initialized writable storage. On success, `dladdr`
    // provides a loader-owned C string valid while this module is loaded.
    if unsafe { dladdr(addr, &mut info) } != 0
        && !info.dli_fname.is_null()
        && let Ok(path) = unsafe { CStr::from_ptr(info.dli_fname) }.to_str()
        && let Some(dir) = std::path::Path::new(path).parent()
    {
        let helper = dir.join(HELPER_NAME);
        if helper.is_file() {
            return Some(helper);
        }
    }
    for prefix in ["/usr/lib", "/usr/local/lib"] {
        let path = PathBuf::from(prefix).join(APP_NAME).join(HELPER_NAME);
        if path.is_file() {
            return Some(path);
        }
    }
    None
}

fn run_scanner(pamh: PamHandle, user: &str, service: &str) -> c_int {
    let Some(helper) = helper_path() else {
        return PAM_IGNORE;
    };
    let mut command = std::process::Command::new(helper);
    if cfg!(feature = "omafaze-compat") {
        command.arg("--sudo-consented");
    }
    command
        .env("PAM_USER", user)
        .env("PAM_SERVICE", service)
        .env("PAM_TYPE", "auth");
    if let Some(tty) = item_string(pamh, PAM_TTY) {
        command.env("PAM_TTY", tty);
    }
    // The helper repeats the remote checks. Passing the markers through means
    // a context that changed between the prompt and the scan still refuses.
    for name in ["SSH_CONNECTION", "SSH_TTY"] {
        let Ok(key) = CString::new(name) else {
            continue;
        };
        let value = unsafe { pam_getenv(pamh, key.as_ptr()) };
        if value.is_null() {
            continue;
        }
        if let Ok(text) = unsafe { CStr::from_ptr(value) }.to_str() {
            command.env(name, text);
        }
    }
    match command.status() {
        Ok(status) if status.success() => PAM_SUCCESS,
        _ => PAM_IGNORE,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn user_names_cannot_escape() {
        for bad in ["", ".", "..", "../root", "a b", "a:b", "a\nb", ".hidden"] {
            assert!(!valid_user(bad), "{bad:?}");
        }
        assert!(valid_user("prateek"));
        assert!(valid_user("some.user-2"));
    }

    #[test]
    fn the_prompt_names_both_choices() {
        let text = std::str::from_utf8(&PROMPT[..PROMPT.len() - 1]).unwrap();
        assert!(text.contains("Password"));
        assert!(text.contains("Enter to use your face"), "{text}");
    }

    #[test]
    fn helper_path_is_next_to_the_module_or_in_a_known_prefix() {
        // The test binary is not a PAM module, so `dladdr` finds the test
        // executable; the fallback paths may or may not exist. The contract
        // that matters is that a found path is named `faceid-pam`.
        if let Some(path) = helper_path() {
            assert_eq!(path.file_name().unwrap(), HELPER_NAME);
        }
    }
}
