//! Small wire helpers shared by the broker and the scanner: one blocking line
//! read for the first request, a bounded line buffer for the rest, and the
//! two identity lookups the broker needs.

use faceid_core::protocol::Verdict;
use faceid_core::{Error, Result};

/// Read exactly one request line from fd 0 without buffering past it. The
/// client request is capped tightly; the broker's job line is larger because
/// it carries the template snapshot, so the caller passes the limit.
pub fn read_line_blocking(max: usize) -> Result<String> {
    read_line(max, || Ok(()))
}

#[cfg(feature = "omafaze-compat")]
pub fn read_first_line(max: usize, timeout: std::time::Duration) -> Result<String> {
    let deadline = std::time::Instant::now() + timeout;
    read_line(max, || {
        loop {
            let left = deadline.saturating_duration_since(std::time::Instant::now());
            if left.is_zero() {
                return Err(std::io::Error::from(std::io::ErrorKind::TimedOut).into());
            }
            let mut fd = libc::pollfd {
                fd: 0,
                events: libc::POLLIN,
                revents: 0,
            };
            // SAFETY: The initialized pollfd is writable for the duration of the call.
            let rc = unsafe { libc::poll(&mut fd, 1, left.as_millis().max(1) as i32) };
            if rc > 0 {
                return Ok(());
            }
            if rc < 0 {
                let error = std::io::Error::last_os_error();
                if error.kind() != std::io::ErrorKind::Interrupted {
                    return Err(error.into());
                }
            }
        }
    })
}

fn read_line(max: usize, mut wait: impl FnMut() -> Result<()>) -> Result<String> {
    let mut line = Vec::new();
    let mut byte = [0u8; 1];
    loop {
        wait()?;
        // SAFETY: The one-byte buffer is valid and stdin is the accepted socket.
        let n = unsafe { libc::read(0, byte.as_mut_ptr().cast(), 1) };
        if n == 0 {
            return Err(Error::Protocol("incomplete request line".into()));
        }
        if n < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err.into());
        }
        if byte[0] == b'\n' {
            break;
        }
        if line.len() >= max {
            return Err(Error::Protocol("request too long".into()));
        }
        line.push(byte[0]);
    }
    String::from_utf8(line)
        .map(|s| s.trim_matches(|c: char| c.is_ascii_whitespace()).to_owned())
        .map_err(|_| Error::Protocol("request is not UTF-8".into()))
}

/// A bounded newline splitter over a non-blocking descriptor. A process that
/// floods lines without a newline is cut off instead of growing the broker.
pub struct LineBuffer {
    pending: Vec<u8>,
    closed: bool,
}

impl LineBuffer {
    pub fn new() -> Self {
        Self {
            pending: Vec::with_capacity(256),
            closed: false,
        }
    }

    pub fn closed(&self) -> bool {
        self.closed
    }

    /// Drain what is available now. `max` bounds the partial line kept in
    /// memory; exceeding it closes the buffer, which callers treat as a dead
    /// peer rather than a valid message.
    pub fn read(&mut self, fd: i32, max: usize) -> Result<()> {
        let mut buf = [0u8; 512];
        loop {
            let n = unsafe { libc::read(fd, buf.as_mut_ptr().cast(), buf.len()) };
            if n > 0 {
                self.pending.extend_from_slice(&buf[..n as usize]);
                if self.pending.len() > max {
                    self.pending.clear();
                    self.closed = true;
                    return Ok(());
                }
                continue;
            }
            if n == 0 {
                self.closed = true;
                return Ok(());
            }
            let err = std::io::Error::last_os_error();
            match err.kind() {
                std::io::ErrorKind::WouldBlock => return Ok(()),
                std::io::ErrorKind::Interrupted => continue,
                _ => {
                    self.closed = true;
                    return Ok(());
                }
            }
        }
    }

    pub fn take_line(&mut self) -> Option<String> {
        let pos = self.pending.iter().position(|&b| b == b'\n')?;
        let rest = self.pending.split_off(pos + 1);
        let mut line = std::mem::replace(&mut self.pending, rest);
        line.pop(); // the newline
        Some(String::from_utf8_lossy(&line).trim().to_string())
    }
}

/// The kernel-provided identity of the socket peer. Root may verify on
/// anyone's behalf (sudo/polkit run pam_exec as root); a user process may
/// only verify itself.
pub fn peer_uid() -> Option<u32> {
    peer_uid_on(0)
}

pub(crate) fn peer_uid_on(fd: i32) -> Option<u32> {
    let mut cred: libc::ucred = unsafe { std::mem::zeroed() };
    let mut len = std::mem::size_of::<libc::ucred>() as libc::socklen_t;
    let rc = unsafe {
        libc::getsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_PEERCRED,
            &mut cred as *mut libc::ucred as *mut libc::c_void,
            &mut len as *mut libc::socklen_t,
        )
    };
    if rc == 0 { Some(cred.uid) } else { None }
}

/// Resolve through the system NSS database (see `policy::uid_of`). The broker
/// refuses a non-root peer when this cannot name the requested account, so an
/// LDAP/SSSD user is no longer an unnameable bypass.
pub fn uid_of(user: &str) -> Option<u32> {
    faceid_core::policy::uid_of(user)
}

pub fn verdict_word(verdict: &Verdict) -> String {
    verdict.wire().trim_start_matches("RESULT ").to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn user_lookup_comes_from_the_system_database() {
        assert_eq!(uid_of("root"), Some(0));
        assert_eq!(uid_of("faceid-no-such-user-xyz"), None);
    }
}
