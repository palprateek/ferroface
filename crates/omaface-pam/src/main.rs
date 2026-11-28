//! Deny-only `pam_exec` client for the original omaFace socket.
//! Wire contract from `engine/omaface-pam.c` (MIT, copyright 2026 L0adn9);
//! password and remote-session checks informed by `better_face` (MIT).

#![forbid(unsafe_code)]

mod terminal;

use std::env;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::os::unix::net::UnixStream;
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use rustix::event::{PollFd, PollFlags, Timespec, poll};
use rustix::net::sockopt::{Timeout, set_socket_timeout, socket_peercred};
use rustix::net::{AddressFamily, SocketAddrUnix, SocketFlags, SocketType, connect, socket_with};
use rustix::process::{Signal, getppid, set_parent_process_death_signal};
use signal_hook::consts::signal::{SIGHUP, SIGINT, SIGQUIT, SIGTERM, SIGTSTP};
use zeroize::Zeroize;

const SOCKET: &str = "/run/omaface.sock";
const SCAN_TIME: Duration = Duration::from_secs(20);
const CHOOSE_TIME: Duration = Duration::from_secs(125);
const HARD_TIME: Duration = Duration::from_secs(210);
const MAX_LINE: usize = 511;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Lane {
    Lock,
    Polkit,
    Login,
    SudoConsent,
}

impl Lane {
    fn parse(service: &str, consented: bool) -> Option<Self> {
        match (service, consented) {
            ("omaface-lock", false) => Some(Self::Lock),
            ("polkit-1", false) => Some(Self::Polkit),
            ("sddm", false) => Some(Self::Login),
            ("sudo", true) => Some(Self::SudoConsent),
            // Never authenticate a test or a sudo lane without the
            // conversation module's explicit opt-in.
            _ => None,
        }
    }
}

fn main() -> ExitCode {
    if verify().unwrap_or(false) {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn verify() -> Option<bool> {
    let parent = getppid();
    set_parent_process_death_signal(Some(Signal::TERM)).ok()?;
    if parent != getppid() {
        return Some(false);
    }
    let cancel = Arc::new(AtomicBool::new(false));
    for signal in [SIGTERM, SIGHUP, SIGINT, SIGQUIT, SIGTSTP] {
        signal_hook::flag::register(signal, Arc::clone(&cancel)).ok()?;
    }

    let mut args = env::args_os().skip(1);
    let consented = match (args.next(), args.next()) {
        (None, None) => false,
        (Some(arg), None) if arg == "--sudo-consented" => true,
        _ => return Some(false),
    };
    let user = env::var("PAM_USER").ok()?;
    let service = env::var("PAM_SERVICE").ok()?;
    let lane = Lane::parse(&service, consented)?;
    if !valid_user(&user)
        || env::var_os("PAM_TYPE").is_some_and(|kind| kind != "auth")
        || remote()
        || (lane == Lane::Login && password_was_typed(&io::stdin())?)
        || cancel.load(Ordering::Relaxed)
    {
        return Some(false);
    }

    let mut stream = connect_root().ok()?;
    let mut tty = if consented {
        // Errors other than no controlling terminal are a password fallback:
        // don't let a typed-ahead password echo during the face attempt.
        terminal::Quiet::open().ok()?
    } else {
        None
    };
    if cancel.load(Ordering::Relaxed) {
        return Some(false);
    }
    writeln!(stream, "VERIFY {user} {service}").ok()?;
    let accepted = wait_for_result(stream, lane, tty.as_ref(), &cancel)?;
    if cancel.load(Ordering::Relaxed) {
        return Some(false);
    }
    if accepted && let Some(tty) = tty.as_mut() {
        // If the password prompt will not run, typed-ahead input must not be
        // left for the next shell command. On a miss it stays for PAM.
        tty.discard_input().ok()?;
    }
    Some(accepted)
}

fn valid_user(user: &str) -> bool {
    !user.is_empty()
        && user.len() <= 64
        && !user.starts_with('.')
        && user
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_.-".contains(&b))
}

fn remote() -> bool {
    if ["PAM_RHOST", "SSH_CONNECTION", "SSH_TTY"]
        .iter()
        .any(|name| env::var_os(name).is_some_and(|value| !value.is_empty()))
    {
        return true;
    }
    let mut parent = getppid().map_or(0, |pid| pid.as_raw_pid());
    for _ in 0..64 {
        if parent <= 1 {
            break;
        }
        let Ok(stat) = std::fs::read_to_string(format!("/proc/{parent}/stat")) else {
            break;
        };
        let Some((open, close)) = stat.find('(').zip(stat.rfind(')')) else {
            break;
        };
        let Some(command) = stat.get(open + 1..close) else {
            break;
        };
        if matches!(
            command,
            "sshd" | "mosh-server" | "tailscaled" | "telnetd" | "in.telnetd"
        ) || command.starts_with("sshd-")
        {
            return true;
        }
        let Some(pid) = stat[close + 1..]
            .split_whitespace()
            .nth(1)
            .and_then(|p| p.parse().ok())
        else {
            break;
        };
        parent = pid;
    }
    false
}

fn password_was_typed(fd: &impl std::os::fd::AsFd) -> Option<bool> {
    let mut events = [PollFd::new(fd, PollFlags::IN)];
    if poll(
        &mut events,
        Some(&Timespec {
            tv_sec: 0,
            tv_nsec: 300_000_000,
        }),
    )
    .ok()?
        == 0
    {
        return Some(false);
    }
    // pam_exec supplies a bounded token in a pipe, not the real password
    // conversation. Closing this descriptor doesn't clear PAM_AUTHTOK.
    let mut token = [0u8; 512];
    let typed = rustix::io::read(fd, &mut token[..])
        .ok()
        .map(|n| token[..n].iter().any(|b| !matches!(b, 0 | b'\n')));
    token.zeroize();
    typed
}

fn connect_root() -> io::Result<UnixStream> {
    let fd = socket_with(
        AddressFamily::UNIX,
        SocketType::STREAM,
        SocketFlags::CLOEXEC,
        None,
    )?;
    let timeout = Some(Duration::from_secs(1));
    set_socket_timeout(&fd, Timeout::Send, timeout)?;
    set_socket_timeout(&fd, Timeout::Recv, timeout)?;
    connect(&fd, &SocketAddrUnix::new(SOCKET)?)?;
    check_root_peer(&fd)?;
    Ok(fd.into())
}

fn check_root_peer(fd: &impl std::os::fd::AsFd) -> io::Result<()> {
    if !socket_peercred(fd)?.uid.is_root() {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "not a root service",
        ));
    }
    Ok(())
}

fn wait_for_result(
    stream: UnixStream,
    lane: Lane,
    tty: Option<&terminal::Quiet>,
    cancel: &AtomicBool,
) -> Option<bool> {
    let mut reader = BufReader::new(stream);
    let mut line = Vec::with_capacity(MAX_LINE);
    let hard = Instant::now() + HARD_TIME;
    let mut deadline = Instant::now() + SCAN_TIME;
    let mut chose_face = false;
    let mut showed_attention = false;
    let mut showed_nomatch = false;
    loop {
        read_line(&mut reader, &mut line, deadline.min(hard), cancel)?;
        if let Some(result) = line.strip_prefix(b"RESULT ") {
            let accepted = result == b"ok";
            if let Some(tty) = tty {
                let message = match result {
                    b"ok" => "recognized",
                    b"fail" => "not recognized",
                    b"busy" => "camera busy",
                    b"attention" => "eyes closed or not on the screen",
                    b"timeout" => "no face found",
                    b"locked-out" => "too many attempts, use your password",
                    _ => "using your password",
                };
                tty.say(message);
            }
            return Some(accepted);
        }
        if line == b"STATUS choose" {
            match lane {
                Lane::SudoConsent if !chose_face => {
                    reader.get_mut().write_all(b"CHOICE face\n").ok()?;
                    chose_face = true;
                    deadline = Instant::now() + SCAN_TIME;
                }
                Lane::Polkit => deadline = Instant::now() + CHOOSE_TIME,
                _ => return Some(false),
            }
            continue;
        }
        if line.starts_with(b"STATUS turn-") {
            deadline = Instant::now() + SCAN_TIME;
        }
        if let Some(tty) = tty {
            let message = match line.as_slice() {
                b"STATUS scanning" => "look at the screen…",
                b"STATUS turn-left" => "turn your head to the left…",
                b"STATUS turn-right" => "turn your head to the right…",
                b"STATUS turn-back" => "now face the camera again…",
                b"STATUS attention" if !showed_attention => {
                    showed_attention = true;
                    "open your eyes and look at the screen…"
                }
                b"STATUS nomatch" if !showed_nomatch => {
                    showed_nomatch = true;
                    "not recognized yet…"
                }
                _ => continue,
            };
            tty.say(message);
        }
    }
}

fn read_line(
    reader: &mut BufReader<UnixStream>,
    line: &mut Vec<u8>,
    deadline: Instant,
    cancel: &AtomicBool,
) -> Option<()> {
    line.clear();
    loop {
        let left = deadline.checked_duration_since(Instant::now())?;
        if cancel.load(Ordering::Relaxed) {
            return None;
        }
        if reader.buffer().is_empty() {
            let mut events = [PollFd::new(reader.get_ref(), PollFlags::IN)];
            let tick = Timespec::try_from(left.min(Duration::from_millis(150))).ok()?;
            match poll(&mut events, Some(&tick)) {
                Ok(0) | Err(rustix::io::Errno::INTR) => continue,
                Ok(_) => {}
                Err(_) => return None,
            }
        }
        // Bound both frame size and the time for a peer who dribbles bytes.
        let mut limited = (&mut *reader).take((MAX_LINE + 1 - line.len()) as u64);
        let mut chunk = limited.fill_buf().ok()?;
        if chunk.is_empty() {
            return None;
        }
        let end = chunk.iter().position(|&b| b == b'\n');
        if let Some(end) = end {
            chunk = &chunk[..end];
        }
        let n = chunk.len();
        line.extend_from_slice(chunk);
        limited.consume(n + usize::from(end.is_some()));
        if line.len() > MAX_LINE || line.contains(&0) {
            return None;
        }
        if end.is_some() {
            return Some(());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diagnostic_is_not_an_authentication_lane() {
        assert!(Lane::parse("omaface-test", false).is_none());
        assert!(Lane::parse("sudo", false).is_none());
        assert!(Lane::parse("sudo", true).is_some());
    }

    #[test]
    fn peer_must_have_root_credentials() -> io::Result<()> {
        let (client, _peer) = UnixStream::pair()?;
        assert_eq!(
            check_root_peer(&client).is_ok(),
            rustix::process::geteuid().is_root()
        );
        Ok(())
    }

    #[test]
    fn malformed_or_oversize_reply_cannot_be_a_grant() -> io::Result<()> {
        let (client, mut peer) = UnixStream::pair()?;
        peer.write_all(&vec![b'x'; MAX_LINE + 1])?;
        peer.write_all(b"\nRESULT ok\n")?;
        assert_ne!(
            wait_for_result(client, Lane::Lock, None, &AtomicBool::new(false)),
            Some(true)
        );
        Ok(())
    }

    #[test]
    fn cancelled_client_does_not_accept_even_a_complete_reply() -> io::Result<()> {
        let (client, mut peer) = UnixStream::pair()?;
        peer.write_all(b"RESULT ok\n")?;
        assert_ne!(
            wait_for_result(client, Lane::Lock, None, &AtomicBool::new(true)),
            Some(true)
        );
        Ok(())
    }
}
