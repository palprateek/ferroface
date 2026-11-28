//! Client for the legacy Omafaze diagnostic and consent socket. This never
//! implements an authentication decision; the service owns every verdict.

use std::collections::BTreeSet;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::os::unix::net::UnixStream;
use std::time::Duration;

use rustix::net::sockopt::{Timeout, set_socket_timeout};
use rustix::net::{AddressFamily, SocketAddrUnix, SocketFlags, SocketType, connect, socket_with};

use super::{CliResult, id_name, service_active};

const SOCKET: &str = "/run/omafaze.sock";
const MAX_LINE: u64 = 4096;

fn call(request: &[u8], timeout: Duration) -> io::Result<BufReader<UnixStream>> {
    let fd = socket_with(
        AddressFamily::UNIX,
        SocketType::STREAM,
        SocketFlags::CLOEXEC,
        None,
    )?;
    set_socket_timeout(&fd, Timeout::Send, Some(timeout))?;
    set_socket_timeout(&fd, Timeout::Recv, Some(timeout))?;
    connect(&fd, &SocketAddrUnix::new(SOCKET)?)?;
    let mut stream = UnixStream::from(fd);
    stream.write_all(request)?;
    Ok(BufReader::new(stream))
}

fn next_line(reader: &mut impl BufRead, buf: &mut Vec<u8>) -> io::Result<bool> {
    buf.clear();
    let count = reader.take(MAX_LINE + 1).read_until(b'\n', buf)?;
    if count as u64 > MAX_LINE {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "omafaze socket line too long",
        ));
    }
    Ok(buf.last() == Some(&b'\n'))
}

fn socket_error(error: io::Error) -> String {
    format!("cannot read Omafaze service: {error}")
}

pub(super) fn send_choice(request: &[u8]) -> CliResult {
    let mut reader = call(request, Duration::from_secs(5)).map_err(socket_error)?;
    let mut line = Vec::new();
    Ok(next_line(&mut reader, &mut line).map_err(socket_error)?
        && String::from_utf8_lossy(&line).trim() == "RESULT ok")
}

fn result_message(result: &str, detail: &str) -> String {
    match (result, detail) {
        ("fail", "liveness spoof") => {
            "Recognized, but it did not look like a live face (a photo or a screen?)".into()
        }
        ("fail", detail) if detail.starts_with("liveness") => {
            let action = match detail.split_whitespace().last() {
                Some("wrong") => "moved the wrong way",
                Some("slow") => "did not follow in time",
                Some("early") => "moved before being asked",
                Some("lost") => "the face left the camera or was swapped",
                Some("identity") => "a different face turned back",
                _ => detail,
            };
            format!("Recognized, but the head-turn check failed: {action}")
        }
        ("timeout", "unsettled") => {
            "Recognized, but you did not face the camera long enough to be asked".into()
        }
        ("timeout", "crowd") => "More than one face in view".into(),
        ("unavailable", detail) if detail.starts_with("not-enrolled") => {
            if detail.contains("no-face-seen") {
                "No face enrolled yet (and none seen by the camera)".into()
            } else {
                "Camera works, but no face is enrolled yet".into()
            }
        }
        ("unavailable", "lid-closed") => "Lid is closed".into(),
        ("unavailable", "camera") => "Camera unavailable".into(),
        ("unavailable", "no-camera") => "No IR camera found".into(),
        ("fail", _) => "Not recognized".into(),
        ("timeout", _) => "No face found".into(),
        ("locked-out", _) => "Paused after too many attempts".into(),
        ("busy", _) => "Camera busy".into(),
        ("disabled", _) => "Omafaze is off".into(),
        ("attention", _) => "Recognized, but your eyes were closed or not on the screen".into(),
        (_, "") => result.into(),
        (_, detail) => format!("{result} {detail}"),
    }
}

fn eyes_description(attention: &str) -> &str {
    match attention {
        "ok" => "paying attention",
        "eyes" => "eyes closed",
        "away" => "looking away from the screen",
        "head" => "head turned or tilted away",
        "off" => "attention off",
        other => other,
    }
}

fn number(text: &str) -> Option<f64> {
    text.parse::<f64>().ok().filter(|value| value.is_finite())
}

fn emit(out: &mut impl Write, line: &str) -> Result<(), String> {
    writeln!(out, "{line}")
        .and_then(|_| out.flush())
        .map_err(|error| format!("cannot write scan output: {error}"))
}

pub(super) fn test(as_json: bool) -> CliResult {
    if !service_active() {
        return Err("service not running (omafaze doctor)".into());
    }
    let user = id_name()?;
    if user.chars().any(char::is_whitespace) {
        return Err("invalid user name for the Omafaze service".into());
    }
    let mut reader = call(
        format!("VERIFY {user} omafaze-test\n").as_bytes(),
        Duration::from_secs(20),
    )
    .map_err(socket_error)?;
    stream_test(&mut reader, &mut io::stdout().lock(), as_json)
}

fn stream_test(reader: &mut impl BufRead, out: &mut impl Write, as_json: bool) -> CliResult {
    if !as_json {
        emit(out, "Look at the screen…")?;
    }
    let mut best: Option<f64> = None;
    let mut seen = BTreeSet::new();
    let mut line = Vec::new();
    loop {
        match next_line(reader, &mut line) {
            Ok(true) => {}
            Ok(false) => return Ok(false),
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
                ) =>
            {
                return Ok(false);
            }
            Err(e) => return Err(socket_error(e)),
        }
        let raw = String::from_utf8_lossy(&line);
        let parts: Vec<_> = raw.split_whitespace().collect();
        match parts.as_slice() {
            ["STATUS", state, ..] => {
                if as_json {
                    let state = serde_json::json!(state);
                    emit(out, &format!(r#"{{"type": "status", "state": {state}}}"#))?;
                } else {
                    let instruction = match *state {
                        "turn-left" => "  <- turn your head LEFT",
                        "turn-right" => "  turn your head RIGHT ->",
                        "turn-back" => "  face the camera again",
                        _ => continue,
                    };
                    emit(out, instruction)?;
                }
            }
            ["SCORE", score, ..] => {
                let score = number(score).ok_or("invalid score from Omafaze service")?;
                let attention = match parts.get(4..6) {
                    Some(["attention", word]) => *word,
                    _ => "off",
                };
                let live = match parts.get(6..8) {
                    Some(["live", value]) => {
                        number(value).ok_or("invalid liveness score from Omafaze service")?
                    }
                    _ => -1.0,
                };
                best = Some(best.map_or(score, |old| old.max(score)));
                seen.insert(attention.to_owned());
                if as_json {
                    let score = serde_json::json!(score);
                    let attention = serde_json::json!(attention);
                    let live = serde_json::json!(live);
                    emit(
                        out,
                        &format!(
                            r#"{{"type": "score", "score": {score}, "attention": {attention}, "live": {live}}}"#
                        ),
                    )?;
                } else {
                    let live = if live >= 0.0 {
                        format!("   real face {live:.2}")
                    } else {
                        String::new()
                    };
                    emit(
                        out,
                        &format!("  score {score:.3}   {}{live}", eyes_description(attention)),
                    )?;
                }
            }
            ["RESULT", result, detail @ ..] => {
                let ok = *result == "ok";
                let message = result_message(result, &detail.join(" "));
                if as_json {
                    let result = serde_json::json!(result);
                    let best = serde_json::json!(best);
                    let message = serde_json::json!(message);
                    let attention = seen
                        .iter()
                        .map(|value| serde_json::json!(value).to_string())
                        .collect::<Vec<_>>()
                        .join(", ");
                    emit(
                        out,
                        &format!(
                            r#"{{"type": "result", "result": {result}, "score": {best}, "message": {message}, "attention": [{attention}]}}"#
                        ),
                    )?;
                } else {
                    let summary = if ok { "Recognized" } else { &message };
                    let best =
                        best.map_or_else(String::new, |score| format!("  (best {score:.3})"));
                    emit(out, &format!("{summary}{best}"))?;
                }
                return Ok(ok);
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_success_without_a_complete_result() {
        let mut bytes = &b"STATUS scanning\nRESULT ok"[..];
        assert!(!stream_test(&mut bytes, &mut Vec::new(), true).unwrap());
    }

    #[test]
    fn rejects_oversize_lines() {
        let line = vec![b'x'; MAX_LINE as usize + 1];
        assert!(stream_test(&mut line.as_slice(), &mut Vec::new(), true).is_err());
    }
}
