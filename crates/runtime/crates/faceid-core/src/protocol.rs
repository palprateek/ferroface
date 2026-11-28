//! The line protocol between the PAM helper and the scanner service.
//!
//! One request per connection, then a stream of `STATUS`/`RESULT` lines.
//! It is intentionally newline-delimited ASCII: no JSON parser in the
//! `pam_exec` helper, and the whole exchange is readable in `strace`.

use crate::{Error, Result};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Request {
    Verify {
        user: String,
        service: String,
    },
    Test {
        user: String,
    },
    Enroll {
        user: String,
        label: String,
    },
    Choose(Choice),
    Cancel,
    Status,
    /// Clear the lockout for the socket peer's uid. There is deliberately no
    /// user argument: the kernel-provided peer identity is the only one that
    /// counts.
    Reset,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Choice {
    Face,
    Password,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Status {
    Choose,
    /// The camera stayed dark during an ask-first prompt. Not a verdict: the
    /// shutter may still be closed, so the scanner waits for another choice
    /// instead of ending the PAM conversation.
    Covered,
    Scanning,
    Attention,
    NoMatch,
    /// A second face large enough to be the person at the camera was scored
    /// and did not match. Matching pauses for a second so a stranger who
    /// flickers out of the detector cannot hand the run to the owner behind
    /// them. Stable token, no user data.
    Stranger,
    /// A frame was rejected by a physical liveness check. The reason is a
    /// short stable token (`lit-surround`, `static-frame`, ...) so a trace
    /// explains a silent failed scan instead of leaving only `RESULT fail`.
    Liveness(String),
    TurnLeft,
    TurnRight,
    TurnCentre,
    /// A per-lane policy refused the match: the face is good enough to open
    /// the lock screen but not to approve this privileged action. The lane
    /// and reason are stable tokens, never user data.
    Policy {
        lane: String,
        reason: String,
    },
    Score(i32), // similarity * 1000, so no floats on the wire
    /// A per-frame diagnostic observation, never used for a grant.
    DiagnosticScore {
        score: i32,
        width: u32,
        attention: String,
        live: i32,
    },
    /// Real-class probability from the RGB anti-spoofing model, * 1000.
    /// Diagnostic: a low value also emits `STATUS liveness pad`.
    Pad(i32),
    Frame {
        seen: u32,
        matched: u32,
    },
    /// Enrollment guidance: which pose was just seen and how many of the
    /// five have been covered. Tokens only; the UI supplies the words.
    Enroll {
        pose: String,
        filled: u32,
        total: u32,
    },
    /// A short enrollment hint (`closer`, `hold-still`), never user data.
    Hint(String),
    /// Where the face is, in permille of the frame. Enrollment-only guidance
    /// for the TTY braille preview; never part of a verdict.
    Preview {
        x: u32,
        y: u32,
        w: u32,
        h: u32,
    },
    /// Low-resolution enrollment-only preview; never template or match data.
    EnrollArt {
        face: bool,
        rows: Vec<String>,
    },
    CandidateEnroll {
        face: bool,
        filled: u32,
        frontal: u32,
        hint: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Verdict {
    Ok,
    Fail,
    Timeout,
    Attention,
    /// The face matched at the convenience threshold but the lane's step-up
    /// policy requires the password. `pam_exec` treats this exactly like a
    /// miss, so the password prompt follows immediately.
    StepUp,
    NoTemplate,
    LockedOut,
    Busy,
    Unavailable(String),
    ChooseTimeout,
    Cancelled,
    Disabled,
    Enrolled,
}

impl Status {
    pub fn wire(&self) -> String {
        match self {
            Self::Choose => "STATUS choose".into(),
            Self::Covered => "STATUS covered".into(),
            Self::Scanning => "STATUS scanning".into(),
            Self::Attention => "STATUS attention".into(),
            Self::NoMatch => "STATUS nomatch".into(),
            Self::Stranger => "STATUS stranger".into(),
            Self::Liveness(reason) => format!("STATUS liveness {reason}"),
            Self::TurnLeft => "STATUS turn-left".into(),
            Self::TurnRight => "STATUS turn-right".into(),
            Self::TurnCentre => "STATUS turn-centre".into(),
            Self::Policy { lane, reason } => format!("STATUS policy {lane} {reason}"),
            Self::Score(v) => format!("STATUS score {v}"),
            Self::DiagnosticScore {
                score,
                width,
                attention,
                live,
            } => {
                format!("STATUS diagnostic-score {score} {width} {attention} {live}")
            }
            Self::Pad(v) => format!("STATUS pad {v}"),
            Self::Frame { seen, matched } => format!("STATUS frame {seen} {matched}"),
            Self::Enroll {
                pose,
                filled,
                total,
            } => {
                format!("STATUS enroll {pose} {filled} {total}")
            }
            Self::Hint(hint) => format!("STATUS hint {hint}"),
            Self::Preview { x, y, w, h } => format!("STATUS preview {x} {y} {w} {h}"),
            Self::EnrollArt { face, rows } => {
                format!("STATUS preview-art {} {}", u8::from(*face), rows.join("|"))
            }
            Self::CandidateEnroll {
                face,
                filled,
                frontal,
                hint,
            } => {
                format!(
                    "STATUS candidate-enroll {} {filled} {frontal} {hint}",
                    u8::from(*face)
                )
            }
        }
    }
}

impl Verdict {
    pub fn wire(&self) -> String {
        let word = match self {
            Self::Ok => "ok",
            Self::Fail => "fail",
            Self::Timeout => "timeout",
            Self::Attention => "attention",
            Self::StepUp => "step-up",
            Self::NoTemplate => "no-template",
            Self::LockedOut => "locked-out",
            Self::Busy => "busy",
            Self::Unavailable(detail) => return format!("RESULT unavailable {detail}"),
            Self::ChooseTimeout => "timeout-choose",
            Self::Cancelled => "cancelled",
            Self::Disabled => "disabled",
            Self::Enrolled => "enrolled",
        };
        format!("RESULT {word}")
    }

    /// Only `Ok` makes `pam_exec` return success. Everything else falls
    /// through to the password, which is the entire security contract.
    pub fn is_success(&self) -> bool {
        matches!(self, Self::Ok)
    }
}

impl Request {
    pub fn parse(line: &str) -> Result<Self> {
        let line = line.trim();
        let mut parts = line.split_whitespace();
        let verb = parts.next().unwrap_or("");
        let mut arg = |n: &str| -> Result<String> {
            let v = parts
                .next()
                .ok_or_else(|| Error::Protocol(format!("{n}: missing argument")))?;
            if v.is_empty()
                || v.len() > 64
                || !v
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.' | b'@'))
            {
                return Err(Error::Protocol(format!("{n}: invalid argument {v:?}")));
            }
            Ok(v.to_string())
        };
        let req = match verb {
            "VERIFY" => Self::Verify {
                user: arg("VERIFY user")?,
                service: arg("VERIFY service")?,
            },
            "TEST" => Self::Test {
                user: arg("TEST user")?,
            },
            "ENROLL" => Self::Enroll {
                user: arg("ENROLL user")?,
                label: arg("ENROLL label")?,
            },
            "CHOICE" => match arg("CHOICE")?.as_str() {
                "face" => Self::Choose(Choice::Face),
                "password" => Self::Choose(Choice::Password),
                _ => return Err(Error::Protocol("CHOICE must be face or password".into())),
            },
            "CANCEL" => Self::Cancel,
            "STATUS" => Self::Status,
            "RESET" => Self::Reset,
            _ => return Err(Error::Protocol(format!("unknown request {verb:?}"))),
        };
        if parts.next().is_some() {
            return Err(Error::Protocol("trailing arguments".into()));
        }
        Ok(req)
    }

    pub fn wire(&self) -> String {
        match self {
            Self::Verify { user, service } => format!("VERIFY {user} {service}\n"),
            Self::Test { user } => format!("TEST {user}\n"),
            Self::Enroll { user, label } => format!("ENROLL {user} {label}\n"),
            Self::Choose(Choice::Face) => "CHOICE face\n".into(),
            Self::Choose(Choice::Password) => "CHOICE password\n".into(),
            Self::Cancel => "CANCEL\n".into(),
            Self::Status => "STATUS\n".into(),
            Self::Reset => "RESET\n".into(),
        }
    }
}

/// Parse a line from the scanner. Returns `Some(status)` / `Some(verdict)`
/// through the same enum so callers cannot forget to handle a `RESULT`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Reply {
    Status(Status),
    Verdict(Verdict),
}

impl Reply {
    pub fn parse(line: &str) -> Result<Self> {
        let line = line.trim();
        if let Some(rest) = line.strip_prefix("RESULT ") {
            let mut bits = rest.splitn(2, ' ');
            let word = bits.next().unwrap_or("");
            let detail = bits.next().unwrap_or("").to_string();
            let verdict = match word {
                "ok" => Verdict::Ok,
                "fail" => Verdict::Fail,
                "timeout" => Verdict::Timeout,
                "attention" => Verdict::Attention,
                "step-up" => Verdict::StepUp,
                "no-template" => Verdict::NoTemplate,
                "locked-out" => Verdict::LockedOut,
                "busy" => Verdict::Busy,
                "unavailable" => Verdict::Unavailable(detail),
                "timeout-choose" => Verdict::ChooseTimeout,
                "cancelled" => Verdict::Cancelled,
                "disabled" => Verdict::Disabled,
                "enrolled" => Verdict::Enrolled,
                _ => return Err(Error::Protocol(format!("unknown verdict {word:?}"))),
            };
            return Ok(Self::Verdict(verdict));
        }
        let status = match line {
            "STATUS choose" => Status::Choose,
            "STATUS covered" => Status::Covered,
            "STATUS scanning" => Status::Scanning,
            "STATUS attention" => Status::Attention,
            "STATUS nomatch" => Status::NoMatch,
            "STATUS stranger" => Status::Stranger,
            "STATUS turn-left" => Status::TurnLeft,
            "STATUS turn-right" => Status::TurnRight,
            "STATUS turn-centre" => Status::TurnCentre,
            _ if line.starts_with("STATUS liveness ") => {
                let reason = &line["STATUS liveness ".len()..];
                if reason.is_empty()
                    || reason.len() > 32
                    || !reason.bytes().all(|b| b.is_ascii_lowercase() || b == b'-')
                {
                    return Err(Error::Protocol("bad liveness reason".into()));
                }
                Status::Liveness(reason.to_string())
            }
            _ if line.starts_with("STATUS policy ") => {
                let rest = &line["STATUS policy ".len()..];
                let mut parts = rest.split_whitespace();
                let lane = parts.next().unwrap_or("");
                let reason = parts.next().unwrap_or("");
                let token = |s: &str, max: usize| {
                    !s.is_empty()
                        && s.len() <= max
                        && s.bytes().all(|b| b.is_ascii_lowercase() || b == b'-')
                };
                if !token(lane, 16) || !token(reason, 32) || parts.next().is_some() {
                    return Err(Error::Protocol("bad policy status".into()));
                }
                Status::Policy {
                    lane: lane.to_string(),
                    reason: reason.to_string(),
                }
            }
            _ if line.starts_with("STATUS enroll ") => {
                let rest = &line["STATUS enroll ".len()..];
                let mut parts = rest.split_whitespace();
                let pose = parts.next().unwrap_or("");
                let filled: u32 = parts.next().unwrap_or("").parse().unwrap_or(u32::MAX);
                let total: u32 = parts.next().unwrap_or("").parse().unwrap_or(u32::MAX);
                let known = matches!(pose, "centre" | "left" | "right" | "up" | "down");
                if !known || filled > total || total != 5 || parts.next().is_some() {
                    return Err(Error::Protocol("bad enroll status".into()));
                }
                Status::Enroll {
                    pose: pose.to_string(),
                    filled,
                    total,
                }
            }
            _ if line.starts_with("STATUS hint ") => {
                let hint = &line["STATUS hint ".len()..];
                let token = |s: &str| {
                    !s.is_empty()
                        && s.len() <= 24
                        && s.bytes().all(|b| b.is_ascii_lowercase() || b == b'-')
                };
                if !token(hint) {
                    return Err(Error::Protocol("bad hint".into()));
                }
                Status::Hint(hint.to_string())
            }
            _ if line.starts_with("STATUS candidate-enroll ") => {
                let bad = || Error::Protocol("bad candidate enrollment status".into());
                let mut fields = line["STATUS candidate-enroll ".len()..].splitn(4, ' ');
                let face = match fields.next() {
                    Some("0") => false,
                    Some("1") => true,
                    _ => return Err(bad()),
                };
                let filled = fields
                    .next()
                    .and_then(|v| v.parse::<u32>().ok())
                    .ok_or_else(bad)?;
                let frontal = fields
                    .next()
                    .and_then(|v| v.parse::<u32>().ok())
                    .ok_or_else(bad)?;
                let hint = fields.next().ok_or_else(bad)?;
                if filled >= (1 << 24)
                    || frontal > 32
                    || hint.len() > 80
                    || hint.is_empty()
                    || hint.chars().any(char::is_control)
                {
                    return Err(bad());
                }
                Status::CandidateEnroll {
                    face,
                    filled,
                    frontal,
                    hint: hint.to_owned(),
                }
            }
            _ if line.starts_with("STATUS preview-art ") => {
                let bad = || Error::Protocol("bad preview art".into());
                let (face, art) = line["STATUS preview-art ".len()..]
                    .split_once(' ')
                    .ok_or_else(bad)?;
                let rows = art.split('|').collect::<Vec<_>>();
                if !matches!(face, "0" | "1")
                    || rows.len() != 12
                    || rows.iter().any(|row| {
                        row.chars().count() != 30
                            || !row.chars().all(|c| ('\u{2800}'..='\u{28ff}').contains(&c))
                    })
                {
                    return Err(bad());
                }
                Status::EnrollArt {
                    face: face == "1",
                    rows: rows.into_iter().map(str::to_owned).collect(),
                }
            }
            _ if line.starts_with("STATUS preview ") => {
                let nums: Vec<&str> = line["STATUS preview ".len()..].split_whitespace().collect();
                if nums.len() != 4 {
                    return Err(Error::Protocol("bad preview status".into()));
                }
                let mut v = [0u32; 4];
                for (i, n) in nums.iter().enumerate() {
                    v[i] = n
                        .parse()
                        .map_err(|_| Error::Protocol("bad preview status".into()))?;
                    if v[i] > 1000 {
                        return Err(Error::Protocol("bad preview status".into()));
                    }
                }
                if v[2] == 0 || v[3] == 0 {
                    return Err(Error::Protocol("bad preview status".into()));
                }
                Status::Preview {
                    x: v[0],
                    y: v[1],
                    w: v[2],
                    h: v[3],
                }
            }
            _ if line.starts_with("STATUS score ") => {
                let n: i32 = line["STATUS score ".len()..]
                    .parse()
                    .map_err(|_| Error::Protocol("bad score".into()))?;
                Status::Score(n)
            }
            _ if line.starts_with("STATUS pad ") => {
                let n: i32 = line["STATUS pad ".len()..]
                    .parse()
                    .map_err(|_| Error::Protocol("bad pad score".into()))?;
                Status::Pad(n)
            }
            _ if line.starts_with("STATUS diagnostic-score ") => {
                let mut parts = line["STATUS diagnostic-score ".len()..].split_ascii_whitespace();
                let bad = || Error::Protocol("bad diagnostic score".into());
                let score: i32 = parts.next().ok_or_else(bad)?.parse().map_err(|_| bad())?;
                let width: u32 = parts.next().ok_or_else(bad)?.parse().map_err(|_| bad())?;
                let attention = parts.next().ok_or_else(bad)?;
                let live: i32 = parts.next().ok_or_else(bad)?.parse().map_err(|_| bad())?;
                if !(-1000..=1000).contains(&score)
                    || width == 0
                    || !matches!(attention, "off" | "ok" | "eyes" | "away" | "unknown")
                    || (live != -1000 && !(0..=1000).contains(&live))
                    || parts.next().is_some()
                {
                    return Err(bad());
                }
                Status::DiagnosticScore {
                    score,
                    width,
                    attention: attention.into(),
                    live,
                }
            }
            _ if line.starts_with("STATUS frame ") => {
                let nums: Vec<&str> = line["STATUS frame ".len()..].split_whitespace().collect();
                if nums.len() != 2 {
                    return Err(Error::Protocol("bad frame status".into()));
                }
                Status::Frame {
                    seen: nums[0]
                        .parse()
                        .map_err(|_| Error::Protocol("bad frame seen".into()))?,
                    matched: nums[1]
                        .parse()
                        .map_err(|_| Error::Protocol("bad frame matched".into()))?,
                }
            }
            _ => return Err(Error::Protocol(format!("unknown status {line:?}"))),
        };
        Ok(Self::Status(status))
    }

    pub fn wire(&self) -> String {
        match self {
            Self::Status(s) => s.wire(),
            Self::Verdict(v) => v.wire(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_round_trip() {
        let r = Request::Verify {
            user: "prateek".into(),
            service: "sudo".into(),
        };
        assert_eq!(Request::parse("VERIFY prateek sudo").unwrap(), r);
        assert_eq!(r.wire(), "VERIFY prateek sudo\n");
        assert_eq!(
            Request::parse("CHOICE face").unwrap(),
            Request::Choose(Choice::Face)
        );
        assert_eq!(Request::parse("RESET").unwrap(), Request::Reset);
        assert_eq!(Request::Reset.wire(), "RESET\n");
        assert!(
            Request::parse("RESET somebody").is_err(),
            "no user argument"
        );
    }

    #[test]
    fn rejects_injection_and_trailing_junk() {
        assert!(Request::parse("VERIFY root sudo extra").is_err());
        assert!(Request::parse("VERIFY $(whoami) sudo").is_err());
        assert!(Request::parse("VERIFY \"bad\\nuser\" sudo").is_err());
        assert!(Request::parse("VERIFY bad\nuser sudo").is_err());
        assert!(Request::parse("VERIFY  sudo").is_err());
        assert!(Request::parse("CHOICE maybe").is_err());
        assert!(Request::parse("WIPE /var/lib").is_err());
    }

    #[test]
    fn verdicts_round_trip() {
        for v in [
            Verdict::Ok,
            Verdict::Fail,
            Verdict::Timeout,
            Verdict::Attention,
            Verdict::StepUp,
            Verdict::LockedOut,
            Verdict::ChooseTimeout,
            Verdict::Unavailable("lid-closed".into()),
        ] {
            assert_eq!(Reply::parse(&v.wire()).unwrap(), Reply::Verdict(v.clone()));
        }
        assert!(Verdict::Ok.is_success());
        assert!(!Verdict::StepUp.is_success());
        assert!(!Verdict::Unavailable("camera".into()).is_success());
    }

    #[test]
    fn statuses_round_trip() {
        for s in [
            Status::Choose,
            Status::Covered,
            Status::Scanning,
            Status::Score(618),
            Status::Pad(934),
            Status::Stranger,
            Status::Frame {
                seen: 3,
                matched: 2,
            },
            Status::Liveness("lit-surround".into()),
            Status::Policy {
                lane: "sudo".into(),
                reason: "threshold".into(),
            },
            Status::Enroll {
                pose: "left".into(),
                filled: 2,
                total: 5,
            },
            Status::Hint("closer".into()),
            Status::Preview {
                x: 400,
                y: 300,
                w: 200,
                h: 400,
            },
        ] {
            assert_eq!(Reply::parse(&s.wire()).unwrap(), Reply::Status(s));
        }
        assert!(Reply::parse("STATUS liveness ").is_err());
        assert!(Reply::parse("STATUS liveness LIT").is_err());
        assert!(Reply::parse("STATUS pad nine").is_err());
        assert!(Reply::parse("STATUS policy sudo").is_err());
        assert!(Reply::parse("STATUS policy SUDO threshold").is_err());
        assert!(Reply::parse("STATUS enroll middle 1 5").is_err());
        assert!(Reply::parse("STATUS enroll left 6 5").is_err());
        assert!(Reply::parse("STATUS enroll left 1 4").is_err());
        assert!(Reply::parse("STATUS hint Move Closer").is_err());
        assert!(Reply::parse("STATUS preview 0 0 0 100").is_err());
        assert!(Reply::parse("STATUS preview 0 0 100").is_err());
        assert!(Reply::parse("STATUS preview 1001 0 10 10").is_err());
        assert!(Reply::parse("STATUS preview a b c d").is_err());
    }

    #[test]
    fn parsers_never_panic_on_hostile_input() {
        let mut seed = 0x5eed_1234u64;
        for _ in 0..4000 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let len = (seed >> 33) as usize % 128;
            let line: String = (0..len)
                .map(|i| {
                    let b = ((seed >> ((i % 8) * 8)) & 0xff) as u8;
                    char::from(b.clamp(0x20, 0x7e))
                })
                .collect();
            let _ = Request::parse(&line);
            let _ = Reply::parse(&line);
        }
        // A huge argument is rejected, not truncated into a valid request.
        let huge = format!("VERIFY {} lock", "a".repeat(4096));
        assert!(Request::parse(&huge).is_err());
    }
}
