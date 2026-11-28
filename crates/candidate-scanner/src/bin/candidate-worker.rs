//! Unprivileged candidate verification worker. The first stdin line is a
//! broker snapshot; subsequent lines are control messages on the same pipe.

use faceid_core::config::Config as CameraConfig;
use omaface_candidate_scanner::camera::{Source, V4lCapture};
use omaface_candidate_scanner::{
    Channel, Control, Error, Event, Stop, enroll, verify, verify_with_mesh_eyes,
};
use omaface_original_attention::{GazeAxis, Verdict, gaze_axes};
use omaface_original_enrollment::Gallery;
use omaface_original_frame::Format;
use omaface_original_verify::{Camera, Config};
use std::io::{self, BufRead, Read, Write};
use std::path::Path;
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::time::Duration;

const MAX_SNAPSHOT: u64 = 1024 * 1024;

struct BrokerPipe(Receiver<Control>);

impl Channel for BrokerPipe {
    fn poll(&mut self) -> Control {
        match self.0.try_recv() {
            Ok(control) => control,
            Err(TryRecvError::Empty) => Control::Continue,
            Err(TryRecvError::Disconnected) => Control::Cancel,
        }
    }

    fn update(&mut self, event: Event) -> io::Result<()> {
        let mut out = io::stdout().lock();
        match event {
            Event::Verify(update) => {
                if let Some(status) = update.status {
                    writeln!(out, "STATUS {status:?}")?;
                }
                if let Some(d) = update.diagnostic {
                    write!(
                        out,
                        "SCORE {:.3} width {:.0} attention {:?} live {:.2} gaze {:.0} {:.0} eyes {:.2}",
                        d.score,
                        d.width,
                        d.attention,
                        d.live.unwrap_or(-1.0),
                        d.gaze[0],
                        d.gaze[1],
                        d.eyes
                    )?;
                    if d.attention == Some(Verdict::GazeAway) {
                        write!(out, " gaze_axes")?;
                        for axis in gaze_axes(d.gaze).into_iter().flatten() {
                            let token = match axis {
                                GazeAxis::NegativeYaw => "yaw-",
                                GazeAxis::PositiveYaw => "yaw+",
                                GazeAxis::PitchDown => "pitch-down",
                                GazeAxis::PitchUp => "pitch-up",
                            };
                            write!(out, " {token}")?;
                        }
                    }
                    writeln!(out)?;
                }
            }
            Event::Enroll(progress) => {
                let filled = progress.filled.iter().filter(|&&v| v).count();
                writeln!(
                    out,
                    "STATUS enroll {filled}/{} {}",
                    progress.filled.len(),
                    progress.hint.text()
                )?;
            }
        }
        out.flush()
    }
}

fn broker_pipe() -> io::Result<(Vec<u8>, BrokerPipe)> {
    let mut input = io::BufReader::new(io::stdin());
    let mut snapshot = Vec::new();
    (&mut input)
        .take(MAX_SNAPSHOT + 1)
        .read_until(b'\n', &mut snapshot)?;
    if snapshot.pop() != Some(b'\n') {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "missing or oversized gallery snapshot",
        ));
    }
    let (send, receive) = mpsc::channel();
    std::thread::spawn(move || {
        let mut line = Vec::new();
        let control = match (&mut input).take(64).read_until(b'\n', &mut line) {
            Ok(_) if line == b"PASSWORD\n" => Control::Password,
            _ => Control::Cancel, // EOF, explicit cancel, or malformed message.
        };
        let _ = send.send(control);
    });
    Ok((snapshot, BrokerPipe(receive)))
}

fn run() -> Result<(), String> {
    // SAFETY: geteuid has no parameters and touches no Rust memory.
    if unsafe { libc::geteuid() } == 0 {
        return Err("the candidate worker must run unprivileged".into());
    }
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [mode, config, models, options @ ..] = args.as_slice() else {
        return Err(
            "usage: candidate-worker <verify|diagnose|enroll> <candidate-config> <models-dir> [--mesh-eyes]"
                .into(),
        );
    };
    let mesh_eyes = match options {
        [] => false,
        [option] if option == "--mesh-eyes" && mode != "enroll" => true,
        _ => return Err("invalid worker option".into()),
    };
    let diagnostic = match mode.to_str() {
        Some("verify") => false,
        Some("diagnose") => true,
        Some("enroll") => false,
        _ => return Err("unknown candidate mode".into()),
    };
    let cfg = CameraConfig::parse(&std::fs::read_to_string(config).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    let (snapshot, mut pipe) = broker_pipe().map_err(|e| e.to_string())?;
    if pipe.poll() != Control::Continue {
        return Err("broker cancelled".into());
    }
    let source = V4lCapture::open(&cfg).map_err(|e| format!("{e:?}"))?;
    let lane = source.lane();
    let (w, h) = source.size();
    let fourcc = match source.format() {
        Format::Grey => "GREY",
        Format::Y16 => "Y16",
        Format::Yuyv | Format::IrYuyv => "YUYV",
        Format::Nv12 => "NV12",
        Format::Mjpeg => "MJPG",
    };
    {
        let mut out = io::stdout().lock();
        writeln!(out, "CAMERA {lane:?} {w}x{h} {fourcc}")
            .and_then(|_| out.flush())
            .map_err(|e| e.to_string())?;
    }
    let config = Config {
        camera: lane,
        timeout: Duration::from_secs(if diagnostic {
            8
        } else {
            u64::from(cfg.timeout_lock_s)
        }),
        threshold: f64::from(if lane == Camera::Ir {
            cfg.threshold
        } else {
            cfg.threshold_rgb
        }),
        min_face_width: cfg.min_face_width,
        match_frames: u8::try_from(cfg.match_frames).map_err(|_| "invalid match_frames")?,
        attention: cfg.attention,
        head_turns: cfg.head_turns,
        diagnostic,
    };
    if mode == "enroll" {
        let mut gallery = Gallery::decode(&snapshot).map_err(|_| "invalid enrollment job")?;
        if !gallery.appearances().is_empty() {
            return Err("comparison enrollment requires an empty gallery".into());
        }
        let capture = enroll(
            source,
            cfg.preflight_frames,
            config,
            Path::new(models),
            &mut pipe,
        )
        .map_err(|error| format!("{error:?}"))?;
        gallery
            .append(capture, "Comparison", "comparison-session")
            .map_err(|_| "comparison enrollment could not be encoded")?;
        let result = gallery
            .encode()
            .map_err(|_| "comparison enrollment could not be encoded")?;
        if pipe.poll() != Control::Continue {
            return Err("broker cancelled".into());
        }
        let mut out = io::stdout().lock();
        out.write_all(b"SNAPSHOT ")
            .and_then(|_| out.write_all(&result))
            .and_then(|_| out.write_all(b"\n"))
            .and_then(|_| out.flush())
            .map_err(|e| e.to_string())?;
        return Ok(());
    }
    let run_verify = if mesh_eyes {
        verify_with_mesh_eyes
    } else {
        verify
    };
    let result = run_verify(
        source,
        cfg.preflight_frames,
        config,
        &snapshot,
        Path::new(models),
        &mut pipe,
    );
    let proposal = match result {
        Ok((outcome, strike)) => outcome
            .result()
            .map(|result| format!("{result}\t{strike:?}")),
        Err(Error::Stopped(Stop::Covered)) => Some("unavailable covered\tUnchanged".into()),
        Err(Error::Stopped(Stop::Declined)) => Some("declined\tUnchanged".into()),
        Err(Error::Stopped(Stop::Cancelled)) => None,
        Err(e) => return Err(format!("{e:?}")),
    };
    if let Some(proposal) = proposal {
        let mut out = io::stdout().lock();
        writeln!(out, "PROPOSAL {proposal}")
            .and_then(|_| out.flush())
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn main() -> std::process::ExitCode {
    match run() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("candidate-worker: {err}");
            std::process::ExitCode::FAILURE
        }
    }
}
