//! Omafaze's stand-alone diagnostics. None can run an authentication scan.

use std::path::Path;
use std::time::{Duration, Instant};

use faceid_core::camera::{self, Capture, ProductCamera};
use faceid_core::config::Config;
use faceid_core::frame::Grey;
#[cfg(not(feature = "candidate-scanner"))]
use faceid_core::frame::Rgb;
#[cfg(not(feature = "candidate-scanner"))]
use faceid_core::geometry::{Face, Rect, align};
use faceid_core::models;
#[cfg(not(feature = "candidate-scanner"))]
use faceid_core::models::{AnchorConfig, ModelSet};
use faceid_core::{Error, Result, attention, config_path, model_dir, pad};

pub(crate) fn dispatch(args: &[String]) -> Option<Result<i32>> {
    let code = match args.get(1)?.as_str() {
        "probe" => probe(args.get(2).is_some_and(|arg| arg == "webcam")),
        "cameras" => cameras(),
        "emitter" => emitter(),
        "check-camera" => check_camera(args.get(2).is_some_and(|arg| arg == "webcam")),
        "selftest" => selftest(&model_dir()).map(|()| ok()),
        "check-models" => check_models(&model_dir()).map(|()| ok()),
        "backend-id" => {
            println!("omafaze-v1");
            Ok(0)
        }
        _ => return None,
    };
    Some(code)
}

fn ok() -> i32 {
    println!("ok");
    0
}

fn fourcc(code: [u8; 4]) -> String {
    String::from_utf8_lossy(&code)
        .trim_end_matches(' ')
        .to_owned()
}

fn probe_line(camera: &ProductCamera) -> String {
    let (w, h) = camera.size;
    let info = &camera.info;
    let kind = if info.is_ir { "ir" } else { "webcam" };
    format!(
        "{}\t{}\t{w}x{h}\t{}\t{kind}",
        info.path.display(),
        info.name,
        fourcc(camera.fourcc),
    )
}

fn probe(webcam: bool) -> Result<i32> {
    let mut cfg = Config::load(config_path())?;
    cfg.rgb_fallback |= webcam;
    if let (_, Some(camera)) = camera::product_cameras(&cfg, false) {
        println!("{}", probe_line(&camera));
        Ok(0)
    } else {
        println!("none");
        Ok(1)
    }
}

fn check_camera(webcam: bool) -> Result<i32> {
    let mut cfg = Config::load(config_path())?;
    cfg.rgb_fallback |= webcam;
    let (_, camera) = camera::product_cameras(&cfg, false);
    Ok(i32::from(!camera.is_some_and(|c| c.scan_compatible(&cfg))))
}

fn cameras() -> Result<i32> {
    let cfg = Config::load(config_path())?;
    let (nodes, chosen) = camera::product_cameras(&cfg, true);
    if nodes.is_empty() {
        println!("no cameras");
    }
    for node in nodes {
        let verdict = if chosen
            .as_ref()
            .is_some_and(|camera| camera.info.path.as_os_str() == node.path.as_os_str())
        {
            "used by Omafaze"
        } else if node.is_ir_candidate() {
            "IR candidate"
        } else {
            "colour camera, not used"
        };
        let formats: Vec<_> = node.formats.into_iter().map(fourcc).collect();
        println!(
            "{}\t{}\t{}\t{verdict}",
            node.path.display(),
            node.card,
            formats.join(",")
        );
    }
    Ok(i32::from(chosen.is_none()))
}

fn emitter_verdict(verdict: &str) -> i32 {
    println!(r#"{{"verdict":"{verdict}"}}"#);
    1
}

fn emitter() -> Result<i32> {
    let cfg = Config::load(config_path())?;
    let (_, Some(camera)) = camera::product_cameras(&cfg, false) else {
        return Ok(emitter_verdict("no-camera"));
    };
    // Do not run the donor's emitter or exposure-control writes.
    let mut capture = match Capture::open_product(&camera) {
        Ok(capture) => capture,
        Err(Error::Busy(_)) => return Ok(emitter_verdict("busy")),
        Err(_) => return Ok(emitter_verdict("error")),
    };
    let started = Instant::now();
    let mut means = Vec::with_capacity(40);
    let mut read_frame = false;
    while means.len() < 40 {
        let Some(remaining) = Duration::from_millis(2500).checked_sub(started.elapsed()) else {
            break;
        };
        // v4l's stream cannot retry a dequeuing timeout safely. Wait up to
        // the remaining measurement budget rather than retrying 500 ms polls.
        let frame = match capture.next_product_frame(remaining) {
            Ok(frame) => frame,
            Err(Error::Busy(_)) if !read_frame => return Ok(emitter_verdict("busy")),
            Err(_) => break,
        };
        read_frame = true;
        if let Ok(grey) = frame.grey()
            && let Some(mean) = area_mean(&grey)
        {
            means.push(mean);
        }
    }
    drop(capture);
    let (line, code) = emitter_report(&means);
    println!("{line}");
    Ok(code)
}

/// Mean of a 64x40 area-resampled greyscale image. Use the rounded output
/// pixels, as opposed to sampling a sparse grid of the full-sized frame.
fn area_mean(grey: &Grey) -> Option<f64> {
    const W: usize = 64;
    const H: usize = 40;
    let (w, h) = (grey.width as usize, grey.height as usize);
    let pixels = w.checked_mul(h)?;
    if pixels == 0 || pixels != grey.data.len() {
        return None;
    }
    let mut total = 0.0;
    for y in 0..H {
        let (top, bottom) = (y * h, (y + 1) * h);
        for x in 0..W {
            let (left, right) = (x * w, (x + 1) * w);
            let mut weighted = 0u64;
            for sy in top / H..bottom.div_ceil(H) {
                let dy = bottom.min((sy + 1) * H) - top.max(sy * H);
                for sx in left / W..right.div_ceil(W) {
                    let dx = right.min((sx + 1) * W) - left.max(sx * W);
                    weighted += (dx * dy) as u64 * u64::from(grey.data[sy * w + sx]);
                }
            }
            total += (weighted as f64 / pixels as f64).round_ties_even();
        }
    }
    Some(total / (W * H) as f64)
}

fn emitter_report(means: &[f64]) -> (String, i32) {
    let means = if means.len() > 8 { &means[4..] } else { means };
    let frames = means.len();
    if frames < 6 {
        return (format!(r#"{{"verdict":"no-frames","frames":{frames}}}"#), 1);
    }
    let (mut alternating, mut hi, mut lo) = (0, 0.0, 0.0);
    for pair in means.windows(2) {
        let (a, b) = (pair[0].max(pair[1]), pair[0].min(pair[1]));
        alternating += usize::from(a > b * 1.6 + 2.0);
        hi += a;
        lo += b;
    }
    let pairs = frames - 1;
    let (lit, unlit) = (hi / pairs as f64, lo / pairs as f64);
    let mean = means.iter().sum::<f64>() / frames as f64;
    let (verdict, code) = if alternating * 10 >= pairs * 6 {
        ("pulsing", 0)
    } else if mean >= 18.0 {
        ("steady", 0)
    } else {
        ("dark", 3)
    };
    (
        format!(
            r#"{{"verdict":"{verdict}","frames":{frames},"lit":{lit:.1},"unlit":{unlit:.1},"mean":{mean:.1}}}"#
        ),
        code,
    )
}

fn check_models(dir: &Path) -> Result<()> {
    models::verify_checksums(dir)?;
    attention::verify_optional(dir)?;
    pad::PadModel::check(dir)?;
    #[cfg(feature = "candidate-scanner")]
    crate::candidate_scan::check_models(dir)?;
    Ok(())
}

#[cfg(feature = "candidate-scanner")]
fn selftest(dir: &Path) -> Result<()> {
    // check_models loads the candidate sessions. ONNX Runtime does not allow
    // a second environment in this process for the legacy synthetic probe.
    check_models(dir)
}

#[cfg(not(feature = "candidate-scanner"))]
fn selftest(dir: &Path) -> Result<()> {
    check_models(dir)?;
    let mut models = ModelSet::open(dir)?;
    if !models.has_attention() {
        return Err(Error::Model("attention model did not load".into()));
    }
    let (grey, rgb, face) = synthetic_face();
    models.detect(&grey, &AnchorConfig::default())?;
    let embedding = models.embed(&align(&grey, &face, models.align_size()))?;
    if embedding.len() != models.embedding_len() {
        return Err(Error::Model(format!(
            "unexpected feature size {}",
            embedding.len()
        )));
    }
    if embedding.iter().any(|x| !x.is_finite()) || embedding.iter().all(|&x| x == 0.0) {
        return Err(Error::Model("non-finite or empty embedding".into()));
    }
    let live = models.pad_live(&rgb, &face)?;
    let signals = models
        .attention_signals(&grey, &face)
        .ok_or_else(|| Error::Model("attention inference failed on the synthetic frame".into()))?;
    if !(0.0..=1.0).contains(&live)
        || !(0.0..10.0).contains(&signals.ear)
        || !(0.0..=1.0).contains(&signals.confidence)
        || !signals
            .gaze
            .is_some_and(|(x, y)| x.is_finite() && y.is_finite())
    {
        return Err(Error::Model(
            "models gave nonsense on the synthetic frame".into(),
        ));
    }
    Ok(())
}

#[cfg(not(feature = "candidate-scanner"))]
fn synthetic_face() -> (Grey, Rgb, Face) {
    const WIDTH: u32 = 640;
    const HEIGHT: u32 = 400;
    let data: Vec<u8> = (0..HEIGHT as i32)
        .flat_map(|y| {
            (0..WIDTH as i32).map(move |x| {
                if (x - 320).pow(2) + (y - 200).pow(2) <= 90 * 90 {
                    160
                } else {
                    40
                }
            })
        })
        .collect();
    let rgb = Rgb {
        width: WIDTH,
        height: HEIGHT,
        data: data.iter().flat_map(|&value| [value; 3]).collect(),
    };
    let grey = Grey {
        width: WIDTH,
        height: HEIGHT,
        data,
    };
    let face = Face {
        rect: Rect {
            x: 230.0,
            y: 110.0,
            w: 180.0,
            h: 180.0,
        },
        landmarks: [
            (280.0, 170.0),
            (360.0, 170.0),
            (320.0, 210.0),
            (290.0, 250.0),
            (350.0, 250.0),
        ],
        score: 0.9,
    };
    (grey, rgb, face)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_uses_product_columns_and_trims_fourcc_padding() {
        use faceid_core::camera::CameraInfo;
        use faceid_core::frame::PixelFormat;
        let camera = ProductCamera {
            info: CameraInfo {
                path: "/dev/video2".into(),
                name: "Integrated: IR".into(),
                serial: String::new(),
                is_ir: true,
                formats: vec![PixelFormat::Grey16LE],
                preferred: PixelFormat::Grey16LE,
            },
            size: (640, 480),
            fourcc: *b"Y16 ",
        };
        assert_eq!(
            probe_line(&camera),
            "/dev/video2\tIntegrated: IR\t640x480\tY16\tir"
        );
    }

    #[test]
    fn emitter_report_keeps_product_thresholds_and_numeric_format() {
        let mut settling = vec![255.0; 4];
        settling.extend([10.0, 40.0, 10.0, 40.0, 10.0, 40.0]);
        assert_eq!(
            emitter_report(&settling),
            (
                r#"{"verdict":"pulsing","frames":6,"lit":40.0,"unlit":10.0,"mean":25.0}"#.into(),
                0
            )
        );
        assert_eq!(
            emitter_report(&[17.9; 6]),
            (
                r#"{"verdict":"dark","frames":6,"lit":17.9,"unlit":17.9,"mean":17.9}"#.into(),
                3
            )
        );
        assert_eq!(emitter_report(&[18.0; 6]).1, 0);
        assert_eq!(
            emitter_report(&[100.0; 9]),
            (r#"{"verdict":"no-frames","frames":5}"#.into(), 1)
        );
        assert_eq!(emitter_report(&[100.0; 8]).1, 0);
    }

    #[test]
    fn area_sampler_uses_both_pixels_and_rejects_empty_frames() {
        let mut grey = Grey {
            width: 2,
            height: 1,
            data: vec![0, 80],
        };
        assert_eq!(area_mean(&grey), Some(40.0));
        grey.data.clear();
        assert_eq!(area_mean(&grey), None);
    }

    #[test]
    fn dispatch_does_not_claim_scanner_commands() {
        assert!(dispatch(&[]).is_none());
        assert!(dispatch(&["engine".into(), "scan".into()]).is_none());
        assert_eq!(
            dispatch(&["engine".into(), "backend-id".into()])
                .transpose()
                .unwrap(),
            Some(0)
        );
    }
}
