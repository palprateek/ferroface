use super::*;
use std::cell::RefCell;
use std::fmt::Write as _;
use std::io::Write as _;
use std::process::{Command, Stdio};

#[derive(Clone, Copy)]
struct Row {
    ms: u64,
    action: u8,
    count: usize,
    b: [f32; 4],
    mouth: f32,
    yaw: f32,
    score: f64,
    eyes: &'static str,
    live: f32,
}

fn at(ms: u64) -> Row {
    Row {
        ms,
        action: 0,
        count: 1,
        b: [40.0, 40.0, 80.0, 80.0],
        mouth: 100.0,
        yaw: 0.0,
        score: 0.61,
        eyes: "ok",
        live: 0.92,
    }
}

struct Case {
    label: &'static str,
    cfg: Config,
    enrolled: bool,
    rows: Vec<Row>,
    entropy_fail: usize,
    entropy_bits: u8,
}

fn cfg(camera: Camera) -> Config {
    Config {
        camera,
        timeout: Duration::from_secs(4),
        threshold: 0.6,
        min_face_width: 70,
        match_frames: 2,
        attention: true,
        head_turns: false,
        diagnostic: false,
    }
}

fn case(label: &'static str, cfg: Config, rows: Vec<Row>) -> Case {
    Case {
        label,
        cfg,
        enrolled: true,
        rows,
        entropy_fail: 0,
        entropy_bits: 0,
    }
}

fn frames(n: u64) -> Vec<Row> {
    (1..=n).map(|i| at(80 * i)).collect()
}

fn turns(ms: u64, yaw: f32) -> Row {
    Row { yaw, ..at(ms) }
}

fn skip(ms: u64) -> Row {
    Row {
        action: 1,
        ..at(ms)
    }
}

fn challenge(label: &'static str, tail: &[Row]) -> Case {
    let mut data = frames(8);
    data.extend([at(720), at(920), at(1120)]);
    data.extend_from_slice(tail);
    case(
        label,
        Config {
            head_turns: true,
            ..cfg(Camera::Rgb)
        },
        data,
    )
}

const RGB_SUSTAINED_CLOSURE: &str = "RGB sustained closure with identity and PAD passing";
const RGB_INTERRUPTED_STREAK: &str = "RGB closure interrupts seven qualifying frames";

fn cases() -> Vec<Case> {
    let ir = cfg(Camera::Ir);
    let rgb = cfg(Camera::Rgb);
    let diagnostic = Config {
        diagnostic: true,
        ..ir
    };
    let mut cases = vec![
        case("IR enforces three", ir, frames(3)),
        case(
            "IR keeps configured five",
            Config {
                match_frames: 5,
                ..ir
            },
            frames(5),
        ),
        case(
            "IR permits two when attention disabled",
            Config {
                attention: false,
                ..ir
            },
            frames(2),
        ),
        case(
            "RGB needs eight even with attention disabled",
            Config {
                attention: false,
                ..rgb
            },
            frames(8),
        ),
        case(
            "unusable and gaze away skip without resetting",
            ir,
            vec![
                at(80),
                skip(120),
                Row {
                    eyes: "away",
                    ..at(160)
                },
                at(240),
                at(320),
            ],
        ),
        case(
            "closed eyes reset streak",
            ir,
            vec![
                at(80),
                at(160),
                Row {
                    eyes: "eyes",
                    ..at(240)
                },
                at(320),
                at(400),
            ],
        ),
        case(
            "turned head resets streak",
            ir,
            vec![
                at(80),
                at(160),
                Row {
                    eyes: "head",
                    ..at(240)
                },
                at(320),
                at(400),
            ],
        ),
        case(
            "crowd holds matching faces for one second",
            ir,
            vec![
                at(80),
                Row {
                    count: 2,
                    ..at(160)
                },
                at(1159),
                at(1160),
                at(1220),
                at(1280),
            ],
        ),
        case(
            "crowd timeout without strike",
            ir,
            vec![Row { count: 2, ..at(80) }, at(160)],
        ),
        case(
            "reject until timeout and add IR strike",
            ir,
            vec![Row {
                score: 0.47,
                ..at(80)
            }],
        ),
        case(
            "reject until timeout and add RGB sticky strike",
            rgb,
            vec![Row {
                score: 0.47,
                ..at(80)
            }],
        ),
        case(
            "threshold is inclusive",
            ir,
            vec![
                Row {
                    score: 0.6,
                    ..at(80)
                },
                at(160),
                at(240),
            ],
        ),
        case(
            "stranger at same place does not block",
            ir,
            vec![
                Row {
                    score: 0.39,
                    ..at(80)
                },
                at(160),
                at(240),
                at(320),
            ],
        ),
        case(
            "stranger elsewhere holds",
            ir,
            vec![
                Row {
                    score: 0.39,
                    b: [160.0, 40.0, 80.0, 80.0],
                    ..at(80)
                },
                at(160),
                at(240),
                at(320),
                at(1080),
                at(1160),
                at(1240),
            ],
        ),
        case(
            "stranger cutoff is exclusive",
            ir,
            vec![
                Row {
                    score: 0.4,
                    b: [160.0, 40.0, 80.0, 80.0],
                    ..at(80)
                },
                at(160),
                at(240),
                at(320),
            ],
        ),
        case(
            "motion breaks identity streak",
            ir,
            vec![
                at(80),
                at(160),
                Row {
                    b: [70.0, 40.0, 80.0, 80.0],
                    ..at(240)
                },
                at(320),
                at(400),
            ],
        ),
        case(
            "exact one-third motion keeps streak",
            ir,
            vec![
                Row {
                    b: [40.0, 40.0, 81.0, 80.0],
                    ..at(80)
                },
                Row {
                    b: [67.0, 40.0, 81.0, 80.0],
                    ..at(160)
                },
                Row {
                    b: [94.0, 40.0, 81.0, 80.0],
                    ..at(240)
                },
            ],
        ),
        case(
            "left and right clipped are no-face",
            ir,
            vec![
                Row {
                    b: [7.0, 8.0, 80.0, 80.0],
                    ..at(80)
                },
                Row {
                    b: [273.0, 40.0, 80.0, 80.0],
                    ..at(160)
                },
            ],
        ),
        case(
            "chin may leave, mouth may not",
            ir,
            vec![
                Row {
                    b: [8.0, 280.0, 80.0, 100.0],
                    mouth: 353.0,
                    ..at(80)
                },
                Row {
                    b: [8.0, 280.0, 80.0, 100.0],
                    mouth: 352.0,
                    ..at(160)
                },
            ],
        ),
        case(
            "nine PAD failures",
            rgb,
            frames(9)
                .into_iter()
                .map(|r| Row { live: 0.84, ..r })
                .collect(),
        ),
        case(
            "seven PAD failures are timeout",
            rgb,
            frames(7)
                .into_iter()
                .map(|r| Row { live: 0.84, ..r })
                .collect(),
        ),
        case(
            "PAD cutoff inclusive",
            rgb,
            frames(8)
                .into_iter()
                .map(|r| Row { live: 0.85, ..r })
                .collect(),
        ),
        case(
            RGB_SUSTAINED_CLOSURE,
            rgb,
            frames(32)
                .into_iter()
                .map(|r| Row { eyes: "eyes", ..r })
                .collect(),
        ),
        case(
            RGB_INTERRUPTED_STREAK,
            rgb,
            frames(15)
                .into_iter()
                .map(|r| Row {
                    eyes: if r.ms == 640 { "eyes" } else { "ok" },
                    ..r
                })
                .collect(),
        ),
        case(
            "attention wins when PAD and attention counts tie",
            rgb,
            frames(16)
                .into_iter()
                .map(|r| Row {
                    live: 0.1,
                    eyes: if r.ms > 640 { "eyes" } else { "ok" },
                    ..r
                })
                .collect(),
        ),
        case(
            "RGB diagnostic reports PAD when both refusal branches fired",
            Config {
                diagnostic: true,
                ..rgb
            },
            frames(10)
                .into_iter()
                .map(|r| Row {
                    live: 0.1,
                    eyes: if r.ms > 640 { "eyes" } else { "ok" },
                    ..r
                })
                .collect(),
        ),
        case(
            "NaN PAD errors before attention outcome",
            rgb,
            vec![Row {
                live: -1.0,
                eyes: "eyes",
                ..at(80)
            }],
        ),
        case(
            "failed attention aborts",
            ir,
            vec![Row {
                eyes: "models",
                ..at(80)
            }],
        ),
        case(
            "diagnostics still run attention on nonmatch",
            diagnostic,
            vec![Row {
                score: 0.47,
                ..at(80)
            }],
        ),
        case("diagnostics do not clear strikes", diagnostic, frames(3)),
        Case {
            enrolled: false,
            ..case("empty gallery authentication", ir, vec![at(80)])
        },
        Case {
            enrolled: false,
            ..case(
                "empty gallery diagnostics see face",
                diagnostic,
                vec![at(80)],
            )
        },
        Case {
            enrolled: false,
            ..case(
                "empty gallery diagnostics no face",
                diagnostic,
                vec![Row { count: 0, ..at(80) }],
            )
        },
        case(
            "disconnect ends without effects",
            ir,
            vec![
                at(80),
                Row {
                    action: 2,
                    ..at(160)
                },
            ],
        ),
    ];
    // Deterministic entropy = all zeroes in both implementations. The real
    // entry point always obtains the bytes from the operating system.
    let success = [
        skip(1270),
        turns(1420, -0.3),
        skip(1570),
        at(1720),
        skip(1870),
        turns(2020, -0.3),
        skip(2170),
        at(2320),
    ];
    cases.push(challenge(
        "turn challenge returns home and rechecks identity",
        &success,
    ));
    let mut wrong_identity = success;
    wrong_identity[7].score = 0.59;
    cases.push(challenge(
        "turn challenge rejects different identity at home",
        &wrong_identity,
    ));
    cases.push(challenge(
        "head turn before answer floor",
        &[skip(1270), turns(1419, -0.3)],
    ));
    cases.push(challenge("wrong side", &[skip(1270), turns(1420, 0.3)]));
    cases.push(challenge(
        "no face for over one second",
        &[skip(1270), skip(2121), skip(2200)],
    ));
    cases.push(challenge(
        "crowd during challenge",
        &[
            skip(1270),
            Row {
                count: 2,
                ..at(1420)
            },
        ],
    ));
    cases.push(challenge(
        "face swapped during challenge",
        &[
            skip(1270),
            Row {
                b: [69.0, 40.0, 80.0, 80.0],
                ..at(1420)
            },
        ],
    ));
    cases.push(challenge(
        "answer times out while face stays visible",
        &[skip(1270), at(1800), at(2500), at(3200), skip(3771)],
    ));
    cases.push(case(
        "never settles before challenge",
        Config {
            head_turns: true,
            ..rgb
        },
        {
            let mut rows = frames(8);
            rows.extend((0..=9).map(|i| turns(900 + i * 500, 0.4)));
            rows.push(skip(5900));
            rows
        },
    ));
    for len in [1, 8] {
        cases.push(Case {
            entropy_fail: len,
            ..challenge("entropy failure", &[])
        });
    }
    // The seven other 3-bit sequences. A 1-second scan timeout also proves
    // that an active challenge uses its own deadline after the initial match.
    for seed in 1..=7 {
        let (mut time, mut place) = (1120, 0.0_f32);
        let mut rows = Vec::new();
        for step in 0..3 {
            let bit = seed & (1 << step) != 0;
            place = match (place == 0.0, bit) {
                (true, true) => 0.3,
                (true, false) => -0.3,
                (false, true) => -place,
                (false, false) => 0.0,
            };
            rows.extend([skip(time + 150), turns(time + 300, place)]);
            time += 300;
        }
        if place != 0.0 {
            rows.extend([skip(time + 150), at(time + 300)]);
        }
        let mut c = challenge("complete alternate challenge sequence", &rows);
        c.entropy_bits = seed;
        c.cfg.timeout = Duration::from_secs(1);
        cases.push(c);
    }
    cases
}

struct Script<'a> {
    row: Row,
    lines: &'a RefCell<String>,
    enrolled: bool,
    camera: Camera,
}

impl Measurements for Script<'_> {
    fn camera(&self) -> Camera {
        self.camera
    }

    fn enrolled(&self) -> bool {
        self.enrolled
    }

    fn detect(&mut self, _: &Frame, count_width: f32) -> Result<Detection, Error> {
        self.lines.borrow_mut().push_str("D\n");
        let Row {
            b,
            count,
            mouth,
            yaw,
            ..
        } = self.row;
        let face = Face {
            bounds: b,
            score: 0.99,
            landmarks: [
                [30.0, 35.0],
                [70.0, 35.0],
                [50.0 + 40.0 * yaw, 50.0],
                [45.0, mouth],
                [55.0, mouth],
            ],
        };
        Ok(Detection::new(vec![face; count], count_width))
    }

    fn identity(&mut self, _: &Frame, _: &Face) -> Result<Match, Error> {
        self.lines.borrow_mut().push_str("I\n");
        Ok(Match {
            score: self.row.score,
            appearance: Some(0),
        })
    }

    fn attention(&mut self, _: &Frame, _: &Face, _: Option<usize>) -> Result<Assessment, Error> {
        self.lines.borrow_mut().push_str("A\n");
        Ok(Assessment {
            verdict: match self.row.eyes {
                "ok" => Verdict::Attentive,
                "eyes" => Verdict::EyesClosed,
                "eyes-unconfirmed" => Verdict::EyesUnconfirmed,
                "head" => Verdict::HeadTurned,
                "away" => Verdict::GazeAway,
                _ => return Err(Error::Models),
            },
            eyes: None,
            gaze: None,
        })
    }

    fn live(&mut self, _: &Frame, _: &Face) -> Result<f32, Error> {
        self.lines.borrow_mut().push_str("L\n");
        Ok(if self.row.live < 0.0 {
            f32::NAN
        } else {
            self.row.live
        })
    }
}

fn replay(c: &Case, frame: &Frame) -> String {
    let log = RefCell::new(String::new());
    let mut models = Script {
        row: at(0),
        lines: &log,
        enrolled: c.enrolled,
        camera: c.cfg.camera,
    };
    let mut scan = Scan::new(c.cfg).unwrap();
    let mut entropy = |bytes: &mut [u8]| {
        bytes.fill(0);
        if bytes.len() == 8 {
            for (i, b) in bytes[..3].iter_mut().enumerate() {
                *b = (c.entropy_bits >> i) & 1;
            }
        }
        bytes.len() != c.entropy_fail
    };
    let rows = c.rows.iter().copied().map(|row| {
        (
            row,
            match row.action {
                0 => Input::Frame(frame),
                1 => Input::Unusable,
                _ => Input::Disconnected,
            },
        )
    });
    let end = c.rows.last().map_or(0, |r| r.ms);
    let ticks = (1..=40).map(|i| (skip(end + i * 250), Input::Unusable));
    let mut finished = false;
    for (row, input) in rows.chain(ticks) {
        models.row = row;
        let update = scan.advance(
            Duration::from_millis(row.ms),
            frame.size().0,
            input,
            &mut models,
            &mut entropy,
        );
        let mut log = log.borrow_mut();
        if let Some(d) = update.diagnostic {
            let attention = d.attention.map_or("off", |v| match v {
                Verdict::Attentive => "ok",
                Verdict::HeadTurned => "head",
                Verdict::EyesClosed => "eyes",
                Verdict::EyesUnconfirmed => "eyes-unconfirmed",
                Verdict::GazeAway => "away",
            });
            writeln!(
                log,
                "SCORE {:.3} width {:.0} attention {} live {:.2} gaze {:.0} {:.0} eyes {:.2}",
                d.score,
                d.width,
                attention,
                d.live.unwrap_or(-1.0),
                d.gaze[0],
                d.gaze[1],
                d.eyes
            )
            .unwrap();
        }
        if let Some(status) = update.status.filter(|s| *s != Status::Scanning) {
            let wire = match status {
                Status::NoFace => "noface",
                Status::NoMatch => "nomatch",
                Status::Face => "face",
                Status::Attention => "attention",
                Status::NotLive => "notlive",
                Status::TurnLeft => "turn-left",
                Status::TurnRight => "turn-right",
                Status::TurnBack => "turn-back",
                Status::Scanning => unreachable!(),
            };
            writeln!(log, "STATUS {wire}").unwrap();
        }
        if let Some((result, strike)) = update.finished {
            if let Some(result) = result.result() {
                writeln!(log, "RESULT {result}").unwrap();
            }
            let effect = match strike {
                Strike::Unchanged => "same",
                Strike::Clear => "clear",
                Strike::Add { sticky: true } => "sticky",
                Strike::Add { sticky: false } => "add",
            };
            writeln!(log, "STRIKE {effect}").unwrap();
            finished = true;
            break;
        }
    }
    assert!(finished, "unfinished {}", c.label);
    log.into_inner()
}

#[test]
#[ignore = "run verify.sh for the C++ oracle"]
fn verify_gate() {
    let cases = cases();
    let frame = Frame::from_bgr(360, 360, vec![0; 360 * 360 * 3]).unwrap();
    let mut input = String::new();
    for c in &cases {
        let f = c.cfg;
        writeln!(
            input,
            "{} {} {} {} {} {} {} {} {} {} {} {}",
            u8::from(f.camera == Camera::Rgb),
            u8::from(f.diagnostic),
            u8::from(f.attention),
            u8::from(f.head_turns),
            f.match_frames,
            f.threshold,
            f.timeout.as_millis(),
            f.min_width(360),
            u8::from(c.enrolled),
            c.entropy_fail,
            c.entropy_bits,
            c.rows.len()
        )
        .unwrap();
        for r in &c.rows {
            let [x, y, w, h] = r.b;
            writeln!(
                input,
                "{} {} {} {x} {y} {w} {h} {} {} {} {} {}",
                r.ms, r.action, r.count, r.mouth, r.yaw, r.score, r.eyes, r.live
            )
            .unwrap();
        }
    }
    let mut oracle = Command::new("/oracle")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = oracle.stdin.take().unwrap();
    let writer = std::thread::spawn(move || stdin.write_all(input.as_bytes()));
    let output = oracle.wait_with_output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    writer.join().unwrap().unwrap();
    let reference = std::str::from_utf8(&output.stdout)
        .unwrap()
        .strip_suffix("END\n")
        .unwrap()
        .split("END\n");
    assert_eq!(reference.clone().count(), cases.len());
    for (c, expected) in cases.iter().zip(reference) {
        assert_eq!(replay(c, &frame), expected, "{}", c.label);
        if matches!(c.label, RGB_SUSTAINED_CLOSURE | RGB_INTERRUPTED_STREAK) {
            assert!(expected.ends_with("RESULT attention\nSTRIKE same\n"));
            println!("{}: both returned attention; strike unchanged", c.label);
        }
    }
    println!(
        "{} verification and head-turn traces matched C++",
        cases.len()
    );
}

#[test]
fn password_cancel_is_final_and_strike_free() {
    let log = RefCell::new(String::new());
    let mut models = Script {
        row: at(1),
        lines: &log,
        enrolled: true,
        camera: Camera::Rgb,
    };
    let mut scan = Scan::new(cfg(Camera::Rgb)).unwrap();
    let update = scan.observe(Duration::ZERO, 360, Input::Password, &mut models);
    assert_eq!(
        update.finished,
        Some((Outcome::Declined, Strike::Unchanged))
    );
    let update = scan.observe(Duration::ZERO, 360, Input::Password, &mut models);
    assert!(update.finished.is_none());
    assert!(log.into_inner().is_empty());
}

#[test]
fn an_unconfirmed_eye_reading_cannot_complete_an_rgb_streak() {
    let frame = Frame::from_bgr(360, 360, vec![0; 360 * 360 * 3]).unwrap();
    let config = cfg(Camera::Rgb);
    let input = case(
        "independent eye veto",
        config,
        frames(15)
            .into_iter()
            .map(|r| Row {
                eyes: if r.ms == 640 {
                    "eyes-unconfirmed"
                } else {
                    "ok"
                },
                ..r
            })
            .collect(),
    );
    let result = replay(&input, &frame);
    assert!(result.ends_with("RESULT attention\nSTRIKE same\n"));
}

#[test]
fn late_frames_and_camera_lane_mismatch_fail_before_matching() {
    let log = RefCell::new(String::new());
    let mut models = Script {
        row: at(1),
        lines: &log,
        enrolled: true,
        camera: Camera::Rgb,
    };
    let frame = Frame::from_bgr(360, 360, vec![0; 360 * 360 * 3]).unwrap();
    let ir = cfg(Camera::Ir);
    let mut wrong_lane = Scan::new(ir).unwrap();
    let result = wrong_lane.observe(Duration::ZERO, 360, Input::Frame(&frame), &mut models);
    assert_eq!(result.finished, Some((Outcome::Models, Strike::Unchanged)));

    models.camera = Camera::Ir;
    let mut late = Scan::new(Config {
        attention: false,
        match_frames: 1,
        ..ir
    })
    .unwrap();
    let result = late.observe(ir.timeout, 360, Input::Frame(&frame), &mut models);
    assert_eq!(result.finished, Some((Outcome::Timeout, Strike::Unchanged)));
    assert!(log.into_inner().is_empty());
}

#[test]
#[ignore = "run verify.sh with pinned models and the public portrait"]
fn model_and_gallery_smoke() {
    use omaface_original_enrollment::Gallery;
    use omaface_original_recognition::Recognition;
    use std::path::Path;

    let pixels = Command::new("/oracle").arg("portrait").output().unwrap();
    assert!(pixels.status.success());
    let frame = Frame::from_bgr(360, 360, pixels.stdout).unwrap();
    let mono = frame.grey().iter().flat_map(|v| [*v; 3]).collect();
    let grey = Frame::from_bgr(360, 360, mono).unwrap();
    let env = ort::init().with_name("verification-smoke").build().unwrap();
    let dir = Path::new("/models");
    let mut recognition = Recognition::open(&env, dir).unwrap();
    let fixture_group = |recognition: &mut Recognition, image: &Frame, name, ir| {
        let detection = recognition.detect(image, 39.0).unwrap();
        assert_eq!(detection.count, 1);
        let embedding = recognition
            .embed(image, &detection.largest.unwrap())
            .unwrap();
        let values = embedding.map(|v| v.to_string()).join(",");
        let sample = format!("[{values}]");
        let samples = [sample.as_str(); 17].join(",");
        format!(
            r#"{{"name":"{name}","created":"fixture","ir":{ir},"center":{{"yaw":0,"pitch":0}},"gaze":null,"samples":[{samples}]}}"#
        )
    };
    let rgb_group = fixture_group(&mut recognition, &frame, "RGB fixture", false);
    let ir_group = fixture_group(&mut recognition, &grey, "IR fixture", true);
    let payload = format!(
        r#"{{"schema":"omaface-original-scanner-gallery-v1","appearances":[{rgb_group},{ir_group}]}}"#
    );
    let gallery = Gallery::decode(payload.as_bytes()).unwrap();
    let ir_cfg = Config {
        attention: false,
        diagnostic: true,
        ..cfg(Camera::Ir)
    };
    let mut ir_models = VerificationModels::open(&env, dir, ir_cfg, &gallery).unwrap();
    let mut ir_scan = Scan::new(ir_cfg).unwrap();
    let observations = [100, 200].map(|ms| {
        ir_scan.observe(
            Duration::from_millis(ms),
            360,
            Input::Frame(&grey),
            &mut ir_models,
        )
    });
    assert!(observations[0].finished.is_none());
    assert_eq!(
        observations[1].finished,
        Some((Outcome::Match, Strike::Unchanged))
    );

    let rgb_cfg = Config {
        diagnostic: true,
        ..cfg(Camera::Rgb)
    };
    let mut rgb_models = VerificationModels::open(&env, dir, rgb_cfg, &gallery).unwrap();
    let mut rgb_scan = Scan::new(rgb_cfg).unwrap();
    let result = rgb_scan.observe(Duration::ZERO, 360, Input::Frame(&frame), &mut rgb_models);
    let report = result.diagnostic.unwrap();
    assert!(report.score > 0.99 && report.attention.is_some() && report.live.is_some());
    assert!(result.finished.is_none());
    println!("pinned models and separate in-memory fixture gallery exercised on grayscale and RGB");
}
