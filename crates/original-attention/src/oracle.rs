use super::*;
use std::process::Command;

struct Fixture<'a>(&'a [u8]);

impl<'a> Fixture<'a> {
    fn take(&mut self, n: usize) -> &'a [u8] {
        let (data, rest) = self.0.split_at(n);
        self.0 = rest;
        data
    }

    fn word(&mut self) -> usize {
        u32::from_le_bytes(self.take(4).try_into().unwrap()) as usize
    }

    fn floats(&mut self, n: usize) -> impl Iterator<Item = f32> + 'a {
        self.take(n * 4)
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
    }

    fn array<const N: usize>(&mut self) -> [f32; N] {
        let mut values = self.floats(N);
        std::array::from_fn(|_| values.next().unwrap())
    }
}

fn compare(label: &str, got: &[f32], expected: impl Iterator<Item = f32>, limit: f32) -> f32 {
    let mut worst = 0.0_f32;
    let mut count = 0;
    for (index, (got, expected)) in got.iter().zip(expected).enumerate() {
        let delta = (got - expected).abs();
        assert!(
            delta <= limit,
            "{label}[{index}] Rust {got} C++ {expected}; max allowed {limit}"
        );
        worst = worst.max(delta);
        count += 1;
    }
    assert_eq!(count, got.len(), "{label}");
    worst
}

#[test]
#[ignore = "run verify.sh to mount the C++ oracle and pinned models"]
fn attention_gate() {
    let output = Command::new("/oracle").output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let mut fixture = Fixture(&output.stdout);
    let threads: usize = std::env::var("OMAFAZE_TEST_POOL")
        .unwrap_or_else(|_| "0".into())
        .parse()
        .unwrap();
    let env = if threads == 0 {
        ort::init().with_name("attention-oracle").build().unwrap()
    } else {
        omafaze_original_recognition::shared_cpu_environment("attention-oracle", threads).unwrap()
    };
    let dir = Path::new("/models");
    let mut attention = Attention::open(&env, dir).unwrap();
    let mut liveness = RgbLiveness::open(&env, dir).unwrap();
    let frames = fixture.word();
    assert_eq!(frames, 8);
    // Frozen before comparison: tensor packing must match within float
    // round-off; model logits may diverge slightly across CPU kernels.
    let mut worst = [0.0_f32; 9];
    for i in 0..frames {
        let (w, h) = (fixture.word(), fixture.word());
        let frame = Frame::from_bgr(w, h, fixture.take(w * h * 3).to_vec()).unwrap();
        let row = fixture.array::<15>();
        let face = Face {
            bounds: row[..4].try_into().unwrap(),
            landmarks: std::array::from_fn(|k| [row[4 + 2 * k], row[5 + 2 * k]]),
            score: row[14],
        };
        let pose = fixture.array::<2>();
        compare("pose", &head_pose(&face).unwrap(), pose.into_iter(), 1e-6);
        for (side, eye) in eye_input(&frame, &face).unwrap().iter().enumerate() {
            let chw = (0..3)
                .flat_map(|c| eye.iter().skip(c).step_by(3).copied())
                .collect::<Vec<_>>();
            worst[0] = worst[0].max(compare(
                &format!("frame {i} eye input {side}"),
                &chw,
                fixture.floats(3 * 64 * 64),
                1e-6,
            ));
            let contour = attention.contour(eye).unwrap();
            worst[1] = worst[1].max(compare(
                "iris contour",
                &contour,
                fixture.floats(213),
                0.002,
            ));
        }
        let expected_eyes = fixture.array::<1>();
        worst[2] = worst[2].max(compare(
            "eyes",
            &[attention.eyes_open(&frame, &face).unwrap()],
            expected_eyes.into_iter(),
            0.0002,
        ));
        let gaze = gaze_input(&frame, &face).unwrap();
        worst[3] = worst[3].max(compare(
            &format!("frame {i} gaze input"),
            &gaze,
            fixture.floats(3 * 448 * 448),
            1e-6,
        ));
        for logits in attention.gaze_logits(gaze).unwrap() {
            worst[4] = worst[4].max(compare("gaze logits", &logits, fixture.floats(90), 0.002));
        }
        let expected_gaze = fixture.array::<2>();
        worst[5] = worst[5].max(compare(
            "gaze degrees",
            &attention.gaze(&frame, &face).unwrap(),
            expected_gaze.into_iter(),
            0.02,
        ));
        for ((name, scale), session) in PAD.into_iter().zip(&mut liveness.models) {
            let x = pad_input(&frame, Rect::face_bounds(&face).unwrap(), scale).unwrap();
            worst[6] = worst[6].max(compare(
                &format!("frame {i} PAD input {name}"),
                &x,
                fixture.floats(3 * 80 * 80),
                0.0,
            ));
            let logits = pad_logits(session, x, name).unwrap();
            worst[7] = worst[7].max(compare("PAD logits", &logits, fixture.floats(3), 0.002));
        }
        let expected_live = fixture.array::<1>()[0];
        let live = liveness.score(&frame, &face).unwrap();
        worst[8] = worst[8].max(compare(
            "live score",
            &[live],
            std::iter::once(expected_live),
            0.0002,
        ));
        assert_eq!(live >= RgbLiveness::THRESHOLD, expected_live >= 0.85);
        let calibration = Calibration {
            head_yaw: pose[0],
            head_pitch: pose[1],
            gaze: Some([
                expected_gaze[0] + if i % 2 == 1 { 45.0 } else { 0.0 },
                expected_gaze[1],
            ]),
        };
        let lane = if i % 2 == 1 { Lane::Ir } else { Lane::Rgb };
        let expected_verdict = [
            Verdict::Attentive,
            Verdict::HeadTurned,
            Verdict::EyesClosed,
            Verdict::GazeAway,
        ][fixture.word()];
        let actual = attention.check(&frame, &face, calibration, lane).unwrap();
        assert_eq!(actual.verdict, expected_verdict, "frame {i}");
        println!("frame {i}: {:?}, PAD cutoff agreement", actual.verdict);
    }
    assert!(fixture.0.is_empty(), "extra reference data");
    println!("{frames} frames: 16 eye, 8 gaze, and 16 PAD inputs and output comparisons");
    println!(
        "max abs [eye input, iris contour, eyes, gaze input, gaze logits, degrees, PAD input, PAD logits, PAD score]: {worst:?}"
    );
}

#[test]
fn policy_uses_original_limits_and_short_circuits() {
    let c = Calibration::default();
    let unchecked = |_: &mut ()| -> Result<[f32; 2], Error> { panic!("gaze shouldn't run") };
    let head = assess(
        0.2_f32.next_up(),
        c,
        Lane::Ir,
        &mut (),
        |_| panic!("eye model shouldn't run"),
        unchecked,
    )
    .unwrap();
    assert_eq!(head.verdict, Verdict::HeadTurned);
    assert_eq!(gaze_axes([-30.0, -20.0]), [None, None]);
    assert_eq!(gaze_axes([30.0, 18.0]), [None, None]);
    assert_eq!(
        gaze_axes([(-30.0_f32).next_down(), 18.0_f32.next_up()]),
        [Some(GazeAxis::NegativeYaw), Some(GazeAxis::PitchUp)]
    );
    assert_eq!(
        gaze_axes([30.0_f32.next_up(), (-20.0_f32).next_down()]),
        [Some(GazeAxis::PositiveYaw), Some(GazeAxis::PitchDown)]
    );
    for lane in [Lane::Ir, Lane::Rgb] {
        let edge = lane.eyes_open_at();
        let eyes = assess(0.2, c, lane, &mut (), |_| Ok(edge.next_down()), unchecked).unwrap();
        assert_eq!(eyes.verdict, Verdict::EyesClosed);
        for gaze in [[30.0, 18.0], [-30.0, -20.0]] {
            let result = assess(0.2, c, lane, &mut (), |_| Ok(edge), |_| Ok(gaze)).unwrap();
            assert_eq!(result.verdict, Verdict::Attentive);
        }
        for gaze in [
            [30.0_f32.next_up(), 0.0],
            [0.0, 18.0_f32.next_up()],
            [0.0, (-20.0_f32).next_down()],
        ] {
            let result = assess(0.2, c, lane, &mut (), |_| Ok(edge), |_| Ok(gaze)).unwrap();
            assert_eq!(result.verdict, Verdict::GazeAway);
        }
    }
}

#[test]
fn malformed_observations_never_pass() {
    let invalid = |e| matches!(e, Err(Error::InvalidOutput(_)));
    assert!(invalid(contour_open(&[f32::NAN; 213])));
    assert!(invalid(angle(&[0.0; 89])));
    assert!(matches!(
        assess(
            0.0,
            Calibration::default(),
            Lane::Ir,
            &mut (),
            |_| Ok(f32::NAN),
            |_| panic!("gaze shouldn't run")
        ),
        Err(Error::InvalidOutput(_))
    ));
    let frame = Frame::from_bgr(8, 8, vec![0; 8 * 8 * 3]).unwrap();
    let face = Face {
        bounds: [12.0, 3.0, 2.0, 2.0],
        landmarks: [[0.0; 2]; 5],
        score: 1.0,
    };
    assert!(matches!(
        gaze_input(&frame, &face),
        Err(Error::InvalidGeometry)
    ));
    assert!(matches!(
        pad_input(&frame, Rect::face_bounds(&face).unwrap(), 2.7),
        Err(Error::InvalidGeometry)
    ));
}
