use super::*;
use std::process::Command;

const HEAD_LIMIT: f32 = 0.002;
const BOX_LIMIT: f32 = 0.01;
const FEATURE_LIMIT: f32 = 0.002;
// With identical supplied landmarks, the crop must be pixel-exact.
const COSINE_MIN: f64 = 0.99995;

struct Fixture<'a>(&'a [u8]);

impl<'a> Fixture<'a> {
    fn take(&mut self, bytes: usize) -> &'a [u8] {
        let (head, tail) = self.0.split_at(bytes);
        self.0 = tail;
        head
    }

    fn u32(&mut self) -> usize {
        u32::from_le_bytes(self.take(4).try_into().unwrap()) as usize
    }

    fn floats(&mut self, n: usize) -> Vec<f32> {
        self.take(n * 4)
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect()
    }

    fn frame(&mut self) -> Frame {
        let (w, h) = (self.u32(), self.u32());
        Frame::from_bgr(w, h, self.take(w * h * 3).to_vec()).unwrap()
    }
}

fn face(row: &[f32]) -> Face {
    Face {
        bounds: row[..4].try_into().unwrap(),
        landmarks: std::array::from_fn(|k| [row[4 + 2 * k], row[5 + 2 * k]]),
        score: row[14],
    }
}

fn drift(actual: &[f32], reference: &[f32]) -> f32 {
    assert_eq!(actual.len(), reference.len());
    actual
        .iter()
        .zip(reference)
        .map(|(a, b)| {
            assert!(a.is_finite() && b.is_finite());
            (a - b).abs()
        })
        .fold(0.0, f32::max)
}

fn check_face(actual: Face, expected: Face) {
    assert!(
        drift(&actual.bounds, &expected.bounds) <= BOX_LIMIT,
        "{actual:?} vs {expected:?}"
    );
    assert!(
        drift(
            actual.landmarks.as_flattened(),
            expected.landmarks.as_flattened()
        ) <= BOX_LIMIT
    );
    assert!((actual.score - expected.score).abs() <= HEAD_LIMIT);
}

fn check_embed(actual: Embedding, expected: &[f32], shared_crop: bool) -> (f32, f64) {
    let norm = |v: &[f32]| {
        v.iter()
            .map(|&value| f64::from(value).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    let (a, b) = (norm(&actual), norm(expected));
    assert!((a - 1.0).abs() < 1e-6 && (b - 1.0).abs() < 1e-6);
    let cosine = actual
        .iter()
        .zip(expected)
        .map(|(&x, &y)| f64::from(x) * f64::from(y))
        .sum::<f64>()
        / (a * b);
    let delta = drift(&actual, expected);
    assert!(cosine >= COSINE_MIN, "embedding cosine {cosine}");
    if shared_crop {
        assert!(delta <= FEATURE_LIMIT, "embedding max abs {delta}");
    }
    (delta, cosine)
}

#[test]
#[ignore = "run verify.sh to supply read-only models and the C++ oracle"]
fn original_recognition_gate() {
    let positive = std::env::var_os("OMAFACE_POSITIVE").is_some();
    let mut oracle = Command::new("/oracle");
    if positive {
        oracle.arg("positive");
    }
    let output = oracle.output().unwrap();
    assert!(
        output.status.success(),
        "oracle failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let threads: usize = std::env::var("OMAFACE_TEST_POOL")
        .unwrap_or_else(|_| "0".into())
        .parse()
        .unwrap();
    let env = if threads == 0 {
        ort::init().with_name("recognition-oracle").build().unwrap()
    } else {
        shared_cpu_environment("recognition-oracle", threads).unwrap()
    };
    let mut recognition = Recognition::open(&env, Path::new("/models")).unwrap();
    let mut f = Fixture(&output.stdout);
    let align_frame = f.frame();
    let crops = f.u32();
    assert_eq!(crops, 128);
    let (mut worst_embedding, mut min_cosine) = (0.0_f32, 1.0_f64);
    for i in 0..crops {
        let face = face(&f.floats(15));
        let expected = f.take(112 * 112 * 3);
        let crop = align_crop(&align_frame, &face.landmarks).unwrap();
        let delta = crop
            .bgr()
            .iter()
            .zip(expected)
            .filter(|(a, b)| a != b)
            .count();
        assert_eq!(delta, 0, "alignment case {i}");
        if i % 16 == 0 {
            let sample = recognition.embed(&align_frame, &face).unwrap();
            let (error, cosine) = check_embed(sample, &f.floats(128), true);
            worst_embedding = worst_embedding.max(error);
            min_cosine = min_cosine.min(cosine);
        }
    }
    let frames = f.u32();
    assert_eq!(frames, if positive { 6 } else { 4 });
    let (mut worst_head, mut positives) = (0.0_f32, 0);
    for i in 0..frames {
        let frame = f.frame();
        let input = frame.yunet_input().unwrap();
        let [_, _, h, w] = input.shape;
        let outputs = recognition
            .detector
            .run(ort::inputs![tensor(input).unwrap()])
            .unwrap();
        let heads = read_heads(&outputs, w, h).unwrap();
        for head in heads {
            for actual in [head.class, head.object, head.boxes, head.landmarks] {
                let n = f.u32();
                let max = drift(actual, &f.floats(n));
                assert!(
                    max <= HEAD_LIMIT,
                    "frame {i} stride {} head max abs {max}",
                    head.stride
                );
                worst_head = worst_head.max(max);
            }
        }
        drop(outputs);
        let reference_rows = f.u32();
        let detection = recognition.detect(&frame, 40.0).unwrap();
        assert_eq!(detection.faces.len(), reference_rows, "frame {i}");
        for row in detection.faces {
            check_face(row, face(&f.floats(15)));
        }
        assert_eq!(detection.count, f.u32());
        assert_eq!(detection.largest.is_some(), f.u32() == 1);
        if let Some(best) = detection.largest {
            positives += 1;
            check_face(best, face(&f.floats(15)));
            let sample = recognition.embed(&frame, &best).unwrap();
            let (_, cosine) = check_embed(sample, &f.floats(128), false);
            min_cosine = min_cosine.min(cosine);
        }
        if positive && i >= 4 {
            assert_eq!(
                reference_rows,
                i - 3,
                "expected one then two positive faces"
            );
        }
        println!("frame {i}: {w}×{h} padded, {reference_rows} detected");
    }
    assert!(f.0.is_empty());
    println!(
        "{crops} pixel-exact crops, {frames} detector frames ({} heads), {positives} detected-face embeddings",
        frames * 12
    );
    println!(
        "YuNet max abs {worst_head:.8}, eight shared-crop SFace embeddings max abs {worst_embedding:.8}, lowest cosine {min_cosine:.10}"
    );
}

#[test]
fn bad_landmarks_fail_closed() {
    let frame = Frame::from_bgr(8, 8, vec![0; 8 * 8 * 3]).unwrap();
    assert!(matches!(
        align_crop(&frame, &[[0.0; 2]; 5]),
        Err(Error::Alignment)
    ));
    assert!(matches!(
        align_crop(&frame, &[[f32::NAN; 2]; 5]),
        Err(Error::Alignment)
    ));
}
