//! Opt-in matched-input evaluation. No per-sample results leave the sandbox.

use super::{Attention, Frame, Lane, RgbLiveness};
use omafaze_original_recognition::{Recognition, shared_cpu_environment};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufReader, Read, Write};
use std::path::{Component, Path};
use std::process::{Command, Stdio};

const MANIFEST_HEADER: &str = "lane\teyes\tpresentation\tidentity\tfile";
const PARTITIONED_HEADER: &str = "lane\teyes\tpresentation\tidentity\tfile\tpartition";
const MAX_DIMENSION: usize = 2048;
const MAX_SAMPLES: usize = 2000;
type Embedding = [f32; 128];

struct Sample<'a> {
    lane: Lane,
    eyes: &'a str,
    presentation: &'a str,
    identity: &'a str,
    file: &'a str,
    partition: Option<&'a str>,
}

fn samples(manifest: &str) -> Vec<Sample<'_>> {
    let mut lines = manifest.lines();
    let partitioned = match lines.next() {
        Some(MANIFEST_HEADER) => false,
        Some(PARTITIONED_HEADER) => true,
        _ => panic!("invalid manifest header"),
    };
    let mut seen = BTreeSet::new();
    let samples: Vec<_> = lines
        .enumerate()
        .map(|(index, line)| {
            let fields: Vec<_> = line.split('\t').collect();
            let (lane, eyes, presentation, identity, file, partition) = match fields.as_slice() {
                [lane, eyes, presentation, identity, file] if !partitioned => {
                    (lane, eyes, presentation, identity, file, None)
                }
                [lane, eyes, presentation, identity, file, partition]
                    if partitioned && matches!(*partition, "a" | "b") =>
                {
                    (lane, eyes, presentation, identity, file, Some(*partition))
                }
                _ => panic!(
                    "invalid field count or partition on manifest row {}",
                    index + 2
                ),
            };
            let lane = match *lane {
                "ir" => Lane::Ir,
                "rgb" => Lane::Rgb,
                _ => panic!("invalid lane on row {}", index + 2),
            };
            assert!(matches!(*eyes, "open" | "closed" | "-"));
            assert!(matches!(
                *presentation,
                "bona-fide" | "print" | "replay" | "attack" | "-"
            ));
            assert!(lane == Lane::Rgb || *presentation == "-", "PAD is RGB-only");
            assert!(!identity.is_empty(), "use '-' for unknown identity");
            assert!(!file.is_empty() && !file.contains('\0'));
            assert!(
                Path::new(file)
                    .components()
                    .all(|part| matches!(part, Component::Normal(_))),
                "image paths must stay relative to the sample directory"
            );
            assert!(seen.insert(*file), "duplicate image path");
            Sample {
                lane,
                eyes,
                presentation,
                identity,
                file,
                partition,
            }
        })
        .collect();
    assert!(!samples.is_empty() && samples.len() <= MAX_SAMPLES);
    samples
}

#[derive(Default)]
struct Tally {
    tested: usize,
    missing: [usize; 2],
    passed: [usize; 2],
    disagree: usize,
}

impl Tally {
    fn add(&mut self, decisions: [Option<bool>; 2]) {
        self.tested += 1;
        for (i, decision) in decisions.into_iter().enumerate() {
            self.missing[i] += usize::from(decision.is_none());
            self.passed[i] += usize::from(decision == Some(true));
        }
        self.disagree += usize::from(decisions[0] != decisions[1]);
    }
}

struct Measurement {
    eyes: f32,
    live: f32,
    embedding: Embedding,
}

fn word(input: &mut impl Read) -> [u8; 4] {
    let mut bytes = [0; 4];
    input
        .read_exact(&mut bytes)
        .expect("incomplete C++ sample response");
    bytes
}

fn read_measurement(input: &mut impl Read) -> Measurement {
    let eyes = f32::from_le_bytes(word(input));
    let live = f32::from_le_bytes(word(input));
    let embedding = std::array::from_fn(|_| f32::from_le_bytes(word(input)));
    assert!(eyes.is_finite() && (0.0..=1.0).contains(&live));
    assert!(embedding.iter().all(|v| v.is_finite()));
    Measurement {
        eyes,
        live,
        embedding,
    }
}

fn identity_match(enroll: &Embedding, probe: &Embedding, lane: Lane) -> bool {
    let threshold = if lane == Lane::Ir { 0.55 } else { 0.60 };
    let score = enroll
        .iter()
        .zip(probe)
        .map(|(&a, &b)| f64::from(a) * f64::from(b))
        .sum::<f64>() as f32;
    f64::from(score) >= threshold
}

#[test]
#[ignore = "needs the pinned models, C++ oracle and an approved sample directory"]
fn compare_corpus() {
    let manifest = std::fs::read_to_string("/samples/manifest.tsv").unwrap();
    let samples = samples(&manifest);
    let mut oracle = Command::new("/oracle")
        .arg("corpus")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut request = oracle.stdin.take().unwrap();
    let mut reply = BufReader::new(oracle.stdout.take().unwrap());
    let dir = Path::new("/models");
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(4));
    let env = shared_cpu_environment("corpus", threads).unwrap();
    let mut recognition = Recognition::open(&env, dir).unwrap();
    let attention = Attention::open(&env, dir).unwrap();
    let mut pad = RgbLiveness::open(&env, dir).unwrap();
    let mut totals = BTreeMap::<_, Tally>::new();
    let mut embeddings: Vec<(&Sample<'_>, [Option<Embedding>; 2])> = Vec::new();
    let mut detection_disagreements = 0;
    let mut comparable = 0;

    for sample in &samples {
        let lane = if sample.lane == Lane::Ir { "ir" } else { "rgb" };
        writeln!(request, "{lane}\t{}", sample.file).unwrap();
        let mut next = || u32::from_le_bytes(word(&mut reply)) as usize;
        let (width, height, expected_count) = (next(), next(), next());
        assert!(
            (1..=MAX_DIMENSION).contains(&width) && (1..=MAX_DIMENSION).contains(&height),
            "invalid C++ frame header {width}x{height}"
        );
        let mut bgr = vec![0; width * height * 3];
        reply.read_exact(&mut bgr).unwrap();
        let original = (expected_count == 1).then(|| read_measurement(&mut reply));
        let frame = Frame::from_bgr(width, height, bgr).unwrap();
        let detection = recognition.detect(&frame, 0.0).unwrap();
        detection_disagreements += usize::from(detection.count != expected_count);
        let candidate = (detection.count == 1).then(|| {
            let face = detection.largest.unwrap();
            Measurement {
                eyes: attention.eyes_open(&frame, &face).unwrap(),
                live: if sample.lane == Lane::Rgb {
                    pad.score(&frame, &face).unwrap()
                } else {
                    0.0
                },
                embedding: recognition.embed(&frame, &face).unwrap(),
            }
        });
        let measurements = [original, candidate];
        comparable += usize::from(measurements.iter().all(Option::is_some));
        let values = measurements.each_ref().map(Option::as_ref);
        if sample.eyes != "-" {
            totals
                .entry((lane, "eyes", sample.eyes))
                .or_default()
                .add(values.map(|r| r.map(|r| r.eyes >= sample.lane.eyes_open_at())));
        }
        if sample.presentation != "-" {
            totals
                .entry((lane, "pad", sample.presentation))
                .or_default()
                .add(values.map(|r| r.map(|r| r.live >= RgbLiveness::THRESHOLD)));
        }
        if sample.identity != "-" && matches!(sample.presentation, "-" | "bona-fide") {
            let current = measurements.map(|r| r.map(|r| r.embedding));
            for (other, previous) in &embeddings {
                if sample.lane != other.lane
                    || (sample.partition.is_some() && sample.partition == other.partition)
                {
                    continue;
                }
                let label = if sample.identity == other.identity {
                    "same"
                } else {
                    "different"
                };
                let decisions = std::array::from_fn(|i| {
                    Some(identity_match(
                        previous[i].as_ref()?,
                        current[i].as_ref()?,
                        sample.lane,
                    ))
                });
                totals
                    .entry((lane, "identity", label))
                    .or_default()
                    .add(decisions);
            }
            embeddings.push((sample, current));
        }
    }
    drop(request);
    assert_eq!(reply.read(&mut [0]).unwrap(), 0, "trailing oracle data");
    assert!(
        oracle.wait().unwrap().success(),
        "C++ oracle did not finish"
    );
    println!(
        "{} frames; both measured {comparable}; face-count disagreements {detection_disagreements}",
        samples.len()
    );
    for (lane, label) in [(Lane::Ir, "ir"), (Lane::Rgb, "rgb")] {
        let mut declared = BTreeSet::new();
        let mut measured = BTreeSet::new();
        for (sample, pair) in &embeddings {
            if sample.lane == lane {
                declared.insert(sample.identity);
                if pair.iter().all(Option::is_some) {
                    measured.insert(sample.identity);
                }
            }
        }
        if !declared.is_empty() {
            println!(
                "{label} identity coverage: {} of {} labeled subjects measured in both",
                measured.len(),
                declared.len()
            );
        }
    }
    println!(
        "lane gate label tested original-pass Rust-pass original-missing Rust-missing disagree"
    );
    for ((lane, gate, label), tally) in &totals {
        let [cpp_pass, rust_pass] = tally.passed;
        let [cpp_miss, rust_miss] = tally.missing;
        println!(
            "{lane} {gate} {label} {} {cpp_pass} {rust_pass} {cpp_miss} {rust_miss} {}",
            tally.tested, tally.disagree
        );
    }
    assert!(
        comparable > 0 && !totals.is_empty(),
        "no labeled comparison"
    );
    assert!(
        totals
            .values()
            .all(|r| r.missing.iter().all(|n| *n < r.tested)),
        "a labeled group has no usable comparison"
    );
    assert_eq!(detection_disagreements, 0, "face-count parity");
    assert_eq!(
        totals.values().map(|r| r.disagree).sum::<usize>(),
        0,
        "decision parity"
    );
}
