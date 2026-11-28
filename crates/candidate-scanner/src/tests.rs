use super::*;
use crate::broker::GalleryStore;
use crate::camera::Packet;
use faceid_core::{config::StorageMode, seal::Sealer};
use omaface_original_attention::{Assessment, Verdict};
use omaface_original_frame::Format;
use omaface_original_recognition::Detection;
use omaface_original_verify::Measurements;
use std::time::Duration;
use std::{
    collections::VecDeque,
    fs,
    os::unix::fs::{PermissionsExt, symlink},
};

struct Tape {
    lane: Camera,
    values: VecDeque<Option<u8>>,
}

impl Tape {
    fn ir(values: impl IntoIterator<Item = Option<u8>>) -> Self {
        Self {
            lane: Camera::Ir,
            values: values.into_iter().collect(),
        }
    }
}

impl Source for Tape {
    fn lane(&self) -> Camera {
        self.lane
    }
    fn format(&self) -> Format {
        if self.lane == Camera::Ir {
            Format::Grey
        } else {
            Format::Yuyv
        }
    }
    fn width(&self) -> usize {
        128
    }
    fn next(&mut self, timeout: Duration) -> Result<Option<Packet>, Error> {
        assert!(timeout <= Duration::from_millis(500));
        Ok(self.values.pop_front().map(|value| {
            let (stride, bytes) = match (self.lane, value) {
                (Camera::Ir, Some(v)) => (128, vec![v; 128 * 80]),
                (Camera::Rgb, Some(v)) => (256, [v, 128].repeat(128 * 80)),
                (_, None) => (0, Vec::new()),
            };
            Packet {
                width: 128,
                height: 80,
                stride,
                bytes_used: bytes.len(),
                bytes,
            }
        }))
    }
}

#[derive(Default)]
struct Client {
    updates: Vec<Status>,
    cancel_after: Option<Status>,
}

impl Channel for Client {
    fn poll(&mut self) -> Control {
        if self.cancel_after.is_some() && self.updates.last() == self.cancel_after.as_ref() {
            Control::Password
        } else {
            Control::Continue
        }
    }
    fn update(&mut self, event: Event) -> std::io::Result<()> {
        if let Event::Verify(update) = event {
            assert!(update.finished.is_none());
            self.updates.extend(update.status);
        }
        Ok(())
    }
}

struct Models<'a> {
    lane: Camera,
    frames: &'a Cell<usize>,
}

impl Measurements for Models<'_> {
    fn camera(&self) -> Camera {
        self.lane
    }
    fn enrolled(&self) -> bool {
        true
    }
    fn detect(
        &mut self,
        _: &Frame,
        width: f32,
    ) -> Result<Detection, omaface_original_verify::Error> {
        self.frames.set(self.frames.get() + 1);
        Ok(Detection::new(
            vec![Face {
                score: 0.99,
                bounds: [20.0, 12.0, 40.0, 40.0],
                landmarks: [
                    [24.0, 28.0],
                    [42.0, 28.0],
                    [33.0, 36.0],
                    [24.0, 44.0],
                    [42.0, 44.0],
                ],
            }],
            width,
        ))
    }
    fn identity(
        &mut self,
        _: &Frame,
        _: &Face,
    ) -> Result<omaface_original_scorer::Match, omaface_original_verify::Error> {
        Ok(omaface_original_scorer::Match {
            score: 0.8,
            appearance: Some(0),
        })
    }
    fn attention(
        &mut self,
        _: &Frame,
        _: &Face,
        _: Option<usize>,
    ) -> Result<Assessment, omaface_original_verify::Error> {
        Ok(Assessment {
            verdict: Verdict::Attentive,
            eyes: Some(0.31),
            gaze: Some([0.0; 2]),
        })
    }
    fn live(&mut self, _: &Frame, _: &Face) -> Result<f32, omaface_original_verify::Error> {
        // Qualifying identity alone cannot yield a webcam match.
        Ok(0.4)
    }
}

fn config(camera: Camera) -> Config {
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

#[test]
fn dark_preflight_stops_before_opening_models() {
    let mut client = Client::default();
    let tape = Tape::ir([Some(0); 5]);
    let result = verify_with::<Models<'_>>(tape, 5, config(Camera::Ir), &mut client, || {
        panic!("covered camera reached model loading")
    });
    assert!(matches!(result, Err(Error::Stopped(Stop::Covered))));
    assert!(client.updates.is_empty());
}

#[test]
fn preflight_glimpse_and_unusable_frames_keep_ir_streak() {
    let mut client = Client::default();
    let count = Cell::new(0);
    let tape = Tape::ir([
        Some(0),
        Some(100),
        Some(100),
        None,
        Some(4),
        Some(100),
        Some(100),
    ]);
    let result = verify_with(tape, 5, config(Camera::Ir), &mut client, || {
        Ok(Models {
            lane: Camera::Ir,
            frames: &count,
        })
    });
    let result = result.unwrap();
    assert_eq!(
        (result.outcome, result.strike),
        (Outcome::Match, Strike::Clear)
    );
    assert_eq!(result.score, Some(0.8));
    assert_eq!(count.get(), 3);
    assert_eq!(client.updates, [Status::Scanning, Status::Face]);
}

#[test]
fn corrupt_preflight_is_not_a_closed_shutter() {
    let mut client = Client::default();
    let tape = Tape::ir([Some(0), None]);
    let result = verify_with::<Models<'_>>(tape, 5, config(Camera::Ir), &mut client, || {
        Err(Error::Models)
    });
    assert!(matches!(result, Err(Error::Models)));
}

#[test]
fn rgb_pad_and_password_cancel_are_in_the_worker_path() {
    use omaface_original_verify::LivenessFailure;
    let mut client = Client::default();
    let count = Cell::new(0);
    let tape = Tape {
        lane: Camera::Rgb,
        values: VecDeque::from([Some(120); 9]),
    };
    let result = verify_with(tape, 5, config(Camera::Rgb), &mut client, || {
        Ok(Models {
            lane: Camera::Rgb,
            frames: &count,
        })
    });
    assert_eq!(count.get(), 8);
    let result = result.unwrap();
    assert_eq!(
        (result.outcome, result.strike),
        (
            Outcome::Liveness(LivenessFailure::Spoof),
            Strike::Add { sticky: true }
        )
    );

    let mut client = Client {
        cancel_after: Some(Status::Face),
        ..Client::default()
    };
    let tape = Tape::ir([Some(120); 5]);
    let result = verify_with(tape, 5, config(Camera::Ir), &mut client, || {
        Ok(Models {
            lane: Camera::Ir,
            frames: &count,
        })
    });
    assert!(matches!(result, Err(Error::Stopped(Stop::Declined))));
}

struct TestKey(u8, bool);

impl Sealer for TestKey {
    fn name(&self) -> &'static str {
        "fixture"
    }
    fn available(&self) -> bool {
        self.1
    }
    fn seal(&self, bytes: &[u8]) -> faceid_core::Result<Vec<u8>> {
        Ok(std::iter::once(self.0)
            .chain(bytes.iter().map(|b| b ^ self.0))
            .collect())
    }
    fn unseal(&self, sealed: &[u8]) -> faceid_core::Result<Vec<u8>> {
        let Some(body) = sealed.strip_prefix(&[self.0]) else {
            return Err(faceid_core::Error::TemplateKey("wrong fixture key".into()));
        };
        Ok(body.iter().map(|b| b ^ self.0).collect())
    }
}

fn fresh(lane: Camera) -> Capture {
    let mut enrollment = Enrollment::new(lane, 35, false);
    let mut embedding = [0.0; 128];
    embedding[0] = 1.0;
    let mut tick = 0;
    let mut add = |yaw, pitch| {
        tick += 1;
        enrollment
            .observe(
                Duration::from_millis(tick),
                Observation {
                    count: 1,
                    face: Some(omaface_original_enrollment::Face {
                        in_view: true,
                        width: 80.0,
                        confidence: 0.99,
                        pose: Pose { yaw, pitch },
                    }),
                },
                || None,
                || Some(embedding),
            )
            .unwrap();
    };
    for _ in 0..6 {
        add(0.0, 0.5);
    }
    for i in 0..24 {
        let angle = (i as f32 + 0.5) * std::f32::consts::TAU / 24.0;
        add(angle.sin() * 0.25, 0.5 + angle.cos() * 0.18);
    }
    enrollment
        .finish(Duration::from_millis(tick), false)
        .unwrap()
}

#[test]
fn lanes_reflect_the_gallery_appearances() {
    let mut ir = Gallery::default();
    ir.append(fresh(Camera::Ir), "ir", "fixture").unwrap();
    assert_eq!(
        lanes(&ir.encode().unwrap()).unwrap(),
        Lanes {
            ir: true,
            rgb: false
        }
    );

    let mut rgb = Gallery::default();
    rgb.append(fresh(Camera::Rgb), "rgb", "fixture").unwrap();
    assert_eq!(
        lanes(&rgb.encode().unwrap()).unwrap(),
        Lanes {
            ir: false,
            rgb: true
        }
    );

    let mut both = Gallery::default();
    both.append(fresh(Camera::Ir), "ir", "fixture").unwrap();
    both.append(fresh(Camera::Rgb), "rgb", "fixture").unwrap();
    let lanes = lanes(&both.encode().unwrap()).unwrap();
    assert!(lanes.has(Camera::Ir) && lanes.has(Camera::Rgb));
}

#[test]
fn sealed_candidate_publication_is_isolated_and_guarded() {
    let root = tempfile::tempdir().unwrap();
    fs::set_permissions(root.path(), fs::Permissions::from_mode(0o700)).unwrap();
    let installed = root.path().join("templates.json");
    let legacy = root.path().join("faces.yml");
    fs::write(&installed, b"installed").unwrap();
    fs::write(&legacy, b"legacy").unwrap();
    let store = GalleryStore::open(root.path(), 1000, StorageMode::Sealed).unwrap();
    let key = TestKey(11, true);
    let gallery = |snapshot: Vec<u8>| Gallery::decode(&snapshot).unwrap();
    assert!(
        gallery(store.snapshot_with(&key).unwrap())
            .appearances()
            .is_empty()
    );
    assert!(
        store
            .append_with(
                fresh(Camera::Ir),
                "first",
                "fixture",
                &TestKey(11, false),
                || true
            )
            .is_err()
    );
    store
        .append_with(fresh(Camera::Ir), "first", "fixture", &key, || true)
        .unwrap();
    let before = store.snapshot_with(&key).unwrap();
    assert_eq!(
        gallery(before.clone()).appearances()[0].camera(),
        Camera::Ir
    );
    assert!(
        store
            .append_with(fresh(Camera::Rgb), "second", "fixture", &key, || false)
            .is_err()
    );
    assert_eq!(store.snapshot_with(&key).unwrap(), before);
    assert!(store.snapshot_with(&TestKey(12, true)).is_err());

    let path = root
        .path()
        .join("omaface-original-candidate-v1/1000.gallery");
    let mut bytes = fs::read(&path).unwrap();
    assert!(bytes.starts_with(b"FACEID-SEALED-1\n"));
    assert!(!bytes.windows(5).any(|w| w == b"first"));
    assert_eq!(
        fs::metadata(&path).unwrap().permissions().mode() & 0o777,
        0o600
    );
    let other = GalleryStore::open(root.path(), 1001, StorageMode::Sealed).unwrap();
    let other_path = path.with_file_name("1001.gallery");
    fs::copy(&path, &other_path).unwrap();
    assert!(matches!(
        other.snapshot_with(&key),
        Err(crate::broker::Error::WrongOwner)
    ));
    *bytes.last_mut().unwrap() ^= 1;
    fs::write(&path, bytes).unwrap();
    assert!(store.snapshot_with(&key).is_err());
    assert_eq!(fs::read(installed).unwrap(), b"installed");
    assert_eq!(fs::read(legacy).unwrap(), b"legacy");
}

#[test]
fn path_and_storage_policy_refuse_unsafe_inputs() {
    let root = tempfile::tempdir().unwrap();
    fs::set_permissions(root.path(), fs::Permissions::from_mode(0o755)).unwrap();
    assert!(matches!(
        GalleryStore::open(root.path(), 10, StorageMode::Auto),
        Err(crate::broker::Error::UnsafeDirectory)
    ));
    fs::set_permissions(root.path(), fs::Permissions::from_mode(0o700)).unwrap();
    let store = GalleryStore::open(root.path(), 10, StorageMode::Plain).unwrap();
    let key = TestKey(1, false);
    store
        .append_with(fresh(Camera::Rgb), "fixture", "fixture", &key, || true)
        .unwrap();
    let sealed = GalleryStore::open(root.path(), 10, StorageMode::Sealed).unwrap();
    assert!(sealed.snapshot_with(&key).is_err());
    let path = root.path().join("omaface-original-candidate-v1/10.gallery");
    fs::remove_file(&path).unwrap();
    let legacy = root.path().join("faces.yml");
    fs::write(&legacy, b"legacy").unwrap();
    symlink(&legacy, path).unwrap();
    assert!(store.snapshot_with(&key).is_err());
    assert!(
        store
            .append_with(fresh(Camera::Rgb), "x", "fixture", &key, || true)
            .is_err()
    );
    assert_eq!(fs::read(legacy).unwrap(), b"legacy");
}

#[test]
fn concurrent_appends_and_sealed_auto_policy_preserve_data() {
    let root = tempfile::tempdir().unwrap();
    fs::set_permissions(root.path(), fs::Permissions::from_mode(0o700)).unwrap();
    let store = GalleryStore::open(root.path(), 50, StorageMode::Auto).unwrap();
    let key = TestKey(9, true);
    std::thread::scope(|scope| {
        let run = |name| {
            store
                .append_with(fresh(Camera::Ir), name, "fixture", &key, || true)
                .unwrap()
        };
        let first = scope.spawn(move || run("first"));
        let second = scope.spawn(move || run("second"));
        assert_ne!(first.join().unwrap(), second.join().unwrap());
    });
    let before = store.snapshot_with(&key).unwrap();
    assert_eq!(Gallery::decode(&before).unwrap().appearances().len(), 2);
    assert!(
        store
            .append_with(
                fresh(Camera::Ir),
                "third",
                "fixture",
                &TestKey(9, false),
                || true
            )
            .is_err()
    );
    assert_eq!(store.snapshot_with(&key).unwrap(), before);
}

#[test]
#[ignore = "run verify.sh with the public fixture and model cache"]
fn isolated_broker_and_worker() {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let root = tempfile::tempdir().unwrap();
    fs::set_permissions(root.path(), fs::Permissions::from_mode(0o700)).unwrap();
    let key = TestKey(17, true);
    let store = GalleryStore::open(root.path(), 1010, StorageMode::Sealed).unwrap();
    for lane in [Camera::Ir, Camera::Rgb] {
        store
            .append_with(fresh(lane), "fixture", "fixture", &key, || true)
            .unwrap();
    }
    let snapshot = store.snapshot_with(&key).unwrap();
    let test = std::env::current_exe().unwrap();
    let image = std::env::var_os("CANDIDATE_FIXTURE_JPEG").unwrap();
    let models = std::env::var_os("CANDIDATE_MODEL_DIR").unwrap();
    for lane in ["ir", "rgb"] {
        let mut worker = Command::new("bwrap")
            .args([
                "--unshare-all",
                "--die-with-parent",
                "--new-session",
                "--clearenv",
                "--ro-bind",
                "/usr",
                "/usr",
                "--symlink",
                "usr/lib",
                "/lib",
                "--symlink",
                "usr/lib",
                "/lib64",
                "--dev",
                "/dev",
                "--proc",
                "/proc",
                "--setenv",
                "ORT_DYLIB_PATH",
                "/usr/lib/libonnxruntime.so",
                "--setenv",
                "CANDIDATE_LANE",
                lane,
                "--ro-bind",
            ])
            .arg(&image)
            .args(["/frame.jpg", "--ro-bind"])
            .arg(&models)
            .args(["/models", "--ro-bind"])
            .arg(&test)
            .args([
                "/worker",
                "--chdir",
                "/",
                "/worker",
                "tests::isolated_worker",
                "--exact",
                "--ignored",
                "--nocapture",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        worker.stdin.take().unwrap().write_all(&snapshot).unwrap();
        let output = worker.wait_with_output().unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success(),
            "{lane}: {stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(stdout.contains(&format!(
            "isolated candidate {lane}: models and scan exercised"
        )));
        assert!(!stdout.lines().any(|line| line.starts_with("RESULT")));
    }
    assert_eq!(store.snapshot_with(&key).unwrap(), snapshot);
}

#[test]
#[ignore = "started with a snapshot pipe by isolated_broker_and_worker"]
fn isolated_worker() {
    use std::io::Read as _;

    assert!(!Path::new("/var/lib").exists());
    assert!(!Path::new("/dev/video0").exists() && !Path::new("/dev/tpmrm0").exists());
    let lane = std::env::var("CANDIDATE_LANE").unwrap();
    let camera = if lane == "ir" {
        Camera::Ir
    } else {
        Camera::Rgb
    };
    let mut snapshot = Vec::new();
    std::io::stdin()
        .take(1024 * 1024 + 1)
        .read_to_end(&mut snapshot)
        .unwrap();
    assert_eq!(Gallery::decode(&snapshot).unwrap().appearances().len(), 2);
    let bytes = fs::read("/frame.jpg").unwrap();
    let layout = omaface_original_frame::Layout {
        width: 360,
        height: 360,
        stride: 0,
        format: Format::Mjpeg,
    };
    let frame = omaface_original_frame::Decoder::default()
        .decode(layout, &bytes, bytes.len())
        .unwrap();
    assert_eq!(frame.size(), (360, 360));
    let (format, bytes) = if camera == Camera::Ir {
        (Format::Grey, frame.grey().to_vec())
    } else {
        (Format::Mjpeg, bytes)
    };
    struct ImageSource {
        lane: Camera,
        format: Format,
        bytes: Vec<u8>,
        remaining: u8,
    }
    impl Source for ImageSource {
        fn lane(&self) -> Camera {
            self.lane
        }
        fn format(&self) -> Format {
            self.format
        }
        fn width(&self) -> usize {
            360
        }
        fn next(&mut self, _: Duration) -> Result<Option<Packet>, Error> {
            if self.remaining == 0 {
                return Ok(None);
            }
            self.remaining -= 1;
            Ok(Some(Packet {
                width: 360,
                height: 360,
                stride: 0,
                bytes_used: self.bytes.len(),
                bytes: self.bytes.clone(),
            }))
        }
    }
    #[derive(Default)]
    struct DiagnosticClient(Vec<omaface_original_verify::Diagnostic>);
    impl Channel for DiagnosticClient {
        fn poll(&mut self) -> Control {
            Control::Continue
        }
        fn update(&mut self, update: Event) -> std::io::Result<()> {
            if let Event::Verify(update) = update {
                self.0.extend(update.diagnostic);
            }
            Ok(())
        }
    }
    let source = ImageSource {
        lane: camera,
        format,
        bytes: bytes.clone(),
        remaining: 2,
    };
    let cfg = Config {
        diagnostic: true,
        timeout: Duration::from_secs(15),
        ..config(camera)
    };
    let mut client = DiagnosticClient::default();
    let (outcome, strike) =
        verify(source, 5, cfg, &snapshot, Path::new("/models"), &mut client).unwrap();
    assert_eq!((outcome, strike), (Outcome::Rejected, Strike::Unchanged));
    assert_eq!(client.0.len(), 1);
    let report = client.0[0];
    assert!(report.score.is_finite() && report.score < cfg.threshold);
    assert!(report.attention.is_some());
    assert_eq!(report.live.is_some(), camera == Camera::Rgb);
    let source = ImageSource {
        lane: camera,
        format,
        bytes,
        remaining: 2,
    };
    match enroll(source, 5, cfg, Path::new("/models"), &mut client) {
        Err(Error::Enrollment(EnrollmentError::NotFinished)) => {}
        Err(e) => panic!("unexpected enrollment error: {e:?}"),
        Ok(_) => panic!("a static image completed enrollment"),
    }
    println!("isolated candidate {lane}: models and scan exercised");
}
