//! `faceid-engine` — the root broker and the unprivileged scanner.
//!
//! With systemd `Accept=yes` + `StandardInput=socket`, fd 0 and fd 1 *are* the
//! accepted connection for exactly one verification. `serve` is the broker: it
//! owns the socket, the template store, the lockout and the audit log, and
//! hands the camera work to `scan`, which runs as the `faceid` user under
//! `faceid-scan@.service`. Nothing stays resident: both processes start when
//! PAM asks and exit after one request.

mod broker;
#[cfg(feature = "candidate-scanner")]
mod candidate_gallery;
#[cfg(feature = "candidate-scanner")]
mod candidate_scan;
#[cfg(feature = "omaface-compat")]
mod product_camera;
#[cfg(feature = "omaface-compat")]
mod product_enroll;
#[cfg(feature = "omaface-compat")]
mod product_gallery;
mod scanner;
mod wire;

use faceid_core::config::Config;
#[cfg(not(feature = "candidate-scanner"))]
use faceid_core::pipeline::{Channel, ChannelEvent};
#[cfg(not(feature = "candidate-scanner"))]
use faceid_core::protocol::Reply;
use faceid_core::{Result, config_path, model_dir};

fn main() {
    let args: Vec<String> = std::env::args_os()
        .map(|arg| arg.to_string_lossy().into_owned())
        .collect();
    // Only the product gallery dispatcher may write candidate enrollments.
    #[cfg(feature = "candidate-scanner")]
    if matches!(
        args.get(1).map(String::as_str),
        Some("template-remove" | "template-rename")
    ) {
        eprintln!("faceid-engine: candidate build: template writes are disabled");
        std::process::exit(1);
    }
    let fallback = || match args.get(1).map(String::as_str) {
        Some("serve") => broker::serve(),
        Some("scan") => scanner::scan().map(|_| 0),
        Some("enroll") => broker::enroll(&args).map(|_| 0),
        Some("calibrate") => calibrate().map(|_| 0),
        Some("selftest") => selftest().map(|_| 0),
        Some("config-set") => config_set(&args).map(|_| 0),
        Some("note-password") => note_password(&args).map(|_| 0),
        Some("template-remove") => template_remove(&args).map(|_| 0),
        Some("template-rename") => template_rename(&args).map(|_| 0),
        Some("emitter-enable") => emitter_enable(&args).map(|_| 0),
        Some("emitter-check") => emitter_check().map(|_| 0),
        #[cfg(all(feature = "test-hooks", not(feature = "candidate-scanner")))]
        Some("enroll-image") => enroll_image(&args).map(|_| 0),
        Some("status") => status().map(|_| 0),
        _ => {
            eprintln!(
                "usage: faceid-engine serve|scan|enroll|calibrate|selftest|config-set|note-password|template-remove|template-rename|emitter-enable|emitter-check|status"
            );
            Ok(2)
        }
    };
    #[cfg(feature = "omaface-compat")]
    let code = product_gallery::dispatch(&args)
        .or_else(|| product_camera::dispatch(&args))
        .unwrap_or_else(fallback);
    #[cfg(not(feature = "omaface-compat"))]
    let code = fallback();
    match code {
        Ok(c) => std::process::exit(c),
        Err(e) => {
            // A scanner failure must never look like a successful match.
            eprintln!("faceid-engine: {e}");
            std::process::exit(1);
        }
    }
}

#[cfg(not(feature = "candidate-scanner"))]
pub(crate) struct PrintChannel;
#[cfg(not(feature = "candidate-scanner"))]
impl Channel for PrintChannel {
    fn emit(&mut self, reply: &Reply) -> Result<()> {
        // Enrollment runs with a person watching the terminal, so the two
        // guidance statuses get words instead of wire tokens. Every other
        // reply stays exactly as it went over the socket.
        match reply {
            Reply::Status(faceid_core::protocol::Status::Enroll {
                pose,
                filled,
                total,
            }) => println!("enroll {filled}/{total}: {pose} — {}", enroll_hint(pose)),
            Reply::Status(faceid_core::protocol::Status::Hint(hint)) => {
                println!("enroll: {}", hint_text(hint))
            }
            Reply::Status(faceid_core::protocol::Status::Preview { x, y, w, h }) => {
                for line in faceid_core::preview::braille(*x, *y, *w, *h) {
                    println!("  {line}");
                }
            }
            _ => println!("{}", reply.wire()),
        }
        Ok(())
    }
    fn poll(&mut self) -> Option<ChannelEvent> {
        None
    }
}

#[cfg(not(feature = "candidate-scanner"))]
fn enroll_hint(pose: &str) -> &'static str {
    match pose {
        "left" => "turn left",
        "right" => "turn right",
        "up" => "look up",
        "down" => "look down",
        _ => "hold still",
    }
}

#[cfg(not(feature = "candidate-scanner"))]
fn hint_text(hint: &str) -> &'static str {
    match hint {
        "closer" => "move a little closer",
        _ => "hold still",
    }
}

pub(crate) fn require_root() -> Result<()> {
    // The e2e harness runs the real engine as an ordinary user against a
    // temporary state root. test-hooks is never enabled in shipped builds.
    #[cfg(feature = "test-hooks")]
    if faceid_core::test_root().is_some() {
        return Ok(());
    }
    if unsafe { libc::geteuid() } != 0 {
        return Err(faceid_core::Error::Policy(
            "this command must run as root (use pkexec)".into(),
        ));
    }
    Ok(())
}

/// Frames captured for a capability profile. A second of camera at a normal
/// frame rate is enough to see the lit/unlit alternation of an IR sensor.
const CALIBRATION_FRAMES: u32 = 30;

/// Record what this sensor actually does, once per camera. Only non-security
/// parameters are stored; the cosine thresholds stay in the config file.
fn calibrate() -> Result<()> {
    require_root()?;
    let cfg = Config::load(config_path())?;
    let camera = faceid_core::camera::pick(&cfg)?;
    let _ = faceid_core::emitter::apply_for_capture(&camera, &cfg.emitter);
    let mut capture = faceid_core::camera::Capture::open(&camera)?;
    let (width, height) = capture.size();
    let mut filter = faceid_core::dark::DarkFilter::new();
    let (mut dark_sum, mut dark_frames) = (0.0f32, 0u32);
    for _ in 0..CALIBRATION_FRAMES {
        let frame = capture.next_frame()?;
        let grey = frame.grey()?;
        let mean = faceid_core::dark::grid_mean(&grey);
        if filter.reject(mean) {
            dark_sum += mean;
            dark_frames += 1;
        }
    }
    let profile = faceid_core::caps::Profile {
        version: faceid_core::caps::VERSION,
        key: faceid_core::caps::camera_key(&camera)?,
        path: camera.path.display().to_string(),
        name: camera.name.clone(),
        serial: camera.serial.clone(),
        is_ir: camera.is_ir,
        format: format!("{:?}", capture.format()),
        width,
        height,
        y16_bits: capture.y16_bits(),
        dark_mean: if dark_frames > 0 {
            dark_sum / dark_frames as f32
        } else {
            0.0
        },
        lit_mean: filter.level(),
        min_face_width: faceid_core::caps::min_face_width(cfg.min_face_width, width),
        roi_metering: faceid_core::meter::caps(&camera).roi,
        emitter: faceid_core::emitter::plan(&camera)
            .ok()
            .and_then(|p| p.action.map(|(control, _)| control.name)),
        calibrated: unix_now(),
    };
    let path = profile.save()?;
    println!("camera  : {}", camera.label());
    println!(
        "format  : {:?} {width}x{height}{}",
        capture.format(),
        if profile.y16_bits > 0 {
            format!(" ({} significant bits)", profile.y16_bits)
        } else {
            String::new()
        }
    );
    println!(
        "levels  : lit {:.1}, dark {:.1}",
        profile.lit_mean, profile.dark_mean
    );
    println!(
        "metering: {}",
        if profile.roi_metering {
            "UVC ROI (follows the face)"
        } else {
            "whole-frame"
        }
    );
    println!("emitter : {}", profile.emitter.as_deref().unwrap_or("none"));
    println!("min face: {:.0} px at this width", profile.min_face_width);
    println!("profile : {} -> {}", profile.key, path.display());
    Ok(())
}

/// `faceid emitter --check`: capture one second and classify the light.
/// This reads frames, so it runs as root like calibrate; the user-facing
/// command only asks for it when the person wants a measurement.
fn emitter_check() -> Result<()> {
    require_root()?;
    let cfg = Config::load(config_path())?;
    let camera = faceid_core::camera::pick(&cfg)?;
    let applied = faceid_core::emitter::apply_for_capture(&camera, &cfg.emitter);
    let mut capture = faceid_core::camera::Capture::open(&camera)?;
    let mut means = Vec::with_capacity(CALIBRATION_FRAMES as usize);
    for _ in 0..CALIBRATION_FRAMES {
        let frame = capture.next_frame()?;
        means.push(faceid_core::dark::grid_mean(&frame.grey()?));
    }
    let class = faceid_core::emitter::classify_means(&means);
    let min = means.iter().copied().fold(f32::INFINITY, f32::min);
    let max = means.iter().copied().fold(0.0f32, f32::max);
    let avg = means.iter().sum::<f32>() / means.len() as f32;
    println!("camera  : {}", camera.label());
    println!(
        "frames  : {} (mean {avg:.1}, min {min:.1}, max {max:.1})",
        means.len()
    );
    println!("emitter : {class}");
    if let Some(note) = applied {
        println!("applied : {note}");
    }
    match class {
        "pulsing" => println!("          the IR light alternates lit/unlit, the normal pattern"),
        "dark" => println!("          no usable light; try `faceid emitter --enable --yes`"),
        _ => println!("          steady illumination (ambient or an always-on emitter)"),
    }
    Ok(())
}

fn unix_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn selftest() -> Result<()> {
    let cfg = Config::load(config_path())?;
    let (cameras, chosen) = faceid_core::pipeline::camera_report(&cfg)?;
    let models_ok = faceid_core::models::verify_checksums(&model_dir()).is_ok();
    let camera_ok = chosen.is_some();
    println!(
        "{}",
        serde_json::json!({
            "models": models_ok,
            "cameras": cameras.len(),
            "chosen": chosen.as_ref().map(|c| c.path.display().to_string()),
            "ir": chosen.as_ref().map(|c| c.is_ir).unwrap_or(false),
            "device": cfg.device,
        })
    );
    if !models_ok || !camera_ok {
        std::process::exit(1);
    }
    Ok(())
}

fn config_set(args: &[String]) -> Result<()> {
    require_root()?;
    let key = args
        .get(2)
        .ok_or_else(|| faceid_core::Error::Config("config-set needs a key".into()))?;
    let value = args
        .get(3)
        .ok_or_else(|| faceid_core::Error::Config("config-set needs a value".into()))?;
    let mut cfg = Config::load(config_path())?;
    cfg.set(key, value)?;
    cfg.write(config_path())
}

fn note_password(args: &[String]) -> Result<()> {
    require_root()?;
    let user = args
        .get(2)
        .ok_or_else(|| faceid_core::Error::Policy("note-password needs <user>".into()))?;
    faceid_core::policy::Lockout::clear_locked(user).map(|_| ())
}

/// Test-only: enroll a face from a JPEG instead of a live camera. Lets the
/// end-to-end test prove TemplateStore save/load and a real `Verdict::Ok`
/// without hardware or a root-owned state directory.
#[cfg(feature = "test-hooks")]
fn enroll_image(args: &[String]) -> Result<()> {
    use faceid_core::frame::Grey;
    use faceid_core::models::{AnchorConfig, ModelSet};
    use faceid_core::store::TemplateStore;

    let user = args.get(2).ok_or_else(|| {
        faceid_core::Error::Policy("enroll-image needs <user> <label> <jpeg>".into())
    })?;
    let label = args.get(3).map(String::as_str).unwrap_or("default");
    let path = args
        .get(4)
        .ok_or_else(|| faceid_core::Error::Policy("enroll-image needs a JPEG path".into()))?;
    let grey = Grey::from_jpeg(&std::fs::read(path)?)?;
    let mut models = ModelSet::open(&model_dir())?;
    let faces = models.detect(&grey, &AnchorConfig::default())?;
    let face = faces
        .into_iter()
        .max_by(|a, b| {
            a.score
                .partial_cmp(&b.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .ok_or_else(|| faceid_core::Error::Model("no face in enroll image".into()))?;
    let crop = faceid_core::geometry::align(&grey, &face, models.align_size());
    let embedding = models.embed(&crop)?;
    let mut store = TemplateStore::load(user)?;
    store.add(label, embedding, false); // a visible-light appearance
    store.save(user)?;
    println!("enrolled '{label}' for {user}: 128-float embedding, no image stored");
    Ok(())
}

/// Dry-run by default; `--yes` performs the one allowlisted write. Only an
/// IR camera with a recognised emitter control is touched.
fn emitter_enable(args: &[String]) -> Result<()> {
    require_root()?;
    let write = args.iter().any(|a| a == "--yes");
    let cfg = Config::load(config_path())?;
    let (cameras, _) = faceid_core::pipeline::camera_report(&cfg)?;
    let mut candidates = 0;
    for info in &cameras {
        if !info.is_ir {
            continue;
        }
        match faceid_core::emitter::plan(info) {
            Ok(plan) => {
                println!("{} ({})", plan.path.display(), plan.name);
                for note in &plan.notes {
                    println!("  {note}");
                }
                if let Some((control, value)) = &plan.action {
                    candidates += 1;
                    if write {
                        println!("  {}", faceid_core::emitter::apply(&plan)?);
                    } else {
                        println!(
                            "  would set {} = {} (re-run with --yes)",
                            control.name, value
                        );
                    }
                }
            }
            Err(e) => println!("{}: {e}", info.path.display()),
        }
    }
    if candidates == 0 {
        return Err(faceid_core::Error::Camera(
            "no recognised IR emitter control; use linux-enable-ir-emitter if the picture is dark"
                .into(),
        ));
    }
    Ok(())
}

fn template_remove(args: &[String]) -> Result<()> {
    require_root()?;
    let user = args
        .get(2)
        .ok_or_else(|| faceid_core::Error::Policy("template-remove needs <user>".into()))?;
    let which = args.get(3).map(String::as_str).unwrap_or("all");
    let cfg = Config::load(config_path())?;
    let mut store = faceid_core::store::TemplateStore::load(user)?;
    let removed = store.remove(which);
    println!("removed {removed} appearance(s)");
    store.save_with(
        user,
        cfg.template_storage,
        &faceid_core::seal::SystemdCredsSealer,
    )
}

fn template_rename(args: &[String]) -> Result<()> {
    require_root()?;
    let usage = || faceid_core::Error::Policy("template-rename needs <user> <old> <new>".into());
    let user = args.get(2).ok_or_else(usage)?;
    let old = args.get(3).ok_or_else(usage)?;
    let new = args.get(4).ok_or_else(usage)?;
    let cfg = Config::load(config_path())?;
    let mut store = faceid_core::store::TemplateStore::load(user)?;
    let moved = store.rename(old, new)?;
    if moved == 0 {
        return Err(faceid_core::Error::Policy(format!("no appearance '{old}'")));
    }
    store.save_with(
        user,
        cfg.template_storage,
        &faceid_core::seal::SystemdCredsSealer,
    )?;
    println!("renamed '{old}' to '{new}' ({moved} template(s))");
    Ok(())
}

fn status() -> Result<()> {
    let cfg = Config::load(config_path())?;
    let uid = unsafe { libc::getuid() };
    let session = faceid_core::logind::active_session(Some(uid));
    println!(
        "{}",
        serde_json::json!({
            "plugin": faceid_core::PLUGIN_ID,
            "version": env!("CARGO_PKG_VERSION"),
            "models_dir": model_dir().display().to_string(),
            "device": cfg.device,
            "emitter": cfg.emitter,
            "attention": cfg.attention,
            "lock": cfg.lock,
            "sudo": cfg.sudo,
            "polkit": cfg.polkit,
            "requireSession": cfg.require_session,
            "session": session.as_ref().map(|s| s.id.clone()),
            "seat": session.as_ref().map(|s| s.seat.clone()),
        })
    );
    Ok(())
}
