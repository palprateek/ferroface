//! Native setup and teardown. The interactive phase owns only the user's
//! desktop; a fixed-path elevated phase owns the system changes.

mod root;

use std::ffi::OsString;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};

use super::{captured, config_get, engine, mutate, native_engine, prefix, tsv, updates};

pub(super) fn run(command: &str, args: &[OsString]) -> ExitCode {
    let keep = match args {
        [] => Some(false),
        [flag] if flag == "--keep-data" => Some(true),
        _ => None,
    };
    let is_root = rustix::process::geteuid().is_root();
    let result = match command {
        "_setup-root" | "_teardown" if !is_root => Err("internal command".into()),
        "_setup-root" => match args {
            [login, webcam] if yes_or_no(login) && yes_or_no(webcam) => {
                root::setup(login == "yes", webcam == "yes").map(|()| 0)
            }
            _ => Err("usage: omafaze _setup-root <login> <webcam>".into()),
        },
        "_teardown" => match keep {
            Some(keep) => root::teardown(keep).map(|()| 0),
            None => Err("usage: omafaze _teardown [--keep-data]".into()),
        },
        "setup" if is_root => Err("run setup as your user; it asks for root itself".into()),
        "setup" => match args {
            [] => setup(false),
            [flag] if flag == "--dry-run" => setup(true),
            _ => Err("usage: omafaze setup [--dry-run]".into()),
        },
        "uninstall" if is_root => Err("run uninstall as your user; it asks for root itself".into()),
        "uninstall" => match keep {
            Some(_) => uninstall(args),
            None => Err("usage: omafaze uninstall [--keep-data]".into()),
        },
        _ => Err("unknown lifecycle operation".into()),
    };
    match result {
        Ok(code) => ExitCode::from(code),
        Err(error) => {
            eprintln!("omafaze: {error}");
            ExitCode::FAILURE
        }
    }
}

fn yes_or_no(value: &OsString) -> bool {
    value == "yes" || value == "no"
}

fn setup(dry_run: bool) -> Result<u8, String> {
    if dry_run {
        println!("Dry run: no elevation or changes to system or desktop settings.");
    }
    let engine = engine();
    if !engine.is_file() {
        return Err(format!(
            "Omafaze is not installed ({} is missing)",
            prefix().join("lib/omafaze").display()
        ));
    }
    if !native_engine(&engine) {
        return Err("setup requires the Rust Omafaze package".into());
    }
    println!("==> Checking this machine");
    if std::env::var_os("HOME")
        .map(PathBuf::from)
        .is_some_and(|home| {
            home.join(".config/omarchy/plugins/io.github.l0adn9.omaface")
                .exists()
        })
    {
        return Err("omaFace still has an Omarchy plugin installed for this user. Run `omaface uninstall --keep-data` first.".into());
    }
    root::check_payload()?;
    if !Command::new("timeout")
        .args(["5", "omarchy", "plugin", "list", "--json"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
        && !Path::new("/usr/share/omarchy/shell/plugins/lock/Service.qml").is_file()
    {
        return Err("this is for Omarchy 4 (omarchy and omarchy-shell not found)".into());
    }
    let login = root::sddm_in_use() && root::acceptable_login().is_ok();
    root::preflight_pam(login)?;
    if !login {
        println!("  note: SDDM login is not supported by the current layout");
    } else if super::autologin() {
        println!("  note: SDDM signs you in automatically, so its greeter does not show");
    }
    if captured(&engine, &["selftest"]).is_none() {
        return Err(
            "engine self-test failed: check onnxruntime-cpu and the installed model files".into(),
        );
    }

    println!("==> Finding the camera");
    let Some(camera) =
        captured(&engine, &["probe"]).or_else(|| captured(&engine, &["probe", "webcam"]))
    else {
        let _ = Command::new(&engine)
            .arg("cameras")
            .stdout(Stdio::inherit())
            .status();
        return Err("no camera found. If yours is listed above but not picked: omafaze set device /dev/videoN, then omafaze setup".into());
    };
    let webcam = tsv(&camera, 4) == "webcam";
    let scan_check = if webcam {
        ["check-camera", "webcam"].as_slice()
    } else {
        ["check-camera"].as_slice()
    };
    if captured(&engine, scan_check).is_none() {
        return Err("the selected camera format is not usable by the Rust scanner".into());
    }
    println!(
        "  {}: {} ({}, {} {})",
        if webcam { "Webcam" } else { "IR camera" },
        tsv(&camera, 1),
        tsv(&camera, 0),
        tsv(&camera, 3),
        tsv(&camera, 2)
    );
    if webcam {
        println!(
            "  Webcam scanning requires anti-spoofing and explicit consent for sudo and system prompts."
        );
    }
    if config_get(
        &fs::read_to_string(super::CONFIG).unwrap_or_default(),
        "device",
        "auto",
    ) != "auto"
    {
        println!("  (chosen with device=; omafaze set device auto picks an IR camera first)");
    }

    if dry_run {
        println!("==> System changes");
        root::preview_setup(login, webcam)?;
        println!("==> Desktop changes");
        if !updates::preview_install()? {
            return Ok(1);
        }
        let hook = hook_path()?;
        match pending_hook(&hook) {
            Ok(Some(_)) => println!("  Create {}", hook.display()),
            Ok(None) => println!("  Keep existing update hook: {}", hook.display()),
            Err(error) => println!("  Skip update hook: {error} ({})", hook.display()),
        }
        println!(
            "Preview complete. Privileged state, live activation, and password fallback were not tested."
        );
        return Ok(0);
    }

    // Resolve the exact executable/elevation path before touching the
    // desktop. If the session rejects handover, root is never invoked.
    let mut elevated = mutate::elevated(
        "_setup-root",
        &[
            if login { "yes" } else { "no" }.into(),
            if webcam { "yes" } else { "no" }.into(),
        ],
    )?;
    println!("==> Installing the shell plugin");
    if !updates::install()? {
        return Ok(1);
    }
    println!("==> Setting up the system (root)");
    let result = elevated.status();
    if !result.as_ref().is_ok_and(|status| status.success()) {
        updates::restore_stock()?;
        return match result {
            Ok(status) => Ok(status
                .code()
                .and_then(|n| u8::try_from(n).ok())
                .unwrap_or(1)),
            Err(e) => Err(format!(
                "system setup could not start; stock desktop restored: {e}"
            )),
        };
    }
    if let Err(e) = install_hook() {
        eprintln!("omafaze: could not install the user update hook: {e}");
    }
    println!("Next: omafaze enroll (legacy appearances are not imported)");
    println!("Your password keeps working. Undo with: omafaze uninstall");
    Ok(0)
}

fn uninstall(args: &[OsString]) -> Result<u8, String> {
    // Elevate before the handover: the omafaze polkit agent answers this
    // prompt, and handing the desktop back first would unregister it.
    let mut elevated = mutate::elevated("_teardown", args)?;
    println!("Removing the system parts (root)");
    let status = elevated
        .status()
        .map_err(|e| format!("cannot request authorization: {e}"))?;
    if !status.success() {
        return Ok(status
            .code()
            .and_then(|n| u8::try_from(n).ok())
            .unwrap_or(1));
    }
    println!("Handing the lock screen and polkit dialog back to Omarchy");
    if let Err(error) = updates::restore_stock() {
        return Err(format!(
            "system parts were removed, but the desktop handover failed: {error}; \
             run omafaze setup to restore face unlock, or fix the stock lock and retry"
        ));
    }
    updates::archive()?;
    let hook = hook_path()?;
    if hook.is_file() {
        // Remove only our copy, not a user replacement bearing the same name.
        let installed = prefix().join("share/omafaze/hooks/post-update");
        if fs::read(&installed)
            .ok()
            .zip(fs::read(&hook).ok())
            .is_some_and(|(a, b)| a == b)
        {
            fs::remove_file(&hook).map_err(|e| e.to_string())?;
        }
    }
    println!("The omafaze package is still installed; remove it with: sudo pacman -Rns omafaze");
    Ok(0)
}

fn hook_path() -> Result<PathBuf, String> {
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .ok_or("cannot find the user’s home directory")?;
    Ok(home.join(".config/omarchy/hooks/post-update.d/omafaze"))
}

fn pending_hook(target: &Path) -> Result<Option<Vec<u8>>, String> {
    let source = prefix().join("share/omafaze/hooks/post-update");
    let data = fs::read(source).map_err(|e| e.to_string())?;
    match fs::symlink_metadata(target) {
        Ok(old) if old.is_file() && fs::read(target).ok().as_deref() == Some(data.as_slice()) => {
            Ok(None)
        }
        Ok(_) => Err("an unmanaged omafaze update hook was left untouched".into()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Some(data)),
        Err(e) => Err(e.to_string()),
    }
}

fn install_hook() -> Result<(), String> {
    let target = hook_path()?;
    let Some(data) = pending_hook(&target)? else {
        return Ok(());
    };
    let parent = target.parent().ok_or("invalid update hook path")?;
    fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    let mut output = tempfile::NamedTempFile::new_in(parent).map_err(|e| e.to_string())?;
    std::io::Write::write_all(&mut output, &data).map_err(|e| e.to_string())?;
    output
        .as_file()
        .set_permissions(fs::Permissions::from_mode(0o755))
        .map_err(|e| e.to_string())?;
    output
        .persist_noclobber(target)
        .map_err(|e| e.to_string())?;
    Ok(())
}
