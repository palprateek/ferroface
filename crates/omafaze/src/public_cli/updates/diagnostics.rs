//! Compatibility diagnostics. Normal and quiet runs are read-only.

use std::fs::{self, File};
use std::io;
use std::path::{Component, Path};

use serde::Deserialize;
use sha2::{Digest, Sha256};

use super::{
    CliResult, Layout, PLUGIN_ID, Registry, fallback_to_stock, plugin_live, quietly, sync_at,
    wait_live,
};
use crate::public_cli::{
    CONFIG, appearances, autologin, captured, config_get, engine, id_name, locked_out,
    login_supported, native_engine, on, prefix, service_active, text, tsv,
};

#[derive(Default)]
struct Report {
    quiet: bool,
    failed: u32,
    warnings: u32,
}

impl Report {
    fn check(&mut self, success: bool, good: &str, fail: &str) {
        if success {
            self.ok(good);
        } else {
            self.bad(fail);
        }
    }

    fn ok(&self, message: &str) {
        if !self.quiet {
            println!("  \x1b[32mok\x1b[0m    {message}");
        }
    }

    fn warn(&mut self, message: &str) {
        println!("  \x1b[33mwarn\x1b[0m  {message}");
        self.warnings += 1;
    }

    fn bad(&mut self, message: &str) {
        println!("  \x1b[31mFAIL\x1b[0m  {message}");
        self.failed += 1;
    }

    fn summary(&self, after_update: bool) -> bool {
        if !self.quiet {
            println!();
            if self.failed > 0 {
                println!("{} problem(s), {} warning(s)", self.failed, self.warnings);
            } else if self.warnings > 0 {
                println!("All good, {} warning(s)", self.warnings);
            } else {
                println!("All good");
            }
        }
        if after_update && self.failed > 0 {
            quietly(
                "notify-send",
                &[
                    "-u",
                    "critical",
                    "Omafaze",
                    &format!(
                        "{} problem(s) after the update. Run: omafaze doctor",
                        self.failed
                    ),
                ],
            );
        }
        self.failed == 0
    }
}

pub(in crate::public_cli) fn doctor(mode: &str) -> CliResult {
    let after_update = mode == "--after-update";
    if after_update && rustix::process::geteuid().is_root() {
        return Err("run doctor --after-update as your user, not root".into());
    }
    let layout = Layout::current()?;
    let mut report = Report {
        quiet: mode == "--quiet",
        ..Report::default()
    };
    if !report.quiet {
        println!("Omafaze doctor");
    }
    let user = id_name()?;
    let config = fs::read_to_string(CONFIG).unwrap_or_default();
    let executable = engine();
    let native = native_engine(&executable);
    let lib = prefix().join("lib/omafaze");
    let packaged = prefix() == Path::new("/usr");

    engine_health(&mut report, &executable, &lib, packaged, native);
    report.check(
        if native {
            quietly(&executable.to_string_lossy(), &["check-models"])
        } else {
            verified_models(&prefix().join("share/omafaze/models"))
        },
        "model files verified",
        "model checksums do not match",
    );
    report.check(
        service_active(),
        "omafaze.socket listening",
        "omafaze.socket not active: sudo systemctl enable --now omafaze.socket",
    );
    report.check(
        Path::new("/run/omafaze").is_dir(),
        "/run/omafaze present",
        "/run/omafaze missing: sudo systemd-tmpfiles --create omafaze.conf",
    );
    if native {
        use std::os::unix::fs::{FileTypeExt, MetadataExt};
        report.check(
            fs::symlink_metadata("/run/omafaze-scan.sock").is_ok_and(|meta| {
                meta.file_type().is_socket() && meta.uid() == 0 && meta.mode() & 0o777 == 0o600
            }),
            "private scanner socket present",
            "private scanner socket missing or not root-only: omafaze setup",
        );
    }
    camera_health(&mut report, &executable, &config, mode.is_empty(), native);
    pam_health(&mut report, &config);

    let count = appearances(&executable, &user).len();
    login_health(&mut report, &config, count);
    if count > 0 {
        report.ok(&format!("{count} appearance(s) enrolled for {user}"));
    } else {
        report.warn(if native {
            "no Rust enrollment: omafaze enroll (legacy appearances are not imported)"
        } else {
            "no face enrolled: omafaze enroll"
        });
    }
    if locked_out(&executable, native, &user) {
        report.warn("paused for 5 minutes after too many failed scans");
    }

    desktop_health(&mut report, &layout, after_update);
    if !packaged && !native {
        if Path::new("/etc/pacman.d/hooks/omafaze.hook").is_file() {
            report.ok("rebuild hook for OpenCV upgrades");
        } else {
            report.warn("pacman rebuild hook missing");
        }
        if captured(Path::new("pacman"), &["-Qi", "opencv"]).is_some_and(|info| {
            info.lines().any(|line| {
                line.split_once(':').is_some_and(|(key, value)| {
                    key.trim_end() == "Install Reason"
                        && value.trim_start().starts_with("Explicitly")
                })
            })
        }) {
            report.ok("opencv kept as an explicit package");
        } else {
            report.warn("opencv is only a dependency; an orphan cleanup could remove it: sudo pacman -D --asexplicit opencv");
        }
    }
    Ok(report.summary(after_update))
}

fn engine_health(report: &mut Report, engine: &Path, lib: &Path, packaged: bool, native: bool) {
    use rustix::fs::{Access, AtFlags, CWD, accessat};
    let executable = |path| accessat(CWD, path, Access::EXEC_OK, AtFlags::EACCESS).is_ok();
    let hint = if packaged {
        "reinstall the omafaze package"
    } else {
        "re-run install.sh"
    };
    report.check(
        executable(engine) && executable(&lib.join("omafaze-pam")),
        "binaries installed",
        &format!("binaries missing in {} ({hint})", lib.display()),
    );
    if native {
        report.check(
            quietly(&engine.to_string_lossy(), &["selftest"]),
            "engine self-test (models + ONNX Runtime)",
            "engine self-test failed: check onnxruntime-cpu and the installed model files",
        );
        return;
    }
    let rebuild = if packaged {
        "rebuild the omafaze package against the new OpenCV".to_string()
    } else {
        format!("sudo {}/rebuild", lib.display())
    };
    if captured(Path::new("ldd"), &[&engine.to_string_lossy()])
        .is_some_and(|output| output.contains("not found"))
    {
        report.bad(&format!(
            "engine cannot find its OpenCV libraries: {rebuild}"
        ));
    } else {
        report.check(
            quietly(&engine.to_string_lossy(), &["selftest"]),
            "engine self-test (models + OpenCV)",
            &format!("engine self-test failed: {rebuild}"),
        );
    }
}

fn relative(path: &str) -> bool {
    !path.is_empty()
        && Path::new(path)
            .components()
            .all(|part| matches!(part, Component::Normal(_)))
}

fn file_hash(path: &Path) -> io::Result<String> {
    let mut digest = Sha256::new();
    io::copy(&mut File::open(path)?, &mut digest)?;
    Ok(format!("{:x}", digest.finalize()))
}

fn verified_models(directory: &Path) -> bool {
    let Ok(manifest) = fs::read_to_string(directory.join("SHA256SUMS")) else {
        return false;
    };
    let mut read = false;
    for line in manifest
        .lines()
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
    {
        let Some((expected, file)) = line.split_once(|char: char| char.is_ascii_whitespace())
        else {
            return false;
        };
        let file = file
            .trim_start()
            .strip_prefix('*')
            .unwrap_or_else(|| file.trim_start());
        if expected.len() != 64
            || !relative(file)
            || !file_hash(&directory.join(file))
                .is_ok_and(|hash| hash.eq_ignore_ascii_case(expected))
        {
            return false;
        }
        read = true;
    }
    read
}

fn camera_health(
    report: &mut Report,
    engine: &Path,
    config: &str,
    measure_light: bool,
    native: bool,
) {
    let Some(probe) = captured(engine, &["probe"]) else {
        report.bad("no IR camera found (omafaze cameras lists what is there)");
        return;
    };
    let camera = probe.split('\t').take(2).collect::<Vec<_>>().join(" ");
    let kind = tsv(&probe, 4);
    if native && !quietly(&engine.to_string_lossy(), &["check-camera"]) {
        report.bad(&format!(
            "camera selected but not usable by the Rust scanner: {camera}"
        ));
        return;
    }
    if kind == "webcam" {
        report.ok(&format!(
            "regular webcam: {camera} (no IR camera found; anti-spoofing on every scan)"
        ));
        if config_get(config, "device", "auto") != "auto"
            && captured(engine, &["cameras"]).is_some_and(|c| c.contains("IR candidate"))
        {
            report.warn("the webcam is chosen with device=, but this laptop has an IR camera (stronger): omafaze set device auto");
        }
    } else {
        report.ok(&format!("IR camera: {camera} ({})", tsv(&probe, 3)));
    }
    if measure_light && kind == "ir" {
        let light = std::process::Command::new(engine)
            .arg("emitter")
            .output()
            .as_ref()
            .map(text)
            .unwrap_or_default();
        if light.contains("\"pulsing\"") || light.contains("\"steady\"") {
            report.ok("IR light comes on");
        } else if light.contains("\"dark\"") {
            report.warn("IR light stays off: omafaze emitter (says how to switch it on)");
        } else {
            report.warn("IR light not checked (camera busy)");
        }
    }
}

fn face_auth(line: &str) -> bool {
    let mut words = line
        .split_ascii_whitespace()
        .take_while(|word| !word.starts_with('#'));
    words.next() == Some("auth")
        && words.next() == Some("sufficient")
        && words.any(|word| word.ends_with("/omafaze-pam") || word.ends_with("/pam_omafaze.so"))
}

fn password_follows_face(stack: &str) -> bool {
    let lines: Vec<_> = stack.lines().collect();
    let faces: Vec<_> = lines
        .iter()
        .enumerate()
        .filter(|(_, line)| face_auth(line))
        .collect();
    let [(index, _)] = faces.as_slice() else {
        return false;
    };
    let index = *index;
    fn auth(line: &str) -> [&str; 3] {
        let mut words = line.split_ascii_whitespace();
        std::array::from_fn(|_| words.next().unwrap_or_default())
    }
    // Either layout is supported by setup. An anchor above face is not a
    // password fallback; a duplicate or commented helper is not acceptable.
    let mut include = Vec::new();
    let mut unix = Vec::new();
    for (line_number, line) in lines.into_iter().enumerate() {
        match auth(line) {
            ["auth", "include" | "substack", "system-auth"] => include.push(line_number),
            ["auth", "required", "pam_unix.so"] => unix.push(line_number),
            _ => {}
        }
    }
    matches!(include.as_slice(), [password] if *password > index)
        || matches!(unix.as_slice(), [password] if *password > index)
}

fn pam_health(report: &mut Report, config: &str) {
    let sudo = fs::read_to_string("/etc/pam.d/sudo").unwrap_or_default();
    let polkit = fs::read_to_string("/etc/pam.d/polkit-1").unwrap_or_default();
    report.check(
        sudo.lines().any(face_auth),
        "PAM: sudo",
        "PAM: sudo line missing: omafaze setup",
    );
    report.check(
        polkit.lines().any(face_auth),
        "PAM: polkit",
        "PAM: polkit line missing: omafaze setup",
    );
    if login_supported() {
        report.ok("PAM: login (sddm)");
    } else if on(config, "login") && Path::new("/usr/share/sddm/themes/omafaze/Main.qml").is_file()
    {
        report.bad("PAM: sddm line missing");
    }
    report.check(
        Path::new("/etc/pam.d/omafaze-lock").is_file(),
        "PAM: lock screen",
        "PAM: /etc/pam.d/omafaze-lock missing: omafaze setup",
    );
    report.check(
        password_follows_face(&sudo) && password_follows_face(&polkit),
        "password fallback intact (sudo, polkit)",
        "password lines missing from sudo/polkit PAM",
    );
}

fn login_health(report: &mut Report, config: &str, count: usize) {
    if !login_supported() {
        return;
    }
    if autologin() {
        report.ok("login screen skipped by SDDM autologin (Omafaze is ready if you turn it off)");
    }
    if on(config, "login") {
        if Path::new("/etc/sddm.conf.d/20-omafaze.conf").is_file() {
            report.ok("login screen uses the Omafaze theme");
        } else if count == 0 {
            report.ok("login screen switches to the Omafaze theme after you enroll");
        } else {
            report.bad("login is on but the theme is not selected: omafaze enable login");
        }
    }
    let stock = Path::new("/usr/share/sddm/themes/omarchy/Main.qml");
    if stock.is_file()
        && let Ok(expected) = fs::read_to_string("/var/lib/omafaze/sddm-upstream.sha256")
    {
        if file_hash(stock).is_ok_and(|sha| sha == expected.trim_end()) {
            report.ok("Omarchy login theme unchanged since setup");
        } else {
            report.warn("Omarchy updated its login theme; the Omafaze theme still works but may look older until Omafaze is updated");
        }
    }
}

fn desktop_health(report: &mut Report, layout: &Layout, after_update: bool) {
    report.check(
        layout.installed.join("manifest.json").is_file(),
        "shell plugin installed",
        "shell plugin missing: omafaze setup",
    );
    let state = Registry::read(layout);
    report.check(
        state.as_ref().and_then(|r| r.enabled(PLUGIN_ID)) == Some(true),
        "Omafaze plugin enabled",
        "Omafaze plugin is disabled: omafaze setup",
    );
    report.check(
        state.as_ref().is_some_and(|r| r.handed_over()),
        "stock lock + polkit plugins handed over",
        "omarchy.lock / omarchy.polkit still enabled next to Omafaze: omafaze setup",
    );
    let running = if after_update {
        wait_live()
    } else {
        plugin_live()
    };
    if running {
        report.ok("lock screen + polkit dialog live in the shell");
    } else {
        report.bad("Omafaze plugin not answering in the shell: omarchy restart shell");
        if after_update {
            fallback_to_stock(layout);
        }
    }

    let metadata = layout.installed.join("upstream.json");
    if metadata.is_file() {
        match drift(&metadata) {
            Ok(names) if names.is_empty() => {
                report.ok("built from the current Omarchy lock screen and polkit dialog");
            }
            Ok(names) if after_update => {
                println!(
                    "  changed since the plugin was built: {} — rebuilding it",
                    names.join(" ")
                );
                match sync_at(layout) {
                    Ok(true) => report.ok("plugin rebuilt"),
                    Ok(false) => report.bad("plugin rebuild failed, kept the working copy"),
                    Err(err) => {
                        eprintln!("omafaze: {err}");
                        report.bad("plugin rebuild failed, kept the working copy");
                    }
                }
            }
            Ok(names) => report.warn(&format!(
                "changed since the plugin was built: {} — run: omafaze sync",
                names.join(" ")
            )),
            Err(error) => report.bad(&format!("cannot read plugin build metadata: {error}")),
        }
    }
}

#[derive(Deserialize)]
struct BuildMetadata {
    upstream: std::path::PathBuf,
    sha256: std::collections::BTreeMap<String, String>,
    #[serde(default)]
    source: std::path::PathBuf,
    #[serde(default)]
    own: std::collections::BTreeMap<String, String>,
}

fn drift(path: &Path) -> io::Result<Vec<String>> {
    let metadata: BuildMetadata = serde_json::from_slice(&fs::read(path)?)?;
    let mut names = Vec::new();
    for (base, files) in [
        (&metadata.upstream, metadata.sha256),
        (&metadata.source, metadata.own),
    ] {
        for (name, expected) in files {
            if !relative(&name) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid path in build metadata",
                ));
            }
            if !file_hash(&base.join(&name)).is_ok_and(|sha| sha == expected) {
                names.push(name);
            }
        }
    }
    Ok(names)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requires_an_actual_password_line_after_the_face_module() {
        let face = "auth sufficient /usr/lib/omafaze/pam_omafaze.so\n";
        let password = "auth include system-auth\n";
        assert!(password_follows_face(&format!("{face}{password}")));
        assert!(!password_follows_face(&format!("{password}{face}")));
        assert!(!password_follows_face(&format!(
            "{face}{password}{password}"
        )));
        assert!(!password_follows_face(&format!("# {face}{password}")));
    }
}
