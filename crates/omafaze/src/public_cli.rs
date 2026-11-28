//! Omafaze CLI and product workflows.
//! Derived from `bin/omaface` (MIT, copyright 2026 L0adn9).

mod lifecycle;
mod mutate;
mod scan;
mod updates;

use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Output, Stdio};
use std::time::SystemTime;

use rustix::fs::{Access, AtFlags, CWD, accessat};
use serde::{Deserialize, Serialize};

const CONFIG: &str = "/etc/omafaze/config";
const PLACES: [&str; 4] = ["lock", "login", "sudo", "polkit"];
const USAGE: &str = "\
Usage: omafaze <command>

  setup [--dry-run]          set up PAM, lock screen and polkit; preview without applying
  status [--json]            what is set up and where Omafaze is used
  list [--json]              list stored face appearances
  cameras                    list cameras and which one Omafaze uses
  emitter                    check that the IR light comes on
  enroll [--name NAME]       add your face (or an alternate appearance)
  test                       look at the screen and see if you are recognized
  rename <N> <name>          rename appearance N (see status)
  remove <N|all>             remove appearance N (see status) or all of them
  enable  <place...|all>     use Omafaze for: lock login sudo polkit
  disable <place...|all>     stop using Omafaze there (password only)
  set <key> <value>          attention on|off, confirm on|off, head_turns on|off, threshold, match_frames,
                             timeout_{sudo,polkit,lock,login,choose}
  settings                   open the Omafaze settings window
  doctor                     check every part of the installation
  sync                       rebuild the shell plugin after an Omarchy update
  uninstall [--keep-data]    remove Omafaze and restore the original setup";

pub fn dispatch(args: &[OsString]) -> Option<ExitCode> {
    let arg = |n: usize| args.get(n).map(|s| s.to_string_lossy()).unwrap_or_default();
    let command = arg(0);
    let first = arg(1);
    let second = arg(2);
    let result = match command.as_ref() {
        "" | "status" => status(first == "--json"),
        "list" => list(&args[1..]),
        "-h" | "--help" | "help" => {
            println!("{USAGE}");
            Ok(true)
        }
        "ready" => ready(&first),
        "cameras" => cameras(),
        "emitter" => emitter(),
        "settings" => settings(),
        "test" => scan::test(first == "--json"),
        "choose" => match first.as_ref() {
            "face" => scan::send_choice(b"CHOOSE face\n"),
            "password" => scan::send_choice(b"CHOOSE password\n"),
            _ => Err("usage: omafaze choose <face|password>".into()),
        },
        "reset" => scan::send_choice(b"RESET\n"),
        "rename" if !digits(&first) || second.is_empty() => {
            Err("usage: omafaze rename <N> <name>".into())
        }
        "remove" if first != "all" && !digits(&first) => {
            Err("usage: omafaze remove <N|all>".into())
        }
        "enable" | "disable" if args.len() < 2 => Err(format!(
            "usage: omafaze {command} <lock|login|sudo|polkit|all>"
        )),
        "enable" | "disable" => {
            if let Some(place) = args[1..]
                .iter()
                .map(|value| value.to_string_lossy())
                .find(|place| place != "all" && !PLACES.contains(&place.as_ref()))
            {
                Err(format!(
                    "unknown place '{place}' (lock, login, sudo, polkit, all)"
                ))
            } else {
                return Some(mutate::run(&command, args));
            }
        }
        "set" => match validate_setting(&first, &second) {
            Ok(()) => return Some(mutate::run(&command, args)),
            Err(e) => Err(e),
        },
        "add" | "enroll" | "rename" | "remove" => return Some(mutate::run(&command, args)),
        "doctor" => updates::doctor(&first),
        "sync" => updates::sync(),
        "setup" | "_setup-root" | "uninstall" | "_teardown" => {
            return Some(lifecycle::run(&command, &args[1..]));
        }
        "plugin-build" => return None,
        _ => {
            eprintln!("{USAGE}");
            return Some(ExitCode::from(2));
        }
    };
    Some(match result {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(message) => {
            eprintln!("omafaze: {message}");
            ExitCode::FAILURE
        }
    })
}

type CliResult = Result<bool, String>;

fn digits(value: &str) -> bool {
    !value.is_empty() && value.bytes().all(|b| b.is_ascii_digit())
}

fn validate_setting(key: &str, value: &str) -> Result<(), String> {
    let in_range = |low, high| {
        digits(value)
            && !value.starts_with('0')
            && value.parse::<u8>().is_ok_and(|n| (low..=high).contains(&n))
    };
    let (valid, message) = match key {
        "threshold" | "threshold_rgb" => (
            value
                .strip_prefix("0.")
                .is_some_and(|tail| tail.starts_with(|c| matches!(c, '3'..='9')) && digits(tail)),
            "must be between 0.30 and 0.99",
        ),
        "match_frames" => (in_range(1, 5), "must be 1-5"),
        "timeout_sudo" | "timeout_polkit" | "timeout_lock" | "timeout_login" => {
            (in_range(1, 15), "must be 1-15 seconds")
        }
        "timeout_choose" => (in_range(5, 120), "must be 5-120 seconds"),
        // The original CLI checks the number of digits here. The engine
        // separately constrains supported widths when it reads the config.
        "min_face_width" => (
            matches!(value.len(), 2 | 3) && digits(value),
            "must be 30-300",
        ),
        "attention" | "confirm" | "rgb_fallback" | "head_turns" => {
            (matches!(value, "on" | "off"), "must be on or off")
        }
        "device" => (
            value == "auto"
                || value.strip_prefix("/dev/video").is_some_and(digits)
                || ["/dev/v4l/by-id/", "/dev/v4l/by-path/"]
                    .iter()
                    .any(|prefix| {
                        value.strip_prefix(prefix).is_some_and(|tail| {
                            !tail.is_empty()
                                && tail
                                    .bytes()
                                    .all(|b| b.is_ascii_alphanumeric() || b"._:-".contains(&b))
                        })
                    }),
            "must be auto or a /dev/video path",
        ),
        _ => return Err(format!("unknown setting '{key}'")),
    };
    if valid {
        Ok(())
    } else {
        Err(format!("{key} {message}"))
    }
}

fn prefix() -> &'static Path {
    // Installed copies use the original `/usr` or `/usr/local` prefix. A
    // development build defaults to the git installation prefix.
    let system = std::env::current_exe()
        .is_ok_and(|exe| exe.starts_with("/usr") && !exe.starts_with("/usr/local"));
    Path::new(if system { "/usr" } else { "/usr/local" })
}

fn engine() -> PathBuf {
    prefix().join("lib/omafaze/omafaze-engine")
}

fn native_engine(path: &Path) -> bool {
    captured(path, &["backend-id"]).as_deref() == Some("omafaze-v1")
}

fn captured(program: &Path, args: &[&str]) -> Option<String> {
    let output = Command::new(program).args(args).output().ok()?;
    output.status.success().then(|| text(&output))
}

fn text(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout)
        .trim_end_matches('\n')
        .into()
}

fn id_name() -> Result<String, String> {
    captured(Path::new("/usr/bin/id"), &["-un"]).ok_or_else(|| "cannot resolve current user".into())
}

fn status_user() -> Result<String, String> {
    if !rustix::process::geteuid().is_root() {
        return id_name();
    }
    if let Ok(uid) = std::env::var("PKEXEC_UID")
        && digits(&uid)
    {
        return captured(Path::new("/usr/bin/getent"), &["passwd", &uid])
            .and_then(|line| line.split(':').next().map(str::to_owned))
            .ok_or_else(|| "cannot resolve polkit user".into());
    }
    if let Ok(user) = std::env::var("SUDO_USER")
        && !user.is_empty()
        && user != "root"
    {
        return Ok(user);
    }
    Err("run through sudo or pkexec so Omafaze knows whose face this is".into())
}

pub(super) fn service_active() -> bool {
    Command::new("systemctl")
        .args(["is-active", "--quiet", "omafaze.socket"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

fn config_get<'a>(text: &'a str, name: &str, default: &'a str) -> &'a str {
    text.lines()
        .filter_map(|line| {
            let (key, value) = line.split_once('=')?;
            (key.trim() == name).then_some(value)
        })
        .next_back()
        .and_then(|value| value.split('#').next()?.split_whitespace().next())
        .unwrap_or(default)
}

fn on(config: &str, name: &str) -> bool {
    matches!(config_get(config, name, "off"), "on" | "yes" | "true" | "1")
}

fn toggle_default_on(config: &str, name: &str) -> bool {
    config_get(config, name, "on") != "off"
}

fn login_supported() -> bool {
    Path::new("/usr/share/sddm/themes/omafaze/Main.qml").is_file()
        && fs::read_to_string("/etc/pam.d/sddm").is_ok_and(|pam| pam.contains("omafaze-pam"))
}

fn sddm_drop_ins() -> Vec<PathBuf> {
    let mut files: Vec<_> = fs::read_dir("/etc/sddm.conf.d")
        .into_iter()
        .flatten()
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "conf"))
        .collect();
    files.sort();
    files
}

fn autologin() -> bool {
    let mut files = sddm_drop_ins();
    // The legacy helper passes both the glob and the main file to awk; a
    // missing input suppresses the accumulated report.
    if files.is_empty() {
        return false;
    }
    files.push("/etc/sddm.conf".into());
    let mut active = false;
    let mut section = false;
    for path in files {
        let Ok(text) = fs::read_to_string(path) else {
            return false;
        };
        for line in text.lines().map(str::trim) {
            if line.starts_with('[') {
                section = line
                    .chars()
                    .filter(|c| !c.is_whitespace() && !matches!(c, '[' | ']'))
                    .eq("Autologin".chars());
            } else if section
                && let Some((key, value)) = line.split_once('=')
                && key.trim() == "User"
            {
                active = !value.trim().is_empty();
            }
        }
    }
    active
}

fn locked_out(engine: &Path, native: bool, user: &str) -> bool {
    if native {
        return captured(engine, &["locked-out", user]).as_deref() == Some("true");
    }
    let Some(uid) =
        captured(Path::new("/usr/bin/id"), &["-u", "--", user]).filter(|uid| digits(uid))
    else {
        return false;
    };
    let Ok(state) = fs::read_to_string(format!("/run/omafaze/fail-{uid}")) else {
        return false;
    };
    let mut fields = state.lines().next().unwrap_or_default().split_whitespace();
    let (Some(count), Some(last)) = (fields.next(), fields.next()) else {
        return false;
    };
    let Ok(count) = count.parse::<i64>() else {
        return false;
    };
    if fields.next() == Some("1") {
        return count >= 3;
    }
    let now = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .map_or(0, |t| t.as_secs() as i64);
    count >= 5
        && last
            .parse::<i64>()
            .is_ok_and(|last| now.saturating_sub(last) <= 300)
}

const MAX_APPEARANCES: u8 = 3;

#[derive(Deserialize, Serialize)]
struct Appearance {
    name: String,
    created: String,
    kind: String,
    samples: usize,
}

fn try_appearances(engine: &Path, user: &str) -> Result<Vec<Appearance>, String> {
    let output = Command::new(engine)
        .args(["list", user])
        .output()
        .map_err(|e| format!("cannot run {}: {e}", engine.display()))?;
    if !output.status.success() {
        return Err("cannot read stored faces (check: omafaze doctor)".into());
    }
    serde_json::from_str(&text(&output))
        .map_err(|e| format!("invalid stored appearance list: {e}"))
}

fn appearances(engine: &Path, user: &str) -> Vec<Appearance> {
    try_appearances(engine, user).unwrap_or_default()
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ListOutput<'a> {
    user: &'a str,
    max_appearances: u8,
    appearances: Vec<ListEntry<'a>>,
}

#[derive(Serialize)]
struct ListEntry<'a> {
    index: usize,
    name: &'a str,
    created: &'a str,
    kind: &'a str,
    samples: usize,
}

fn format_list(user: &str, rows: &[Appearance], max: u8) -> String {
    if rows.is_empty() {
        return format!("No faces enrolled for {user}. Run: omafaze enroll\n");
    }
    let width = rows.iter().map(|r| r.name.len()).max().unwrap_or(12).max(12);
    let mut out = format!("Enrolled faces for {user} ({}/{max}):\n", rows.len());
    for (i, row) in rows.iter().enumerate() {
        let kind = if row.kind.is_empty() {
            "-".to_owned()
        } else {
            row.kind.to_ascii_uppercase()
        };
        let unit = if row.samples == 1 { "sample" } else { "samples" };
        let created = row.created.replacen('T', " ", 1);
        out.push_str(&format!(
            "  {}  {:<width$}  {:<3}  {:>2} {unit:<7}  {created}\n",
            i + 1,
            row.name,
            kind,
            row.samples,
        ));
    }
    out
}

fn list(args: &[OsString]) -> CliResult {
    let json = match args {
        [] => false,
        [flag] if flag == "--json" => true,
        _ => return Err("usage: omafaze list [--json]".into()),
    };
    let user = status_user()?;
    let engine = engine();
    let installed =
        accessat(CWD, &engine, Access::EXEC_OK, AtFlags::EACCESS).is_ok()
            && fs::read_to_string(CONFIG).is_ok();
    if !installed {
        return Err("not installed".into());
    }
    let rows = try_appearances(&engine, &user)?;
    if json {
        let entries = rows
            .iter()
            .enumerate()
            .map(|(i, row)| ListEntry {
                index: i + 1,
                name: &row.name,
                created: &row.created,
                kind: &row.kind,
                samples: row.samples,
            })
            .collect();
        let payload = ListOutput {
            user: &user,
            max_appearances: MAX_APPEARANCES,
            appearances: entries,
        };
        println!(
            "{}",
            serde_json::to_string(&payload).map_err(|e| e.to_string())?
        );
    } else {
        print!("{}", format_list(&user, &rows, MAX_APPEARANCES));
    }
    Ok(true)
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct Status<'a> {
    installed: bool,
    service: bool,
    user: &'a str,
    appearances: &'a [Appearance],
    max_appearances: u8,
    places: Places,
    attention: bool,
    confirm: bool,
    camera_kind: &'a str,
    rgb_fallback: bool,
    head_turns: bool,
    login_supported: bool,
    autologin: bool,
    locked_out: bool,
    camera: String,
}

#[derive(Serialize)]
struct Places {
    lock: bool,
    login: bool,
    sudo: bool,
    polkit: bool,
}

fn status(json: bool) -> CliResult {
    let user = status_user()?;
    let engine = engine();
    let config = fs::read_to_string(CONFIG);
    let installed =
        accessat(CWD, &engine, Access::EXEC_OK, AtFlags::EACCESS).is_ok() && config.is_ok();
    if !json && !installed {
        return Err("not installed".into());
    }
    let config = config.unwrap_or_default();
    let rows = appearances(&engine, &user);
    // Probe's stdout remains meaningful even when the legacy engine exits
    // nonzero: it writes `none` when there is no selected camera.
    let probe = Command::new(&engine).arg("probe").output().ok();
    let probe_text = probe.as_ref().map(text).unwrap_or_default();
    let name = tsv(&probe_text, 1);
    let kind = tsv(&probe_text, 4);
    let service = service_active();
    let login_supported = login_supported();
    let autologin = autologin();
    let native = native_engine(&engine);
    let locked_out = locked_out(&engine, native, &user);
    let attention = toggle_default_on(&config, "attention");
    let confirm = toggle_default_on(&config, "confirm");
    if json {
        let camera = probe_text
            .split('\t')
            .take(2)
            .collect::<Vec<_>>()
            .join(" ")
            .replace(['"', '\\'], "");
        let status = Status {
            installed,
            service,
            user: &user,
            appearances: &rows,
            max_appearances: MAX_APPEARANCES,
            places: Places {
                lock: on(&config, "lock"),
                login: on(&config, "login"),
                sudo: on(&config, "sudo"),
                polkit: on(&config, "polkit"),
            },
            attention,
            confirm,
            camera_kind: kind,
            rgb_fallback: toggle_default_on(&config, "rgb_fallback"),
            head_turns: config_get(&config, "head_turns", "off") == "on",
            login_supported,
            autologin,
            locked_out,
            camera,
        };
        println!(
            "{}",
            serde_json::to_string(&status).map_err(|e| e.to_string())?
        );
    } else {
        let webcam = if kind == "webcam" {
            "  (no IR camera: regular webcam with anti-spoofing)"
        } else {
            ""
        };
        println!("Omafaze for {user}");
        println!(
            "  camera       {}{webcam}",
            match probe {
                Some(output) if output.status.success() => name.to_owned(),
                _ if !name.is_empty() => format!("{name}\nnone"),
                _ => "none".into(),
            }
        );
        println!(
            "  service      {}",
            if service { "ready" } else { "stopped" }
        );
        println!("  appearances  {}", rows.len());
        for (i, row) in rows.iter().enumerate() {
            println!(
                "{}",
                format!("{:>5}  {}  {}", i + 1, row.name, row.created).replacen('T', " ", 1)
            );
        }
        for place in PLACES {
            let word = if place == "login" && !login_supported {
                "not available (SDDM is not the login manager)"
            } else if on(&config, place) {
                "on"
            } else {
                "off"
            };
            println!("  {place:<12} {word}");
        }
        if login_supported && autologin {
            println!("  (SDDM signs you in automatically, so the login screen does not show)");
        }
        let ask = if confirm {
            "on (sudo and system prompts wait for Enter or a click)"
        } else if native {
            "off for IR system prompts (sudo and webcam system prompts still ask first)"
        } else {
            "off (sudo and system prompts scan right away)"
        };
        let eyes = if attention {
            "on (eyes open, on the screen)"
        } else {
            "off (any open or closed eyes)"
        };
        println!("  {:<12} {ask}", "ask-first");
        println!("  {:<12} {eyes}", "attention");
        if locked_out {
            println!("  paused after too many failed scans (use your password once to resume)");
        }
    }
    Ok(true)
}

fn tsv(line: &str, col: usize) -> &str {
    if line.contains('\t') {
        line.split('\t').nth(col).unwrap_or_default()
    } else {
        line
    }
}

fn ready(place: &str) -> CliResult {
    if !PLACES.contains(&place) {
        return Ok(false);
    }
    let Ok(config) = fs::read_to_string(CONFIG) else {
        return Ok(false);
    };
    Ok(on(&config, place) && service_active() && !appearances(&engine(), &id_name()?).is_empty())
}

fn cameras() -> CliResult {
    let engine = engine();
    let output = Command::new(&engine)
        .arg("cameras")
        .stderr(Stdio::inherit())
        .output()
        .map_err(|e| format!("cannot run {}: {e}", engine.display()))?;
    for line in text(&output).lines() {
        let mut cols = line.split('\t');
        let [device, name, format, kind] = std::array::from_fn(|_| cols.next().unwrap_or_default());
        println!("  {device:<12} {name:<36} {format:<18} {kind}");
    }
    Ok(output.status.success())
}

fn emitter() -> CliResult {
    let output = Command::new(engine())
        .arg("emitter")
        .output()
        .map(|o| text(&o))
        .unwrap_or_default();
    if output.contains("\"pulsing\"") {
        println!("IR light: on, pulsing every other frame (normal)");
        Ok(true)
    } else if output.contains("\"steady\"") {
        println!("IR light: on, or the room is bright in infrared (sunlight)");
        Ok(true)
    } else {
        if output.contains("\"dark\"") {
            println!(
                "IR light: off. The camera only sees ambient light, so Omafaze will rarely\nfind a face. Many laptops need the light switched on once:\n    omarchy pkg aur add linux-enable-ir-emitter\n    sudo linux-enable-ir-emitter configure"
            );
        } else if output.contains("\"busy\"") {
            println!("IR light: camera busy, try again in a moment");
        } else {
            println!("IR light: could not check ({output})");
        }
        Ok(false)
    }
}

fn settings() -> CliResult {
    if Command::new("omarchy-shell")
        .args(["omafaze", "settings"])
        .stdout(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
    {
        Ok(true)
    } else {
        Err("the Omafaze shell plugin is not running (omafaze doctor)".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_last_assignment_comment_and_empty_value() {
        let config = "lock=on\n lock = yes # override\nconfirm=off\nconfirm= # reset\n";
        assert_eq!(config_get(config, "lock", "off"), "yes");
        assert!(toggle_default_on(config, "confirm"));
        assert!(!on(config, "login"));
    }

    #[test]
    fn setting_validation_matches_original_argument_forms() {
        for (key, value) in [
            ("threshold", "0.60"),
            ("device", "/dev/v4l/by-id/a:1"),
            ("timeout_choose", "120"),
        ] {
            assert!(validate_setting(key, value).is_ok(), "{key} {value}");
        }
        for (key, value) in [
            ("threshold", "0.22"),
            ("device", "/dev/video1/other"),
            ("timeout_choose", "05"),
        ] {
            assert!(validate_setting(key, value).is_err(), "{key} {value}");
        }
    }

    #[test]
    fn list_formats_empty_and_enrolled_appearances() {
        assert_eq!(
            format_list("prateek", &[], 3),
            "No faces enrolled for prateek. Run: omafaze enroll\n"
        );
        let rows = vec![
            Appearance {
                name: "Face".into(),
                created: "2026-11-28T14:00:00".into(),
                kind: "ir".into(),
                samples: 24,
            },
            Appearance {
                name: "Desk".into(),
                created: "2026-11-28T14:05:10".into(),
                kind: "rgb".into(),
                samples: 1,
            },
        ];
        assert_eq!(
            format_list("prateek", &rows, 3),
            "Enrolled faces for prateek (2/3):\n  \
              1  Face          IR   24 samples  2026-11-28 14:00:00\n  \
              2  Desk          RGB   1 sample   2026-11-28 14:05:10\n"
        );
    }

    #[test]
    fn list_rejects_unexpected_arguments() {
        let extra = vec![OsString::from("--bogus")];
        assert!(list(&extra).is_err());
    }
}
