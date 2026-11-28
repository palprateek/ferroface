//! Root-only CLI operations. Enrollment and gallery edits are delegated to
//! the installed backend using the same command contract.

use std::ffi::{OsStr, OsString};
use std::fs;
use std::io::{self, IsTerminal, Write};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::Path;
use std::process::{Command, ExitCode, ExitStatus};

use super::{
    CONFIG, PLACES, appearances, engine, login_supported, on, prefix, sddm_drop_ins, status_user,
};

pub(super) const LOGIN_DROP_IN: &str = "/etc/sddm.conf.d/20-omaface.conf";

pub(super) fn run(command: &str, args: &[OsString]) -> ExitCode {
    match apply(command, args) {
        Ok(code) => ExitCode::from(code),
        Err(error) => {
            eprintln!("omaface: {error}");
            ExitCode::FAILURE
        }
    }
}

fn apply(command: &str, args: &[OsString]) -> Result<u8, String> {
    let command = if command == "add" { "enroll" } else { command };
    if !rustix::process::geteuid().is_root() {
        return Err(elevate(command, &args[1..]));
    }
    // `dispatch` validates the entire argument list before reaching the
    // root/elevation boundary (including when the command is re-executed).
    match command {
        "set" => {
            let key = args[1].to_string_lossy();
            let value = args[2].to_string_lossy();
            write_setting(&key, &value)?;
            println!("{key}={value}");
        }
        "enable" | "disable" => toggle(command == "enable", &args[1..])?,
        "enroll" => {
            let code = engine_call("enroll", &status_user()?, &args[1..])?;
            if code != 0 {
                return Ok(code);
            }
            let config = fs::read_to_string(CONFIG).unwrap_or_default();
            if on(&config, "login") && !Path::new(LOGIN_DROP_IN).is_file() {
                select_theme()?;
            }
        }
        "rename" => {
            let name = args[2..].join(OsStr::new(" "));
            return engine_call("rename", &status_user()?, &[args[1].clone(), name]);
        }
        "remove" => return engine_call("remove", &status_user()?, &args[1..2]),
        _ => return Err("unknown administrative operation".into()),
    }
    Ok(0)
}

fn elevate(command: &str, args: &[OsString]) -> String {
    match elevated(command, args) {
        Ok(mut invocation) => format!("cannot request authorization: {}", invocation.exec()),
        Err(error) => error,
    }
}

pub(super) fn elevated(command: &str, args: &[OsString]) -> Result<Command, String> {
    let installed = prefix().join("bin/omaface");
    if !std::env::current_exe().is_ok_and(|path| path == installed) {
        return Err(
            "refusing to elevate a development build; run the installed omaface command".into(),
        );
    }
    let terminal = io::stdin().is_terminal();
    let mut invocation = Command::new(if terminal {
        "/usr/bin/sudo"
    } else {
        "/usr/bin/pkexec"
    });
    if terminal {
        invocation.arg("--");
    }
    invocation.arg(installed).arg(command).args(args);
    Ok(invocation)
}

fn engine_call(command: &str, user: &str, args: &[OsString]) -> Result<u8, String> {
    Command::new(engine())
        .arg(command)
        .arg(user)
        .args(args)
        .status()
        .map(exit_status)
        .map_err(|error| format!("cannot run omaFace engine: {error}"))
}

fn exit_status(status: ExitStatus) -> u8 {
    status
        .code()
        .or_else(|| status.signal().map(|n| 128 + n))
        .unwrap_or(1) as u8
}

pub(super) fn replace_key(config: &str, key: &str, value: &str) -> String {
    let mut result = String::new();
    let mut replaced = false;
    for line in config.split_inclusive('\n') {
        if line
            .split_once('=')
            .is_some_and(|(name, _)| name.trim() == key)
        {
            result.push_str(&format!("{key}={value}"));
            if line.ends_with('\n') {
                result.push('\n');
            }
            replaced = true;
        } else {
            result.push_str(line);
        }
    }
    if !replaced {
        if !result.is_empty() && !result.ends_with('\n') {
            result.push('\n');
        }
        result.push_str(&format!("{key}={value}\n"));
    }
    result
}

fn write_setting(key: &str, value: &str) -> Result<(), String> {
    let path = Path::new(CONFIG);
    let config = match fs::read_to_string(path) {
        Ok(config) => config,
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            fs::read_to_string(prefix().join("share/omaface/config"))
                .map_err(|error| format!("cannot read default config: {error}"))?
        }
        Err(error) => return Err(format!("cannot read {CONFIG}: {error}")),
    };
    write_atomic(path, &replace_key(&config, key, value))
        .map_err(|error| format!("cannot write {CONFIG}: {error}"))
}

pub(super) fn write_atomic(path: &Path, text: &str) -> io::Result<()> {
    let parent = path.parent().ok_or(io::ErrorKind::InvalidInput)?;
    fs::create_dir_all(parent)?;
    let mut file = tempfile::NamedTempFile::new_in(parent)?;
    file.write_all(text.as_bytes())?;
    file.as_file()
        .set_permissions(fs::Permissions::from_mode(0o644))?;
    file.as_file().sync_all()?;
    file.persist(path).map_err(|error| error.error)?;
    Ok(())
}

fn toggle(enable: bool, args: &[OsString]) -> Result<(), String> {
    let value = if enable { "on" } else { "off" };
    for arg in args {
        let place = arg.to_string_lossy();
        let one = [place.as_ref()];
        let places = if place == "all" {
            PLACES.as_slice()
        } else {
            &one
        };
        for &place in places {
            if place == "login" && enable && !login_supported() {
                println!("omaFace for login: not available (SDDM is not the login manager)");
                continue;
            }
            write_setting(place, value)?;
            if place == "login" {
                if enable {
                    if appearances(&engine(), &status_user()?).is_empty() {
                        println!("  (the login screen switches to omaFace after: omaface enroll)");
                    } else {
                        select_theme()?;
                    }
                } else if let Err(error) = fs::remove_file(LOGIN_DROP_IN)
                    && error.kind() != io::ErrorKind::NotFound
                {
                    return Err(format!("cannot remove the omaFace login override: {error}"));
                }
            }
            println!("omaFace for {place}: {value}");
        }
    }
    Ok(())
}

pub(super) fn select_theme() -> Result<(), String> {
    let Some(text) = theme_configuration()? else {
        return Ok(());
    };
    write_atomic(Path::new(LOGIN_DROP_IN), &text)
        .map_err(|error| format!("cannot select the omaFace login theme: {error}"))
}

pub(super) fn theme_configuration() -> Result<Option<String>, String> {
    if !Path::new("/usr/share/sddm/themes/omaface/Main.qml").is_file() {
        return Ok(None);
    }
    let mut files = sddm_drop_ins();
    files.push("/etc/sddm.conf".into());
    let mut other = String::new();
    for path in files {
        if path == Path::new(LOGIN_DROP_IN) || !path.is_file() {
            continue;
        }
        let text = fs::read_to_string(&path)
            .map_err(|error| format!("cannot read {}: {error}", path.display()))?;
        for (key, value) in text.lines().filter_map(|line| line.split_once('=')) {
            if key.trim() == "GreeterEnvironment" {
                other = value.trim_start().into();
            }
        }
    }
    let own = "QML_XHR_ALLOW_FILE_READ=1";
    let environment = if other.is_empty() || other.contains("QML_XHR_ALLOW_FILE_READ") {
        own.to_string()
    } else {
        format!("{other},{own}")
    };
    Ok(Some(format!(
        "# omaFace login theme (omaface disable login reverts to Omarchy's theme)\n\
         [General]\nGreeterEnvironment={environment}\n\n[Theme]\nCurrent=omaface\n"
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replaces_every_assignment_and_does_not_rewrite_unrelated_lines() {
        let input = "# comment\nlock = on # comment\nunknown=value\n lock=off\n";
        assert_eq!(
            replace_key(input, "lock", "off"),
            "# comment\nlock=off\nunknown=value\nlock=off\n"
        );
        assert_eq!(
            replace_key("lock=off", "login", "on"),
            "lock=off\nlogin=on\n"
        );
    }
}
