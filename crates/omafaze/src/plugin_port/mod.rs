//! omaFace's original patch tables and CLI contract (MIT), with Rust pattern
//! matching and hashing adapted from better_face's `faceid-plugin-build` (MIT).

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::fs;
use std::io::{self, ErrorKind};
use std::os::unix::fs::PermissionsExt;
use std::path::{Component, Path, PathBuf};

use serde_json::{Value, json};
use sha2::{Digest, Sha256};

type FileSpec = (String, String, Vec<(String, String)>);
type Profile = (String, Vec<FileSpec>);

const OWN_FILES: [&str; 6] = [
    "manifest.json",
    "FaceGlyph.qml",
    "Settings.qml",
    "EnrollRing.qml",
    "SettingRow.qml",
    "AppearanceRow.qml",
];
const FAIL: &str = "omafaze: plugin build failed, nothing was changed:";
const USAGE: &str = "\
Build the io.github.palprateek.omafaze shell plugin from Omarchy's current lock screen
and polkit dialog plus the Omafaze patches.

    build-plugin.py --prefix <prefix> <plugin-src-dir> <out-dir>

<prefix> is where Omafaze is installed (/usr for the package, /usr/local
for the git install); the plugin calls <prefix>/bin/omafaze.

Omarchy 4.0 and 4.5 need different anchors; the file set whose anchors all
match the installed Omarchy is used. Fails without writing <out-dir> when no
set matches or a patch anchor is missing or ambiguous, so an Omarchy update
can never leave a half-patched lock screen.";

fn upstream() -> PathBuf {
    std::env::var_os("OMAFAZE_UPSTREAM")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/usr/share/omarchy/shell/plugins"))
}

/// Port of `sha256` (`tools/build-plugin.py:31`).
pub fn sha256(path: Value) -> Result<Value, String> {
    let name = path
        .as_str()
        .ok_or_else(|| "TypeError: expected a file path string".to_string())?;
    fs::read(name)
        .map(|bytes| Value::String(digest(&bytes)))
        .map_err(|e| {
            let class = match e.kind() {
                ErrorKind::NotFound => "FileNotFoundError",
                ErrorKind::PermissionDenied => "PermissionError",
                ErrorKind::IsADirectory => "IsADirectoryError",
                _ => "OSError",
            };
            let path = python_repr(name);
            match e.raw_os_error() {
                Some(n) => format!("{class}: [Errno {n}] {}: {path}", os_message(&e)),
                None => format!("{class}: {e}: {path}"),
            }
        })
}

/// Port of `patch_files` (`tools/build-plugin.py:36`).
pub fn patch_files(files: Value) -> Result<Value, String> {
    let files: Vec<FileSpec> =
        serde_json::from_value(files).map_err(|e| format!("TypeError: {e}"))?;
    let built = apply(&upstream(), &files)?;
    Ok(json!({"$tuple": [built.problems, built.files, built.hashes]}))
}

#[derive(Default)]
struct Patched {
    problems: Vec<String>,
    files: serde_json::Map<String, Value>,
    hashes: serde_json::Map<String, Value>,
}

fn apply(root: &Path, files: &[FileSpec]) -> Result<Patched, String> {
    let mut result = Patched::default();
    for (source, target, patches) in files {
        let bytes = match fs::read(root.join(source)) {
            Ok(bytes) => bytes,
            Err(e) => {
                result.problems.push(format!(
                    "{source}: cannot read upstream ({})",
                    os_message(&e)
                ));
                continue;
            }
        };
        let mut text = normalized_text(&bytes)?;
        result
            .hashes
            .insert(source.clone(), Value::String(digest(&bytes)));
        for (number, (old, new)) in patches.iter().enumerate() {
            let count = text.matches(old).count();
            if count == 1 {
                text = text.replacen(old, new, 1);
            } else {
                result.problems.push(format!(
                    "{source} patch {}: anchor found {count}x: {}",
                    number + 1,
                    anchor_preview(old)?
                ));
            }
        }
        result.files.insert(target.clone(), Value::String(text));
    }
    Ok(result)
}

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn os_message(error: &io::Error) -> String {
    let detail = error.to_string();
    detail
        .rsplit_once(" (os error ")
        .map_or_else(|| detail.clone(), |(text, _)| text.to_string())
}

fn normalized_text(bytes: &[u8]) -> Result<String, String> {
    std::str::from_utf8(bytes)
        .map(|text| text.replace("\r\n", "\n").replace('\r', "\n"))
        .map_err(|err| format!("UnicodeError: {err}"))
}

fn anchor_preview(old: &str) -> Result<String, String> {
    let trimmed = old.trim_matches(|c: char| c.is_whitespace() || matches!(c, '\x1c'..='\x1f'));
    if trimmed.is_empty() {
        return Err("IndexError: list index out of range".into());
    }
    let end = trimmed
        .find([
            '\n', '\r', '\x0b', '\x0c', '\x1c', '\x1d', '\x1e', '\u{85}', '\u{2028}', '\u{2029}',
        ])
        .unwrap_or(trimmed.len());
    Ok(python_repr(
        &trimmed[..end].chars().take(70).collect::<String>(),
    ))
}

fn python_repr(text: &str) -> String {
    use std::fmt::Write as _;

    let quote = if text.contains('\'') && !text.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::from(quote);
    for c in text.chars() {
        match c {
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote || c == '\\' => {
                out.push('\\');
                out.push(c);
            }
            c if c.is_control() || (c.is_whitespace() && c != ' ') => {
                let code = u32::from(c);
                let _ = if code < 0x100 {
                    write!(out, "\\x{code:02x}")
                } else {
                    write!(out, "\\u{code:04x}")
                };
            }
            _ => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// The CLI entry point for the ported helper. The app owns routing and exit
/// handling; this unit owns the builder's arguments, artifacts and messages.
pub fn run_builder(args: &[String]) -> i32 {
    let [flag, prefix, source, out] = args else {
        eprintln!("{USAGE}");
        return 2;
    };
    if flag != "--prefix" || !Path::new(prefix).is_absolute() {
        eprintln!("{USAGE}");
        return 2;
    }
    let prefix = prefix.trim_end_matches('/');
    let prefix = if prefix.is_empty() { "/" } else { prefix };
    match build_plugin(&upstream(), prefix, Path::new(source), Path::new(out)) {
        Ok(label) => {
            println!("omafaze: plugin built in {out} (Omarchy {label} lock screen)");
            0
        }
        Err(error) => {
            eprintln!("{error}");
            1
        }
    }
}

/// Build a candidate without CLI output. The shell integration validates
/// this tree separately before replacing its installed plugin.
pub fn build_plugin(
    root: &Path,
    prefix: &str,
    source: &Path,
    out: &Path,
) -> Result<String, String> {
    let mut own_text = serde_json::Map::new();
    let mut own = BTreeMap::new();
    let mut missing = Vec::new();
    for name in OWN_FILES {
        let path = source.join(name);
        if !path.is_file() {
            missing.push(format!("  - missing plugin source file {name}"));
            continue;
        }
        let bytes = fs::read(path).map_err(|e| e.to_string())?;
        own.insert(name, digest(&bytes));
        own_text.insert(name.to_string(), Value::String(normalized_text(&bytes)?));
    }
    if !missing.is_empty() {
        return Err(format!("{FAIL}\n{}", missing.join("\n")));
    }

    let profiles: Vec<Profile> =
        serde_json::from_str(include_str!("profiles.json")).map_err(|e| e.to_string())?;
    let mut failures = String::new();
    for (label, specs) in profiles {
        let mut built = apply(root, &specs)?;
        if built.problems.is_empty() {
            built.files.extend(own_text);
            let hashes: BTreeMap<_, _> = built.hashes.into_iter().collect();
            let metadata = json!({
                "own": own,
                "sha256": hashes,
                "source": lexical_absolute(source).map_err(|e| e.to_string())?,
                "upstream": root,
            });
            let metadata = ascii_json(&metadata)?;
            publish(out, prefix, built.files, &metadata).map_err(|e| format!("omafaze: {e}"))?;
            return Ok(label);
        }
        failures.push_str(&format!("\n  Omarchy {label} anchors:"));
        for problem in built.problems {
            failures.push_str(&format!("\n    - {problem}"));
        }
    }
    Err(format!(
        "{FAIL}\n  no Omafaze patch set matches the shell sources in {}{failures}",
        root.display()
    ))
}

fn lexical_absolute(path: &Path) -> io::Result<PathBuf> {
    let mut abs = PathBuf::new();
    for component in std::path::absolute(path)?.components() {
        if component == Component::ParentDir {
            abs.pop();
        } else {
            abs.push(component);
        }
    }
    Ok(abs)
}

fn ascii_json(value: &Value) -> Result<String, String> {
    use std::fmt::Write as _;

    let json = serde_json::to_string_pretty(value).map_err(|e| e.to_string())?;
    let mut out = String::new();
    for word in json.encode_utf16() {
        if word < 127 {
            out.push(char::from(word as u8));
        } else {
            let _ = write!(out, "\\u{word:04x}");
        }
    }
    out.push('\n');
    Ok(out)
}

fn publish(
    out: &Path,
    prefix: &str,
    files: serde_json::Map<String, Value>,
    metadata: &str,
) -> io::Result<()> {
    use rustix::fs::{CWD, RenameFlags, renameat_with};

    let parent = out
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let stage = tempfile::Builder::new()
        .prefix(".omafaze-build.")
        .tempdir_in(parent)?;
    for (target, text) in files {
        let text = text
            .as_str()
            .ok_or_else(|| io::Error::new(ErrorKind::InvalidData, "plugin output must be text"))?;
        fs::write(stage.path().join(target), text.replace("@PREFIX@", prefix))?;
    }
    fs::write(stage.path().join("upstream.json"), metadata)?;
    fs::set_permissions(stage.path(), fs::Permissions::from_mode(0o755))?;
    // Atomically exchange a complete tree for an existing directory. If
    // publication fails, its old output is still in place, and TempDir cleans
    // the staged tree. This is not the caller's live-plugin rollback.
    match fs::symlink_metadata(out) {
        Ok(m) if m.is_dir() => renameat_with(CWD, stage.path(), CWD, out, RenameFlags::EXCHANGE)?,
        Ok(_) => {
            return Err(io::Error::new(
                ErrorKind::NotADirectory,
                "output is not a directory",
            ));
        }
        Err(e) if e.kind() == ErrorKind::NotFound => {
            renameat_with(CWD, stage.path(), CWD, out, RenameFlags::NOREPLACE)?;
        }
        Err(e) => return Err(e),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_universal_newlines_without_modifying_hashes() -> Result<(), String> {
        assert_eq!(normalized_text(b"a\r\nb\rc")?, "a\nb\nc");
        assert_ne!(digest(b"a\r\n"), digest(b"a\n"));
        Ok(())
    }

    #[test]
    fn diagnostic_truncates_before_escaping() -> Result<(), String> {
        let quoted = anchor_preview("   a 'quote'\u{2028}second line")?;
        assert_eq!(quoted, "\"a 'quote'\"");
        assert_eq!(
            anchor_preview(&"🙂".repeat(72))?,
            format!("'{}'", "🙂".repeat(70))
        );
        assert!(anchor_preview("\n\t").is_err());
        Ok(())
    }

    #[test]
    fn metadata_escapes_unicode_as_python_json_does() -> Result<(), String> {
        assert_eq!(
            ascii_json(&json!({"a": "é🙂"}))?,
            "{\n  \"a\": \"\\u00e9\\ud83d\\ude42\"\n}\n"
        );
        Ok(())
    }

    #[test]
    fn publish_replaces_tree_and_cleans_stage() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        let out = dir.path().join("plugin");
        fs::create_dir(&out)?;
        fs::write(out.join("obsolete.qml"), "obsolete")?;
        let files = [("Lock.qml".into(), json!("@PREFIX@"))]
            .into_iter()
            .collect();
        publish(&out, "/usr", files, "{}\n")?;
        assert_eq!(fs::read_to_string(out.join("Lock.qml"))?, "/usr");
        assert!(!out.join("obsolete.qml").exists());
        assert_eq!(fs::read_dir(dir.path())?.count(), 1);
        Ok(())
    }

    #[test]
    fn refused_publication_leaves_existing_target_intact() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        let out = dir.path().join("existing-file");
        fs::write(&out, "original")?;
        assert!(publish(&out, "/usr", serde_json::Map::new(), "{}\n").is_err());
        assert_eq!(fs::read_to_string(out)?, "original");
        assert_eq!(fs::read_dir(dir.path())?.count(), 1);
        Ok(())
    }
}
