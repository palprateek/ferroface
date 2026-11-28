//! Omarchy's user-side handover. Building, validating, publishing and
//! recovering a plugin never change PAM or the greeter's auth stack.

mod diagnostics;

pub(super) use diagnostics::doctor;

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs::{self, File};
use std::io;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use rustix::fs::{CWD, FlockOperation, RenameFlags, flock, renameat_with};
use serde_json::Value;

use super::{CONFIG, CliResult, captured, on, prefix, text};

const PLUGIN_ID: &str = "io.github.palprateek.omafaze";
const STOCK_LOCK: &str = "omarchy.lock";
const STOCK_POLKIT: &str = "omarchy.polkit";
const WAIT: Duration = Duration::from_secs(15);
const POLL_INTERVAL: Duration = Duration::from_millis(500);

struct Layout {
    config_dir: PathBuf,
    installed: PathBuf,
    backups: PathBuf,
    source: PathBuf,
    upstream: PathBuf,
}

impl Layout {
    fn current() -> Result<Self, String> {
        let home = env::var_os("HOME")
            .map(PathBuf::from)
            .filter(|p| p.is_absolute())
            .ok_or("cannot find the user’s home directory")?;
        let config_dir = home.join(".config/omarchy");
        Ok(Self {
            installed: config_dir.join("plugins").join(PLUGIN_ID),
            config_dir,
            backups: home.join(".local/share/omarchy-plugin-backups"),
            source: prefix().join("share/omafaze/plugin"),
            upstream: env::var_os("OMAFAZE_UPSTREAM")
                .map(PathBuf::from)
                .unwrap_or_else(|| "/usr/share/omarchy/shell/plugins".into()),
        })
    }
}

enum Registry {
    Explicit(BTreeMap<String, bool>),
    Legacy(BTreeSet<String>),
}

impl Registry {
    fn read(layout: &Layout) -> Option<Self> {
        if let Some(raw) = captured(
            Path::new("timeout"),
            &["5", "omarchy", "plugin", "list", "--json"],
        ) && let Ok(Value::Array(items)) = serde_json::from_str::<Value>(&raw)
        {
            let states: BTreeMap<_, _> = items
                .iter()
                .filter_map(|item| {
                    Some((
                        item.get("id")?.as_str()?.to_owned(),
                        item.get("enabled")?.as_bool()?,
                    ))
                })
                .collect();
            if !states.is_empty() {
                return Some(Self::Explicit(states));
            }
        }
        let config: Value =
            serde_json::from_slice(&fs::read(layout.config_dir.join("shell.json")).ok()?).ok()?;
        let disabled = match config.get("disabledPlugins") {
            None | Some(Value::Null) => BTreeSet::new(),
            Some(Value::Array(list)) => list
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect(),
            Some(_) => return None,
        };
        Some(Self::Legacy(disabled))
    }

    fn enabled(&self, id: &str) -> Option<bool> {
        match self {
            Self::Explicit(states) => states.get(id).copied(),
            Self::Legacy(disabled) => Some(!disabled.contains(id)),
        }
    }

    fn handed_over(&self) -> bool {
        self.enabled(STOCK_LOCK) == Some(false) && self.enabled(STOCK_POLKIT) == Some(false)
    }

    fn stock_enabled(&self) -> bool {
        self.enabled(PLUGIN_ID) == Some(false)
            && self.enabled(STOCK_LOCK) == Some(true)
            && self.enabled(STOCK_POLKIT) == Some(true)
    }
}

fn status_is_live(raw: &str) -> bool {
    serde_json::from_str::<Value>(raw).is_ok_and(|status| {
        status.get("plugin").and_then(Value::as_str) == Some(PLUGIN_ID)
            && status.get("polkitRegistered").and_then(Value::as_bool) == Some(true)
    })
}

fn live_with_timeout(max: Duration) -> bool {
    // Coreutils timeout is part of the Linux host; bound a dead shell IPC
    // command as well as the total wait.
    let max = format!("{:.3}", max.as_secs_f64().max(0.001));
    captured(
        Path::new("timeout"),
        &[&max, "omarchy-shell", "omafaze", "status"],
    )
    .is_some_and(|response| status_is_live(&response))
}

fn plugin_live() -> bool {
    live_with_timeout(Duration::from_secs(3))
}

fn wait_live() -> bool {
    let end = Instant::now() + WAIT;
    while let Some(left) = end.checked_duration_since(Instant::now()) {
        if live_with_timeout(left.min(Duration::from_secs(3))) {
            return true;
        }
        let left = end.saturating_duration_since(Instant::now());
        thread::sleep(POLL_INTERVAL.min(left));
    }
    false
}

fn quietly(tool: &str, args: &[&str]) -> bool {
    Command::new(tool)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|status| status.success())
}

fn omarchy(args: &[&str]) -> bool {
    let mut bounded = vec!["10", "omarchy"];
    bounded.extend_from_slice(args);
    quietly("timeout", &bounded)
}

fn fallback_to_stock(layout: &Layout) {
    eprintln!("omafaze: switching back to Omarchy's own lock screen and polkit dialog");
    // Run all recovery operations even if one fails. Do not discard the
    // previous tree here: only hand control back to the two stock plugins.
    let disabled = omarchy(&["plugin", "disable", PLUGIN_ID]);
    let lock = omarchy(&["plugin", "enable", STOCK_LOCK]);
    let polkit = omarchy(&["plugin", "enable", STOCK_POLKIT]);
    let restarted = omarchy(&["restart", "shell"]);
    let verified = Registry::read(layout).is_some_and(|state| state.stock_enabled());
    if !(disabled && lock && polkit && restarted && verified) {
        eprintln!(
            "omafaze: could not confirm stock lock and polkit recovery; check Omarchy's plugin state"
        );
    }
    quietly(
        "notify-send",
        &[
            "-u",
            "critical",
            "Omafaze",
            if verified && restarted {
                "The Omafaze plugin failed to load, so Omarchy's own lock screen is back. Run: omafaze doctor"
            } else {
                "Could not confirm recovery after an Omafaze failure. Check Omarchy's lock and polkit plugins."
            },
        ],
    );
}

pub(super) fn sync() -> CliResult {
    if rustix::process::geteuid().is_root() {
        return Err("run sync as your user, not root".into());
    }
    sync_at(&Layout::current()?)
}

pub(super) fn install() -> CliResult {
    let layout = Layout::current()?;
    fs::create_dir_all(&layout.config_dir).map_err(|e| e.to_string())?;
    publish(&layout, true)
}

pub(super) fn preview_install() -> CliResult {
    let layout = Layout::current()?;
    let existing = installed_tree(&layout, true)?;
    let stage = tempfile::Builder::new()
        .prefix("omafaze-preview.")
        .tempdir()
        .map_err(|err| err.to_string())?;
    let candidate = stage.path().join("plugin");
    if !build_candidate(&layout, &candidate)? {
        return Ok(false);
    }
    let registry = Registry::read(&layout).ok_or("cannot read Omarchy's plugin registry")?;
    let action = if !existing {
        "Install plugin at"
    } else if !same_tree(&candidate, &layout.installed).map_err(|err| err.to_string())? {
        println!(
            "  Back up the previous plugin under {}.",
            layout.backups.display()
        );
        "Replace plugin at"
    } else {
        "Keep existing plugin at"
    };
    println!("  {action} {}.", layout.installed.display());
    if registry.enabled(PLUGIN_ID) != Some(true) || !registry.handed_over() {
        println!("  Hand over stock lock screen and polkit to {PLUGIN_ID}.");
    } else {
        println!("  Keep the existing lock screen and polkit handover.");
    }
    println!("  Setup may restart Omarchy Shell and checks that lock and polkit respond.");
    Ok(true)
}

/// Public uninstall must not remove the backend while the desktop still
/// depends on it. A successful restart and lock IPC are both required.
pub(super) fn restore_stock() -> Result<(), String> {
    let layout = Layout::current()?;
    let was_stock = Registry::read(&layout).is_some_and(|state| state.stock_enabled());
    if !was_stock || layout.installed.is_dir() {
        let disabled = omarchy(&["plugin", "disable", PLUGIN_ID]);
        let lock = omarchy(&["plugin", "enable", STOCK_LOCK]);
        let polkit = omarchy(&["plugin", "enable", STOCK_POLKIT]);
        let restarted = omarchy(&["restart", "shell"]);
        let stock = Registry::read(&layout).is_some_and(|state| state.stock_enabled());
        if !(disabled && lock && polkit && restarted && stock) {
            return Err(
                "cannot confirm Omarchy's stock lock and polkit; the desktop was not fully handed back"
                    .into(),
            );
        }
    }
    if !quietly("timeout", &["3", "omarchy-shell", "lock", "status"]) {
        return Err(
            "stock lock screen is not answering; the desktop was not fully handed back".into(),
        );
    }
    Ok(())
}

pub(super) fn archive() -> Result<(), String> {
    let layout = Layout::current()?;
    match fs::symlink_metadata(&layout.installed) {
        Ok(meta) if meta.is_dir() => {
            let lock = File::open(&layout.config_dir).map_err(|e| e.to_string())?;
            flock(&lock, FlockOperation::NonBlockingLockExclusive).map_err(|e| e.to_string())?;
            let saved = backup(&layout).map_err(|e| e.to_string())?;
            fs::remove_dir_all(&layout.installed).map_err(|e| e.to_string())?;
            println!("Plugin moved to {}", saved.display());
            let _ = prune_backups(&layout.backups);
            Ok(())
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        _ => Err("installed plugin is not a real directory".into()),
    }
}

fn sync_at(layout: &Layout) -> CliResult {
    publish(layout, false)
}

fn installed_tree(layout: &Layout, setup: bool) -> Result<bool, String> {
    match fs::symlink_metadata(&layout.installed) {
        Ok(meta) if meta.is_dir() => Ok(true),
        Err(e) if e.kind() == io::ErrorKind::NotFound && setup => Ok(false),
        _ if !layout.installed.is_dir() && !setup => {
            Err("not set up for you yet: omafaze setup".into())
        }
        _ => Err("installed plugin is not a real directory".into()),
    }
}

fn build_candidate(layout: &Layout, candidate: &Path) -> CliResult {
    if let Err(error) = omafaze::plugin_port::build_plugin(
        &layout.upstream,
        &prefix().to_string_lossy(),
        &layout.source,
        candidate,
    ) {
        eprintln!("{error}");
        return Ok(false);
    }
    if !Command::new("timeout")
        .args(["10", "omarchy", "plugin", "validate"])
        .arg(candidate)
        .stdout(Stdio::null())
        .status()
        .is_ok_and(|status| status.success())
    {
        return Err("the built plugin failed Omarchy's manifest validation".into());
    }
    Ok(true)
}

fn publish(layout: &Layout, setup: bool) -> CliResult {
    let existing = installed_tree(layout, setup)?;
    // A lock on the config directory keeps concurrent hooks from publishing
    // or rolling back each other's candidate. No persistent lockfile.
    let lock = File::open(&layout.config_dir).map_err(|err| err.to_string())?;
    flock(&lock, FlockOperation::NonBlockingLockExclusive)
        .map_err(|err| format!("cannot lock shell plugin updates: {err}"))?;
    let stage = tempfile::Builder::new()
        .prefix(".omafaze-candidate.")
        .tempdir_in(&layout.config_dir)
        .map_err(|err| err.to_string())?;
    let candidate = stage.path().join("plugin");
    if !build_candidate(layout, &candidate)? {
        return Ok(false);
    }

    let before = Registry::read(layout).ok_or("cannot read Omarchy's plugin registry")?;
    let replaced =
        !existing || !same_tree(&candidate, &layout.installed).map_err(|err| err.to_string())?;
    if !existing {
        fs::create_dir_all(layout.config_dir.join("plugins")).map_err(|e| e.to_string())?;
        renameat_with(
            CWD,
            &candidate,
            CWD,
            &layout.installed,
            RenameFlags::NOREPLACE,
        )
        .map_err(|e| format!("cannot publish plugin: {e}"))?;
        println!("Plugin installed.");
    } else if replaced {
        let saved = backup(layout).map_err(|err| format!("cannot back up plugin: {err}"))?;
        exchange(&candidate, &layout.installed)
            .map_err(|err| format!("cannot publish plugin: {err}"))?;
        println!("Plugin rebuilt (previous copy in {}).", saved.display());
        if let Err(err) = prune_backups(&layout.backups) {
            eprintln!("omafaze: could not prune plugin backups: {err}");
        }
    } else {
        println!("Plugin already up to date.");
    }
    if setup && replaced {
        quietly("timeout", &["5", "omarchy-shell", "shell", "rescanPlugins"]);
    }

    let was_enabled = before.enabled(PLUGIN_ID) == Some(true);
    let config = fs::read_to_string(CONFIG).unwrap_or_default();
    let handover = (!was_enabled || !before.handed_over())
        && (setup || was_enabled || on(&config, "lock") || on(&config, "polkit"));
    if handover {
        let polkit = omarchy(&["plugin", "disable", STOCK_POLKIT]);
        let enabled = polkit && omarchy(&["plugin", "enable", PLUGIN_ID]);
        let verified = Registry::read(layout)
            .is_some_and(|state| state.enabled(PLUGIN_ID) == Some(true) && state.handed_over());
        if !(enabled && verified) {
            eprintln!("omafaze: the plugin is not enabled; run: omafaze setup");
            if replaced
                && let Err(error) = undo_publication(&candidate, &layout.installed, existing)
            {
                eprintln!("omafaze: could not restore previous plugin files: {error}");
            }
            fallback_to_stock(layout);
            return Ok(false);
        }
    } else if !was_enabled {
        return Err("the plugin is not enabled; run: omafaze setup".into());
    }

    if !replaced && !handover && plugin_live() {
        println!("Omafaze plugin is live.");
        return Ok(true);
    }
    println!("Restarting the shell to load it…");
    let restarted = omarchy(&["restart", "shell"]);
    // A refused restart (for example, while the session is locked) may
    // leave the old instance replying to IPC. That is not evidence that
    // the newly published files loaded.
    if (restarted && wait_live()) || (!restarted && !replaced && plugin_live()) {
        println!("Omafaze plugin is live.");
        return Ok(true);
    }

    if !restarted {
        eprintln!("omafaze: shell restart did not complete");
    }
    eprintln!("omafaze: the rebuilt plugin did not come up; restoring the previous copy");
    if replaced {
        match undo_publication(&candidate, &layout.installed, existing) {
            Ok(()) if existing => {
                omarchy(&["restart", "shell"]);
                if wait_live() {
                    println!("Previous plugin restored.");
                    return Ok(false);
                }
            }
            Ok(()) => {}
            Err(error) => eprintln!("omafaze: could not restore previous plugin files: {error}"),
        }
    }
    fallback_to_stock(layout);
    Ok(false)
}

fn undo_publication(candidate: &Path, installed: &Path, existing: bool) -> io::Result<()> {
    if existing {
        exchange(candidate, installed)
    } else {
        fs::rename(installed, candidate)
    }
}

fn exchange(left: &Path, right: &Path) -> io::Result<()> {
    Ok(renameat_with(CWD, left, CWD, right, RenameFlags::EXCHANGE)?)
}

fn same_tree(left: &Path, right: &Path) -> io::Result<bool> {
    let left_type = fs::symlink_metadata(left)?.file_type();
    let right_type = fs::symlink_metadata(right)?.file_type();
    if left_type != right_type {
        return Ok(false);
    }
    if left_type.is_file() {
        return Ok(fs::read(left)? == fs::read(right)?);
    }
    if left_type.is_symlink() {
        return Ok(fs::read_link(left)? == fs::read_link(right)?);
    }
    if !left_type.is_dir() {
        return Ok(false);
    }
    let names = |path: &Path| -> io::Result<BTreeSet<_>> {
        fs::read_dir(path)?
            .map(|entry| entry.map(|value| value.file_name()))
            .collect()
    };
    let entries = names(left)?;
    if entries != names(right)? {
        return Ok(false);
    }
    for name in entries {
        if !same_tree(&left.join(&name), &right.join(name))? {
            return Ok(false);
        }
    }
    Ok(true)
}

fn copy_tree(source: &Path, dest: &Path) -> io::Result<()> {
    let metadata = fs::symlink_metadata(source)?;
    if metadata.is_dir() {
        fs::create_dir(dest)?;
        for entry in fs::read_dir(source)? {
            let entry = entry?;
            copy_tree(&entry.path(), &dest.join(entry.file_name()))?;
        }
        fs::set_permissions(dest, metadata.permissions())?;
    } else if metadata.is_file() {
        fs::copy(source, dest)?;
    } else if metadata.is_symlink() {
        std::os::unix::fs::symlink(fs::read_link(source)?, dest)?;
    } else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "unsupported plugin file type",
        ));
    }
    Ok(())
}

fn backup(layout: &Layout) -> io::Result<PathBuf> {
    fs::create_dir_all(&layout.backups)?;
    let stamp = Command::new("date").arg("+%Y%m%d-%H%M%S").output()?;
    let stamp_text = text(&stamp);
    if !stamp.status.success()
        || stamp_text.len() != 15
        || !stamp_text.bytes().all(|b| b.is_ascii_digit() || b == b'-')
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid backup timestamp",
        ));
    }
    let stage = tempfile::tempdir_in(&layout.backups)?;
    let previous = stage.path().join("plugin");
    copy_tree(&layout.installed, &previous)?;
    for index in 0..100 {
        let suffix = if index == 0 {
            String::new()
        } else {
            format!("-{index:02}")
        };
        let name = layout
            .backups
            .join(format!("{PLUGIN_ID}-{stamp_text}{suffix}"));
        match renameat_with(CWD, &previous, CWD, &name, RenameFlags::NOREPLACE) {
            Ok(()) => return Ok(name),
            Err(rustix::io::Errno::EXIST) => continue,
            Err(error) => return Err(error.into()),
        }
    }
    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        "too many backups for one timestamp",
    ))
}

fn prune_backups(root: &Path) -> io::Result<()> {
    let mut entries = Vec::new();
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        let name = entry.file_name();
        if entry.file_type()?.is_dir()
            && name.to_string_lossy().starts_with(&format!("{PLUGIN_ID}-"))
        {
            entries.push(entry.path());
        }
    }
    entries.sort();
    let old = entries.len().saturating_sub(3);
    for path in entries.into_iter().take(old) {
        fs::remove_dir_all(path)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn liveness_requires_the_current_plugin_and_registered_polkit() {
        let reply = format!(r#"{{"plugin":"{PLUGIN_ID}","polkitRegistered":true}}"#);
        assert!(status_is_live(&reply));
        assert!(!status_is_live(&reply.replace("true", "\"true\"")));
        assert!(!status_is_live(&reply.replace(PLUGIN_ID, "old")));
        assert!(!status_is_live(&format!("invalid {reply}")));
    }

    #[test]
    fn trees_compare_bytes_and_do_not_follow_symlinks() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        let a = dir.path().join("a");
        let b = dir.path().join("b");
        fs::create_dir(&a)?;
        fs::write(a.join("data"), b"original")?;
        std::os::unix::fs::symlink("missing", a.join("link"))?;
        copy_tree(&a, &b)?;
        assert!(same_tree(&a, &b)?);
        fs::write(b.join("data"), b"new")?;
        assert!(!same_tree(&a, &b)?);
        Ok(())
    }

    #[test]
    fn retains_three_backups_without_removing_unrelated_files() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        for id in 0..5 {
            fs::create_dir(dir.path().join(format!("{PLUGIN_ID}-20261119-12345{id}")))?;
        }
        fs::create_dir(dir.path().join("user-data"))?;
        prune_backups(dir.path())?;
        assert_eq!(fs::read_dir(dir.path())?.count(), 4);
        assert!(dir.path().join("user-data").is_dir());
        assert!(
            !dir.path()
                .join(format!("{PLUGIN_ID}-20261119-123450"))
                .exists()
        );
        Ok(())
    }
}
