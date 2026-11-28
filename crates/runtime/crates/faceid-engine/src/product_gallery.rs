//! Native Omafaze gallery entry points. Indices name ordered appearances,
//! while the private template labels and compatibility store are Rust-only.

use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::{fs::OpenOptionsExt, net::UnixStream};
use std::time::Duration;

use faceid_core::config::Config;
use faceid_core::policy::Lockout;
#[cfg(not(feature = "candidate-scanner"))]
use faceid_core::seal::SystemdCredsSealer;
use faceid_core::store::valid_user;
#[cfg(not(feature = "candidate-scanner"))]
use faceid_core::store::{AppearanceMeta, MAX_APPEARANCES, TemplateStore};
use faceid_core::{Error, Result, config_path, socket_path, template_dir};
use serde_json::{Value, json};

use crate::wire;

#[cfg(not(feature = "candidate-scanner"))]
struct Row {
    key: String,
    name: String,
    created: u64,
    ir: bool,
    samples: usize,
}

#[cfg(not(feature = "candidate-scanner"))]
fn rows(items: Vec<AppearanceMeta>) -> Vec<Row> {
    let mut rows: Vec<Row> = Vec::new();
    for item in items {
        let key = item.label.split('~').next().unwrap_or(&item.label);
        if let Some(row) = rows.iter_mut().find(|r| r.key == key) {
            row.samples += 1;
        } else {
            rows.push(Row {
                key: key.into(),
                name: item.display_name.unwrap_or_else(|| key.into()),
                created: item.created_at,
                ir: item.ir,
                samples: 1,
            });
        }
    }
    rows
}

pub(crate) fn local_iso(epoch: u64) -> String {
    let mut tm = std::mem::MaybeUninit::uninit();
    let seconds = libc::time_t::try_from(epoch).unwrap_or(0);
    // SAFETY: localtime_r initializes the writable tm slot on success.
    let ptr = unsafe { libc::localtime_r(&seconds, tm.as_mut_ptr()) };
    if ptr.is_null() {
        return String::new();
    }
    let mut out = [0; 32];
    // SAFETY: `ptr` points to the initialized tm, the format is NUL-terminated,
    // and `out.len()` is the exact size of the writable output buffer.
    let size = unsafe {
        libc::strftime(
            out.as_mut_ptr().cast(),
            out.len(),
            c"%Y-%m-%dT%H:%M:%S".as_ptr(),
            ptr,
        )
    };
    String::from_utf8_lossy(&out[..size]).into_owned()
}

pub(crate) fn metadata(user: &str) -> Result<Value> {
    let cfg = Config::load(config_path())?;
    #[cfg(feature = "candidate-scanner")]
    let list = {
        use crate::candidate_gallery;
        use omafaze_candidate_scanner::Camera;
        let store = candidate_gallery::store(&cfg, user)?;
        let gallery = candidate_gallery::read_gallery(&store)?;
        gallery
            .appearances()
            .iter()
            .map(|row| {
                json!({
                    "name": row.name(), "created": row.created(),
                    "kind": if row.camera() == Camera::Ir { "ir" } else { "rgb" },
                    "samples": row.samples().len(),
                })
            })
            .collect::<Vec<_>>()
    };
    #[cfg(not(feature = "candidate-scanner"))]
    let list = rows(TemplateStore::appearances(user)?.items.unwrap_or_default())
        .into_iter()
        .map(|row| {
            json!({
                "name": row.name, "created": local_iso(row.created),
                "kind": if row.ir { "ir" } else { "rgb" }, "samples": row.samples
            })
        })
        .collect::<Vec<_>>();
    Ok(json!({ "appearances": list, "lockedOut": Lockout::load(user).paused(&cfg) }))
}

fn read_metadata(user: &str) -> Result<Value> {
    if !valid_user(user) {
        return Err(Error::Policy("invalid user".into()));
    }
    // SAFETY: geteuid has no arguments and does not modify memory.
    if unsafe { libc::geteuid() } == 0 {
        return metadata(user);
    }
    let mut stream = UnixStream::connect(socket_path())?;
    if wire::peer_uid_on(stream.as_raw_fd()) != Some(0) {
        return Err(Error::Policy("not the root broker".into()));
    }
    stream.set_read_timeout(Some(Duration::from_secs(3)))?;
    stream.set_write_timeout(Some(Duration::from_secs(2)))?;
    writeln!(stream, "META {user}")?;
    let mut line = String::new();
    BufReader::new(stream).take(8192).read_line(&mut line)?;
    let data = line
        .strip_suffix('\n')
        .and_then(|s| s.strip_prefix("META "))
        .ok_or_else(|| Error::Protocol("metadata request refused".into()))?;
    Ok(serde_json::from_str(data)?)
}

pub(crate) fn dispatch(args: &[String]) -> Option<Result<i32>> {
    let command = args.get(1)?.as_str();
    let user = args.get(2).map(String::as_str);
    Some(match (command, user, args.len()) {
        ("enroll", Some(user), _) => crate::product_enroll::enroll(user, &args[3..]),
        ("list", Some(user), 3) => read_metadata(user).map(|m| {
            println!("{}", m["appearances"]);
            0
        }),
        ("locked-out", Some(user), 3) => read_metadata(user).map(|m| {
            println!("{}", m["lockedOut"]);
            0
        }),
        ("rename" | "remove", Some(user), _) => edit(command, user, &args[3..]),
        ("enroll" | "list" | "locked-out" | "rename" | "remove", _, _) => {
            Err(Error::Policy("invalid gallery arguments".into()))
        }
        _ => return None,
    })
}

pub(crate) fn check_account(user: &str) -> Result<()> {
    if !valid_user(user) || wire::uid_of(user).is_none() {
        return Err(Error::Policy(format!("unknown user {user}")));
    }
    Ok(())
}

/// The broker never rewrites compat galleries after verification. Serialize
/// native writers so a concurrent enrollment, rename or remove cannot lose
/// an update or make a slot change mid-transaction.
pub(crate) fn lock(user: &str) -> Result<File> {
    let dir = template_dir();
    fs::create_dir_all(&dir)?;
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .open(dir.join(format!(".{user}.lock")))?;
    file.try_lock()
        .map_err(|e| Error::Busy(format!("gallery busy: {e}")))?;
    Ok(file)
}

#[cfg(not(feature = "candidate-scanner"))]
fn edit(command: &str, user: &str, args: &[String]) -> Result<i32> {
    crate::require_root()?;
    check_account(user)?;
    let _lock = lock(user)?;
    if command == "remove" && args.len() == 1 && args[0] == "all" {
        TemplateStore::purge(user)?;
        println!("Removed all appearances.");
        return Ok(0);
    }
    if args.len() != if command == "rename" { 2 } else { 1 } {
        return Err(Error::Policy("invalid gallery arguments".into()));
    }
    let mut store = TemplateStore::load(user)?;
    let rows = rows(store.metadata());
    let raw = &args[0];
    let index = raw.parse::<usize>().ok().and_then(|i| i.checked_sub(1));
    let Some((index, row)) = index.and_then(|i| rows.get(i).map(|row| (i, row))) else {
        eprintln!("omafaze: no appearance {raw} (have {})", rows.len());
        return Ok(1);
    };
    let name = if command == "rename" {
        let name = clean_name(&args[1]);
        if name.is_empty() {
            eprintln!("omafaze: the name is empty");
            return Ok(1);
        }
        store.display_names.insert(row.key.clone(), name.clone());
        name
    } else {
        store.remove_group(&row.key);
        row.name.clone()
    };
    if store.templates.is_empty() {
        TemplateStore::purge(user)?;
    } else {
        let cfg = Config::load(config_path())?;
        store.save_with(user, cfg.template_storage, &SystemdCredsSealer)?;
    }
    if command == "rename" {
        println!("Renamed appearance {} to \"{name}\".", index + 1);
    } else {
        println!("Removed \"{name}\".");
    }
    Ok(0)
}

#[cfg(feature = "candidate-scanner")]
fn edit(command: &str, user: &str, args: &[String]) -> Result<i32> {
    use crate::candidate_gallery;
    use omafaze_candidate_scanner::GalleryError;

    crate::require_root()?;
    check_account(user)?;
    let _lock = lock(user)?;
    let cfg = Config::load(config_path())?;
    let store = candidate_gallery::store(&cfg, user)?;
    if command == "remove" && args == ["all"] {
        store
            .update(|gallery| {
                gallery.clear();
                Ok(())
            })
            .map_err(candidate_gallery::store_error)?;
        println!("Removed all appearances.");
        return Ok(0);
    }
    if args.len() != if command == "rename" { 2 } else { 1 } {
        return Err(Error::Policy("invalid gallery arguments".into()));
    }
    let index = args[0]
        .parse::<usize>()
        .ok()
        .and_then(|n| n.checked_sub(1))
        .ok_or_else(|| Error::Policy("invalid appearance index".into()))?;
    let name = store
        .update(|gallery| {
            let name = if command == "rename" {
                gallery.rename(index, &args[1])
            } else {
                gallery.remove(index)
            };
            name.ok_or(GalleryError::Invalid)
        })
        .map_err(candidate_gallery::store_error)?;
    if command == "rename" {
        println!("Renamed appearance {} to \"{name}\".", index + 1);
    } else {
        println!("Removed \"{name}\".");
    }
    Ok(0)
}

pub(crate) fn clean_name(input: &str) -> String {
    let mut out = String::new();
    for word in input.split(|ch: char| ch.is_ascii_control() || matches!(ch, '"' | '\\' | ' ')) {
        if word.is_empty() {
            continue;
        }
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(word);
        if out.len() >= 40 {
            out.truncate(out.floor_char_boundary(40));
            break;
        }
    }
    out.trim_end_matches(' ').to_owned()
}

#[cfg(not(feature = "candidate-scanner"))]
pub(crate) fn new_appearance(store: &TemplateStore, name: &str) -> Result<(String, String)> {
    let count = count(store);
    if count >= MAX_APPEARANCES {
        return Err(Error::Policy(format!(
            "already {MAX_APPEARANCES} appearances, remove one first"
        )));
    }
    let key = (1..=MAX_APPEARANCES)
        .map(|n| format!("appearance-{n}"))
        .find(|key| !store.has_group(key))
        .ok_or_else(|| Error::Policy("no free appearance slot".into()))?;
    let name = clean_name(name);
    let name = if !name.is_empty() {
        name
    } else if count == 0 {
        "Face".into()
    } else {
        format!("Appearance {}", count + 1)
    };
    Ok((key, name))
}

#[cfg(not(feature = "candidate-scanner"))]
pub(crate) fn count(store: &TemplateStore) -> usize {
    rows(store.metadata()).len()
}

#[cfg(all(test, not(feature = "candidate-scanner")))]
mod tests {
    use super::*;

    #[test]
    fn names_are_safe_and_not_keys() {
        assert_eq!(clean_name("  Näme\\\"\twith   spaces "), "Näme with spaces");
        assert_eq!(clean_name(&"🙂".repeat(11)), "🙂".repeat(10));
        let mut store = TemplateStore::default();
        let (first, name) = new_appearance(&store, "同じ").unwrap();
        store.add(&first, vec![1.0], true);
        store.add(&format!("{first}~2"), vec![1.0], true);
        store.display_names.insert(first.clone(), name.clone());
        let (second, another) = new_appearance(&store, "同じ").unwrap();
        assert_ne!(first, second);
        assert_eq!(name, another);
        store.add(&second, vec![1.0], false);
        let rows = rows(store.metadata());
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].samples, 2);
        assert_eq!(rows[0].name, "同じ");
    }
}
