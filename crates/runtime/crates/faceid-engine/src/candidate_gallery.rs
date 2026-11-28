//! The candidate gallery snapshot the broker hands the scanner.
//!
//! The store is a separate, broker-owned format (`omafaze-original-candidate-v1`)
//! that the product `TemplateStore` never reads or migrates. Only the broker
//! opens it; the unprivileged scanner receives the encoded snapshot in its job.

use std::path::Path;

use faceid_core::config::{Config, StorageMode};
use faceid_core::{Error, template_dir};
use omafaze_candidate_scanner::Gallery;
use omafaze_candidate_scanner::broker::{Error as StoreError, GalleryStore};

use crate::broker::CandidateEvidence;

pub(crate) struct CandidateGallery {
    pub(crate) snapshot: String,
    pub(crate) evidence: CandidateEvidence,
}

/// The gallery format itself caps an encoded gallery at 1 MiB. Bound it again
/// before it enters a job line.
const MAX_SNAPSHOT: usize = 1024 * 1024;

pub(crate) fn store(cfg: &Config, user: &str) -> faceid_core::Result<GalleryStore> {
    let uid = crate::wire::uid_of(user)
        .ok_or_else(|| Error::Policy("unknown candidate gallery account".into()))?;
    GalleryStore::open(&template_dir(), uid, cfg.template_storage).map_err(store_error)
}

pub(crate) fn read_gallery(store: &GalleryStore) -> faceid_core::Result<Gallery> {
    let snapshot = store.snapshot().map_err(store_error)?;
    Gallery::decode(&snapshot).map_err(|_| Error::Policy("invalid candidate gallery".into()))
}

pub(crate) fn store_error(error: StoreError) -> Error {
    match error {
        StoreError::Protection(error) => error,
        StoreError::Io(error) => error.into(),
        StoreError::Gallery(omafaze_candidate_scanner::GalleryError::Full) => {
            Error::Policy("already 3 appearances, remove one first".into())
        }
        _ => Error::Policy("candidate gallery unavailable".into()),
    }
}

pub(crate) fn load(cfg: &Config, user: &str) -> Result<Option<CandidateGallery>, &'static str> {
    let Some(uid) = crate::wire::uid_of(user) else {
        return Err("candidate-gallery");
    };
    load_at(&template_dir(), uid, cfg.template_storage)
}

/// `root` is the private state directory (`/var/lib/omafaze/rust`, 0700 root,
/// already unreachable from the scan user). The store creates its own
/// dedicated child inside it.
fn load_at(
    root: &Path,
    uid: u32,
    mode: StorageMode,
) -> Result<Option<CandidateGallery>, &'static str> {
    if !root.is_dir() {
        return Ok(None);
    }
    let store = match GalleryStore::open(root, uid, mode) {
        Ok(store) => store,
        Err(StoreError::Io(e)) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(StoreError::Protection(_)) => return Err("template-key"),
        Err(_) => return Err("candidate-gallery"),
    };
    let snapshot = match store.snapshot() {
        Ok(snapshot) => snapshot,
        Err(StoreError::Io(e)) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(StoreError::Protection(_)) => return Err("template-key"),
        Err(_) => return Err("candidate-gallery"),
    };
    if snapshot.len() > MAX_SNAPSHOT {
        return Err("candidate-gallery");
    }
    let lanes = omafaze_candidate_scanner::lanes(&snapshot).map_err(|_| "candidate-gallery")?;
    // An empty gallery is the same as no enrollment for this user.
    if !lanes.ir && !lanes.rgb {
        return Ok(None);
    }
    let snapshot = String::from_utf8(snapshot).map_err(|_| "candidate-gallery")?;
    Ok(Some(CandidateGallery {
        snapshot,
        evidence: CandidateEvidence {
            ir: lanes.ir,
            rgb: lanes.rgb,
        },
    }))
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::os::unix::fs::PermissionsExt;

    use super::*;

    const UID: u32 = 4242;
    const HEADER: &str = "OMAFAZE-ORIGINAL-CANDIDATE-1";

    fn root() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o700)).unwrap();
        dir
    }

    fn gallery_json(ir: bool) -> String {
        let samples: Vec<Vec<f32>> = (0..17)
            .map(|_| {
                let mut row = vec![0.0f32; 128];
                row[0] = 1.0;
                row
            })
            .collect();
        serde_json::json!({
            "schema": "omafaze-original-scanner-gallery-v1",
            "appearances": [{
                "name": "Fixture",
                "created": "fixture",
                "ir": ir,
                "center": {"yaw": 0.0, "pitch": 0.5},
                "gaze": null,
                "samples": samples,
            }]
        })
        .to_string()
    }

    fn write_gallery(root: &Path, payload: &str) {
        let dir = root.join("omafaze-original-candidate-v1");
        fs::create_dir_all(&dir).unwrap();
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o700)).unwrap();
        let file = dir.join(format!("{UID}.gallery"));
        fs::write(&file, format!("{HEADER} {UID}\n{payload}")).unwrap();
        fs::set_permissions(&file, fs::Permissions::from_mode(0o600)).unwrap();
    }

    #[test]
    fn a_missing_state_directory_is_no_template() {
        let dir = tempfile::tempdir().unwrap();
        let absent = dir.path().join("absent");
        assert!(load_at(&absent, UID, StorageMode::Plain).unwrap().is_none());
    }

    #[test]
    fn an_unprovisioned_store_is_no_template() {
        let dir = root();
        assert!(
            load_at(dir.path(), UID, StorageMode::Plain)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn a_public_state_directory_is_refused() {
        let dir = root();
        fs::set_permissions(dir.path(), fs::Permissions::from_mode(0o755)).unwrap();
        assert_eq!(
            load_at(dir.path(), UID, StorageMode::Plain).err(),
            Some("candidate-gallery"),
        );
    }

    #[test]
    fn a_valid_gallery_reports_its_lane_and_snapshot() {
        let dir = root();
        write_gallery(dir.path(), &gallery_json(true));
        let gallery = load_at(dir.path(), UID, StorageMode::Plain)
            .unwrap()
            .unwrap();
        assert!(gallery.evidence.ir && !gallery.evidence.rgb);
        let lanes = omafaze_candidate_scanner::lanes(gallery.snapshot.as_bytes()).unwrap();
        assert!(lanes.ir && !lanes.rgb);
    }

    #[test]
    fn a_corrupt_gallery_falls_back_to_the_password() {
        let dir = root();
        write_gallery(dir.path(), "not a gallery");
        assert_eq!(
            load_at(dir.path(), UID, StorageMode::Plain).err(),
            Some("candidate-gallery"),
        );
    }

    #[test]
    fn an_oversize_file_is_refused() {
        let dir = root();
        write_gallery(dir.path(), &"x".repeat(2 * 1024 * 1024));
        assert_eq!(
            load_at(dir.path(), UID, StorageMode::Plain).err(),
            Some("candidate-gallery"),
        );
    }
}
