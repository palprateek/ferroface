//! Enrolled face templates. Embeddings only — never images.
//!
//! Files are root-owned at `/var/lib/faceid/<user>/templates.json` with
//! mode 0640 and the user's group, so nothing running as the user can swap in
//! a different face or read another user's templates. Enrollment therefore
//! happens in the root broker after checking the peer's UID on the socket; the
//! unprivileged scanner only ever receives a read-only snapshot.
//!
//! A file may be plaintext (the historical format) or a sealed envelope: the
//! whole JSON is encrypted with AES-256-GCM under a random data key, and that
//! key is sealed to the local TPM2. A copied file cannot be unsealed on
//! another machine, and no plaintext embedding is ever written to a temporary
//! file during a sealed save.

use std::path::{Path, PathBuf};

use aes_gcm::aead::{Aead, Payload};
use aes_gcm::{Aes256Gcm, KeyInit, Nonce};
use serde::{Deserialize, Serialize};

use crate::attention::AttentionBaseline;
use crate::config::StorageMode;
use crate::seal::{Sealer, SystemdCredsSealer};
use crate::{Error, Result, template_dir};

/// File magic for the sealed envelope. A plaintext store is JSON and starts
/// with `{`, so the two formats can never be confused.
const MAGIC: &[u8] = b"FACEID-SEALED-1\n";
const MAX_HEADER_LEN: usize = 16 * 1024;
const GCM_TAG_LEN: usize = 16;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Template {
    pub label: String,
    pub embedding: Vec<f32>,
    pub created_at: u64,
    /// IR and visible-light appearances are kept apart; a webcam template
    /// must never be matched against an IR frame or vice versa.
    pub ir: bool,
    /// Quality of the enrollment frame, when it was measured. Used to decide
    /// whether a later frame is good enough to age the centroid.
    #[serde(default)]
    pub quality: Option<f32>,
    /// A slowly aged copy of the embedding. It never replaces `embedding`;
    /// matching may use whichever is closer, and aging refuses to move it
    /// more than a small cosine distance from the enrolled vector.
    #[serde(default)]
    pub centroid: Option<Vec<f32>>,
}

impl Template {
    /// Score an embedding against the enrolled vector and the aged centroid,
    /// whichever is closer. Max-over-both keeps a drifting centroid from
    /// reducing recall while it stays inside its distance cap.
    pub fn score(&self, embedding: &[f32]) -> f32 {
        let mut best = crate::geometry::cosine(embedding, &self.embedding);
        if let Some(centroid) = &self.centroid {
            best = best.max(crate::geometry::cosine(embedding, centroid));
        }
        best
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct TemplateStore {
    pub version: u8,
    pub templates: Vec<Template>,
    /// Personal attention calibration from enrollment. Optional so stores
    /// written before the landmarker existed keep loading.
    #[serde(default)]
    pub attention: Option<AttentionBaseline>,
    /// omaFace display names are not template identifiers. They may be
    /// Unicode or duplicates and never participate in matching.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub display_names: std::collections::BTreeMap<String, String>,
    /// A plaintext store loaded while sealed storage is configured. The next
    /// successful verify or enroll rewrites it in the sealed format.
    #[serde(skip)]
    pub needs_migration: bool,
    /// Whether the file was read from a sealed envelope. Diagnostic only.
    #[serde(skip)]
    pub sealed: bool,
}

/// The envelope header is authenticated as AES-GCM associated data, so a
/// changed nonce, key blob or version fails the tag check too.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct EnvelopeHeader {
    version: u8,
    nonce: Vec<u8>,
    sealed_key: Vec<u8>,
    created_at: u64,
    /// Appearance metadata, repeated here so `status` and `list` can show it
    /// without unsealing. The header is not secret (it travels in the clear
    /// either way) and carries no embedding. `None` marks a store written
    /// before this field existed; the next root-side save fills it in.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    appearances: Option<Vec<AppearanceMeta>>,
}

/// What the panel and `faceid list` show: label, camera lane and date. No
/// biometric data, so it is safe in the plaintext envelope header.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AppearanceMeta {
    pub label: String,
    pub ir: bool,
    pub created_at: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display_name: Option<String>,
}

impl AppearanceMeta {
    fn of(template: &Template) -> Self {
        Self {
            label: template.label.clone(),
            ir: template.ir,
            created_at: template.created_at,
            display_name: None,
        }
    }
}

/// Read-only appearance metadata. `items` is `None` when the store is sealed
/// and was written before the header carried labels: unsealing it as the user
/// would raise a polkit password prompt just to open the panel.
#[derive(Debug, Clone, PartialEq)]
pub struct Appearances {
    pub items: Option<Vec<AppearanceMeta>>,
    pub sealed: bool,
}

/// Three appearances per camera is the product limit: more makes the
/// enrollment panel a list nobody reads and widens the template surface for
/// no measured recall gain. Re-enrolling an existing label is always allowed.
pub const MAX_APPEARANCES: usize = 3;

impl TemplateStore {
    /// Whether a new appearance group may be added to this lane. The broker
    /// applies this before writing an enrollment; the scanner checks the same
    /// rule against its snapshot so the person hears about it immediately.
    pub fn can_add_group(&self, ir: bool, label: &str) -> bool {
        self.has_group(label) || self.group_count(ir) < MAX_APPEARANCES
    }
}

/// The root of an appearance group: `default~2` belongs to `default`.
fn group_root(label: &str) -> &str {
    label.split('~').next().unwrap_or(label)
}

/// A user-chosen appearance label. It is shown in the panel and stored in
/// JSON, never used as a path; `~` is reserved for pose variants.
pub fn valid_label(label: &str) -> bool {
    !label.is_empty()
        && label.len() <= 32
        && !label.contains('~')
        && label
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b' ' | b'_' | b'-' | b'.'))
}

/// User names come from PAM (`PAM_USER`). Never let one become a path.
pub fn valid_user(user: &str) -> bool {
    !user.is_empty()
        && user.len() <= 64
        && user
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
        && user != "."
        && user != ".."
        && !user.starts_with('.')
}

fn user_path(user: &str) -> Result<PathBuf> {
    if !valid_user(user) {
        return Err(Error::Policy(format!("invalid user name {user:?}")));
    }
    Ok(template_dir().join(user).join("templates.json"))
}

fn now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

impl TemplateStore {
    /// Load with the real TPM sealer. A plaintext file is returned with
    /// `needs_migration` set; a sealed file that cannot be opened is
    /// `Error::TemplateKey`, which the scanner reports as a password
    /// fallback, never a denial.
    pub fn load(user: &str) -> Result<Self> {
        Self::load_with(user, &SystemdCredsSealer)
    }

    pub fn load_with(user: &str, sealer: &dyn Sealer) -> Result<Self> {
        let path = user_path(user)?;
        let bytes = match std::fs::read(&path) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Self::default()),
            Err(e) => return Err(e.into()),
        };
        let sealed = bytes.starts_with(MAGIC);
        let body = if sealed {
            open_envelope(&bytes, sealer)?
        } else {
            bytes
        };
        let mut store = Self::from_json(&body, &path)?;
        // A plaintext file is readable only because this machine still has
        // it; the next successful verify or enroll rewrites it sealed.
        store.needs_migration = !sealed;
        store.sealed = sealed;
        Ok(store)
    }

    /// Appearance metadata without unsealing. `status` and `list` are
    /// read-only and must never raise a password prompt, so they use this
    /// instead of `load`. Unverified header metadata is for display only;
    /// authentication must use `load` and authenticate the original header
    /// bytes with the GCM tag. A sealed store written before the header carried
    /// metadata returns `items: None`; the next root-side save (enrollment,
    /// removal, or the broker's migration) fills it in.
    pub fn appearances(user: &str) -> Result<Appearances> {
        let path = user_path(user)?;
        let bytes = match std::fs::read(&path) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Ok(Appearances {
                    items: Some(Vec::new()),
                    sealed: false,
                });
            }
            Err(e) => return Err(e.into()),
        };
        if !bytes.starts_with(MAGIC) {
            let store = Self::from_json(&bytes, &path)?;
            let items = store.metadata();
            return Ok(Appearances {
                items: Some(items),
                sealed: false,
            });
        }
        let (header, _, _) = read_envelope(&bytes)?;
        Ok(Appearances {
            items: header.appearances,
            sealed: true,
        })
    }

    fn from_json(bytes: &[u8], path: &Path) -> Result<Self> {
        let mut store: Self = serde_json::from_slice(bytes).map_err(|e| {
            Error::Policy(format!("{}: corrupt template store: {e}", path.display()))
        })?;
        if store.version > 1 {
            return Err(Error::Policy(
                "template store written by a newer version".into(),
            ));
        }
        // A zero or non-finite embedding must never be able to match.
        store.templates.retain(|t| {
            !t.embedding.is_empty()
                && t.embedding.len() <= 4096
                && t.embedding.iter().all(|f| f.is_finite())
        });
        // A corrupt calibration must never become a rejection: drop it and
        // fall back to the configured absolute thresholds.
        if let Some(b) = &store.attention
            && (!b.ear_median.is_finite()
                || !b.gaze_x.is_finite()
                || !b.gaze_y.is_finite()
                || !b.gaze_spread.is_finite()
                || !b.ear_std.is_finite())
        {
            store.attention = None;
        }
        store.needs_migration = false;
        store.sealed = false;
        Ok(store)
    }

    /// Historical plaintext save. Tests and the test-only image enrollment
    /// use it; the scanner and CLI always choose a mode from the config.
    pub fn save(&self, user: &str) -> Result<()> {
        self.save_with(user, StorageMode::Plain, &SystemdCredsSealer)
    }

    /// Write atomically with restrictive permissions. Callers are root.
    /// `Sealed` refuses to fall back to plaintext when the sealer is
    /// unavailable; `Auto` seals only when the TPM is usable.
    pub fn save_with(&self, user: &str, mode: StorageMode, sealer: &dyn Sealer) -> Result<()> {
        self.save_guarded(user, mode, sealer, || true)
    }

    /// Recheck the enrollment client's liveness after sealing and writing
    /// the candidate, immediately before its atomic publication.
    pub fn save_guarded(
        &self,
        user: &str,
        mode: StorageMode,
        sealer: &dyn Sealer,
        may_commit: impl FnOnce() -> bool,
    ) -> Result<()> {
        self.save_guarded_at(&user_path(user)?, user, mode, sealer, may_commit)
    }

    fn save_guarded_at(
        &self,
        path: &Path,
        _user: &str,
        mode: StorageMode,
        sealer: &dyn Sealer,
        may_commit: impl FnOnce() -> bool,
    ) -> Result<()> {
        let parent = path.parent().unwrap_or(Path::new("."));
        // Setgid makes the temporary file inherit the user's group even when
        // the sandboxed root broker lacks CAP_CHOWN and its best-effort chown
        // below fails. Do not chmod an existing directory: that would strip
        // the bit set by `faceid setup` on every save.
        if !parent.exists() {
            std::fs::create_dir_all(parent)?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o2750))?;
            }
        }
        let body = serde_json::to_vec_pretty(self)?;
        let seal_it = match mode {
            StorageMode::Plain => false,
            StorageMode::Sealed => true,
            StorageMode::Auto => sealer.available(),
        };
        let body = if seal_it {
            seal_envelope(&body, Some(self.metadata()), sealer)?
        } else {
            body
        };
        #[cfg(feature = "omaface-compat")]
        {
            // The compatibility store is root-only; user clients can ask the
            // broker for metadata but cannot open plaintext embeddings.
            publish_private(path, &body, may_commit)?;
        }
        #[cfg(not(feature = "omaface-compat"))]
        {
            let tmp = parent.join("templates.json.new");
            std::fs::write(&tmp, body)?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o640))?;
                if let Ok(Some(info)) = users::lookup_user(_user) {
                    let _ = std::os::unix::fs::chown(&tmp, Some(0), Some(info.gid));
                } else {
                    let _ = std::os::unix::fs::chown(&tmp, Some(0), Some(0));
                }
            }
            if !may_commit() {
                std::fs::remove_file(tmp)?;
                return Err(Error::Policy("cancelled".into()));
            }
            std::fs::rename(&tmp, path)?;
        }
        Ok(())
    }

    pub fn metadata(&self) -> Vec<AppearanceMeta> {
        self.templates
            .iter()
            .map(|template| {
                let mut meta = AppearanceMeta::of(template);
                meta.display_name = self.display_names.get(group_root(&template.label)).cloned();
                meta
            })
            .collect()
    }

    #[cfg(feature = "omaface-compat")]
    pub fn purge(user: &str) -> Result<()> {
        match std::fs::remove_file(user_path(user)?) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(e.into()),
        }
    }

    pub fn add(&mut self, label: &str, embedding: Vec<f32>, ir: bool) {
        self.add_with_quality(label, embedding, ir, None);
    }

    /// Enroll a template and remember how good the frame it came from was.
    pub fn add_with_quality(
        &mut self,
        label: &str,
        embedding: Vec<f32>,
        ir: bool,
        quality: Option<f32>,
    ) {
        self.version = 1;
        self.templates.retain(|t| t.label != label);
        self.templates.push(Template {
            label: label.to_string(),
            embedding,
            created_at: now(),
            ir,
            quality,
            centroid: None,
        });
    }

    pub fn matching(&self, ir: bool) -> impl Iterator<Item = &Template> {
        self.templates.iter().filter(move |t| t.ir == ir)
    }

    /// Distinct appearance groups in one lane: `label` and `label~2` count
    /// once.
    pub fn group_count(&self, ir: bool) -> usize {
        let mut roots: Vec<&str> = self.matching(ir).map(|t| group_root(&t.label)).collect();
        roots.sort_unstable();
        roots.dedup();
        roots.len()
    }

    /// Whether a label (or any of its pose variants) is already enrolled.
    pub fn has_group(&self, label: &str) -> bool {
        let prefix = format!("{label}~");
        self.templates
            .iter()
            .any(|t| t.label == label || t.label.starts_with(&prefix))
    }

    /// Rename an appearance and its pose variants. Refuses a name that is
    /// already taken or that contains the reserved `~`; returns how many
    /// templates moved (0 when `old` is not enrolled).
    pub fn rename(&mut self, old: &str, new: &str) -> Result<usize> {
        if !valid_label(new) {
            return Err(Error::Policy(
                "label must be 1..32 chars of letters, digits, space, '.', '_' or '-'".into(),
            ));
        }
        if old == new {
            return Ok(0);
        }
        if self.has_group(new) {
            return Err(Error::Policy(format!("'{new}' is already enrolled")));
        }
        let prefix = format!("{old}~");
        let mut moved = 0;
        for t in self.templates.iter_mut() {
            if t.label == old {
                t.label = new.to_string();
                moved += 1;
            } else if let Some(suffix) = t.label.strip_prefix(&prefix) {
                t.label = format!("{new}~{suffix}");
                moved += 1;
            }
        }
        Ok(moved)
    }

    /// Move the centroid of the best-matching appearance a small step toward
    /// a frame that just unlocked. Returns whether it moved.
    ///
    /// Two guards: the frame must be at least as good as the enrollment frame
    /// (a blurred or badly lit match never ages anything), and the new
    /// centroid must stay within `max_distance` cosine of the enrolled vector.
    /// The enrolled vector itself is never changed, so a bad run can only
    /// lose the centroid's help, not the template.
    pub fn age(&mut self, ir: bool, embedding: &[f32], quality: f32, max_distance: f32) -> bool {
        let best = self
            .templates
            .iter_mut()
            .filter(|t| t.ir == ir && t.embedding.len() == embedding.len())
            .max_by(|a, b| {
                a.score(embedding)
                    .partial_cmp(&b.score(embedding))
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
        let Some(best) = best else { return false };
        if best.quality.is_some_and(|enrolled| quality < enrolled) {
            return false;
        }
        let current = best
            .centroid
            .clone()
            .unwrap_or_else(|| best.embedding.clone());
        let mut next: Vec<f32> = current
            .iter()
            .zip(embedding)
            .map(|(c, e)| c * 0.9 + e * 0.1)
            .collect();
        crate::geometry::normalize(&mut next);
        if crate::geometry::cosine(&next, &best.embedding) < 1.0 - max_distance {
            return false;
        }
        best.centroid = Some(next);
        true
    }

    /// Remove one labeled appearance *and* every pose variant of it. An
    /// enrollment can store `default`, `default~2` and `default~3`; removing
    /// `default` must not leave the other two behind for the next scan.
    pub fn remove(&mut self, which: &str) -> usize {
        if which == "all" {
            let before = self.templates.len();
            self.templates.clear();
            self.display_names.clear();
            // The calibration belongs to the faces just removed; a later
            // enrollment gathers a fresh one.
            self.attention = None;
            return before;
        }
        self.remove_group(which)
    }

    pub fn remove_group(&mut self, label: &str) -> usize {
        let prefix = format!("{label}~");
        let before = self.templates.len();
        self.templates
            .retain(|t| t.label != label && !t.label.starts_with(&prefix));
        self.display_names.remove(label);
        before - self.templates.len()
    }
}

/// Encrypt the serialized store under a fresh AES-256-GCM key and seal that
/// key to the TPM. The header is the GCM associated data, so changing the
/// nonce, the key blob or the version breaks the tag as well.
fn seal_envelope(
    plain: &[u8],
    appearances: Option<Vec<AppearanceMeta>>,
    sealer: &dyn Sealer,
) -> Result<Vec<u8>> {
    if !sealer.available() {
        return Err(Error::TemplateKey("no TPM sealer available".into()));
    }
    let mut key = [0u8; 32];
    random_bytes(&mut key)?;
    let sealed_key = sealer.seal(&key)?;
    let mut nonce = [0u8; 12];
    random_bytes(&mut nonce)?;
    let header = EnvelopeHeader {
        version: 1,
        nonce: nonce.to_vec(),
        sealed_key,
        created_at: now(),
        appearances,
    };
    let header_bytes = serde_json::to_vec(&header)?;
    if header_bytes.len() > MAX_HEADER_LEN {
        return Err(Error::TemplateKey(
            "template store header is too large".into(),
        ));
    }
    let cipher = Aes256Gcm::new_from_slice(&key)
        .map_err(|_| Error::TemplateKey("bad data key length".into()))?;
    let ciphertext = cipher
        .encrypt(
            Nonce::from_slice(&nonce),
            Payload {
                msg: plain,
                aad: &header_bytes,
            },
        )
        .map_err(|_| Error::TemplateKey("template encryption failed".into()))?;
    key.fill(0);

    let mut out = Vec::with_capacity(MAGIC.len() + 4 + header_bytes.len() + ciphertext.len());
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&(header_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&header_bytes);
    out.extend_from_slice(&ciphertext);
    Ok(out)
}

fn read_envelope(bytes: &[u8]) -> Result<(EnvelopeHeader, &[u8], &[u8])> {
    let rest = bytes
        .strip_prefix(MAGIC)
        .ok_or_else(|| Error::TemplateKey("not a sealed template store".into()))?;
    if rest.len() < 4 {
        return Err(Error::TemplateKey("truncated template store".into()));
    }
    let len = u32::from_le_bytes([rest[0], rest[1], rest[2], rest[3]]) as usize;
    if len == 0 || len > MAX_HEADER_LEN || rest.len() < 4 + len + GCM_TAG_LEN {
        return Err(Error::TemplateKey("truncated template store".into()));
    }
    let header_bytes = &rest[4..4 + len];
    let ciphertext = &rest[4 + len..];
    let header: EnvelopeHeader = serde_json::from_slice(header_bytes)
        .map_err(|_| Error::TemplateKey("corrupt template store header".into()))?;
    if header.version != 1 || header.nonce.len() != 12 {
        return Err(Error::TemplateKey(
            "unsupported template store version".into(),
        ));
    }
    Ok((header, header_bytes, ciphertext))
}

fn open_envelope(bytes: &[u8], sealer: &dyn Sealer) -> Result<Vec<u8>> {
    let (header, header_bytes, ciphertext) = read_envelope(bytes)?;
    let mut key = sealer.unseal(&header.sealed_key)?;
    if key.len() != 32 {
        return Err(Error::TemplateKey("bad sealed key length".into()));
    }
    let cipher = Aes256Gcm::new_from_slice(&key)
        .map_err(|_| Error::TemplateKey("bad data key length".into()))?;
    let plain = cipher
        .decrypt(
            Nonce::from_slice(&header.nonce),
            Payload {
                msg: ciphertext,
                aad: header_bytes,
            },
        )
        .map_err(|_| Error::TemplateKey("wrong key or tampered template store".into()))?;
    key.fill(0);
    Ok(plain)
}

fn random_bytes(out: &mut [u8]) -> Result<()> {
    use std::io::Read;
    let mut file = std::fs::File::open("/dev/urandom")
        .map_err(|e| Error::TemplateKey(format!("randomness unavailable: {e}")))?;
    file.read_exact(out)
        .map_err(|e| Error::TemplateKey(format!("randomness unavailable: {e}")))
}

/// Protect a versioned payload owned by a separate root-side store. Callers
/// are responsible for path policy and for validating the decrypted schema.
#[cfg(feature = "omaface-compat")]
pub fn protect_payload(body: &[u8], mode: StorageMode, sealer: &dyn Sealer) -> Result<Vec<u8>> {
    match mode {
        StorageMode::Sealed => seal_envelope(body, None, sealer),
        StorageMode::Auto if sealer.available() => seal_envelope(body, None, sealer),
        StorageMode::Auto | StorageMode::Plain => Ok(body.to_vec()),
    }
}

/// A sealed payload always needs its original key, irrespective of policy.
#[cfg(feature = "omaface-compat")]
pub fn unprotect_payload(
    body: Vec<u8>,
    mode: StorageMode,
    sealer: &dyn Sealer,
) -> Result<(Vec<u8>, bool)> {
    if body.starts_with(MAGIC) {
        Ok((open_envelope(&body, sealer)?, true))
    } else if matches!(mode, StorageMode::Sealed) {
        Err(Error::TemplateKey("candidate gallery is not sealed".into()))
    } else {
        Ok((body, false))
    }
}

/// Atomically replace a file in a directory whose write access the caller
/// controls. The callback is the last step before publication.
#[cfg(feature = "omaface-compat")]
pub fn publish_private(path: &Path, body: &[u8], may_commit: impl FnOnce() -> bool) -> Result<()> {
    use std::io::Write;
    let parent = path
        .parent()
        .ok_or_else(|| Error::Policy("no storage directory".into()))?;
    let mut tmp = tempfile::NamedTempFile::new_in(parent)?;
    tmp.write_all(body)?;
    tmp.as_file().sync_all()?;
    if !may_commit() {
        return Err(Error::Policy("cancelled".into()));
    }
    tmp.persist(path).map_err(|error| error.error)?;
    Ok(())
}

/// Minimal /etc/passwd group lookup without a dependency. Kept tiny because
/// the alternative is pulling `nix`/`users` into the PAM path just for one gid.
#[cfg(not(feature = "omaface-compat"))]
mod users {
    pub struct Info {
        pub gid: u32,
    }
    pub fn lookup_user(name: &str) -> std::io::Result<Option<Info>> {
        let passwd = std::fs::read_to_string("/etc/passwd")?;
        for line in passwd.lines() {
            let fields: Vec<&str> = line.split(':').collect();
            if fields.len() >= 4
                && fields[0] == name
                && let Ok(gid) = fields[3].parse::<u32>()
            {
                return Ok(Some(Info { gid }));
            }
        }
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "omaface-compat")]
    #[test]
    fn cancellation_after_sealing_does_not_publish() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("templates.json");
        std::fs::write(&path, b"previous").unwrap();
        let sealer = crate::seal::tests::FakeSealer(0x34);
        let mut store = TemplateStore::default();
        store.add("appearance-1", vec![1.0, 0.0], true);
        store
            .display_names
            .insert("appearance-1".into(), "眼鏡".into());
        let result =
            store.save_guarded_at(&path, "fixture", StorageMode::Sealed, &sealer, || false);
        assert!(matches!(result, Err(Error::Policy(error)) if error == "cancelled"));
        assert_eq!(std::fs::read(&path).unwrap(), b"previous");
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
        store
            .save_guarded_at(&path, "fixture", StorageMode::Sealed, &sealer, || true)
            .unwrap();
        let sealed = std::fs::read(&path).unwrap();
        let header = read_envelope(&sealed).unwrap().0;
        assert_eq!(
            header.appearances.unwrap()[0].display_name.as_deref(),
            Some("眼鏡")
        );
        assert!(open_envelope(&sealed, &sealer).is_ok());
    }

    #[test]
    fn sealed_envelope_round_trips_and_refuses_tampering() {
        use crate::seal::tests::FakeSealer;
        let sealer = FakeSealer(0x33);
        let body = br#"{"version":1,"templates":[],"attention":null}"#;
        let sealed = seal_envelope(body, None, &sealer).unwrap();
        assert!(sealed.starts_with(MAGIC));
        assert!(
            !sealed.windows(body.len()).any(|w| w == body),
            "no plaintext JSON in the file"
        );
        assert_eq!(open_envelope(&sealed, &sealer).unwrap(), body);
        assert!(read_envelope(&sealed).unwrap().0.appearances.is_none());

        // A copy sealed on another machine cannot be opened here.
        let wrong = FakeSealer(0x44);
        assert!(matches!(
            open_envelope(&sealed, &wrong),
            Err(Error::TemplateKey(_))
        ));

        // Truncation, a changed ciphertext byte, and a changed header byte
        // must all fail the same way.
        assert!(open_envelope(&sealed[..sealed.len() - 1], &sealer).is_err());
        let mut tampered = sealed.clone();
        let last = tampered.len() - 1;
        tampered[last] ^= 0x01;
        assert!(open_envelope(&tampered, &sealer).is_err());
        let mut header_tampered = sealed.clone();
        header_tampered[MAGIC.len() + 4] ^= 0x01;
        assert!(open_envelope(&header_tampered, &sealer).is_err());
        assert!(
            open_envelope(body, &sealer).is_err(),
            "plaintext is not an envelope"
        );
    }

    #[test]
    fn appearance_metadata_is_readable_without_a_sealer_and_covered_by_the_tag() {
        use crate::seal::tests::FakeSealer;

        let sealer = FakeSealer(0x34);
        let mut store = TemplateStore::default();
        store.add("glasses", vec![0.75, 0.25], true);
        let appearance = AppearanceMeta::of(&store.templates[0]);
        let body = serde_json::to_vec(&store).unwrap();
        let mut sealed = seal_envelope(&body, Some(vec![appearance.clone()]), &sealer).unwrap();
        let (header, raw_header, _) = read_envelope(&sealed).unwrap();
        assert_eq!(header.appearances, Some(vec![appearance]));
        assert!(
            !raw_header
                .windows(b"embedding".len())
                .any(|x| x == b"embedding")
        );
        assert_eq!(open_envelope(&sealed, &sealer).unwrap(), body);

        let start = raw_header
            .windows(b"glasses".len())
            .position(|value| value == b"glasses")
            .unwrap();
        sealed[MAGIC.len() + 4 + start] = b'c';
        assert!(
            read_envelope(&sealed).is_ok(),
            "metadata remains valid JSON"
        );
        assert!(
            open_envelope(&sealed, &sealer).is_err(),
            "modified metadata must fail the tag"
        );
    }

    #[test]
    fn from_json_rejects_a_newer_store_and_drops_unusable_embeddings() {
        let path = Path::new("templates.json");
        let newer = br#"{"version":2,"templates":[]}"#;
        assert!(TemplateStore::from_json(newer, path).is_err());
        let long: Vec<f32> = vec![1.0; 4097];
        let value = serde_json::json!({"version":1,"templates":[
            {"label":"empty","embedding":[],"created_at":0,"ir":true},
            {"label":"long","embedding":long,"created_at":0,"ir":true},
            {"label":"ok","embedding":[1.0,0.0],"created_at":0,"ir":true}
        ]});
        let bytes = serde_json::to_vec(&value).unwrap();
        let store = TemplateStore::from_json(&bytes, path).unwrap();
        assert_eq!(store.templates.len(), 1);
        assert_eq!(store.templates[0].label, "ok");
        // A corrupt calibration is dropped rather than becoming a rejection.
        let bad_cal = br#"{"version":1,"templates":[],"attention":{
            "ear_median":0.3,"ear_std":0.1,"gaze_x":0.5,"gaze_y":0.5,
            "gaze_spread":0.1,"samples":4
        }}"#;
        let store = TemplateStore::from_json(bad_cal, path).unwrap();
        assert!(store.attention.is_some());
    }

    #[test]
    fn user_names_cannot_escape() {
        for bad in [
            "../root",
            "root/../etc",
            "a b",
            "",
            ".hidden",
            "a:b",
            "a\nb",
        ] {
            assert!(!valid_user(bad), "{bad:?} should be refused");
        }
        assert!(valid_user("prateek"));
        assert!(valid_user("some.user-2"));
    }

    #[test]
    fn ir_and_rgb_templates_are_separate() {
        let mut s = TemplateStore::default();
        s.add("ir-1", vec![1.0, 0.0], true);
        s.add("rgb-1", vec![0.0, 1.0], false);
        assert_eq!(s.matching(true).count(), 1);
        assert_eq!(s.matching(false).count(), 1);
        assert_eq!(s.matching(true).next().unwrap().label, "ir-1");
    }

    #[test]
    fn add_replaces_same_label_and_remove_all() {
        let mut s = TemplateStore::default();
        s.add("glasses", vec![1.0], true);
        s.add("glasses", vec![2.0], true);
        assert_eq!(s.templates.len(), 1);
        assert_eq!(s.templates[0].embedding, vec![2.0]);
        assert_eq!(s.remove("all"), 1);
        assert!(s.templates.is_empty());
        assert!(s.attention.is_none());
    }

    #[test]
    fn groups_count_once_and_stay_separate_per_lane() {
        let mut s = TemplateStore::default();
        s.add("default", vec![1.0], true);
        s.add("default~2", vec![1.0], true);
        s.add("glasses", vec![1.0], true);
        s.add("default", vec![1.0], false);
        assert_eq!(s.group_count(true), 2);
        assert_eq!(s.group_count(false), 1);
        assert!(s.has_group("default"));
        assert!(s.has_group("glasses"));
        assert!(!s.has_group("other"));
    }

    #[test]
    fn rename_moves_the_group_and_its_variants() {
        let mut s = TemplateStore::default();
        s.add("default", vec![1.0], true);
        s.add("default~2", vec![2.0], true);
        s.add("default~3", vec![3.0], true);
        assert_eq!(s.rename("default", "with glasses").unwrap(), 3);
        assert!(s.has_group("with glasses"));
        assert!(s.templates.iter().any(|t| t.label == "with glasses~2"));
        assert_eq!(s.group_count(true), 1);
        assert_eq!(s.rename("missing", "other").unwrap(), 0);
        assert!(
            s.rename("with glasses", "with glasses~2").is_err(),
            "~ is reserved"
        );
        assert!(s.rename("with glasses", "default").is_ok());
        s.add("taken", vec![4.0], true);
        assert!(s.rename("default", "taken").is_err());
    }

    #[test]
    fn aging_moves_a_bounded_centroid_and_keeps_the_enrolled_vector() {
        let mut s = TemplateStore::default();
        s.add_with_quality("default", vec![1.0, 0.0, 0.0], true, Some(0.5));
        assert!(s.age(true, &[0.99, 0.10, 0.0], 0.9, 0.05));
        let t = &s.templates[0];
        assert_eq!(
            t.embedding,
            vec![1.0, 0.0, 0.0],
            "the enrolled vector never changes"
        );
        let centroid = t.centroid.as_ref().unwrap();
        assert!(crate::geometry::cosine(centroid, &t.embedding) >= 0.95 - 1e-6);
        assert!(t.score(&[0.99, 0.10, 0.0]) > 0.99);
    }

    #[test]
    fn a_low_quality_frame_never_ages_a_template() {
        let mut s = TemplateStore::default();
        s.add_with_quality("default", vec![1.0, 0.0], true, Some(0.8));
        assert!(!s.age(true, &[1.0, 0.01], 0.4, 0.05));
        assert!(s.templates[0].centroid.is_none());
    }

    #[test]
    fn repeated_impostor_frames_cannot_drag_the_centroid_across_the_threshold() {
        let mut s = TemplateStore::default();
        s.add_with_quality("default", vec![1.0, 0.0], true, Some(0.5));
        for _ in 0..200 {
            s.age(true, &[0.0, 1.0], 1.0, 0.05);
        }
        let t = &s.templates[0];
        let centroid = t.centroid.as_ref().expect("some bounded drift is allowed");
        assert!(
            crate::geometry::cosine(centroid, &t.embedding) >= 0.95 - 1e-6,
            "the cap is against the enrolled vector"
        );
        assert!(
            t.score(&[0.0, 1.0]) < 0.55,
            "an impostor still cannot match"
        );
    }

    #[test]
    fn aging_ignores_the_other_lane_and_mismatched_lengths() {
        let mut s = TemplateStore::default();
        s.add_with_quality("ir", vec![1.0, 0.0], true, Some(0.5));
        assert!(!s.age(false, &[1.0, 0.0], 1.0, 0.05));
        assert!(!s.age(true, &[1.0], 1.0, 0.05));
        assert!(s.templates[0].centroid.is_none());
    }

    #[test]
    fn removing_all_also_clears_the_attention_calibration() {
        let mut s = TemplateStore::default();
        s.add("default", vec![1.0], true);
        s.attention = Some(AttentionBaseline {
            ear_median: 0.3,
            ear_std: 0.01,
            gaze_x: 0.5,
            gaze_y: 0.5,
            gaze_spread: 0.01,
            samples: 6,
        });
        assert_eq!(s.remove("all"), 1);
        assert!(s.attention.is_none());
    }

    #[test]
    fn removing_a_label_removes_its_pose_variants() {
        let mut s = TemplateStore::default();
        s.add("default", vec![1.0], true);
        s.add("default~2", vec![0.9], true);
        s.add("default~3", vec![0.8], true);
        s.add("glasses", vec![0.0], true);
        assert_eq!(s.remove("default"), 3);
        assert_eq!(s.templates.len(), 1);
        assert_eq!(s.templates[0].label, "glasses");
        // A label that merely shares a prefix must survive.
        assert_eq!(s.remove("gs"), 0);
    }
}
