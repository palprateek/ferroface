//! Per-sensor capability profiles.
//!
//! Thresholds, dark-frame levels and metering are properties of the sensor,
//! not of the user. A profile records what a camera actually did when it was
//! calibrated: pixel format, IR/RGB, Y16 depth, the dark and lit means, the
//! scaled minimum face width, whether it has UVC ROI controls, and whether it
//! exposes an emitter control.
//!
//! Only non-security parameters are ever taken from a profile. Cosine
//! thresholds, step-up policy and the lockout stay in `/etc/faceid/config`
//! and are never tuned from a camera: a profile is evidence about hardware,
//! never about a person.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::camera::CameraInfo;
use crate::{Error, Result};

/// Bumped only when an old profile would be *misread*, not when a field is
/// added with a default.
pub const VERSION: u32 = 1;

const BY_ID: &str = "/dev/v4l/by-id";
const MAX_DIMENSION: u32 = 16384;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Profile {
    pub version: u32,
    /// Stable key derived from the by-id name, serial and device name.
    pub key: String,
    /// The by-id path this was calibrated on, for the human reading it.
    pub path: String,
    pub name: String,
    pub serial: String,
    pub is_ir: bool,
    /// Debug name of the negotiated pixel format.
    pub format: String,
    pub width: u32,
    pub height: u32,
    /// Significant bits of a Y16 stream, 0 for other formats.
    pub y16_bits: u8,
    /// Mean of the unlit frames seen during calibration, 0 if none.
    pub dark_mean: f32,
    /// Rolling lit level at the end of calibration.
    pub lit_mean: f32,
    /// `min_face_width` scaled to this sensor's width.
    pub min_face_width: f32,
    pub roi_metering: bool,
    /// Recognised emitter control, if the camera exposes one.
    pub emitter: Option<String>,
    /// Unix seconds; a date library for one field is not worth a dependency.
    pub calibrated: u64,
}

impl Profile {
    pub fn from_json(bytes: &[u8], path: &Path) -> Result<Self> {
        let profile: Self = serde_json::from_slice(bytes).map_err(|e| {
            Error::Config(format!("{}: corrupt camera profile: {e}", path.display()))
        })?;
        profile.validate(path)?;
        Ok(profile)
    }

    pub fn read(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path)?;
        Self::from_json(&bytes, path)
    }

    /// Write atomically next to `path`. The profile is hardware evidence, not
    /// a secret, so it is world-readable: `faceid doctor` and
    /// `faceid cameras --json` run as the user.
    pub fn save_to(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent()
            && !parent.exists()
        {
            std::fs::create_dir_all(parent)?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o755))?;
            }
        }
        let tmp = path.with_extension("json.new");
        std::fs::write(&tmp, serde_json::to_vec_pretty(self)?)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o644))?;
        }
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    pub fn save(&self) -> Result<PathBuf> {
        let path = profile_path(&self.key);
        self.save_to(&path)?;
        Ok(path)
    }

    /// The profile for this camera, if one was calibrated. A missing, corrupt
    /// or mismatched file is `None` with a note on stderr: the scanner falls
    /// back to its defaults, never to a failure.
    pub fn load_for(info: &CameraInfo) -> Option<Profile> {
        let key = camera_key(info).ok()?;
        load_from(&profile_path(&key), &key)
    }

    fn validate(&self, path: &Path) -> Result<()> {
        let bad = |what: &str| Err(Error::Config(format!("{}: {what}", path.display())));
        if self.version != VERSION {
            return bad("camera profile was written by a newer version");
        }
        if self.key.is_empty() {
            return bad("camera profile has no key");
        }
        if self.width == 0
            || self.height == 0
            || self.width > MAX_DIMENSION
            || self.height > MAX_DIMENSION
        {
            return bad("camera profile has an impossible frame size");
        }
        if !self.lit_mean.is_finite() || !(0.0..=255.0).contains(&self.lit_mean) {
            return bad("camera profile has an impossible lit level");
        }
        if !self.dark_mean.is_finite() || !(0.0..=255.0).contains(&self.dark_mean) {
            return bad("camera profile has an impossible dark level");
        }
        if !self.min_face_width.is_finite()
            || !(1.0..=MAX_DIMENSION as f32).contains(&self.min_face_width)
        {
            return bad("camera profile has an impossible face width");
        }
        if !matches!(self.y16_bits, 0 | 10 | 12 | 16) {
            return bad("camera profile has an unknown Y16 depth");
        }
        Ok(())
    }
}

fn load_from(path: &Path, key: &str) -> Option<Profile> {
    match Profile::read(path) {
        Ok(p) if p.key == key => Some(p),
        Ok(_) => {
            eprintln!(
                "faceid: ignoring {}: keyed to another camera",
                path.display()
            );
            None
        }
        Err(Error::Io(e)) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => {
            eprintln!("faceid: ignoring camera profile: {e}");
            None
        }
    }
}

pub fn profile_path(key: &str) -> PathBuf {
    crate::state_dir()
        .join("cameras")
        .join(format!("{key}.json"))
}

/// A stable identity for a camera. Keying on `/dev/videoN` is refused: the
/// number is renumbered across reboots and a profile would silently follow a
/// different sensor.
pub fn camera_key(info: &CameraInfo) -> Result<String> {
    let name = info.path.file_name().and_then(|n| n.to_str()).unwrap_or("");
    if !info.path.starts_with(BY_ID) || name.is_empty() {
        return Err(Error::Config(format!(
            "{}: no stable /dev/v4l/by-id name; refusing to key a profile on a renumbered node",
            info.path.display()
        )));
    }
    let mut hasher = Sha256::new();
    for part in [name, &info.serial, &info.name] {
        hasher.update(part.as_bytes());
        hasher.update([0u8]);
    }
    Ok(hasher.finalize()[..8]
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}

/// `min_face_width` is defined at 640 px wide. A 1280-wide sensor would
/// otherwise demand a face twice as wide in pixels and never accept the same
/// distance that works on a 640-wide one. The floor keeps a low-resolution
/// camera from accepting a thumbnail.
pub fn min_face_width(base: u32, frame_width: u32) -> f32 {
    (base as f32 * frame_width as f32 / 640.0).max(30.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("faceid-caps-{}-{name}", std::process::id()))
    }

    fn profile(key: &str) -> Profile {
        Profile {
            version: VERSION,
            key: key.into(),
            path: "/dev/v4l/by-id/usb-Test_Camera-video-index0".into(),
            name: "Test Camera".into(),
            serial: "0001".into(),
            is_ir: true,
            format: "Grey8".into(),
            width: 640,
            height: 480,
            y16_bits: 0,
            dark_mean: 4.0,
            lit_mean: 101.5,
            min_face_width: 70.0,
            roi_metering: true,
            emitter: Some("IR Emitter".into()),
            calibrated: 1_760_000_000,
        }
    }

    #[test]
    fn a_profile_round_trips_through_a_file() {
        let path = temp("round-trip").with_extension("json");
        let p = profile("0123456789abcdef");
        p.save_to(&path).unwrap();
        assert_eq!(Profile::read(&path).unwrap(), p);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn corrupt_or_impossible_profiles_are_rejected() {
        let path = Path::new("/var/lib/faceid/cameras/x.json");
        assert!(Profile::from_json(b"{ not json", path).is_err());

        let mut newer = profile("k");
        newer.version = VERSION + 1;
        assert!(Profile::from_json(&serde_json::to_vec(&newer).unwrap(), path).is_err());

        let mut huge = profile("k");
        huge.width = 0;
        assert!(Profile::from_json(&serde_json::to_vec(&huge).unwrap(), path).is_err());

        let mut nan = profile("k");
        nan.lit_mean = f32::NAN;
        assert!(Profile::from_json(&serde_json::to_vec(&nan).unwrap(), path).is_err());

        let mut bits = profile("k");
        bits.y16_bits = 9;
        assert!(Profile::from_json(&serde_json::to_vec(&bits).unwrap(), path).is_err());
    }

    #[test]
    fn a_profile_keyed_to_another_camera_is_not_used() {
        let path = temp("mismatch").with_extension("json");
        profile("camera-a").save_to(&path).unwrap();
        assert!(load_from(&path, "camera-a").is_some());
        assert!(load_from(&path, "camera-b").is_none());
        let _ = std::fs::remove_file(&path);
        // A missing file is simply "not calibrated yet".
        assert!(load_from(Path::new("/nonexistent/faceid/profile.json"), "k").is_none());
    }

    #[test]
    fn the_key_comes_from_the_by_id_name_and_never_from_video_n() {
        let info = |path: &str, serial: &str| CameraInfo {
            path: PathBuf::from(path),
            name: "Integrated IR Camera".into(),
            serial: serial.into(),
            is_ir: true,
            formats: vec![],
            preferred: crate::frame::PixelFormat::Grey8,
        };
        let a = camera_key(&info("/dev/v4l/by-id/usb-A-video-index0", "A")).unwrap();
        let b = camera_key(&info("/dev/v4l/by-id/usb-B-video-index0", "B")).unwrap();
        assert_ne!(a, b);
        assert_eq!(a.len(), 16);
        assert!(camera_key(&info("/dev/video2", "")).is_err());
    }

    #[test]
    fn a_profile_carries_no_security_threshold() {
        // The whole point of the split: calibrating a camera can never move a
        // cosine threshold or the lockout. If this fails, something leaked
        // into the profile struct.
        let json = serde_json::to_value(profile("k")).unwrap();
        for forbidden in [
            "threshold",
            "threshold_rgb",
            "threshold_sudo",
            "threshold_polkit",
            "max_failures",
            "lockout",
            "max_match_age",
        ] {
            assert!(
                json.get(forbidden).is_none(),
                "{forbidden} must stay in /etc/faceid/config"
            );
        }
    }

    #[test]
    fn min_face_width_is_scaled_from_the_640_px_reference() {
        assert!((min_face_width(70, 640) - 70.0).abs() < 0.01);
        assert!((min_face_width(70, 1280) - 140.0).abs() < 0.01);
        assert!((min_face_width(70, 320) - 35.0).abs() < 0.01);
        assert!((min_face_width(40, 320) - 30.0).abs() < 0.01);
        assert!((min_face_width(70, 0) - 30.0).abs() < 0.01);
    }
}
