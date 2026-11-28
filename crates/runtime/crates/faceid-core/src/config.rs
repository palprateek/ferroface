//! `/etc/faceid/config` — a deliberately boring `key=value` file.
//!
//! No TOML/YAML parser in the privileged path: fewer dependencies, and the
//! setup/teardown shell scripts can edit the same file with sed. Unknown keys
//! are preserved on write so an older CLI never destroys a newer setting.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::{Error, Result, finite};

#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    pub lock: bool,
    pub login: bool,
    pub sudo: bool,
    pub polkit: bool,
    pub timeout_choose_s: u32,
    /// Ask before a polkit prompt opens the camera. The lock screen and sudo
    /// have their own prompts; this is the dialog-level consent switch.
    pub confirm: bool,
    pub attention: bool,
    /// Reject a frame whose mesh is missing, low-confidence or non-finite
    /// instead of degrading to the head-pose gate. Requires `attention=on`.
    /// The default is advisory: a false reject is worse than pose-only.
    pub attention_strict: bool,
    /// Minimum eye aspect ratio (open-eyes floor) when no personal baseline
    /// exists. Enrollment calibrates a per-user floor when it can.
    pub attention_ear: f32,
    /// Maximum iris distance from the calibrated resting gaze.
    pub attention_gaze: f32,
    /// Cosine similarity required on an IR camera.
    pub threshold: f32,
    /// Stricter threshold when using a visible-light webcam.
    pub threshold_rgb: f32,
    /// Stricter threshold for a privileged `sudo` match. Never lower than
    /// `threshold`; a score between the two opens the lock screen but asks
    /// for the password on sudo.
    pub threshold_sudo: f32,
    /// Stricter threshold for a privileged polkit match.
    pub threshold_polkit: f32,
    /// When on, a face may open the lock screen but never approves a polkit
    /// action on its own: every polkit prompt falls back to the password.
    pub polkit_step_up: bool,
    /// A match older than this many seconds cannot approve a privileged
    /// action, even if it is still in the same scan.
    pub max_match_age_s: u32,
    /// Consecutive matching frames required. RGB needs more of them.
    pub match_frames: u32,
    pub match_frames_rgb: u32,
    /// Frames read before a scan starts to decide whether the shutter is
    /// closed. 5 is the default; 0 disables the preflight (the mid-scan dark
    /// timer still applies). This identifies a shutter, not a face.
    pub preflight_frames: u32,
    /// How many of the best frames of a scan are fused into the final score.
    /// 1 keeps the old single-frame behaviour.
    pub fusion_frames: u32,
    /// Move a bounded per-appearance centroid toward successful frames.
    /// Off until the benchmark proves it cannot lower the impostor scores.
    pub template_aging: bool,
    pub min_face_width: u32,
    pub timeout_lock_s: u32,
    pub timeout_login_s: u32,
    pub timeout_sudo_s: u32,
    pub timeout_polkit_s: u32,
    pub rgb_fallback: bool,
    /// Learned RGB anti-spoofing (Silent-Face MiniFASNet). On by default: a
    /// webcam has no depth and only passive liveness, so the RGB lane fails
    /// closed to the password when the two models are missing or unverified.
    /// IR cameras never consult this switch.
    pub rgb_pad: bool,
    /// Minimum real-class probability for a frame to count as live.
    pub rgb_pad_threshold: f32,
    pub head_turns: bool,
    /// `auto` or an explicit `/dev/v4l/by-id/...` stable path.
    pub device: String,
    /// `auto` (never write), `on` (enable a recognised IR emitter control
    /// before scanning) or `off`.
    pub emitter: String,
    /// Follow the face with the UVC metering region when the camera
    /// advertises the standard ROI controls. Off is an escape hatch for a
    /// device with a broken implementation; absent controls are ignored.
    pub roi_metering: bool,
    pub max_failures: u32,
    pub lockout_s: u64,
    /// Require an active, non-remote logind session on a real seat before a
    /// face scan. Off is an escape hatch for unusual seats, never the default.
    pub require_session: bool,
    /// How enrolled templates are stored at rest. `auto` seals when the TPM
    /// is usable and keeps the historical plaintext format otherwise;
    /// `sealed` fails closed when the key cannot be unsealed; `plain` is the
    /// explicit, weaker opt-out.
    pub template_storage: StorageMode,
    pub extra: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StorageMode {
    Auto,
    Sealed,
    Plain,
}

impl StorageMode {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim() {
            "auto" => Ok(Self::Auto),
            "sealed" => Ok(Self::Sealed),
            "plain" => Ok(Self::Plain),
            other => Err(Error::Config(format!(
                "template_storage: expected auto, sealed or plain, got {other:?}"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Sealed => "sealed",
            Self::Plain => "plain",
        }
    }
}

impl Default for Config {
    fn default() -> Self {
        Self {
            lock: true,
            login: false,
            sudo: true,
            polkit: true,
            timeout_choose_s: 30,
            confirm: true,
            attention: true,
            attention_strict: false,
            attention_ear: 0.17,
            attention_gaze: 0.22,
            threshold: 0.55,
            threshold_rgb: 0.60,
            threshold_sudo: 0.62,
            threshold_polkit: 0.66,
            polkit_step_up: false,
            max_match_age_s: 15,
            match_frames: 2,
            match_frames_rgb: 8,
            preflight_frames: crate::dark::PREFLIGHT_FRAMES,
            fusion_frames: 3,
            template_aging: false,
            min_face_width: 70,
            timeout_lock_s: 6,
            timeout_login_s: 6,
            timeout_sudo_s: 4,
            timeout_polkit_s: 5,
            rgb_fallback: true,
            rgb_pad: true,
            rgb_pad_threshold: 0.85,
            head_turns: false,
            device: "auto".into(),
            emitter: "auto".into(),
            roi_metering: true,
            max_failures: 5,
            lockout_s: 300,
            require_session: true,
            template_storage: StorageMode::Auto,
            extra: BTreeMap::new(),
        }
    }
}

fn onoff(raw: &str, key: &str) -> Result<bool> {
    match raw.trim() {
        "on" | "true" | "1" | "yes" => Ok(true),
        "off" | "false" | "0" | "no" => Ok(false),
        other => Err(Error::Config(format!(
            "{key}: expected on/off, got {other:?}"
        ))),
    }
}

fn number<T: std::str::FromStr>(raw: &str, key: &str) -> Result<T> {
    raw.trim()
        .parse::<T>()
        .map_err(|_| Error::Config(format!("{key}: invalid number {raw:?}")))
}

impl Config {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let text = match std::fs::read_to_string(path.as_ref()) {
            Ok(t) => t,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
            Err(e) => return Err(e.into()),
        };
        Self::parse_impl(&text, cfg!(feature = "omafaze-compat"))
    }

    pub fn parse(text: &str) -> Result<Self> {
        Self::parse_impl(text, false)
    }

    fn parse_impl(text: &str, omafaze: bool) -> Result<Self> {
        let mut cfg = Self::default();
        for (lineno, line) in text.lines().enumerate() {
            let line = if omafaze {
                line.split('#').next().unwrap_or_default()
            } else {
                line
            };
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let Some((key, raw)) = line.split_once('=') else {
                return Err(Error::Config(format!("line {}: missing '='", lineno + 1)));
            };
            let key = key.trim();
            let raw = raw.trim();
            match key {
                "lock" => cfg.lock = onoff(raw, key)?,
                "login" => cfg.login = onoff(raw, key)?,
                "sudo" => cfg.sudo = onoff(raw, key)?,
                "polkit" => cfg.polkit = onoff(raw, key)?,
                "timeout_choose" => cfg.timeout_choose_s = number(raw, key)?,
                "confirm" => cfg.confirm = onoff(raw, key)?,
                "attention" => cfg.attention = onoff(raw, key)?,
                "attention_strict" => cfg.attention_strict = onoff(raw, key)?,
                "attention_ear" => cfg.attention_ear = number(raw, key)?,
                "attention_gaze" => cfg.attention_gaze = number(raw, key)?,
                "threshold" => cfg.threshold = finite(number(raw, key)?, cfg.threshold),
                "threshold_rgb" => cfg.threshold_rgb = finite(number(raw, key)?, cfg.threshold_rgb),
                "threshold_sudo" => {
                    cfg.threshold_sudo = finite(number(raw, key)?, cfg.threshold_sudo)
                }
                "threshold_polkit" => {
                    cfg.threshold_polkit = finite(number(raw, key)?, cfg.threshold_polkit)
                }
                "polkit_step_up" => cfg.polkit_step_up = onoff(raw, key)?,
                "max_match_age" => cfg.max_match_age_s = number(raw, key)?,
                "match_frames" => cfg.match_frames = number(raw, key)?,
                "match_frames_rgb" => cfg.match_frames_rgb = number(raw, key)?,
                "preflight_frames" => cfg.preflight_frames = number(raw, key)?,
                "fusion_frames" => cfg.fusion_frames = number(raw, key)?,
                "template_aging" => cfg.template_aging = onoff(raw, key)?,
                "min_face_width" => cfg.min_face_width = number(raw, key)?,
                "timeout_lock" => cfg.timeout_lock_s = number(raw, key)?,
                "timeout_login" => cfg.timeout_login_s = number(raw, key)?,
                "timeout_sudo" => cfg.timeout_sudo_s = number(raw, key)?,
                "timeout_polkit" => cfg.timeout_polkit_s = number(raw, key)?,
                "rgb_fallback" => cfg.rgb_fallback = onoff(raw, key)?,
                "rgb_pad" => cfg.rgb_pad = onoff(raw, key)?,
                "rgb_pad_threshold" => cfg.rgb_pad_threshold = number(raw, key)?,
                "head_turns" => cfg.head_turns = onoff(raw, key)?,
                "device" => cfg.device = raw.to_string(),
                "emitter" => cfg.emitter = raw.to_string(),
                "roi_metering" => cfg.roi_metering = onoff(raw, key)?,
                "max_failures" => cfg.max_failures = number(raw, key)?,
                "lockout" => cfg.lockout_s = number(raw, key)?,
                "require_session" => cfg.require_session = onoff(raw, key)?,
                "template_storage" => cfg.template_storage = StorageMode::parse(raw)?,
                _ => {
                    cfg.extra.insert(key.to_string(), raw.to_string());
                }
            }
        }
        if omafaze {
            // The compatibility package must not weaken the original's
            // model/active-seat requirements. Preserve the donor's extra
            // privileged score floors, including after `set threshold`.
            cfg.attention_strict = cfg.attention;
            cfg.require_session = true;
            cfg.rgb_pad = true;
            cfg.rgb_pad_threshold = cfg.rgb_pad_threshold.max(0.85);
            cfg.emitter = "auto".into();
            cfg.threshold = cfg.threshold.clamp(0.30, 0.95);
            cfg.threshold_rgb = cfg.threshold_rgb.clamp(0.30, 0.95);
            cfg.threshold_sudo = cfg.threshold_sudo.max(cfg.threshold);
            cfg.threshold_polkit = cfg.threshold_polkit.max(cfg.threshold_sudo);
            cfg.min_face_width = cfg.min_face_width.clamp(30, 300);
            cfg.match_frames = cfg.match_frames.clamp(1, 5);
            cfg.timeout_choose_s = cfg.timeout_choose_s.clamp(5, 120);
            cfg.timeout_lock_s = cfg.timeout_lock_s.clamp(1, 15);
            cfg.timeout_login_s = cfg.timeout_login_s.clamp(1, 15);
            cfg.timeout_sudo_s = cfg.timeout_sudo_s.clamp(1, 15);
            cfg.timeout_polkit_s = cfg.timeout_polkit_s.clamp(1, 15);
        }
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        if !(0.0..=1.0).contains(&self.threshold) || !(0.0..=1.0).contains(&self.threshold_rgb) {
            return Err(Error::Config("thresholds must be between 0 and 1".into()));
        }
        if !(0.0..=1.0).contains(&self.threshold_sudo)
            || !(0.0..=1.0).contains(&self.threshold_polkit)
        {
            return Err(Error::Config(
                "lane thresholds must be between 0 and 1".into(),
            ));
        }
        // A privileged lane may be stricter than the lock screen, never
        // looser. Otherwise a convenience match could approve sudo/polkit.
        if self.threshold > self.threshold_sudo || self.threshold_sudo > self.threshold_polkit {
            return Err(Error::Config(
                "thresholds must satisfy threshold <= threshold_sudo <= threshold_polkit".into(),
            ));
        }
        if self.max_match_age_s == 0 || self.max_match_age_s > 120 {
            return Err(Error::Config("max_match_age must be 1..120 seconds".into()));
        }
        if self.match_frames == 0 || self.match_frames_rgb == 0 {
            return Err(Error::Config("match_frames must be at least 1".into()));
        }
        if self.preflight_frames > 60 {
            return Err(Error::Config(
                "preflight_frames must be <= 60 (0 disables it)".into(),
            ));
        }
        if self.fusion_frames == 0 || self.fusion_frames > 8 {
            return Err(Error::Config("fusion_frames must be 1..8".into()));
        }
        for (name, value) in [
            ("timeout_choose", self.timeout_choose_s),
            ("timeout_lock", self.timeout_lock_s),
            ("timeout_login", self.timeout_login_s),
            ("timeout_sudo", self.timeout_sudo_s),
            ("timeout_polkit", self.timeout_polkit_s),
        ] {
            if value == 0 || value > 120 {
                return Err(Error::Config(format!("{name} must be 1..120 seconds")));
            }
        }
        if self.lockout_s > 86_400 {
            return Err(Error::Config("lockout must be <= 86400".into()));
        }
        if self.device != "auto" && !self.device.starts_with("/dev/") {
            return Err(Error::Config(
                "device must be 'auto' or an absolute /dev path".into(),
            ));
        }
        if !matches!(self.emitter.as_str(), "auto" | "on" | "off") {
            return Err(Error::Config("emitter must be auto, on or off".into()));
        }
        if !(0.02..=0.6).contains(&self.attention_ear) {
            return Err(Error::Config("attention_ear must be 0.02..0.6".into()));
        }
        if self.attention_strict && !self.attention {
            return Err(Error::Config(
                "attention_strict needs attention=on (set attention=off to disable both)".into(),
            ));
        }
        if !(0.02..=0.8).contains(&self.attention_gaze) {
            return Err(Error::Config("attention_gaze must be 0.02..0.8".into()));
        }
        if !(0.5..=1.0).contains(&self.rgb_pad_threshold) {
            return Err(Error::Config("rgb_pad_threshold must be 0.5..1.0".into()));
        }
        Ok(())
    }

    /// Seconds allowed for a scan at a given PAM service.
    pub fn timeout_for(&self, service: &str) -> u32 {
        match service {
            "sddm" if cfg!(feature = "omafaze-compat") => self.timeout_login_s,
            "sudo" => self.timeout_sudo_s,
            "polkit-1" => self.timeout_polkit_s,
            _ => self.timeout_lock_s,
        }
    }

    /// Is face auth enabled for the service that is asking?
    pub fn enabled_for(&self, service: &str) -> bool {
        match service {
            "sddm" if cfg!(feature = "omafaze-compat") => self.login,
            "sudo" => self.sudo,
            "polkit-1" => self.polkit,
            _ => self.lock,
        }
    }

    /// Cosine threshold for a service, given the camera kind. A lane may be
    /// stricter than the lock screen, never looser: a visible-light base
    /// threshold above the configured lane value wins.
    pub fn threshold_for(&self, service: &str, is_ir: bool) -> f32 {
        let base = if is_ir {
            self.threshold
        } else {
            self.threshold_rgb
        };
        let lane = match service {
            "sudo" => self.threshold_sudo,
            "polkit-1" => self.threshold_polkit,
            _ => return base,
        };
        lane.max(base)
    }

    /// Whether a prompt waits for an explicit choice before the camera opens.
    ///
    /// Polkit is the only lane with a dialog that can ask: the lock screen is
    /// already the user's request, and the sudo lane asks through its own PAM
    /// conversation module. `confirm=on` (the default) keeps the camera dark
    /// until Enter or a click on the face mark; typing a password cancels the
    /// scan and goes straight to `pam_unix`.
    pub fn needs_confirmation(&self, service: &str, is_ir: bool) -> bool {
        if cfg!(feature = "omafaze-compat") {
            return service == "sudo" || (service == "polkit-1" && (self.confirm || !is_ir));
        }
        service == "polkit-1" && self.confirm
    }

    pub fn set(&mut self, key: &str, value: &str) -> Result<()> {
        // Round-trip through parse() so the same validation and coercion apply.
        let mut text = String::new();
        text.push_str(&format!("{key}={value}\n"));
        let patch = Self::parse(&text)?;
        match key {
            "lock" => self.lock = onoff(value, key)?,
            "login" => self.login = onoff(value, key)?,
            "sudo" => self.sudo = onoff(value, key)?,
            "polkit" => self.polkit = onoff(value, key)?,
            "timeout_choose" => self.timeout_choose_s = patch.timeout_choose_s,
            "confirm" => self.confirm = onoff(value, key)?,
            "attention" => self.attention = onoff(value, key)?,
            "attention_strict" => self.attention_strict = onoff(value, key)?,
            "attention_ear" => self.attention_ear = patch.attention_ear,
            "attention_gaze" => self.attention_gaze = patch.attention_gaze,
            "threshold" => self.threshold = patch.threshold,
            "threshold_rgb" => self.threshold_rgb = patch.threshold_rgb,
            "threshold_sudo" => self.threshold_sudo = patch.threshold_sudo,
            "threshold_polkit" => self.threshold_polkit = patch.threshold_polkit,
            "polkit_step_up" => self.polkit_step_up = onoff(value, key)?,
            "max_match_age" => self.max_match_age_s = patch.max_match_age_s,
            "match_frames" => self.match_frames = patch.match_frames,
            "match_frames_rgb" => self.match_frames_rgb = patch.match_frames_rgb,
            "preflight_frames" => self.preflight_frames = patch.preflight_frames,
            "fusion_frames" => self.fusion_frames = patch.fusion_frames,
            "template_aging" => self.template_aging = onoff(value, key)?,
            "min_face_width" => self.min_face_width = patch.min_face_width,
            "timeout_lock" => self.timeout_lock_s = patch.timeout_lock_s,
            "timeout_login" => self.timeout_login_s = patch.timeout_login_s,
            "timeout_sudo" => self.timeout_sudo_s = patch.timeout_sudo_s,
            "timeout_polkit" => self.timeout_polkit_s = patch.timeout_polkit_s,
            "rgb_fallback" => self.rgb_fallback = onoff(value, key)?,
            "rgb_pad" => self.rgb_pad = onoff(value, key)?,
            "rgb_pad_threshold" => self.rgb_pad_threshold = number(value, key)?,
            "head_turns" => self.head_turns = onoff(value, key)?,
            "device" => self.device = value.to_string(),
            "emitter" => self.emitter = value.to_string(),
            "roi_metering" => self.roi_metering = onoff(value, key)?,
            "max_failures" => self.max_failures = patch.max_failures,
            "lockout" => self.lockout_s = patch.lockout_s,
            "require_session" => self.require_session = onoff(value, key)?,
            "template_storage" => self.template_storage = StorageMode::parse(value)?,
            _ => {
                self.extra.insert(key.to_string(), value.to_string());
            }
        }
        self.validate()
    }

    pub fn to_text(&self) -> String {
        let mut out = String::from(
            "# FaceID configuration. Edit with `faceid set`, or the settings overlay.\n\
             # The password always keeps working everywhere.\n\n",
        );
        macro_rules! line {
            ($key:literal, $value:expr) => {
                out.push_str(&format!(concat!($key, "={}\n"), $value));
            };
        }
        line!("lock", if self.lock { "on" } else { "off" });
        line!("login", if self.login { "on" } else { "off" });
        line!("sudo", if self.sudo { "on" } else { "off" });
        line!("polkit", if self.polkit { "on" } else { "off" });
        line!("timeout_choose", self.timeout_choose_s);
        line!("confirm", if self.confirm { "on" } else { "off" });
        line!("attention", if self.attention { "on" } else { "off" });
        line!(
            "attention_strict",
            if self.attention_strict { "on" } else { "off" }
        );
        line!("attention_ear", self.attention_ear);
        line!("attention_gaze", self.attention_gaze);
        line!("threshold", self.threshold);
        line!("threshold_rgb", self.threshold_rgb);
        line!("threshold_sudo", self.threshold_sudo);
        line!("threshold_polkit", self.threshold_polkit);
        line!(
            "polkit_step_up",
            if self.polkit_step_up { "on" } else { "off" }
        );
        line!("max_match_age", self.max_match_age_s);
        line!("match_frames", self.match_frames);
        line!("match_frames_rgb", self.match_frames_rgb);
        line!("preflight_frames", self.preflight_frames);
        line!("fusion_frames", self.fusion_frames);
        line!(
            "template_aging",
            if self.template_aging { "on" } else { "off" }
        );
        line!("min_face_width", self.min_face_width);
        line!("timeout_lock", self.timeout_lock_s);
        line!("timeout_login", self.timeout_login_s);
        line!("timeout_sudo", self.timeout_sudo_s);
        line!("timeout_polkit", self.timeout_polkit_s);
        line!("rgb_fallback", if self.rgb_fallback { "on" } else { "off" });
        line!("rgb_pad", if self.rgb_pad { "on" } else { "off" });
        line!("rgb_pad_threshold", self.rgb_pad_threshold);
        line!("head_turns", if self.head_turns { "on" } else { "off" });
        line!("device", self.device);
        line!("emitter", self.emitter);
        line!("roi_metering", if self.roi_metering { "on" } else { "off" });
        line!("max_failures", self.max_failures);
        line!("lockout", self.lockout_s);
        line!(
            "require_session",
            if self.require_session { "on" } else { "off" }
        );
        line!("template_storage", self.template_storage.as_str());
        if !self.extra.is_empty() {
            out.push('\n');
            for (k, v) in &self.extra {
                out.push_str(&format!("{k}={v}\n"));
            }
        }
        out
    }

    pub fn write(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let tmp: PathBuf = path.with_extension("new");
        std::fs::write(&tmp, self.to_text())?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o644))?;
        }
        std::fs::rename(tmp, path)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_safe() {
        let c = Config::default();
        c.validate().unwrap();
        assert!(c.attention);
        assert!(!c.attention_strict, "attention is advisory by default");
        assert!(c.threshold_rgb > c.threshold);
        assert!(c.match_frames_rgb > c.match_frames);
        assert_eq!(c.fusion_frames, 3);
        assert_eq!(
            c.preflight_frames, 5,
            "the shutter probe reads five frames by default"
        );
        let mut configured = c.clone();
        configured.set("preflight_frames", "8").unwrap();
        assert_eq!(configured.preflight_frames, 8);
        assert!(Config::parse("preflight_frames=61\n").is_err());
        assert!(!c.template_aging, "aging waits for the benchmark");
        assert!(
            c.needs_confirmation("polkit-1", true),
            "confirm=on asks first on IR too"
        );
        assert!(
            c.needs_confirmation("polkit-1", false),
            "a webcam asks first"
        );
        assert!(!c.needs_confirmation("faceid-lock", false));
        let mut no_confirm = c.clone();
        no_confirm.confirm = false;
        assert_eq!(
            no_confirm.needs_confirmation("polkit-1", false),
            cfg!(feature = "omafaze-compat"),
        );
        assert!(c.require_session, "a local seat is required by default");
        assert!(c.threshold <= c.threshold_sudo && c.threshold_sudo <= c.threshold_polkit);
        assert!(
            !c.polkit_step_up,
            "the lock screen keeps its convenience match"
        );
        assert_eq!(c.threshold_for("sudo", true), c.threshold_sudo);
        assert_eq!(c.threshold_for("polkit-1", true), c.threshold_polkit);
        assert_eq!(c.threshold_for("faceid-lock", true), c.threshold);
        assert_eq!(c.template_storage, StorageMode::Auto);
        assert!(
            c.rgb_pad,
            "the RGB lane uses the learned detector by default"
        );
        assert!(
            c.roi_metering,
            "UVC ROI metering is on when the device offers it"
        );
        assert!((c.rgb_pad_threshold - 0.85).abs() < f32::EPSILON);
        // A visible-light base threshold is never lowered by a lane value.
        let mut rgb = c.clone();
        rgb.threshold_rgb = 0.72;
        assert_eq!(rgb.threshold_for("sudo", false), 0.72);
    }

    #[test]
    fn attention_strict_is_opt_in_and_needs_attention() {
        let c = Config::default();
        assert!(
            !c.attention_strict,
            "a low-confidence mesh degrades by default"
        );
        let strict = Config::parse("attention_strict=on\n").unwrap();
        assert!(strict.attention && strict.attention_strict);
        assert!(strict.to_text().contains("attention_strict=on"));
        // Turning attention off while asking for strict is a contradiction,
        // not a silent no-op.
        assert!(Config::parse("attention=off\nattention_strict=on\n").is_err());
        let mut set = Config::default();
        set.set("attention_strict", "on").unwrap();
        assert!(set.attention_strict);
        assert!(set.set("attention_strict", "maybe").is_err());
    }

    #[test]
    fn parses_comments_and_unknown_keys() {
        let c = Config::parse("# hello\nlock=off\nthreshold=0.6\nfuture_key=42\n").unwrap();
        assert!(!c.lock);
        assert_eq!(c.threshold, 0.6);
        assert_eq!(c.extra.get("future_key").map(String::as_str), Some("42"));
        assert!(c.to_text().contains("future_key=42"));
    }

    #[test]
    fn refuses_bad_values() {
        assert!(Config::parse("lock=maybe\n").is_err());
        assert!(Config::parse("threshold=1.5\n").is_err());
        assert!(Config::parse("match_frames=0\n").is_err());
        assert!(Config::parse("fusion_frames=0\n").is_err());
        assert!(Config::parse("fusion_frames=9\n").is_err());
        assert!(Config::parse("template_aging=maybe\n").is_err());
        assert!(Config::parse("timeout_sudo=999\n").is_err());
        assert!(Config::parse("device=video0\n").is_err());
        assert!(Config::parse("device=/dev/v4l/by-id/foo\n").is_ok());
        // A privileged lane may not be looser than the lock screen.
        assert!(Config::parse("threshold=0.70\nthreshold_sudo=0.62\n").is_err());
        assert!(Config::parse("threshold_sudo=0.70\nthreshold_polkit=0.66\n").is_err());
        assert!(Config::parse("max_match_age=0\n").is_err());
        assert!(Config::parse("template_storage=sealed\n").is_ok());
        assert!(Config::parse("template_storage=maybe\n").is_err());
        assert!(Config::parse("rgb_pad=on\nrgb_pad_threshold=0.9\n").is_ok());
        assert!(Config::parse("rgb_pad_threshold=0.2\n").is_err());
        assert!(Config::parse("rgb_pad=maybe\n").is_err());
        assert!(Config::parse("roi_metering=off\n").is_ok());
        assert!(Config::parse("roi_metering=maybe\n").is_err());
    }

    #[test]
    fn missing_file_uses_defaults() {
        let c = Config::load("/nonexistent/faceid/config").unwrap();
        assert_eq!(
            c,
            Config::parse_impl("", cfg!(feature = "omafaze-compat")).unwrap()
        );
    }

    #[cfg(feature = "omafaze-compat")]
    #[test]
    fn product_config_preserves_login_and_does_not_relax_authentication() {
        let c = Config::parse_impl(
            "lock=off\nlogin=on # independent lane\nconfirm=off\n\
             timeout_login=14\nthreshold=.93\nrgb_pad=off\nrgb_pad_threshold=.7\n\
             require_session=off\nemitter=on\n",
            true,
        )
        .unwrap();
        assert!(c.enabled_for("sddm"));
        assert!(!c.enabled_for("omafaze-lock"));
        assert_eq!(c.timeout_for("sddm"), 14);
        assert_eq!(c.timeout_for("omafaze-lock"), 6);
        assert!(c.needs_confirmation("sudo", true));
        assert!(!c.needs_confirmation("polkit-1", true));
        assert!(c.needs_confirmation("polkit-1", false));
        assert!(c.attention_strict && c.require_session && c.rgb_pad);
        assert_eq!(c.rgb_pad_threshold, 0.85);
        assert_eq!(c.emitter, "auto");
        assert_eq!(c.threshold_for("polkit-1", true), 0.93);
    }

    #[test]
    fn set_round_trips() {
        let mut c = Config::default();
        c.set("threshold", "0.62").unwrap();
        assert_eq!(c.threshold, 0.62);
        c.set("threshold_sudo", "0.66").unwrap();
        assert_eq!(c.threshold_sudo, 0.66);
        c.set("polkit_step_up", "on").unwrap();
        assert!(c.polkit_step_up);
        assert!(c.set("threshold", "banana").is_err());
        assert!(c.to_text().contains("threshold=0.62"));
        assert!(c.to_text().contains("polkit_step_up=on"));
    }
}
