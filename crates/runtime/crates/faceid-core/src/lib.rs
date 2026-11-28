//! FaceID core: everything that decides whether a face is *you*.
//!
//! This crate has no knowledge of PAM, systemd or Quickshell. It is shared by
//! `faceid-engine` (the socket-activated scanner), `faceid-pam`
//! (the `pam_exec` helper), and the `faceid` CLI. Keeping the trust
//! decision here means there is exactly one place to audit.

pub mod attention;
pub mod bench;
pub mod camera;
pub mod caps;
pub mod config;
pub mod dark;
pub mod emitter;
pub mod frame;
pub mod fusion;
pub mod geometry;
pub mod liveness;
pub mod logind;
pub mod meter;
pub mod models;
pub mod pad;
pub mod pipeline;
pub mod policy;
pub mod preview;
pub mod protocol;
pub mod seal;
pub mod store;
mod v4l2;

use std::fmt;
use std::path::PathBuf;

pub const PLUGIN_ID: &str = if cfg!(feature = "omafaze-compat") {
    "io.github.palprateek.omafaze"
} else {
    "io.github.palprateek.faceid"
};
pub const SOCKET_PATH: &str = if cfg!(feature = "omafaze-compat") {
    "/run/omafaze.sock"
} else {
    "/run/faceid.sock"
};
/// Broker-to-scanner socket. Root-only (`0600`), separate from the client
/// socket so the unprivileged scanner never listens on a public path.
pub const SCAN_SOCKET_PATH: &str = if cfg!(feature = "omafaze-compat") {
    "/run/omafaze-scan.sock"
} else {
    "/run/faceid-scan.sock"
};
pub const CONFIG_PATH: &str = if cfg!(feature = "omafaze-compat") {
    "/etc/omafaze/config"
} else {
    "/etc/faceid/config"
};
pub const STATE_DIR: &str = if cfg!(feature = "omafaze-compat") {
    "/var/lib/omafaze"
} else {
    "/var/lib/faceid"
};
pub const RUN_DIR: &str = if cfg!(feature = "omafaze-compat") {
    "/run/omafaze"
} else {
    "/run/faceid"
};
pub const STATUS_PATH: &str = "/run/faceid/status.json";
pub const PAM_SERVICE: &str = if cfg!(feature = "omafaze-compat") {
    "omafaze-lock"
} else {
    "faceid-lock"
};
const APP_DIR: &str = if cfg!(feature = "omafaze-compat") {
    "omafaze"
} else {
    "faceid"
};

#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    Json(serde_json::Error),
    Config(String),
    Camera(String),
    /// Another process holds the camera. Always a password fallback, never a
    /// denial: the scan did not happen, so it cannot count against the user.
    Busy(String),
    Model(String),
    Policy(String),
    Protocol(String),
    /// The template file is sealed and its key cannot be unsealed on this
    /// machine. Always a password fallback, never a denial.
    TemplateKey(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O: {e}"),
            Self::Json(e) => write!(f, "JSON: {e}"),
            Self::Config(s)
            | Self::Camera(s)
            | Self::Busy(s)
            | Self::Model(s)
            | Self::Policy(s)
            | Self::Protocol(s)
            | Self::TemplateKey(s) => write!(f, "{s}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value)
    }
}
impl From<serde_json::Error> for Error {
    fn from(value: serde_json::Error) -> Self {
        Self::Json(value)
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// Where installed files live. `/usr` for the package, `/usr/local` for a
/// git install. The QML plugin is rebuilt with this prefix baked in.
pub fn prefix() -> PathBuf {
    if (!cfg!(feature = "omafaze-compat") || cfg!(feature = "test-hooks"))
        && let Ok(p) = std::env::var("FACEID_PREFIX")
    {
        return PathBuf::from(p);
    }
    // A git install lives under /usr/local; derive it from our own executable
    // so the post-update hook never needs to know which install this is.
    if let Ok(exe) = std::env::current_exe()
        && exe.starts_with("/usr/local/")
    {
        return PathBuf::from("/usr/local");
    }
    PathBuf::from("/usr")
}

/// Model directory. `FACEID_MODEL_DIR` overrides it for local testing
/// (`faceid probe`) and for development checkouts; the installed service
/// always uses `<prefix>/share/faceid/models`.
pub fn model_dir() -> PathBuf {
    if (!cfg!(feature = "omafaze-compat") || cfg!(feature = "test-hooks"))
        && let Some(path) = std::env::var_os("FACEID_MODEL_DIR")
    {
        return PathBuf::from(path);
    }
    prefix().join("share").join(APP_DIR).join("models")
}

/// Test-only sandbox root. Compiled out of release builds entirely: a
/// shipped authentication binary must never take paths from the environment.
/// `test/e2e.sh` builds with `--features test-hooks` and points this at a
/// temporary directory so it can exercise the real PAM helper, socket and
/// engine without writing to /etc, /run or /var/lib.
#[cfg(feature = "test-hooks")]
pub fn test_root() -> Option<PathBuf> {
    std::env::var_os("FACEID_STATE_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

#[cfg(not(feature = "test-hooks"))]
pub fn test_root() -> Option<PathBuf> {
    None
}

#[cfg(feature = "test-hooks")]
fn test_override(key: &str) -> Option<String> {
    std::env::var(key).ok().filter(|v| !v.is_empty())
}

#[cfg(not(feature = "test-hooks"))]
fn test_override(_key: &str) -> Option<String> {
    None
}

pub fn state_dir() -> PathBuf {
    test_root().unwrap_or_else(|| PathBuf::from(STATE_DIR))
}

pub fn template_dir() -> PathBuf {
    if cfg!(feature = "omafaze-compat") {
        state_dir().join("rust")
    } else {
        state_dir()
    }
}

pub fn runtime_dir() -> PathBuf {
    test_root()
        .map(|p| p.join("run"))
        .unwrap_or_else(|| PathBuf::from(RUN_DIR))
}

pub fn socket_path() -> PathBuf {
    test_root()
        .map(|p| p.join("run").join(format!("{APP_DIR}.sock")))
        .unwrap_or_else(|| PathBuf::from(SOCKET_PATH))
}

/// The broker's private connection to the unprivileged scanner. Only root
/// (the broker) can connect: the socket is 0600, and the scanner unit is
/// spawned by systemd with the accepted connection as its stdio.
pub fn scan_socket_path() -> PathBuf {
    test_override("FACEID_SCAN_SOCKET")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(SCAN_SOCKET_PATH))
}

pub fn status_path() -> PathBuf {
    runtime_dir().join("status.json")
}

pub fn config_path() -> PathBuf {
    test_override("FACEID_CONFIG")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(CONFIG_PATH))
}

/// Optional JPEG used instead of a V4L2 device, for the end-to-end test.
#[cfg(feature = "test-hooks")]
pub fn test_frame() -> Option<PathBuf> {
    test_override("FACEID_TEST_FRAME").map(PathBuf::from)
}

#[cfg(not(feature = "test-hooks"))]
pub fn test_frame() -> Option<PathBuf> {
    None
}

/// Clamp a numeric config value and reject NaN/negative values at the edge.
pub(crate) fn finite(value: f32, fallback: f32) -> f32 {
    if value.is_finite() && value >= 0.0 {
        value
    } else {
        fallback
    }
}
