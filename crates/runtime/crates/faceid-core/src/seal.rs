//! Sealing the template encryption key to this machine.
//!
//! The template file is encrypted with AES-256-GCM under a random data key.
//! That key is never written in the clear: it is sealed to the local TPM2
//! with `systemd-creds --with-key=tpm2`, which stores it under the TPM's
//! owner hierarchy and returns an opaque credential blob. A copy of the
//! template file on another machine cannot unseal the key, so it cannot be
//! replayed.
//!
//! No daemon and no long-lived key file: `systemd-creds` is already part of
//! the systemd the rest of FaceID uses. When the TPM or `systemd-creds` is
//! unavailable, `sealed` mode fails closed with `template-key`; the password
//! still works.

use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

use crate::{Error, Result};

/// A key sealer. Injectable so the envelope can be tested without a TPM and
/// so a future backend can replace `systemd-creds` without touching storage.
pub trait Sealer {
    fn name(&self) -> &'static str;
    fn available(&self) -> bool;
    fn seal(&self, plaintext: &[u8]) -> Result<Vec<u8>>;
    fn unseal(&self, sealed: &[u8]) -> Result<Vec<u8>>;
}

/// The real sealer: TPM2 via systemd-creds. `--with-key=tpm2` binds the key
/// to the TPM's owner hierarchy; the credential blob carries the policy and
/// is useless without the same TPM.
pub struct SystemdCredsSealer;

impl Sealer for SystemdCredsSealer {
    fn name(&self) -> &'static str {
        "tpm2"
    }

    fn available(&self) -> bool {
        Path::new("/dev/tpmrm0").exists() && command_available("systemd-creds")
    }

    fn seal(&self, plaintext: &[u8]) -> Result<Vec<u8>> {
        run_creds("encrypt", plaintext)
    }

    fn unseal(&self, sealed: &[u8]) -> Result<Vec<u8>> {
        run_creds("decrypt", sealed)
    }
}

fn command_available(name: &str) -> bool {
    std::env::var_os("PATH")
        .map(|paths| std::env::split_paths(&paths).any(|dir| dir.join(name).is_file()))
        .unwrap_or(false)
}

/// Run one `systemd-creds` operation over stdin/stdout. The payloads are tiny
/// (32 bytes sealed, a short credential blob unsealed), so a sequential write
/// then read cannot deadlock on the pipe buffer.
fn run_creds(mode: &str, input: &[u8]) -> Result<Vec<u8>> {
    let mut child = Command::new("systemd-creds")
        .args([
            mode,
            "--name=faceid-template-key",
            "--with-key=tpm2",
            "-",
            "-",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| Error::TemplateKey(format!("systemd-creds: {e}")))?;

    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(input)
            .map_err(|e| Error::TemplateKey(format!("systemd-creds: {e}")))?;
        // Drop closes the pipe, so the child sees EOF and writes its output.
    }
    let output = child
        .wait_with_output()
        .map_err(|e| Error::TemplateKey(format!("systemd-creds: {e}")))?;
    if !output.status.success() {
        return Err(Error::TemplateKey(
            "systemd-creds could not use the TPM (was the key sealed on another machine?)".into(),
        ));
    }
    Ok(output.stdout)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A deterministic test sealer: the first byte records which "machine"
    /// sealed the blob. Unsealing with a different byte is the wrong-machine
    /// case the acceptance run cares about.
    pub(crate) struct FakeSealer(pub u8);

    impl Sealer for FakeSealer {
        fn name(&self) -> &'static str {
            "fake"
        }
        fn available(&self) -> bool {
            true
        }
        fn seal(&self, plaintext: &[u8]) -> Result<Vec<u8>> {
            let mut out = Vec::with_capacity(plaintext.len() + 1);
            out.push(self.0);
            out.extend(plaintext.iter().map(|b| b ^ self.0));
            Ok(out)
        }
        fn unseal(&self, sealed: &[u8]) -> Result<Vec<u8>> {
            if sealed.first() != Some(&self.0) {
                return Err(Error::TemplateKey("wrong machine".into()));
            }
            Ok(sealed[1..].iter().map(|b| b ^ self.0).collect())
        }
    }

    #[test]
    fn the_real_sealer_reports_availability_without_touching_the_tpm() {
        // Only a diagnostic: the boolean is allowed to be false on a machine
        // without a TPM, and the call must never panic or prompt.
        let _ = SystemdCredsSealer.available();
    }

    #[test]
    fn a_wrong_sealer_cannot_open_a_sealed_key() {
        let sealed = FakeSealer(0x5a).seal(b"secret key material").unwrap();
        assert_eq!(
            FakeSealer(0x5a).unseal(&sealed).unwrap(),
            b"secret key material"
        );
        assert!(
            FakeSealer(0xa5).unseal(&sealed).is_err(),
            "a copy from another machine must refuse"
        );
    }
}
