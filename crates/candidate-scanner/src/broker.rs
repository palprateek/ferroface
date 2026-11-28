//! Gallery I/O for the broker side. Never give the storage directory to the scanner.

use faceid_core::config::StorageMode;
use faceid_core::seal::{Sealer, SystemdCredsSealer};
use faceid_core::store::{protect_payload, publish_private, unprotect_payload};
use omafaze_original_enrollment::{Capture, Gallery, GalleryError};
use std::fs::{DirBuilder, File, OpenOptions};
use std::io::{self, Read};
use std::os::fd::AsRawFd;
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

const DIR: &str = "omafaze-original-candidate-v1";
const MAX_FILE: u64 = 2 * 1024 * 1024;

#[derive(Debug)]
pub enum Error {
    Io(io::Error),
    UnsafeDirectory,
    UnsafeFile,
    WrongOwner,
    TooLarge,
    Gallery(GalleryError),
    Protection(faceid_core::Error),
}

impl From<io::Error> for Error {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

impl From<GalleryError> for Error {
    fn from(error: GalleryError) -> Self {
        Self::Gallery(error)
    }
}

impl From<faceid_core::Error> for Error {
    fn from(error: faceid_core::Error) -> Self {
        Self::Protection(error)
    }
}

pub struct GalleryStore {
    dir: File,
    uid: u32,
    owner: u32,
    mode: StorageMode,
}

impl GalleryStore {
    /// `root` is a private directory provisioned by the broker. The candidate
    /// always uses a dedicated child and numeric UID, never either gallery's
    /// installed path or a caller-supplied file name.
    pub fn open(root: &Path, uid: u32, mode: StorageMode) -> Result<Self, Error> {
        // SAFETY: geteuid takes no arguments and touches no Rust memory.
        let owner = unsafe { libc::geteuid() };
        let root = private_dir(root, owner)?;
        let dir = pinned_dir(&root).join(DIR);
        match DirBuilder::new().mode(0o700).create(&dir) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(e.into()),
        }
        Ok(Self {
            dir: private_dir(&dir, owner)?,
            uid,
            owner,
            mode,
        })
    }

    pub fn snapshot(&self) -> Result<Vec<u8>, Error> {
        self.snapshot_with(&SystemdCredsSealer)
    }

    pub fn snapshot_with(&self, sealer: &dyn Sealer) -> Result<Vec<u8>, Error> {
        Ok(self.load(sealer)?.0.encode()?)
    }

    pub fn append(
        &self,
        capture: Capture,
        name: &str,
        created: &str,
        may_commit: impl FnOnce() -> bool,
    ) -> Result<usize, Error> {
        self.append_with(capture, name, created, &SystemdCredsSealer, may_commit)
    }

    pub fn append_with(
        &self,
        capture: Capture,
        name: &str,
        created: &str,
        sealer: &dyn Sealer,
        may_commit: impl FnOnce() -> bool,
    ) -> Result<usize, Error> {
        self.update_with(sealer, may_commit, |gallery| {
            gallery.append(capture, name, created)
        })
    }

    pub fn update<R>(
        &self,
        edit: impl FnOnce(&mut Gallery) -> Result<R, GalleryError>,
    ) -> Result<R, Error> {
        self.update_with(&SystemdCredsSealer, || true, edit)
    }

    fn update_with<R>(
        &self,
        sealer: &dyn Sealer,
        may_commit: impl FnOnce() -> bool,
        edit: impl FnOnce(&mut Gallery) -> Result<R, GalleryError>,
    ) -> Result<R, Error> {
        // Serialize read/append/write; readers see either complete file.
        let lock = self.file(
            &pinned_dir(&self.dir).join(format!("{}.lock", self.uid)),
            true,
        )?;
        lock.lock()?;
        let (mut gallery, sealed) = self.load(sealer)?;
        let result = edit(&mut gallery)?;
        let mut body = self.header().into_bytes();
        body.extend(gallery.encode()?);
        let mode = if sealed {
            StorageMode::Sealed
        } else {
            self.mode
        };
        let body = protect_payload(&body, mode, sealer)?;
        if body.len() as u64 > MAX_FILE {
            return Err(Error::TooLarge);
        }
        publish_private(&self.path(), &body, may_commit)?;
        Ok(result)
    }

    fn load(&self, sealer: &dyn Sealer) -> Result<(Gallery, bool), Error> {
        let file = match self.file(&self.path(), false) {
            Ok(file) => file,
            Err(Error::Io(e)) if e.kind() == io::ErrorKind::NotFound => {
                return Ok((Gallery::default(), false));
            }
            Err(e) => return Err(e),
        };
        let mut bytes = Vec::new();
        file.take(MAX_FILE + 1).read_to_end(&mut bytes)?;
        if bytes.len() as u64 > MAX_FILE {
            return Err(Error::TooLarge);
        }
        let (body, sealed) = unprotect_payload(bytes, self.mode, sealer)?;
        let payload = body
            .strip_prefix(self.header().as_bytes())
            .ok_or(Error::WrongOwner)?;
        Ok((Gallery::decode(payload)?, sealed))
    }

    fn path(&self) -> PathBuf {
        pinned_dir(&self.dir).join(format!("{}.gallery", self.uid))
    }

    fn header(&self) -> String {
        format!("OMAFAZE-ORIGINAL-CANDIDATE-1 {}\n", self.uid)
    }

    fn file(&self, path: &Path, lock: bool) -> Result<File, Error> {
        let file = OpenOptions::new()
            .read(true)
            .write(lock)
            .create(lock)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(path)?;
        let meta = file.metadata()?;
        if !meta.is_file()
            || meta.uid() != self.owner
            || meta.mode() & 0o777 != 0o600
            || meta.nlink() > 1
            || (lock && meta.nlink() != 1)
        {
            return Err(Error::UnsafeFile);
        }
        Ok(file)
    }
}

fn private_dir(path: &Path, owner: u32) -> Result<File, Error> {
    let dir = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW)
        .open(path)?;
    let meta = dir.metadata()?;
    if !meta.is_dir() || meta.uid() != owner || meta.mode() & 0o777 != 0o700 {
        return Err(Error::UnsafeDirectory);
    }
    Ok(dir)
}

fn pinned_dir(dir: &File) -> PathBuf {
    // Hold the descriptor across checks, reads, and atomic publication;
    // renaming an ancestor cannot redirect I/O to a replacement directory.
    PathBuf::from(format!("/proc/self/fd/{}", dir.as_raw_fd()))
}
