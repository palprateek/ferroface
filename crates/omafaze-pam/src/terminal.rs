//! Preserve typed input after an explicit sudo face choice without echoing it.

use std::fs::{File, OpenOptions};
use std::io::{self, Write};

use rustix::process::getpgrp;
use rustix::termios::{
    LocalModes, OptionalActions, QueueSelector, Termios, tcflush, tcgetattr, tcgetpgrp, tcsetattr,
};

pub struct Quiet {
    tty: File,
    original: Termios,
}

impl Quiet {
    pub fn open() -> io::Result<Option<Self>> {
        let tty = match OpenOptions::new().read(true).write(true).open("/dev/tty") {
            Ok(tty) => tty,
            Err(e)
                if e.raw_os_error() == Some(rustix::io::Errno::NXIO.raw_os_error())
                    || e.kind() == io::ErrorKind::NotFound =>
            {
                return Ok(None);
            }
            Err(e) => return Err(e),
        };
        if tcgetpgrp(&tty)? != getpgrp() {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "sudo face scan requires the foreground terminal",
            ));
        }
        let original = tcgetattr(&tty)?;
        let mut quiet = original.clone();
        quiet
            .local_modes
            .remove(LocalModes::ECHO | LocalModes::ECHONL);
        tcsetattr(&tty, OptionalActions::Now, &quiet)?;
        Ok(Some(Self { tty, original }))
    }

    pub fn say(&self, text: &str) {
        let _ = writeln!(&self.tty, "Omafaze  {text}");
    }

    pub fn discard_input(&mut self) -> io::Result<()> {
        Ok(tcflush(&self.tty, QueueSelector::IFlush)?)
    }
}

impl Drop for Quiet {
    fn drop(&mut self) {
        let _ = tcsetattr(&self.tty, OptionalActions::Now, &self.original);
    }
}
