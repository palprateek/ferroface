//! `faceid-engine scan` — the unprivileged half.
//!
//! It runs as the `faceid` user under `faceid-scan@.service`, with the
//! camera as its only device and no write access to `/var/lib/faceid`,
//! `/run/faceid` or the network. It reads one `JOB` line carrying a
//! read-only template snapshot, emits `STATUS` lines for the broker to relay,
//! and finishes with one `OUTCOME` line. It never writes state and never
//! emits a `RESULT`: the broker owns both.

use std::io::Write;

use faceid_core::config::Config;
use faceid_core::pipeline::{Channel, ChannelEvent, Outcome, ScanContext, ScanJob, run};
use faceid_core::protocol::{Reply, Request};
use faceid_core::{Error, Result, config_path};

use crate::wire::{self, LineBuffer};

/// A client request is tiny; the scanner only ever reads `CHOICE`/`CANCEL`.
const MAX_CONTROL_LINE: usize = 4096;
/// The snapshot is written by the broker, but bound it anyway: a malformed
/// or hostile job must fail closed instead of growing the scanner. The
/// candidate path adds a separate gallery payload to the same job.
#[cfg(feature = "candidate-scanner")]
const MAX_JOB_LINE: usize = 2 * 1024 * 1024;
#[cfg(not(feature = "candidate-scanner"))]
const MAX_JOB_LINE: usize = 1024 * 1024;

pub fn scan() -> Result<()> {
    let line = wire::read_line_blocking(MAX_JOB_LINE)?;
    let job: ScanJob = serde_json::from_str(
        line.strip_prefix("JOB ")
            .ok_or_else(|| Error::Protocol("expected a JOB line".into()))?,
    )
    .map_err(|e| Error::Protocol(format!("bad scan job: {e}")))?;
    if !faceid_core::store::valid_user(&job.user) {
        return Err(Error::Policy("invalid user in scan job".into()));
    }

    // From here on the control socket is polled between frames, never
    // blocked on. The broker closes it to cancel.
    unsafe {
        libc::fcntl(0, libc::F_SETFL, libc::O_NONBLOCK);
    }

    let cfg = Config::load(config_path())?;
    let mut channel = JobChannel::new();
    #[cfg(feature = "candidate-scanner")]
    if job.candidate_gallery.is_some() || job.mode == faceid_core::pipeline::Mode::Enroll {
        let outcome = crate::candidate_scan::run(&job, &cfg, &mut channel)?;
        write_outcome(&outcome)?;
        return Ok(());
    }
    let ctx = ScanContext {
        cfg: &cfg,
        service: &job.service,
        user: &job.user,
        mode: job.mode,
        label: &job.label,
        templates: &job.templates,
        lockout: &job.lockout,
    };
    let outcome = run(&ctx, &mut channel)?;
    write_outcome(&outcome)?;
    // The broker decides what the client sees; this process only reports.
    Ok(())
}

fn write_outcome(outcome: &Outcome) -> Result<()> {
    let json = serde_json::to_string(outcome)?;
    let mut out = std::io::stdout().lock();
    writeln!(out, "OUTCOME {json}")?;
    out.flush()?;
    Ok(())
}

/// Statuses go to the broker on stdout; `CHOICE`/`CANCEL` arrive on stdin.
/// EOF means the broker is gone, which is a cancel.
struct JobChannel {
    buf: LineBuffer,
}

impl JobChannel {
    fn new() -> Self {
        Self {
            buf: LineBuffer::new(),
        }
    }
}

impl Channel for JobChannel {
    fn emit(&mut self, reply: &Reply) -> Result<()> {
        // The pipeline's final `RESULT` is a proposal for the broker, and it
        // already travels in the `OUTCOME` line. Emitting it here would make
        // every normal scan look like a scanner trying to answer the client.
        if matches!(reply, Reply::Verdict(_)) {
            return Ok(());
        }
        let mut out = std::io::stdout().lock();
        writeln!(out, "{}", reply.wire())?;
        out.flush()?;
        Ok(())
    }

    fn poll(&mut self) -> Option<ChannelEvent> {
        if self.buf.closed() {
            return Some(ChannelEvent::Cancel);
        }
        if self.buf.read(0, MAX_CONTROL_LINE).is_err() {
            return Some(ChannelEvent::Cancel);
        }
        while let Some(line) = self.buf.take_line() {
            match Request::parse(&line) {
                Ok(Request::Choose(choice)) => return Some(ChannelEvent::Choice(choice)),
                Ok(Request::Cancel) => return Some(ChannelEvent::Cancel),
                _ => {}
            }
        }
        if self.buf.closed() {
            Some(ChannelEvent::Cancel)
        } else {
            None
        }
    }
}
