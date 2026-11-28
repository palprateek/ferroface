//! Adaptive dark-frame filter for the IR lane.
//!
//! Some IR sensors alternate a lit frame with a nearly black one. A fixed
//! "mean < 3" test only recognises that in a dark room: in ambient light the
//! unlit frame still averages 10–30, passes the test, and burns a detector
//! run on a frame that carries no face. Worse, a detector that finds nothing
//! resets the match streak, so the alternation alone can stop a scan from
//! ever accumulating `match_frames`.
//!
//! The filter keeps a rolling "lit level" and rejects any frame below 45 % of
//! it, so lit/unlit alternation is recognised regardless of the ambient
//! offset. Only lit frames move the level: if unlit frames could update it,
//! a run of them would drag the threshold down until they qualified.

use std::time::{Duration, Instant};

use crate::frame::Grey;

/// The frame is downsampled to this grid before averaging. It costs 2 560
/// samples per frame instead of a full 640×480 (or 1080p) pass, and averaging
/// over the whole frame makes a single hot pixel irrelevant.
const GRID_W: u32 = 64;
const GRID_H: u32 = 40;

/// Below this a frame is black regardless of the rolling level.
const FLOOR: f32 = 3.0;
/// Below this a frame is near-dark even if a noise floor lifts it above
/// `FLOOR`. A closed shutter must not keep resetting the covered timer just
/// because alternate frames read 8 instead of 0.
const DIM: f32 = 12.0;

/// How long the view may stay dark before the scan gives up and lets the
/// password prompt through. A closed shutter produces no usable frame, so
/// waiting for the full scan timeout only delays the fallback.
const COVERED_AFTER: Duration = Duration::from_millis(800);
/// Fraction of the lit level an unlit frame falls to.
const HOLD: f32 = 0.45;
/// Weight of the newest lit frame in the rolling level.
const SMOOTHING: f32 = 0.3;

/// After this many consecutive rejected frames the level is forgotten and
/// re-seeded from the next frame. Alternating lit/unlit frames never reach it
/// (a lit frame resets the count); a genuine drop in illumination — a lamp
/// switched off, the emitter disabled — recovers in about a second instead of
/// blinding the scan for its whole timeout. A rejected frame carries no face,
/// so re-seeding cannot help an attacker.
const MAX_DARK_STREAK: u32 = 30;

/// True when the frame is near-dark by an absolute threshold, independent of
/// any rolling lit level. A camera shutter produces this on every frame; the
/// slightly wider band keeps sensor noise from resetting the covered timer.
pub fn dim_frame(mean: f32) -> bool {
    mean < DIM
}

/// Mean brightness over a fixed 64×40 grid. Each sample is the centre pixel
/// of its cell, which is an unbiased downsample and much cheaper than a box
/// average over a 1080p frame.
pub fn grid_mean(grey: &Grey) -> f32 {
    if grey.width == 0 || grey.height == 0 || grey.data.is_empty() {
        return 0.0;
    }
    let mut sum = 0u64;
    for gy in 0..GRID_H as u64 {
        let y = ((2 * gy + 1) * grey.height as u64 / (2 * GRID_H as u64)) as u32;
        for gx in 0..GRID_W as u64 {
            let x = ((2 * gx + 1) * grey.width as u64 / (2 * GRID_W as u64)) as u32;
            sum += grey.at(x.min(grey.width - 1), y.min(grey.height - 1)) as u64;
        }
    }
    sum as f32 / (GRID_W * GRID_H) as f32
}

/// Frames read before a scan starts. Five is short enough to feel instant and
/// long enough to see through an IR sensor's lit/unlit alternation.
pub const PREFLIGHT_FRAMES: u32 = 5;

/// Decides whether the lens is covered before the scan starts. Unlike
/// `ShutterWatch`, this consumes a fixed number of frames: one lit frame is
/// enough to open the gate, and a full run of dim frames closes it.
///
/// The frame count is configurable (`preflight_frames`) because a slow sensor
/// may need more frames to show a lit one, and a camera with a known-shaky
/// exposure may need fewer. Zero disables the probe; callers check that before
/// constructing one, so `with_frames(0)` is clamped to a single frame.
#[derive(Debug, Clone)]
pub struct CoverProbe {
    needed: u32,
    seen: u32,
    lit: bool,
}

impl Default for CoverProbe {
    fn default() -> Self {
        Self::with_frames(PREFLIGHT_FRAMES)
    }
}

impl CoverProbe {
    pub fn with_frames(frames: u32) -> Self {
        Self {
            needed: frames.max(1),
            seen: 0,
            lit: false,
        }
    }

    pub fn observe(&mut self, mean: f32) {
        self.seen += 1;
        if !dim_frame(mean) {
            self.lit = true;
        }
    }

    /// No more frames are needed: a lit one was seen, or the sample is full.
    pub fn settled(&self) -> bool {
        self.lit || self.seen >= self.needed
    }

    /// The full sample was dark, so the scan should not start.
    pub fn covered(&self) -> bool {
        self.seen >= self.needed && !self.lit
    }
}

/// Tracks a continuous dark view. Unlike the alternating lit/unlit frames an
/// IR sensor can produce, a closed shutter stays dark long enough for this
/// timer to expire. One lit frame resets it, so the alternation never trips
/// it.
#[derive(Debug, Clone, Default)]
pub struct ShutterWatch {
    since: Option<Instant>,
}

impl ShutterWatch {
    /// Feed whether this frame was unusable and the time it arrived. Returns
    /// true once the view has been dark for `COVERED_AFTER` without a usable
    /// frame in between.
    pub fn observe(&mut self, dark: bool, now: Instant) -> bool {
        if !dark {
            self.since = None;
            return false;
        }
        let since = *self.since.get_or_insert(now);
        now.duration_since(since) >= COVERED_AFTER
    }
}

/// Rolling lit-level tracker. One instance per scan: a new session starts
/// from an unknown level and seeds from its first lit frame.
#[derive(Debug, Clone)]
pub struct DarkFilter {
    level: f32,
    dark_streak: u32,
    skipped: u32,
    seen: u32,
}

impl Default for DarkFilter {
    fn default() -> Self {
        Self::new()
    }
}

impl DarkFilter {
    pub fn new() -> Self {
        Self {
            level: 0.0,
            dark_streak: 0,
            skipped: 0,
            seen: 0,
        }
    }

    /// Start from a calibrated lit level instead of the first frame. This
    /// only affects the first second of a scan: an unlit frame that arrives
    /// before any lit one is recognised immediately, and a scene that has
    /// genuinely changed recovers through the usual dark-streak path.
    pub fn with_level(level: f32) -> Self {
        Self {
            level: if level.is_finite() && level > 0.0 {
                level
            } else {
                0.0
            },
            ..Self::new()
        }
    }

    /// True when the frame carries no usable illumination. A rejected frame
    /// must be treated as "no observation": it may not reset a match streak.
    pub fn reject(&mut self, mean: f32) -> bool {
        self.seen += 1;
        if mean < FLOOR || (self.level > 0.0 && mean < self.level * HOLD) {
            self.skipped += 1;
            self.dark_streak += 1;
            if self.dark_streak >= MAX_DARK_STREAK {
                // The scene is lit differently now, not alternating. Start
                // over so the next frame can seed a new level.
                self.level = 0.0;
                self.dark_streak = 0;
            }
            return true;
        }
        self.level = if self.level <= 0.0 {
            mean
        } else {
            (1.0 - SMOOTHING) * self.level + SMOOTHING * mean
        };
        self.dark_streak = 0;
        false
    }

    /// The rolling lit level. Zero until a lit frame has been seen.
    pub fn level(&self) -> f32 {
        self.level
    }

    pub fn dark_streak(&self) -> u32 {
        self.dark_streak
    }

    pub fn skipped(&self) -> u32 {
        self.skipped
    }

    pub fn seen(&self) -> u32 {
        self.seen
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grey(width: u32, height: u32, value: u8) -> Grey {
        Grey {
            width,
            height,
            data: vec![value; (width * height) as usize],
        }
    }

    #[test]
    fn grid_mean_matches_a_flat_frame() {
        assert!((grid_mean(&grey(640, 480, 100)) - 100.0).abs() < 0.01);
        assert!((grid_mean(&grey(32, 24, 7)) - 7.0).abs() < 0.01);
        assert_eq!(
            grid_mean(&Grey {
                width: 0,
                height: 0,
                data: vec![]
            }),
            0.0
        );
    }

    #[test]
    fn one_hot_pixel_does_not_move_the_mean() {
        let mut frame = grey(640, 480, 100);
        frame.data[(240 * 640 + 320) as usize] = 255;
        assert!((grid_mean(&frame) - 100.0).abs() < 0.01);
    }

    #[test]
    fn a_shutter_is_recognised_after_a_short_continuous_dark_view() {
        let start = Instant::now();
        let mut watch = ShutterWatch::default();
        assert!(!watch.observe(true, start));
        assert!(!watch.observe(true, start + COVERED_AFTER - Duration::from_millis(1)));
        assert!(watch.observe(true, start + COVERED_AFTER));
        // One usable frame is enough to keep the scan alive.
        assert!(!watch.observe(false, start + COVERED_AFTER + Duration::from_millis(1)));
        assert!(!watch.observe(true, start + COVERED_AFTER + Duration::from_millis(2)));
    }

    #[test]
    fn the_preflight_needs_the_configured_dark_frames_and_stops_at_light() {
        let mut dark = CoverProbe::default();
        for _ in 0..PREFLIGHT_FRAMES - 1 {
            dark.observe(0.0);
            assert!(!dark.settled());
        }
        dark.observe(8.0);
        assert!(dark.settled());
        assert!(dark.covered());

        let mut open = CoverProbe::default();
        open.observe(0.0);
        open.observe(80.0);
        assert!(open.settled(), "one lit frame is enough to start the scan");
        assert!(!open.covered());

        // A slow camera can ask for a longer sample; a short one works too.
        let mut short = CoverProbe::with_frames(2);
        short.observe(0.0);
        assert!(!short.settled());
        short.observe(1.0);
        assert!(short.covered());
        let mut long = CoverProbe::with_frames(8);
        for _ in 0..7 {
            long.observe(4.0);
        }
        assert!(!long.settled(), "the sample is not full yet");
        long.observe(4.0);
        assert!(long.covered());
        // Zero is never a free pass to call a frame covered.
        assert!(!CoverProbe::with_frames(0).covered());
    }

    #[test]
    fn dim_frame_uses_the_near_dark_threshold() {
        assert!(dim_frame(0.0));
        assert!(dim_frame(FLOOR - 0.1));
        // A little sensor noise still counts as dim for the shutter check.
        assert!(dim_frame(8.0));
        assert!(!dim_frame(DIM));
        assert!(!dim_frame(20.0));
        // Checked at compile time; a runtime assert on constants is always true.
        const _: () = assert!(DIM > FLOOR, "the dim band must cover a noisy black frame");
    }

    #[test]
    fn unlit_frames_do_not_reset_the_level() {
        let mut f = DarkFilter::new();
        assert!(!f.reject(100.0), "first lit frame seeds the level");
        assert!(f.reject(2.0), "black frame");
        assert!(f.reject(20.0), "unlit frame in ambient light is below 45 %");
        assert!(!f.reject(100.0), "lit frame is accepted again");
        assert!((f.level() - 100.0).abs() < 0.01);
        assert_eq!(f.dark_streak(), 0);
        assert_eq!(f.skipped(), 2);
        assert_eq!(f.seen(), 4);
    }

    #[test]
    fn a_calibrated_level_rejects_the_first_unlit_frame() {
        let mut f = DarkFilter::with_level(120.0);
        assert!(f.reject(20.0), "ambient light is not a lit frame");
        assert!(!f.reject(118.0), "the lit frame is accepted");
        assert!((f.level() - 119.4).abs() < 0.1);
        // A nonsense seed is ignored, not trusted.
        assert_eq!(DarkFilter::with_level(f32::NAN).level(), 0.0);
        assert_eq!(DarkFilter::with_level(-4.0).level(), 0.0);
    }

    #[test]
    fn the_level_follows_a_dimmed_scene() {
        let mut f = DarkFilter::new();
        assert!(!f.reject(100.0));
        // A gradual dim to half brightness stays above the 45 % hold, so every
        // frame is accepted and the level tracks it.
        for v in [95.0, 90.0, 80.0, 70.0, 60.0, 55.0, 50.0] {
            assert!(!f.reject(v), "{v}");
        }
        assert!(
            f.level() < 70.0,
            "level {} should have followed the dim",
            f.level()
        );
        for _ in 0..20 {
            assert!(!f.reject(50.0));
        }
        assert!(
            (f.level() - 50.0).abs() < 0.5,
            "level {} should settle at 50",
            f.level()
        );
    }

    #[test]
    fn a_permanent_drop_recovers_instead_of_blinding_the_scan() {
        let mut f = DarkFilter::new();
        assert!(!f.reject(200.0));
        for _ in 0..MAX_DARK_STREAK {
            assert!(f.reject(40.0));
        }
        // The level was forgotten; the next frame seeds it again.
        assert_eq!(f.level(), 0.0);
        assert!(!f.reject(40.0));
        assert!((f.level() - 40.0).abs() < 0.01);
    }

    #[test]
    fn alternating_frames_never_trip_the_recovery_path() {
        let mut f = DarkFilter::new();
        assert!(!f.reject(120.0));
        for _ in 0..100 {
            assert!(f.reject(10.0));
            assert!(!f.reject(120.0));
        }
        assert!((f.level() - 120.0).abs() < 0.01);
    }
}
