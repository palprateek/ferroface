//! Presentation-attack checks. Deliberately conservative and honest.
//!
//! An IR camera lit by its own emitter gives two physical signals a flat
//! print or a phone screen does not: the background stays dark, and skin does
//! not saturate the sensor the way paper does. A colour webcam has neither, so
//! RGB mode leans on temporal evidence + a much longer run of matching frames
//! and is explicitly documented as the weaker mode.
//!
//! NOT defended: a look-alike, a well-made 3D mask, or malware already running
//! as the user. See docs/THREAT_MODEL.md.

use crate::frame::Grey;
use crate::geometry::{self, Face};

#[derive(Debug, Clone, PartialEq)]
pub struct Liveness {
    pub live: bool,
    pub reason: &'static str,
    pub score: f32,
}

impl Liveness {
    fn reject(reason: &'static str, score: f32) -> Self {
        Self {
            live: false,
            reason,
            score,
        }
    }
    fn accept(score: f32) -> Self {
        Self {
            live: true,
            reason: "ok",
            score,
        }
    }
}

/// Fraction of pixels that changed by more than a small threshold between two
/// frames. A static photo/screen held up to the camera moves less than a live
/// head, even when the person tries to hold still.
pub fn temporal_delta(current: &Grey, previous: &Grey) -> f32 {
    if current.data.len() != previous.data.len() || current.data.is_empty() {
        return 0.0;
    }
    let step = 4; // sample every 4th pixel; plenty for a motion proxy
    let mut changed = 0u64;
    let mut n = 0u64;
    for i in (0..current.data.len()).step_by(step) {
        let d = (current.data[i] as i16 - previous.data[i] as i16).unsigned_abs();
        if d > 6 {
            changed += 1;
        }
        n += 1;
    }
    if n == 0 {
        0.0
    } else {
        changed as f32 / n as f32
    }
}

/// The face must be fully in view down to the mouth. Only the chin may leave
/// the frame; a half-visible face at the edge of a photo must not count.
pub fn fully_in_view(face: &Face, grey: &Grey) -> bool {
    let r = &face.rect;
    let eye_y = (face.landmarks[0].1 + face.landmarks[1].1) / 2.0;
    let mouth_y = (face.landmarks[3].1 + face.landmarks[4].1) / 2.0;
    r.x >= 0.0
        && r.y >= 0.0
        && r.x + r.w <= grey.width as f32
        && mouth_y <= grey.height as f32 - 2.0
        && eye_y < mouth_y
}

/// How many prior frames the IR liveness gate looks back over. Three frames at
/// a typical webcam rate is ~100 ms: long enough to see a live head move, short
/// enough that the face has not gone anywhere. Only the pipeline keeps these;
/// the type itself stores no history.
pub const IR_BURST_WINDOW: usize = 3;

/// Mean brightness of the *immediate* surround, sampled in thin rings just
/// outside the face box. This is what a printed photo lights up: paper touching
/// the face reflects the emitter alongside it. A bright wall across the room is
/// deliberately not part of the measurement — the old whole-image top/bottom
/// bands made it a false rejection.
fn local_surround_bands(grey: &Grey, r: &crate::geometry::Rect) -> [Option<f32>; 3] {
    let thickness = (r.w * 0.20).max(4.0);
    let (x0, y0) = (r.x as i32, r.y as i32);
    let (x1, y1) = ((r.x + r.w) as i32, (r.y + r.h) as i32);
    let band = |bx0: i32, by0: i32, bx1: i32, by1: i32| -> Option<f32> {
        if bx0 < 0
            || by0 < 0
            || bx1 > grey.width as i32
            || by1 > grey.height as i32
            || bx1 <= bx0
            || by1 <= by0
        {
            return None; // a band that leaves the frame proves nothing
        }
        let (mean, _) = grey.region_stats(bx0 as u32, by0 as u32, bx1 as u32, by1 as u32);
        Some(mean)
    };
    let t = thickness as i32;
    [
        band(x0 - t, y0, x0, y1), // left
        band(x1, y0, x1 + t, y1), // right
        band(x0, y0 - t, x1, y0), // top
    ]
    // The bottom band is skipped on purpose: it is the user's shoulders and
    // torso, which are skin-bright in IR and would reject every real person.
}

fn band_mean(bands: &[Option<f32>; 3]) -> Option<f32> {
    let means: Vec<f32> = bands.iter().flatten().copied().collect();
    if means.is_empty() {
        None
    } else {
        Some(means.iter().sum::<f32>() / means.len() as f32)
    }
}

/// Percentile of the face-box brightness from a 256-bin histogram. Used to
/// compare the surround with bright skin instead of the box mean, which is
/// dragged down by hair, eyes and background inside the detector's rectangle.
fn region_percentile(grey: &Grey, r: &crate::geometry::Rect, q: f32) -> f32 {
    let (x0, y0) = (r.x.max(0.0) as u32, r.y.max(0.0) as u32);
    let (x1, y1) = ((r.x + r.w).max(0.0) as u32, (r.y + r.h).max(0.0) as u32);
    let mut hist = [0u32; 256];
    let mut n = 0u32;
    for y in y0.min(grey.height)..y1.min(grey.height) {
        for x in x0.min(grey.width)..x1.min(grey.width) {
            hist[grey.at(x, y) as usize] += 1;
            n += 1;
        }
    }
    if n == 0 {
        return 0.0;
    }
    let target = ((n as f32) * q.clamp(0.0, 1.0)).ceil() as u32;
    let mut seen = 0u32;
    for (value, count) in hist.iter().enumerate() {
        seen += *count;
        if seen >= target {
            return value as f32;
        }
    }
    255.0
}

/// The measurements the IR gate decides from. Public so `faceid probe` can
/// explain a rejection instead of leaving the user with a silent timeout.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IrMetrics {
    pub face_mean: f32,
    /// 90th percentile of the face box: the bright skin, not the hair, eyes
    /// and background that pull the mean down.
    pub face_p90: f32,
    pub hot: f32,
    pub surround: Option<f32>,
    /// Left, right and top surround means, in that order. Exposed so a
    /// rejection can be attributed to the side that caused it.
    pub bands: [Option<f32>; 3],
    /// Pixel-change fraction against the oldest frame in the burst.
    pub delta: Option<f32>,
}

impl IrMetrics {
    pub fn surround_ratio(&self) -> f32 {
        self.surround
            .map(|s| s / (self.face_mean + 1.0))
            .unwrap_or(0.0)
    }
}

/// Measure one IR frame without deciding. `history` is the same oldest-first
/// burst `ir_check_burst` uses.
pub fn ir_metrics(grey: &Grey, face: &Face, history: &[Grey]) -> IrMetrics {
    let r = face.rect.clamp(grey.width, grey.height);
    let (x0, y0) = (r.x as u32, r.y as u32);
    let (x1, y1) = ((r.x + r.w) as u32, (r.y + r.h) as u32);
    let (face_mean, hot) = grey.region_stats(x0, y0, x1, y1);
    let oldest = history.first().or_else(|| history.last());
    let bands = local_surround_bands(grey, &r);
    IrMetrics {
        face_mean,
        face_p90: region_percentile(grey, &r, 0.90),
        hot,
        surround: band_mean(&bands),
        bands,
        delta: oldest.map(|oldest| temporal_delta(grey, oldest)),
    }
}

/// IR presentation-attack check over a short burst.
///
/// `history` holds the frames seen *before* `grey`, oldest first, at most
/// [`IR_BURST_WINDOW`] of them. An empty history is the single-frame case.
pub fn ir_check_burst(grey: &Grey, face: &Face, history: &[Grey]) -> Liveness {
    if !fully_in_view(face, grey) {
        return Liveness::reject("partial-face", 0.0);
    }
    let metrics = ir_metrics(grey, face, history);
    if metrics.face_mean < 12.0 {
        return Liveness::reject("dark", 0.0);
    }
    // Paper reflects the IR strobe far more strongly than skin.
    if metrics.hot > 0.30 {
        return Liveness::reject("overexposed", 0.0);
    }

    // Paper touching a face lights up every side of the face box. A real
    // head can have a bright wall, lamp or hair on one side, so compare the
    // *dimmest* valid band with the bright skin (p90) rather than the box
    // mean: hair, eyes and background pull the mean down and made a normal
    // lit room look like a print. A photo border is at least as bright as
    // the brightest skin on every side.
    let bands: Vec<f32> = metrics.bands.iter().flatten().copied().collect();
    if !bands.is_empty() {
        let dimmest = bands.iter().copied().fold(f32::MAX, f32::min);
        if dimmest >= metrics.face_p90 * 0.95 {
            return Liveness::reject("lit-surround", 0.0);
        }
    }

    // Compare with the oldest frame in the window, not just the previous one.
    // A photo held on a stand is static across the whole window; a live head
    // is not, even when the person is trying to hold still.
    if let Some(delta) = metrics.delta
        && delta < 0.002
    {
        return Liveness::reject("static-frame", 0.0);
    }
    let score = (1.0 - metrics.hot - metrics.surround_ratio() * 0.25).clamp(0.0, 1.0);
    Liveness::accept(score)
}

/// Single-frame compatibility wrapper. The pipeline uses
/// [`ir_check_burst`] with the frames it already keeps for the match streak.
pub fn ir_check(grey: &Grey, face: &Face, previous: Option<&Grey>) -> Liveness {
    match previous {
        Some(prev) => ir_check_burst(grey, face, std::slice::from_ref(prev)),
        None => ir_check_burst(grey, face, &[]),
    }
}

pub fn rgb_check(grey: &Grey, face: &Face, previous: Option<&Grey>) -> Liveness {
    if !fully_in_view(face, grey) {
        return Liveness::reject("partial-face", 0.0);
    }
    let Some(prev) = previous else {
        return Liveness::accept(0.5);
    };
    let delta = temporal_delta(grey, prev);
    // A screen/photo is not perfectly static (compression, handshake), so the
    // threshold is low. The real protection is the 8-frame streak in pipeline.
    if delta < 0.004 {
        return Liveness::reject("static-frame", delta);
    }
    Liveness::accept(delta.min(1.0))
}

/// "Attention" in v1 is a head-pose gate from YuNet's five landmarks: the head
/// must face the screen. Eyes-open/gaze detection needs a dedicated eye model;
/// `AttentionModel` is the extension point for that (v2), and the config
/// documents that `attention=on` does not replace it.
pub fn attention(face: &Face, max_yaw_deg: f32, max_roll_deg: f32) -> Liveness {
    let (yaw, roll) = geometry::head_pose(face);
    if yaw.abs() > max_yaw_deg {
        return Liveness::reject("looking-away", yaw.abs());
    }
    if roll.abs() > max_roll_deg {
        return Liveness::reject("head-tilted", roll.abs());
    }
    Liveness::accept(1.0 - yaw.abs() / max_yaw_deg.max(1.0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::Rect;

    fn face() -> Face {
        Face {
            rect: Rect {
                x: 20.0,
                y: 20.0,
                w: 40.0,
                h: 40.0,
            },
            landmarks: [
                (30.0, 30.0),
                (50.0, 30.0),
                (40.0, 40.0),
                (32.0, 50.0),
                (48.0, 50.0),
            ],
            score: 0.9,
        }
    }

    #[test]
    fn temporal_delta_detects_change() {
        let a = Grey {
            width: 4,
            height: 4,
            data: vec![100; 16],
        };
        let mut b = a.clone();
        b.data[0] = 200;
        b.data[4] = 200;
        b.data[8] = 200;
        b.data[12] = 200;
        assert!(temporal_delta(&b, &a) > 0.0);
        assert_eq!(temporal_delta(&a, &a), 0.0);
    }

    #[test]
    fn partial_face_is_rejected() {
        let mut g = Grey {
            width: 60,
            height: 60,
            data: vec![100; 3600],
        };
        let mut f = face();
        f.rect.x = 55.0; // runs off the right edge
        assert!(!fully_in_view(&f, &g));
        f.rect.x = 5.0;
        assert!(fully_in_view(&f, &g));
        // Landmarks below the bottom edge are refused too.
        g.data.fill(0);
        assert!(ir_check(&g, &f, None).reason == "dark");
    }

    #[test]
    fn lit_surround_and_overexposure_are_rejected() {
        let f = face();
        // Everything bright: surround lit like the face, as with a print.
        let g = Grey {
            width: 80,
            height: 80,
            data: vec![180; 6400],
        };
        assert_eq!(ir_check(&g, &f, None).reason, "lit-surround");
        // Face saturated, background dark.
        let mut g = Grey {
            width: 80,
            height: 80,
            data: vec![5; 6400],
        };
        for y in 20..60 {
            for x in 20..60 {
                g.data[y * 80 + x] = 255;
            }
        }
        assert_eq!(ir_check(&g, &f, None).reason, "overexposed");
    }

    /// A dim room, a lit face, dark pixels immediately around it, and a bright
    /// wall far away. This used to be rejected when the whole top/bottom bands
    /// were compared with the face; only the immediate surround matters.
    fn ir_scene() -> Grey {
        let mut g = Grey {
            width: 80,
            height: 80,
            data: vec![5; 6400],
        };
        for y in 20..60 {
            for x in 20..60 {
                g.data[y * 80 + x] = 120;
            }
        }
        // A sunlit wall at the frame edge, outside the surround rings.
        for y in 0..80 {
            for x in 0..12 {
                g.data[y * 80 + x] = 250;
            }
        }
        for y in 70..80 {
            for x in 0..80 {
                g.data[y * 80 + x] = 250;
            }
        }
        g
    }

    #[test]
    fn distant_bright_wall_is_not_a_lit_surround() {
        let g = ir_scene();
        let l = ir_check(&g, &face(), None);
        assert_eq!(
            l.reason, "ok",
            "a wall across the room must not reject a real head"
        );
    }

    #[test]
    fn paper_ring_still_reads_as_lit_surround() {
        let mut g = Grey {
            width: 80,
            height: 80,
            data: vec![5; 6400],
        };
        for y in 12..68 {
            for x in 12..68 {
                g.data[y * 80 + x] = 150;
            }
        }
        assert_eq!(ir_check(&g, &face(), None).reason, "lit-surround");
    }

    /// A real person in a lit room: bright wall or hair on one side, dark
    /// above the head. The old mean-of-bands test rejected this every frame
    /// and the lock screen never opened. Only paper on *every* side of the
    /// face, at least as bright as the skin, is a print.
    #[test]
    fn a_bright_wall_on_one_side_is_not_a_print() {
        let mut g = Grey {
            width: 120,
            height: 120,
            data: vec![8; 14_400],
        };
        // Face box 30..90, with a bright skin patch and dark hair/eyes.
        for y in 30..90 {
            for x in 30..90 {
                g.data[y * 120 + x] = 60;
            }
        }
        for y in 45..80 {
            for x in 45..80 {
                g.data[y * 120 + x] = 140;
            }
        }
        // A wall right behind the head on the left and right; the band above
        // the head stays dark.
        for y in 30..90 {
            for x in 10..30 {
                g.data[y * 120 + x] = 120;
            }
        }
        for y in 30..90 {
            for x in 90..110 {
                g.data[y * 120 + x] = 120;
            }
        }
        let f = Face {
            rect: Rect {
                x: 30.0,
                y: 30.0,
                w: 60.0,
                h: 60.0,
            },
            landmarks: [
                (48.0, 54.0),
                (72.0, 54.0),
                (60.0, 66.0),
                (54.0, 78.0),
                (66.0, 78.0),
            ],
            score: 0.9,
        };
        let l = ir_check(&g, &f, None);
        assert_eq!(l.reason, "ok", "one lit side must not reject a live face");
    }

    #[test]
    fn face_percentile_separates_skin_from_hair_and_background() {
        let mut g = Grey {
            width: 100,
            height: 100,
            data: vec![10; 10_000],
        };
        for y in 20..80 {
            for x in 20..80 {
                g.data[y * 100 + x] = 60;
            }
        }
        for y in 30..70 {
            for x in 30..70 {
                g.data[y * 100 + x] = 150;
            }
        }
        let r = Rect {
            x: 20.0,
            y: 20.0,
            w: 60.0,
            h: 60.0,
        };
        assert!(region_percentile(&g, &r, 0.90) > 140.0);
        assert!(region_percentile(&g, &r, 0.50) < 100.0);
    }

    #[test]
    fn burst_window_detects_motion_that_one_frame_pair_misses() {
        let g = ir_scene();
        // The previous frame differs only in a small patch, below the single
        // pair threshold but above zero when the whole window is compared.
        let mut prev = g.clone();
        for x in 20..30 {
            prev.data[40 * 80 + x] = 60;
        }
        assert_eq!(ir_check(&g, &face(), Some(&prev)).reason, "static-frame");
        let mut older = g.clone();
        for y in 20..40 {
            for x in 20..40 {
                older.data[y * 80 + x] = 60;
            }
        }
        let history = [older, prev];
        assert_eq!(ir_check_burst(&g, &face(), &history).reason, "ok");
    }

    #[test]
    fn attention_gate() {
        let mut f = face();
        assert!(attention(&f, 25.0, 20.0).live);
        f.landmarks[2] = (60.0, 40.0); // nose far to the right
        assert!(!attention(&f, 25.0, 20.0).live);
    }
}
