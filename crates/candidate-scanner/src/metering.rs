//! IR exposure policy adapted from `Camera` in omaFace at 3da6ed3 (MIT).
//! Feed only usable frames during verification or enrollment. Metering
//! observations are independent of whether a detection can authenticate.

use faceid_core::meter::{ProductRoi, RoiRect};
use omaface_original_frame::Frame;

const HOLD: u32 = 18;

pub(super) struct Exposure {
    control: ProductRoi,
    plan: Plan,
}

impl Exposure {
    pub(super) fn new(mut control: ProductRoi, width: u32, height: u32) -> Option<Self> {
        let plan = Plan::new(width, height, control.region().unwrap_or_default());
        control
            .set_region(plan.metered)
            .then_some(Self { control, plan })
    }

    pub(super) fn update(&mut self, frame: &Frame, face: Option<[f32; 4]>) -> bool {
        let Some(wanted) = self.plan.observe(frame, face) else {
            return true;
        };
        if !self.control.set_region(wanted) {
            return false;
        }
        self.plan.metered = wanted;
        true
    }
}

struct Plan {
    full: RoiRect,
    metered: RoiRect,
    whole: bool,
    missing: u32,
    face_level: f64,
}

impl Plan {
    fn new(width: u32, height: u32, previous: RoiRect) -> Self {
        let full = RoiRect {
            width,
            height,
            ..RoiRect::default()
        };
        let metered = if area(previous) >= 48 * 48 && intersect(previous, full) == previous {
            previous
        } else {
            search_region(full, false)
        };
        Self {
            full,
            metered,
            whole: previous == full,
            missing: 0,
            face_level: 0.0,
        }
    }

    fn observe(&mut self, frame: &Frame, face: Option<[f32; 4]>) -> Option<RoiRect> {
        if let Some(bounds) = face {
            let [left, top, width, height] = bounds.map(f32::round_ties_even);
            let face = RoiRect {
                left: left as i32,
                top: top as i32,
                width: width as u32,
                height: height as u32,
            };
            let seen = intersect(face, self.full);
            self.missing = 0;
            self.face_level = mean(frame, seen);
            if self.whole || area(seen) < 64 {
                return None;
            }
            let overlap = area(intersect(face, self.metered)) as f64;
            return (overlap < 0.6 * area(face) as f64
                || area(self.metered) > area(face).saturating_mul(3))
            .then_some(seen);
        }

        self.missing += 1;
        if !self.whole && self.missing == 4 && self.face_level >= 200.0 {
            self.whole = true;
            return Some(self.full);
        }
        if !self.missing.is_multiple_of(HOLD) || (self.whole && self.missing < 2 * HOLD) {
            return None;
        }
        self.whole = false;
        Some(search_region(
            self.full,
            !self.missing.is_multiple_of(2 * HOLD),
        ))
    }
}

fn search_region(full: RoiRect, lower: bool) -> RoiRect {
    RoiRect {
        left: (full.width / 4) as i32,
        top: (u64::from(full.height) * (if lower { 2 } else { 1 }) / 5) as i32,
        width: full.width / 2,
        height: (u64::from(full.height) * 3 / 5) as u32,
    }
}

fn area(rect: RoiRect) -> u64 {
    u64::from(rect.width) * u64::from(rect.height)
}

fn intersect(a: RoiRect, b: RoiRect) -> RoiRect {
    let left = a.left.max(b.left);
    let top = a.top.max(b.top);
    let right =
        (i64::from(a.left) + i64::from(a.width)).min(i64::from(b.left) + i64::from(b.width));
    let bottom =
        (i64::from(a.top) + i64::from(a.height)).min(i64::from(b.top) + i64::from(b.height));
    RoiRect {
        left,
        top,
        width: (right - i64::from(left)).max(0) as u32,
        height: (bottom - i64::from(top)).max(0) as u32,
    }
}

fn mean(frame: &Frame, rect: RoiRect) -> f64 {
    let (stride, height) = frame.size();
    let rect = intersect(
        rect,
        RoiRect {
            width: stride as u32,
            height: height as u32,
            ..RoiRect::default()
        },
    );
    if area(rect) == 0 {
        return 0.0;
    }
    let left = rect.left as usize;
    let top = rect.top as usize;
    let width = rect.width as usize;
    let sum: u64 = (top..top + rect.height as usize)
        .flat_map(|y| &frame.grey()[y * stride + left..y * stride + left + width])
        .map(|&pixel| u64::from(pixel))
        .sum();
    sum as f64 / area(rect) as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fmt::Write as _;
    use std::io::Write as _;
    use std::process::{Command, Stdio};

    #[test]
    #[ignore = "requires the extracted C++ camera oracle; run verify.sh"]
    fn matches_original_camera_policy() {
        const WIDTH: usize = 320;
        const HEIGHT: usize = 241;
        let mut input = String::new();
        let mut expected = String::new();
        for previous in [
            RoiRect::default(),
            RoiRect {
                left: 1,
                top: 1,
                width: 1,
                height: 1,
            },
            RoiRect {
                left: 300,
                top: 40,
                width: 50,
                height: 50,
            },
            RoiRect {
                left: 80,
                top: 20,
                width: 120,
                height: 120,
            },
            RoiRect {
                left: 0,
                top: 0,
                width: WIDTH as u32,
                height: HEIGHT as u32,
            },
        ] {
            let mut plan = Plan::new(WIDTH as u32, HEIGHT as u32, previous);
            writeln!(
                input,
                "reset {} {} {} {}",
                previous.left, previous.top, previous.width, previous.height
            )
            .unwrap();
            write_region(&mut expected, Some(plan.metered));
            for (bounds, brightness, misses) in [
                ([-1.5, 23.5, 81.5, 103.5], 200, 4),
                ([28.0, 30.0, 100.0, 100.0], 240, 36),
                ([28.0, 30.0, 100.0, 100.0], 199, 54),
                ([14.0, 13.0, 100.0, 100.0], 245, 1),
                ([155.0, 13.0, 100.0, 100.0], 245, 18),
                ([318.0, 239.0, 100.0, 100.0], 245, 18),
            ] {
                let [x, y, w, h] = bounds;
                writeln!(input, "face {x} {y} {w} {h} {brightness}").unwrap();
                let mut bgr = vec![32; WIDTH * HEIGHT * 3];
                for row in bgr.as_chunks_mut::<{ WIDTH * 3 }>().0 {
                    row[..WIDTH / 2 * 3].fill(brightness);
                }
                let frame = Frame::from_bgr(WIDTH, HEIGHT, bgr).unwrap();
                for observation in
                    std::iter::once(Some(bounds)).chain(std::iter::repeat_n(None, misses))
                {
                    if observation.is_none() {
                        writeln!(input, "missing").unwrap();
                    }
                    let region = plan.observe(&frame, observation);
                    if let Some(region) = region {
                        plan.metered = region;
                    }
                    write_region(&mut expected, region);
                }
            }
        }
        let mut oracle = Command::new(std::env::var_os("OMAFACE_ROI_REFERENCE").unwrap())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        oracle
            .stdin
            .take()
            .unwrap()
            .write_all(input.as_bytes())
            .unwrap();
        let output = oracle.wait_with_output().unwrap();
        assert!(output.status.success());
        let actual = String::from_utf8(output.stdout).unwrap();
        assert_eq!(actual.lines().count(), expected.lines().count());
        for (index, ((observation, actual), expected)) in input
            .lines()
            .zip(actual.lines())
            .zip(expected.lines())
            .enumerate()
        {
            assert_eq!(actual, expected, "step {}: {observation}", index + 1);
        }
        println!("{} C++/Rust metering steps matched", actual.lines().count());
    }

    fn write_region(output: &mut String, region: Option<RoiRect>) {
        if let Some(RoiRect {
            left,
            top,
            width,
            height,
        }) = region
        {
            writeln!(output, "{left} {top} {width} {height}").unwrap();
        } else {
            writeln!(output, "-").unwrap();
        }
    }
}
