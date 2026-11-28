//! A tiny braille preview of where the face is during enrollment.
//!
//! Enrollment is the one mode that runs with a person watching, and it has to
//! work over a TTY with no graphical preview. The scanner sends the face box
//! in permille of the frame; this module turns it into three lines of braille
//! cells (24×12 dots). It is guidance only — nothing here affects a verdict.

/// Dot columns and rows in the preview.
const COLS: usize = 24;
const ROWS: usize = 12;
const CELL_COLS: usize = COLS / 2;
const CELL_ROWS: usize = ROWS / 4;
const BLANK: char = '\u{2800}';

/// Braille bit for the dot at (x, y) within a 2×4 cell.
const BITS: [[u8; 4]; 2] = [[0x01, 0x02, 0x04, 0x40], [0x08, 0x10, 0x20, 0x80]];

/// Sample and mirror a small region of the enrollment frame for local
/// guidance. The result is emitted to the enrollment caller and never saved.
pub fn frame(grey: &crate::frame::Grey, face: Option<crate::geometry::Rect>) -> Vec<String> {
    let (width, height) = (grey.width as f32, grey.height as f32);
    let (x, y, w, h) = match face {
        Some(rect) => {
            let side = (rect.w.max(rect.h) * 1.9).min(width);
            let tall = (side * 0.775).min(height);
            (
                (rect.x + (rect.w - side) * 0.5).clamp(0.0, width - side),
                (rect.y + (rect.h - tall) * 0.5).clamp(0.0, height - tall),
                side,
                tall,
            )
        }
        None => (0.0, 0.0, width, height),
    };
    let mut values = [[0.0; 60]; 48];
    for (dy, row) in values.iter_mut().enumerate() {
        for (dx, value) in row.iter_mut().enumerate() {
            *value = grey.sample(
                x + w * (59.5 - dx as f32) / 60.0,
                y + h * (dy as f32 + 0.5) / 48.0,
            );
        }
    }
    let threshold = (values.iter().flatten().sum::<f32>() / (60.0 * 48.0)).max(12.0);
    (0..12)
        .map(|cy| {
            (0..30)
                .map(|cx| {
                    let mut mask = 0u32;
                    for (dx, column) in BITS.iter().enumerate() {
                        for (dy, bit) in column.iter().enumerate() {
                            if values[4 * cy + dy][2 * cx + dx] > threshold {
                                mask |= u32::from(*bit);
                            }
                        }
                    }
                    char::from_u32(0x2800 + mask).unwrap_or(BLANK)
                })
                .collect()
        })
        .collect()
}

/// Render the face box (permille of the frame) as three braille lines.
/// A zero-sized box, or one entirely outside the frame, renders blank.
pub fn braille(x: u32, y: u32, w: u32, h: u32) -> [String; CELL_ROWS] {
    let mut dots = [[false; COLS]; ROWS];
    // Inclusive start, exclusive end, so a full frame covers the last dot.
    let left = (x.min(1000) as usize * COLS / 1000).min(COLS - 1);
    let right = (x.saturating_add(w).min(1000) as usize * COLS / 1000).min(COLS);
    let top = (y.min(1000) as usize * ROWS / 1000).min(ROWS - 1);
    let bottom = (y.saturating_add(h).min(1000) as usize * ROWS / 1000).min(ROWS);
    if right > left && bottom > top {
        for row in [top, bottom - 1] {
            for dot in &mut dots[row][left..right] {
                *dot = true;
            }
        }
        for row in &mut dots[top..bottom] {
            row[left] = true;
            row[right - 1] = true;
        }
    } else if x < 1000 && y < 1000 && w > 0 && h > 0 {
        // A face smaller than one dot still gets one dot, so the preview
        // never looks like "no face" while the scanner sees one.
        dots[top.min(ROWS - 1)][left.min(COLS - 1)] = true;
    }

    let mut lines = [String::new(), String::new(), String::new()];
    for (line, row_base) in lines.iter_mut().zip((0..ROWS).step_by(4)) {
        for cell in 0..CELL_COLS {
            let mut bits = 0u8;
            for (dx, column) in BITS.iter().enumerate() {
                for (dy, bit) in column.iter().enumerate() {
                    if dots[row_base + dy][cell * 2 + dx] {
                        bits |= bit;
                    }
                }
            }
            line.push(char::from_u32(0x2800 + bits as u32).unwrap_or(BLANK));
        }
    }
    lines
}

/// Convert a pixel box to permille of the frame, clamped to a protocol-valid
/// box (x/y ≤ 999, w/h ≥ 1). An empty box returns zeros.
pub fn permille(
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    frame_w: u32,
    frame_h: u32,
) -> (u32, u32, u32, u32) {
    if frame_w == 0 || frame_h == 0 || w <= 0.0 || h <= 0.0 {
        return (0, 0, 0, 0);
    }
    let px = |v: f32, size: u32| -> u32 {
        ((v.max(0.0) / size as f32) * 1000.0)
            .round()
            .clamp(0.0, 1000.0) as u32
    };
    let x = px(x, frame_w).min(999);
    let y = px(y, frame_h).min(999);
    let w = px(w, frame_w).max(1).min(1000 - x);
    let h = px(h, frame_h).max(1).min(1000 - y);
    (x, y, w, h)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enrollment_preview_is_a_bounded_braille_grid() {
        let grey = crate::frame::Grey {
            width: 2,
            height: 2,
            data: vec![0, 0, 200, 200],
        };
        let output = frame(&grey, None);
        assert_eq!(output.len(), 12);
        assert!(output.iter().all(|line| line.chars().count() == 30));
        assert!(output.iter().any(|line| line.chars().any(|c| c != BLANK)));
        assert!(
            output
                .iter()
                .all(|line| line.chars().all(|c| ('\u{2800}'..='\u{28ff}').contains(&c)))
        );
    }

    fn dot_count(line: &str) -> usize {
        line.chars().filter(|c| *c != BLANK).count()
    }

    #[test]
    fn a_centred_face_lands_in_the_middle() {
        let lines = braille(400, 300, 200, 400);
        assert_eq!(lines.len(), 3);
        assert!(lines.iter().all(|l| l.chars().count() == CELL_COLS));
        // The box spans the middle two lines, not the bottom.
        assert!(dot_count(&lines[0]) > 0);
        assert!(dot_count(&lines[1]) > 0);
        assert_eq!(dot_count(&lines[2]), 0);
        let first_dot = lines[0].chars().position(|c| c != BLANK).unwrap();
        assert!((4..8).contains(&first_dot), "first dot at {first_dot}");
    }

    #[test]
    fn a_full_frame_draws_the_border() {
        let lines = braille(0, 0, 1000, 1000);
        assert!(lines.iter().all(|l| dot_count(l) > 0));
        assert_eq!(dot_count(&lines[1]), 2, "only the left and right edges");
    }

    #[test]
    fn a_tiny_face_still_gets_one_dot() {
        let lines = braille(500, 500, 1, 1);
        assert_eq!(lines.iter().map(|l| dot_count(l)).sum::<usize>(), 1);
    }

    #[test]
    fn an_empty_box_is_blank() {
        let lines = braille(0, 0, 0, 0);
        assert!(lines.iter().all(|l| dot_count(l) == 0));
    }

    #[test]
    fn out_of_range_values_are_clamped() {
        let lines = braille(2000, 2000, 2000, 2000);
        assert!(lines.iter().all(|l| l.chars().count() == CELL_COLS));
    }

    #[test]
    fn pixel_boxes_become_protocol_valid_permille() {
        assert_eq!(
            permille(320.0, 240.0, 160.0, 240.0, 640, 480),
            (500, 500, 250, 500)
        );
        assert_eq!(
            permille(0.0, 0.0, 640.0, 480.0, 640, 480),
            (0, 0, 1000, 1000)
        );
        assert_eq!(permille(-10.0, -10.0, 10.0, 10.0, 640, 480), (0, 0, 16, 21));
        assert_eq!(permille(0.0, 0.0, 0.0, 0.0, 640, 480), (0, 0, 0, 0));
        let edge = permille(700.0, 0.0, 100.0, 100.0, 640, 480);
        assert!(edge.0 <= 999 && edge.1 <= 999 && edge.2 >= 1 && edge.3 >= 1);
        assert_eq!(permille(0.0, 0.0, 10.0, 10.0, 0, 0), (0, 0, 0, 0));
    }
}
