//! Second eyelid signal for isolated RGB experiments. Reuse the donor's
//! face-mesh model and existing EAR floor rather than tuning on these samples.

use faceid_core::attention::{AttentionModel, AttentionSignals, SUMS};
use faceid_core::frame::Grey;
use faceid_core::geometry::{Face as MeshFace, Rect};
use omafaze_original_frame::Frame;
use omafaze_original_recognition::Face;
use ort::environment::Environment;
use std::path::Path;

const PINNED_SUMS: &str = include_str!("../../../packaging/models/SHA256SUMS.attention");
const EAR_FLOOR: f32 = 0.17;
const CONFIDENCE_FLOOR: f32 = 0.5;

pub struct MeshEyes(AttentionModel);

impl MeshEyes {
    pub fn open(env: &Environment, dir: &Path) -> Option<Self> {
        if std::fs::read_to_string(dir.join(SUMS)).ok()?.trim() != PINNED_SUMS.trim() {
            return None;
        }
        AttentionModel::open(env, dir).map(Self)
    }

    pub fn confirms(&mut self, frame: &Frame, face: &Face) -> bool {
        let (width, height) = frame.size();
        let [x, y, w, h] = face.bounds;
        self.0
            .analyze(
                &Grey {
                    width: width as u32,
                    height: height as u32,
                    data: frame.grey().to_vec(),
                },
                &MeshFace {
                    rect: Rect { x, y, w, h },
                    landmarks: face.landmarks.map(|[x, y]| (x, y)),
                    score: face.score,
                },
            )
            .is_ok_and(confident_open)
    }
}

fn confident_open(signals: AttentionSignals) -> bool {
    (CONFIDENCE_FLOOR..=1.0).contains(&signals.confidence)
        && signals.ear.is_finite()
        && signals.ear >= EAR_FLOOR
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uncertain_or_closed_eye_readings_never_confirm() {
        let at = |ear, confidence| AttentionSignals {
            ear,
            confidence,
            gaze: None,
        };
        assert!(confident_open(at(EAR_FLOOR, CONFIDENCE_FLOOR)));
        assert!(!confident_open(at(EAR_FLOOR.next_down(), 1.0)));
        assert!(!confident_open(at(0.3, CONFIDENCE_FLOOR.next_down())));
        assert!(!confident_open(at(f32::NAN, 1.0)));
        assert!(!confident_open(at(0.3, f32::NAN)));
    }
}
