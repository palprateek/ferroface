//! Offline translation of the original omaFace appearance scorer.
//! `engine/omafaze-engine.cpp` is the behavior reference.

pub type Embedding = [f32; 128];
const TOP: usize = 5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Camera {
    Ir,
    Rgb,
}

/// Samples from one enrollment, in gallery order. Names are not group IDs.
pub struct Appearance<'a> {
    pub camera: Camera,
    pub samples: &'a [Embedding],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Match {
    pub score: f64,
    /// Index of the winning appearance in the original (unfiltered) slice.
    pub appearance: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NonFiniteScore;

/// Compare only appearances from this camera. Empty appearances, which the
/// original loader drops, do not participate. This is a score, not an auth
/// decision: the caller owns filtering, liveness and thresholds.
pub fn best_match(
    gallery: &[Appearance<'_>],
    camera: Camera,
    probe: &Embedding,
) -> Result<Match, NonFiniteScore> {
    if probe.iter().any(|value| !value.is_finite()) {
        return Err(NonFiniteScore);
    }
    let mut best = Match {
        score: -1.0,
        appearance: None,
    };

    for (index, appearance) in gallery.iter().enumerate() {
        if appearance.camera != camera || appearance.samples.is_empty() {
            continue;
        }
        let mut top = [f32::NEG_INFINITY; TOP];
        for sample in appearance.samples {
            // Original matrix multiplication produces float rows; the mean
            // then accumulates those rounded scores in double precision.
            let score = sample
                .iter()
                .zip(probe)
                .map(|(&x, &y)| f64::from(x) * f64::from(y))
                .sum::<f64>() as f32;
            if !score.is_finite() {
                return Err(NonFiniteScore);
            }
            if let Some(at) = top.iter().position(|&old| score > old) {
                top.copy_within(at..TOP - 1, at + 1);
                top[at] = score;
            }
        }
        let n = appearance.samples.len().min(TOP);
        let mean = top[..n].iter().copied().map(f64::from).sum::<f64>() / n as f64;
        // Strict comparison keeps the earliest appearance on a tie and
        // preserves the original -1 sentinel when nothing beats it.
        if mean > best.score {
            best = Match {
                score: mean,
                appearance: Some(index),
            };
        }
    }
    Ok(best)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn axis(x: f32) -> Embedding {
        let mut v = [0.0; 128];
        v[0] = x;
        v[1] = (1.0 - x * x).sqrt();
        v
    }

    #[test]
    fn one_outlier_does_not_define_an_appearance() -> Result<(), NonFiniteScore> {
        let single_high = [axis(0.75), axis(0.5), axis(0.5), axis(0.5), axis(0.5)];
        let consistent = [axis(0.625); 5];
        let gallery = [
            Appearance {
                camera: Camera::Ir,
                samples: &single_high,
            },
            Appearance {
                camera: Camera::Ir,
                samples: &consistent,
            },
        ];
        assert_eq!(
            best_match(&gallery, Camera::Ir, &axis(1.0))?,
            Match {
                score: 0.625,
                appearance: Some(1),
            }
        );
        Ok(())
    }

    #[test]
    fn lanes_empty_groups_and_ties_keep_original_index() -> Result<(), NonFiniteScore> {
        let samples = [axis(0.5), axis(0.75)];
        let gallery = [
            Appearance {
                camera: Camera::Rgb,
                samples: &[axis(1.0)],
            },
            Appearance {
                camera: Camera::Ir,
                samples: &[],
            },
            Appearance {
                camera: Camera::Ir,
                samples: &samples,
            },
            Appearance {
                camera: Camera::Ir,
                samples: &samples,
            },
        ];
        assert_eq!(
            best_match(&gallery, Camera::Ir, &axis(1.0))?,
            Match {
                score: 0.625,
                appearance: Some(2),
            }
        );
        assert_eq!(
            best_match(&gallery, Camera::Rgb, &axis(1.0))?.appearance,
            Some(0)
        );
        Ok(())
    }

    #[test]
    fn no_winner_and_non_finite_inputs() -> Result<(), NonFiniteScore> {
        let gallery = [Appearance {
            camera: Camera::Ir,
            samples: &[axis(-1.0)],
        }];
        for (camera, gallery) in [(Camera::Ir, &gallery[..]), (Camera::Rgb, &gallery[..])] {
            assert_eq!(
                best_match(gallery, camera, &axis(1.0))?,
                Match {
                    score: -1.0,
                    appearance: None,
                }
            );
        }
        let invalid = [Appearance {
            camera: Camera::Ir,
            samples: &[[f32::NAN; 128]],
        }];
        assert_eq!(
            best_match(&invalid, Camera::Ir, &axis(1.0)),
            Err(NonFiniteScore)
        );
        assert_eq!(
            best_match(&[], Camera::Ir, &[f32::INFINITY; 128]),
            Err(NonFiniteScore)
        );
        Ok(())
    }
}
