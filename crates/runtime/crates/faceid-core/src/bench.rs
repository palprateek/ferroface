//! Verification metrics for a set of embeddings.
//!
//! The harness is deliberately small: it compares every pair of embeddings
//! within an identity (genuine) and across identities (impostor), then reports
//! EER, TAR at a fixed FAR, and the extreme scores. No model or image code
//! lives here, so the arithmetic is unit-tested without ONNX or a camera.

/// Genuine and impostor pair scores, both in cosine similarity.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Pairs {
    pub genuine: Vec<f32>,
    pub impostor: Vec<f32>,
}

impl Pairs {
    /// All within-identity pairs are genuine, all cross-identity pairs are
    /// impostors. An identity with fewer than two embeddings contributes no
    /// genuine pair; it still contributes impostors against everyone else.
    pub fn from_embeddings(embeddings: &[(String, Vec<f32>)]) -> Self {
        let mut pairs = Self::default();
        for i in 0..embeddings.len() {
            for j in (i + 1)..embeddings.len() {
                let score = crate::geometry::cosine(&embeddings[i].1, &embeddings[j].1);
                if embeddings[i].0 == embeddings[j].0 {
                    pairs.genuine.push(score);
                } else {
                    pairs.impostor.push(score);
                }
            }
        }
        pairs
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Report {
    /// Equal error rate: the point where FAR and FRR cross, 0..1.
    pub eer: f32,
    /// The threshold at that point.
    pub eer_threshold: f32,
    /// True-accept rate at a false-accept rate of 1e-3.
    pub tar_at_far_1e3: f32,
    /// The threshold used for that TAR.
    pub tar_threshold: f32,
    pub far_at_tar: f32,
    pub max_impostor: Option<f32>,
    pub min_genuine: Option<f32>,
    pub genuine_pairs: usize,
    pub impostor_pairs: usize,
}

/// Accept when `score >= threshold`.
pub fn report(pairs: &Pairs) -> Report {
    let mut genuine = pairs.genuine.clone();
    let mut impostor = pairs.impostor.clone();
    genuine.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    impostor.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    // A metric needs both sides; with one missing, report zeroes rather than
    // inventing a perfect TAR from an empty denominator.
    if genuine.is_empty() || impostor.is_empty() {
        return Report {
            eer: 0.0,
            eer_threshold: 0.0,
            tar_at_far_1e3: 0.0,
            tar_threshold: 0.0,
            far_at_tar: 0.0,
            max_impostor: impostor.last().copied(),
            min_genuine: genuine.first().copied(),
            genuine_pairs: genuine.len(),
            impostor_pairs: impostor.len(),
        };
    }

    let mut candidates: Vec<f32> = genuine.iter().chain(impostor.iter()).copied().collect();
    candidates.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    candidates.dedup();
    candidates.push(f32::INFINITY);

    let far = |t: f32| rate_above(&impostor, t);
    let frr = |t: f32| rate_below(&genuine, t);

    let mut eer = 1.0f32;
    let mut eer_threshold = f32::INFINITY;
    let mut best_gap = f32::INFINITY;
    for &t in &candidates {
        let f = far(t);
        let r = frr(t);
        let gap = (f - r).abs();
        if gap < best_gap {
            best_gap = gap;
            eer = (f + r) / 2.0;
            eer_threshold = t;
        }
    }

    // TAR at FAR <= 1e-3: take the candidate with the best TAR among those
    // that satisfy the FAR budget (ties prefer the lower threshold).
    let mut tar = 0.0f32;
    let mut tar_threshold = f32::INFINITY;
    let mut far_at_tar = 0.0f32;
    for &t in &candidates {
        let f = far(t);
        if f > 1e-3 {
            continue;
        }
        let t_accept = 1.0 - frr(t);
        if t_accept > tar || (t_accept == tar && t < tar_threshold) {
            tar = t_accept;
            tar_threshold = t;
            far_at_tar = f;
        }
    }

    Report {
        eer,
        eer_threshold,
        tar_at_far_1e3: tar,
        tar_threshold,
        far_at_tar,
        max_impostor: impostor.last().copied(),
        min_genuine: genuine.first().copied(),
        genuine_pairs: genuine.len(),
        impostor_pairs: impostor.len(),
    }
}

/// Fraction of `sorted` at or above `t`.
fn rate_above(sorted: &[f32], t: f32) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    let n = sorted.partition_point(|v| *v < t);
    (sorted.len() - n) as f32 / sorted.len() as f32
}

/// FAR and TAR when accepting at `threshold` (score >= threshold). Unlike the
/// EER point, this answers the only question a shipped config asks: what
/// happens at the threshold users actually run?
pub fn rates_at(pairs: &Pairs, threshold: f32) -> (f32, f32) {
    let rate = |scores: &[f32]| {
        if scores.is_empty() {
            return 0.0;
        }
        scores.iter().filter(|s| **s >= threshold).count() as f32 / scores.len() as f32
    };
    (rate(&pairs.impostor), rate(&pairs.genuine))
}

/// Fraction of `sorted` below `t`.
fn rate_below(sorted: &[f32], t: f32) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    sorted.partition_point(|v| *v < t) as f32 / sorted.len() as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pairs(genuine: &[f32], impostor: &[f32]) -> Pairs {
        Pairs {
            genuine: genuine.to_vec(),
            impostor: impostor.to_vec(),
        }
    }

    #[test]
    fn perfect_separation_has_zero_eer_and_full_tar() {
        let r = report(&pairs(&[0.8, 0.9, 0.85], &[0.1, 0.2, 0.05]));
        assert!(r.eer < 1e-6, "eer {}", r.eer);
        assert!((r.tar_at_far_1e3 - 1.0).abs() < 1e-6);
        assert_eq!(r.max_impostor, Some(0.2));
        assert_eq!(r.min_genuine, Some(0.8));
    }

    #[test]
    fn overlapping_distributions_have_a_middling_eer() {
        let r = report(&pairs(&[0.4, 0.5, 0.6, 0.7], &[0.3, 0.4, 0.5, 0.6]));
        assert!(r.eer > 0.2 && r.eer < 0.4, "eer {}", r.eer);
        assert!(r.tar_at_far_1e3 <= 1.0);
    }

    #[test]
    fn identical_scores_are_the_worst_case() {
        let r = report(&pairs(&[0.5; 4], &[0.5; 4]));
        assert!((r.eer - 0.5).abs() < 1e-6, "eer {}", r.eer);
    }

    #[test]
    fn far_budget_is_respected() {
        let mut impostor = vec![0.1f32; 1000];
        impostor[999] = 0.9;
        let r = report(&pairs(&[0.8, 0.85], &impostor));
        assert!(r.far_at_tar <= 1e-3 + 1e-6, "far {}", r.far_at_tar);
        // One impostor in a thousand is exactly the budget; accepting at 0.9
        // would be 1e-3, so both genuine scores can pass.
        assert!(
            (r.tar_at_far_1e3 - 1.0).abs() < 1e-6,
            "tar {}",
            r.tar_at_far_1e3
        );
    }

    #[test]
    fn pairs_group_by_identity() {
        let e = vec![
            ("a".to_string(), vec![1.0, 0.0]),
            ("a".to_string(), vec![0.9, 0.1]),
            ("b".to_string(), vec![0.0, 1.0]),
        ];
        let p = Pairs::from_embeddings(&e);
        assert_eq!(p.genuine.len(), 1);
        assert_eq!(p.impostor.len(), 2);
        assert!(p.impostor.iter().all(|s| *s < 0.2));
    }

    #[test]
    fn shipped_threshold_rates_match_the_pair_counts() {
        let p = pairs(&[0.9, 0.6, 0.5], &[0.4, 0.7]);
        let (far, tar) = rates_at(&p, 0.55);
        assert!((far - 0.5).abs() < 1e-6, "far {far}");
        assert!((tar - 2.0 / 3.0).abs() < 1e-6, "tar {tar}");
        let (far, tar) = rates_at(&Pairs::default(), 0.55);
        assert_eq!((far, tar), (0.0, 0.0));
    }

    #[test]
    fn empty_input_does_not_panic() {
        let r = report(&Pairs::default());
        assert_eq!(r.genuine_pairs, 0);
        assert_eq!(r.max_impostor, None);
        assert_eq!(r.tar_at_far_1e3, 0.0);
    }
}
