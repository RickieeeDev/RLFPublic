//! Categorical distribution over discrete actions, from logits.

use rlf_common::{CompSum, Rng};

/// out = log_softmax(z) for one row: z - (max + ln Σ exp(z - max)). Subtracting the max keeps every
/// exp in (0, 1], and the sum is compensated, so this is accurate for any logit range.
pub fn log_softmax(z: &[f32], out: &mut [f32]) {
    let m = z.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut s = CompSum::default();
    for &v in z {
        s.add((v - m).exp());
    }
    let lse = m + s.value().ln();
    for (o, &v) in out.iter_mut().zip(z) {
        *o = v - lse;
    }
}

/// Entropy −Σ p log p of a row of log-probabilities
pub fn entropy(logp: &[f32]) -> f32 {
    let mut h = CompSum::default();
    for &lp in logp {
        h.add(-lp.exp() * lp);
    }
    h.value()
}

/// Samples an index by inverting the CDF of exp(logp)
pub fn sample(logp: &[f32], rng: &mut Rng) -> usize {
    let mut total = CompSum::default();
    for &lp in logp {
        total.add(lp.exp());
    }
    // Scaling u by the actual total makes the result exact even if the probabilities sum to 1 ± ε
    let u = rng.next_f32() * total.value();
    let mut cum = CompSum::default();
    for (i, &lp) in logp.iter().enumerate() {
        cum.add(lp.exp());
        if u < cum.value() {
            return i;
        }
    }
    // u is strictly below the total, so this is only reached through rounding at the very end
    logp.iter().rposition(|lp| lp.exp() > 0.0).unwrap_or(0)
}

/// Index of the largest log-probability (greedy action)
pub fn argmax(logp: &[f32]) -> usize {
    logp.iter().enumerate().fold((0, f32::NEG_INFINITY), |b, (i, &v)| if v > b.1 { (i, v) } else { b }).0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_softmax_matches_exact_and_handles_extremes() {
        let z = [1000.0f32, 999.0, -1000.0, 0.5];
        let mut lp = [0.0; 4];
        log_softmax(&z, &mut lp);
        // Exact values (test-only f64 yardstick)
        let m = 1000.0f64;
        let s: f64 = z.iter().map(|&v| (v as f64 - m).exp()).sum();
        for i in 0..4 {
            let want = z[i] as f64 - m - s.ln();
            assert!((lp[i] as f64 - want).abs() <= 1e-4 * want.abs().max(1.0), "{i}: {} vs {want}", lp[i]);
        }
        assert!(lp.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn sampling_follows_probabilities() {
        let z = [0.0f32, 1.0, 2.0, -1.0];
        let mut lp = [0.0; 4];
        log_softmax(&z, &mut lp);
        let mut rng = Rng::new(3);
        let n = 400_000;
        let mut counts = [0u32; 4];
        for _ in 0..n {
            counts[sample(&lp, &mut rng)] += 1;
        }
        for i in 0..4 {
            let p = lp[i].exp();
            let f = counts[i] as f32 / n as f32;
            assert!((f - p).abs() < 3e-3, "action {i}: freq {f} vs p {p}");
        }
    }

    #[test]
    fn entropy_of_uniform_is_ln_n() {
        let lp = [-(90f32.ln()); 90];
        assert!((entropy(&lp) - 90f32.ln()).abs() < 1e-5);
    }
}
