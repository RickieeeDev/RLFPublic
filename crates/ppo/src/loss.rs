//! PPO losses and their exact gradients with respect to the network outputs.

use crate::dist::{entropy, log_softmax};
use rayon::prelude::*;
use rlf_common::CompSum;

/// Minibatch means
#[derive(Clone, Copy, Debug, Default)]
pub struct PolicyStats {
    /// Clipped surrogate loss (to minimize)
    pub loss: f32,
    pub entropy: f32,
    /// KL(old ‖ new) estimate: E[(r − 1) − ln r], always ≥ 0
    pub approx_kl: f32,
    /// Fraction of samples whose ratio left [1 − clip, 1 + clip]
    pub clip_frac: f32,
}

const ROWS_PER_TASK: usize = 256;

/// Schulman's nonnegative k3 estimator, exp(x) - 1 - x. Near zero, direct subtraction loses
/// the entire KL signal in f32. On |x| <= 1/4 the series through x^7 has truncation error below
/// f32 rounding; explicit FMAs match the CUDA implementation.
#[inline]
fn kl_from_log_ratio(x: f32) -> f32 {
    if x.is_infinite() { return f32::INFINITY; }
    if x.abs() <= 0.25 {
        let p = x.mul_add(1.0 / 5040.0, 1.0 / 720.0);
        let p = x.mul_add(p, 1.0 / 120.0);
        let p = x.mul_add(p, 1.0 / 24.0);
        let p = x.mul_add(p, 1.0 / 6.0);
        let p = x.mul_add(p, 0.5);
        (x * x) * p
    } else {
        x.exp_m1() - x
    }
}

/// Loss L = mean_i[−min(r_i A_i, clip(r_i) A_i)] − ent_coef · mean_i[H_i], with
/// r_i = exp(logπ(a_i) − logπ_old(a_i)). Writes dL/dlogits into `d_logits` (rows × n).
///
/// Gradient per row (π = softmax, M = rows):
///   surrogate: when the unclipped term is the active minimum, dL/dlogπ(a) = −A·r / M, and
///              dlogπ(a)/dz_j = 1[j = a] − π_j; otherwise the clipped term is constant in z
///   entropy:   dH/dz_j = −π_j (log π_j + H), so the −ent_coef·H/M term adds ent_coef·π_j(log π_j + H)/M
#[allow(clippy::too_many_arguments)]
pub fn policy_loss(logits: &[f32], n: usize, actions: &[u32], old_logp: &[f32], adv: &[f32], clip: f32, ent_coef: f32, d_logits: &mut [f32]) -> PolicyStats {
    let rows = actions.len();
    assert!(logits.len() == rows * n && d_logits.len() == rows * n && old_logp.len() == rows && adv.len() == rows);
    let inv_m = 1.0 / rows as f32;

    let parts: Vec<[CompSum; 4]> = d_logits
        .par_chunks_mut(ROWS_PER_TASK * n)
        .enumerate()
        .map(|(task, d_chunk)| {
            let mut acc = [CompSum::default(); 4];
            let mut lp = vec![0.0f32; n];
            for (k, d) in d_chunk.chunks_exact_mut(n).enumerate() {
                let i = task * ROWS_PER_TASK + k;
                log_softmax(&logits[i * n..(i + 1) * n], &mut lp);
                let a = actions[i] as usize;
                let log_ratio = lp[a] - old_logp[i];
                let ratio = log_ratio.exp();
                let surr1 = ratio * adv[i];
                let surr2 = ratio.clamp(1.0 - clip, 1.0 + clip) * adv[i];
                let h = entropy(&lp);

                // dL/dlogπ(a); zero when the clipped term is the (strict) minimum
                let g_a = if surr1 <= surr2 { -adv[i] * ratio * inv_m } else { 0.0 };
                let ent_scale = ent_coef * inv_m;
                for j in 0..n {
                    let p = lp[j].exp();
                    let surrogate = if j == a { g_a * (1.0 - p) } else { -g_a * p };
                    d[j] = (ent_scale * p).mul_add(lp[j] + h, surrogate);
                }

                acc[0].add(-surr1.min(surr2));
                acc[1].add(h);
                acc[2].add(kl_from_log_ratio(log_ratio));
                acc[3].add(((ratio - 1.0).abs() > clip) as u8 as f32);
            }
            acc
        })
        .collect();

    let mut tot = [CompSum::default(); 4];
    for p in parts {
        for k in 0..4 {
            tot[k].add_comp(p[k]);
        }
    }
    let ent = tot[1].value() * inv_m;
    PolicyStats { loss: tot[0].value() * inv_m - ent_coef * ent, entropy: ent, approx_kl: tot[2].value() * inv_m, clip_frac: tot[3].value() * inv_m }
}

/// L = 0.5 · mean((v − target)²). Writes dL/dv into `d_v`, returns L.
pub fn value_loss(v: &[f32], target: &[f32], d_v: &mut [f32]) -> f32 {
    let inv_m = 1.0 / v.len() as f32;
    let mut loss = CompSum::default();
    for ((d, &vi), &t) in d_v.iter_mut().zip(v).zip(target) {
        let e = vi - t;
        *d = e * inv_m;
        loss.add(e * e);
    }
    0.5 * loss.value() * inv_m
}

#[cfg(test)]
mod tests {
    use super::*;
    use rlf_common::Rng;

    #[test]
    fn kl_estimator_is_accurate_near_zero() {
        for x in [-20.0f32, -1.0, -0.251, -0.25, -0.1, -1e-3, -1e-7, -1e-10, 0.0, 1e-10, 1e-7, 1e-3, 0.1, 0.25, 0.251, 1.0, 20.0] {
            let y = x as f64;
            let want = if y.abs() <= 0.25 {
                let mut term = y * y / 2.0;
                let mut sum = term;
                for n in 3..=20 { term *= y / n as f64; sum += term; }
                sum
            } else { y.exp_m1() - y };
            let got = kl_from_log_ratio(x);
            assert!(got >= 0.0, "negative KL at {x}");
            assert!((got as f64 - want).abs() <= 4.0 * f32::EPSILON as f64 * want.max(1e-30), "x={x}: {got:e} vs {want:e}");
        }
        assert_eq!(kl_from_log_ratio(f32::INFINITY), f32::INFINITY);
        assert_eq!(kl_from_log_ratio(f32::NEG_INFINITY), f32::INFINITY);
        assert!(kl_from_log_ratio(f32::NAN).is_nan());
    }

    /// Same loss in f64 (test-only yardstick), for finite differences
    fn loss_f64(z: &[f64], n: usize, actions: &[u32], old: &[f32], adv: &[f32], clip: f64, ent: f64) -> f64 {
        let rows = actions.len();
        let mut total = 0.0;
        for i in 0..rows {
            let row = &z[i * n..(i + 1) * n];
            let m = row.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let lse = m + row.iter().map(|v| (v - m).exp()).sum::<f64>().ln();
            let lp: Vec<f64> = row.iter().map(|v| v - lse).collect();
            let r = (lp[actions[i] as usize] - old[i] as f64).exp();
            let a = adv[i] as f64;
            let surr = (r * a).min(r.clamp(1.0 - clip, 1.0 + clip) * a);
            let h: f64 = -lp.iter().map(|l| l.exp() * l).sum::<f64>();
            total += -surr - ent * h;
        }
        total / rows as f64
    }

    #[test]
    fn policy_gradient_matches_finite_differences() {
        let mut rng = Rng::new(4);
        let (rows, n) = (40, 7);
        let z: Vec<f32> = (0..rows * n).map(|_| rng.range_f32(-2.0, 2.0)).collect();
        let actions: Vec<u32> = (0..rows).map(|_| rng.below(n as u64) as u32).collect();
        // Old log-probs near the current ones, so some ratios are inside and some outside the clip range
        let mut old = vec![0.0f32; rows];
        let mut lp = vec![0.0f32; n];
        for i in 0..rows {
            log_softmax(&z[i * n..(i + 1) * n], &mut lp);
            old[i] = lp[actions[i] as usize] + rng.range_f32(-0.4, 0.4);
        }
        let adv: Vec<f32> = (0..rows).map(|_| rng.range_f32(-2.0, 2.0)).collect();
        let (clip, ent) = (0.2f32, 0.01f32);
        let mut d = vec![0.0f32; rows * n];
        let stats = policy_loss(&z, n, &actions, &old, &adv, clip, ent, &mut d);

        let z64: Vec<f64> = z.iter().map(|&v| v as f64).collect();
        let base = loss_f64(&z64, n, &actions, &old, &adv, clip as f64, ent as f64);
        assert!((stats.loss as f64 - base).abs() < 1e-5, "loss {} vs {base}", stats.loss);
        let h = 1e-6;
        let mut checked = 0;
        for k in 0..rows * n {
            let mut zp = z64.clone();
            zp[k] += h;
            let lp_ = loss_f64(&zp, n, &actions, &old, &adv, clip as f64, ent as f64);
            zp[k] -= 2.0 * h;
            let lm = loss_f64(&zp, n, &actions, &old, &adv, clip as f64, ent as f64);
            let fd = (lp_ - lm) / (2.0 * h);
            // Skip points sitting on the clip boundary, where the loss has a kink
            let row = k / n;
            let r = ((z64[row * n + actions[row] as usize] - z64[row * n..(row + 1) * n].iter().map(|v| v.exp()).sum::<f64>().ln()) - old[row] as f64).exp();
            if ((r - 1.0).abs() - clip as f64).abs() < 1e-4 {
                continue;
            }
            assert!((fd - d[k] as f64).abs() < 1e-5, "logit {k}: fd {fd:e}, analytic {:e}", d[k]);
            checked += 1;
        }
        assert!(checked > rows * n / 2);
        assert!(stats.clip_frac > 0.0 && stats.clip_frac < 1.0, "test should mix clipped and unclipped rows");
    }
}
