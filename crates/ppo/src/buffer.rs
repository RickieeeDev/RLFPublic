//! Rollout storage and generalized advantage estimation.

use rlf_common::CompSum;
use rlf_env::EpisodeInfo;
use rayon::prelude::*;

/// Independent compensated chunks keep the dependent two-sum chains off a single CPU core.
/// Indexed collection and an ordered final merge make the result independent of scheduling.
fn compensated_sum(n: usize, f: impl Fn(usize) -> f32 + Sync) -> f32 {
    const CHUNK: usize = 4096;
    let sum_range = |start, end| {
        let mut sum = CompSum::default();
        for i in start..end { sum.add(f(i)); }
        sum
    };
    if n < 4 * CHUNK { return sum_range(0, n).value(); }
    let parts: Vec<_> = (0..n.div_ceil(CHUNK)).into_par_iter()
        .map(|part| sum_range(part * CHUNK, ((part + 1) * CHUNK).min(n))).collect();
    let mut sum = CompSum::default();
    for part in parts { sum.add_comp(part); }
    sum.value()
}

/// The host side of a rollout: T steps × N agents, step-major ([t][agent]). Observations,
/// actions and log-probabilities stay on the GPU (see `trainer::RolloutGpu`); the host keeps what
/// GAE needs.
pub struct Rollout {
    pub steps: usize,
    pub agents: usize,
    pub values: Vec<f32>,
    /// Scaled rewards; target preparation adds γ·V(final obs) once on truncated steps.
    pub rewards: Vec<f32>,
    /// 1 where the episode ended after this step (terminated or truncated)
    pub dones: Vec<u8>,
    pub advantages: Vec<f32>,
    pub returns: Vec<f32>,
    /// Episodes that ended while this rollout was collected
    pub episodes: Vec<EpisodeInfo>,
    /// Mean raw value of each reward component over this rollout's steps
    pub reward_components: Vec<(String, f32)>,
    /// Historical normalized truncation observations, followed by the final next observations.
    #[cfg(feature = "gpu")]
    pub(crate) bootstrap_obs: Vec<f32>,
    /// Rollout indices of the truncation observations (true terminations are excluded).
    #[cfg(feature = "gpu")]
    pub(crate) bootstrap_rows: Vec<usize>,
    /// Collection has finished, but values, bootstraps and GAE have not been prepared yet.
    #[cfg(feature = "gpu")]
    pub(crate) gae_pending: bool,
}

impl Rollout {
    pub fn new(steps: usize, agents: usize) -> Self {
        let n = steps * agents;
        Self {
            steps,
            agents,
            values: vec![0.0; n],
            rewards: vec![0.0; n],
            dones: vec![0; n],
            advantages: vec![0.0; n],
            returns: vec![0.0; n],
            episodes: Vec::new(),
            reward_components: Vec::new(),
            #[cfg(feature = "gpu")]
            bootstrap_obs: Vec::new(),
            #[cfg(feature = "gpu")]
            bootstrap_rows: Vec::new(),
            #[cfg(feature = "gpu")]
            gae_pending: false,
        }
    }

    pub fn len(&self) -> usize {
        self.steps * self.agents
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// A_t = δ_t + γλ(1 − d_t) A_{t+1}, δ_t = r_t + γ(1 − d_t) V_{t+1} − V_t; returns = A + V.
    /// `last_values` are V of the observations after the final step. Each step is one rounding
    /// (fused multiply-adds), and the recursion damps earlier errors by γλ < 1, so the error stays
    /// at a few f32 ulps regardless of T.
    pub fn compute_gae(&mut self, last_values: &[f32], gamma: f32, lambda: f32) {
        let n = self.agents;
        assert_eq!(last_values.len(), n);
        let mut next_adv = vec![0.0f32; n];
        for t in (0..self.steps).rev() {
            for i in 0..n {
                let k = t * n + i;
                let next_v = if t + 1 == self.steps { last_values[i] } else { self.values[k + n] };
                let not_done = 1.0 - self.dones[k] as f32;
                let delta = (gamma * not_done).mul_add(next_v, self.rewards[k]) - self.values[k];
                let adv = (gamma * lambda * not_done).mul_add(next_adv[i], delta);
                next_adv[i] = adv;
                self.advantages[k] = adv;
                self.returns[k] = adv + self.values[k];
            }
        }
    }

    /// Shifts and scales the advantages to mean 0, std 1 (over the whole rollout)
    pub fn normalize_advantages(&mut self) {
        let n = self.advantages.len() as f32;
        let mean = compensated_sum(self.advantages.len(), |i| self.advantages[i]) / n;
        let variance = compensated_sum(self.advantages.len(), |i| {
            let d = self.advantages[i] - mean;
            d * d
        }) / n;
        let inv_std = 1.0 / (variance.sqrt() + 1e-8);
        for a in &mut self.advantages {
            *a = (*a - mean) * inv_std;
        }
    }

    /// 1 − Var(returns − values) / Var(returns): how much of the return variance the value net explains
    pub fn explained_variance(&self) -> f32 {
        let var = |f: &(dyn Fn(usize) -> f32 + Sync)| {
            let n = self.len() as f32;
            let mean = compensated_sum(self.len(), f) / n;
            compensated_sum(self.len(), |k| {
                let d = f(k) - mean;
                d * d
            }) / n
        };
        let var_ret = var(&|k| self.returns[k]);
        if var_ret == 0.0 {
            return 0.0;
        }
        1.0 - var(&|k| self.returns[k] - self.values[k]) / var_ret
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rlf_common::Rng;

    #[test]
    fn large_rollout_statistics_match_f64_and_repeat_exactly() {
        let n = 100_003;
        let mut rng = Rng::new(71);
        let mut r = Rollout::new(1, n);
        let original: Vec<f32> = (0..n).map(|_| rng.range_f32(-5.0, 5.0)).collect();
        let mean = original.iter().map(|&x| x as f64).sum::<f64>() / n as f64;
        let variance = original.iter().map(|&x| (x as f64 - mean).powi(2)).sum::<f64>() / n as f64;
        r.advantages.copy_from_slice(&original);
        r.normalize_advantages();
        let first = r.advantages.clone();
        for (&got, &x) in first.iter().zip(&original) {
            let want = (x as f64 - mean) / (variance.sqrt() + 1e-8);
            assert!((got as f64 - want).abs() < 4.0 * f32::EPSILON as f64 * want.abs().max(1.0));
        }
        for threads in [1, 3] {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            r.advantages.copy_from_slice(&original);
            pool.install(|| r.normalize_advantages());
            assert!(first.iter().zip(&r.advantages).all(|(a, b)| a.to_bits() == b.to_bits()));
        }
        for i in 0..n {
            r.returns[i] = original[i];
            r.values[i] = 0.8 * original[i] + rng.range_f32(-0.2, 0.2);
        }
        let var = |f: &dyn Fn(usize) -> f64| {
            let mean = (0..n).map(f).sum::<f64>() / n as f64;
            (0..n).map(|i| (f(i) - mean).powi(2)).sum::<f64>() / n as f64
        };
        let expected = 1.0 - var(&|i| r.returns[i] as f64 - r.values[i] as f64) / var(&|i| r.returns[i] as f64);
        assert!((r.explained_variance() as f64 - expected).abs() < 4.0 * f32::EPSILON as f64);
        r.advantages.fill(7.0);
        r.normalize_advantages();
        assert!(r.advantages.iter().all(|&v| v == 0.0));
        r.returns.fill(7.0);
        assert_eq!(r.explained_variance(), 0.0);
    }

    #[test]
    fn gae_matches_direct_sum() {
        let mut rng = Rng::new(2);
        let (t, n) = (64, 3);
        let mut r = Rollout::new(t, n);
        for k in 0..t * n {
            r.rewards[k] = rng.range_f32(-1.0, 1.0);
            r.values[k] = rng.range_f32(-1.0, 1.0);
            r.dones[k] = (rng.below(20) == 0) as u8;
        }
        let last: Vec<f32> = (0..n).map(|_| rng.range_f32(-1.0, 1.0)).collect();
        let (gamma, lambda) = (0.99f32, 0.95f32);
        r.compute_gae(&last, gamma, lambda);
        // A_t = Σ_l (γλ)^l δ_{t+l}, cut at episode ends (test-only f64 yardstick)
        for i in 0..n {
            for s in 0..t {
                let mut want = 0.0f64;
                let mut w = 1.0f64;
                for u in s..t {
                    let k = u * n + i;
                    let nd = 1.0 - r.dones[k] as f64;
                    let next_v = if u + 1 == t { last[i] as f64 } else { r.values[k + n] as f64 };
                    let delta = r.rewards[k] as f64 + gamma as f64 * nd * next_v - r.values[k] as f64;
                    want += w * delta;
                    if r.dones[k] == 1 {
                        break;
                    }
                    w *= gamma as f64 * lambda as f64;
                }
                let got = r.advantages[s * n + i] as f64;
                assert!((got - want).abs() < 1e-5 * (1.0 + want.abs()), "agent {i} step {s}: {got} vs {want}");
            }
        }
    }
}
