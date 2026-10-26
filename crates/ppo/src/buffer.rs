//! Rollout storage and generalized advantage estimation.

use rlf_common::CompSum;
use rlf_env::EpisodeInfo;

/// The host side of a rollout: T steps × N agents, step-major ([t][agent]). Observations,
/// actions and log-probabilities stay on the GPU (see `trainer::RolloutGpu`); the host keeps what
/// GAE needs.
pub struct Rollout {
    pub steps: usize,
    pub agents: usize,
    pub values: Vec<f32>,
    /// Scaled rewards, with γ·V(final obs) already added on truncated steps
    pub rewards: Vec<f32>,
    /// 1 where the episode ended after this step (terminated or truncated)
    pub dones: Vec<u8>,
    pub advantages: Vec<f32>,
    pub returns: Vec<f32>,
    /// Episodes that ended while this rollout was collected
    pub episodes: Vec<EpisodeInfo>,
    /// Mean raw value of each reward component over this rollout's steps
    pub reward_components: Vec<(String, f32)>,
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
        let mut s = CompSum::default();
        for &a in &self.advantages {
            s.add(a);
        }
        let mean = s.value() / n;
        let mut v = CompSum::default();
        for &a in &self.advantages {
            let d = a - mean;
            v.add(d * d);
        }
        let inv_std = 1.0 / ((v.value() / n).sqrt() + 1e-8);
        for a in &mut self.advantages {
            *a = (*a - mean) * inv_std;
        }
    }

    /// 1 − Var(returns − values) / Var(returns): how much of the return variance the value net explains
    pub fn explained_variance(&self) -> f32 {
        let var = |f: &dyn Fn(usize) -> f32| {
            let n = self.len() as f32;
            let mut s = CompSum::default();
            for k in 0..self.len() {
                s.add(f(k));
            }
            let mean = s.value() / n;
            let mut v = CompSum::default();
            for k in 0..self.len() {
                let d = f(k) - mean;
                v.add(d * d);
            }
            v.value() / n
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
