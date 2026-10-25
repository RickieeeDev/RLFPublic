//! Observation normalization and reward scaling.

use rayon::prelude::*;
use rlf_common::RunningStats;

/// Running mean/std normalization of observations, clipped to ±clip
#[derive(Clone, Debug)]
pub struct ObsNormalizer {
    pub stats: RunningStats,
    pub clip: f32,
    pub eps: f32,
    mean: Vec<f32>,
    inv_std: Vec<f32>,
}

impl ObsNormalizer {
    pub fn new(dim: usize) -> Self {
        Self { stats: RunningStats::new(dim), clip: 10.0, eps: 1e-8, mean: vec![0.0; dim], inv_std: vec![1.0; dim] }
    }

    pub fn from_stats(stats: RunningStats) -> Self {
        let mut n = Self::new(stats.dim());
        n.stats = stats;
        n.refresh();
        n
    }

    fn refresh(&mut self) {
        for i in 0..self.stats.dim() {
            self.mean[i] = self.stats.mean(i);
            self.inv_std[i] = 1.0 / self.stats.std(i, self.eps);
        }
    }

    /// Per-feature mean and 1 / std currently applied
    pub fn mean_inv_std(&self) -> (&[f32], &[f32]) {
        (&self.mean, &self.inv_std)
    }

    /// Adds a batch of observations to the statistics (row chunks in parallel, merged exactly)
    pub fn update(&mut self, obs: &[f32], rows: usize) {
        let dim = self.stats.dim();
        assert_eq!(obs.len(), rows * dim);
        if rows == 0 {
            return;
        }
        const CHUNK_ROWS: usize = 256;
        let parts: Vec<_> = obs
            .par_chunks(CHUNK_ROWS * dim)
            .map(|c| {
                let r = c.len() / dim;
                (r as u64, RunningStats::batch_moments(c, r, dim))
            })
            .collect();
        for (r, (mean, m2)) in parts {
            self.stats.merge(r, &mean, &m2);
        }
        self.refresh();
    }

    /// dst = clip((src − mean) / std)
    pub fn apply(&self, src: &[f32], dst: &mut [f32]) {
        let dim = self.stats.dim();
        assert_eq!(src.len(), dst.len());
        let (clip, mean, inv) = (self.clip, &self.mean, &self.inv_std);
        dst.par_chunks_mut(dim * 64).zip(src.par_chunks(dim * 64)).for_each(|(d, s)| {
            for (dr, sr) in d.chunks_exact_mut(dim).zip(s.chunks_exact(dim)) {
                for i in 0..dim {
                    dr[i] = ((sr[i] - mean[i]) * inv[i]).clamp(-clip, clip);
                }
            }
        });
    }

    /// Normalizes stored observations with the current statistics, without a second row buffer.
    pub fn apply_in_place(&self, obs: &mut [f32]) {
        let dim = self.stats.dim();
        assert_eq!(obs.len() % dim, 0);
        let (clip, mean, inv) = (self.clip, &self.mean, &self.inv_std);
        obs.par_chunks_mut(dim * 64).for_each(|chunk| {
            for row in chunk.chunks_exact_mut(dim) {
                for i in 0..dim {
                    row[i] = ((row[i] - mean[i]) * inv[i]).clamp(-clip, clip);
                }
            }
        });
    }
}

/// Divides rewards by the running RMS of each agent's discounted return, which keeps value
/// targets at a stable scale regardless of reward magnitudes. RMS (√(var + mean²)) instead of
/// std: when every return is the same (e.g. a constant reward early on) the std is 0 and dividing
/// by it would blow the rewards up, while the RMS is just |return|.
#[derive(Clone, Debug)]
pub struct RewardScaler {
    pub stats: RunningStats,
    pub gamma: f32,
    returns: Vec<f32>,
}

impl RewardScaler {
    pub fn new(num_agents: usize, gamma: f32) -> Self {
        Self { stats: RunningStats::new(1), gamma, returns: vec![0.0; num_agents] }
    }

    /// Scales `rewards` in place; `done` marks agents whose episode ended this step
    pub fn scale(&mut self, rewards: &mut [f32], done: impl Fn(usize) -> bool) {
        let n = self.returns.len();
        self.scale_range(0, rewards, done);
        debug_assert_eq!(n, self.returns.len());
    }

    /// `scale` for agents `start..start + rewards.len()` only (`done` takes indices into `rewards`)
    pub fn scale_range(&mut self, start: usize, rewards: &mut [f32], done: impl Fn(usize) -> bool) {
        let len = rewards.len();
        let returns = &mut self.returns[start..start + len];
        for (i, r) in returns.iter_mut().enumerate() {
            *r = self.gamma.mul_add(*r, rewards[i]);
        }
        self.stats.update(returns, len);
        let mean = self.stats.mean(0);
        let rms = mean.mul_add(mean, self.stats.var(0)).sqrt();
        let inv = 1.0 / rms.max(1e-6);
        for (i, r) in rewards.iter_mut().enumerate() {
            *r *= inv;
            if done(i) {
                self.returns[start + i] = 0.0;
            }
        }
    }
}
