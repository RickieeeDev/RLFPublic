//! Saving and resuming training: networks, optimizer moments, normalization statistics, counters.
//!
//! A checkpoint is a folder: policy.mlp / value.mlp (rlf_nn::io format), policy.adam / value.adam,
//! state.bin. Every file is written to a temporary name first and then renamed.

use crate::normalize::ObsNormalizer;
use crate::{Trainer, VecEnv};
use rlf_common::RunningStats;
use rlf_nn::io;
use std::io::{Error, ErrorKind, Result};
use std::path::Path;

const STATE_MAGIC: &[u8; 8] = b"RLFPPO01";
const ADAM_MAGIC: &[u8; 8] = b"RLFADM01";

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, bytes)?;
    std::fs::rename(tmp, path)
}

fn bad(msg: &str) -> Error {
    Error::new(ErrorKind::InvalidData, msg.to_string())
}

fn adam_bytes(m: &[f32], v: &[f32], t: u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(24 + m.len() * 8);
    out.extend_from_slice(ADAM_MAGIC);
    out.extend_from_slice(&t.to_le_bytes());
    out.extend_from_slice(&(m.len() as u64).to_le_bytes());
    for &x in m.iter().chain(v) {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn parse_adam(b: &[u8]) -> Result<(Vec<f32>, Vec<f32>, u64)> {
    if b.len() < 24 || &b[..8] != ADAM_MAGIC {
        return Err(bad("not an optimizer state file"));
    }
    let t = u64::from_le_bytes(b[8..16].try_into().unwrap());
    let n = u64::from_le_bytes(b[16..24].try_into().unwrap()) as usize;
    if b.len() != 24 + n * 8 {
        return Err(bad("optimizer state truncated"));
    }
    let vals: Vec<f32> = b[24..].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    Ok((vals[..n].to_vec(), vals[n..].to_vec(), t))
}

impl<E: VecEnv + Send> Trainer<E> {
    pub fn save(&self, dir: impl AsRef<Path>) -> Result<()> {
        let dir = dir.as_ref();
        std::fs::create_dir_all(dir)?;
        io::save(&self.learner.policy.to_cpu(), dir.join("policy.mlp"))?;
        io::save(&self.learner.value.to_cpu(), dir.join("value.mlp"))?;
        for (name, net) in [("policy.adam", &self.learner.policy), ("value.adam", &self.learner.value)] {
            let (m, v, t) = net.adam.state();
            write_atomic(&dir.join(name), &adam_bytes(&m, &v, t))?;
        }
        let mut s = Vec::new();
        s.extend_from_slice(STATE_MAGIC);
        s.extend_from_slice(&self.iteration.to_le_bytes());
        s.extend_from_slice(&self.total_steps.to_le_bytes());
        for stats in [self.collector.obs_norm.as_ref().map(|n| &n.stats), self.collector.reward_scaler.as_ref().map(|r| &r.stats)] {
            match stats {
                Some(st) => {
                    s.push(1);
                    s.extend_from_slice(&st.to_bytes());
                }
                None => s.push(0),
            }
        }
        // Optional extension: old readers ignore trailing bytes; old checkpoints have no footer.
        s.extend_from_slice(b"LR01");
        s.extend_from_slice(&self.learner.policy.adam.lr.to_le_bytes());
        write_atomic(&dir.join("state.bin"), &s)
    }

    /// Restores a checkpoint saved by `save` (the networks must have the same shapes)
    pub fn load(&mut self, dir: impl AsRef<Path>) -> Result<()> {
        let dir = dir.as_ref();
        let policy = io::load(dir.join("policy.mlp"))?;
        let value = io::load(dir.join("value.mlp"))?;
        if policy.num_params() != self.learner.policy.mlp.num_params() || value.num_params() != self.learner.value.mlp.num_params() {
            return Err(bad("checkpoint network shapes differ from the current config"));
        }
        self.learner.policy.load_params(&policy);
        self.learner.value.load_params(&value);
        for (name, net) in [("policy.adam", &mut self.learner.policy), ("value.adam", &mut self.learner.value)] {
            let (m, v, t) = parse_adam(&std::fs::read(dir.join(name))?)?;
            if m.len() != net.mlp.num_params() {
                return Err(bad("optimizer state size differs"));
            }
            net.adam.set_state(&m, &v, t);
        }
        let st = read_state(dir)?;
        self.iteration = st.iteration;
        self.total_steps = st.total_steps;
        if let (Some(lr), Some(bounds)) = (st.policy_lr, self.cfg.adaptive_policy_lr) {
            self.learner.policy.adam.lr = lr.clamp(bounds.min, bounds.max);
        }
        if let Some(o) = st.obs_stats {
            if o.dim() != self.collector.env.obs_dim() {
                return Err(bad("observation size differs"));
            }
            self.collector.obs_norm = Some(ObsNormalizer::from_stats(o));
        }
        if let (Some(rs), Some(r)) = (st.reward_stats, &mut self.collector.reward_scaler) {
            r.stats = rs;
        }
        self.collector.sync_from(&self.learner.policy, &self.learner.value);
        Ok(())
    }
}

/// Counters and normalization statistics from a checkpoint's state.bin
pub struct TrainerState {
    pub iteration: u64,
    pub total_steps: u64,
    pub obs_stats: Option<RunningStats>,
    pub reward_stats: Option<RunningStats>,
    /// Saved policy LR for adaptive schedules; absent in older checkpoints
    pub policy_lr: Option<f32>,
}

pub fn read_state(dir: impl AsRef<Path>) -> Result<TrainerState> {
    let s = std::fs::read(dir.as_ref().join("state.bin"))?;
    if s.len() < 24 || &s[..8] != STATE_MAGIC {
        return Err(bad("not a trainer state file"));
    }
    let mut pos = 24;
    let read_stats = |pos: &mut usize| -> Result<Option<RunningStats>> {
        let flag = *s.get(*pos).ok_or_else(|| bad("state truncated"))?;
        *pos += 1;
        if flag == 0 {
            return Ok(None);
        }
        let (st, used) = RunningStats::from_bytes(&s[*pos..]).ok_or_else(|| bad("bad statistics"))?;
        *pos += used;
        Ok(Some(st))
    };
    let obs_stats = read_stats(&mut pos)?;
    let reward_stats = read_stats(&mut pos)?;
    let policy_lr = if pos == s.len() {
        None
    } else {
        if s.len() - pos != 8 || &s[pos..pos + 4] != b"LR01" { return Err(bad("unknown trainer state extension")); }
        let lr = f32::from_le_bytes(s[pos + 4..pos + 8].try_into().unwrap());
        if !lr.is_finite() || lr < 0.0 { return Err(bad("invalid saved policy learning rate")); }
        Some(lr)
    };
    Ok(TrainerState {
        iteration: u64::from_le_bytes(s[8..16].try_into().unwrap()),
        total_steps: u64::from_le_bytes(s[16..24].try_into().unwrap()),
        obs_stats,
        reward_stats,
        policy_lr,
    })
}

/// What a checkpoint needs for acting (no GPU): the policy network and its observation normalization
pub struct Policy {
    pub mlp: rlf_nn::Mlp,
    pub obs_norm: Option<ObsNormalizer>,
    pub iteration: u64,
    pub total_steps: u64,
}

/// Loads the acting part of a checkpoint folder written by `Trainer::save`
pub fn load_policy(dir: impl AsRef<Path>) -> Result<Policy> {
    let dir = dir.as_ref();
    let mlp = io::load(dir.join("policy.mlp"))?;
    let st = read_state(dir)?;
    if let Some(o) = &st.obs_stats {
        if o.dim() != mlp.in_dim() {
            return Err(bad("observation statistics do not match the policy input size"));
        }
    }
    Ok(Policy { mlp, obs_norm: st.obs_stats.map(ObsNormalizer::from_stats), iteration: st.iteration, total_steps: st.total_steps })
}
