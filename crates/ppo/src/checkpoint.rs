//! Saving and resuming training: networks, optimizer moments, normalization statistics, counters
//! and random-stream states.
//!
//! Layout: `<dir>/latest` names the current snapshot folder `<dir>/snapshots/<name>/`, which holds
//! policy.mlp / value.mlp (rlf_nn::io format), state.bin and rng.bin. Separate networks have
//! policy.adam / value.adam; shared networks have one shared.adam. These layouts never convert
//! implicitly. Both export ordinary CPU inference models, with identical hidden trunks in shared
//! mode. A save writes a complete new snapshot first and only then switches `latest` (temp file +
//! rename), so a crash during a save leaves the previous snapshot in use. The newest
//! `SNAPSHOTS_KEPT` snapshots are kept. Older flat, separate-network checkpoints still load.
//!
//! Not saved, by design: the arenas' game state (a resumed run starts from fresh episodes) and the
//! reward scaler's per-agent running returns, which belong to those episodes and so restart at 0.

use crate::normalize::ObsNormalizer;
use rlf_common::RunningStats;
use rlf_nn::io;
use std::io::{Error, ErrorKind, Result};
use std::path::{Path, PathBuf};

const STATE_MAGIC: &[u8; 8] = b"RLFPPO01";

fn bad(msg: &str) -> Error {
    Error::new(ErrorKind::InvalidData, msg.to_string())
}

/// The folder holding the current checkpoint files in `dir`: the snapshot `latest` points to, or
/// `dir` itself for checkpoints saved before snapshots existed
pub fn snapshot_dir(dir: impl AsRef<Path>) -> Result<PathBuf> {
    let dir = dir.as_ref();
    let latest = dir.join("latest");
    if latest.exists() {
        let name = std::fs::read_to_string(&latest)?;
        let snap = dir.join("snapshots").join(name.trim());
        if !snap.is_dir() {
            return Err(bad(&format!("{} names a missing snapshot ({})", latest.display(), name.trim())));
        }
        return Ok(snap);
    }
    if dir.join("policy.mlp").exists() && dir.join("state.bin").exists() {
        return Ok(dir.to_path_buf());
    }
    Err(Error::new(ErrorKind::NotFound, format!("no checkpoint in {}", dir.display())))
}

/// Whether `dir` holds a checkpoint to resume from
pub fn has_checkpoint(dir: impl AsRef<Path>) -> bool {
    snapshot_dir(dir).is_ok()
}

/// The file whose modification time changes with every save (for watching a running training)
pub fn change_marker(dir: impl AsRef<Path>) -> PathBuf {
    let dir = dir.as_ref();
    let latest = dir.join("latest");
    if latest.exists() { latest } else { dir.join("policy.mlp") }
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

/// Reads state.bin of the checkpoint in `dir` (see `snapshot_dir`)
pub fn read_state(dir: impl AsRef<Path>) -> Result<TrainerState> {
    read_state_file(&snapshot_dir(dir)?)
}

fn read_state_file(snap: &Path) -> Result<TrainerState> {
    let s = std::fs::read(snap.join("state.bin"))?;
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
        if flag != 1 {
            return Err(bad("invalid statistics presence flag"));
        }
        let (st, used) = RunningStats::from_bytes(&s[*pos..]).ok_or_else(|| bad("bad statistics"))?;
        if st.dim() == 0 {
            return Err(bad("empty normalization statistics"));
        }
        for feature in s[*pos + 12..*pos + used].chunks_exact(16) {
            let f = |i: usize| f32::from_le_bytes(feature[i * 4..i * 4 + 4].try_into().unwrap());
            let (mean_hi, mean_lo, m2_hi, m2_lo) = (f(0), f(1), f(2), f(3));
            if ![mean_hi, mean_lo, m2_hi, m2_lo].iter().all(|v| v.is_finite())
                || !(mean_hi + mean_lo).is_finite()
                || !(m2_hi + m2_lo).is_finite()
                || m2_hi + m2_lo < 0.0
            {
                return Err(bad("invalid normalization statistics"));
            }
        }
        *pos += used;
        Ok(Some(st))
    };
    let obs_stats = read_stats(&mut pos)?;
    let reward_stats = read_stats(&mut pos)?;
    if reward_stats.as_ref().is_some_and(|s| s.dim() != 1) {
        return Err(bad("reward statistics must have one feature"));
    }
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

/// Loads the acting part of the checkpoint in `dir` (written by `Trainer::save`)
pub fn load_policy(dir: impl AsRef<Path>) -> Result<Policy> {
    let snap = snapshot_dir(dir)?;
    let mlp = io::load(snap.join("policy.mlp"))?;
    let st = read_state_file(&snap)?;
    if let Some(o) = &st.obs_stats {
        if o.dim() != mlp.in_dim() {
            return Err(bad("observation statistics do not match the policy input size"));
        }
    }
    Ok(Policy { mlp, obs_norm: st.obs_stats.map(ObsNormalizer::from_stats), iteration: st.iteration, total_steps: st.total_steps })
}

#[cfg(feature = "gpu")]
mod trainer_io {
    use super::*;
    use crate::{Trainer, VecEnv};
    use rlf_common::Rng;

    const ADAM_MAGIC: &[u8; 8] = b"RLFADM01";
    const RNG_MAGIC: &[u8; 8] = b"RLFRNG01";
    /// Snapshots kept in `<dir>/snapshots` (older ones are deleted after a successful save)
    const SNAPSHOTS_KEPT: usize = 2;

    fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
        let tmp = path.with_extension("tmp");
        std::fs::write(&tmp, bytes)?;
        std::fs::rename(tmp, path)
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

    fn parse_adam(b: &[u8], expected: usize) -> Result<(Vec<f32>, Vec<f32>, u64)> {
        if b.len() < 24 || &b[..8] != ADAM_MAGIC {
            return Err(bad("not an optimizer state file"));
        }
        let t = u64::from_le_bytes(b[8..16].try_into().unwrap());
        let n = usize::try_from(u64::from_le_bytes(b[16..24].try_into().unwrap()))
            .map_err(|_| bad("optimizer state size overflows"))?;
        if n != expected {
            return Err(bad("optimizer state size differs from the physical network"));
        }
        if n.checked_mul(8).and_then(|size| size.checked_add(24)) != Some(b.len()) {
            return Err(bad("optimizer state truncated"));
        }
        let floats = |bytes: &[u8]| bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<_>>();
        let m = floats(&b[24..24 + n * 4]);
        let v = floats(&b[24 + n * 4..]);
        if !m.iter().all(|x| x.is_finite()) || !v.iter().all(|x| x.is_finite() && *x >= 0.0) {
            return Err(bad("invalid optimizer moments"));
        }
        Ok((m, v, t))
    }

    /// Random-stream states: per-agent sampling RNGs (GPU words), the learner's shuffle RNG and
    /// the trainer's RNG
    pub struct RngState {
        pub agent_words: Vec<u32>,
        pub learner: [u64; 4],
        pub trainer: [u64; 4],
    }

    fn rng_bytes(st: &RngState) -> Vec<u8> {
        let mut out = Vec::with_capacity(16 + st.agent_words.len() * 4 + 64);
        out.extend_from_slice(RNG_MAGIC);
        out.extend_from_slice(&(st.agent_words.len() as u64).to_le_bytes());
        for &w in &st.agent_words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        for &x in st.learner.iter().chain(&st.trainer) {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
    }

    fn parse_rng(b: &[u8]) -> Result<RngState> {
        if b.len() < 16 || &b[..8] != RNG_MAGIC {
            return Err(bad("not a random-state file"));
        }
        let n = usize::try_from(u64::from_le_bytes(b[8..16].try_into().unwrap()))
            .map_err(|_| bad("random-state size overflows"))?;
        if n == 0 || n % 8 != 0 || n.checked_mul(4).and_then(|size| size.checked_add(80)) != Some(b.len()) {
            return Err(bad("random-state file truncated or invalid agent state size"));
        }
        let agent_words: Vec<u32> = b[16..16 + n * 4].chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let read_stream = |offset: usize| std::array::from_fn(|i| {
            u64::from_le_bytes(b[offset + i * 8..offset + (i + 1) * 8].try_into().unwrap())
        });
        let learner: [u64; 4] = read_stream(16 + n * 4);
        let trainer: [u64; 4] = read_stream(48 + n * 4);
        if learner == [0; 4] || trainer == [0; 4] || agent_words.chunks_exact(8).any(|words| words.iter().all(|&w| w == 0)) {
            return Err(bad("invalid all-zero random-stream state"));
        }
        Ok(RngState { agent_words, learner, trainer })
    }

    impl<E: VecEnv + Send> Trainer<E> {
        /// Current random-stream states (what `save` writes to rng.bin)
        pub fn rng_state(&self) -> RngState {
            RngState { agent_words: self.collector.rng_dev.to_vec(), learner: self.learner.rng.state(), trainer: self.rng.state() }
        }

        /// Writes a complete new snapshot, then points `<dir>/latest` at it
        pub fn save(&self, dir: impl AsRef<Path>) -> Result<()> {
            let dir = dir.as_ref();
            let snapshots = dir.join("snapshots");
            // Unique and sorting by age: iteration, then the save time
            let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
            let name = format!("{:010}-{nanos:016x}", self.iteration);
            let snap = snapshots.join(&name);
            std::fs::create_dir_all(&snap)?;

            let (policy, value) = self.learner.networks_to_cpu();
            io::save(&policy, snap.join("policy.mlp"))?;
            io::save(&value, snap.join("value.mlp"))?;
            let primary_file = if self.learner.is_shared() { "shared.adam" } else { "policy.adam" };
            let (m, v, t) = self.learner.policy_optimizer().state();
            std::fs::write(snap.join(primary_file), adam_bytes(&m, &v, t))?;
            if let Some(adam) = self.learner.value_optimizer() {
                let (m, v, t) = adam.state();
                std::fs::write(snap.join("value.adam"), adam_bytes(&m, &v, t))?;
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
            // Optional extension: the policy LR (for adaptive schedules); old checkpoints have none
            s.extend_from_slice(b"LR01");
            s.extend_from_slice(&self.learner.policy_lr().to_le_bytes());
            std::fs::write(snap.join("state.bin"), &s)?;
            std::fs::write(snap.join("rng.bin"), rng_bytes(&self.rng_state()))?;

            // The switch: only now does the new snapshot become the checkpoint
            write_atomic(&dir.join("latest"), name.as_bytes())?;

            // Old snapshots go last; failing to delete one does not affect the checkpoint
            if let Ok(entries) = std::fs::read_dir(&snapshots) {
                let mut names: Vec<String> = entries.filter_map(|e| e.ok()).map(|e| e.file_name().to_string_lossy().into_owned()).collect();
                names.sort();
                let keep_from = names.len().saturating_sub(SNAPSHOTS_KEPT);
                for old in &names[..keep_from] {
                    if *old != name {
                        let _ = std::fs::remove_dir_all(snapshots.join(old));
                    }
                }
            }
            Ok(())
        }

        /// Restores the checkpoint in `dir` (the networks must have the same shapes). Returns notes
        /// about settings that differ from the checkpoint in a harmless way; settings that would
        /// silently change what the networks see are errors.
        pub fn load(&mut self, dir: impl AsRef<Path>) -> Result<Vec<String>> {
            let snap = snapshot_dir(dir)?;
            let shared = match (
                snap.join("shared.adam").try_exists()?,
                snap.join("policy.adam").try_exists()?,
                snap.join("value.adam").try_exists()?,
            ) {
                (true, false, false) => true,
                (false, true, true) => false,
                _ => return Err(bad("checkpoint has a mixed or incomplete shared/separate optimizer layout")),
            };
            if shared != self.learner.is_shared() {
                let saved = if shared { "shared" } else { "separate" };
                let current = if self.learner.is_shared() { "shared" } else { "separate" };
                return Err(bad(&format!("checkpoint uses {saved} networks but the current config uses {current} networks; use a matching shared_network setting or a new checkpoint_dir")));
            }
            let mut notes = Vec::new();
            let policy = io::load(snap.join("policy.mlp"))?;
            let value = io::load(snap.join("value.mlp"))?;
            let st = read_state_file(&snap)?;
            if shared && st.policy_lr.is_none() {
                return Err(bad("shared checkpoint is missing its saved learning rate"));
            }
            // Observation normalization must match: the networks were trained on its outputs
            match (&st.obs_stats, self.collector.obs_norm.is_some()) {
                (Some(o), true) if o.dim() != self.collector.env.obs_dim() => return Err(bad("observation size differs from the checkpoint")),
                (Some(_), false) => {
                    return Err(bad("the checkpoint was trained with normalize_obs = true: set normalize_obs = true in the config, or use a new checkpoint_dir"));
                }
                (None, true) => {
                    return Err(bad("the checkpoint was trained with normalize_obs = false: set normalize_obs = false in the config, or use a new checkpoint_dir"));
                }
                _ => {}
            }

            let (primary_size, value_size) = self.learner.optimizer_layout();
            let primary_file = if shared { "shared.adam" } else { "policy.adam" };
            let (m, v, t) = parse_adam(&std::fs::read(snap.join(primary_file))?, primary_size)?;
            let value_adam = value_size.map(|size| {
                parse_adam(&std::fs::read(snap.join("value.adam"))?, size)
            }).transpose()?;
            let rng_file = snap.join("rng.bin");
            let rng = if rng_file.try_exists()? {
                Some(parse_rng(&std::fs::read(rng_file)?)?)
            } else if shared {
                return Err(bad("shared checkpoint is missing its random-stream state"));
            } else {
                None
            };

            // Every fallible read and state check precedes mutation. This facade also validates
            // both full network shapes, activations and (when shared) bit-identical trunks before
            // uploading either network. From here on the restore has no fallible parsing.
            self.learner.load_network_params(&policy, &value).map_err(|e| bad(&e))?;
            self.learner.policy_optimizer_mut().set_state(&m, &v, t);
            if let Some((m, v, t)) = value_adam {
                self.learner.value_optimizer_mut().unwrap().set_state(&m, &v, t);
            }
            self.iteration = st.iteration;
            self.total_steps = st.total_steps;
            if let (Some(lr), Some(bounds)) = (st.policy_lr, self.cfg.adaptive_policy_lr) {
                self.learner.set_policy_lr(lr.clamp(bounds.min, bounds.max));
            }
            if let Some(o) = st.obs_stats {
                self.collector.obs_norm = Some(ObsNormalizer::from_stats(o));
            }
            match (st.reward_stats, &mut self.collector.reward_scaler) {
                (Some(rs), Some(r)) => r.stats = rs,
                (Some(_), None) => notes.push("the checkpoint used scale_rewards = true and this run has it off: value targets change scale, the value net re-adapts".into()),
                (None, Some(_)) => notes.push("the checkpoint has no reward-scaling statistics: they start fresh".into()),
                (None, None) => {}
            }
            if let Some(r) = rng {
                self.learner.rng = Rng::from_state(r.learner);
                self.rng = Rng::from_state(r.trainer);
                if r.agent_words.len() == self.collector.rng_dev.len() {
                    self.collector.rng_dev.upload(&r.agent_words);
                } else {
                    notes.push("the number of agents changed: per-agent random streams start fresh".into());
                }
            } else {
                notes.push("checkpoint from before random-state saving: random streams start fresh".into());
            }
            self.collector.sync_from(&self.learner);
            Ok(notes)
        }
    }
}

#[cfg(feature = "gpu")]
pub use trainer_io::RngState;
