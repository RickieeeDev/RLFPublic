//! Proximal Policy Optimization (Schulman et al. 2017) with separate policy and value networks,
//! optionally behind shared layers (`shared_hidden`): the observations go through the shared
//! layers once, and both networks continue from their output. The shared layers learn from both
//! losses: the policy gradient plus `value_coef` times the value gradient, with their own Adam
//! and gradient clipping.
//!
//! The trainer is split in two: the `Collector` steps the environments and acts with an
//! inference-only copy of the networks, and the `Learner` owns the trainable networks. With
//! `overlap` on, the next rollout is collected (CPU-heavy) while the current one is trained on
//! (GPU-heavy), so an iteration costs max(collect, train) instead of their sum. The collected
//! actions then come from the policy one update behind. Stored behavior log-probabilities give
//! the correct action importance ratios, but policy lag remains; KL checks monitor policy drift.

use crate::buffer::Rollout;
use crate::dist::{log_softmax, sample};
use crate::loss::PolicyStats;
use crate::net::{Infer, Net};
use crate::normalize::{ObsNormalizer, RewardScaler};
use crate::VecEnv;
use rayon::prelude::*;
use rlf_common::{CompSum, Rng};
use rlf_cuda::ops::{self as gops, Scratch};
use rlf_cuda::{DeviceBuffer, Gpu, HostBuffer, InputGrad};
use rlf_env::{EpisodeInfo, StepBuffers, Team};
use rlf_nn::{Activation, Mlp, init};
use std::sync::Arc;
use std::time::Instant;

#[derive(Clone, Debug)]
pub struct PpoConfig {
    /// Steps collected per agent per iteration
    pub steps_per_iter: usize,
    pub epochs: usize,
    pub minibatch_size: usize,
    pub gamma: f32,
    pub gae_lambda: f32,
    pub clip: f32,
    pub ent_coef: f32,
    pub policy_lr: f32,
    pub value_lr: f32,
    pub max_grad_norm: f32,
    /// Stop the policy's updates when its approximate KL from the policy at the start of the
    /// iteration's update exceeds 1.5 × this (the critic keeps training). Measured from the start
    /// of the update, not from the collecting policy, so the lag `overlap` adds does not count.
    pub target_kl: Option<f32>,
    /// Check KL before each optimizer update. False retains one check after each epoch.
    pub kl_check_minibatch: bool,
    /// Optional bounded policy learning-rate adaptation using target_kl; critic LR stays fixed.
    pub adaptive_policy_lr: Option<AdaptiveLr>,
    /// Hidden layers shared by both networks, before their own `policy_hidden` / `value_hidden`
    /// layers. Empty: two separate networks.
    pub shared_hidden: Vec<usize>,
    pub policy_hidden: Vec<usize>,
    pub value_hidden: Vec<usize>,
    /// Learning rate of the shared layers (None: policy_lr). The adaptive policy LR leaves it alone.
    pub shared_lr: Option<f32>,
    /// Weight of the value loss (0.5 * mean squared error) in the shared layers' gradient
    pub value_coef: f32,
    pub activation: Activation,
    pub normalize_obs: bool,
    pub scale_rewards: bool,
    pub normalize_advantages: bool,
    /// Collect the next rollout while training on the current one
    pub overlap: bool,
    /// Split the envs in two halves and step one on the CPU while the GPU runs the other's
    /// inference (if the env supports partial stepping)
    pub pipeline: bool,
    /// Replay each half-step's inference as a recorded CUDA graph (one submission instead of ~14)
    pub cuda_graphs: bool,
    pub seed: u64,
}

impl Default for PpoConfig {
    fn default() -> Self {
        Self {
            steps_per_iter: 128,
            epochs: 2,
            minibatch_size: 16384,
            gamma: 0.99,
            gae_lambda: 0.95,
            clip: 0.2,
            ent_coef: 0.01,
            policy_lr: 5e-4,
            value_lr: 5e-4,
            max_grad_norm: 0.5,
            target_kl: Some(0.03),
            kl_check_minibatch: false,
            adaptive_policy_lr: None,
            shared_hidden: Vec::new(),
            policy_hidden: vec![512, 512],
            value_hidden: vec![512, 512],
            shared_lr: None,
            value_coef: 0.5,
            activation: Activation::Relu,
            normalize_obs: true,
            scale_rewards: true,
            normalize_advantages: true,
            overlap: true,
            pipeline: true,
            cuda_graphs: true,
            seed: 0,
        }
    }
}

/// Bounds for a KL-adaptive policy learning rate (RSL-RL-style factors of 1.5). Adaptation runs
/// once per epoch; an early stop also reduces the rate. This changes optimization, not precision.
#[derive(Clone, Copy, Debug)]
pub struct AdaptiveLr {
    pub min: f32,
    pub max: f32,
}

impl AdaptiveLr {
    fn next(self, lr: f32, kl: f32, target: f32, stopped: bool) -> f32 {
        let next = if stopped || !kl.is_finite() || kl > 2.0 * target {
            lr / 1.5
        } else if kl > 0.0 && kl < 0.5 * target {
            lr * 1.5
        } else { lr };
        next.clamp(self.min, self.max)
    }
}

/// One iteration's numbers. With overlap on, an iteration trains on the rollout collected during the
/// previous iteration while collecting the next one, so:
/// - timing (`iter_secs`, `collect_*`, `train_secs`) is the work done during this iteration;
/// - everything else (episodes, goals, returns, reward components, losses, explained variance)
///   describes the rollout trained on in this iteration.
#[derive(Clone, Debug, Default)]
pub struct IterStats {
    pub iteration: u64,
    pub total_steps: u64,
    pub steps: usize,
    /// Wall time of the whole iteration
    pub iter_secs: f32,
    pub collect_secs: f32,
    /// Parts of collect_secs: environment stepping, and GPU inference + action sampling
    pub collect_env_secs: f32,
    pub collect_infer_secs: f32,
    /// Parts of collect_infer_secs: obs normalization, GPU forward passes, action sampling
    pub collect_norm_secs: f32,
    pub collect_gpu_secs: f32,
    pub collect_sample_secs: f32,
    pub train_secs: f32,
    pub episodes: usize,
    pub mean_episode_return: Option<f32>,
    /// Blue team's mean episode return (informative when rewards are zero-sum)
    pub mean_blue_return: Option<f32>,
    pub mean_episode_length: Option<f32>,
    pub goals_blue: usize,
    pub goals_orange: usize,
    pub policy: PolicyStats,
    pub value_loss: f32,
    pub explained_variance: f32,
    pub policy_grad_norm: f32,
    pub value_grad_norm: f32,
    /// Approximate KL of the updated policy from the policy at the start of this update (what the
    /// KL guard checks; `policy.approx_kl` is from the collecting policy). 0 without target_kl.
    pub update_kl: f32,
    /// Gradient norm of the shared layers (0 without them)
    pub shared_grad_norm: f32,
    pub epochs_run: usize,
    /// Completed policy (actor) minibatch updates; the KL guard can stop them early
    pub minibatches_run: usize,
    /// Completed value (critic) minibatch updates: the full budget, unless statistics went non-finite
    pub critic_updates: usize,
    /// The KL guard stopped the actor (the critic kept training)
    pub kl_stopped: bool,
    /// Policy learning rate after this iteration's optional adaptation
    pub policy_lr: f32,
    pub reward_components: Vec<(String, f32)>,
    /// One-off messages from this iteration (e.g. a feature that had to be switched off)
    pub notes: Vec<String>,
}

fn build_mlp(input: usize, hidden: &[usize], output: usize, act: Activation, out_gain: f32, rng: &mut Rng) -> Mlp {
    let mut dims = vec![input];
    dims.extend_from_slice(hidden);
    dims.push(output);
    let mut mlp = Mlp::new(&dims, act, Activation::Identity);
    init::init_orthogonal(&mut mlp, 2f32.sqrt(), out_gain, rng);
    mlp
}

/// Rows per batched value forward over a finished rollout (bounds the activation memory: 4 x 1024
/// hidden at 16k rows is ~400 MB)
const VALUE_CHUNK: usize = 16384;

/// Rows the KL guard keeps its reference for: every stride-th rollout row, at most every 8th, and
/// at least this many rows (a KL estimate over thousands of rows per minibatch is precise enough,
/// and the reference costs a policy forward over these rows)
const GUARD_ROWS: usize = 16384;

fn guard_stride(rollout_rows: usize) -> usize {
    (rollout_rows / GUARD_ROWS).clamp(1, 8)
}

/// The GPU side of a rollout: normalized observations, actions, log-probabilities and values,
/// written by the collector's kernels and read directly by the learner (never copied to the host)
pub struct RolloutGpu {
    obs: DeviceBuffer<f32>,
    actions: DeviceBuffer<u32>,
    logp: DeviceBuffer<f32>,
    values: DeviceBuffer<f32>,
}

impl RolloutGpu {
    fn new(gpu: &Arc<Gpu>, steps: usize, agents: usize, obs_dim: usize) -> Self {
        let n = steps * agents;
        Self {
            obs: DeviceBuffer::zeros(gpu, n * obs_dim),
            actions: DeviceBuffer::zeros(gpu, n),
            logp: DeviceBuffer::zeros(gpu, n),
            values: DeviceBuffer::zeros(gpu, n),
        }
    }
}

/// Steps the environments and fills rollouts, acting with inference-only network copies.
///
/// Per step, the GPU does all the per-agent math: the raw observations go up (pinned), a kernel
/// normalizes them straight into the GPU rollout, the policy runs and a kernel samples the actions
/// (per-agent RNG streams, the same generator as the CPU), the value net runs. Only the actions
/// come back, with a single wait. The running observation statistics are kept on the CPU
/// (double-word sums) and their mean / inverse std go up each step.
pub struct Collector<E: VecEnv> {
    pub env: E,
    pub obs_norm: Option<ObsNormalizer>,
    pub reward_scaler: Option<RewardScaler>,
    policy: Infer,
    value: Infer,
    /// With shared layers: the value network's own layers, and the number of shared layers. The
    /// rollout's values then come from the shared output the policy computed at each step, so
    /// the shared layers run once per step and there is no value pass after collection.
    value_head: Option<(Infer, usize)>,
    gpu: Arc<Gpu>,
    input: DeviceBuffer<f32>,
    /// Final observations normalized at truncation time. The critic stays fixed during the
    /// rollout, so these can be evaluated together after stepping instead of synchronizing
    /// a small value-network pass at every half-step.
    bootstrap_obs: Vec<f32>,
    bootstrap_rows: Vec<usize>,
    /// `buf.obs` always holds every agent's latest raw observation: each (partial) step
    /// overwrites only the stepped agents' rows
    buf: StepBuffers,
    /// Pinned staging: raw observations, normalization mean / inverse std, sampled actions
    raw_host: HostBuffer<f32>,
    mean_host: HostBuffer<f32>,
    inv_host: HostBuffer<f32>,
    /// One per half: a half's actions arrive while the other half's are still being used
    actions_host: [HostBuffer<u32>; 2],
    pipeline: bool,
    /// CUDA graph path: inference writes to these fixed staging buffers (a graph's addresses are
    /// fixed), and three small device copies move the results into the rollout slot of step t
    use_graphs: bool,
    obs_stage: DeviceBuffer<f32>,
    act_stage: DeviceBuffer<u32>,
    logp_stage: DeviceBuffer<f32>,
    /// (start, len, slot) of each half: ran once (buffers sized), and its recorded graph
    warmed: Vec<(usize, usize, usize)>,
    graphs: Vec<((usize, usize, usize), rlf_cuda::GraphExec)>,
    pub notes: Vec<String>,
    raw_dev: DeviceBuffer<f32>,
    mean_dev: DeviceBuffer<f32>,
    inv_dev: DeviceBuffer<f32>,
    /// Per-agent xoshiro256++ states (4 × u64 per agent)
    pub(crate) rng_dev: DeviceBuffer<u32>,
    episodes: Vec<EpisodeInfo>,
    gamma: f32,
    gae_lambda: f32,
    normalize_advantages: bool,
    env_secs: f32,
    infer_secs: f32,
    norm_secs: f32,
    gpu_secs: f32,
    sample_secs: f32,
}

impl<E: VecEnv> Collector<E> {
    pub fn normalize_into(&self, src: &[f32], dst: &mut [f32]) {
        match &self.obs_norm {
            Some(n) => n.apply(src, dst),
            None => dst.copy_from_slice(src),
        }
    }

    /// Completes time-limit bootstraps and returns the final step's next-state values. The
    /// queued rows already have their historical normalization; only the last observations
    /// use the current statistics. Chunking bounds the GPU activation memory.
    fn complete_bootstraps(&mut self, rollout: &mut Rollout) -> Vec<f32> {
        let (n, d) = (self.env.num_agents(), self.env.obs_dim());
        let pending = self.bootstrap_rows.len();
        let mut obs = std::mem::take(&mut self.bootstrap_obs);
        debug_assert_eq!(obs.len(), pending * d);
        obs.extend_from_slice(&self.buf.obs);
        if let Some(norm) = &self.obs_norm { norm.apply_in_place(&mut obs[pending * d..]); }
        let rows = pending + n;
        // Round the staging capacity up so small changes in truncation counts do not allocate.
        self.input.ensure(rows.min(VALUE_CHUNK).next_power_of_two().min(VALUE_CHUNK) * d);
        let mut values = Vec::with_capacity(rows);
        for chunk in obs.chunks(VALUE_CHUNK * d) {
            self.input.upload(chunk);
            values.extend_from_slice(self.value.forward(&self.input, chunk.len() / d));
        }
        for (&row, &value) in self.bootstrap_rows.iter().zip(&values) {
            rollout.rewards[row] = self.gamma.mul_add(value, rollout.rewards[row]);
        }
        self.bootstrap_rows.clear();
        obs.clear();
        self.bootstrap_obs = obs;
        values.split_off(pending)
    }

    /// Takes the learner's current parameters (shared layers first, in the stacked networks)
    pub fn sync_from(&mut self, l: &Learner) {
        match &l.shared {
            Some(s) => {
                let n = s.mlp.num_params();
                self.policy.copy_params_at(&s.mlp, 0);
                self.policy.copy_params_at(&l.policy.mlp, n);
                self.value.copy_params_at(&s.mlp, 0);
                self.value.copy_params_at(&l.value.mlp, n);
            }
            None => {
                self.policy.copy_params_from(&l.policy.mlp);
                self.value.copy_params_from(&l.value.mlp);
            }
        }
        if let Some((head, _)) = &mut self.value_head {
            head.copy_params_from(&l.value.mlp);
        }
        // Complete the copies before another thread's stream reads these parameters
        self.gpu.sync();
    }

    /// Uploads a pinned staging buffer; plain blocking upload if pinning failed
    fn stage(dst: &mut DeviceBuffer<f32>, src: &HostBuffer<f32>, count: usize) {
        if src.is_pinned() {
            // SAFETY: callers leave `src` alone until this thread's next sync (end of the step)
            unsafe { dst.upload_async(src, count) };
        } else {
            dst.upload(&src[..count]);
        }
    }

    /// Queues one half-step's inference for agents `start..start + len`: uploads, normalization
    /// into `obs_out`, policy, sampling into `act_out` / `logp_out`, and the download of the
    /// actions into staging buffer `slot`. Never waits, so it can be recorded as a CUDA graph.
    #[allow(clippy::too_many_arguments)]
    fn enqueue(&mut self, start: usize, len: usize, slot: usize, obs_out: rlf_cuda::DevPtr, act_out: rlf_cuda::DevPtr, logp_out: rlf_cuda::DevPtr) {
        let (d, na) = (self.env.obs_dim(), self.env.num_actions());
        let gpu = self.gpu.clone();
        let clip = self.obs_norm.as_ref().map_or(f32::INFINITY, |o| o.clip);
        Self::stage(&mut self.raw_dev, &self.raw_host, len * d);
        Self::stage(&mut self.mean_dev, &self.mean_host, d);
        Self::stage(&mut self.inv_dev, &self.inv_host, d);
        rlf_cuda::ops::normalize_obs(&gpu, len, d, self.raw_dev.ptr(), self.mean_dev.ptr(), self.inv_dev.ptr(), clip, obs_out);
        let logits = self.policy.mlp.forward_from(obs_out, len).ptr();
        rlf_cuda::ops::sample_actions(&gpu, len, na, logits, self.rng_dev.at(start * 8), act_out, logp_out);
        if let Some((head, layers)) = &mut self.value_head {
            // The values from the shared layers' output the policy just computed: only the value
            // network's own layers run (copied into the rollout by `launch`)
            head.mlp.forward_from(self.policy.mlp.act_ptr(*layers), len);
        }
        let dst = &mut self.actions_host[slot];
        if dst.is_pinned() {
            // SAFETY: act_out holds len actions; the staging buffer is only read after the next `wait`
            unsafe { dst.fill_from_device_async(&gpu, act_out, len) };
        } else {
            let mut tmp = vec![0u32; len];
            let mut b = DeviceBuffer::<u32>::zeros(&gpu, len);
            b.copy_from_ptr_pub(act_out, len);
            b.download(&mut tmp);
            dst[..len].copy_from_slice(&tmp);
        }
    }

    /// Graphs need every staging buffer pinned (the non-pinned fallbacks wait for the GPU)
    fn graphs_possible(&self) -> bool {
        self.raw_host.is_pinned() && self.mean_host.is_pinned() && self.inv_host.is_pinned() && self.actions_host.iter().all(|b| b.is_pinned())
    }

    /// Queues the GPU work of step `t` for agents `start..start + len` without waiting
    fn launch(&mut self, g: &mut RolloutGpu, t: usize, start: usize, len: usize, slot: usize) {
        let (n, d) = (self.env.num_agents(), self.env.obs_dim());
        let tn = Instant::now();
        let raw = &self.buf.obs[start * d..(start + len) * d];
        if let Some(norm) = &mut self.obs_norm {
            norm.update(raw, len);
            let (mean, inv) = norm.mean_inv_std();
            self.mean_host.copy_from_slice(mean);
            self.inv_host.copy_from_slice(inv);
        }
        // Several MB per call: copy in parallel
        self.raw_host[..len * d].par_chunks_mut(1 << 16).zip(raw.par_chunks(1 << 16)).for_each(|(dst, src)| dst.copy_from_slice(src));
        self.norm_secs += tn.elapsed().as_secs_f32();

        let o = t * n + start;
        if !(self.use_graphs && self.graphs_possible()) {
            self.enqueue(start, len, slot, g.obs.at(o * d), g.actions.at(o), g.logp.at(o));
            self.store_values(g, o, len);
            return;
        }
        let key = (start, len, slot);
        let (os, acs, ls) = (self.obs_stage.ptr(), self.act_stage.ptr(), self.logp_stage.ptr());
        if let Some(k) = self.graphs.iter().position(|(gk, _)| *gk == key) {
            self.graphs[k].1.launch();
        } else if self.warmed.contains(&key) {
            // Second time this half runs: every buffer has its size now, so record it
            let gpu = self.gpu.clone();
            match gpu.capture(|| self.enqueue(start, len, slot, os, acs, ls)) {
                Ok(graph) => {
                    graph.launch();
                    self.graphs.push((key, graph));
                }
                Err(e) => {
                    // Nothing recorded ran: run it normally, and stay on the normal path from now on
                    self.notes.push(format!("CUDA graphs disabled ({e}), using normal launches"));
                    self.use_graphs = false;
                    self.enqueue(start, len, slot, os, acs, ls);
                }
            }
        } else {
            self.enqueue(start, len, slot, os, acs, ls);
            self.warmed.push(key);
        }
        self.obs_stage.copy_into(&mut g.obs, o * d, len * d);
        self.act_stage.copy_into(&mut g.actions, o, len);
        self.logp_stage.copy_into(&mut g.logp, o, len);
        self.store_values(g, o, len);
    }

    /// With shared layers: the values the last `enqueue` computed go to rollout rows o..o + len
    fn store_values(&self, g: &mut RolloutGpu, o: usize, len: usize) {
        if let Some((head, _)) = &self.value_head {
            head.mlp.output().copy_into(&mut g.values, o, len);
        }
    }

    /// Waits for the queued GPU work (one wait per launch: on Windows (WDDM) each wait while
    /// training runs costs ~0.4 ms)
    fn wait(&mut self) {
        let tg = Instant::now();
        self.gpu.sync();
        self.gpu_secs += tg.elapsed().as_secs_f32();
    }

    /// Steps agents `start..start + len` with the actions in staging buffer `slot` and records
    /// step `t` of their rollout
    fn finish(&mut self, r: &mut Rollout, t: usize, start: usize, len: usize, slot: usize) {
        let (n, d) = (self.env.num_agents(), self.env.obs_dim());
        let end = start + len;
        let t_env = Instant::now();
        if len == n {
            self.env.step(&self.actions_host[slot][..len], &mut self.buf);
        } else {
            self.env.step_range(start, end, &self.actions_host[slot][..len], &mut self.buf);
        }
        self.env_secs += t_env.elapsed().as_secs_f32();

        let mut rewards = std::mem::take(&mut self.buf.rewards);
        let (term, trunc) = (&self.buf.terminated, &self.buf.truncated);
        if let Some(s) = &mut self.reward_scaler {
            s.scale_range(start, &mut rewards[start..end], |i| term[start + i] != 0 || trunc[start + i] != 0);
        }
        // Snapshot the normalization now. Renormalizing these rows after collection would
        // use newer statistics and change the time-limit targets.
        let o = t * n;
        let cut: Vec<usize> = (start..end).filter(|&i| self.buf.truncated[i] != 0).collect();
        if !cut.is_empty() {
            let first = self.bootstrap_obs.len();
            for &i in &cut {
                self.bootstrap_obs.extend_from_slice(&self.buf.final_obs[i * d..(i + 1) * d]);
                self.bootstrap_rows.push(t * n + i);
            }
            if let Some(norm) = &self.obs_norm { norm.apply_in_place(&mut self.bootstrap_obs[first..]); }
        }

        r.rewards[o + start..o + end].copy_from_slice(&rewards[start..end]);
        self.buf.rewards = rewards;
        for i in start..end {
            r.dones[o + i] = (self.buf.terminated[i] | self.buf.truncated[i]).min(1);
        }
        self.episodes.extend_from_slice(&self.buf.episodes);
    }

    fn collect(&mut self, r: &mut Rollout, g: &mut RolloutGpu) {
        let n = self.env.num_agents();
        self.episodes.clear();
        self.env_secs = 0.0;
        self.infer_secs = 0.0;
        self.norm_secs = 0.0;
        self.gpu_secs = 0.0;
        self.sample_secs = 0.0;
        self.bootstrap_obs.clear();
        self.bootstrap_rows.clear();
        if self.obs_norm.is_none() {
            // Without normalization the kernel is the identity (mean 0, scale 1, no clipping)
            self.mean_host.fill(0.0);
            self.inv_host.fill(1.0);
        }
        let steps = r.steps;
        match self.env.split_point().filter(|_| self.pipeline) {
            Some(h) => {
                // A = 0..h, B = h..n. While the CPU steps one half, the GPU runs the other's inference
                let (a, b) = ((0, h), (h, n - h));
                self.launch(g, 0, a.0, a.1, 0);
                self.wait();
                for t in 0..steps {
                    self.launch(g, t, b.0, b.1, 1);
                    self.finish(r, t, a.0, a.1, 0);
                    self.wait();
                    if t + 1 < steps {
                        self.launch(g, t + 1, a.0, a.1, 0);
                    }
                    self.finish(r, t, b.0, b.1, 1);
                    if t + 1 < steps {
                        self.wait();
                    }
                }
            }
            None => {
                for t in 0..steps {
                    self.launch(g, t, 0, n, 0);
                    self.wait();
                    self.finish(r, t, 0, n, 0);
                }
            }
        }
        self.infer_secs = self.norm_secs + self.gpu_secs;

        // Values for GAE. Separate networks: one batched pass over the whole rollout after
        // collecting it, instead of a small forward every step (the parameters do not change
        // during a collection, so the values are the same, and large batches run the GEMMs about
        // twice as efficiently). Shared layers: already computed at each step.
        if self.value_head.is_none() {
            let d = self.env.obs_dim();
            let total = r.steps * n;
            let mut start = 0;
            while start < total {
                let rows = VALUE_CHUNK.min(total - start);
                self.value.mlp.forward_from(g.obs.at(start * d), rows).copy_into(&mut g.values, start, rows);
                start += rows;
            }
        }
        g.values.download(&mut r.values);
        let last = self.complete_bootstraps(r);
        r.compute_gae(&last, self.gamma, self.gae_lambda);
        if self.normalize_advantages {
            r.normalize_advantages();
        }
        // This rollout's own episodes and reward parts travel with it
        r.episodes = std::mem::take(&mut self.episodes);
        r.reward_components = self.env.reward_stats();
        // The learner (another thread's stream) reads `g` next: finish everything queued here
        self.gpu.sync();
    }
}

/// Minibatch buffers on the GPU
struct LearnerBuffers {
    adv: DeviceBuffer<f32>,
    ret: DeviceBuffer<f32>,
    order: DeviceBuffer<u32>,
    mb_obs: DeviceBuffer<f32>,
    mb_actions: DeviceBuffer<u32>,
    mb_logp: DeviceBuffer<f32>,
    mb_adv: DeviceBuffer<f32>,
    mb_ret: DeviceBuffer<f32>,
    d_logits: DeviceBuffer<f32>,
    d_v: DeviceBuffer<f32>,
    /// Gradient at the shared layers' output: the policy's, then value_coef times the value net's
    /// added in by its backward pass
    d_feat: DeviceBuffer<f32>,
    /// The KL guard's reference: log-probabilities of the actions of every `guard_stride`-th
    /// rollout row under the policy at the start of the update, and those rows' indices
    start_logp: DeviceBuffer<f32>,
    probe_idx: DeviceBuffer<u32>,
    /// Per-minibatch stats written by the GPU during an epoch, downloaded once at its end
    stats: DeviceBuffer<f32>,
    scratch: Scratch,
}

/// Floats per minibatch in `LearnerBuffers::stats`: policy loss sums, policy norm control,
/// value loss sums, value norm control, shared-layer norm control, KL from the update's start
const SLOT: usize = GUARD_KL + gops::KL_STATS;
/// Offset of the KL from the start of the update (the guard's) in a slot
const GUARD_KL: usize = SHARED_CTL + gops::NORM_CTL;
/// Offset of the shared layers' norm control in a slot
const SHARED_CTL: usize = gops::POLICY_STATS + gops::NORM_CTL + gops::VALUE_STATS + gops::NORM_CTL;

/// Loss statistics are sample-weighted, while gradient norms describe optimizer steps. Actor
/// (policy and shared-layer) and critic updates are counted apart: the critic keeps training
/// after the KL guard stops the actor.
#[derive(Default)]
struct UpdateTotals {
    /// Policy loss, entropy, KL, clipped fraction; the value loss; the KL from the update's start
    sums: [CompSum; 6],
    /// Gradient norms: policy, value, shared layers
    norms: [CompSum; 3],
    /// Rows the KL from the update's start was measured on
    guard_rows: usize,
    actor_samples: usize,
    actor_batches: usize,
    critic_samples: usize,
    critic_batches: usize,
}

impl UpdateTotals {
    /// A minibatch that updated the actor (policy statistics and norms in `st` are valid), with
    /// `guard_rows` of its rows in the KL guard's reference
    fn add_actor(&mut self, rows: usize, guard_rows: usize, st: &[f32]) {
        self.guard_rows += guard_rows;
        for k in 0..4 { self.sums[k].add_comp(CompSum { sum: st[2 * k], comp: st[2 * k + 1] }); }
        self.sums[5].add_comp(CompSum { sum: st[GUARD_KL], comp: st[GUARD_KL + 1] });
        self.norms[0].add(st[gops::POLICY_STATS]);
        self.norms[2].add(st[SHARED_CTL]);
        self.actor_samples += rows;
        self.actor_batches += 1;
    }

    /// A minibatch that updated the critic (value statistics and norm in `st` are valid)
    fn add_critic(&mut self, rows: usize, st: &[f32]) {
        let vo = gops::POLICY_STATS + gops::NORM_CTL;
        self.sums[4].add_comp(CompSum { sum: st[vo], comp: st[vo + 1] });
        self.norms[1].add(st[vo + gops::VALUE_STATS]);
        self.critic_samples += rows;
        self.critic_batches += 1;
    }

    fn write(&self, ent_coef: f32, stats: &mut IterStats) {
        let actor = |s: CompSum| s.value() / self.actor_samples.max(1) as f32;
        let entropy = actor(self.sums[1]);
        stats.policy = PolicyStats { loss: actor(self.sums[0]) - ent_coef * entropy, entropy, approx_kl: actor(self.sums[2]), clip_frac: actor(self.sums[3]) };
        stats.value_loss = 0.5 * self.sums[4].value() / self.critic_samples.max(1) as f32;
        stats.update_kl = self.sums[5].value() / self.guard_rows.max(1) as f32;
        stats.policy_grad_norm = self.norms[0].value() / self.actor_batches.max(1) as f32;
        stats.value_grad_norm = self.norms[1].value() / self.critic_batches.max(1) as f32;
        stats.shared_grad_norm = self.norms[2].value() / self.actor_batches.max(1) as f32;
        stats.minibatches_run = self.actor_batches;
        stats.critic_updates = self.critic_batches;
    }
}

/// Owns the trainable networks and runs the PPO updates. The whole update runs on the GPU:
/// minibatches are gathered from the GPU rollout and the losses computed by kernels; only the
/// advantages and returns go up and a few statistics come back.
pub struct Learner {
    /// The policy and value networks: with shared layers, the parts after them
    pub policy: Net,
    pub value: Net,
    /// The shared layers, if any
    pub shared: Option<Net>,
    cfg: PpoConfig,
    pub(crate) rng: Rng,
    order: Vec<u32>,
    dev: LearnerBuffers,
}

impl Learner {
    /// The whole policy network (shared layers included) as a CPU network
    pub fn policy_cpu(&self) -> Mlp {
        match &self.shared {
            Some(s) => Mlp::stack(&s.to_cpu(), &self.policy.to_cpu()),
            None => self.policy.to_cpu(),
        }
    }

    /// The whole value network (shared layers included) as a CPU network
    pub fn value_cpu(&self) -> Mlp {
        match &self.shared {
            Some(s) => Mlp::stack(&s.to_cpu(), &self.value.to_cpu()),
            None => self.value.to_cpu(),
        }
    }

    fn whole_dims(&self, net: &Net) -> Vec<usize> {
        match &self.shared {
            Some(s) => s.mlp.dims().iter().chain(&net.mlp.dims()[1..]).copied().collect(),
            None => net.mlp.dims().to_vec(),
        }
    }

    /// Layer sizes of the whole policy network, input to output
    pub fn policy_dims(&self) -> Vec<usize> {
        self.whole_dims(&self.policy)
    }

    /// Layer sizes of the whole value network, input to output
    pub fn value_dims(&self) -> Vec<usize> {
        self.whole_dims(&self.value)
    }

    /// Parameters of the shared layers (0 without them)
    pub fn shared_params(&self) -> usize {
        self.shared.as_ref().map_or(0, |s| s.mlp.num_params())
    }

    /// Parameters of the whole policy network, shared layers included
    pub fn policy_params(&self) -> usize {
        self.shared_params() + self.policy.mlp.num_params()
    }

    /// Parameters of the whole value network, shared layers included
    pub fn value_params(&self) -> usize {
        self.shared_params() + self.value.mlp.num_params()
    }

    /// Trainable parameters, each counted once (the shared layers serve both networks)
    pub fn trainable_params(&self) -> usize {
        self.policy_params() + self.value.mlp.num_params()
    }

    fn update(&mut self, r: &Rollout, g: &RolloutGpu, stats: &mut IterStats) {
        let gpu = self.policy.mlp.gpu().clone();
        let d = self.shared.as_ref().unwrap_or(&self.policy).mlp.in_dim();
        let na = self.policy.out_dim();
        let total = r.len();
        let mb = self.cfg.minibatch_size.min(total);
        let dv = &mut self.dev;
        for (buf, src) in [(&mut dv.adv, &r.advantages), (&mut dv.ret, &r.returns)] {
            buf.ensure(total);
            buf.upload(src);
        }
        dv.order.ensure(total);
        for b in [&mut dv.mb_logp, &mut dv.mb_adv, &mut dv.mb_ret, &mut dv.d_v] {
            b.ensure(mb);
        }
        dv.mb_actions.ensure(mb);
        dv.mb_obs.ensure(mb * d);
        dv.d_logits.ensure(mb * na);
        if let Some(s) = &self.shared {
            dv.d_feat.ensure(mb * s.out_dim());
        }
        if self.order.len() != total {
            self.order = (0..total as u32).collect();
        }
        // The KL guard's reference: the policy as it is now, before this update, on every stride-th
        // rollout row. (The rollout's own log-probabilities are from the collecting policy, which
        // with overlap is an update behind: guarding on them would stop updates for that lag.)
        // Filled in epoch 0, once the first minibatch is known (see there).
        let guard = self.cfg.target_kl.is_some();
        let stride = guard_stride(total);
        if guard {
            let probes = total.div_ceil(stride);
            dv.start_logp.ensure(probes);
            dv.probe_idx.ensure(probes);
        }

        let batches_per_epoch = total.div_ceil(mb);
        dv.stats.ensure(batches_per_epoch * SLOT);
        let mut host_stats = vec![0.0f32; batches_per_epoch * SLOT];

        let mut totals = UpdateTotals::default();
        let mut rejected_policy = None;
        // Once the KL guard stops the actor, its parameters and Adam state stay as they are and
        // the remaining minibatches train the critic only (with shared layers: the value
        // network's own layers, since changing the shared ones would change the policy)
        let mut actor_stopped = false;
        // Non-finite statistics stop every update
        let mut broken = false;
        for epoch in 0..self.cfg.epochs {
            self.rng.shuffle(&mut self.order);
            dv.order.upload(&self.order);
            if guard && epoch == 0 {
                // The first minibatch runs before any update, so its own logits are the reference
                // for its rows (written there); one forward covers the other reference rows
                let mut in_first = vec![false; total];
                for &i in &self.order[..mb] {
                    in_first[i as usize] = true;
                }
                let rest: Vec<u32> = (0..total).step_by(stride).filter(|&i| !in_first[i]).map(|i| i as u32).collect();
                dv.probe_idx.upload(&rest);
                let mut p0 = 0;
                while p0 < rest.len() {
                    let rows = mb.min(rest.len() - p0);
                    let idx = dv.probe_idx.at(p0);
                    gops::gather_rows(&gpu, rows, d, idx, g.obs.ptr(), dv.mb_obs.ptr());
                    gops::gather_rows(&gpu, rows, 1, idx, g.actions.ptr(), dv.mb_actions.ptr());
                    let x = match &mut self.shared {
                        Some(s) => s.forward_dev(&dv.mb_obs, rows).ptr(),
                        None => dv.mb_obs.ptr(),
                    };
                    let logits = self.policy.forward_ptr(x, rows).ptr();
                    gops::action_logp_scatter(&gpu, rows, na, logits, dv.mb_actions.ptr(), idx, stride, dv.start_logp.ptr());
                    p0 += rows;
                }
            }
            let stopped_before = actor_stopped;
            let mut epoch_kl = CompSum::default();
            let mut epoch_samples = 0usize;
            let mut stop_kl = None;
            // (rows, whether the actor was updated, rows in the guard's reference) per minibatch
            let mut slots: Vec<(usize, bool, usize)> = Vec::with_capacity(batches_per_epoch);
            let mut start = 0;
            while start < total {
                let m = mb.min(total - start);
                let slot = slots.len() * SLOT;
                let idx = dv.order.at(start);
                let guard_rows = if guard { self.order[start..start + m].iter().filter(|&&i| i as usize % stride == 0).count() } else { 0 };
                gops::gather_rows(&gpu, m, d, idx, g.obs.ptr(), dv.mb_obs.ptr());
                gops::gather_rows(&gpu, m, 1, idx, g.actions.ptr(), dv.mb_actions.ptr());
                gops::gather_rows(&gpu, m, 1, idx, g.logp.ptr(), dv.mb_logp.ptr());
                gops::gather_rows(&gpu, m, 1, idx, dv.adv.ptr(), dv.mb_adv.ptr());
                gops::gather_rows(&gpu, m, 1, idx, dv.ret.ptr(), dv.mb_ret.ptr());

                // Nothing in a minibatch waits for the GPU: losses, norms and clip factors stay on it
                let (p_stats, p_ctl) = (dv.stats.at(slot), dv.stats.at(slot + gops::POLICY_STATS));
                let (v_stats, v_ctl) = (dv.stats.at(slot + gops::POLICY_STATS + gops::NORM_CTL), dv.stats.at(slot + gops::POLICY_STATS + gops::NORM_CTL + gops::VALUE_STATS));
                // Both networks start from the shared layers' output, computed once
                let x = match &mut self.shared {
                    Some(s) => s.forward_dev(&dv.mb_obs, m).ptr(),
                    None => dv.mb_obs.ptr(),
                };
                let mut actor = !actor_stopped;
                if actor {
                    let logits = self.policy.forward_ptr(x, m).ptr();
                    if guard && epoch == 0 && start == 0 {
                        // Still the policy at the start of the update: the reference for these rows
                        gops::action_logp_scatter(&gpu, m, na, logits, dv.mb_actions.ptr(), idx, stride, dv.start_logp.ptr());
                    }
                    gops::ppo_policy_loss_to(
                        &gpu, &mut dv.scratch, m, na, logits, dv.mb_actions.ptr(), dv.mb_logp.ptr(), dv.mb_adv.ptr(), self.cfg.clip, self.cfg.ent_coef, dv.d_logits.ptr(), p_stats,
                    );
                    if guard {
                        gops::ppo_kl_to(&gpu, &mut dv.scratch, m, na, logits, dv.mb_actions.ptr(), idx, stride, dv.start_logp.ptr(), dv.stats.at(slot + GUARD_KL));
                    }
                    if self.cfg.kl_check_minibatch && guard {
                        let mut checked = [0.0f32; SLOT];
                        dv.stats.download_at(slot, &mut checked);
                        let mean = |i: usize| CompSum { sum: checked[2 * i], comp: checked[2 * i + 1] }.value() / m as f32;
                        // The policy statistics and the guard's KL (the rest of the slot is not written yet)
                        let kl = CompSum { sum: checked[GUARD_KL], comp: checked[GUARD_KL + 1] }.value() / guard_rows.max(1) as f32;
                        let finite = checked[..gops::POLICY_STATS].iter().chain(&checked[GUARD_KL..]).all(|v| v.is_finite());
                        if !finite || kl > 1.5 * self.cfg.target_kl.unwrap() {
                            stop_kl = Some(kl);
                            let entropy = mean(1);
                            rejected_policy = Some(PolicyStats { loss: mean(0) - self.cfg.ent_coef * entropy, entropy, approx_kl: mean(2), clip_frac: mean(3) });
                            stats.update_kl = kl;
                            if !finite {
                                // Nothing is updated from here on, this minibatch included
                                stats.notes.push("stopped PPO updates: non-finite loss statistics".into());
                                broken = true;
                                break;
                            }
                            // The rejected minibatch does not change the actor or its Adam clock;
                            // the critic still learns from it
                            actor_stopped = true;
                            actor = false;
                        }
                    }
                }
                let shared = self.shared.is_some() && actor;
                if actor {
                    self.policy.train_step_input_to(&dv.d_logits, self.cfg.max_grad_norm, p_ctl, shared.then(|| InputGrad::Write(dv.d_feat.ptr())));
                }

                let v = self.value.forward_ptr(x, m).ptr();
                gops::ppo_value_loss_to(&gpu, &mut dv.scratch, m, v, dv.mb_ret.ptr(), dv.d_v.ptr(), v_stats);
                // With shared layers, value_coef times the value gradient is added onto the policy's
                // at their output (fused into the GEMM that computes it)
                self.value.train_step_input_to(&dv.d_v, self.cfg.max_grad_norm, v_ctl, shared.then(|| InputGrad::AddScaled(dv.d_feat.ptr(), self.cfg.value_coef)));
                if let (Some(s), true) = (&mut self.shared, actor) {
                    s.train_step_to(&dv.d_feat, self.cfg.max_grad_norm, dv.stats.at(slot + SHARED_CTL));
                }
                slots.push((m, actor, guard_rows));
                start += m;
            }

            // Fetch completed update statistics once per epoch. Optional pre-update KL checks
            // above read only the policy statistics, before the backward/Adam work is queued.
            let n_stats = slots.len() * SLOT;
            dv.stats.download(&mut host_stats[..n_stats]);
            for (j, &(m, actor, guard_rows)) in slots.iter().enumerate() {
                let st = &host_stats[j * SLOT..(j + 1) * SLOT];
                totals.add_critic(m, st);
                if actor {
                    totals.add_actor(m, guard_rows, st);
                    epoch_kl.add_comp(CompSum { sum: st[GUARD_KL], comp: st[GUARD_KL + 1] });
                    epoch_samples += guard_rows;
                }
            }
            stats.epochs_run = epoch + 1;
            if stopped_before {
                // Critic-only epoch: no actor update to judge
                continue;
            }
            let kl = stop_kl.unwrap_or_else(|| epoch_kl.value() / epoch_samples.max(1) as f32);
            if let Some(target) = self.cfg.target_kl {
                let stopped = stop_kl.is_some() || !kl.is_finite() || kl > 1.5 * target;
                if let Some(schedule) = self.cfg.adaptive_policy_lr {
                    let old_lr = self.policy.adam.lr;
                    self.policy.adam.lr = schedule.next(old_lr, kl, target, stopped);
                    if self.policy.adam.lr != old_lr {
                        stats.notes.push(format!("policy LR {old_lr:.2e} -> {:.2e} (KL {kl:.4})", self.policy.adam.lr));
                    }
                }
                if stopped {
                    stats.kl_stopped = true;
                    actor_stopped = true;
                    if broken || !kl.is_finite() {
                        if !broken {
                            stats.notes.push(format!("stopped PPO updates: non-finite KL after {} actor updates", totals.actor_batches));
                        }
                        break;
                    }
                    if self.cfg.kl_check_minibatch {
                        stats.notes.push(format!(
                            "actor stopped with KL {kl:.4} from the update's start after {} minibatch updates (limit {:.4}); the critic keeps training",
                            totals.actor_batches,
                            1.5 * target
                        ));
                    }
                }
            }
        }
        let rejected_kl = stats.update_kl;
        totals.write(self.cfg.ent_coef, stats);
        if totals.actor_batches == 0 {
            if let Some(policy) = rejected_policy {
                stats.policy = policy;
                stats.update_kl = rejected_kl;
            }
        }
        stats.policy_lr = self.policy.adam.lr;
        stats.explained_variance = r.explained_variance();
    }
}

pub struct Trainer<E: VecEnv> {
    pub collector: Collector<E>,
    pub learner: Learner,
    pub cfg: PpoConfig,
    pub iteration: u64,
    pub total_steps: u64,
    /// Collected, not yet trained on
    ready: Option<(Rollout, RolloutGpu)>,
    spare: Option<(Rollout, RolloutGpu)>,
    pub(crate) rng: Rng,
}

impl<E: VecEnv + Send> Trainer<E> {
    pub fn new(env: E, cfg: PpoConfig, gpu: &Arc<Gpu>) -> Self {
        let (n, d, a) = (env.num_agents(), env.obs_dim(), env.num_actions());
        assert!(n > 0 && cfg.steps_per_iter > 0 && cfg.epochs > 0 && cfg.minibatch_size > 0, "PPO batch sizes and epochs must be positive");
        assert!([cfg.policy_lr, cfg.value_lr, cfg.shared_lr.unwrap_or(0.0)].iter().all(|lr| lr.is_finite() && *lr >= 0.0), "learning rates must be finite and nonnegative");
        assert!(cfg.value_coef.is_finite() && cfg.value_coef >= 0.0, "value_coef must be finite and nonnegative");
        assert!(cfg.target_kl.is_none_or(|v| v.is_finite() && v > 0.0), "target_kl must be positive and finite");
        if let Some(lr) = cfg.adaptive_policy_lr {
            assert!(cfg.target_kl.is_some(), "adaptive policy LR requires target_kl");
            assert!(lr.min.is_finite() && lr.max.is_finite() && lr.min > 0.0 && lr.min <= cfg.policy_lr && cfg.policy_lr <= lr.max,
                "adaptive LR bounds must be finite, positive, and contain policy_lr");
        }
        let mut rng = Rng::new(cfg.seed);
        // Small policy output gain: near-uniform initial action distribution
        let head_in = cfg.shared_hidden.last().copied().unwrap_or(d);
        let policy_mlp = build_mlp(head_in, &cfg.policy_hidden, a, cfg.activation, 0.01, &mut rng);
        let value_mlp = build_mlp(head_in, &cfg.value_hidden, 1, cfg.activation, 1.0, &mut rng);
        // Shared layers: hidden layers throughout (their output has the hidden activation)
        let shared_mlp = (!cfg.shared_hidden.is_empty()).then(|| {
            let mut dims = vec![d];
            dims.extend_from_slice(&cfg.shared_hidden);
            let mut mlp = Mlp::new(&dims, cfg.activation, cfg.activation);
            init::init_orthogonal(&mut mlp, 2f32.sqrt(), 2f32.sqrt(), &mut rng);
            mlp
        });
        let whole = |head: &Mlp| shared_mlp.as_ref().map_or_else(|| head.clone(), |s| Mlp::stack(s, head));
        // Per-agent RNG streams, continued on the GPU (as pairs of 32-bit words)
        let rng_words: Vec<u32> = (0..n).flat_map(|i| rng.fork(i as u64).state().into_iter().flat_map(|s| [s as u32, (s >> 32) as u32])).collect();
        let mut env = env;
        let buf = env.new_buffers();
        let mut buf = buf;
        env.reset(&mut buf.obs);
        let collector = Collector {
            obs_norm: cfg.normalize_obs.then(|| ObsNormalizer::new(d)),
            reward_scaler: cfg.scale_rewards.then(|| RewardScaler::new(n, cfg.gamma)),
            policy: Infer::new(gpu, &whole(&policy_mlp)),
            value: Infer::new(gpu, &whole(&value_mlp)),
            value_head: (!cfg.shared_hidden.is_empty()).then(|| (Infer::new(gpu, &value_mlp), cfg.shared_hidden.len())),
            gpu: gpu.clone(),
            input: DeviceBuffer::zeros(gpu, 0),
            bootstrap_obs: Vec::new(),
            bootstrap_rows: Vec::new(),
            buf,
            raw_host: HostBuffer::new(Some(gpu), n * d),
            mean_host: HostBuffer::new(Some(gpu), d),
            inv_host: HostBuffer::new(Some(gpu), d),
            actions_host: [HostBuffer::new(Some(gpu), n), HostBuffer::new(Some(gpu), n)],
            pipeline: cfg.pipeline,
            use_graphs: cfg.cuda_graphs,
            obs_stage: DeviceBuffer::zeros(gpu, n * d),
            act_stage: DeviceBuffer::zeros(gpu, n),
            logp_stage: DeviceBuffer::zeros(gpu, n),
            warmed: Vec::new(),
            graphs: Vec::new(),
            notes: Vec::new(),
            raw_dev: DeviceBuffer::zeros(gpu, n * d),
            mean_dev: DeviceBuffer::zeros(gpu, d),
            inv_dev: DeviceBuffer::zeros(gpu, d),
            rng_dev: DeviceBuffer::from_slice(gpu, &rng_words),
            episodes: Vec::new(),
            gamma: cfg.gamma,
            gae_lambda: cfg.gae_lambda,
            normalize_advantages: cfg.normalize_advantages,
            env,
            env_secs: 0.0,
            infer_secs: 0.0,
            norm_secs: 0.0,
            gpu_secs: 0.0,
            sample_secs: 0.0,
        };
        let z = || DeviceBuffer::<f32>::zeros(gpu, 0);
        let learner = Learner {
            policy: Net::new(gpu, policy_mlp, cfg.policy_lr),
            value: Net::new(gpu, value_mlp, cfg.value_lr),
            shared: shared_mlp.map(|m| Net::new(gpu, m, cfg.shared_lr.unwrap_or(cfg.policy_lr))),
            cfg: cfg.clone(),
            rng: rng.fork(u64::MAX),
            order: Vec::new(),
            dev: LearnerBuffers {
                adv: z(),
                ret: z(),
                order: DeviceBuffer::zeros(gpu, 0),
                mb_obs: z(),
                mb_actions: DeviceBuffer::zeros(gpu, 0),
                mb_logp: z(),
                mb_adv: z(),
                mb_ret: z(),
                d_logits: z(),
                d_v: z(),
                d_feat: z(),
                start_logp: z(),
                probe_idx: DeviceBuffer::zeros(gpu, 0),
                stats: z(),
                scratch: Scratch::new(gpu),
            },
        };
        // The networks that read raw observations skip always-zero input features (exactly)
        let mut collector = collector;
        let mut learner = learner;
        collector.policy.mlp.skip_zero_inputs();
        collector.value.mlp.skip_zero_inputs();
        match &mut learner.shared {
            Some(s) => s.mlp.skip_zero_inputs(),
            None => {
                learner.policy.mlp.skip_zero_inputs();
                learner.value.mlp.skip_zero_inputs();
            }
        }
        let t = cfg.steps_per_iter;
        Self {
            ready: None,
            spare: Some((Rollout::new(t, n), RolloutGpu::new(gpu, t, n, d))),
            collector,
            learner,
            cfg,
            iteration: 0,
            total_steps: 0,
            rng,
        }
    }

    fn new_rollout(&self) -> (Rollout, RolloutGpu) {
        let (n, d) = (self.collector.env.num_agents(), self.collector.env.obs_dim());
        let t = self.cfg.steps_per_iter;
        (Rollout::new(t, n), RolloutGpu::new(&self.collector.gpu, t, n, d))
    }

    /// Trains on one rollout. With overlap, the next rollout is collected at the same time.
    pub fn iterate(&mut self) -> IterStats {
        let mut stats = IterStats::default();
        let t0 = Instant::now();
        if self.ready.is_none() {
            // First iteration (or overlap off): collect with the current parameters first
            let (mut r, mut g) = self.spare.take().unwrap_or_else(|| self.new_rollout());
            let tc = Instant::now();
            self.collector.collect(&mut r, &mut g);
            stats.collect_secs = tc.elapsed().as_secs_f32();
            self.ready = Some((r, g));
        }
        let current = self.ready.take().unwrap();

        if self.cfg.overlap {
            let (mut nr, mut ng) = self.spare.take().unwrap_or_else(|| self.new_rollout());
            let (collector, learner) = (&mut self.collector, &mut self.learner);
            let (collect_secs, train_secs) = std::thread::scope(|s| {
                let worker = s.spawn(|| {
                    // Inference is latency-bound (one small batch per env step): schedule it ahead of
                    // training, and keep training's GPU queue short only while it runs
                    rlf_cuda::use_high_priority_streams();
                    rlf_cuda::set_latency_work_active(true);
                    let tc = Instant::now();
                    collector.collect(&mut nr, &mut ng);
                    rlf_cuda::set_latency_work_active(false);
                    tc.elapsed().as_secs_f32()
                });
                let tt = Instant::now();
                // Keep the training queue short so the collector's inference is not stuck behind it
                rlf_cuda::set_fine_grained_submission(true);
                learner.update(&current.0, &current.1, &mut stats);
                rlf_cuda::set_fine_grained_submission(false);
                let train = tt.elapsed().as_secs_f32();
                (worker.join().expect("collector thread panicked"), train)
            });
            stats.collect_secs = collect_secs;
            stats.train_secs = train_secs;
            self.ready = Some((nr, ng));
        } else {
            let tt = Instant::now();
            self.learner.update(&current.0, &current.1, &mut stats);
            stats.train_secs = tt.elapsed().as_secs_f32();
        }
        // Breakdown of the collection timed in collect_secs (the one that ran during this call)
        stats.collect_env_secs = self.collector.env_secs;
        stats.collect_infer_secs = self.collector.infer_secs;
        stats.collect_norm_secs = self.collector.norm_secs;
        stats.collect_gpu_secs = self.collector.gpu_secs;
        stats.collect_sample_secs = self.collector.sample_secs;
        // The learner's updates must be complete before the collector's thread reads the parameters
        self.learner.policy.mlp.gpu().sync();
        self.collector.sync_from(&self.learner);
        self.spare = Some(current);

        stats.steps = self.cfg.steps_per_iter * self.collector.env.num_agents();
        self.total_steps += stats.steps as u64;
        self.iteration += 1;
        stats.iteration = self.iteration;
        stats.total_steps = self.total_steps;
        stats.iter_secs = t0.elapsed().as_secs_f32();
        let current = self.spare.as_ref().expect("the rollout just trained on");
        Self::episode_stats(&current.0.episodes, &mut stats);
        stats.reward_components = current.0.reward_components.clone();
        stats.notes.extend(std::mem::take(&mut self.collector.notes));
        stats
    }

    fn episode_stats(episodes: &[EpisodeInfo], stats: &mut IterStats) {
        stats.episodes = episodes.len();
        if episodes.is_empty() {
            return;
        }
        let (mut ret, mut len, mut blue) = (CompSum::default(), CompSum::default(), CompSum::default());
        let (mut n_full, mut n_blue) = (0u32, 0u32);
        for e in episodes {
            // Every end event contributes to reset/goal counts. Only complete episodes
            // contribute to return/length means, so warm-up cannot contaminate them.
            match e.scored_by {
                Some(Team::Blue) => stats.goals_blue += 1,
                Some(Team::Orange) => stats.goals_orange += 1,
                None => {}
            }
            if e.partial { continue; }
            n_full += 1;
            ret.add(e.mean_return);
            len.add(e.length as f32);
            if let Some(b) = e.blue_return {
                blue.add(b);
                n_blue += 1;
            }
        }
        stats.mean_episode_return = (n_full > 0).then(|| ret.value() / n_full as f32);
        stats.mean_episode_length = (n_full > 0).then(|| len.value() / n_full as f32);
        stats.mean_blue_return = (n_blue > 0).then(|| blue.value() / n_blue as f32);
    }

    /// Greedy or sampled actions for raw observations, from the current (trainable) policy
    pub fn act(&mut self, raw_obs: &[f32], greedy: bool) -> Vec<u32> {
        let (d, na) = (self.collector.env.obs_dim(), self.collector.env.num_actions());
        let rows = raw_obs.len() / d;
        let mut x = vec![0.0; raw_obs.len()];
        self.collector.normalize_into(raw_obs, &mut x);
        let logits = match &mut self.learner.shared {
            Some(s) => {
                let feats = s.forward(&x, rows).to_vec();
                self.learner.policy.forward(&feats, rows).to_vec()
            }
            None => self.learner.policy.forward(&x, rows).to_vec(),
        };
        let mut lp = vec![0.0f32; na];
        logits
            .chunks(na)
            .map(|z| {
                log_softmax(z, &mut lp);
                (if greedy { crate::dist::argmax(&lp) } else { sample(&lp, &mut self.rng) }) as u32
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partial_warmup_episodes_count_ends_but_not_return_means() {
        let partial = EpisodeInfo { mode: rlf_env::GameMode::Soccar, env: 0, length: 100, mean_return: 100.0, blue_return: Some(100.0), scored_by: Some(Team::Blue), truncated: false, partial: true };
        let full = EpisodeInfo { length: 8, mean_return: 2.0, blue_return: Some(3.0), scored_by: None, partial: false, ..partial };
        let mut stats = IterStats::default();
        Trainer::<crate::cartpole::CartPole>::episode_stats(&[partial, full], &mut stats);
        assert_eq!((stats.episodes, stats.goals_blue), (2, 1));
        assert_eq!((stats.mean_episode_return, stats.mean_episode_length, stats.mean_blue_return), (Some(2.0), Some(8.0), Some(3.0)));
        let mut stats = IterStats::default();
        Trainer::<crate::cartpole::CartPole>::episode_stats(&[partial], &mut stats);
        assert_eq!(stats.episodes, 1);
        assert!(stats.mean_episode_return.is_none() && stats.mean_episode_length.is_none());
    }

    struct BootstrapEnv { ticks: [usize; 6] }

    impl VecEnv for BootstrapEnv {
        fn num_agents(&self) -> usize { 6 }
        fn obs_dim(&self) -> usize { 1 }
        fn num_actions(&self) -> usize { 2 }
        fn new_buffers(&self) -> StepBuffers {
            StepBuffers { obs: vec![0.0; 6], final_obs: vec![0.0; 6], rewards: vec![0.0; 6], terminated: vec![0; 6], truncated: vec![0; 6], episodes: Vec::new() }
        }
        fn reset(&mut self, obs: &mut [f32]) {
            self.ticks.fill(0);
            for (i, v) in obs.iter_mut().enumerate() { *v = i as f32 + 1.0; }
        }
        fn step(&mut self, actions: &[u32], buf: &mut StepBuffers) { self.step_range(0, 6, actions, buf); }
        fn split_point(&self) -> Option<usize> { Some(3) }
        fn step_range(&mut self, start: usize, end: usize, _actions: &[u32], buf: &mut StepBuffers) {
            buf.episodes.clear();
            for i in start..end {
                self.ticks[i] += 1;
                let final_obs = self.ticks[i] as f32 * 10.0 + i as f32;
                buf.final_obs[i] = final_obs;
                buf.truncated[i] = (i % 3 == 0) as u8;
                buf.terminated[i] = (i % 3 == 1) as u8;
                buf.obs[i] = if i % 3 == 2 { final_obs } else { -final_obs };
                buf.rewards[i] = 1.0 + i as f32 * 0.25;
            }
        }
    }

    #[test]
    fn batched_bootstraps_keep_historical_normalization_and_gae() {
        let gpu = match Gpu::new(0) {
            Ok(g) => g,
            Err(e) => return println!("skipping: no CUDA GPU ({e})"),
        };
        for normalize in [false, true] {
            for pipeline in [false, true] {
                for scale_rewards in [false, true] {
                    let cfg = PpoConfig { steps_per_iter: 3, policy_hidden: vec![], value_hidden: vec![], normalize_obs: normalize, scale_rewards, ..PpoConfig::default() };
                    let mut trainer = Trainer::new(BootstrapEnv { ticks: [0; 6] }, cfg, &gpu);
                    let c = &mut trainer.collector;
                    // An affine critic makes the reference independent of GPU tiling/batch size.
                    c.value.mlp.params.upload(&[2.0, 1.0]);
                    let mut rollout = Rollout::new(3, 6);
                    let mut reference = Rollout::new(3, 6);
                    for t in 0..3 {
                        let ranges = if pipeline { vec![(0, 3, 0), (3, 3, 1)] } else { vec![(0, 6, 0)] };
                        for (start, len, slot) in ranges {
                            if let Some(norm) = &mut c.obs_norm {
                                let observed: Vec<f32> = (start..start + len).map(|i| (t * 40 + i + 1) as f32).collect();
                                norm.update(&observed, len);
                            }
                            c.finish(&mut rollout, t, start, len, slot);
                            for i in start..start + len {
                                let k = t * 6 + i;
                                reference.rewards[k] = rollout.rewards[k];
                                reference.dones[k] = rollout.dones[k];
                                if c.buf.truncated[i] != 0 {
                                    let mut normalized = [0.0];
                                    c.normalize_into(&c.buf.final_obs[i..i + 1], &mut normalized);
                                    let v = 2.0f32.mul_add(normalized[0], 1.0);
                                    reference.rewards[k] = c.gamma.mul_add(v, reference.rewards[k]);
                                }
                            }
                        }
                    }
                    // Make the final statistics very different; queued terminal states must keep
                    // their original normalization, while the last observations use the new one.
                    if let Some(norm) = &mut c.obs_norm { norm.update(&[10000.0, -10000.0], 2); }
                    let mut normalized_last = vec![0.0; 6];
                    c.normalize_into(&c.buf.obs, &mut normalized_last);
                    let want_last: Vec<f32> = normalized_last.iter().map(|&x| 2.0f32.mul_add(x, 1.0)).collect();
                    let last = c.complete_bootstraps(&mut rollout);
                    assert_eq!(last, want_last);
                    assert_eq!(rollout.rewards, reference.rewards, "normalize={normalize} pipeline={pipeline} scale={scale_rewards}");
                    assert!(c.bootstrap_obs.is_empty() && c.bootstrap_rows.is_empty());
                    c.complete_bootstraps(&mut rollout);
                    assert_eq!(rollout.rewards, reference.rewards, "bootstrap was added twice");
                    rollout.compute_gae(&last, c.gamma, c.gae_lambda);
                    reference.compute_gae(&want_last, c.gamma, c.gae_lambda);
                    assert_eq!(rollout.advantages, reference.advantages);
                    assert_eq!(rollout.returns, reference.returns);
                }
            }
        }
    }

    #[test]
    fn batched_bootstraps_cross_value_chunk_boundary() {
        let gpu = match Gpu::new(0) {
            Ok(g) => g,
            Err(e) => return println!("skipping: no CUDA GPU ({e})"),
        };
        // Two agents truncate each step: leave a partial final chunk containing both
        // bootstrap rows and the six final observations.
        let steps = VALUE_CHUNK / 2 + 1;
        let cfg = PpoConfig { steps_per_iter: steps, policy_hidden: vec![], value_hidden: vec![], normalize_obs: false, scale_rewards: false, ..PpoConfig::default() };
        let mut trainer = Trainer::new(BootstrapEnv { ticks: [0; 6] }, cfg, &gpu);
        let c = &mut trainer.collector;
        c.value.mlp.params.upload(&[2.0, 1.0]);
        let mut rollout = Rollout::new(steps, 6);
        for t in 0..steps { c.finish(&mut rollout, t, 0, 6, 0); }
        let last = c.complete_bootstraps(&mut rollout);
        for t in 0..steps {
            for i in 0..6 {
                let reward = 1.0 + i as f32 * 0.25;
                let want = if i % 3 == 0 {
                    let value = 2.0f32.mul_add((t + 1) as f32 * 10.0 + i as f32, 1.0);
                    c.gamma.mul_add(value, reward)
                } else { reward };
                assert_eq!(rollout.rewards[t * 6 + i], want);
            }
        }
        let want_last: Vec<f32> = c.buf.obs.iter().map(|&x| 2.0f32.mul_add(x, 1.0)).collect();
        assert_eq!(last, want_last);
    }

    /// With shared layers the rollout's values come from the policy's shared output at each step
    /// (graphs and the two-half pipeline on): they must be the value network's values for the
    /// stored observations
    #[test]
    fn shared_layer_values_match_the_value_network() {
        let gpu = match Gpu::new(0) {
            Ok(g) => g,
            Err(e) => return println!("skipping: no CUDA GPU ({e})"),
        };
        for (pipeline, cuda_graphs) in [(false, false), (true, true)] {
            let cfg = PpoConfig { steps_per_iter: 6, shared_hidden: vec![48, 40], policy_hidden: vec![32], value_hidden: vec![24], pipeline, cuda_graphs, ..PpoConfig::default() };
            let mut trainer = Trainer::new(crate::cartpole::CartPole::new(300, 7), cfg, &gpu);
            // Train a little so the value network is not at its initialization
            for _ in 0..2 {
                trainer.iterate();
            }
            let (mut r, mut g) = trainer.new_rollout();
            let c = &mut trainer.collector;
            c.collect(&mut r, &mut g);
            let rows = r.len();
            let want = c.value.mlp.forward_from(g.obs.ptr(), rows).to_vec();
            let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-6);
            let worst = r.values.iter().zip(&want).map(|(a, b)| (a - b).abs() / scale).fold(0.0f32, f32::max);
            assert!(worst < 1e-5, "pipeline {pipeline}: per-step values differ from the value network by {worst:e} (relative to max)");
        }
    }

    #[test]
    fn partial_minibatches_are_weighted_by_samples() {
        let mut totals = UpdateTotals::default();
        for (rows, loss, entropy, kl, mse, pg, vg) in [(3, 2.0, 4.0, 0.01, 4.0, 1.0, 2.0), (1, 10.0, 2.0, 0.1, 16.0, 3.0, 4.0)] {
            let mut st = [0.0; SLOT];
            st[0] = loss * rows as f32;
            st[2] = entropy * rows as f32;
            st[4] = kl * rows as f32;
            st[6] = 1.0; // One clipped sample in each minibatch.
            st[gops::POLICY_STATS] = pg;
            let vo = gops::POLICY_STATS + gops::NORM_CTL;
            st[vo] = mse * rows as f32;
            st[vo + gops::VALUE_STATS] = vg;
            totals.add_actor(rows, rows, &st);
            totals.add_critic(rows, &st);
        }
        let mut got = IterStats::default();
        totals.write(0.0, &mut got);
        assert_eq!(got.policy.loss, 4.0);
        assert_eq!(got.policy.entropy, 3.5);
        assert!((got.policy.approx_kl - 0.0325).abs() < 1e-7);
        assert_eq!(got.policy.clip_frac, 0.5);
        assert_eq!(got.value_loss, 3.5);
        assert_eq!(got.policy_grad_norm, 2.0);
        assert_eq!(got.value_grad_norm, 3.0);
        assert_eq!(got.minibatches_run, 2);
    }

    #[test]
    fn adaptive_lr_respects_kl_and_bounds() {
        let schedule = AdaptiveLr { min: 1e-4, max: 3e-3 };
        assert_eq!(schedule.next(1e-3, 0.001, 0.03, false), 1e-3 * 1.5);
        assert_eq!(schedule.next(1e-3, 0.1, 0.03, false), 1e-3 / 1.5);
        assert_eq!(schedule.next(1e-3, 0.03, 0.03, false), 1e-3);
        assert_eq!(schedule.next(1e-3, 0.0, 0.03, false), 1e-3);
        assert_eq!(schedule.next(1e-3, 0.01, 0.03, true), 1e-3 / 1.5);
        assert_eq!(schedule.next(1e-3, f32::NAN, 0.03, false), 1e-3 / 1.5);
        assert_eq!(schedule.next(3e-3, 0.001, 0.03, false), 3e-3);
        assert_eq!(schedule.next(1e-4, 0.1, 0.03, false), 1e-4);
    }

    /// The KL guard measures drift from the policy at the start of the update: a large gap to
    /// the collecting policy (overlap lag) alone never stops the actor, a too-large update does
    /// (actor and shared layers then frozen, the critic keeps its whole budget), and non-finite
    /// statistics stop both
    #[test]
    fn kl_guard_judges_the_update_and_keeps_training_the_critic() {
        let gpu = match Gpu::new(0) {
            Ok(g) => g,
            Err(e) => return println!("skipping: no CUDA GPU ({e})"),
        };
        // (case, old log-prob, policy LR, adaptive LR bounds)
        let cases = [("lag only", -4.0, 1e-5, AdaptiveLr { min: 1e-6, max: 1e-4 }), ("large update", -0.7, 0.5, AdaptiveLr { min: 0.01, max: 1.0 }), ("non-finite", f32::NAN, 1e-3, AdaptiveLr { min: 1e-4, max: 3e-3 })];
        for shared_hidden in [vec![], vec![8]] {
            for (name, old_logp, policy_lr, bounds) in cases {
                let cfg = PpoConfig {
                    steps_per_iter: 2, minibatch_size: 16, epochs: 3,
                    shared_hidden: shared_hidden.clone(), policy_hidden: vec![8], value_hidden: vec![8], policy_lr, value_lr: 1e-3,
                    normalize_obs: false, scale_rewards: false, target_kl: Some(0.01), kl_check_minibatch: true,
                    adaptive_policy_lr: Some(bounds), ..PpoConfig::default()
                };
                let mut trainer = Trainer::new(crate::cartpole::CartPole::new(16, 4), cfg, &gpu);
                let l = &mut trainer.learner;
                let value = l.value.to_cpu();
                let mut r = Rollout::new(2, 16);
                r.advantages.fill(-1.0);
                r.returns.fill(1.0);
                let mut data = RolloutGpu::new(&gpu, 2, 16, 4);
                // Varied observations, so the policy's outputs differ between rows
                data.obs.upload(&(0..32 * 4).map(|i| ((i * 37 % 11) as f32 - 5.0) * 0.2).collect::<Vec<_>>());
                data.logp.upload(&vec![old_logp; 32]);
                let mut stats = IterStats::default();
                l.update(&r, &data, &mut stats);
                let case = format!("{name}, shared {shared_hidden:?}");
                let shared_steps = l.shared.as_ref().map(|s| s.adam.state().2);
                match name {
                    "lag only" => {
                        assert!(stats.policy.approx_kl > 0.015, "{case}: the test needs a large gap to the collecting policy ({})", stats.policy.approx_kl);
                        assert!(!stats.kl_stopped, "{case}: lag alone stopped the actor (update KL {})", stats.update_kl);
                        assert_eq!((stats.minibatches_run, stats.critic_updates), (6, 6), "{case}");
                        assert_eq!(l.policy.adam.state().2, 6, "{case}");
                    }
                    "large update" => {
                        // The first minibatch starts at the reference (KL 0); its huge step trips the next
                        assert!(stats.kl_stopped, "{case}");
                        assert_eq!(stats.minibatches_run, 1, "{case}");
                        assert_eq!(l.policy.adam.state().2, 1, "{case}");
                        if let Some(steps) = shared_steps {
                            assert_eq!(steps, 1, "{case}: the shared layers stop with the actor");
                        }
                        assert_eq!(stats.critic_updates, 6, "{case}");
                        assert_eq!(l.value.adam.state().2, 6, "{case}");
                        assert_ne!(l.value.to_cpu().params(), value.params(), "{case}: the critic must learn");
                        assert_eq!(stats.policy_lr, policy_lr / 1.5, "{case}");
                    }
                    _ => {
                        assert!(stats.kl_stopped, "{case}");
                        assert_eq!((stats.minibatches_run, stats.critic_updates), (0, 0), "{case}");
                        assert_eq!((l.policy.adam.state().2, l.value.adam.state().2), (0, 0), "{case}");
                        assert_eq!(shared_steps.unwrap_or(0), 0, "{case}");
                        assert_eq!(l.value.to_cpu().params(), value.params(), "{case}");
                        assert_eq!(stats.policy_lr, policy_lr / 1.5, "{case}");
                    }
                }
                assert_eq!(l.value.adam.lr, 1e-3, "{case}");
            }
        }
    }
}
