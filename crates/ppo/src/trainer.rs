//! GPU-resident Proximal Policy Optimization with separate or shared actor/critic networks.
//!
//! The trainer is split in two: the `Collector` steps the environments and acts with an
//! inference-only copy of the networks, and the `Learner` owns the trainable networks. With
//! `overlap` on, the next rollout is collected (CPU-heavy) while the current one is trained on
//! (GPU-heavy), so an iteration costs max(collect, train) instead of their sum. The collected
//! actions then come from the policy one update behind. Stored behavior log-probabilities give
//! the correct action importance ratios, but policy lag remains; KL checks monitor policy drift.
//! `fresh_gae` keeps the collected normalized observations but prepares all value targets from
//! the learner's current critic before updating either network. `continue_critic_after_kl` lets
//! a finite policy KL stop leave the remaining fixed-target critic budget intact.

use crate::buffer::Rollout;
use crate::dist::{log_softmax, sample};
use crate::loss::PolicyStats;
use crate::net::{Infer, Net};
use crate::normalize::{ObsNormalizer, RewardScaler};
use crate::VecEnv;
use rayon::prelude::*;
use rlf_common::{CompSum, Rng};
use rlf_cuda::ops::{self as gops, Scratch};
use rlf_cuda::{DeviceBuffer, Gpu, HostBuffer};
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
    /// Share every hidden layer and use one joint output head, gradient clip and optimizer.
    pub shared_network: bool,
    /// Weight of the value gradient in the shared objective (applied exactly once).
    pub shared_value_coef: f32,
    pub max_grad_norm: f32,
    /// Stop further updates when approximate KL exceeds 1.5 × this
    pub target_kl: Option<f32>,
    /// Check KL before each optimizer update. False retains one check after each epoch.
    pub kl_check_minibatch: bool,
    /// A finite KL rejection freezes the policy while the critic finishes its configured budget.
    pub continue_critic_after_kl: bool,
    /// Prepare values, time-limit bootstraps and GAE with the learner's current critic.
    pub fresh_gae: bool,
    /// Optional bounded learning-rate adaptation; shared mode also changes the critic rate.
    pub adaptive_policy_lr: Option<AdaptiveLr>,
    pub policy_hidden: Vec<usize>,
    pub value_hidden: Vec<usize>,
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
            shared_network: false,
            shared_value_coef: 1.0,
            max_grad_norm: 0.5,
            target_kl: Some(0.03),
            kl_check_minibatch: false,
            continue_critic_after_kl: false,
            fresh_gae: false,
            adaptive_policy_lr: None,
            policy_hidden: vec![512, 512],
            value_hidden: vec![512, 512],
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
    /// Shared mode reports the same pre-clipping joint-gradient norm for both heads.
    pub policy_grad_norm: f32,
    pub value_grad_norm: f32,
    /// Epochs containing optimizer submissions (separate) or accepted joint steps (shared),
    /// including partial epochs.
    pub policy_epochs_run: usize,
    pub value_epochs_run: usize,
    /// Separate mode retains submission counts; shared counts are accepted joint updates.
    pub policy_minibatches_run: usize,
    pub value_minibatches_run: usize,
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

fn build_joint(input: usize, hidden: &[usize], actions: usize, act: Activation, rng: &mut Rng) -> Mlp {
    let mut dims = Vec::with_capacity(hidden.len() + 2);
    dims.push(input);
    dims.extend_from_slice(hidden);
    dims.push(actions + 1);
    let mut mlp = Mlp::new(&dims, act, Activation::Identity);
    let last = mlp.num_layers() - 1;
    for layer in 0..last {
        let (weights, _) = mlp.layer_ranges(layer);
        init::orthogonal(&mut mlp.params_mut()[weights], dims[layer + 1], dims[layer], 2.0f32.sqrt(), rng);
    }
    let (weights, _) = mlp.layer_ranges(last);
    let width = dims[last];
    let head = &mut mlp.params_mut()[weights];
    init::orthogonal(&mut head[..actions * width], actions, width, 0.01, rng);
    init::orthogonal(&mut head[actions * width..], 1, width, 1.0, rng);
    mlp
}

/// Extract one conventional inference head from downloaded joint parameters.
fn joint_head(joint: &Mlp, first: usize, outputs: usize) -> Mlp {
    let mut dims = joint.dims().to_vec();
    let input = dims[dims.len() - 2];
    let joint_outputs = *dims.last().unwrap();
    let prefix = joint.num_params() - joint_outputs * (input + 1);
    *dims.last_mut().unwrap() = outputs;
    let mut head = Mlp::new(&dims, joint.hidden_act, joint.output_act);
    head.params_mut()[..prefix].copy_from_slice(&joint.params()[..prefix]);
    head.params_mut()[prefix..prefix + outputs * input].copy_from_slice(&joint.params()[prefix + first * input..prefix + (first + outputs) * input]);
    let bias = prefix + joint_outputs * input;
    head.params_mut()[prefix + outputs * input..].copy_from_slice(&joint.params()[bias + first..bias + first + outputs]);
    head
}

fn split_joint(joint: &Mlp, actions: usize) -> (Mlp, Mlp) {
    (joint_head(joint, 0, actions), joint_head(joint, actions, 1))
}

fn join_heads(policy: &Mlp, value: &Mlp) -> Mlp {
    let mut dims = policy.dims().to_vec();
    let actions = *dims.last().unwrap();
    let input = dims[dims.len() - 2];
    let prefix = policy.num_params() - actions * (input + 1);
    *dims.last_mut().unwrap() += 1;
    let mut joint = Mlp::new(&dims, policy.hidden_act, policy.output_act);
    joint.params_mut()[..prefix + actions * input].copy_from_slice(&policy.params()[..prefix + actions * input]);
    joint.params_mut()[prefix + actions * input..prefix + (actions + 1) * input].copy_from_slice(&value.params()[prefix..prefix + input]);
    let bias = prefix + (actions + 1) * input;
    joint.params_mut()[bias..bias + actions].copy_from_slice(&policy.params()[prefix + actions * input..]);
    joint.params_mut()[bias + actions] = value.params()[prefix + input];
    joint
}

enum Models {
    Separate { policy: Net, value: Net },
    Shared { joint: Net },
}

impl Models {
    fn primary(&self) -> &Net {
        match self { Self::Separate { policy, .. } => policy, Self::Shared { joint } => joint }
    }
    fn primary_mut(&mut self) -> &mut Net {
        match self { Self::Separate { policy, .. } => policy, Self::Shared { joint } => joint }
    }
}

/// Rows per batched value forward over a finished rollout (bounds the activation memory: 4 x 1024
/// hidden at 16k rows is ~400 MB)
const VALUE_CHUNK: usize = 16384;

/// The GPU side of a rollout: collector-written normalized observations, actions and logp stay
/// on device. Batched values are prepared by the collector or learner and downloaded for GAE.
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

/// Reused staging for one value snapshot's rollout values and bootstrap targets. The same
/// preparation runs either in the collector (legacy) or at learner entry, never in both.
struct GaeBuffers {
    input: DeviceBuffer<f32>,
    bootstrap_values: Vec<f32>,
    values: DeviceBuffer<f32>,
}

impl GaeBuffers {
    fn new(gpu: &Arc<Gpu>) -> Self {
        Self { input: DeviceBuffer::zeros(gpu, 0), bootstrap_values: Vec::new(), values: DeviceBuffer::zeros(gpu, 0) }
    }

    fn prepare(&mut self, value: &mut rlf_cuda::GpuMlp, r: &mut Rollout, g: &mut RolloutGpu, gamma: f32, lambda: f32, normalize: bool) {
        self.prepare_model(value, None, true, VALUE_CHUNK, r, g, gamma, lambda, normalize);
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_model(&mut self, value: &mut rlf_cuda::GpuMlp, actions: Option<usize>, recompute: bool, chunk: usize, r: &mut Rollout, g: &mut RolloutGpu, gamma: f32, lambda: f32, normalize: bool) {
        if !r.gae_pending { return; }
        let d = value.in_dim();
        let total = r.len();
        let mut start = 0;
        if recompute {
            while start < total {
                let rows = VALUE_CHUNK.min(total - start);
                let gpu = value.gpu().clone();
                let out = value.forward_from(g.obs.at(start * d), rows);
                if let Some(actions) = actions {
                    gops::split_actor_value(&gpu, rows, actions, out.ptr(), 0, g.values.at(start));
                } else {
                    out.copy_into(&mut g.values, start, rows);
                }
                start += rows;
            }
        }
        g.values.download(&mut r.values);
        let pending = r.bootstrap_rows.len();
        let rows = pending + r.agents;
        assert_eq!(r.bootstrap_obs.len(), rows * d);
        let fixed_batch = actions.is_some() && !recompute;
        self.input.ensure(if fixed_batch { chunk * d } else { rows.min(chunk).next_power_of_two().min(chunk) * d });
        self.bootstrap_values.resize(rows, 0.0);
        for (obs, values) in r.bootstrap_obs.chunks(chunk * d).zip(self.bootstrap_values.chunks_mut(chunk)) {
            self.input.upload(obs);
            let gpu = value.gpu().clone();
            let out = value.forward(&self.input, if fixed_batch { chunk } else { values.len() });
            if let Some(actions) = actions {
                self.values.ensure(values.len());
                gops::split_actor_value(&gpu, values.len(), actions, out.ptr(), 0, self.values.ptr());
                self.values.download(values);
            } else {
                out.download(values);
            }
        }
        for (&row, &v) in r.bootstrap_rows.iter().zip(&self.bootstrap_values) {
            r.rewards[row] = gamma.mul_add(v, r.rewards[row]);
        }
        r.compute_gae(&self.bootstrap_values[pending..], gamma, lambda);
        if normalize { r.normalize_advantages(); }
        r.gae_pending = false;
    }
}

/// Steps the environments and fills rollouts, acting with inference-only network copies.
///
/// Per step, the GPU does all the per-agent math: the raw observations go up (pinned), a kernel
/// normalizes them straight into the GPU rollout, the policy runs and a kernel samples the actions
/// (per-agent RNG streams, the same generator as the CPU). Only the actions come back, with a
/// single wait. The running observation statistics are kept on the CPU (double-word sums) and
/// their mean / inverse std go up each step. Shared inference records the value alongside the
/// sampled action; only bootstraps need another forward. `fresh_gae` instead defers value
/// recomputation and GAE to the learner's current snapshot.
pub struct Collector<E: VecEnv> {
    pub env: E,
    pub obs_norm: Option<ObsNormalizer>,
    pub reward_scaler: Option<RewardScaler>,
    policy: Infer,
    value: Option<Infer>,
    shared: bool,
    fresh_gae: bool,
    gpu: Arc<Gpu>,
    gae: GaeBuffers,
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
    /// fixed), and small device copies move observations/actions/logp plus shared values into step t
    use_graphs: bool,
    obs_stage: DeviceBuffer<f32>,
    act_stage: DeviceBuffer<u32>,
    logp_stage: DeviceBuffer<f32>,
    logits_stage: DeviceBuffer<f32>,
    values_stage: DeviceBuffer<f32>,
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

    /// Snapshot the final next observations before another collection changes normalization.
    /// Truncation rows were normalized at their own step and are never normalized again.
    fn finish_observations(&self, r: &mut Rollout) {
        let first = r.bootstrap_obs.len();
        r.bootstrap_obs.extend_from_slice(&self.buf.obs);
        if let Some(norm) = &self.obs_norm { norm.apply_in_place(&mut r.bootstrap_obs[first..]); }
        r.gae_pending = true;
    }

    pub fn sync_from(&mut self, learner: &Learner) {
        self.policy.copy_params_from(&learner.models.primary().mlp);
        if let (Some(collector_value), Models::Separate { value, .. }) = (&mut self.value, &learner.models) {
            collector_value.copy_params_from(&value.mlp);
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
    fn enqueue(&mut self, start: usize, len: usize, slot: usize, obs_out: rlf_cuda::DevPtr, act_out: rlf_cuda::DevPtr, logp_out: rlf_cuda::DevPtr, value_out: rlf_cuda::DevPtr) {
        let (d, na) = (self.env.obs_dim(), self.env.num_actions());
        let gpu = self.gpu.clone();
        let clip = self.obs_norm.as_ref().map_or(f32::INFINITY, |o| o.clip);
        Self::stage(&mut self.raw_dev, &self.raw_host, len * d);
        Self::stage(&mut self.mean_dev, &self.mean_host, d);
        Self::stage(&mut self.inv_dev, &self.inv_host, d);
        rlf_cuda::ops::normalize_obs(&gpu, len, d, self.raw_dev.ptr(), self.mean_dev.ptr(), self.inv_dev.ptr(), clip, obs_out);
        let output = self.policy.mlp.forward_from(obs_out, len).ptr();
        let logits = if self.shared {
            gops::split_actor_value(&gpu, len, na, output, self.logits_stage.ptr(), value_out);
            self.logits_stage.ptr()
        } else { output };
        rlf_cuda::ops::sample_actions(&gpu, len, na, logits, self.rng_dev.at(start * 8), act_out, logp_out);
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
            let values = if self.shared && !self.fresh_gae { g.values.at(o) } else { 0 };
            self.enqueue(start, len, slot, g.obs.at(o * d), g.actions.at(o), g.logp.at(o), values);
            return;
        }
        let key = (start, len, slot);
        let (os, acs, ls, vs) = (self.obs_stage.ptr(), self.act_stage.ptr(), self.logp_stage.ptr(), self.values_stage.ptr());
        if let Some(k) = self.graphs.iter().position(|(gk, _)| *gk == key) {
            self.graphs[k].1.launch();
        } else if self.warmed.contains(&key) {
            // Second time this half runs: every buffer has its size now, so record it
            let gpu = self.gpu.clone();
            match gpu.capture(|| self.enqueue(start, len, slot, os, acs, ls, vs)) {
                Ok(graph) => {
                    graph.launch();
                    self.graphs.push((key, graph));
                }
                Err(e) => {
                    // Nothing recorded ran: run it normally, and stay on the normal path from now on
                    self.notes.push(format!("CUDA graphs disabled ({e}), using normal launches"));
                    self.use_graphs = false;
                    self.enqueue(start, len, slot, os, acs, ls, vs);
                }
            }
        } else {
            self.enqueue(start, len, slot, os, acs, ls, vs);
            self.warmed.push(key);
        }
        self.obs_stage.copy_into(&mut g.obs, o * d, len * d);
        self.act_stage.copy_into(&mut g.actions, o, len);
        self.logp_stage.copy_into(&mut g.logp, o, len);
        if self.shared && !self.fresh_gae { self.values_stage.copy_into(&mut g.values, o, len); }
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
        let first = r.bootstrap_obs.len();
        for i in start..end {
            if self.buf.truncated[i] != 0 && self.buf.terminated[i] == 0 {
                r.bootstrap_obs.extend_from_slice(&self.buf.final_obs[i * d..(i + 1) * d]);
                r.bootstrap_rows.push(t * n + i);
            }
        }
        if let Some(norm) = &self.obs_norm { norm.apply_in_place(&mut r.bootstrap_obs[first..]); }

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
        r.bootstrap_obs.clear();
        r.bootstrap_rows.clear();
        r.gae_pending = false;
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

        self.finish_observations(r);
        if let Some(value) = &mut self.value {
            self.gae.prepare(&mut value.mlp, r, g, self.gamma, self.gae_lambda, self.normalize_advantages);
        } else if self.shared && !self.fresh_gae {
            // Never grow the inference workspace after graph capture: bootstrap forwards fit
            // within a warmed half-step, preserving every captured activation/scratch address.
            let chunk = self.env.split_point().filter(|_| self.pipeline).map_or(r.agents, |h| h.min(r.agents - h));
            self.gae.prepare_model(&mut self.policy.mlp, Some(self.env.num_actions()), false, chunk, r, g, self.gamma, self.gae_lambda, self.normalize_advantages);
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
    logits: DeviceBuffer<f32>,
    values: DeviceBuffer<f32>,
    d_joint: DeviceBuffer<f32>,
    joint_ctl: DeviceBuffer<f32>,
    /// Per-minibatch stats written by the GPU during an epoch, downloaded once at its end
    stats: DeviceBuffer<f32>,
    scratch: Scratch,
}

/// Floats per minibatch in `LearnerBuffers::stats`: policy loss sums, policy norm control,
/// value loss sums, value norm control
const SLOT: usize = gops::POLICY_STATS + gops::NORM_CTL + gops::VALUE_STATS + gops::NORM_CTL;

/// Loss statistics are sample-weighted, while gradient norms describe optimizer steps.
#[derive(Default)]
struct UpdateTotals {
    sums: [CompSum; 5],
    norms: [CompSum; 2],
    samples: [usize; 2],
    batches: [usize; 2],
}

impl UpdateTotals {
    fn add(&mut self, rows: usize, st: &[f32], policy_updated: bool) {
        if policy_updated {
            for k in 0..4 { self.sums[k].add_comp(CompSum { sum: st[2 * k], comp: st[2 * k + 1] }); }
            self.norms[0].add(st[gops::POLICY_STATS]);
            self.samples[0] += rows;
            self.batches[0] += 1;
        }
        let vo = gops::POLICY_STATS + gops::NORM_CTL;
        self.sums[4].add_comp(CompSum { sum: st[vo], comp: st[vo + 1] });
        self.norms[1].add(st[vo + gops::VALUE_STATS]);
        self.samples[1] += rows;
        self.batches[1] += 1;
    }

    fn write(&self, ent_coef: f32, stats: &mut IterStats) {
        let mean = |s: CompSum| s.value() / self.samples[0].max(1) as f32;
        let entropy = mean(self.sums[1]);
        stats.policy = PolicyStats { loss: mean(self.sums[0]) - ent_coef * entropy, entropy, approx_kl: mean(self.sums[2]), clip_frac: mean(self.sums[3]) };
        stats.value_loss = 0.5 * (self.sums[4].value() / self.samples[1].max(1) as f32);
        stats.policy_grad_norm = self.norms[0].value() / self.batches[0].max(1) as f32;
        stats.value_grad_norm = self.norms[1].value() / self.batches[1].max(1) as f32;
        stats.policy_minibatches_run = self.batches[0];
        stats.value_minibatches_run = self.batches[1];
    }
}

/// Owns the trainable networks and runs the PPO updates. The whole update runs on the GPU:
/// minibatches are gathered from the GPU rollout and the losses computed by kernels; only the
/// advantages and returns go up and a few statistics come back.
pub struct Learner {
    models: Models,
    policy_dims: Vec<usize>,
    value_dims: Vec<usize>,
    cfg: PpoConfig,
    pub(crate) rng: Rng,
    order: Vec<u32>,
    gae: GaeBuffers,
    dev: LearnerBuffers,
}

impl Learner {
    pub fn is_shared(&self) -> bool { matches!(self.models, Models::Shared { .. }) }
    pub fn policy_dims(&self) -> &[usize] { &self.policy_dims }
    pub fn value_dims(&self) -> &[usize] { &self.value_dims }
    pub fn policy_lr(&self) -> f32 { self.models.primary().adam.lr }
    pub fn set_policy_lr(&mut self, lr: f32) { self.models.primary_mut().adam.lr = lr; }
    pub fn policy_optimizer(&self) -> &gops::GpuAdam { &self.models.primary().adam }
    pub fn policy_optimizer_mut(&mut self) -> &mut gops::GpuAdam { &mut self.models.primary_mut().adam }
    pub fn value_optimizer(&self) -> Option<&gops::GpuAdam> {
        match &self.models { Models::Separate { value, .. } => Some(&value.adam), Models::Shared { .. } => None }
    }
    pub fn value_optimizer_mut(&mut self) -> Option<&mut gops::GpuAdam> {
        match &mut self.models { Models::Separate { value, .. } => Some(&mut value.adam), Models::Shared { .. } => None }
    }
    pub fn optimizer_layout(&self) -> (usize, Option<usize>) {
        let critic = match &self.models { Models::Separate { value, .. } => Some(value.mlp.num_params()), Models::Shared { .. } => None };
        (self.models.primary().mlp.num_params(), critic)
    }
    pub fn networks_to_cpu(&self) -> (Mlp, Mlp) {
        match &self.models {
            Models::Separate { policy, value } => (policy.to_cpu(), value.to_cpu()),
            Models::Shared { joint } => split_joint(&joint.to_cpu(), *self.policy_dims.last().unwrap()),
        }
    }
    pub fn policy_to_cpu(&self) -> Mlp {
        match &self.models { Models::Separate { policy, .. } => policy.to_cpu(), Models::Shared { joint } => joint_head(&joint.to_cpu(), 0, *self.policy_dims.last().unwrap()) }
    }
    pub fn value_to_cpu(&self) -> Mlp {
        match &self.models { Models::Separate { value, .. } => value.to_cpu(), Models::Shared { joint } => joint_head(&joint.to_cpu(), *self.policy_dims.last().unwrap(), 1) }
    }
    /// Validate both logical networks before changing either physical model.
    pub fn load_network_params(&mut self, policy: &Mlp, value: &Mlp) -> Result<(), String> {
        for (name, model, dims) in [("policy", policy, self.policy_dims()), ("value", value, self.value_dims())] {
            if model.dims() != dims || model.hidden_act != self.cfg.activation || model.output_act != Activation::Identity {
                return Err(format!("{name} network shape or activation mismatch"));
            }
        }
        match &mut self.models {
            Models::Separate { policy: p, value: v } => { p.load_params(policy); v.load_params(value); }
            Models::Shared { joint } => {
                let prefix = policy.layer_ranges(policy.num_layers() - 1).0.start;
                if !policy.params()[..prefix].iter().zip(&value.params()[..prefix]).all(|(p, v)| p.to_bits() == v.to_bits()) {
                    return Err("shared network hidden parameters differ between policy and value".into());
                }
                joint.load_params(&join_heads(policy, value));
            }
        }
        Ok(())
    }

    fn update(&mut self, r: &mut Rollout, g: &mut RolloutGpu, stats: &mut IterStats) {
        let na = *self.policy_dims.last().unwrap();
        let shared = self.is_shared();
        if self.cfg.fresh_gae {
            match &mut self.models {
                Models::Separate { value, .. } => self.gae.prepare(&mut value.mlp, r, g, self.cfg.gamma, self.cfg.gae_lambda, self.cfg.normalize_advantages),
                Models::Shared { joint } => self.gae.prepare_model(&mut joint.mlp, Some(na), true, VALUE_CHUNK, r, g, self.cfg.gamma, self.cfg.gae_lambda, self.cfg.normalize_advantages),
            }
        }
        let gpu = self.models.primary().mlp.gpu().clone();
        let d = self.policy_dims[0];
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
        if shared {
            dv.logits.ensure(mb * na);
            dv.values.ensure(mb);
            dv.d_joint.ensure(mb * (na + 1));
        }
        if self.order.len() != total {
            self.order = (0..total as u32).collect();
        }

        let batches_per_epoch = total.div_ceil(mb);
        dv.stats.ensure(batches_per_epoch * SLOT);
        let mut host_stats = vec![0.0f32; batches_per_epoch * SLOT];

        let mut totals = UpdateTotals::default();
        let mut rejected_policy = None;
        let mut policy_active = true;
        let mut abort_updates = false;
        let mut sizes = Vec::with_capacity(batches_per_epoch);
        for _ in 0..self.cfg.epochs {
            let actor_epoch = policy_active;
            self.rng.shuffle(&mut self.order);
            dv.order.upload(&self.order);
            let mut epoch_kl = CompSum::default();
            let mut epoch_samples = 0usize;
            let mut stop_kl = None;
            sizes.clear();
            let mut start = 0;
            while start < total {
                let m = mb.min(total - start);
                let slot = sizes.len() * SLOT;
                let idx = dv.order.at(start);
                gops::gather_rows(&gpu, m, d, idx, g.obs.ptr(), dv.mb_obs.ptr());
                if policy_active {
                    gops::gather_rows(&gpu, m, 1, idx, g.actions.ptr(), dv.mb_actions.ptr());
                    gops::gather_rows(&gpu, m, 1, idx, g.logp.ptr(), dv.mb_logp.ptr());
                    gops::gather_rows(&gpu, m, 1, idx, dv.adv.ptr(), dv.mb_adv.ptr());
                }
                gops::gather_rows(&gpu, m, 1, idx, dv.ret.ptr(), dv.mb_ret.ptr());

                // Nothing in a minibatch waits for the GPU: losses, norms and clip factors stay on it
                let (p_stats, p_ctl) = (dv.stats.at(slot), dv.stats.at(slot + gops::POLICY_STATS));
                let (v_stats, v_ctl) = (dv.stats.at(slot + gops::POLICY_STATS + gops::NORM_CTL), dv.stats.at(slot + gops::POLICY_STATS + gops::NORM_CTL + gops::VALUE_STATS));
                if policy_active {
                    let output = self.models.primary_mut().forward_dev(&dv.mb_obs, m).ptr();
                    let logits = if shared {
                        gops::split_actor_value(&gpu, m, na, output, dv.logits.ptr(), dv.values.ptr());
                        dv.logits.ptr()
                    } else { output };
                    gops::ppo_policy_loss_to(
                        &gpu, &mut dv.scratch, m, na, logits, dv.mb_actions.ptr(), dv.mb_logp.ptr(), dv.mb_adv.ptr(), self.cfg.clip, self.cfg.ent_coef, dv.d_logits.ptr(), p_stats,
                    );
                    if self.cfg.kl_check_minibatch && self.cfg.target_kl.is_some() {
                        let mut checked = [0.0f32; gops::POLICY_STATS];
                        dv.stats.download_at(slot, &mut checked);
                        let mean = |i: usize| CompSum { sum: checked[2 * i], comp: checked[2 * i + 1] }.value() / m as f32;
                        let kl = mean(2);
                        let finite = checked.iter().all(|v| v.is_finite()) && kl.is_finite();
                        if !finite || kl > 1.5 * self.cfg.target_kl.unwrap() {
                            stop_kl = Some(kl);
                            let entropy = mean(1);
                            rejected_policy = Some(PolicyStats { loss: mean(0) - self.cfg.ent_coef * entropy, entropy, approx_kl: kl, clip_frac: mean(3) });
                            // A rejected actor never reaches backward or advances Adam's clock.
                            // Only finite KL rejection permits independent critic work.
                            abort_updates = !finite;
                            if finite && self.cfg.continue_critic_after_kl && !r.returns.iter().all(|v| v.is_finite()) {
                                abort_updates = true;
                            }
                            if abort_updates {
                                stats.notes.push("stopped PPO updates: non-finite loss statistics or value targets".into());
                            }
                            policy_active = false;
                            if abort_updates || !self.cfg.continue_critic_after_kl { break; }
                        }
                    }
                    if policy_active && !shared {
                        self.models.primary_mut().train_step_to(&dv.d_logits, self.cfg.max_grad_norm, p_ctl);
                    }
                }

                match &mut self.models {
                    Models::Separate { value, .. } => {
                        let v = value.forward_dev(&dv.mb_obs, m).ptr();
                        gops::ppo_value_loss_to(&gpu, &mut dv.scratch, m, v, dv.mb_ret.ptr(), dv.d_v.ptr(), v_stats);
                        value.train_step_to(&dv.d_v, self.cfg.max_grad_norm, v_ctl);
                    }
                    Models::Shared { joint } => {
                        gops::ppo_value_loss_to(&gpu, &mut dv.scratch, m, dv.values.ptr(), dv.mb_ret.ptr(), dv.d_v.ptr(), v_stats);
                        gops::pack_actor_value_grads_checked(&gpu, m, na, dv.d_logits.ptr(), dv.d_v.ptr(), self.cfg.shared_value_coef, p_stats, v_stats, dv.d_joint.ptr());
                        joint.train_step_to(&dv.d_joint, self.cfg.max_grad_norm, dv.joint_ctl.ptr());
                        dv.joint_ctl.copy_into(&mut dv.stats, slot + gops::POLICY_STATS, gops::NORM_CTL);
                        dv.joint_ctl.copy_into(&mut dv.stats, slot + gops::POLICY_STATS + gops::NORM_CTL + gops::VALUE_STATS, gops::NORM_CTL);
                    }
                }
                sizes.push((m, policy_active));
                start += m;
            }

            // Fetch completed work once per epoch. Critic-only slots have no policy statistics;
            // neither their samples nor their stale policy slots may enter actor averages.
            let n_stats = sizes.len() * SLOT;
            dv.stats.download(&mut host_stats[..n_stats]);
            let before = totals.batches;
            let mut finite_losses = true;
            for (j, &(m, policy_updated)) in sizes.iter().enumerate() {
                let st = &host_stats[j * SLOT..(j + 1) * SLOT];
                // Shared metrics count accepted joint updates, not independently attempted heads.
                let accepted = !shared || st[gops::POLICY_STATS + 2] != 0.0;
                if accepted { totals.add(m, st, policy_updated); }
                abort_updates |= !accepted;
                if policy_updated {
                    epoch_kl.add_comp(CompSum { sum: st[4], comp: st[5] });
                    epoch_samples += m;
                    finite_losses &= st[..gops::POLICY_STATS].iter().all(|v| v.is_finite());
                }
                let vo = gops::POLICY_STATS + gops::NORM_CTL;
                finite_losses &= st[vo..vo + gops::VALUE_STATS].iter().all(|v| v.is_finite());
            }
            stats.policy_epochs_run += usize::from(totals.batches[0] > before[0]);
            stats.value_epochs_run += usize::from(totals.batches[1] > before[1]);
            if shared && (abort_updates || !finite_losses) {
                abort_updates = true;
                stats.notes.push("stopped shared PPO updates: non-finite loss statistics or joint gradients".into());
            }
            if actor_epoch {
                let kl = stop_kl.unwrap_or_else(|| epoch_kl.value() / epoch_samples.max(1) as f32);
                if let Some(target) = self.cfg.target_kl {
                    let stopped = stop_kl.is_some() || !kl.is_finite() || kl > 1.5 * target;
                    if let Some(schedule) = self.cfg.adaptive_policy_lr {
                        let adam = &mut self.models.primary_mut().adam;
                        let old_lr = adam.lr;
                        adam.lr = schedule.next(old_lr, kl, target, stopped);
                        if adam.lr != old_lr {
                            stats.notes.push(format!("policy LR {old_lr:.2e} -> {:.2e} (KL {kl:.4})", adam.lr));
                        }
                    }
                    if stopped {
                        stats.kl_stopped = true;
                        if self.cfg.kl_check_minibatch || !kl.is_finite() {
                            stats.notes.push(format!("PPO stop with KL {kl:.4} after {} policy minibatch updates (limit {:.4})", totals.batches[0], 1.5 * target));
                        }
                        policy_active = false;
                        abort_updates |= !kl.is_finite();
                        if self.cfg.continue_critic_after_kl && (!finite_losses || (stop_kl.is_none() && !r.returns.iter().all(|v| v.is_finite()))) {
                            abort_updates = true;
                            stats.notes.push("stopped PPO updates: non-finite loss statistics or value targets".into());
                        }
                        if !self.cfg.continue_critic_after_kl { break; }
                    }
                }
            } else if !finite_losses {
                abort_updates = true;
                stats.notes.push("stopped PPO updates: non-finite critic loss statistics".into());
            }
            if abort_updates { break; }
        }
        totals.write(self.cfg.ent_coef, stats);
        if totals.batches[0] == 0 {
            if let Some(policy) = rejected_policy { stats.policy = policy; }
        }
        stats.policy_lr = self.models.primary().adam.lr;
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
        assert!([cfg.policy_lr, cfg.value_lr].iter().all(|lr| lr.is_finite() && *lr >= 0.0), "learning rates must be finite and nonnegative");
        assert!(cfg.target_kl.is_none_or(|v| v.is_finite() && v > 0.0), "target_kl must be positive and finite");
        assert!(cfg.shared_value_coef.is_finite() && cfg.shared_value_coef >= 0.0, "shared_value_coef must be finite and nonnegative");
        if cfg.shared_network {
            assert_eq!(cfg.policy_hidden, cfg.value_hidden, "shared networks require identical hidden shapes");
            assert_eq!(cfg.policy_lr, cfg.value_lr, "shared networks require equal learning rates");
            assert!(!cfg.continue_critic_after_kl, "shared networks cannot continue critic-only updates after KL rejection");
        }
        if let Some(lr) = cfg.adaptive_policy_lr {
            assert!(cfg.target_kl.is_some(), "adaptive policy LR requires target_kl");
            assert!(lr.min.is_finite() && lr.max.is_finite() && lr.min > 0.0 && lr.min <= cfg.policy_lr && cfg.policy_lr <= lr.max,
                "adaptive LR bounds must be finite, positive, and contain policy_lr");
        }
        let mut rng = Rng::new(cfg.seed);
        // Small policy output gain: near-uniform initial action distribution
        let policy_mlp = if cfg.shared_network {
            build_joint(d, &cfg.policy_hidden, a, cfg.activation, &mut rng)
        } else { build_mlp(d, &cfg.policy_hidden, a, cfg.activation, 0.01, &mut rng) };
        let value_mlp = (!cfg.shared_network).then(|| build_mlp(d, &cfg.value_hidden, 1, cfg.activation, 1.0, &mut rng));
        let mut policy_dims = policy_mlp.dims().to_vec();
        *policy_dims.last_mut().unwrap() = a;
        let mut value_dims = vec![d];
        value_dims.extend_from_slice(&cfg.value_hidden);
        value_dims.push(1);
        // Per-agent RNG streams, continued on the GPU (as pairs of 32-bit words)
        let rng_words: Vec<u32> = (0..n).flat_map(|i| rng.fork(i as u64).state().into_iter().flat_map(|s| [s as u32, (s >> 32) as u32])).collect();
        let mut env = env;
        let buf = env.new_buffers();
        let mut buf = buf;
        env.reset(&mut buf.obs);
        let collector = Collector {
            obs_norm: cfg.normalize_obs.then(|| ObsNormalizer::new(d)),
            reward_scaler: cfg.scale_rewards.then(|| RewardScaler::new(n, cfg.gamma)),
            policy: Infer::new(gpu, &policy_mlp),
            value: value_mlp.as_ref().filter(|_| !cfg.fresh_gae).map(|m| Infer::new(gpu, m)),
            shared: cfg.shared_network,
            fresh_gae: cfg.fresh_gae,
            gpu: gpu.clone(),
            gae: GaeBuffers::new(gpu),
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
            logits_stage: DeviceBuffer::zeros(gpu, if cfg.shared_network { n * a } else { 0 }),
            values_stage: DeviceBuffer::zeros(gpu, if cfg.shared_network && !cfg.fresh_gae { n } else { 0 }),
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
            models: match value_mlp {
                Some(value) => Models::Separate { policy: Net::new(gpu, policy_mlp, cfg.policy_lr), value: Net::new(gpu, value, cfg.value_lr) },
                None => Models::Shared { joint: Net::new(gpu, policy_mlp, cfg.policy_lr) },
            },
            policy_dims,
            value_dims,
            cfg: cfg.clone(),
            rng: rng.fork(u64::MAX),
            order: Vec::new(),
            gae: GaeBuffers::new(gpu),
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
                logits: z(),
                values: z(),
                d_joint: z(),
                joint_ctl: DeviceBuffer::zeros(gpu, if cfg.shared_network { gops::NORM_CTL } else { 0 }),
                stats: z(),
                scratch: Scratch::new(gpu),
            },
        };
        // Every network reads raw observations: they skip always-zero input features (exactly)
        let mut collector = collector;
        let mut learner = learner;
        collector.policy.mlp.skip_zero_inputs();
        if let Some(v) = &mut collector.value {
            v.mlp.skip_zero_inputs();
        }
        match &mut learner.models {
            Models::Separate { policy, value } => {
                policy.mlp.skip_zero_inputs();
                value.mlp.skip_zero_inputs();
            }
            Models::Shared { joint } => joint.mlp.skip_zero_inputs(),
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
        let mut current = self.ready.take().unwrap();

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
                learner.update(&mut current.0, &mut current.1, &mut stats);
                rlf_cuda::set_fine_grained_submission(false);
                let train = tt.elapsed().as_secs_f32();
                (worker.join().expect("collector thread panicked"), train)
            });
            stats.collect_secs = collect_secs;
            stats.train_secs = train_secs;
            self.ready = Some((nr, ng));
        } else {
            let tt = Instant::now();
            self.learner.update(&mut current.0, &mut current.1, &mut stats);
            stats.train_secs = tt.elapsed().as_secs_f32();
        }
        // Breakdown of the collection timed in collect_secs (the one that ran during this call)
        stats.collect_env_secs = self.collector.env_secs;
        stats.collect_infer_secs = self.collector.infer_secs;
        stats.collect_norm_secs = self.collector.norm_secs;
        stats.collect_gpu_secs = self.collector.gpu_secs;
        stats.collect_sample_secs = self.collector.sample_secs;
        // The learner's updates must be complete before the collector's thread reads the parameters
        self.learner.models.primary().mlp.gpu().sync();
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
        let stride = na + usize::from(self.learner.is_shared());
        let logits = self.learner.models.primary_mut().forward(&x, rows);
        let mut lp = vec![0.0f32; na];
        logits
            .chunks(stride)
            .map(|z| {
                log_softmax(&z[..na], &mut lp);
                (if greedy { crate::dist::argmax(&lp) } else { sample(&lp, &mut self.rng) }) as u32
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set_value(learner: &mut Learner, params: &[f32]) {
        let (policy, mut value) = learner.networks_to_cpu();
        value.params_mut().copy_from_slice(params);
        learner.load_network_params(&policy, &value).unwrap();
    }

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

    pub(super) struct BootstrapEnv { pub(super) ticks: [usize; 6] }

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
                buf.truncated[i] = (i % 3 == 0 || i == 4) as u8; // Termination wins when both flags are set.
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
                    c.value.as_mut().unwrap().mlp.params.upload(&[2.0, 1.0]);
                    let mut rollout = Rollout::new(3, 6);
                    let mut data = RolloutGpu::new(&gpu, 3, 6, 1);
                    let mut reference = Rollout::new(3, 6);
                    reference.values.fill(1.0); // Stored observations are zero; V(0) = 1.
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
                                if c.buf.truncated[i] != 0 && c.buf.terminated[i] == 0 {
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
                    c.finish_observations(&mut rollout);
                    c.gae.prepare(&mut c.value.as_mut().unwrap().mlp, &mut rollout, &mut data, c.gamma, c.gae_lambda, false);
                    let last = &c.gae.bootstrap_values[rollout.bootstrap_rows.len()..];
                    assert_eq!(last, want_last);
                    assert_eq!(rollout.rewards, reference.rewards, "normalize={normalize} pipeline={pipeline} scale={scale_rewards}");
                    assert!(!rollout.gae_pending);
                    c.gae.prepare(&mut c.value.as_mut().unwrap().mlp, &mut rollout, &mut data, c.gamma, c.gae_lambda, false);
                    assert_eq!(rollout.rewards, reference.rewards, "bootstrap was added twice");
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
        c.value.as_mut().unwrap().mlp.params.upload(&[2.0, 1.0]);
        let mut rollout = Rollout::new(steps, 6);
        let mut data = RolloutGpu::new(&gpu, steps, 6, 1);
        for t in 0..steps { c.finish(&mut rollout, t, 0, 6, 0); }
        c.finish_observations(&mut rollout);
        c.gae.prepare(&mut c.value.as_mut().unwrap().mlp, &mut rollout, &mut data, c.gamma, c.gae_lambda, false);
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
        assert_eq!(&c.gae.bootstrap_values[rollout.bootstrap_rows.len()..], want_last);
    }

    #[test]
    fn fresh_gae_uses_current_critic_and_historical_observations_once() {
        let gpu = match Gpu::new(0) {
            Ok(g) => g,
            Err(e) => return println!("skipping: no CUDA GPU ({e})"),
        };
        for (normalize, shared_network) in [(false, false), (false, true), (true, false), (true, true)] {
            for pipeline in [false, true] {
                let cfg = PpoConfig {
                    steps_per_iter: 3, minibatch_size: 7, epochs: 2, fresh_gae: true, shared_network,
                    policy_hidden: vec![], value_hidden: vec![], normalize_obs: normalize,
                    normalize_advantages: true, scale_rewards: true, kl_check_minibatch: true,
                    target_kl: Some(0.01), ..PpoConfig::default()
                };
                let mut trainer = Trainer::new(BootstrapEnv { ticks: [0; 6] }, cfg, &gpu);
                assert!(trainer.collector.value.is_none(), "fresh GAE needs no collector critic allocation");
                set_value(&mut trainer.learner, &[2.0, 1.0]);
                let mut rollout = Rollout::new(3, 6);
                let mut reference = Rollout::new(3, 6);
                let mut data = RolloutGpu::new(&gpu, 3, 6, 1);
                let mut stored_obs = [0.0; 18];
                rollout.values.fill(f32::NAN);
                // The learner's future critic is V(x)=4x-2. Compute the reference using each
                // step's normalization immediately, rather than reading the queued snapshots.
                let c = &mut trainer.collector;
                for t in 0..3 {
                    let ranges = if pipeline { vec![(0, 3, 0), (3, 3, 1)] } else { vec![(0, 6, 0)] };
                    for (start, len, slot) in ranges {
                        if let Some(norm) = &mut c.obs_norm {
                            norm.update(&c.buf.obs[start..start + len], len);
                        }
                        let range = t * 6 + start..t * 6 + start + len;
                        c.normalize_into(&c.buf.obs[start..start + len], &mut stored_obs[range.clone()]);
                        for k in range { reference.values[k] = 4.0f32.mul_add(stored_obs[k], -2.0); }
                        c.finish(&mut rollout, t, start, len, slot);
                        for i in start..start + len {
                            let k = t * 6 + i;
                            reference.rewards[k] = rollout.rewards[k];
                            reference.dones[k] = rollout.dones[k];
                            if c.buf.truncated[i] != 0 && c.buf.terminated[i] == 0 {
                                let mut obs = [0.0];
                                c.normalize_into(&c.buf.final_obs[i..i + 1], &mut obs);
                                reference.rewards[k] = c.gamma.mul_add(4.0f32.mul_add(obs[0], -2.0), reference.rewards[k]);
                            }
                        }
                    }
                }
                let mut normalized_last = [0.0; 6];
                c.normalize_into(&c.buf.obs, &mut normalized_last);
                let last: Vec<f32> = normalized_last.iter().map(|&x| 4.0f32.mul_add(x, -2.0)).collect();
                c.finish_observations(&mut rollout);
                assert_eq!(rollout.bootstrap_rows, [0, 3, 6, 9, 12, 15]);
                assert!(rollout.values.iter().all(|v| v.is_nan()));
                let scaled_rewards = rollout.rewards.clone();
                // Neither newly collected normalization statistics nor the old critic
                // may change learner targets for this already collected rollout.
                if let Some(norm) = &mut c.obs_norm { norm.update(&[10000.0, -10000.0], 2); }
                reference.compute_gae(&last, c.gamma, c.gae_lambda);
                reference.normalize_advantages();
                data.obs.upload(&stored_obs);
                data.logp.upload(&[-4.0; 18]); // Stop before any optimizer changes the snapshot.
                let behavior = (data.obs.to_vec(), data.actions.to_vec(), data.logp.to_vec());
                set_value(&mut trainer.learner, &[4.0, -2.0]);
                let mut stats = IterStats::default();
                trainer.learner.update(&mut rollout, &mut data, &mut stats);
                assert_eq!((stats.policy_minibatches_run, stats.value_minibatches_run), (0, 0));
                assert_eq!(rollout.values, reference.values);
                assert_eq!(rollout.rewards, reference.rewards);
                assert_eq!(rollout.returns, reference.returns);
                assert_eq!(rollout.advantages, reference.advantages);
                assert_eq!(stats.explained_variance, reference.explained_variance());
                assert_eq!((data.obs.to_vec(), data.actions.to_vec(), data.logp.to_vec()), behavior);
                for t in 0..3 {
                    for i in [1, 4] {
                        assert_eq!(rollout.rewards[t * 6 + i], scaled_rewards[t * 6 + i], "true termination bootstrapped");
                    }
                }
                // Re-entering the learner cannot add bootstraps twice or reinterpret history
                // with a newer critic after targets have been fixed.
                set_value(&mut trainer.learner, &[5.0, 7.0]);
                trainer.learner.update(&mut rollout, &mut data, &mut IterStats::default());
                assert_eq!(rollout.rewards, reference.rewards);
                assert_eq!(rollout.values, reference.values);
                assert_eq!(rollout.returns, reference.returns);
                assert_eq!(rollout.advantages, reference.advantages);
            }
        }
    }

    #[test]
    fn fresh_gae_without_value_lag_matches_collection_across_execution_paths() {
        let gpu = match Gpu::new(0) {
            Ok(g) => g,
            Err(e) => return println!("skipping: no CUDA GPU ({e})"),
        };
        for overlap in [false, true] {
            for pipeline in [false, true] {
                for cuda_graphs in [false, true] {
                    let cfg = PpoConfig {
                        steps_per_iter: 4, minibatch_size: 7, epochs: 2, value_lr: 0.0,
                        policy_hidden: vec![8], value_hidden: vec![], target_kl: None,
                        overlap, pipeline, cuda_graphs, ..PpoConfig::default()
                    };
                    let mut legacy = Trainer::new(BootstrapEnv { ticks: [0; 6] }, cfg.clone(), &gpu);
                    let mut fresh = Trainer::new(BootstrapEnv { ticks: [0; 6] }, PpoConfig { fresh_gae: true, ..cfg }, &gpu);
                    for _ in 0..3 {
                        let a = legacy.iterate();
                        let b = fresh.iterate();
                        assert_eq!((a.policy.loss, a.policy.approx_kl, a.value_loss, a.explained_variance),
                                   (b.policy.loss, b.policy.approx_kl, b.value_loss, b.explained_variance));
                        let (ra, ga) = legacy.spare.as_ref().unwrap();
                        let (rb, gb) = fresh.spare.as_ref().unwrap();
                        assert_eq!(ra.values, rb.values);
                        assert_eq!(ra.rewards, rb.rewards);
                        assert_eq!(ra.returns, rb.returns);
                        assert_eq!(ra.advantages, rb.advantages);
                        assert_eq!(ga.obs.to_vec(), gb.obs.to_vec());
                        assert_eq!(ga.actions.to_vec(), gb.actions.to_vec());
                        assert_eq!(ga.logp.to_vec(), gb.logp.to_vec());
                        assert_eq!(legacy.learner.policy_to_cpu().params(), fresh.learner.policy_to_cpu().params());
                        assert_eq!(legacy.learner.policy_optimizer().state(), fresh.learner.policy_optimizer().state());
                        assert_eq!(legacy.learner.value_to_cpu().params(), fresh.learner.value_to_cpu().params());
                        assert_eq!(legacy.learner.value_optimizer().unwrap().state(), fresh.learner.value_optimizer().unwrap().state());
                    }
                    if cuda_graphs {
                        assert!(!fresh.collector.graphs.is_empty(), "CUDA graph path was not exercised");
                    }
                    if overlap {
                        assert!(fresh.ready.as_ref().unwrap().0.gae_pending, "overlapped collector must defer GAE");
                    }
                }
            }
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
            totals.add(rows, &st, true);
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
        assert_eq!((got.policy_minibatches_run, got.value_minibatches_run), (2, 2));
    }

    #[test]
    fn critic_only_samples_do_not_dilute_policy_statistics() {
        let vo = gops::POLICY_STATS + gops::NORM_CTL;
        let mut totals = UpdateTotals::default();
        let mut st = [0.0; SLOT];
        st[0] = 6.0;
        st[2] = 12.0;
        st[4] = 0.03;
        st[6] = 1.0;
        st[gops::POLICY_STATS] = 1.0;
        st[vo] = 12.0;
        st[vo + gops::VALUE_STATS] = 2.0;
        totals.add(3, &st, true);
        st[..vo].fill(f32::NAN); // Critic-only slots are deliberately not valid actor data.
        st[vo] = 16.0;
        st[vo + gops::VALUE_STATS] = 4.0;
        totals.add(1, &st, false);
        let mut got = IterStats::default();
        totals.write(0.0, &mut got);
        assert_eq!(totals.samples, [3, 4]);
        assert_eq!(got.policy.loss, 2.0);
        assert_eq!(got.policy.entropy, 4.0);
        assert_eq!(got.policy.approx_kl, 0.03 / 3.0);
        assert_eq!(got.policy.clip_frac, 1.0 / 3.0);
        assert_eq!(got.value_loss, 3.5);
        assert_eq!((got.policy_grad_norm, got.value_grad_norm), (1.0, 3.0));
        assert_eq!((got.policy_minibatches_run, got.value_minibatches_run), (1, 2));
    }

    #[test]
    fn finite_kl_rejection_freezes_actor_state_but_nonfinite_aborts_both() {
        let gpu = match Gpu::new(0) {
            Ok(g) => g,
            Err(e) => return println!("skipping: no CUDA GPU ({e})"),
        };
        for (old_logp, target, critic_runs) in [(-4.0, 1.0, true), (f32::NAN, 1.0, false), (-4.0, f32::NAN, false)] {
            let cfg = PpoConfig {
                steps_per_iter: 2, minibatch_size: 13, epochs: 3,
                policy_hidden: vec![], value_hidden: vec![], policy_lr: 1e-3, value_lr: 1e-3,
                normalize_obs: false, scale_rewards: false, target_kl: Some(0.01), kl_check_minibatch: true,
                continue_critic_after_kl: true, adaptive_policy_lr: Some(AdaptiveLr { min: 1e-4, max: 3e-3 }),
                ..PpoConfig::default()
            };
            let mut trainer = Trainer::new(crate::cartpole::CartPole::new(16, 4), cfg, &gpu);
            // Freeze a nontrivial Adam state, not just freshly zeroed moments.
            trainer.learner.models.primary_mut().forward(&[1.0; 4], 1);
            trainer.learner.models.primary_mut().train_step(&[0.25, -0.25], 0.5);
            let policy = trainer.learner.policy_to_cpu();
            let policy_adam = trainer.learner.policy_optimizer().state();
            let value = trainer.learner.value_to_cpu();
            let value_adam = trainer.learner.value_optimizer().unwrap().state();
            let mut r = Rollout::new(2, 16);
            r.advantages.fill(-1.0);
            r.returns.fill(target);
            let mut data = RolloutGpu::new(&gpu, 2, 16, 4);
            data.logp.upload(&[old_logp; 32]);
            let mut stats = IterStats::default();
            trainer.learner.update(&mut r, &mut data, &mut stats);
            assert!(stats.kl_stopped);
            assert_eq!(stats.policy_minibatches_run, 0);
            assert_eq!(stats.policy_epochs_run, 0);
            assert_eq!(trainer.learner.policy_to_cpu().params(), policy.params());
            assert_eq!(trainer.learner.policy_optimizer().state(), policy_adam);
            assert_eq!(stats.policy_lr, 1e-3 / 1.5, "adaptation must not repeat during critic-only epochs");
            assert_eq!(stats.value_minibatches_run, if critic_runs { 9 } else { 0 });
            assert_eq!(stats.value_epochs_run, if critic_runs { 3 } else { 0 });
            assert_eq!(trainer.learner.value_optimizer().unwrap().state().2, stats.value_minibatches_run as u64);
            if critic_runs {
                assert_ne!(trainer.learner.value_to_cpu().params(), value.params());
                assert!(stats.value_loss.is_finite());
            } else {
                assert_eq!(trainer.learner.value_to_cpu().params(), value.params());
                assert_eq!(trainer.learner.value_optimizer().unwrap().state(), value_adam);
            }
        }
    }

    #[test]
    fn partial_rejection_preserves_actor_updates_and_completes_critic_epochs() {
        let gpu = match Gpu::new(0) {
            Ok(g) => g,
            Err(e) => return println!("skipping: no CUDA GPU ({e})"),
        };
        let run = |continue_critic_after_kl, target_kl| {
            let cfg = PpoConfig {
                steps_per_iter: 3, minibatch_size: 7, epochs: 3, policy_lr: 0.0,
                policy_hidden: vec![], value_hidden: vec![], normalize_obs: false, scale_rewards: false,
                kl_check_minibatch: true, continue_critic_after_kl, target_kl, ..PpoConfig::default()
            };
            let mut trainer = Trainer::new(BootstrapEnv { ticks: [0; 6] }, cfg, &gpu);
            trainer.learner.models.primary_mut().mlp.params.upload(&[0.0; 4]);
            let mut r = Rollout::new(3, 6);
            r.advantages.fill(-1.0);
            for (i, ret) in r.returns.iter_mut().enumerate() { *ret = 1.0 + i as f32 / 16.0; }
            let mut data = RolloutGpu::new(&gpu, 3, 6, 1);
            let mut first_order: Vec<u32> = (0..18).collect();
            trainer.learner.rng.clone().shuffle(&mut first_order);
            let mut logp = [-2.0f32.ln(); 18];
            for &i in &first_order[14..] { logp[i as usize] = -4.0; }
            data.logp.upload(&logp);
            let returns = r.returns.clone();
            let mut stats = IterStats::default();
            trainer.learner.update(&mut r, &mut data, &mut stats);
            assert_eq!(r.returns, returns, "critic targets must stay fixed across epochs");
            (trainer.learner, stats)
        };
        let (legacy, a) = run(false, Some(0.01));
        let (continued, b) = run(true, Some(0.01));
        let (unlimited, c) = run(false, None);
        let (unlimited_flag, d) = run(true, None);
        assert_eq!((a.policy_minibatches_run, a.value_minibatches_run), (2, 2));
        assert_eq!((b.policy_minibatches_run, b.value_minibatches_run), (2, 9));
        assert_eq!((b.policy_epochs_run, b.value_epochs_run), (1, 3));
        assert_eq!(legacy.policy_to_cpu().params(), continued.policy_to_cpu().params());
        assert_eq!(legacy.policy_optimizer().state(), continued.policy_optimizer().state());
        assert_eq!((a.policy.loss, a.policy.entropy, a.policy.approx_kl, a.policy.clip_frac, a.policy_grad_norm),
                   (b.policy.loss, b.policy.entropy, b.policy.approx_kl, b.policy.clip_frac, b.policy_grad_norm));
        assert_eq!(continued.value_to_cpu().params(), unlimited.value_to_cpu().params());
        assert_eq!(continued.value_optimizer().unwrap().state(), unlimited.value_optimizer().unwrap().state());
        assert_eq!((b.value_loss, b.value_grad_norm), (c.value_loss, c.value_grad_norm));
        assert_eq!((c.policy_minibatches_run, c.value_minibatches_run), (9, 9));
        assert_eq!((d.policy_epochs_run, d.value_epochs_run), (3, 3));
        assert_eq!(unlimited.policy_to_cpu().params(), unlimited_flag.policy_to_cpu().params());
        assert_eq!(unlimited.policy_optimizer().state(), unlimited_flag.policy_optimizer().state());
        assert_eq!(unlimited.value_optimizer().unwrap().state(), unlimited_flag.value_optimizer().unwrap().state());
        assert_eq!((c.policy.loss, c.value_loss), (d.policy.loss, d.value_loss));
    }

    #[test]
    fn epoch_kl_stop_continues_only_finite_critic_work() {
        let gpu = match Gpu::new(0) {
            Ok(g) => g,
            Err(e) => return println!("skipping: no CUDA GPU ({e})"),
        };
        for old_logp in [-4.0, f32::NAN] {
            for continue_critic_after_kl in [false, true] {
                let cfg = PpoConfig {
                    steps_per_iter: 3, minibatch_size: 7, epochs: 3,
                    policy_hidden: vec![], value_hidden: vec![], normalize_obs: false, scale_rewards: false,
                    target_kl: Some(0.01), kl_check_minibatch: false, continue_critic_after_kl,
                    policy_lr: 1e-3, adaptive_policy_lr: Some(AdaptiveLr { min: 1e-4, max: 3e-3 }),
                    ..PpoConfig::default()
                };
                let mut trainer = Trainer::new(BootstrapEnv { ticks: [0; 6] }, cfg, &gpu);
                let mut r = Rollout::new(3, 6);
                r.advantages.fill(-1.0);
                r.returns.fill(1.0);
                let mut data = RolloutGpu::new(&gpu, 3, 6, 1);
                data.logp.upload(&[old_logp; 18]);
                let mut stats = IterStats::default();
                trainer.learner.update(&mut r, &mut data, &mut stats);
                let value_epochs = if continue_critic_after_kl && old_logp.is_finite() { 3 } else { 1 };
                assert!(stats.kl_stopped);
                assert_eq!((stats.policy_epochs_run, stats.value_epochs_run), (1, value_epochs));
                assert_eq!((stats.policy_minibatches_run, stats.value_minibatches_run), (3, 3 * value_epochs));
                assert_eq!(trainer.learner.policy_optimizer().state().2, 3);
                assert_eq!(trainer.learner.value_optimizer().unwrap().state().2, (3 * value_epochs) as u64);
                assert_eq!(stats.policy_lr, 1e-3 / 1.5);
            }
        }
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

    #[test]
    fn kl_guard_rejects_before_either_optimizer_steps() {
        let gpu = match Gpu::new(0) {
            Ok(g) => g,
            Err(e) => return println!("skipping: no CUDA GPU ({e})"),
        };
        for old_logp in [-4.0, f32::NAN] {
            let cfg = PpoConfig {
                steps_per_iter: 2, minibatch_size: 16, epochs: 3,
                policy_hidden: vec![8], value_hidden: vec![8], policy_lr: 1e-3, value_lr: 1e-3,
                normalize_obs: false, scale_rewards: false, target_kl: Some(0.01), kl_check_minibatch: true,
                adaptive_policy_lr: Some(AdaptiveLr { min: 1e-4, max: 3e-3 }), ..PpoConfig::default()
            };
            let mut trainer = Trainer::new(crate::cartpole::CartPole::new(16, 4), cfg, &gpu);
            let policy = trainer.learner.policy_to_cpu();
            let value = trainer.learner.value_to_cpu();
            let mut r = Rollout::new(2, 16);
            r.advantages.fill(-1.0);
            r.returns.fill(1.0);
            let mut data = RolloutGpu::new(&gpu, 2, 16, 4);
            data.logp.upload(&vec![old_logp; 32]);
            let mut stats = IterStats::default();
            trainer.learner.update(&mut r, &mut data, &mut stats);
            assert!(stats.kl_stopped);
            assert_eq!((stats.policy_minibatches_run, stats.value_minibatches_run), (0, 0));
            assert_eq!((stats.policy_epochs_run, stats.value_epochs_run), (0, 0));
            assert_eq!(trainer.learner.policy_optimizer().state().2, 0);
            assert_eq!(trainer.learner.value_optimizer().unwrap().state().2, 0);
            assert_eq!(trainer.learner.policy_to_cpu().params(), policy.params());
            assert_eq!(trainer.learner.value_to_cpu().params(), value.params());
            assert_eq!(stats.policy_lr, 1e-3 / 1.5);
            assert_eq!(trainer.learner.value_optimizer().unwrap().lr, 1e-3);
        }
    }
}

#[cfg(test)]
#[path = "shared_tests.rs"]
mod shared_tests;
