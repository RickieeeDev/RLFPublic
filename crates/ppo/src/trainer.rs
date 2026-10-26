//! Proximal Policy Optimization (Schulman et al. 2017) with separate policy and value networks.
//!
//! The trainer is split in two: the `Collector` steps the environments and acts with an
//! inference-only copy of the networks, and the `Learner` owns the trainable networks. With
//! `overlap` on, the next rollout is collected (CPU-heavy) while the current one is trained on
//! (GPU-heavy), so an iteration costs max(collect, train) instead of their sum. The collected
//! actions then come from the policy one update behind; this is correct for PPO because the
//! stored log-probabilities are those of the policy that actually acted, which is exactly what
//! the importance ratio needs.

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
    pub max_grad_norm: f32,
    /// Stop the epochs early when the approximate KL of an epoch exceeds 1.5 × this
    pub target_kl: Option<f32>,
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
            max_grad_norm: 0.5,
            target_kl: Some(0.03),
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
    pub epochs_run: usize,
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
    gpu: Arc<Gpu>,
    input: DeviceBuffer<f32>,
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
    /// Truncated episodes of the rollout being collected: their final observations (normalized
    /// with the statistics of that moment) and rollout index. V(final obs) is computed for all of
    /// them in one batched pass after collection, instead of a blocking forward per step.
    boot_obs: Vec<f32>,
    boot_idx: Vec<usize>,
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

    /// Value of raw (unnormalized) observation rows
    fn values_of_raw(&mut self, raw: &[f32], rows: usize) -> Vec<f32> {
        let mut x = vec![0.0; raw.len()];
        self.normalize_into(raw, &mut x);
        self.input.ensure(x.len());
        self.input.upload(&x);
        self.value.forward(&self.input, rows).to_vec()
    }

    pub fn sync_from(&mut self, policy: &Net, value: &Net) {
        self.policy.copy_params_from(&policy.mlp);
        self.value.copy_params_from(&value.mlp);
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
        // Truncated episodes: remember the final state; γ·V(final state) is added to this step's
        // reward after collection (see `bootstrap_truncated`)
        let o = t * n;
        let cut: Vec<usize> = (start..end).filter(|&i| self.buf.truncated[i] != 0).collect();
        if !cut.is_empty() {
            let mut fin = Vec::with_capacity(cut.len() * d);
            for &i in &cut {
                fin.extend_from_slice(&self.buf.final_obs[i * d..(i + 1) * d]);
            }
            let first = self.boot_obs.len();
            self.boot_obs.resize(first + fin.len(), 0.0);
            let mut dst = std::mem::take(&mut self.boot_obs);
            self.normalize_into(&fin, &mut dst[first..]);
            self.boot_obs = dst;
            self.boot_idx.extend(cut.iter().map(|&i| o + i));
        }

        r.rewards[o + start..o + end].copy_from_slice(&rewards[start..end]);
        self.buf.rewards = rewards;
        for i in start..end {
            r.dones[o + i] = (self.buf.terminated[i] | self.buf.truncated[i]).min(1);
        }
        self.episodes.extend_from_slice(&self.buf.episodes);
    }

    /// Adds γ·V(final obs) to the reward of every truncated step of the rollout, with one batched
    /// value forward over all of them (same formula as folding it in right away, without blocking
    /// the collection pipeline)
    fn bootstrap_truncated(&mut self, r: &mut Rollout) {
        if self.boot_idx.is_empty() {
            return;
        }
        let d = self.env.obs_dim();
        let rows = self.boot_idx.len();
        self.input.ensure(rows * d);
        self.input.upload(&self.boot_obs);
        let mut v = vec![0.0f32; rows];
        let mut start = 0;
        while start < rows {
            let m = VALUE_CHUNK.min(rows - start);
            self.value.mlp.forward_from(self.input.at(start * d), m).download(&mut v[start..start + m]);
            start += m;
        }
        for (&k, &vk) in self.boot_idx.iter().zip(&v) {
            r.rewards[k] = self.gamma.mul_add(vk, r.rewards[k]);
        }
    }

    fn collect(&mut self, r: &mut Rollout, g: &mut RolloutGpu) {
        let n = self.env.num_agents();
        self.episodes.clear();
        self.boot_obs.clear();
        self.boot_idx.clear();
        self.env_secs = 0.0;
        self.infer_secs = 0.0;
        self.norm_secs = 0.0;
        self.gpu_secs = 0.0;
        self.sample_secs = 0.0;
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

        // Values for GAE: one batched pass over the whole rollout after collecting it, instead of a
        // small forward every step (the parameters do not change during a collection, so the
        // values are the same, and large batches run the GEMMs about twice as efficiently)
        let d = self.env.obs_dim();
        let total = r.steps * n;
        let mut start = 0;
        while start < total {
            let rows = VALUE_CHUNK.min(total - start);
            self.value.mlp.forward_from(g.obs.at(start * d), rows).copy_into(&mut g.values, start, rows);
            start += rows;
        }
        g.values.download(&mut r.values);
        self.bootstrap_truncated(r);
        let raw = std::mem::take(&mut self.buf.obs);
        let last = self.values_of_raw(&raw, n);
        self.buf.obs = raw;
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
    /// Per-minibatch stats written by the GPU during an epoch, downloaded once at its end
    stats: DeviceBuffer<f32>,
    scratch: Scratch,
}

/// Floats per minibatch in `LearnerBuffers::stats`: policy loss sums, policy norm control,
/// value loss sums, value norm control
const SLOT: usize = gops::POLICY_STATS + gops::NORM_CTL + gops::VALUE_STATS + gops::NORM_CTL;

/// Owns the trainable networks and runs the PPO updates. The whole update runs on the GPU:
/// minibatches are gathered from the GPU rollout and the losses computed by kernels; only the
/// advantages and returns go up and a few statistics come back.
pub struct Learner {
    pub policy: Net,
    pub value: Net,
    cfg: PpoConfig,
    pub(crate) rng: Rng,
    order: Vec<u32>,
    dev: LearnerBuffers,
}

impl Learner {
    fn update(&mut self, r: &Rollout, g: &RolloutGpu, stats: &mut IterStats) {
        let gpu = self.policy.mlp.gpu().clone();
        let d = self.policy.mlp.in_dim();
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
        if self.order.len() != total {
            self.order = (0..total as u32).collect();
        }

        let batches_per_epoch = total.div_ceil(mb);
        dv.stats.ensure(batches_per_epoch * SLOT);
        let mut host_stats = vec![0.0f32; batches_per_epoch * SLOT];

        let mut sums = [CompSum::default(); 7];
        let mut batches = 0u32;
        for epoch in 0..self.cfg.epochs {
            self.rng.shuffle(&mut self.order);
            dv.order.upload(&self.order);
            let mut epoch_kl = CompSum::default();
            let mut epoch_batches = 0u32;
            let mut sizes = Vec::with_capacity(batches_per_epoch);
            let mut start = 0;
            while start < total {
                let m = mb.min(total - start);
                let slot = sizes.len() * SLOT;
                sizes.push(m);
                let idx = dv.order.at(start);
                gops::gather_rows(&gpu, m, d, idx, g.obs.ptr(), dv.mb_obs.ptr());
                gops::gather_rows(&gpu, m, 1, idx, g.actions.ptr(), dv.mb_actions.ptr());
                gops::gather_rows(&gpu, m, 1, idx, g.logp.ptr(), dv.mb_logp.ptr());
                gops::gather_rows(&gpu, m, 1, idx, dv.adv.ptr(), dv.mb_adv.ptr());
                gops::gather_rows(&gpu, m, 1, idx, dv.ret.ptr(), dv.mb_ret.ptr());

                // Nothing in a minibatch waits for the GPU: losses, norms and clip factors stay on it
                let (p_stats, p_ctl) = (dv.stats.at(slot), dv.stats.at(slot + gops::POLICY_STATS));
                let (v_stats, v_ctl) = (dv.stats.at(slot + gops::POLICY_STATS + gops::NORM_CTL), dv.stats.at(slot + gops::POLICY_STATS + gops::NORM_CTL + gops::VALUE_STATS));
                let logits = self.policy.forward_dev(&dv.mb_obs, m).ptr();
                gops::ppo_policy_loss_to(
                    &gpu, &mut dv.scratch, m, na, logits, dv.mb_actions.ptr(), dv.mb_logp.ptr(), dv.mb_adv.ptr(), self.cfg.clip, self.cfg.ent_coef, dv.d_logits.ptr(), p_stats,
                );
                self.policy.train_step_to(&dv.d_logits, self.cfg.max_grad_norm, p_ctl);

                let v = self.value.forward_dev(&dv.mb_obs, m).ptr();
                gops::ppo_value_loss_to(&gpu, &mut dv.scratch, m, v, dv.mb_ret.ptr(), dv.d_v.ptr(), v_stats);
                self.value.train_step_to(&dv.d_v, self.cfg.max_grad_norm, v_ctl);
                start += m;
            }

            // One wait per epoch: the minibatch stats (also needed for the KL early stop)
            let n_stats = sizes.len() * SLOT;
            dv.stats.download(&mut host_stats[..n_stats]);
            for (j, &m) in sizes.iter().enumerate() {
                let st = &host_stats[j * SLOT..(j + 1) * SLOT];
                let inv_m = 1.0 / m as f32;
                let sum = |k: usize| CompSum { sum: st[2 * k], comp: st[2 * k + 1] }.value();
                let (surrogate, entropy, approx_kl, clip_frac) = (sum(0) * inv_m, sum(1) * inv_m, sum(2) * inv_m, sum(3) * inv_m);
                let pg = st[gops::POLICY_STATS];
                let vo = gops::POLICY_STATS + gops::NORM_CTL;
                let vl = 0.5 * CompSum { sum: st[vo], comp: st[vo + 1] }.value() * inv_m;
                let vg = st[vo + gops::VALUE_STATS];
                let loss = surrogate - self.cfg.ent_coef * entropy;
                for (s, x) in sums.iter_mut().zip([loss, entropy, approx_kl, clip_frac, vl, pg, vg]) {
                    s.add(x);
                }
                epoch_kl.add(approx_kl);
                batches += 1;
                epoch_batches += 1;
            }
            stats.epochs_run = epoch + 1;
            if let Some(target) = self.cfg.target_kl {
                if epoch_kl.value() / epoch_batches as f32 > 1.5 * target {
                    break;
                }
            }
        }
        let mean = |s: CompSum| s.value() / batches.max(1) as f32;
        stats.policy = PolicyStats { loss: mean(sums[0]), entropy: mean(sums[1]), approx_kl: mean(sums[2]), clip_frac: mean(sums[3]) };
        stats.value_loss = mean(sums[4]);
        stats.policy_grad_norm = mean(sums[5]);
        stats.value_grad_norm = mean(sums[6]);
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
        let mut rng = Rng::new(cfg.seed);
        // Small policy output gain: near-uniform initial action distribution
        let policy_mlp = build_mlp(d, &cfg.policy_hidden, a, cfg.activation, 0.01, &mut rng);
        let value_mlp = build_mlp(d, &cfg.value_hidden, 1, cfg.activation, 1.0, &mut rng);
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
            value: Infer::new(gpu, &value_mlp),
            gpu: gpu.clone(),
            input: DeviceBuffer::zeros(gpu, 0),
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
            boot_obs: Vec::new(),
            boot_idx: Vec::new(),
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
                stats: z(),
                scratch: Scratch::new(gpu),
            },
        };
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
        self.collector.sync_from(&self.learner.policy, &self.learner.value);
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
        stats.notes = std::mem::take(&mut self.collector.notes);
        stats
    }

    fn episode_stats(episodes: &[EpisodeInfo], stats: &mut IterStats) {
        stats.episodes = episodes.len();
        if episodes.is_empty() {
            return;
        }
        let k = episodes.len() as f32;
        let (mut ret, mut len, mut blue) = (CompSum::default(), CompSum::default(), CompSum::default());
        let mut n_blue = 0u32;
        for e in episodes {
            ret.add(e.mean_return);
            len.add(e.length as f32);
            if let Some(b) = e.blue_return {
                blue.add(b);
                n_blue += 1;
            }
            match e.scored_by {
                Some(Team::Blue) => stats.goals_blue += 1,
                Some(Team::Orange) => stats.goals_orange += 1,
                None => {}
            }
        }
        stats.mean_episode_return = Some(ret.value() / k);
        stats.mean_episode_length = Some(len.value() / k);
        stats.mean_blue_return = (n_blue > 0).then(|| blue.value() / n_blue as f32);
    }

    /// Greedy or sampled actions for raw observations, from the current (trainable) policy
    pub fn act(&mut self, raw_obs: &[f32], greedy: bool) -> Vec<u32> {
        let (d, na) = (self.collector.env.obs_dim(), self.collector.env.num_actions());
        let rows = raw_obs.len() / d;
        let mut x = vec![0.0; raw_obs.len()];
        self.collector.normalize_into(raw_obs, &mut x);
        let logits = self.learner.policy.forward(&x, rows).to_vec();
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
    use crate::cartpole::CartPole;

    /// The deferred bootstrap adds exactly γ·V(final obs) to every truncated step's reward, with V
    /// from an independent CPU forward of the same value network
    #[test]
    fn deferred_bootstrap_adds_value_of_final_state() {
        let gpu = match Gpu::new(0) {
            Ok(g) => g,
            Err(e) => return println!("skipping: no CUDA GPU ({e})"),
        };
        // Episodes of 10 steps, so most of them end by truncation; unscaled rewards (always 1)
        let mut env = CartPole::new(32, 3);
        env.max_steps = 10;
        let cfg = PpoConfig { steps_per_iter: 64, scale_rewards: false, overlap: false, policy_hidden: vec![32], value_hidden: vec![32], ..PpoConfig::default() };
        let mut t = Trainer::new(env, cfg, &gpu);
        let (mut r, mut g) = t.spare.take().unwrap();
        t.collector.collect(&mut r, &mut g);
        let (idx, obs) = (t.collector.boot_idx.clone(), t.collector.boot_obs.clone());
        assert!(idx.len() > 50, "expected many truncations, got {}", idx.len());

        let value = t.learner.value.to_cpu();
        let mut ws = rlf_nn::Workspace::default();
        let v = value.forward(&obs, idx.len(), &mut ws).to_vec();
        let gamma = t.cfg.gamma;
        for (k, (&i, &vi)) in idx.iter().zip(&v).enumerate() {
            let want = gamma.mul_add(vi, 1.0);
            let got = r.rewards[i];
            assert!((got - want).abs() <= 1e-5 * (1.0 + want.abs()), "truncation {k} (rollout index {i}): reward {got}, want {want}");
            assert_eq!(r.dones[i], 1, "a truncated step must end its episode");
        }
    }
}
