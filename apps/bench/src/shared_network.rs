//! FP32 actor/critic architectures for the synchronous reference PPO experiment.
//!
//! The shared model has one trunk, a combined linear output, one global gradient clip and one
//! Adam state. The separate model clips and optimizes its two networks independently. Neither
//! path uses the production trainer's overlapped, GPU-resident rollout/loss pipeline.

use rlf_common::Rng;
use rlf_cuda::{DeviceBuffer, Gpu, ops};
use rlf_nn::{Activation, Mlp, init};
use rlf_ppo::net::Net;
use std::sync::Arc;

enum Networks {
    Shared(Net),
    Separate { actor: Net, critic: Net },
}

pub struct ActorCritic {
    networks: Networks,
    obs_dim: usize,
    actions: usize,
    rows: usize,
    can_step: bool,
    gradient: Vec<f32>,
    d_out: DeviceBuffer<f32>,
    control: DeviceBuffer<f32>,
}

/// Initialize each head independently: making a single orthogonal (actions + 1)-row matrix
/// would change the policy's initialization relative to the separate architecture. The shared
/// trunk and policy head instead consume exactly the same random draws as the separate actor.
fn initialized_mlp(obs_dim: usize, hidden: &[usize], policy_outputs: usize, value_output: bool, activation: Activation, rng: &mut Rng) -> Mlp {
    let outputs = policy_outputs + usize::from(value_output);
    let mut dims = Vec::with_capacity(hidden.len() + 2);
    dims.push(obs_dim);
    dims.extend_from_slice(hidden);
    dims.push(outputs);
    let mut mlp = Mlp::new(&dims, activation, Activation::Identity);
    let last = mlp.num_layers() - 1;
    for layer in 0..last {
        let (wr, _) = mlp.layer_ranges(layer);
        init::orthogonal(&mut mlp.params_mut()[wr], dims[layer + 1], dims[layer], 2.0f32.sqrt(), rng);
    }
    let (wr, _) = mlp.layer_ranges(last);
    let width = dims[last];
    let head = &mut mlp.params_mut()[wr];
    let policy_len = policy_outputs * width;
    if policy_outputs > 0 {
        init::orthogonal(&mut head[..policy_len], policy_outputs, width, 0.01, rng);
    }
    if value_output {
        init::orthogonal(&mut head[policy_len..], 1, width, 1.0, rng);
    }
    // Mlp::new initializes every bias to zero.
    mlp
}

/// Upload only the active prefix; the device buffer retains its high-water allocation.
fn update(net: &mut Net, gradient: &[f32], d_out: &mut DeviceBuffer<f32>, control: &DeviceBuffer<f32>, max_grad_norm: f32) {
    d_out.ensure(gradient.len());
    d_out.upload(gradient);
    net.train_step_to(d_out, max_grad_norm, control.ptr());
    let mut result = [0.0; ops::NORM_CTL];
    control.download(&mut result);
    assert!(result[0].is_finite(), "nonfinite parameter gradient in actor/critic experiment");
}

impl ActorCritic {
    #[allow(clippy::too_many_arguments)]
    pub fn new(gpu: &Arc<Gpu>, obs_dim: usize, hidden: &[usize], actions: usize, activation: Activation, lr: f32, shared: bool, seed: u64) -> Self {
        assert!(actions > 0);
        assert!(lr.is_finite() && lr >= 0.0);
        let mut rng = Rng::new(seed);
        let networks = if shared {
            Networks::Shared(Net::new(gpu, initialized_mlp(obs_dim, hidden, actions, true, activation, &mut rng), lr))
        } else {
            let actor = Net::new(gpu, initialized_mlp(obs_dim, hidden, actions, false, activation, &mut rng), lr);
            let critic = Net::new(gpu, initialized_mlp(obs_dim, hidden, 0, true, activation, &mut rng), lr);
            Networks::Separate { actor, critic }
        };
        Self {
            networks, obs_dim, actions, rows: 0, can_step: false,
            gradient: Vec::new(),
            d_out: DeviceBuffer::zeros(gpu, 0),
            control: DeviceBuffer::zeros(gpu, ops::NORM_CTL),
        }
    }

    /// Saves activations for the next `step`; a subsequent forward replaces that minibatch.
    pub fn forward(&mut self, obs: &[f32], rows: usize, logits: &mut [f32], values: &mut [f32]) {
        assert!(rows > 0);
        assert_eq!(obs.len(), rows * self.obs_dim);
        assert_eq!(logits.len(), rows * self.actions);
        assert_eq!(values.len(), rows);
        match &mut self.networks {
            Networks::Shared(net) => {
                let output = net.forward(obs, rows);
                for ((row, policy), value) in output.chunks_exact(self.actions + 1).zip(logits.chunks_exact_mut(self.actions)).zip(values) {
                    policy.copy_from_slice(&row[..self.actions]);
                    *value = row[self.actions];
                }
            }
            Networks::Separate { actor, critic } => {
                logits.copy_from_slice(actor.forward(obs, rows));
                values.copy_from_slice(critic.forward(obs, rows));
            }
        }
        self.rows = rows;
        self.can_step = true;
    }

    /// Gradients are derivatives of the *mean* losses: no second batch-size division is applied.
    /// `d_values` is unweighted; this method applies `value_coef` exactly once. In shared mode,
    /// even a value-only update changes the policy trunk, so callers must stop ALL updates on KL.
    pub fn step(&mut self, d_logits: &[f32], d_values: &[f32], value_coef: f32, max_grad_norm: f32) {
        assert!(self.can_step, "step requires a fresh forward");
        assert_eq!(d_logits.len(), self.rows * self.actions);
        assert_eq!(d_values.len(), self.rows);
        assert!(value_coef.is_finite() && value_coef >= 0.0);
        assert!(max_grad_norm.is_finite() && max_grad_norm > 0.0);
        match &mut self.networks {
            Networks::Shared(net) => {
                self.gradient.resize(self.rows * (self.actions + 1), 0.0);
                for ((row, policy), &value) in self.gradient.chunks_exact_mut(self.actions + 1).zip(d_logits.chunks_exact(self.actions)).zip(d_values) {
                    row[..self.actions].copy_from_slice(policy);
                    row[self.actions] = value_coef * value;
                }
                update(net, &self.gradient, &mut self.d_out, &self.control, max_grad_norm);
            }
            Networks::Separate { actor, critic } => {
                self.gradient.resize(self.rows, 0.0);
                for (dst, &src) in self.gradient.iter_mut().zip(d_values) {
                    *dst = value_coef * src;
                }
                update(actor, d_logits, &mut self.d_out, &self.control, max_grad_norm);
                update(critic, &self.gradient, &mut self.d_out, &self.control, max_grad_norm);
            }
        }
        self.can_step = false;
    }

    pub fn num_params(&self) -> usize {
        match &self.networks {
            Networks::Shared(net) => net.mlp.num_params(),
            Networks::Separate { actor, critic } => actor.mlp.num_params() + critic.mlp.num_params(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rlf_nn::{Adam, Workspace, clip_grad_norm};
    use rlf_ppo::loss::{policy_loss, value_loss};

    const OBS: [f32; 6] = [0.4, -0.8, 0.7, 0.2, -0.3, 0.9];
    const COEF: f32 = 0.37;
    const LR: f32 = 0.003;

    fn gpu() -> Option<Arc<Gpu>> {
        match Gpu::new(0) {
            Ok(g) => Some(g),
            Err(e) => { println!("skipping: no CUDA GPU ({e})"); None }
        }
    }

    fn close(actual: &[f32], expected: &[f32], atol: f32, rtol: f32) {
        assert_eq!(actual.len(), expected.len());
        for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
            assert!(a.is_finite() && b.is_finite() && (a - b).abs() <= atol + rtol * b.abs(), "at {i}: {a} vs {b}");
        }
    }

    // Use the real PPO objective, with ratios safely inside the clipping interval.
    fn objective(logits: &[f32], values: &[f32]) -> (f32, Vec<f32>, Vec<f32>) {
        let mut dp = vec![0.0; 6];
        let mut dv = vec![0.0; 3];
        let policy = policy_loss(logits, 2, &[0, 1, 0], &[-2.0f32.ln(); 3], &[0.7, -0.2, 1.1], 0.2, 0.01, &mut dp);
        let value = value_loss(values, &[0.3, -0.7, 1.2], &mut dv);
        (policy.loss + COEF * value, dp, dv)
    }

    fn split(output: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let mut policy = Vec::new();
        let mut values = Vec::new();
        for row in output.chunks_exact(3) {
            policy.extend_from_slice(&row[..2]);
            values.push(row[2]);
        }
        (policy, values)
    }

    // Independent reference: backward each objective separately, then add parameter gradients.
    // This does not reproduce the implementation's combined output-gradient packing.
    fn combined_reference(cpu: &Mlp, ws: &mut Workspace, dp: &[f32], dv: &[f32]) -> Vec<f32> {
        let mut policy_only = vec![0.0; 9];
        let mut value_only = vec![0.0; 9];
        for row in 0..3 {
            policy_only[row * 3] = dp[row * 2];
            policy_only[row * 3 + 1] = dp[row * 2 + 1];
            value_only[row * 3 + 2] = dv[row];
        }
        let mut gp = vec![0.0; cpu.num_params()];
        let mut gv = vec![0.0; cpu.num_params()];
        cpu.backward(ws, &policy_only, &mut gp, false, false);
        cpu.backward(ws, &value_only, &mut gv, false, false);
        for (p, v) in gp.iter_mut().zip(gv) { *p += COEF * v; }
        gp
    }

    fn assert_update(net: &Net, mut cpu: Mlp, mut grads: Vec<f32>, max_norm: f32) {
        clip_grad_norm(&mut grads, max_norm);
        let mut adam = Adam::new(cpu.num_params(), LR);
        adam.step(cpu.params_mut(), &grads);
        close(net.to_cpu().params(), cpu.params(), 3e-6, 2e-5);
        // First-step parameters alone mostly test signs; moments also test gradient magnitude,
        // value coefficient and clipping, and the count proves exactly one optimizer step.
        let (m, v, steps) = net.adam.state();
        assert_eq!(steps, 1);
        let expected_m: Vec<f32> = grads.iter().map(|g| (1.0 - 0.9f32) * g).collect();
        let expected_v: Vec<f32> = grads.iter().map(|g| (1.0 - 0.999f32) * g * g).collect();
        close(&m, &expected_m, 2e-7, 2e-5);
        close(&v, &expected_v, 2e-9, 4e-5);
    }

    #[test]
    fn initialization_has_matching_actor_and_correct_head_gains() {
        let shared = initialized_mlp(2, &[5, 4], 2, true, Activation::Tanh, &mut Rng::new(13));
        let actor = initialized_mlp(2, &[5, 4], 2, false, Activation::Tanh, &mut Rng::new(13));
        let mut ws = Workspace::default();
        let (logits, _) = split(shared.forward(&OBS, 3, &mut ws));
        close(&logits, actor.forward(&OBS, 3, &mut Workspace::default()), 0.0, 0.0);
        for layer in 0..shared.num_layers() {
            let (wr, br) = shared.layer_ranges(layer);
            assert!(shared.params()[br].iter().all(|&b| b == 0.0));
            let rows = shared.dims()[layer + 1];
            let cols = shared.dims()[layer];
            let weights = &shared.params()[wr];
            if layer + 1 == shared.num_layers() {
                for (row, w) in weights.chunks_exact(cols).enumerate() {
                    let norm: f32 = w.iter().map(|x| x * x).sum();
                    close(&[norm], &[if row < 2 { 0.0001 } else { 1.0 }], 2e-7, 2e-6);
                }
                let dot: f32 = weights[..cols].iter().zip(&weights[cols..2 * cols]).map(|(a, b)| a * b).sum();
                assert!(dot.abs() < 1e-8);
            } else {
                // Semi-orthogonal tall matrices have orthogonal columns; wide ones have rows.
                let (small, big) = (rows.min(cols), rows.max(cols));
                for a in 0..small {
                    for b in 0..small {
                        let dot: f32 = (0..big).map(|k| {
                            if rows <= cols { weights[a * cols + k] * weights[b * cols + k] }
                            else { weights[k * cols + a] * weights[k * cols + b] }
                        }).sum();
                        close(&[dot], &[if a == b { 2.0 } else { 0.0 }], 1e-6, 1e-6);
                    }
                }
            }
        }
    }

    #[test]
    fn shared_forward_matches_cpu_for_multiple_batch_sizes() {
        let Some(gpu) = gpu() else { return };
        for hidden in [&[][..], &[5, 4][..]] {
            let mut model = ActorCritic::new(&gpu, 2, hidden, 2, Activation::Tanh, LR, true, 13);
            let Networks::Shared(net) = &model.networks else { unreachable!() };
            let cpu = net.to_cpu();
            assert_eq!(model.num_params(), cpu.num_params());
            for rows in [3, 1, 3] {
                let mut logits = vec![0.0; rows * 2];
                let mut values = vec![0.0; rows];
                model.forward(&OBS[..rows * 2], rows, &mut logits, &mut values);
                let (expected_p, expected_v) = split(cpu.forward(&OBS[..rows * 2], rows, &mut Workspace::default()));
                close(&logits, &expected_p, 2e-7, 2e-5);
                close(&values, &expected_v, 2e-6, 2e-5);
            }
        }
    }

    #[test]
    fn shared_ppo_gradient_and_one_adam_update_match_cpu() {
        let Some(gpu) = gpu() else { return };
        for max_norm in [0.05, 100.0] {
            let mut model = ActorCritic::new(&gpu, 2, &[5, 4], 2, Activation::Tanh, LR, true, 17);
            let Networks::Shared(net) = &model.networks else { unreachable!() };
            let cpu = net.to_cpu();
            let mut ws = Workspace::default();
            let (cp, cv) = split(cpu.forward(&OBS, 3, &mut ws));
            let (_, dp, dv) = objective(&cp, &cv);
            let grads = combined_reference(&cpu, &mut ws, &dp, &dv);
            model.forward(&OBS, 3, &mut [0.0; 6], &mut [0.0; 3]);
            model.step(&dp, &dv, COEF, max_norm);
            let Networks::Shared(net) = &model.networks else { unreachable!() };
            assert_update(net, cpu, grads, max_norm);
        }
    }

    #[test]
    fn shared_combined_objective_matches_finite_differences() {
        let mut cpu = initialized_mlp(2, &[3], 2, true, Activation::Tanh, &mut Rng::new(19));
        let mut ws = Workspace::default();
        let (p, v) = split(cpu.forward(&OBS, 3, &mut ws));
        let (_, dp, dv) = objective(&p, &v);
        let grads = combined_reference(&cpu, &mut ws, &dp, &dv);
        let h = 0.002;
        for (i, &gradient) in grads.iter().enumerate() {
            let original = cpu.params()[i];
            cpu.params_mut()[i] = original + h;
            let (p, v) = split(cpu.forward(&OBS, 3, &mut ws));
            let plus = objective(&p, &v).0;
            cpu.params_mut()[i] = original - h;
            let (p, v) = split(cpu.forward(&OBS, 3, &mut ws));
            let minus = objective(&p, &v).0;
            cpu.params_mut()[i] = original;
            close(&[gradient], &[(plus - minus) / (2.0 * h)], 8e-5, 0.003);
        }
    }

    #[test]
    fn value_only_step_changes_shared_trunk_and_actor_not_separate_actor() {
        let Some(gpu) = gpu() else { return };
        for shared in [true, false] {
            let mut model = ActorCritic::new(&gpu, 2, &[5, 4], 2, Activation::Tanh, LR, shared, 23);
            let before = match &model.networks {
                Networks::Shared(net) => net.to_cpu(),
                Networks::Separate { actor, .. } => actor.to_cpu(),
            };
            let mut logits = [0.0; 6];
            model.forward(&OBS, 3, &mut logits, &mut [0.0; 3]);
            model.step(&[0.0; 6], &[0.4, -0.7, 1.1], COEF, 0.5);
            let after = match &model.networks {
                Networks::Shared(net) => net.to_cpu(),
                Networks::Separate { actor, .. } => actor.to_cpu(),
            };
            let mut updated_logits = [0.0; 6];
            model.forward(&OBS, 3, &mut updated_logits, &mut [0.0; 3]);
            if shared {
                let hidden = before.layer_ranges(0).0;
                assert!(before.params()[hidden.clone()].iter().zip(&after.params()[hidden]).any(|(a, b)| (a - b).abs() > 1e-6));
                assert!(logits.iter().zip(updated_logits).any(|(a, b)| (a - b).abs() > 1e-7));
                let (head, _) = before.layer_ranges(before.num_layers() - 1);
                let policy_end = head.start + 2 * before.dims()[before.num_layers() - 1];
                assert_eq!(&before.params()[head.start..policy_end], &after.params()[head.start..policy_end]);
            } else {
                assert_eq!(before.params(), after.params());
                assert_eq!(logits, updated_logits);
            }
        }
    }

    #[test]
    fn separate_forward_and_independent_updates_match_cpu() {
        let Some(gpu) = gpu() else { return };
        let mut model = ActorCritic::new(&gpu, 2, &[5, 4], 2, Activation::Tanh, LR, false, 29);
        let Networks::Separate { actor, critic } = &model.networks else { unreachable!() };
        let actor_cpu = actor.to_cpu();
        let critic_cpu = critic.to_cpu();
        assert_eq!(model.num_params(), actor_cpu.num_params() + critic_cpu.num_params());
        let mut aws = Workspace::default();
        let mut cws = Workspace::default();
        let cp = actor_cpu.forward(&OBS, 3, &mut aws);
        let cv = critic_cpu.forward(&OBS, 3, &mut cws);
        let (_, dp, mut dv) = objective(cp, cv);
        let mut logits = [0.0; 6];
        let mut values = [0.0; 3];
        model.forward(&OBS, 3, &mut logits, &mut values);
        close(&logits, cp, 2e-7, 2e-5);
        close(&values, cv, 2e-6, 2e-5);
        model.step(&dp, &dv, COEF, 0.05);
        for value in &mut dv { *value *= COEF; }
        let mut ag = vec![0.0; actor_cpu.num_params()];
        let mut cg = vec![0.0; critic_cpu.num_params()];
        actor_cpu.backward(&mut aws, &dp, &mut ag, false, false);
        critic_cpu.backward(&mut cws, &dv, &mut cg, false, false);
        let Networks::Separate { actor, critic } = &model.networks else { unreachable!() };
        assert_update(actor, actor_cpu, ag, 0.05);
        assert_update(critic, critic_cpu, cg, 0.05);
    }
}
