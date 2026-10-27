use super::*;
use super::tests::BootstrapEnv;
use rlf_nn::{Adam, Workspace, clip_grad_norm};

fn gpu() -> Option<Arc<Gpu>> {
    match Gpu::new(0) {
        Ok(gpu) => Some(gpu),
        Err(e) => { println!("skipping: no CUDA GPU ({e})"); None }
    }
}

fn config() -> PpoConfig {
    PpoConfig {
        shared_network: true, steps_per_iter: 1, epochs: 1, minibatch_size: 6,
        policy_hidden: vec![5, 4], value_hidden: vec![5, 4], activation: Activation::Tanh,
        policy_lr: 1e-3, value_lr: 1e-3, target_kl: None,
        normalize_obs: false, scale_rewards: false, normalize_advantages: false,
        overlap: false, pipeline: false, cuda_graphs: false, seed: 17,
        ..PpoConfig::default()
    }
}

fn close(actual: &[f32], expected: &[f32], atol: f32, rtol: f32) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(a.is_finite() && b.is_finite() && (a - b).abs() <= atol + rtol * b.abs(), "at {i}: {a} vs {b}");
    }
}

fn objective(cpu: &Mlp, obs: &[f32], actions: &[u32], adv: &[f32], returns: &[f32], coef: f32, ws: &mut Workspace) -> (f32, Vec<f32>, Vec<f32>) {
    let out = cpu.forward(obs, obs.len(), ws);
    let logits: Vec<f32> = out.chunks_exact(3).flat_map(|r| r[..2].iter().copied()).collect();
    let values: Vec<f32> = out.chunks_exact(3).map(|r| r[2]).collect();
    let mut dp = vec![0.0; logits.len()];
    let mut dv = vec![0.0; values.len()];
    let policy = crate::loss::policy_loss(&logits, 2, actions, &vec![-2.0f32.ln(); obs.len()], adv, 0.2, 0.01, &mut dp);
    let value = crate::loss::value_loss(&values, returns, &mut dv);
    (policy.loss + coef * value, dp, dv)
}

fn reference_gradients(cpu: &Mlp, ws: &mut Workspace, dp: &[f32], dv: &[f32], coef: f32) -> Vec<f32> {
    // Independent backwards for each objective, then combine parameter gradients.
    let mut actor = vec![0.0; dv.len() * 3];
    let mut critic = vec![0.0; actor.len()];
    for i in 0..dv.len() {
        actor[i * 3..i * 3 + 2].copy_from_slice(&dp[i * 2..i * 2 + 2]);
        critic[i * 3 + 2] = dv[i];
    }
    let mut gp = vec![0.0; cpu.num_params()];
    let mut gv = vec![0.0; cpu.num_params()];
    cpu.backward(ws, &actor, &mut gp, false, false);
    cpu.backward(ws, &critic, &mut gv, false, false);
    for (p, v) in gp.iter_mut().zip(gv) { *p += coef * v; }
    gp
}

#[test]
fn shared_initialization_preserves_actor_and_exports_exact_heads() {
    let joint = build_joint(3, &[5, 4], 2, Activation::Tanh, &mut Rng::new(13));
    let actor = build_mlp(3, &[5, 4], 2, Activation::Tanh, 0.01, &mut Rng::new(13));
    let (policy, value) = split_joint(&joint, 2);
    assert_eq!(policy.params(), actor.params());
    assert_eq!(join_heads(&policy, &value).params(), joint.params());
    let prefix = policy.layer_ranges(policy.num_layers() - 1).0.start;
    assert_eq!(&policy.params()[..prefix], &value.params()[..prefix]);
    let mut ws = Workspace::default();
    let mut pws = Workspace::default();
    let mut vws = Workspace::default();
    let obs = [0.2, -0.1, 0.7, -0.4, 0.3, 0.8];
    let outputs = joint.forward(&obs, 2, &mut ws);
    let logits = policy.forward(&obs, 2, &mut pws);
    let values = value.forward(&obs, 2, &mut vws);
    for row in 0..2 {
        assert_eq!(&outputs[row * 3..row * 3 + 2], &logits[row * 2..row * 2 + 2]);
        assert_eq!(outputs[row * 3 + 2], values[row]);
    }
}

#[test]
fn production_shared_gradient_weight_clip_and_adam_match_cpu() {
    let Some(gpu) = gpu() else { return };
    for coef in [0.0, 0.25, 1.0, 2.0] {
        for max_norm in [0.05, 100.0] {
            let cfg = PpoConfig { shared_value_coef: coef, max_grad_norm: max_norm, ..config() };
            let mut trainer = Trainer::new(BootstrapEnv { ticks: [0; 6] }, cfg, &gpu);
            assert!(trainer.learner.is_shared());
            assert!(trainer.learner.value_optimizer().is_none());
            assert!(trainer.collector.value.is_none());
            let mut cpu = trainer.learner.models.primary().to_cpu();
            assert_eq!(trainer.learner.optimizer_layout(), (cpu.num_params(), None));
            let obs = [-0.4, 0.2, 0.7, -0.8, 0.3, 0.9];
            let actions = [0, 1, 0, 1, 1, 0];
            let advantages = [0.7, -0.2, 1.1, -0.4, 0.6, -0.1];
            let returns = [0.3, -0.7, 1.2, -0.1, 0.8, 0.5];
            let mut order: Vec<u32> = (0..6).collect();
            trainer.learner.rng.clone().shuffle(&mut order);
            let ordered_obs: Vec<f32> = order.iter().map(|&i| obs[i as usize]).collect();
            let ordered_actions: Vec<u32> = order.iter().map(|&i| actions[i as usize]).collect();
            let ordered_adv: Vec<f32> = order.iter().map(|&i| advantages[i as usize]).collect();
            let ordered_ret: Vec<f32> = order.iter().map(|&i| returns[i as usize]).collect();
            let mut ws = Workspace::default();
            let (_, dp, dv) = objective(&cpu, &ordered_obs, &ordered_actions, &ordered_adv, &ordered_ret, coef, &mut ws);
            let mut grads = reference_gradients(&cpu, &mut ws, &dp, &dv, coef);
            clip_grad_norm(&mut grads, max_norm);
            let mut adam = Adam::new(cpu.num_params(), 1e-3);
            adam.step(cpu.params_mut(), &grads);
            let mut r = Rollout::new(1, 6);
            r.advantages.copy_from_slice(&advantages);
            r.returns.copy_from_slice(&returns);
            let mut g = RolloutGpu::new(&gpu, 1, 6, 1);
            g.obs.upload(&obs);
            g.actions.upload(&actions);
            g.logp.upload(&[-2.0f32.ln(); 6]);
            let mut stats = IterStats::default();
            trainer.learner.update(&mut r, &mut g, &mut stats);
            close(trainer.learner.models.primary().to_cpu().params(), cpu.params(), 3e-6, 2e-5);
            let (m, v, count) = trainer.learner.policy_optimizer().state();
            assert_eq!(count, 1);
            close(&m, &grads.iter().map(|g| (1.0 - 0.9f32) * g).collect::<Vec<_>>(), 2e-7, 2e-5);
            close(&v, &grads.iter().map(|g| (1.0 - 0.999f32) * g * g).collect::<Vec<_>>(), 2e-9, 4e-5);
            assert_eq!(stats.policy_grad_norm, stats.value_grad_norm);
            assert_eq!((stats.policy_minibatches_run, stats.value_minibatches_run), (1, 1));
        }
    }
}

#[test]
fn shared_combined_objective_matches_finite_differences() {
    let mut cpu = build_joint(1, &[3], 2, Activation::Tanh, &mut Rng::new(19));
    let (obs, actions, adv, returns) = ([-0.4, 0.2, 0.7], [0, 1, 0], [0.7, -0.2, 1.1], [0.3, -0.7, 1.2]);
    let coef = 0.37;
    let mut ws = Workspace::default();
    let (_, dp, dv) = objective(&cpu, &obs, &actions, &adv, &returns, coef, &mut ws);
    let grads = reference_gradients(&cpu, &mut ws, &dp, &dv, coef);
    for (i, gradient) in grads.into_iter().enumerate() {
        let original = cpu.params()[i];
        cpu.params_mut()[i] = original + 0.002;
        let plus = objective(&cpu, &obs, &actions, &adv, &returns, coef, &mut ws).0;
        cpu.params_mut()[i] = original - 0.002;
        let minus = objective(&cpu, &obs, &actions, &adv, &returns, coef, &mut ws).0;
        cpu.params_mut()[i] = original;
        close(&[gradient], &[(plus - minus) / 0.004], 8e-5, 0.003);
    }
}

#[test]
fn value_only_objective_updates_shared_trunk_and_actor_predictions() {
    let Some(gpu) = gpu() else { return };
    let mut trainer = Trainer::new(BootstrapEnv { ticks: [0; 6] }, PpoConfig { ent_coef: 0.0, ..config() }, &gpu);
    let before = trainer.learner.policy_to_cpu();
    let mut r = Rollout::new(1, 6);
    r.advantages.fill(0.0);
    r.returns.fill(3.0);
    let mut g = RolloutGpu::new(&gpu, 1, 6, 1);
    g.obs.upload(&[0.7; 6]);
    g.logp.upload(&[-2.0f32.ln(); 6]);
    trainer.learner.update(&mut r, &mut g, &mut IterStats::default());
    let after = trainer.learner.policy_to_cpu();
    let prefix = before.layer_ranges(before.num_layers() - 1).0.start;
    assert_ne!(&before.params()[..prefix], &after.params()[..prefix]);
    assert_eq!(&before.params()[prefix..], &after.params()[prefix..]);
    assert_ne!(before.forward(&[0.7], 1, &mut Workspace::default()), after.forward(&[0.7], 1, &mut Workspace::default()));
    assert_eq!(trainer.learner.policy_optimizer().steps(), 1);
}

#[test]
fn shared_kl_and_nonfinite_rejections_preserve_both_heads_and_adam() {
    let Some(gpu) = gpu() else { return };
    for (logp, target, advantage, kl_check) in [(-4.0, 1.0, -1.0, true), (f32::NAN, 1.0, -1.0, false), (-2.0f32.ln(), f32::NAN, -1.0, false), (-2.0f32.ln(), 1.0, f32::INFINITY, false)] {
        let cfg = PpoConfig { steps_per_iter: 3, minibatch_size: 7, epochs: 3, kl_check_minibatch: kl_check, target_kl: kl_check.then_some(0.01), ..config() };
        let mut trainer = Trainer::new(BootstrapEnv { ticks: [0; 6] }, cfg, &gpu);
        trainer.learner.models.primary_mut().forward(&[0.5], 1);
        trainer.learner.models.primary_mut().train_step(&[0.25, -0.25, 0.3], 0.5);
        let before = trainer.learner.models.primary().to_cpu();
        let state = trainer.learner.policy_optimizer().state();
        let mut r = Rollout::new(3, 6);
        r.advantages.fill(advantage);
        r.returns.fill(target);
        let mut g = RolloutGpu::new(&gpu, 3, 6, 1);
        g.logp.upload(&[logp; 18]);
        let mut stats = IterStats::default();
        trainer.learner.update(&mut r, &mut g, &mut stats);
        assert_eq!(before.params(), trainer.learner.models.primary().to_cpu().params());
        assert_eq!(state, trainer.learner.policy_optimizer().state());
        assert_eq!((stats.policy_minibatches_run, stats.value_minibatches_run), (0, 0));
        assert_eq!((stats.policy_epochs_run, stats.value_epochs_run), (0, 0));
        assert_eq!(stats.kl_stopped, kl_check);
    }
}

#[test]
fn shared_graph_replay_matches_launches_across_execution_paths() {
    let Some(gpu) = gpu() else { return };
    for overlap in [false, true] {
        for pipeline in [false, true] {
            for fresh_gae in [false, true] {
                let cfg = PpoConfig { steps_per_iter: 5, epochs: 2, minibatch_size: 7, overlap, pipeline, fresh_gae, normalize_obs: true, ..config() };
                let mut normal = Trainer::new(BootstrapEnv { ticks: [0; 6] }, cfg.clone(), &gpu);
                let mut graphs = Trainer::new(BootstrapEnv { ticks: [0; 6] }, PpoConfig { cuda_graphs: true, ..cfg }, &gpu);
                for _ in 0..3 {
                    let a = normal.iterate();
                    let b = graphs.iterate();
                    assert_eq!((a.policy.loss, a.value_loss, a.policy_grad_norm, a.explained_variance), (b.policy.loss, b.value_loss, b.policy_grad_norm, b.explained_variance));
                    assert_eq!(normal.learner.models.primary().to_cpu().params(), graphs.learner.models.primary().to_cpu().params());
                    assert_eq!(normal.learner.policy_optimizer().state(), graphs.learner.policy_optimizer().state());
                    let (ra, ga) = normal.spare.as_ref().unwrap();
                    let (rb, gb) = graphs.spare.as_ref().unwrap();
                    assert_eq!(ra.values, rb.values);
                    assert_eq!(ra.rewards, rb.rewards);
                    assert_eq!(ra.returns, rb.returns);
                    assert_eq!(ra.advantages, rb.advantages);
                    assert_eq!(ga.obs.to_vec(), gb.obs.to_vec());
                    assert_eq!(ga.actions.to_vec(), gb.actions.to_vec());
                    assert_eq!(ga.logp.to_vec(), gb.logp.to_vec());
                    assert_eq!(b.policy_grad_norm, b.value_grad_norm);
                    assert_eq!(b.policy_minibatches_run, b.value_minibatches_run);
                }
                assert!(!graphs.collector.graphs.is_empty(), "CUDA graphs were not exercised");
                assert!(graphs.collector.value.is_none());
                if overlap && fresh_gae { assert!(graphs.ready.as_ref().unwrap().0.gae_pending); }
            }
        }
    }
}

#[test]
fn shared_configuration_rejects_incompatible_modes() {
    let Some(gpu) = gpu() else { return };
    let invalid = [
        PpoConfig { continue_critic_after_kl: true, ..config() },
        PpoConfig { value_hidden: vec![4], ..config() },
        PpoConfig { value_lr: 2e-3, ..config() },
        PpoConfig { shared_value_coef: f32::NAN, ..config() },
        PpoConfig { shared_value_coef: -1.0, ..config() },
    ];
    for cfg in invalid {
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| Trainer::new(BootstrapEnv { ticks: [0; 6] }, cfg, &gpu))).is_err());
    }
}

#[test]
fn shared_collection_records_joint_values_and_historical_bootstraps_once() {
    let Some(gpu) = gpu() else { return };
    for normalize_obs in [false, true] {
        for pipeline in [false, true] {
            for cuda_graphs in [false, true] {
                let cfg = PpoConfig {
                    steps_per_iter: 5, policy_hidden: vec![], value_hidden: vec![],
                    normalize_obs, normalize_advantages: true, pipeline, cuda_graphs, ..config()
                };
                let mut trainer = Trainer::new(BootstrapEnv { ticks: [0; 6] }, cfg, &gpu);
                let (policy, mut value) = trainer.learner.networks_to_cpu();
                value.params_mut().copy_from_slice(&[2.0, 1.0]);
                trainer.learner.load_network_params(&policy, &value).unwrap();
                trainer.collector.sync_from(&trainer.learner);
                let mut rollout = Rollout::new(5, 6);
                let mut data = RolloutGpu::new(&gpu, 5, 6, 1);
                trainer.collector.collect(&mut rollout, &mut data);
                assert!(trainer.collector.value.is_none());
                let mut reference = Rollout::new(5, 6);
                reference.dones.copy_from_slice(&rollout.dones);
                for ((v, reward), (row, obs)) in reference.values.iter_mut().zip(&mut reference.rewards).zip(data.obs.to_vec().into_iter().enumerate()) {
                    *v = 2.0f32.mul_add(obs, 1.0);
                    *reward = 1.0 + (row % 6) as f32 * 0.25;
                }
                for (&row, &obs) in rollout.bootstrap_rows.iter().zip(&rollout.bootstrap_obs) {
                    reference.rewards[row] = trainer.cfg.gamma.mul_add(2.0f32.mul_add(obs, 1.0), reference.rewards[row]);
                }
                let last: Vec<f32> = rollout.bootstrap_obs[rollout.bootstrap_rows.len()..].iter().map(|&obs| 2.0f32.mul_add(obs, 1.0)).collect();
                reference.compute_gae(&last, trainer.cfg.gamma, trainer.cfg.gae_lambda);
                reference.normalize_advantages();
                assert_eq!(rollout.values, reference.values);
                assert_eq!(rollout.rewards, reference.rewards);
                assert_eq!(rollout.returns, reference.returns);
                assert_eq!(rollout.advantages, reference.advantages);
                assert!(!rollout.gae_pending);
                for row in (0..30).filter(|row| row % 6 == 1 || row % 6 == 4) {
                    assert_eq!(rollout.rewards[row], 1.0 + (row % 6) as f32 * 0.25, "true termination bootstrapped");
                }
                // A later snapshot must neither reinterpret observations nor add a second bootstrap.
                value.params_mut().copy_from_slice(&[4.0, -2.0]);
                trainer.learner.load_network_params(&policy, &value).unwrap();
                trainer.collector.sync_from(&trainer.learner);
                let c = &mut trainer.collector;
                c.gae.prepare_model(&mut c.policy.mlp, Some(2), false, 3, &mut rollout, &mut data, c.gamma, c.gae_lambda, true);
                assert_eq!(rollout.values, reference.values);
                assert_eq!(rollout.rewards, reference.rewards);
                assert_eq!(rollout.returns, reference.returns);
            }
        }
    }
}

#[test]
fn shared_epoch_kl_stops_both_heads_and_adapts_the_common_rate_once() {
    let Some(gpu) = gpu() else { return };
    let cfg = PpoConfig {
        steps_per_iter: 3, minibatch_size: 7, epochs: 3, target_kl: Some(0.01),
        adaptive_policy_lr: Some(AdaptiveLr { min: 1e-4, max: 3e-3 }), ..config()
    };
    let mut trainer = Trainer::new(BootstrapEnv { ticks: [0; 6] }, cfg, &gpu);
    let mut r = Rollout::new(3, 6);
    r.advantages.fill(-1.0);
    r.returns.fill(1.0);
    let mut data = RolloutGpu::new(&gpu, 3, 6, 1);
    data.logp.upload(&[-4.0; 18]);
    let mut stats = IterStats::default();
    trainer.learner.update(&mut r, &mut data, &mut stats);
    assert!(stats.kl_stopped);
    assert_eq!((stats.policy_epochs_run, stats.value_epochs_run), (1, 1));
    assert_eq!((stats.policy_minibatches_run, stats.value_minibatches_run), (3, 3));
    assert_eq!(trainer.learner.policy_optimizer().steps(), 3);
    assert_eq!(trainer.learner.policy_lr(), 1e-3 / 1.5);
    assert_eq!(stats.policy_lr, trainer.learner.policy_lr());
    assert!(trainer.learner.value_optimizer().is_none());
}
