//! End-to-end: PPO must solve CartPole. Passes with a note when no CUDA GPU is available.

use rlf_cuda::Gpu;
use rlf_nn::Activation;
use rlf_ppo::cartpole::CartPole;
use rlf_ppo::{AdaptiveLr, PpoConfig, Trainer};

fn config(seed: u64) -> PpoConfig {
    PpoConfig {
        steps_per_iter: 128,
        epochs: 8,
        minibatch_size: 2048,
        ent_coef: 0.0,
        policy_lr: 1e-3,
        value_lr: 1e-3,
        policy_hidden: vec![64, 64],
        value_hidden: vec![64, 64],
        activation: Activation::Tanh,
        seed,
        ..PpoConfig::default()
    }
}

fn solve_cartpole(overlap: bool, pipeline: bool, shared_network: bool, fresh_gae: bool) {
    let gpu = match Gpu::new(0) {
        Ok(g) => g,
        Err(e) => return println!("skipping: no CUDA GPU ({e})"),
    };
    let mut t = Trainer::new(CartPole::new(64, 1), PpoConfig { overlap, pipeline, shared_network, fresh_gae, ..config(1) }, &gpu);
    let mut best = 0.0f32;
    for _ in 0..80 {
        let s = t.iterate();
        let len = s.mean_episode_length.unwrap_or(0.0);
        println!(
            "iter {:>3} steps {:>7} ep_len {:>6.1} entropy {:.3} kl {:.4} clip {:.3} vloss {:.4} ev {:.3} policy/value epochs {}/{}",
            s.iteration, s.total_steps, len, s.policy.entropy, s.policy.approx_kl, s.policy.clip_frac, s.value_loss, s.explained_variance, s.policy_epochs_run, s.value_epochs_run
        );
        best = best.max(len);
        if len >= 450.0 {
            break;
        }
    }
    assert!(best >= 450.0, "PPO (overlap {overlap}, pipeline {pipeline}, shared {shared_network}, fresh GAE {fresh_gae}) did not solve CartPole (best mean episode length {best})");
}

#[test]
fn ppo_solves_cartpole() {
    solve_cartpole(false, false, false, false);
}

/// Same, with collection overlapping training (the policy that collects is one update behind)
#[test]
fn ppo_solves_cartpole_with_overlap() {
    solve_cartpole(true, false, false, false);
}

/// Same, with overlap and the two-half collection pipeline
#[test]
fn ppo_solves_cartpole_with_overlap_and_pipeline() {
    solve_cartpole(true, true, false, false);
}

#[test]
fn shared_ppo_solves_cartpole() {
    solve_cartpole(false, false, true, false);
}

#[test]
fn shared_ppo_solves_cartpole_with_overlap_and_pipeline() {
    solve_cartpole(true, true, true, false);
}

#[test]
fn shared_ppo_solves_cartpole_with_fresh_gae() {
    solve_cartpole(true, true, true, true);
}

#[test]
fn checkpoint_roundtrip_restores_policy_exactly() {
    let gpu = match Gpu::new(0) {
        Ok(g) => g,
        Err(e) => return println!("skipping: no CUDA GPU ({e})"),
    };
    let mut a = Trainer::new(CartPole::new(16, 2), config(2), &gpu);
    for _ in 0..3 {
        a.iterate();
    }
    let dir = std::env::temp_dir().join(format!("rlf_ckpt_test_{}", std::process::id()));
    a.save(&dir).unwrap();

    let mut b = Trainer::new(CartPole::new(16, 3), config(99), &gpu);
    b.load(&dir).unwrap();
    assert_eq!(b.iteration, 3);
    assert_eq!(b.total_steps, a.total_steps);
    let obs: Vec<f32> = (0..16 * 4).map(|i| ((i * 37 % 11) as f32 - 5.0) * 0.03).collect();
    assert_eq!(a.act(&obs, true), b.act(&obs, true));
    let pa = a.learner.policy_to_cpu();
    let pb = b.learner.policy_to_cpu();
    assert!(pa.params().iter().zip(pb.params()).all(|(x, y)| x.to_bits() == y.to_bits()));
    std::fs::remove_dir_all(&dir).ok();
}

/// Replaying collection as CUDA graphs gives exactly the same training as normal launches
#[test]
fn cuda_graphs_do_not_change_results() {
    let gpu = match Gpu::new(0) {
        Ok(g) => g,
        Err(e) => return println!("skipping: no CUDA GPU ({e})"),
    };
    let run = |graphs: bool| {
        let mut t = Trainer::new(CartPole::new(64, 7), PpoConfig { cuda_graphs: graphs, overlap: true, pipeline: true, ..config(7) }, &gpu);
        let mut notes = Vec::new();
        for _ in 0..6 {
            notes.extend(t.iterate().notes);
        }
        let (policy, value) = t.learner.networks_to_cpu();
        (policy, value, notes)
    };
    let (pa, va, na) = run(true);
    let (pb, vb, _) = run(false);
    assert!(na.is_empty(), "graphs were disabled: {na:?}");
    let same = |a: &rlf_nn::Mlp, b: &rlf_nn::Mlp| a.params().iter().zip(b.params()).all(|(x, y)| x.to_bits() == y.to_bits());
    assert!(same(&pa, &pb), "policy differs with CUDA graphs");
    assert!(same(&va, &vb), "value net differs with CUDA graphs");
}

#[test]
fn adaptive_learning_rate_resumes_and_legacy_checkpoints_load() {
    let gpu = match Gpu::new(0) {
        Ok(g) => g,
        Err(e) => return println!("skipping: no CUDA GPU ({e})"),
    };
    let cfg = PpoConfig { adaptive_policy_lr: Some(AdaptiveLr { min: 1e-4, max: 3e-3 }), kl_check_minibatch: true, ..config(5) };
    let mut a = Trainer::new(CartPole::new(16, 5), cfg.clone(), &gpu);
    a.learner.set_policy_lr(1.75e-3);
    let dir = std::env::temp_dir().join(format!("rlf_lr_checkpoint_test_{}", std::process::id()));
    a.save(&dir).unwrap();
    let mut b = Trainer::new(CartPole::new(16, 5), cfg, &gpu);
    b.load(&dir).unwrap();
    assert_eq!(b.learner.policy_lr().to_bits(), a.learner.policy_lr().to_bits());
    let mut fixed = Trainer::new(CartPole::new(16, 5), config(5), &gpu);
    fixed.load(&dir).unwrap();
    assert_eq!(fixed.learner.policy_lr(), config(5).policy_lr);

    // A pre-schedule checkpoint ends immediately after the normalization statistics.
    let state = rlf_ppo::checkpoint::snapshot_dir(&dir).unwrap().join("state.bin");
    let mut bytes = std::fs::read(&state).unwrap();
    assert_eq!(&bytes[bytes.len() - 8..bytes.len() - 4], b"LR01");
    bytes.truncate(bytes.len() - 8);
    std::fs::write(&state, bytes).unwrap();
    b.learner.set_policy_lr(config(5).policy_lr);
    b.load(&dir).unwrap();
    assert_eq!(b.learner.policy_lr(), config(5).policy_lr);
    std::fs::remove_dir_all(&dir).unwrap();
}
