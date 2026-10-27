//! Checkpoint layout, atomic restore, shared optimizer state, frozen inference exports and legacy
//! separate-network compatibility.

#![cfg(feature = "gpu")]

use rlf_cuda::{DeviceBuffer, Gpu};
use rlf_ppo::cartpole::CartPole;
use rlf_ppo::checkpoint::{load_policy, read_state, snapshot_dir};
use rlf_nn::{Activation, Mlp, Workspace, io};
use rlf_ppo::{AdaptiveLr, PpoConfig, Trainer};
use std::path::{Path, PathBuf};

fn gpu() -> Option<std::sync::Arc<Gpu>> {
    Gpu::new(0).map_err(|e| println!("skipping: no CUDA GPU ({e})")).ok()
}

fn cfg(seed: u64, normalize_obs: bool) -> PpoConfig {
    PpoConfig { steps_per_iter: 32, minibatch_size: 256, policy_hidden: vec![32], value_hidden: vec![32], normalize_obs, seed, ..PpoConfig::default() }
}

fn shared_cfg(seed: u64) -> PpoConfig {
    PpoConfig {
        shared_network: true,
        epochs: 1,
        target_kl: Some(1.0),
        overlap: false,
        pipeline: false,
        cuda_graphs: false,
        ..cfg(seed, true)
    }
}

type AdamSnapshot = (Vec<u32>, Vec<u32>, u64);

#[derive(Debug, PartialEq)]
struct TrainerSnapshot {
    policy: Vec<u8>,
    value: Vec<u8>,
    primary_adam: AdamSnapshot,
    value_adam: Option<AdamSnapshot>,
    policy_lr: u32,
    value_lr: Option<u32>,
    iteration: u64,
    total_steps: u64,
    obs_stats: Option<Vec<u8>>,
    reward_stats: Option<Vec<u8>>,
    rng: (Vec<u32>, [u64; 4], [u64; 4]),
}

fn capture(t: &Trainer<CartPole>) -> TrainerSnapshot {
    let adam = |state: (Vec<f32>, Vec<f32>, u64)| {
        let (m, v, steps) = state;
        (m.into_iter().map(f32::to_bits).collect(), v.into_iter().map(f32::to_bits).collect(), steps)
    };
    let (policy, value) = t.learner.networks_to_cpu();
    let rng = t.rng_state();
    TrainerSnapshot {
        policy: io::to_bytes(&policy),
        value: io::to_bytes(&value),
        primary_adam: adam(t.learner.policy_optimizer().state()),
        value_adam: t.learner.value_optimizer().map(|a| adam(a.state())),
        policy_lr: t.learner.policy_lr().to_bits(),
        value_lr: t.learner.value_optimizer().map(|a| a.lr.to_bits()),
        iteration: t.iteration,
        total_steps: t.total_steps,
        obs_stats: t.collector.obs_norm.as_ref().map(|n| n.stats.to_bytes()),
        reward_stats: t.collector.reward_scaler.as_ref().map(|r| r.stats.to_bytes()),
        rng: (rng.agent_words, rng.learner, rng.trainer),
    }
}

fn assert_rejected_unchanged(t: &mut Trainer<CartPole>, dir: &Path) -> String {
    let before = capture(t);
    let error = t.load(dir).expect_err("corrupt or incompatible checkpoint must not load");
    assert_eq!(error.kind(), std::io::ErrorKind::InvalidData, "{error}");
    assert_eq!(capture(t), before, "failed load partially changed the trainer: {error}");
    error.to_string()
}

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("rlf_ckpt_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    d
}

fn snapshot_count(dir: &Path) -> usize {
    std::fs::read_dir(dir.join("snapshots")).map_or(0, |d| d.count())
}

#[test]
fn snapshots_survive_an_interrupted_save_and_keep_two() {
    let Some(g) = gpu() else { return };
    let dir = tmp("snap");
    let mut t = Trainer::new(CartPole::new(16, 1), cfg(1, true), &g);
    for _ in 0..3 {
        t.iterate();
        t.save(&dir).unwrap();
    }
    assert_eq!(snapshot_count(&dir), 2, "only the newest 2 snapshots are kept");
    assert_eq!(read_state(&dir).unwrap().iteration, 3);

    // A save that died after creating its folder but before switching `latest`
    let broken = dir.join("snapshots").join("9999999999-ffffffffffffffff");
    std::fs::create_dir_all(&broken).unwrap();
    std::fs::write(broken.join("policy.mlp"), b"half written").unwrap();
    let mut u = Trainer::new(CartPole::new(16, 2), cfg(2, true), &g);
    u.load(&dir).unwrap();
    assert_eq!(u.iteration, 3, "load must use the snapshot `latest` points to");
    assert_eq!(load_policy(&dir).unwrap().iteration, 3);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn old_flat_checkpoints_still_load() {
    let Some(g) = gpu() else { return };
    let dir = tmp("flat_src");
    let mut t = Trainer::new(CartPole::new(16, 1), cfg(1, true), &g);
    t.iterate();
    t.iterate();
    t.save(&dir).unwrap();
    // Recreate the old layout: the files directly in the folder, no `latest`, no rng.bin
    let flat = tmp("flat");
    std::fs::create_dir_all(&flat).unwrap();
    for f in ["policy.mlp", "value.mlp", "policy.adam", "value.adam", "state.bin"] {
        std::fs::copy(snapshot_dir(&dir).unwrap().join(f), flat.join(f)).unwrap();
    }
    let state_file = flat.join("state.bin");
    let mut state = std::fs::read(&state_file).unwrap();
    state.truncate(state.len() - 8); // Legacy checkpoints also predate the optional LR extension.
    std::fs::write(&state_file, state).unwrap();
    assert_eq!(snapshot_dir(&flat).unwrap(), flat);
    let mut u = Trainer::new(CartPole::new(16, 2), cfg(2, true), &g);
    let notes = u.load(&flat).unwrap();
    assert_eq!(u.iteration, 2);
    assert!(notes.iter().any(|n| n.contains("random")), "missing rng.bin should be noted: {notes:?}");
    assert_eq!(load_policy(&flat).unwrap().iteration, 2);
    let (pa, pb) = (t.learner.policy_to_cpu(), u.learner.policy_to_cpu());
    assert!(pa.params().iter().zip(pb.params()).all(|(a, b)| a.to_bits() == b.to_bits()));
    std::fs::remove_dir_all(&dir).ok();
    std::fs::remove_dir_all(&flat).ok();
}

#[test]
fn normalization_mismatch_is_an_error() {
    let Some(g) = gpu() else { return };
    for (saved, loading) in [(true, false), (false, true)] {
        let dir = tmp(&format!("norm_{saved}"));
        let mut t = Trainer::new(CartPole::new(16, 1), cfg(1, saved), &g);
        t.iterate();
        t.save(&dir).unwrap();
        let mut u = Trainer::new(CartPole::new(16, 2), cfg(2, loading), &g);
        let err = u.load(&dir).expect_err("mismatched normalize_obs must not load");
        assert!(err.to_string().contains(&format!("normalize_obs = {saved}")), "unhelpful error: {err}");
        std::fs::remove_dir_all(&dir).ok();
    }
}

#[test]
fn activation_mismatch_is_an_error() {
    let Some(g) = gpu() else { return };
    for shared_network in [false, true] {
        let dir = tmp(&format!("act_{shared_network}"));
        let mut t = Trainer::new(CartPole::new(16, 1), PpoConfig { shared_network, ..cfg(1, true) }, &g);
        t.iterate();
        t.save(&dir).unwrap();
        let mut u = Trainer::new(CartPole::new(16, 2), PpoConfig { shared_network, activation: rlf_nn::Activation::Tanh, ..cfg(2, true) }, &g);
        let err = u.load(&dir).expect_err("a different activation must not load");
        assert!(err.to_string().contains("activation"), "unhelpful error: {err}");
        std::fs::remove_dir_all(&dir).ok();
    }
}

#[test]
fn random_streams_resume_where_they_left_off() {
    let Some(g) = gpu() else { return };
    let dir = tmp("rng");
    let mut t = Trainer::new(CartPole::new(16, 5), cfg(5, true), &g);
    for _ in 0..3 {
        t.iterate();
    }
    t.save(&dir).unwrap();
    let want = t.rng_state();
    let mut u = Trainer::new(CartPole::new(16, 6), cfg(99, true), &g);
    assert!(u.load(&dir).unwrap().is_empty(), "a matching checkpoint loads without notes");
    let got = u.rng_state();
    assert_eq!(got.agent_words, want.agent_words);
    assert_eq!(got.learner, want.learner);
    assert_eq!(got.trainer, want.trainer);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn shared_snapshot_roundtrips_parameters_moments_accepted_clock_adaptive_lr_and_rng() {
    let Some(g) = gpu() else { return };
    let dir = tmp("shared_roundtrip");
    let config = PpoConfig { adaptive_policy_lr: Some(AdaptiveLr { min: 1e-5, max: 1e-2 }), ..shared_cfg(7) };
    let mut t = Trainer::new(CartPole::new(16, 7), config.clone(), &g);
    t.iterate();
    t.iterate();
    assert!(t.learner.is_shared());
    assert!(t.learner.value_optimizer().is_none());
    let (physical_params, critic_params) = t.learner.optimizer_layout();
    assert!(critic_params.is_none());
    let (policy, value) = t.learner.networks_to_cpu();
    let trunk_len = policy.layer_ranges(policy.num_layers() - 1).0.start;
    assert_eq!(physical_params, policy.num_params() + value.num_params() - trunk_len);
    assert!(t.learner.policy_optimizer().steps() > 0);

    // A rejected optimizer call must not leak into the clock written to shared.adam.
    let before_reject = capture(&t);
    let mut rejected_params = DeviceBuffer::zeros(&g, physical_params);
    let nonfinite = DeviceBuffer::from_slice(&g, &vec![f32::NAN; physical_params]);
    t.learner.policy_optimizer_mut().step(&g, &mut rejected_params, &nonfinite);
    assert_eq!(capture(&t), before_reject);
    t.learner.set_policy_lr(0.000125);
    let want = capture(&t);
    t.save(&dir).unwrap();
    let snap = snapshot_dir(&dir).unwrap();
    assert!(snap.join("shared.adam").is_file());
    assert!(!snap.join("policy.adam").exists());
    assert!(!snap.join("value.adam").exists());
    let encoded = std::fs::read(snap.join("shared.adam")).unwrap();
    assert_eq!(u64::from_le_bytes(encoded[16..24].try_into().unwrap()), physical_params as u64);

    let mut u = Trainer::new(CartPole::new(16, 9), PpoConfig { seed: 9, ..config }, &g);
    assert_ne!(capture(&u).policy, want.policy);
    assert!(u.load(&dir).unwrap().is_empty());
    assert_eq!(capture(&u), want);

    // Continuing the physical optimizer from the restored clock gives the same next update.
    let grads = DeviceBuffer::from_slice(&g, &vec![0.125; physical_params]);
    let mut left = DeviceBuffer::from_slice(&g, &vec![0.25; physical_params]);
    let mut right = DeviceBuffer::from_slice(&g, &vec![0.25; physical_params]);
    t.learner.policy_optimizer_mut().step(&g, &mut left, &grads);
    u.learner.policy_optimizer_mut().step(&g, &mut right, &grads);
    assert_eq!(left.to_vec(), right.to_vec());
    assert_eq!(capture(&u), capture(&t));
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn shared_resume_keeps_an_explicit_fixed_common_lr_override() {
    let Some(g) = gpu() else { return };
    let dir = tmp("shared_fixed_lr");
    let t = Trainer::new(CartPole::new(16, 10), shared_cfg(10), &g);
    t.save(&dir).unwrap();
    let overridden = 0.000075;
    let config = PpoConfig { policy_lr: overridden, value_lr: overridden, ..shared_cfg(11) };
    let mut u = Trainer::new(CartPole::new(16, 11), config, &g);
    u.load(&dir).unwrap();
    assert_eq!(u.learner.policy_lr().to_bits(), overridden.to_bits());
    assert_eq!(u.learner.value_optimizer().map(|a| a.lr), None);
    assert_ne!(u.learner.policy_lr().to_bits(), read_state(&dir).unwrap().policy_lr.unwrap().to_bits());
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn shared_exports_are_frozen_conventional_policy_and_value_models() {
    let Some(g) = gpu() else { return };
    let dir = tmp("shared_exports");
    let mut t = Trainer::new(CartPole::new(16, 12), shared_cfg(12), &g);
    t.iterate();
    let (policy, value) = t.learner.networks_to_cpu();
    let trunk_len = policy.layer_ranges(policy.num_layers() - 1).0.start;
    assert_eq!(
        policy.params()[..trunk_len].iter().map(|p| p.to_bits()).collect::<Vec<_>>(),
        value.params()[..trunk_len].iter().map(|p| p.to_bits()).collect::<Vec<_>>(),
    );
    let observations = [0.2, -0.1, 0.3, -0.4, -0.5, 0.6, -0.7, 0.8, 0.0, 0.0, 0.0, 0.0];
    let mut normalized = [0.0; 12];
    t.collector.obs_norm.as_ref().unwrap().apply(&observations, &mut normalized);
    let expected_logits = policy.forward(&normalized, 3, &mut Workspace::default()).to_vec();
    let expected_values = value.forward(&normalized, 3, &mut Workspace::default()).to_vec();
    t.save(&dir).unwrap();
    t.iterate(); // The exported policy/value must remain at the saved, frozen parameter version.

    let loaded = load_policy(&dir).unwrap();
    assert_eq!(io::to_bytes(&loaded.mlp), io::to_bytes(&policy));
    let loaded_value = io::load(snapshot_dir(&dir).unwrap().join("value.mlp")).unwrap();
    assert_eq!(io::to_bytes(&loaded_value), io::to_bytes(&value));
    let mut loaded_normalized = [0.0; 12];
    loaded.obs_norm.as_ref().unwrap().apply(&observations, &mut loaded_normalized);
    assert_eq!(loaded_normalized, normalized);
    assert_eq!(loaded.mlp.forward(&loaded_normalized, 3, &mut Workspace::default()), expected_logits);
    assert_eq!(loaded_value.forward(&loaded_normalized, 3, &mut Workspace::default()), expected_values);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn checkpoint_modes_never_convert_implicitly_or_mutate_on_mismatch() {
    let Some(g) = gpu() else { return };
    for shared in [false, true] {
        let dir = tmp(&format!("mode_{shared}"));
        let t = Trainer::new(CartPole::new(16, 13), PpoConfig { shared_network: shared, ..shared_cfg(13) }, &g);
        t.save(&dir).unwrap();
        let mut u = Trainer::new(CartPole::new(16, 14), PpoConfig { shared_network: !shared, ..shared_cfg(14) }, &g);
        let error = assert_rejected_unchanged(&mut u, &dir);
        assert!(error.contains("shared") && error.contains("separate") && error.contains("shared_network"), "{error}");
        std::fs::remove_dir_all(&dir).ok();
    }
}

#[test]
fn mixed_and_incomplete_optimizer_layouts_are_rejected_before_mutation() {
    let Some(g) = gpu() else { return };
    let mut u = Trainer::new(CartPole::new(16, 15), shared_cfg(15), &g);
    let t = Trainer::new(CartPole::new(16, 16), shared_cfg(16), &g);
    for layout in 0u8..8 {
        if layout == 1 || layout == 6 {
            continue; // The only complete layouts: shared only, or policy and value only.
        }
        let dir = tmp(&format!("layout_{layout}"));
        t.save(&dir).unwrap();
        let snap = snapshot_dir(&dir).unwrap();
        let bytes = std::fs::read(snap.join("shared.adam")).unwrap();
        std::fs::remove_file(snap.join("shared.adam")).unwrap();
        for (bit, file) in [(1, "shared.adam"), (2, "policy.adam"), (4, "value.adam")] {
            if layout & bit != 0 {
                std::fs::write(snap.join(file), &bytes).unwrap();
            }
        }
        let error = assert_rejected_unchanged(&mut u, &dir);
        assert!(error.contains("layout"), "{error}");
        std::fs::remove_dir_all(&dir).ok();
    }
}

#[test]
fn corrupt_shared_models_and_state_never_partially_restore() {
    let Some(g) = gpu() else { return };
    let mut t = Trainer::new(CartPole::new(16, 17), shared_cfg(17), &g);
    t.iterate();
    t.iterate();
    let mut u = Trainer::new(CartPole::new(16, 18), shared_cfg(18), &g);
    u.iterate(); // Preserve a nontrivial destination, not merely zero moments/statistics.
    let cases = [
        "trunk", "shape", "activation", "adam_length", "adam_truncated", "adam_nan", "adam_negative_variance",
        "stats_flag", "stats_nan", "stats_negative_variance", "reward_dimension", "lr_nan", "lr_missing",
        "rng_truncated", "rng_overflow", "rng_zero", "rng_missing",
    ];
    for case in cases {
        let dir = tmp(&format!("corrupt_shared_{case}"));
        t.save(&dir).unwrap();
        let snap = snapshot_dir(&dir).unwrap();
        match case {
            "trunk" | "shape" | "activation" => {
                let file = snap.join("policy.mlp");
                let mut policy = io::load(&file).unwrap();
                match case {
                    "trunk" => policy.params_mut()[0] += 0.125,
                    "shape" => {
                        let wrong = Mlp::new(&[7, 25, 1], policy.hidden_act, policy.output_act);
                        assert_eq!(wrong.num_params(), policy.num_params(), "catch full shape mismatch, not just length");
                        policy = wrong;
                    }
                    "activation" => policy.hidden_act = Activation::Tanh,
                    _ => unreachable!(),
                }
                io::save(&policy, file).unwrap();
            }
            "adam_length" | "adam_truncated" | "adam_nan" | "adam_negative_variance" => {
                let file = snap.join("shared.adam");
                let mut bytes = std::fs::read(&file).unwrap();
                match case {
                    "adam_length" => bytes[16..24].copy_from_slice(&1u64.to_le_bytes()),
                    "adam_truncated" => { bytes.pop(); }
                    "adam_nan" => bytes[24..28].copy_from_slice(&f32::NAN.to_le_bytes()),
                    "adam_negative_variance" => {
                        let n = t.learner.optimizer_layout().0;
                        bytes[24 + n * 4..28 + n * 4].copy_from_slice(&(-1.0f32).to_le_bytes());
                    }
                    _ => unreachable!(),
                }
                std::fs::write(file, bytes).unwrap();
            }
            "stats_flag" | "stats_nan" | "stats_negative_variance" | "reward_dimension" | "lr_nan" | "lr_missing" => {
                let file = snap.join("state.bin");
                let mut bytes = std::fs::read(&file).unwrap();
                match case {
                    "stats_flag" => bytes[24] = 2,
                    "stats_nan" => bytes[37..41].copy_from_slice(&f32::NAN.to_le_bytes()),
                    "stats_negative_variance" => {
                        bytes[45..49].copy_from_slice(&(-1.0f32).to_le_bytes());
                        bytes[49..53].copy_from_slice(&0.0f32.to_le_bytes());
                    }
                    "reward_dimension" => bytes[110..114].copy_from_slice(&2u32.to_le_bytes()),
                    "lr_nan" => {
                        let end = bytes.len();
                        bytes[end - 4..].copy_from_slice(&f32::NAN.to_le_bytes());
                    }
                    "lr_missing" => bytes.truncate(bytes.len() - 8),
                    _ => unreachable!(),
                }
                std::fs::write(file, bytes).unwrap();
            }
            "rng_truncated" | "rng_overflow" | "rng_zero" => {
                let file = snap.join("rng.bin");
                let mut bytes = std::fs::read(&file).unwrap();
                match case {
                    "rng_truncated" => { bytes.pop(); }
                    "rng_overflow" => bytes[8..16].copy_from_slice(&u64::MAX.to_le_bytes()),
                    "rng_zero" => {
                        let end = bytes.len();
                        bytes[end - 64..end - 32].fill(0);
                    }
                    _ => unreachable!(),
                }
                std::fs::write(file, bytes).unwrap();
            }
            "rng_missing" => std::fs::remove_file(snap.join("rng.bin")).unwrap(),
            _ => unreachable!(),
        }
        assert_rejected_unchanged(&mut u, &dir);
        std::fs::remove_dir_all(&dir).ok();
    }
}

#[test]
fn corrupt_separate_value_optimizer_does_not_restore_policy_first() {
    let Some(g) = gpu() else { return };
    let dir = tmp("separate_atomic");
    let t = Trainer::new(CartPole::new(16, 19), cfg(19, true), &g);
    t.save(&dir).unwrap();
    let file = snapshot_dir(&dir).unwrap().join("value.adam");
    let mut bytes = std::fs::read(&file).unwrap();
    bytes.pop();
    std::fs::write(file, bytes).unwrap();
    let mut u = Trainer::new(CartPole::new(16, 20), cfg(20, true), &g);
    assert_rejected_unchanged(&mut u, &dir);
    std::fs::remove_dir_all(&dir).ok();
}
