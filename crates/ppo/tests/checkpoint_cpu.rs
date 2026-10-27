//! Acting exports and state validation must work without the `gpu` feature or an optimizer reader.

use rlf_common::RunningStats;
use rlf_nn::{Activation, Mlp, Workspace, io};
use rlf_ppo::checkpoint::{load_policy, read_state, snapshot_dir};
use rlf_ppo::normalize::ObsNormalizer;
use std::path::{Path, PathBuf};

fn tmp(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rlf_ckpt_cpu_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

fn state_bytes(obs: Option<&RunningStats>, reward: Option<&RunningStats>, lr: Option<f32>) -> Vec<u8> {
    let mut bytes = b"RLFPPO01".to_vec();
    bytes.extend_from_slice(&42u64.to_le_bytes());
    bytes.extend_from_slice(&123456u64.to_le_bytes());
    for stats in [obs, reward] {
        match stats {
            Some(stats) => {
                bytes.push(1);
                bytes.extend_from_slice(&stats.to_bytes());
            }
            None => bytes.push(0),
        }
    }
    if let Some(lr) = lr {
        bytes.extend_from_slice(b"LR01");
        bytes.extend_from_slice(&lr.to_le_bytes());
    }
    bytes
}

fn policy() -> Mlp {
    let mut policy = Mlp::new(&[3, 5, 2], Activation::LeakyRelu(0.1), Activation::Identity);
    for (i, p) in policy.params_mut().iter_mut().enumerate() {
        *p = (i as f32 - 12.0) * 0.015625;
    }
    policy
}

fn write_fixture(dir: &Path, model: &Mlp, state: &[u8]) {
    std::fs::create_dir_all(dir).unwrap();
    io::save(model, dir.join("policy.mlp")).unwrap();
    std::fs::write(dir.join("state.bin"), state).unwrap();
}

#[test]
fn cpu_actor_reads_shared_snapshot_exports_without_optimizer_format_knowledge() {
    let dir = tmp("shared");
    let snap = dir.join("snapshots").join("shared-export");
    let policy = policy();
    let mut obs = RunningStats::new(3);
    obs.update(&[-1.0, 2.0, 0.5, 1.0, 4.0, -0.5], 2);
    let mut reward = RunningStats::new(1);
    reward.update(&[1.0, 3.0], 2);
    write_fixture(&snap, &policy, &state_bytes(Some(&obs), Some(&reward), Some(0.000125)));
    // These training-only files are deliberately opaque: acting must only need policy/state.
    std::fs::write(snap.join("shared.adam"), b"not an optimizer serialization").unwrap();
    std::fs::write(snap.join("rng.bin"), b"not a random-state serialization").unwrap();
    std::fs::write(dir.join("latest"), "shared-export").unwrap();

    let loaded = load_policy(&dir).unwrap();
    assert_eq!(snapshot_dir(&dir).unwrap(), snap);
    assert_eq!(io::to_bytes(&loaded.mlp), io::to_bytes(&policy));
    assert_eq!((loaded.iteration, loaded.total_steps), (42, 123456));
    assert_eq!(read_state(&dir).unwrap().policy_lr, Some(0.000125));
    let input = [0.5, 3.0, 0.0, -0.25, 2.5, 0.75];
    let mut normalized = [0.0; 6];
    let mut expected_normalized = [0.0; 6];
    loaded.obs_norm.as_ref().unwrap().apply(&input, &mut normalized);
    ObsNormalizer::from_stats(obs).apply(&input, &mut expected_normalized);
    assert_eq!(normalized, expected_normalized);
    let expected = policy.forward(&expected_normalized, 2, &mut Workspace::default()).to_vec();
    assert_eq!(loaded.mlp.forward(&normalized, 2, &mut Workspace::default()), expected);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn cpu_actor_reads_legacy_flat_separate_checkpoint_without_rng_or_lr() {
    let dir = tmp("legacy");
    let policy = policy();
    write_fixture(&dir, &policy, &state_bytes(None, None, None));
    std::fs::write(dir.join("policy.adam"), b"unused by inference").unwrap();
    std::fs::write(dir.join("value.adam"), b"unused by inference").unwrap();
    let loaded = load_policy(&dir).unwrap();
    assert_eq!(snapshot_dir(&dir).unwrap(), dir);
    assert!(loaded.obs_norm.is_none());
    assert_eq!(read_state(&dir).unwrap().policy_lr, None);
    assert_eq!(io::to_bytes(&loaded.mlp), io::to_bytes(&policy));
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn cpu_actor_rejects_corrupt_normalization_and_learning_rate_state() {
    let policy = policy();
    let mut obs = RunningStats::new(3);
    obs.update(&[1.0, 2.0, 3.0, 3.0, 4.0, 5.0], 2);
    let base = state_bytes(Some(&obs), None, Some(0.000125));
    let mut cases = Vec::new();

    let mut bytes = base.clone();
    bytes[24] = 2;
    cases.push(("flag", bytes));
    let mut bytes = base.clone();
    bytes[37..41].copy_from_slice(&f32::NAN.to_le_bytes());
    cases.push(("nan_mean", bytes));
    let mut bytes = base.clone();
    bytes[41..45].copy_from_slice(&f32::INFINITY.to_le_bytes());
    cases.push(("infinite_compensation", bytes));
    let mut bytes = base.clone();
    bytes[45..49].copy_from_slice(&(-1.0f32).to_le_bytes());
    bytes[49..53].copy_from_slice(&0.0f32.to_le_bytes());
    cases.push(("negative_variance", bytes));
    let mut bytes = base.clone();
    bytes[37..41].copy_from_slice(&f32::MAX.to_le_bytes());
    bytes[41..45].copy_from_slice(&f32::MAX.to_le_bytes());
    cases.push(("mean_overflow", bytes));
    let mut bytes = base.clone();
    let end = bytes.len();
    bytes[end - 4..].copy_from_slice(&f32::NAN.to_le_bytes());
    cases.push(("nan_lr", bytes));
    let mut bytes = base;
    bytes.pop();
    cases.push(("truncated_lr", bytes));
    cases.push(("empty_obs", state_bytes(Some(&RunningStats::new(0)), None, None)));
    cases.push(("wrong_obs_dimension", state_bytes(Some(&RunningStats::new(2)), None, None)));
    cases.push(("wrong_reward_dimension", state_bytes(None, Some(&RunningStats::new(2)), None)));

    for (case, state) in cases {
        let dir = tmp(case);
        write_fixture(&dir, &policy, &state);
        let error = load_policy(&dir).err().expect("corrupt normalization/LR state must not be accepted");
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidData, "{case}: {error}");
        std::fs::remove_dir_all(&dir).ok();
    }
}
