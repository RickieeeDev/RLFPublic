//! Checkpoints: snapshots and the `latest` pointer, compatibility with the old flat layout,
//! normalization mismatches, and random-stream state

use rlf_cuda::Gpu;
use rlf_ppo::cartpole::CartPole;
use rlf_ppo::checkpoint::{load_policy, read_state, snapshot_dir};
use rlf_ppo::{PpoConfig, Trainer};
use std::path::{Path, PathBuf};

fn gpu() -> Option<std::sync::Arc<Gpu>> {
    Gpu::new(0).map_err(|e| println!("skipping: no CUDA GPU ({e})")).ok()
}

fn cfg(seed: u64, normalize_obs: bool) -> PpoConfig {
    PpoConfig { steps_per_iter: 32, minibatch_size: 256, policy_hidden: vec![32], value_hidden: vec![32], normalize_obs, seed, ..PpoConfig::default() }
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
    assert_eq!(snapshot_dir(&flat).unwrap(), flat);
    let mut u = Trainer::new(CartPole::new(16, 2), cfg(2, true), &g);
    let notes = u.load(&flat).unwrap();
    assert_eq!(u.iteration, 2);
    assert!(notes.iter().any(|n| n.contains("random")), "missing rng.bin should be noted: {notes:?}");
    assert_eq!(load_policy(&flat).unwrap().iteration, 2);
    let (pa, pb) = (t.learner.policy.to_cpu(), u.learner.policy.to_cpu());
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
    for shared_hidden in [vec![], vec![16]] {
        let dir = tmp(&format!("act_{}", shared_hidden.len()));
        let mut t = Trainer::new(CartPole::new(16, 1), PpoConfig { shared_hidden: shared_hidden.clone(), ..cfg(1, true) }, &g);
        t.iterate();
        t.save(&dir).unwrap();
        let mut u = Trainer::new(CartPole::new(16, 2), PpoConfig { shared_hidden, activation: rlf_nn::Activation::Tanh, ..cfg(2, true) }, &g);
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
