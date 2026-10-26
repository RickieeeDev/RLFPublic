//! Shared layers (`shared_hidden`): PPO still learns, checkpoints restore them exactly and still
//! act through policy.mlp alone, and a checkpoint never loads into the other kind of network.
//! Passes with a note when no CUDA GPU is available.

use rlf_cuda::Gpu;
use rlf_nn::Activation;
use rlf_ppo::cartpole::CartPole;
use rlf_ppo::checkpoint::load_policy;
use rlf_ppo::{PpoConfig, Trainer};

fn gpu() -> Option<std::sync::Arc<Gpu>> {
    Gpu::new(0).map_err(|e| println!("skipping: no CUDA GPU ({e})")).ok()
}

fn config(seed: u64, shared: &[usize], heads: &[usize]) -> PpoConfig {
    PpoConfig {
        steps_per_iter: 128,
        epochs: 8,
        minibatch_size: 2048,
        ent_coef: 0.0,
        policy_lr: 1e-3,
        value_lr: 1e-3,
        shared_hidden: shared.to_vec(),
        policy_hidden: heads.to_vec(),
        value_hidden: heads.to_vec(),
        activation: Activation::Tanh,
        seed,
        ..PpoConfig::default()
    }
}

fn bits(m: &rlf_nn::Mlp) -> Vec<u32> {
    m.params().iter().map(|v| v.to_bits()).collect()
}

#[test]
fn ppo_with_shared_layers_solves_cartpole() {
    let Some(g) = gpu() else { return };
    let mut t = Trainer::new(CartPole::new(64, 1), config(1, &[64], &[64]), &g);
    assert_eq!(t.learner.policy_dims(), [4, 64, 64, 2]);
    assert_eq!(t.learner.value_dims(), [4, 64, 64, 1]);
    let mut best = 0.0f32;
    for _ in 0..80 {
        let s = t.iterate();
        let len = s.mean_episode_length.unwrap_or(0.0);
        println!("iter {:>3} ep_len {:>6.1} vloss {:.4} ev {:.3} shared grad {:.3}", s.iteration, len, s.value_loss, s.explained_variance, s.shared_grad_norm);
        assert!(s.shared_grad_norm > 0.0 || s.minibatches_run == 0, "the shared layers must get gradients");
        best = best.max(len);
        if len >= 450.0 {
            break;
        }
    }
    assert!(best >= 450.0, "PPO with shared layers did not solve CartPole (best mean episode length {best})");
}

#[test]
fn shared_checkpoints_roundtrip_and_reject_the_other_layout() {
    let Some(g) = gpu() else { return };
    let dir = std::env::temp_dir().join(format!("rlf_shared_ckpt_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut a = Trainer::new(CartPole::new(16, 2), config(2, &[32], &[16]), &g);
    for _ in 0..3 {
        a.iterate();
    }
    a.save(&dir).unwrap();

    // Same shapes, different seed: every trained number comes back
    let mut b = Trainer::new(CartPole::new(16, 3), config(99, &[32], &[16]), &g);
    b.load(&dir).unwrap();
    assert_eq!(bits(&b.learner.policy_cpu()), bits(&a.learner.policy_cpu()));
    assert_eq!(bits(&b.learner.value_cpu()), bits(&a.learner.value_cpu()));
    let obs: Vec<f32> = (0..16 * 4).map(|i| ((i * 37 % 11) as f32 - 5.0) * 0.03).collect();
    assert_eq!(a.act(&obs, true), b.act(&obs, true));
    b.iterate();

    // Acting needs only policy.mlp: the whole network, shared layers included
    let p = load_policy(&dir).unwrap();
    assert_eq!(p.mlp.dims(), [4, 32, 16, 2]);
    assert_eq!(bits(&p.mlp), bits(&a.learner.policy_cpu()));

    // Same whole shapes, but separate networks or another split: refused, not misread
    for (shared, heads) in [(vec![], vec![32, 16]), (vec![32, 16], vec![])] {
        let mut c = Trainer::new(CartPole::new(16, 4), config(5, &shared, &heads), &g);
        assert_eq!(c.learner.policy_dims(), [4, 32, 16, 2]);
        let err = c.load(&dir).err().expect("a different layout must not load").to_string();
        assert!(err.contains("shared"), "{err}");
    }
    let sep = std::env::temp_dir().join(format!("rlf_sep_ckpt_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&sep);
    Trainer::new(CartPole::new(16, 6), config(6, &[], &[32, 16]), &g).save(&sep).unwrap();
    let err = b.load(&sep).err().expect("separate networks must not load into shared layers").to_string();
    assert!(err.contains("separate"), "{err}");
    std::fs::remove_dir_all(&dir).ok();
    std::fs::remove_dir_all(&sep).ok();
}
