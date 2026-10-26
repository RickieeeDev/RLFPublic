//! PPO training: rollouts on a `VecEnv`, GAE, the clipped surrogate objective, separate policy and
//! value networks on the GPU, normalization, and checkpoints. All math is f32.
//!
//! The `gpu` feature (default) contains the trainer; without it, the CPU-only parts (checkpoint
//! loading, distributions, normalization, rollout math) build without the CUDA toolkit.

pub mod buffer;
pub mod cartpole;
pub mod checkpoint;
pub mod dist;
pub mod loss;
#[cfg(feature = "gpu")]
pub mod net;
pub mod normalize;
#[cfg(feature = "gpu")]
pub mod trainer;
pub mod vec_env;

#[cfg(feature = "gpu")]
pub use trainer::{AdaptiveLr, IterStats, PpoConfig, Trainer};
pub use vec_env::VecEnv;
