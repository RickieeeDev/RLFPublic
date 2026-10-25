//! PPO training: rollouts on a `VecEnv`, GAE, the clipped surrogate objective, separate policy and
//! value networks on the GPU, normalization, and checkpoints. All math is f32.

pub mod buffer;
pub mod cartpole;
pub mod checkpoint;
pub mod dist;
pub mod loss;
pub mod net;
pub mod normalize;
pub mod trainer;
pub mod vec_env;

pub use trainer::{AdaptiveLr, IterStats, PpoConfig, Trainer};
pub use vec_env::VecEnv;
