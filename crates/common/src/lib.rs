//! Shared utilities: deterministic RNG, compensated f32 summation and running statistics.
//! All floating point is f32.

pub mod fsum;
pub mod rng;
pub mod stats;

pub use fsum::{CompSum, two_sum};
pub use rng::Rng;
pub use stats::RunningStats;
