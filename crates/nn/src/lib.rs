//! Neural network core: precise f32 GEMM, MLP with backprop, Adam, init and checkpoints.

pub mod adam;
pub mod gemm;
pub mod init;
pub mod io;
pub mod mlp;

pub use adam::{Adam, clip_grad_norm, grad_norm};
pub use mlp::{Activation, Mlp, Workspace};
