//! CUDA backend: our own kernels (kernels/nn.cu) and driver API bindings. All math is f32 with the
//! same double-word accumulation as the CPU backend, which it is tested against.

pub mod driver;
pub mod mlp;
pub mod ops;

pub use driver::{CudaError, DevPtr, DeviceBuffer, Gpu, GraphExec, HostBuffer, set_fine_grained_submission, set_latency_work_active, use_high_priority_streams};
pub use mlp::GpuMlp;
pub use ops::{GpuAdam, Layout, Scratch};
