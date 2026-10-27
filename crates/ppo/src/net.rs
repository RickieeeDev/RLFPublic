//! Networks on the GPU: `Net` (trainable, with its optimizer) and `Infer` (an inference-only copy,
//! used by the rollout collector while the trainable one is being updated).

use rlf_cuda::ops::{self, GpuAdam, Scratch};
use rlf_cuda::{DeviceBuffer, Gpu, GpuMlp, HostBuffer, InputGrad};
use rlf_nn::Mlp;
use std::sync::Arc;

pub struct Net {
    pub mlp: GpuMlp,
    shape: Mlp,
    grads: DeviceBuffer<f32>,
    pub adam: GpuAdam,
    scratch: Scratch,
    input: DeviceBuffer<f32>,
    d_out: DeviceBuffer<f32>,
    out: Vec<f32>,
    batch: usize,
}

impl Net {
    pub fn new(gpu: &Arc<Gpu>, mlp: Mlp, lr: f32) -> Self {
        let n = mlp.num_params();
        Self {
            mlp: GpuMlp::from_cpu(gpu, &mlp),
            grads: DeviceBuffer::zeros(gpu, n),
            adam: GpuAdam::new(gpu, n, lr),
            scratch: Scratch::new(gpu),
            input: DeviceBuffer::zeros(gpu, 0),
            d_out: DeviceBuffer::zeros(gpu, 0),
            out: Vec::new(),
            batch: 0,
            shape: mlp,
        }
    }

    pub fn out_dim(&self) -> usize {
        self.mlp.out_dim()
    }

    /// Runs `batch` rows of `x` and returns the outputs (batch × out_dim)
    pub fn forward(&mut self, x: &[f32], batch: usize) -> &[f32] {
        assert_eq!(x.len(), batch * self.mlp.in_dim());
        self.input.ensure(x.len());
        self.input.upload(x);
        let o = self.out_dim();
        self.out.resize(batch * o, 0.0);
        self.mlp.forward(&self.input, batch).download(&mut self.out);
        self.batch = batch;
        &self.out
    }

    /// Forward on rows already on the GPU; the output stays on the GPU
    pub fn forward_dev(&mut self, input: &DeviceBuffer<f32>, batch: usize) -> &DeviceBuffer<f32> {
        self.batch = batch;
        self.mlp.forward(input, batch)
    }

    /// `forward_dev` with the input at a device address (batch × in_dim values there)
    pub fn forward_ptr(&mut self, input: rlf_cuda::DevPtr, batch: usize) -> &DeviceBuffer<f32> {
        self.batch = batch;
        self.mlp.forward_from(input, batch)
    }

    /// Backpropagates `d_out` (dLoss/dOutput of the last `forward`), clips the gradient norm to
    /// `max_grad_norm` and applies one Adam step. Returns the gradient norm before clipping.
    pub fn train_step(&mut self, d_out: &[f32], max_grad_norm: f32) -> f32 {
        assert_eq!(d_out.len(), self.batch * self.out_dim(), "train_step must follow a forward of the same batch");
        self.d_out.ensure(d_out.len());
        self.d_out.upload(d_out);
        let d = std::mem::replace(&mut self.d_out, DeviceBuffer::zeros(self.mlp.gpu(), 0));
        let norm = self.train_step_dev(&d, max_grad_norm);
        self.d_out = d;
        norm
    }

    /// `train_step` with the output gradient already on the GPU. Returns the gradient norm (waits
    /// for the GPU); `train_step_to` is the non-waiting form.
    pub fn train_step_dev(&mut self, d_out: &DeviceBuffer<f32>, max_grad_norm: f32) -> f32 {
        let gpu = self.mlp.gpu().clone();
        let ctl = DeviceBuffer::<f32>::zeros(&gpu, ops::NORM_CTL);
        self.train_step_to(d_out, max_grad_norm, ctl.ptr());
        let mut out = [0.0f32; ops::NORM_CTL];
        ctl.download(&mut out);
        out[0]
    }

    /// Backward, clip and Adam step without waiting for the GPU: the gradient norm, clip factor
    /// and finite gate are written to `ctl` (ops::NORM_CTL floats) and used there by the update
    pub fn train_step_to(&mut self, d_out: &DeviceBuffer<f32>, max_grad_norm: f32, ctl: rlf_cuda::DevPtr) {
        self.train_step_input_to(d_out, max_grad_norm, ctl, None);
    }

    /// `train_step_to` that also produces dLoss/dInput (batch × in_dim, before this step changes the
    /// parameters) into `d_input` if given: the gradient for a network feeding this one
    pub fn train_step_input_to(&mut self, d_out: &DeviceBuffer<f32>, max_grad_norm: f32, ctl: rlf_cuda::DevPtr, d_input: Option<InputGrad>) {
        assert!(d_out.len() >= self.batch * self.out_dim());
        let gpu = self.mlp.gpu().clone();
        self.mlp.backward_ex(d_out, &mut self.grads, false, d_input);
        let n = self.grads.len();
        ops::norm_ctl(&gpu, &mut self.scratch, n, self.grads.ptr(), max_grad_norm, ctl);
        self.adam.step_ctl(&gpu, &mut self.mlp.params, &self.grads, ctl);
    }

    /// Copy of the current parameters as a CPU network
    pub fn to_cpu(&self) -> Mlp {
        let mut m = self.shape.clone();
        self.mlp.download_into(&mut m);
        m
    }

    pub fn load_params(&mut self, mlp: &Mlp) {
        self.mlp.upload_from(mlp);
    }
}

/// Inference-only copy of a network
pub struct Infer {
    pub mlp: GpuMlp,
    /// Pinned, so the per-step download is a DMA transfer
    out: HostBuffer<f32>,
    out_len: usize,
}

impl Infer {
    pub fn new(gpu: &Arc<Gpu>, mlp: &Mlp) -> Self {
        Self { mlp: GpuMlp::from_cpu(gpu, mlp), out: HostBuffer::new(None, 0), out_len: 0 }
    }

    /// Runs `batch` rows already on the GPU and returns the outputs (batch × out_dim)
    pub fn forward(&mut self, input: &DeviceBuffer<f32>, batch: usize) -> &[f32] {
        let len = batch * self.mlp.out_dim();
        if self.out.len() < len {
            self.out = HostBuffer::new(Some(self.mlp.gpu()), len);
        }
        self.mlp.forward(input, batch).download(&mut self.out[..len]);
        &self.out[..len]
    }

    /// Queues a forward pass and the download of its output, without waiting. Call `Gpu::sync`
    /// before reading the result with `output`.
    pub fn forward_async(&mut self, input: &DeviceBuffer<f32>, batch: usize) {
        let len = batch * self.mlp.out_dim();
        if self.out.len() < len || !self.out.is_pinned() {
            self.out = HostBuffer::new(Some(self.mlp.gpu()), len);
        }
        let out = self.mlp.forward(input, batch);
        if self.out.is_pinned() {
            // SAFETY: `out` is only read through `output`, which callers use after syncing
            unsafe { out.download_async(&mut self.out, len) };
        } else {
            // Pinning failed: fall back to a blocking download
            out.download(&mut self.out[..len]);
        }
        self.out_len = len;
    }

    /// The result of the last `forward_async` (valid after `Gpu::sync`)
    pub fn output(&self) -> &[f32] {
        &self.out[..self.out_len]
    }

    /// Takes the parameters of `src` (device-to-device, ordered on this thread's stream)
    pub fn copy_params_from(&mut self, src: &GpuMlp) {
        assert_eq!(self.mlp.dims(), src.dims());
        let n = src.num_params();
        self.mlp.params.copy_from(&src.params, n);
    }

    /// Takes the parameters of `src` as this network's parameters from `offset` on: the layers of
    /// one part of a stacked network (see `Mlp::stack`)
    pub fn copy_params_at(&mut self, src: &GpuMlp, offset: usize) {
        assert!(offset + src.num_params() <= self.mlp.num_params());
        src.params.copy_into(&mut self.mlp.params, offset, src.num_params());
    }
}
