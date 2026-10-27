//! `rlf_nn::Mlp` on the GPU: same parameter layout, same math, device-resident buffers.

use crate::driver::{DeviceBuffer, Gpu};
use crate::ops::{self, Layout, Scratch};
use rlf_nn::{Activation, Mlp};
use std::sync::Arc;

/// Where `backward_ex` puts dLoss/dInput (batch × in_dim)
#[derive(Clone, Copy, Debug)]
pub enum InputGrad {
    /// Written to this address
    Write(crate::DevPtr),
    /// out = scale · dInput + out, one fused multiply-add per value (bit-identical to writing it
    /// elsewhere and running `ops::axpy`)
    AddScaled(crate::DevPtr, f32),
}

pub struct GpuMlp {
    gpu: Arc<Gpu>,
    dims: Vec<usize>,
    pub hidden_act: Activation,
    pub output_act: Activation,
    /// Flat parameters, laid out like `Mlp::params` (per layer: W (out × in), then b)
    pub params: DeviceBuffer<f32>,
    ranges: Vec<(usize, usize)>,
    batch: usize,
    /// The last forward's input, read in place (it must stay unchanged until `backward`)
    input: crate::DevPtr,
    /// acts[l + 1] is the output of layer l (acts[0] is unused: the input is read in place)
    acts: Vec<DeviceBuffer<f32>>,
    delta: DeviceBuffer<f32>,
    delta_prev: DeviceBuffer<f32>,
    scratch: Scratch,
    /// With `skip_zero_inputs`: which 16-wide groups of input features held a nonzero value in the
    /// last forward's batch (the first layer skips the others, exactly)
    nonzero: Option<DeviceBuffer<u32>>,
}

impl GpuMlp {
    pub fn from_cpu(gpu: &Arc<Gpu>, mlp: &Mlp) -> Self {
        let ranges = (0..mlp.num_layers()).map(|l| (mlp.layer_ranges(l).0.start, mlp.layer_ranges(l).1.start)).collect();
        Self {
            gpu: gpu.clone(),
            dims: mlp.dims().to_vec(),
            hidden_act: mlp.hidden_act,
            output_act: mlp.output_act,
            params: DeviceBuffer::from_slice(gpu, mlp.params()),
            ranges,
            batch: 0,
            input: 0,
            acts: Vec::new(),
            delta: DeviceBuffer::zeros(gpu, 0),
            delta_prev: DeviceBuffer::zeros(gpu, 0),
            scratch: Scratch::new(gpu),
            nonzero: None,
        }
    }

    /// Skip the first layer's work on input features that are exactly zero in the whole batch (in
    /// the forward and weight-gradient GEMMs). Bit-identical results; worth it for raw observations
    /// with always-zero slots, not for hidden features. Needs in_dim <= 1024.
    pub fn skip_zero_inputs(&mut self) {
        if self.in_dim() <= 1024 {
            self.nonzero = Some(DeviceBuffer::zeros(&self.gpu, 2));
        }
    }

    /// Copies the GPU parameters back into a CPU network of the same shape
    pub fn download_into(&self, mlp: &mut Mlp) {
        assert_eq!(mlp.dims(), &self.dims[..]);
        self.params.download(mlp.params_mut());
    }

    pub fn upload_from(&mut self, mlp: &Mlp) {
        assert_eq!(mlp.dims(), &self.dims[..]);
        self.params.upload(mlp.params());
    }

    pub fn gpu(&self) -> &Arc<Gpu> {
        &self.gpu
    }
    pub fn dims(&self) -> &[usize] {
        &self.dims
    }
    pub fn num_params(&self) -> usize {
        self.params.len()
    }
    pub fn in_dim(&self) -> usize {
        self.dims[0]
    }
    pub fn out_dim(&self) -> usize {
        *self.dims.last().unwrap()
    }
    /// Device address of layer `l`'s input as of the last forward (l = 0: the network input; l:
    /// the output of layer l - 1), batch × dims[l] values
    pub fn act_ptr(&self, l: usize) -> crate::DevPtr {
        if l == 0 { self.input } else { self.acts[l].ptr() }
    }

    /// The output of the last forward (batch × out_dim; the buffer may be longer)
    pub fn output(&self) -> &DeviceBuffer<f32> {
        &self.acts[self.num_layers()]
    }

    fn num_layers(&self) -> usize {
        self.dims.len() - 1
    }
    fn act(&self, l: usize) -> Activation {
        if l + 1 == self.num_layers() { self.output_act } else { self.hidden_act }
    }

    /// Runs `batch` rows of `input` (device, batch × in_dim). Returns the output (batch × out_dim,
    /// the buffer may be longer). Activations stay on the GPU for `backward`.
    pub fn forward(&mut self, input: &DeviceBuffer<f32>, batch: usize) -> &DeviceBuffer<f32> {
        assert!(input.len() >= batch * self.in_dim(), "input shape");
        self.forward_from(input.ptr(), batch)
    }

    /// `forward` with the input at a device address, e.g. a slice of a larger buffer
    /// (`DeviceBuffer::at`). The address must hold batch × in_dim values, read in place: leave them
    /// unchanged until `backward`.
    pub fn forward_from(&mut self, input: crate::DevPtr, batch: usize) -> &DeviceBuffer<f32> {
        let n = self.num_layers();
        self.batch = batch;
        self.input = input;
        while self.acts.len() < n + 1 {
            self.acts.push(DeviceBuffer::zeros(&self.gpu, 0));
        }
        for l in 1..=n {
            self.acts[l].ensure(batch * self.dims[l]);
        }
        let nonzero_k = self.nonzero.as_mut().map(|mask| {
            ops::nonzero_col_groups(&self.gpu, batch, self.dims[0], input, mask);
            mask.ptr()
        });
        for l in 0..n {
            let (i, o) = (self.dims[l], self.dims[l + 1]);
            let (w, b) = self.ranges[l];
            let (x, y) = (self.act_ptr(l), self.acts[l + 1].ptr());
            let act = self.act(l);
            let ep = ops::Epilogue { nonzero_k: if l == 0 { nonzero_k } else { None }, ..Default::default() };
            ops::gemm_ex(&self.gpu, &mut self.scratch, Layout::Nt, batch, o, i, x, self.params.at(w), y, Some(self.params.at(b)), false, act, ep);
        }
        &self.acts[n]
    }

    /// Host-side convenience: uploads `input`, runs forward, downloads into `out`
    pub fn forward_host(&mut self, input: &[f32], batch: usize, out: &mut [f32]) {
        let mut x = DeviceBuffer::zeros(&self.gpu, input.len());
        x.upload(input);
        let out_dim = self.out_dim();
        let o = self.forward(&x, batch);
        o.download(&mut out[..batch * out_dim]);
    }

    /// Backpropagates `d_out` (device, batch × out_dim) through the last `forward`, writing (or
    /// adding, if `accumulate`) dLoss/dParams into `grads` (device, same layout as `params`)
    pub fn backward(&mut self, d_out: &DeviceBuffer<f32>, grads: &mut DeviceBuffer<f32>, accumulate: bool) {
        self.backward_ex(d_out, grads, accumulate, None);
    }

    /// `backward` that also produces dLoss/dInput (batch × in_dim) if `d_input` is given (for
    /// networks fed by another network's output)
    pub fn backward_ex(&mut self, d_out: &DeviceBuffer<f32>, grads: &mut DeviceBuffer<f32>, accumulate: bool, d_input: Option<InputGrad>) {
        let n = self.num_layers();
        let batch = self.batch;
        assert_eq!(self.acts.len(), n + 1, "backward called before forward");
        assert_eq!(grads.len(), self.params.len());
        let max_dim = *self.dims.iter().max().unwrap();
        self.delta.ensure(batch * max_dim);
        self.delta_prev.ensure(batch * max_dim);
        self.delta.copy_from(d_out, batch * self.out_dim());

        // The output layer's derivative and bias gradient run as their own passes; every hidden
        // layer's are fused into the dX GEMM of the layer above it
        let mut db_done = false;
        for l in (0..n).rev() {
            let (i, o) = (self.dims[l], self.dims[l + 1]);
            let (w, b) = self.ranges[l];
            if l + 1 == n {
                let act = self.act(l);
                ops::act_backward(&self.gpu, batch * o, act, self.acts[l + 1].ptr(), self.delta.ptr());
            }
            // dW (o × i) = dZᵀ · X, with dZ stored (batch × o) and X (batch × i). The columns of
            // always-zero input features are exactly zero: their blocks are skipped.
            let nonzero_n = if l == 0 { self.nonzero.as_ref().map(|mask| mask.ptr()) } else { None };
            let (ep, x) = (ops::Epilogue { nonzero_n, ..Default::default() }, self.act_ptr(l));
            ops::gemm_ex(&self.gpu, &mut self.scratch, Layout::Tn, o, i, batch, self.delta.ptr(), x, grads.at(w), None, accumulate, Activation::Identity, ep);
            if !db_done {
                ops::col_sums(&self.gpu, &mut self.scratch, batch, o, self.delta.ptr(), grads.at(b), accumulate);
            }
            db_done = false;
            if l > 0 {
                // dZ of layer l - 1 (batch × i) = (dZ · W) ⊙ f'(its output), plus its bias gradient
                let ep = ops::Epilogue { grad_of: Some((self.acts[l].ptr(), self.act(l - 1))), col_sums: Some((grads.at(self.ranges[l - 1].1), accumulate)), ..Default::default() };
                ops::gemm_ex(&self.gpu, &mut self.scratch, Layout::Nn, batch, i, o, self.delta.ptr(), self.params.at(w), self.delta_prev.ptr(), None, false, Activation::Identity, ep);
                std::mem::swap(&mut self.delta, &mut self.delta_prev);
                db_done = true;
            } else if let Some(d_in) = d_input {
                // dX (batch × i) = dZ · W: the input has no activation of this network's
                let (out, axpy) = match d_in {
                    InputGrad::Write(p) => (p, None),
                    InputGrad::AddScaled(p, scale) => (p, Some(scale)),
                };
                let ep = ops::Epilogue { axpy, ..Default::default() };
                ops::gemm_ex(&self.gpu, &mut self.scratch, Layout::Nn, batch, i, o, self.delta.ptr(), self.params.at(w), out, None, false, Activation::Identity, ep);
            }
        }
    }
}
