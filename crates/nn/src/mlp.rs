//! Multi-layer perceptron with a hand-written backward pass.
//!
//! All parameters live in one flat buffer (per layer: W row-major (out × in), then b (out)), so the
//! optimizer, gradient clipping and checkpoints each work on a single slice.

use crate::gemm::{gemm_nt, row_sums, transpose};
use rayon::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Activation {
    Identity,
    Relu,
    LeakyRelu(f32),
    Tanh,
}

impl Activation {
    fn apply(self, x: &mut [f32]) {
        match self {
            Activation::Identity => {}
            Activation::Relu => x.par_iter_mut().for_each(|v| *v = v.max(0.0)),
            Activation::LeakyRelu(s) => x.par_iter_mut().for_each(|v| {
                if *v < 0.0 {
                    *v *= s
                }
            }),
            Activation::Tanh => x.par_iter_mut().for_each(|v| *v = v.tanh()),
        }
    }

    /// grad *= f'(z), computed from the activation's output y = f(z)
    /// (valid because ReLU/LeakyReLU keep the sign of z for slope > 0, and tanh' = 1 - y²)
    fn backprop(self, y: &[f32], grad: &mut [f32]) {
        match self {
            Activation::Identity => {}
            Activation::Relu => grad.par_iter_mut().zip(y).for_each(|(g, &y)| {
                if y <= 0.0 {
                    *g = 0.0
                }
            }),
            Activation::LeakyRelu(s) => grad.par_iter_mut().zip(y).for_each(|(g, &y)| {
                if y < 0.0 {
                    *g *= s
                }
            }),
            Activation::Tanh => grad.par_iter_mut().zip(y).for_each(|(g, &y)| *g *= (1.0 - y) * (1.0 + y)),
        }
    }

    pub(crate) fn to_code(self) -> (u8, f32) {
        match self {
            Activation::Identity => (0, 0.0),
            Activation::Relu => (1, 0.0),
            Activation::LeakyRelu(s) => (2, s),
            Activation::Tanh => (3, 0.0),
        }
    }

    pub(crate) fn from_code(code: u8, param: f32) -> Option<Self> {
        Some(match code {
            0 => Activation::Identity,
            1 => Activation::Relu,
            2 => Activation::LeakyRelu(param),
            3 => Activation::Tanh,
            _ => return None,
        })
    }
}

#[derive(Clone, Debug)]
pub struct Mlp {
    dims: Vec<usize>,
    pub hidden_act: Activation,
    pub output_act: Activation,
    params: Vec<f32>,
    /// Offset of each layer's W in `params` (its b follows W)
    offsets: Vec<usize>,
}

/// Buffers reused between calls, so steady-state forward/backward passes don't allocate
#[derive(Default)]
pub struct Workspace {
    batch: usize,
    /// acts[0] is the input, acts[l + 1] the output of layer l
    acts: Vec<Vec<f32>>,
    delta: Vec<f32>,
    delta_prev: Vec<f32>,
    delta_t: Vec<f32>,
    act_t: Vec<f32>,
    w_t: Vec<f32>,
}

fn resize(buf: &mut Vec<f32>, len: usize) {
    buf.resize(len, 0.0);
}

impl Mlp {
    /// dims = [input, hidden..., output]. Parameters start at zero, see `crate::init`.
    pub fn new(dims: &[usize], hidden_act: Activation, output_act: Activation) -> Self {
        assert!(dims.len() >= 2 && dims.iter().all(|&d| d > 0), "invalid dims {dims:?}");
        let mut offsets = Vec::with_capacity(dims.len() - 1);
        let mut total = 0;
        for l in 0..dims.len() - 1 {
            offsets.push(total);
            total += dims[l + 1] * dims[l] + dims[l + 1];
        }
        Self { dims: dims.to_vec(), hidden_act, output_act, params: vec![0.0; total], offsets }
    }

    pub fn dims(&self) -> &[usize] {
        &self.dims
    }
    pub fn num_layers(&self) -> usize {
        self.dims.len() - 1
    }
    pub fn in_dim(&self) -> usize {
        self.dims[0]
    }
    pub fn out_dim(&self) -> usize {
        *self.dims.last().unwrap()
    }
    pub fn num_params(&self) -> usize {
        self.params.len()
    }
    pub fn params(&self) -> &[f32] {
        &self.params
    }
    pub fn params_mut(&mut self) -> &mut [f32] {
        &mut self.params
    }

    /// One network running `first`, then `second` on its output: the layers of both in order, with
    /// the same parameters. `first`'s output activation must be the shared hidden activation.
    pub fn stack(first: &Mlp, second: &Mlp) -> Mlp {
        assert_eq!(first.out_dim(), second.in_dim(), "stacked networks must connect");
        assert_eq!(first.output_act, first.hidden_act, "the first network's output must use the hidden activation");
        assert!(second.num_layers() == 1 || second.hidden_act == first.hidden_act, "stacked networks must share the hidden activation");
        let mut dims = first.dims.clone();
        dims.extend_from_slice(&second.dims[1..]);
        let mut out = Mlp::new(&dims, first.hidden_act, second.output_act);
        out.params[..first.params.len()].copy_from_slice(&first.params);
        out.params[first.params.len()..].copy_from_slice(&second.params);
        out
    }

    /// The inverse of `stack`: the first `layers` layers (their output with the hidden activation),
    /// and the rest
    pub fn split(&self, layers: usize) -> (Mlp, Mlp) {
        assert!(layers > 0 && layers < self.num_layers(), "split must leave layers on both sides");
        let mut first = Mlp::new(&self.dims[..=layers], self.hidden_act, self.hidden_act);
        let mut second = Mlp::new(&self.dims[layers..], self.hidden_act, self.output_act);
        let cut = first.params.len();
        first.params.copy_from_slice(&self.params[..cut]);
        second.params.copy_from_slice(&self.params[cut..]);
        (first, second)
    }

    /// Range of layer l's W, then of its b, within the flat parameter buffer
    pub fn layer_ranges(&self, l: usize) -> (std::ops::Range<usize>, std::ops::Range<usize>) {
        let (i, o) = (self.dims[l], self.dims[l + 1]);
        let w0 = self.offsets[l];
        (w0..w0 + o * i, w0 + o * i..w0 + o * i + o)
    }

    fn act(&self, l: usize) -> Activation {
        if l + 1 == self.num_layers() { self.output_act } else { self.hidden_act }
    }

    /// Runs `batch` rows of `input` (batch × in_dim) and returns the output (batch × out_dim).
    /// The intermediate activations stay in `ws` for `backward`.
    pub fn forward<'a>(&self, input: &[f32], batch: usize, ws: &'a mut Workspace) -> &'a [f32] {
        assert_eq!(input.len(), batch * self.in_dim(), "input shape");
        let n = self.num_layers();
        ws.batch = batch;
        ws.acts.resize_with(n + 1, Vec::new);
        ws.acts[0].clear();
        ws.acts[0].extend_from_slice(input);
        for l in 0..n {
            let (i, o) = (self.dims[l], self.dims[l + 1]);
            let (wr, br) = self.layer_ranges(l);
            let (prev, rest) = ws.acts.split_at_mut(l + 1);
            let out = &mut rest[0];
            resize(out, batch * o);
            gemm_nt(&prev[l], &self.params[wr], out, batch, o, i, Some(&self.params[br]), false);
            self.act(l).apply(out);
        }
        &ws.acts[n]
    }

    /// Backpropagates `d_out` (batch × out_dim, dLoss/dOutput) through the last `forward`.
    /// Writes dLoss/dParams into `grads` (same layout as `params`), or adds to it if `accumulate`.
    /// Returns dLoss/dInput (batch × in_dim) when `want_input_grad` is set.
    pub fn backward<'a>(&self, ws: &'a mut Workspace, d_out: &[f32], grads: &mut [f32], accumulate: bool, want_input_grad: bool) -> Option<&'a [f32]> {
        let n = self.num_layers();
        let batch = ws.batch;
        assert_eq!(ws.acts.len(), n + 1, "backward called before forward");
        assert_eq!(d_out.len(), batch * self.out_dim(), "d_out shape");
        assert_eq!(grads.len(), self.params.len(), "grads shape");

        ws.delta.clear();
        ws.delta.extend_from_slice(d_out);
        for l in (0..n).rev() {
            let (i, o) = (self.dims[l], self.dims[l + 1]);
            let (wr, br) = self.layer_ranges(l);

            // d now becomes dLoss/dZ (pre-activation)
            self.act(l).backprop(&ws.acts[l + 1], &mut ws.delta);

            // dW (o × i) = dZᵀ (o × batch) · X (batch × i) = dZᵀ · (Xᵀ)ᵀ
            resize(&mut ws.delta_t, o * batch);
            transpose(&ws.delta, &mut ws.delta_t, batch, o);
            resize(&mut ws.act_t, i * batch);
            transpose(&ws.acts[l], &mut ws.act_t, batch, i);
            gemm_nt(&ws.delta_t, &ws.act_t, &mut grads[wr.clone()], o, i, batch, None, accumulate);
            // db (o) = column sums of dZ = row sums of dZᵀ
            row_sums(&ws.delta_t, o, batch, &mut grads[br], accumulate);

            if l > 0 || want_input_grad {
                // dX (batch × i) = dZ (batch × o) · W (o × i) = dZ · (Wᵀ)ᵀ
                resize(&mut ws.w_t, i * o);
                transpose(&self.params[wr], &mut ws.w_t, o, i);
                resize(&mut ws.delta_prev, batch * i);
                gemm_nt(&ws.delta, &ws.w_t, &mut ws.delta_prev, batch, i, o, None, false);
                std::mem::swap(&mut ws.delta, &mut ws.delta_prev);
            }
        }
        want_input_grad.then_some(&ws.delta[..])
    }
}
