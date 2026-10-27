//! Launch wrappers for the kernels in kernels/nn.cu.

use crate::driver::{Arg, DevPtr, DeviceBuffer, Gpu};
use rlf_common::CompSum;
use rlf_nn::Activation;
use std::sync::Arc;

const BM: usize = 128;
/// Tile widths: narrow (64 columns, 256 threads) and wide (128 columns, 512 threads)
const BN_NARROW: usize = 64;
const BN_WIDE: usize = 128;
const THREADS: u32 = 256;
/// Shortest k range per block worth splitting into (k-split decisions)
const KC: usize = 128;
/// k step of the GEMM kernels' tiles (block k ranges are multiples of it)
const BK: usize = 16;
/// Shortest k for which a GEMM is split over k at all
const MIN_K_TO_SPLIT: usize = 4096;
/// Longest k range one GEMM block covers when the k-split path is taken. Measured on an RTX 5070 Ti
/// for 512- and 1024-wide weight gradients over 25-33k rows: 4096 beats 1024 by 3-7% (fewer
/// partial sums written and reduced); longer is slower again (too few blocks).
const MAX_K_PER_BLOCK: usize = 4096;
/// Rows per chunk of the column-sum reduction
const COL_CHUNK: usize = 256;

/// Operand layouts of `gemm`: C (m × n) = A' (m × k) · B' (k × n)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// A is (m × k), B is (n × k): C = A · Bᵀ (forward pass, X · Wᵀ)
    Nt,
    /// A is (m × k), B is (k × n): C = A · B (input gradient, dZ · W)
    Nn,
    /// A is (k × m), B is (k × n): C = Aᵀ · B (weight gradient, dZᵀ · X)
    Tn,
    /// A is (k × m), B is (n × k): C = Aᵀ · Bᵀ
    Tt,
}

fn act_code(a: Activation) -> (i32, f32) {
    match a {
        Activation::Identity => (0, 0.0),
        Activation::Relu => (1, 0.0),
        Activation::LeakyRelu(s) => (2, s),
        Activation::Tanh => (3, 0.0),
    }
}

fn grid_1d(gpu: &Gpu, n: usize) -> (u32, u32, u32) {
    let blocks = n.div_ceil(THREADS as usize).clamp(1, (gpu.sm_count as usize) * 32);
    (blocks as u32, 1, 1)
}

/// Reusable device memory for split-k partial sums and reductions
pub struct Scratch {
    hi: DeviceBuffer<f32>,
    lo: DeviceBuffer<f32>,
}

impl Scratch {
    pub fn new(gpu: &Arc<Gpu>) -> Self {
        Self { hi: DeviceBuffer::zeros(gpu, 0), lo: DeviceBuffer::zeros(gpu, 0) }
    }

    fn ensure(&mut self, len: usize) {
        self.hi.ensure(len);
        self.lo.ensure(len);
    }
}

/// Number of k-splits for an (m × n) output with inner length k, with `bn`-wide tiles
fn splits_for(gpu: &Gpu, m: usize, n: usize, k: usize, bn: usize) -> usize {
    let blocks = m.div_ceil(BM) * n.div_ceil(bn);
    let target = 8 * gpu.sm_count as usize;
    // With a short k, writing and reducing partial sums costs more than the extra blocks gain
    // (measured on 2048 x 1024 x 1024, i.e. inference: 1 split runs 1.6x faster than 3), unless
    // the GPU would otherwise sit mostly idle (thin output layers: 16-32 blocks)
    let nearly_idle = blocks < (gpu.sm_count as usize).div_ceil(2);
    if blocks >= target || k < 4 * KC || (k < MIN_K_TO_SPLIT && !nearly_idle) {
        return 1;
    }
    // Also bound each block's share of k, so no block runs long: kernels from other streams
    // (e.g. latency-sensitive inference) can only start when running blocks finish
    let for_occupancy = target.div_ceil(blocks);
    let for_latency = k.div_ceil(MAX_K_PER_BLOCK);
    for_occupancy.max(for_latency).min(k / (2 * KC)).max(1)
}

/// Chunk length of the kernels' two-level sums for a block covering `k_block` products: the
/// smallest power of two >= 16 (the tile k step) with kc^2 >= k_block. The error bound,
/// (kc + k_block / kc) roundings, is then at most ~2 sqrt(k_block): 126 at the 4096 cap
fn fold_len(k_block: usize) -> usize {
    let mut kc = BK;
    while kc * kc < k_block {
        kc *= 2;
    }
    kc
}

/// Extra work fused into a GEMM's final step
#[derive(Clone, Copy, Debug, Default)]
pub struct Epilogue {
    /// Multiply each output by act'(z), given the activation's output y at the same position
    /// (backward pass: dZ = (dY · W) ⊙ f'). Bit-identical to running `act_backward` afterwards.
    pub grad_of: Option<(DevPtr, Activation)>,
    /// Write the column sums of the finished output to this address (length n), adding to it if
    /// the flag is set (backward pass: the bias gradient)
    pub col_sums: Option<(DevPtr, bool)>,
    /// C = alpha · result + old C, one fused multiply-add per value: bit-identical to writing the
    /// result elsewhere and running `axpy` (not with `accumulate`)
    pub axpy: Option<f32>,
    /// Bitmask (2 u32 words, from `nonzero_col_groups`) of the 16-wide k groups where A holds any
    /// nonzero value; the other groups are not multiplied (exact: their products are all zero)
    pub nonzero_k: Option<DevPtr>,
    /// The same for the columns of B: blocks whose columns are all zero skip their k loop
    pub nonzero_n: Option<DevPtr>,
}

/// Which tile to use, measured on an RTX 5070 Ti over full 25.6k-row PPO minibatch updates (4 x
/// 1024 hidden, 360 inputs, 90 actions; bench learner). Since the kernels need one register per
/// output (no double-word accumulators), narrow tiles no longer spill and are as fast as or faster
/// than the bigger ones for weight and input gradients; 8 x 8 wins for forward layers with long k
/// (Nt hidden -3..-6%, policy output -10%). RLF_GEMM_WIDE=0/1/2 forces narrow / wide / 8 x 8
/// (for benchmarks and tests).
fn tile_for(layout: Layout, _n: usize, k: usize) -> Tile {
    match std::env::var("RLF_GEMM_WIDE").as_deref() {
        Ok("0") => Tile::Narrow,
        Ok("1") => Tile::Wide,
        Ok("2") => Tile::Big,
        _ => match layout {
            Layout::Nt if k >= 512 => Tile::Big,
            _ => Tile::Narrow,
        },
    }
}

/// GEMM block shapes: 128 x 64 with 8 x 4 outputs per thread, 128 x 128 with 8 x 4 (512 threads),
/// 128 x 128 with 8 x 8 (256 threads)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tile {
    Narrow,
    Wide,
    Big,
}

/// C = A' · B' (see `Layout`), then + bias (length n), + old C if `accumulate`, then `act`.
/// All arguments are device addresses of f32 data.
#[allow(clippy::too_many_arguments)]
pub fn gemm(gpu: &Gpu, s: &mut Scratch, layout: Layout, m: usize, n: usize, k: usize, a: DevPtr, b: DevPtr, c: DevPtr, bias: Option<DevPtr>, accumulate: bool, act: Activation) {
    gemm_ex(gpu, s, layout, m, n, k, a, b, c, bias, accumulate, act, Epilogue::default());
}

/// `gemm` with fused epilogue work (see `Epilogue`)
#[allow(clippy::too_many_arguments)]
pub fn gemm_ex(gpu: &Gpu, s: &mut Scratch, layout: Layout, m: usize, n: usize, k: usize, a: DevPtr, b: DevPtr, c: DevPtr, bias: Option<DevPtr>, accumulate: bool, act: Activation, ep: Epilogue) {
    if m == 0 || n == 0 {
        if let Some((out, false)) = ep.col_sums {
            // Empty column sums are zero
            gpu.launch(gpu.k.scale, grid_1d(gpu, n.max(1)), THREADS, &[Arg::I(n as i32), Arg::F(0.0), Arg::P(out)]);
        }
        return;
    }
    if m * n * k > 1 << 26 && crate::driver::fine_grained_submission() {
        gpu.sync();
    }
    assert!(m * n < i32::MAX as usize && m * k < i32::MAX as usize && n * k < i32::MAX as usize, "gemm too large for 32-bit indexing");
    assert!(!(accumulate && ep.axpy.is_some()), "axpy and accumulate both update the old C");
    assert!(ep.nonzero_k.is_none() || k <= 1024, "zero-skip masks cover k <= 1024");
    assert!(ep.nonzero_n.is_none() || n <= 1024, "zero-skip masks cover n <= 1024");
    let (nz_k, nz_n) = (Arg::P(ep.nonzero_k.unwrap_or(0)), Arg::P(ep.nonzero_n.unwrap_or(0)));
    let (axpy, alpha) = (Arg::I(ep.axpy.is_some() as i32), Arg::F(ep.axpy.unwrap_or(0.0)));
    let (code, p) = act_code(act);
    let (gy, gcode, gp) = match ep.grad_of {
        Some((y, a)) => {
            let (c, p) = act_code(a);
            (y, c, p)
        }
        None => (0, 0, 0.0),
    };
    // Zero skips and the axpy finish are compiled into narrow-tile kernels only (the _z variants),
    // so the main kernels pay nothing for them. The calls that use them pick narrow tiles anyway.
    let extra = ep.axpy.is_some() || ep.nonzero_k.is_some() || ep.nonzero_n.is_some();
    let tile = if extra { Tile::Narrow } else { tile_for(layout, n, k) };
    let (bn, threads) = match tile {
        Tile::Narrow => (BN_NARROW, THREADS),
        Tile::Wide => (BN_WIDE, 512),
        Tile::Big => (BN_WIDE, THREADS),
    };
    let splits = splits_for(gpu, m, n, k, bn);
    // Block k ranges stay <= MAX_K_PER_BLOCK, which bounds the blocked-sum error (see fold_len)
    let splits = splits.max(k.div_ceil(MAX_K_PER_BLOCK));
    let k_chunk = if splits == 1 { k.max(1) } else { k.div_ceil(splits).div_ceil(BK) * BK };
    let splits = k.div_ceil(k_chunk).max(1);
    let kc = fold_len(k_chunk.min(k));
    let f = match (layout, tile) {
        (Layout::Nt, _) if extra => gpu.k.gemm_nt_z,
        (Layout::Nn, _) if extra => gpu.k.gemm_nn_z,
        (Layout::Tn, _) if extra => gpu.k.gemm_tn_z,
        (Layout::Tt, _) if extra => gpu.k.gemm_tt_z,
        (Layout::Nt, Tile::Narrow) => gpu.k.gemm_nt,
        (Layout::Nn, Tile::Narrow) => gpu.k.gemm_nn,
        (Layout::Tn, Tile::Narrow) => gpu.k.gemm_tn,
        (Layout::Tt, Tile::Narrow) => gpu.k.gemm_tt,
        (Layout::Nt, Tile::Wide) => gpu.k.gemm_nt_w,
        (Layout::Nn, Tile::Wide) => gpu.k.gemm_nn_w,
        (Layout::Tn, Tile::Wide) => gpu.k.gemm_tn_w,
        (Layout::Tt, Tile::Wide) => gpu.k.gemm_tt_w,
        (Layout::Nt, Tile::Big) => gpu.k.gemm_nt_x,
        (Layout::Nn, Tile::Big) => gpu.k.gemm_nn_x,
        (Layout::Tn, Tile::Big) => gpu.k.gemm_tn_x,
        (Layout::Tt, Tile::Big) => gpu.k.gemm_tt_x,
    };
    let row_blocks = m.div_ceil(BM);
    let grid = (n.div_ceil(bn) as u32, row_blocks as u32, splits as u32);
    let bias = bias.unwrap_or(0);
    // float4 loads along each operand's contiguous dimension need 16-byte alignment and that
    // dimension a multiple of 4
    let (a_contig, b_contig) = match layout {
        Layout::Nt => (k, k),
        Layout::Nn => (k, n),
        Layout::Tn => (m, n),
        Layout::Tt => (m, k),
    };
    let va = (a % 16 == 0 && a_contig % 4 == 0) as i32;
    let vb = (b % 16 == 0 && b_contig % 4 == 0) as i32;
    // Tn vectors map directly to shared rows. Keep the register-staged kernels for any
    // unaligned pointer/stride, and isolate their register demand from the async variants. The
    // zero-skip / axpy calls keep their _z kernel.
    let f = if layout == Layout::Tn && va != 0 && vb != 0 && !extra {
        match tile {
            Tile::Narrow => gpu.k.gemm_tn_async,
            Tile::Wide => gpu.k.gemm_tn_async_w,
            Tile::Big => gpu.k.gemm_tn_async_x,
        }
    } else {
        f
    };
    if splits == 1 {
        // Fused column sums: one double-word partial per row block, added up below
        let (ch, cl) = match ep.col_sums {
            Some(_) => {
                s.ensure(row_blocks * n);
                (s.hi.ptr(), s.lo.ptr())
            }
            None => (0, 0),
        };
        gpu.launch(f, grid, threads, &[
            Arg::I(m as i32), Arg::I(n as i32), Arg::I(k as i32), Arg::P(a), Arg::P(b), Arg::P(c), Arg::P(bias),
            Arg::I(accumulate as i32), Arg::I(code), Arg::F(p), Arg::I(k_chunk as i32), Arg::P(0), Arg::I(va), Arg::I(vb),
            Arg::P(gy), Arg::I(gcode), Arg::F(gp), Arg::P(ch), Arg::P(cl), Arg::I(kc as i32), nz_k, nz_n, axpy, alpha,
        ]);
        if let Some((out, acc)) = ep.col_sums {
            gpu.launch(gpu.k.col_sums_final, (n.div_ceil(THREADS as usize) as u32, 1, 1), THREADS, &[
                Arg::I(n as i32), Arg::I(row_blocks as i32), Arg::P(ch), Arg::P(cl), Arg::P(out), Arg::I(acc as i32),
            ]);
        }
    } else {
        // One float per slice and output: a slice's sum has no low word
        s.hi.ensure(splits * m * n);
        let part = s.hi.ptr();
        gpu.launch(f, grid, threads, &[
            Arg::I(m as i32), Arg::I(n as i32), Arg::I(k as i32), Arg::P(a), Arg::P(b), Arg::P(c), Arg::P(0),
            Arg::I(0), Arg::I(0), Arg::F(0.0), Arg::I(k_chunk as i32), Arg::P(part), Arg::I(va), Arg::I(vb),
            Arg::P(0), Arg::I(0), Arg::F(0.0), Arg::P(0), Arg::P(0), Arg::I(kc as i32), nz_k, nz_n, Arg::I(0), Arg::F(0.0),
        ]);
        gpu.launch(gpu.k.gemm_reduce, grid_1d(gpu, m * n), THREADS, &[
            Arg::I(m as i32), Arg::I(n as i32), Arg::I(splits as i32), Arg::P(part), Arg::P(c), Arg::P(bias),
            Arg::I(accumulate as i32), Arg::I(code), Arg::F(p), Arg::P(gy), Arg::I(gcode), Arg::F(gp), axpy, alpha,
        ]);
        // The split path has no fused column sums: a separate pass over the finished output
        if let Some((out, acc)) = ep.col_sums {
            col_sums(gpu, s, m, n, c, out, acc);
        }
    }
}

/// out[c] (+)= Σ_r x[r * cols + c]
pub fn col_sums(gpu: &Gpu, s: &mut Scratch, rows: usize, cols: usize, x: DevPtr, out: DevPtr, accumulate: bool) {
    if cols == 0 {
        return;
    }
    let chunks = rows.div_ceil(COL_CHUNK).max(1);
    s.ensure(chunks * cols);
    let (ph, pl) = (s.hi.ptr(), s.lo.ptr());
    let gx = cols.div_ceil(THREADS as usize) as u32;
    gpu.launch(gpu.k.col_sums_partial, (gx, chunks as u32, 1), THREADS, &[
        Arg::I(rows as i32), Arg::I(cols as i32), Arg::I(COL_CHUNK as i32), Arg::P(x), Arg::P(ph), Arg::P(pl),
    ]);
    gpu.launch(gpu.k.col_sums_final, (gx, 1, 1), THREADS, &[
        Arg::I(cols as i32), Arg::I(chunks as i32), Arg::P(ph), Arg::P(pl), Arg::P(out), Arg::I(accumulate as i32),
    ]);
}

/// grad *= act'(z), from the activation output y
pub fn act_backward(gpu: &Gpu, n: usize, act: Activation, y: DevPtr, grad: DevPtr) {
    if act == Activation::Identity || n == 0 {
        return;
    }
    let (code, p) = act_code(act);
    gpu.launch(gpu.k.act_backward, grid_1d(gpu, n), THREADS, &[Arg::I(n as i32), Arg::I(code), Arg::F(p), Arg::P(y), Arg::P(grad)]);
}

/// L2 norm of n values (double-word block sums, combined on the host in a fixed order)
pub fn norm(gpu: &Gpu, s: &mut Scratch, n: usize, x: DevPtr) -> f32 {
    let blocks = grid_1d(gpu, n).0.min(1024) as usize;
    s.ensure(blocks);
    gpu.launch(gpu.k.sumsq_partial, (blocks as u32, 1, 1), THREADS, &[Arg::I(n as i32), Arg::P(x), Arg::P(s.hi.ptr()), Arg::P(s.lo.ptr())]);
    let (mut hi, mut lo) = (vec![0.0f32; blocks], vec![0.0f32; blocks]);
    s.hi.download(&mut hi);
    s.lo.download(&mut lo);
    let mut total = CompSum::default();
    for (h, l) in hi.into_iter().zip(lo) {
        total.add_comp(CompSum { sum: h, comp: l });
    }
    total.value().sqrt()
}

/// y += a · x (n elements, one fused multiply-add each)
pub fn axpy(gpu: &Gpu, n: usize, a: f32, x: DevPtr, y: DevPtr) {
    gpu.launch(gpu.k.axpy, grid_1d(gpu, n), THREADS, &[Arg::I(n as i32), Arg::F(a), Arg::P(x), Arg::P(y)]);
}

pub fn scale(gpu: &Gpu, n: usize, factor: f32, x: DevPtr) {
    gpu.launch(gpu.k.scale, grid_1d(gpu, n), THREADS, &[Arg::I(n as i32), Arg::F(factor), Arg::P(x)]);
}

const ADAM_BIAS_WINDOW: usize = 1024;

/// Adam optimizer state on the GPU; same update as `rlf_nn::Adam`, bit for bit
///
/// Ordinary updates never read back the clock. Bias coefficients use native CPU `powi` semantics:
/// a reusable 1024-attempt window is refilled with a synchronization only when exhausted or when
/// beta changes. Learning-rate changes do not refill it. New/restored clocks are already known.
/// Optimizer graph replay beyond the prepared window is unsupported and raises a device error;
/// inference graphs are unaffected.
pub struct GpuAdam {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    m: DeviceBuffer<f32>,
    v: DeviceBuffer<f32>,
    // Little-endian words of the device-owned accepted-step count.
    t: DeviceBuffer<u32>,
    // [step size, sqrt(second-moment bias correction), accepted gate].
    scalars: DeviceBuffer<f32>,
    // Allocated only by large, unclipped raw steps; production step_clipped never needs it.
    finite_flags: DeviceBuffer<u32>,
    bias: DeviceBuffer<f32>,
    bias_host: Vec<f32>,
    bias_base: u64,
    bias_generation: u64,
    bias_remaining: usize,
    bias_betas: [u32; 2],
    known_count: Option<u64>,
}

impl GpuAdam {
    pub fn new(gpu: &Arc<Gpu>, num_params: usize, lr: f32) -> Self {
        Self {
            lr, beta1: 0.9, beta2: 0.999, eps: 1e-8,
            m: DeviceBuffer::zeros(gpu, num_params), v: DeviceBuffer::zeros(gpu, num_params),
            t: DeviceBuffer::zeros(gpu, 2), scalars: DeviceBuffer::zeros(gpu, 3),
            finite_flags: DeviceBuffer::zeros(gpu, 0),
            bias: DeviceBuffer::zeros(gpu, 0), bias_host: Vec::new(), bias_base: 0,
            bias_remaining: 0, bias_betas: [0; 2], bias_generation: 0, known_count: Some(0),
        }
    }

    /// Download the accepted-step count, synchronizing this thread's queued GPU work.
    pub fn steps(&self) -> u64 {
        let mut words = [0u32; 2];
        self.t.download(&mut words);
        u64::from(words[0]) | (u64::from(words[1]) << 32)
    }

    /// (First moments, second moments, step count), for checkpoints. Downloads synchronize this
    /// thread's queued GPU work; use outside the per-update hot path.
    pub fn state(&self) -> (Vec<f32>, Vec<f32>, u64) {
        (self.m.to_vec(), self.v.to_vec(), self.steps())
    }

    pub fn set_state(&mut self, m: &[f32], v: &[f32], t: u64) {
        assert!(m.len() == self.m.len() && v.len() == self.v.len(), "optimizer state size mismatch");
        self.m.upload(m);
        self.v.upload(v);
        self.t.upload(&[t as u32, (t >> 32) as u32]);
        self.known_count = Some(t);
        self.bias_remaining = 0;
    }

    /// Clip and prepare Adam in the norm reduction itself, without an extra kernel or ordinary
    /// per-update host readback (see the infrequent bias-window refill on `GpuAdam`).
    /// Non-finite norms reject the entire update, including the accepted-step count.
    pub fn step_clipped(&mut self, gpu: &Gpu, scratch: &mut Scratch, params: &mut DeviceBuffer<f32>, grads: &DeviceBuffer<f32>, max_grad_norm: f32, ctl: DevPtr) {
        let n = self.m.len();
        assert_eq!(params.len(), n);
        assert_eq!(grads.len(), n);
        self.prepare_bias();
        let blocks = grid_1d(gpu, n).0.min(1024) as usize;
        scratch.ensure(blocks);
        gpu.launch(gpu.k.sumsq_partial, (blocks as u32, 1, 1), THREADS, &[
            Arg::I(n as i32), Arg::P(grads.ptr()), Arg::P(scratch.hi.ptr()), Arg::P(scratch.lo.ptr()),
        ]);
        gpu.launch(gpu.k.norm_clip_adam_ctl, (1, 1, 1), 32, &[
            Arg::I(blocks as i32), Arg::P(scratch.hi.ptr()), Arg::P(scratch.lo.ptr()), Arg::F(max_grad_norm), Arg::P(ctl),
            Arg::P(self.t.ptr()), Arg::P(self.scalars.ptr()), Arg::F(self.lr),
            Arg::P(self.bias.ptr()), Arg::U(self.bias_base), Arg::I(ADAM_BIAS_WINDOW as i32), Arg::U(self.bias_generation),
        ]);
        self.apply(gpu, params, grads, ctl);
    }

    /// Apply the clip factor and finite gate from `norm_ctl`. Rejected updates leave parameters,
    /// moments and the device-owned accepted-step count unchanged.
    pub fn step_ctl(&mut self, gpu: &Gpu, params: &mut DeviceBuffer<f32>, grads: &DeviceBuffer<f32>, ctl: DevPtr) {
        self.prepare(gpu, params, grads, ctl);
        self.apply(gpu, params, grads, ctl);
    }

    /// Unclipped Adam; non-finite gradients reject the entire update.
    pub fn step(&mut self, gpu: &Gpu, params: &mut DeviceBuffer<f32>, grads: &DeviceBuffer<f32>) {
        self.prepare(gpu, params, grads, 0);
        self.apply(gpu, params, grads, 0);
    }

    fn prepare_bias(&mut self) {
        let betas = [self.beta1.to_bits(), self.beta2.to_bits()];
        if self.bias_remaining == 0 || self.bias_betas != betas {
            let base = self.known_count.take().unwrap_or_else(|| self.steps());
            self.bias_generation = self.bias_generation.checked_add(1).expect("Adam bias generation overflow");
            self.bias_host.resize(2 + ADAM_BIAS_WINDOW * 2, 0.0);
            // Raw generation words detect stale optimizer graphs after a table refill.
            self.bias_host[0] = f32::from_bits(self.bias_generation as u32);
            self.bias_host[1] = f32::from_bits((self.bias_generation >> 32) as u32);
            for (offset, pair) in self.bias_host[2..].chunks_exact_mut(2).enumerate() {
                let exponent = base.saturating_add(offset as u64 + 1).min(i32::MAX as u64) as i32;
                pair[0] = 1.0 - self.beta1.powi(exponent);
                pair[1] = (1.0 - self.beta2.powi(exponent)).sqrt();
            }
            self.bias.ensure(self.bias_host.len());
            self.bias.upload(&self.bias_host);
            self.bias_base = base;
            self.bias_betas = betas;
            self.bias_remaining = ADAM_BIAS_WINDOW;
        }
        // At most one accepted step per submission; rejections only leave extra covered entries.
        self.bias_remaining -= 1;
    }

    fn prepare(&mut self, gpu: &Gpu, params: &DeviceBuffer<f32>, grads: &DeviceBuffer<f32>, ctl: DevPtr) {
        let n = self.m.len();
        assert_eq!(params.len(), n);
        assert_eq!(grads.len(), n);
        self.prepare_bias();
        // A single CTA is sufficient for tiny inputs; distribute large scans across SMs.
        // The flag storage is reused and only exists when a caller uses the raw API.
        if ctl == 0 && n > 4096 {
            let blocks = grid_1d(gpu, n).0.min(1024);
            self.finite_flags.ensure(blocks as usize);
            gpu.launch(gpu.k.adam_finite_partial, (blocks, 1, 1), THREADS, &[
                Arg::I(n as i32), Arg::P(grads.ptr()), Arg::P(self.finite_flags.ptr()),
            ]);
            gpu.launch(gpu.k.adam_prepare_flags, (1, 1, 1), THREADS, &[
                Arg::I(blocks as i32), Arg::P(self.finite_flags.ptr()), Arg::P(self.t.ptr()), Arg::P(self.scalars.ptr()),
                Arg::F(self.lr), Arg::P(self.bias.ptr()), Arg::U(self.bias_base), Arg::I(ADAM_BIAS_WINDOW as i32), Arg::U(self.bias_generation),
            ]);
            return;
        }
        gpu.launch(gpu.k.adam_prepare, (1, 1, 1), THREADS, &[
            Arg::I(n as i32), Arg::P(grads.ptr()), Arg::P(ctl), Arg::P(self.t.ptr()), Arg::P(self.scalars.ptr()),
            Arg::F(self.lr), Arg::P(self.bias.ptr()), Arg::U(self.bias_base), Arg::I(ADAM_BIAS_WINDOW as i32), Arg::U(self.bias_generation),
        ]);
    }

    fn apply(&self, gpu: &Gpu, params: &mut DeviceBuffer<f32>, grads: &DeviceBuffer<f32>, ctl: DevPtr) {
        let n = self.m.len();
        gpu.launch(gpu.k.adam_step_ctl, grid_1d(gpu, n), THREADS, &[
            Arg::I(n as i32), Arg::P(params.ptr()), Arg::P(grads.ptr()), Arg::P(self.m.ptr()), Arg::P(self.v.ptr()),
            Arg::F(self.beta1), Arg::F(self.beta2), Arg::F(self.eps), Arg::P(self.scalars.ptr()), Arg::P(ctl),
        ]);
    }
}

/// dst row r = src row idx[r], for `rows` rows of `dim` 32-bit values (bit-exact copy)
pub fn gather_rows(gpu: &Gpu, rows: usize, dim: usize, idx: DevPtr, src: DevPtr, dst: DevPtr) {
    if rows == 0 || dim == 0 {
        return;
    }
    assert!(rows * dim < i32::MAX as usize);
    gpu.launch(gpu.k.gather_rows, grid_1d(gpu, rows * dim), THREADS, &[Arg::I(rows as i32), Arg::I(dim as i32), Arg::P(idx), Arg::P(src), Arg::P(dst)]);
}

/// Split row-major [actor logits..., value] without changing any bits. Either output may be null.
pub fn split_actor_value(gpu: &Gpu, rows: usize, actions: usize, joint: DevPtr, logits: DevPtr, values: DevPtr) {
    if rows == 0 || (logits == 0 && values == 0) || (actions == 0 && values == 0) {
        return;
    }
    assert!(actions < i32::MAX as usize && rows <= (i32::MAX as usize - 1) / (actions + 1));
    let count = if logits == 0 { rows } else { rows * (actions + 1) };
    gpu.launch(gpu.k.split_actor_value, grid_1d(gpu, count), THREADS, &[
        Arg::I(rows as i32), Arg::I(actions as i32), Arg::P(joint), Arg::P(logits), Arg::P(values),
    ]);
}

/// Interleave actor and coefficient-weighted value gradients; omitted (null) heads become zero.
/// Actor lanes are bit-exact copies, and the value coefficient is applied exactly once.
pub fn pack_actor_value_grads(gpu: &Gpu, rows: usize, actions: usize, d_logits: DevPtr, d_values: DevPtr, value_coef: f32, out: DevPtr) {
    pack_actor_value_grads_checked(gpu, rows, actions, d_logits, d_values, value_coef, 0, 0, out);
}

/// As `pack_actor_value_grads`, but a non-finite loss statistic poisons the joint gradient so
/// Adam rejects the whole shared update even when a loss's own gradient happens to be finite.
/// Stats point to POLICY_STATS / VALUE_STATS floats respectively; either may be null.
#[allow(clippy::too_many_arguments)]
pub fn pack_actor_value_grads_checked(gpu: &Gpu, rows: usize, actions: usize, d_logits: DevPtr, d_values: DevPtr, value_coef: f32, policy_stats: DevPtr, value_stats: DevPtr, out: DevPtr) {
    if rows == 0 {
        return;
    }
    assert!(actions < i32::MAX as usize && rows <= (i32::MAX as usize - 1) / (actions + 1));
    gpu.launch(gpu.k.pack_actor_value_grads, grid_1d(gpu, rows * (actions + 1)), THREADS, &[
        Arg::I(rows as i32), Arg::I(actions as i32), Arg::P(d_logits), Arg::P(d_values), Arg::F(value_coef),
        Arg::P(policy_stats), Arg::P(value_stats), Arg::P(out),
    ]);
}

/// Sums NS double-word stats over the per-block partials written by the loss kernels
fn sum_block_stats<const NS: usize>(s: &Scratch, blocks: usize) -> [f32; NS] {
    let mut part = vec![0.0f32; blocks * NS * 2];
    s.hi.download(&mut part);
    let mut tot = [CompSum::default(); NS];
    for b in 0..blocks {
        for k in 0..NS {
            tot[k].add_comp(CompSum { sum: part[(b * NS + k) * 2], comp: part[(b * NS + k) * 2 + 1] });
        }
    }
    tot.map(|t| t.value())
}

/// Means over the minibatch of the clipped surrogate loss, entropy, approximate KL and clip fraction
#[derive(Clone, Copy, Debug, Default)]
pub struct PpoPolicyStats {
    pub surrogate: f32,
    pub entropy: f32,
    pub approx_kl: f32,
    pub clip_frac: f32,
}

/// GPU version of rlf_ppo::loss::policy_loss: writes dLoss/dlogits (rows × n) and returns the means
#[allow(clippy::too_many_arguments)]
pub fn ppo_policy_loss(gpu: &Gpu, s: &mut Scratch, rows: usize, n: usize, logits: DevPtr, actions: DevPtr, old_logp: DevPtr, adv: DevPtr, clip: f32, ent_coef: f32, d_logits: DevPtr) -> PpoPolicyStats {
    let blocks = rows.div_ceil(THREADS as usize);
    s.ensure(blocks * 8);
    let inv_m = 1.0 / rows as f32;
    gpu.launch(gpu.k.ppo_policy_loss, (blocks as u32, 1, 1), THREADS, &[
        Arg::I(rows as i32), Arg::I(n as i32), Arg::P(logits), Arg::P(actions), Arg::P(old_logp), Arg::P(adv),
        Arg::F(clip), Arg::F(ent_coef), Arg::F(inv_m), Arg::P(d_logits), Arg::P(s.hi.ptr()),
    ]);
    let [l, h, kl, cf] = sum_block_stats::<4>(s, blocks);
    PpoPolicyStats { surrogate: l * inv_m, entropy: h * inv_m, approx_kl: kl * inv_m, clip_frac: cf * inv_m }
}

/// GPU version of rlf_ppo::loss::value_loss: writes d_v and returns 0.5 · mean((v − target)²)
pub fn ppo_value_loss(gpu: &Gpu, s: &mut Scratch, rows: usize, v: DevPtr, target: DevPtr, d_v: DevPtr) -> f32 {
    let blocks = rows.div_ceil(THREADS as usize);
    s.ensure(blocks * 2);
    let inv_m = 1.0 / rows as f32;
    gpu.launch(gpu.k.ppo_value_loss, (blocks as u32, 1, 1), THREADS, &[
        Arg::I(rows as i32), Arg::P(v), Arg::P(target), Arg::F(inv_m), Arg::P(d_v), Arg::P(s.hi.ptr()),
    ]);
    0.5 * sum_block_stats::<1>(s, blocks)[0] * inv_m
}

/// out = clamp((raw − mean) · inv_std, −clip, clip) per column of a (rows × dim) matrix
#[allow(clippy::too_many_arguments)]
pub fn normalize_obs(gpu: &Gpu, rows: usize, dim: usize, raw: DevPtr, mean: DevPtr, inv_std: DevPtr, clip: f32, out: DevPtr) {
    if rows * dim == 0 {
        return;
    }
    gpu.launch(gpu.k.normalize_obs, grid_1d(gpu, rows * dim), THREADS, &[
        Arg::I(rows as i32), Arg::I(dim as i32), Arg::P(raw), Arg::P(mean), Arg::P(inv_std), Arg::F(clip), Arg::P(out),
    ]);
}

/// Samples one action per row of `logits` (rows × n) with per-row xoshiro256++ states
/// (`rng`: rows × 4 u64, stored as 8 u32 words per row). Writes actions (u32) and their log-probabilities.
pub fn sample_actions(gpu: &Gpu, rows: usize, n: usize, logits: DevPtr, rng: DevPtr, actions: DevPtr, logp: DevPtr) {
    if rows == 0 {
        return;
    }
    gpu.launch(gpu.k.sample_actions, (rows.div_ceil(THREADS as usize) as u32, 1, 1), THREADS, &[
        Arg::I(rows as i32), Arg::I(n as i32), Arg::P(logits), Arg::P(rng), Arg::P(actions), Arg::P(logp),
    ]);
}

/// Number of stat floats `ppo_policy_loss_to` writes: (sum, comp) of -min(surr1, surr2), entropy,
/// approx-KL terms and clipped flags, summed over the minibatch's rows
pub const POLICY_STATS: usize = 8;
/// Floats `ppo_value_loss_to` writes: (sum, comp) of (v - target)²
pub const VALUE_STATS: usize = 2;
/// Floats `norm_ctl` writes: norm, clip factor, finite gate
pub const NORM_CTL: usize = 3;

/// `ppo_policy_loss`, leaving the summed stats on the GPU at `out` (POLICY_STATS floats) instead of
/// waiting for them. The sums are the same as `ppo_policy_loss` computes on the host.
#[allow(clippy::too_many_arguments)]
pub fn ppo_policy_loss_to(gpu: &Gpu, s: &mut Scratch, rows: usize, n: usize, logits: DevPtr, actions: DevPtr, old_logp: DevPtr, adv: DevPtr, clip: f32, ent_coef: f32, d_logits: DevPtr, out: DevPtr) {
    let blocks = rows.div_ceil(THREADS as usize);
    s.ensure(blocks * 8);
    let inv_m = 1.0 / rows as f32;
    gpu.launch(gpu.k.ppo_policy_loss, (blocks as u32, 1, 1), THREADS, &[
        Arg::I(rows as i32), Arg::I(n as i32), Arg::P(logits), Arg::P(actions), Arg::P(old_logp), Arg::P(adv),
        Arg::F(clip), Arg::F(ent_coef), Arg::F(inv_m), Arg::P(d_logits), Arg::P(s.hi.ptr()),
    ]);
    gpu.launch(gpu.k.reduce_block_stats, (1, 1, 1), 32, &[Arg::I(blocks as i32), Arg::I(4), Arg::P(s.hi.ptr()), Arg::P(out)]);
}

/// `ppo_value_loss`, leaving the summed squared error on the GPU at `out` (VALUE_STATS floats)
pub fn ppo_value_loss_to(gpu: &Gpu, s: &mut Scratch, rows: usize, v: DevPtr, target: DevPtr, d_v: DevPtr, out: DevPtr) {
    let blocks = rows.div_ceil(THREADS as usize);
    s.ensure(blocks * 2);
    let inv_m = 1.0 / rows as f32;
    gpu.launch(gpu.k.ppo_value_loss, (blocks as u32, 1, 1), THREADS, &[
        Arg::I(rows as i32), Arg::P(v), Arg::P(target), Arg::F(inv_m), Arg::P(d_v), Arg::P(s.hi.ptr()),
    ]);
    gpu.launch(gpu.k.reduce_block_stats, (1, 1, 1), 32, &[Arg::I(blocks as i32), Arg::I(1), Arg::P(s.hi.ptr()), Arg::P(out)]);
}

/// Log-probability of each row's action under `logits` (rows × n), written to `out` (rows)
pub fn action_logp(gpu: &Gpu, rows: usize, n: usize, logits: DevPtr, actions: DevPtr, out: DevPtr) {
    gpu.launch(gpu.k.action_logp, (rows.div_ceil(THREADS as usize) as u32, 1, 1), THREADS, &[Arg::I(rows as i32), Arg::I(n as i32), Arg::P(logits), Arg::P(actions), Arg::P(out)]);
}

/// `action_logp` for the rows whose rollout index (`idx`, u32 per row) is a multiple of `stride`,
/// written to out[index / stride]
#[allow(clippy::too_many_arguments)]
pub fn action_logp_scatter(gpu: &Gpu, rows: usize, n: usize, logits: DevPtr, actions: DevPtr, idx: DevPtr, stride: usize, out: DevPtr) {
    if rows == 0 {
        return;
    }
    gpu.launch(gpu.k.action_logp_scatter, (rows.div_ceil(THREADS as usize) as u32, 1, 1), THREADS, &[
        Arg::I(rows as i32), Arg::I(n as i32), Arg::P(logits), Arg::P(actions), Arg::P(idx), Arg::I(stride as i32), Arg::P(out),
    ]);
}

/// Into `mask` (2 words): bit g set when any of columns [16g, 16g + 16) of x (rows x cols, cols <=
/// 1024) is nonzero, for `Epilogue::nonzero_k` / `nonzero_n`. Never waits (graph-capturable).
pub fn nonzero_col_groups(gpu: &Gpu, rows: usize, cols: usize, x: DevPtr, mask: &mut DeviceBuffer<u32>) {
    assert!(cols <= 1024 && mask.len() >= 2 && rows * cols < i32::MAX as usize);
    mask.fill_zero();
    if rows * cols == 0 {
        return;
    }
    gpu.launch(gpu.k.nonzero_col_groups, grid_1d(gpu, rows * cols), THREADS, &[Arg::I(rows as i32), Arg::I(cols as i32), Arg::P(x), Arg::P(mask.ptr())]);
}

/// Floats `ppo_kl_to` writes: (sum, comp) of the KL terms
pub const KL_STATS: usize = 2;

/// Sum of the approximate KL(reference || logits) at the rows' actions over the rows whose rollout
/// index (`idx`, u32 per row) is a multiple of `stride`, with reference log-probability
/// `ref_logp[index / stride]`; left on the GPU at `out` (KL_STATS floats)
#[allow(clippy::too_many_arguments)]
pub fn ppo_kl_to(gpu: &Gpu, s: &mut Scratch, rows: usize, n: usize, logits: DevPtr, actions: DevPtr, idx: DevPtr, stride: usize, ref_logp: DevPtr, out: DevPtr) {
    let blocks = rows.div_ceil(THREADS as usize);
    s.ensure(blocks * 2);
    gpu.launch(gpu.k.ppo_kl, (blocks as u32, 1, 1), THREADS, &[
        Arg::I(rows as i32), Arg::I(n as i32), Arg::P(logits), Arg::P(actions), Arg::P(idx), Arg::I(stride as i32), Arg::P(ref_logp), Arg::P(s.hi.ptr()),
    ]);
    gpu.launch(gpu.k.reduce_block_stats, (1, 1, 1), 32, &[Arg::I(blocks as i32), Arg::I(1), Arg::P(s.hi.ptr()), Arg::P(out)]);
}

/// L2 norm of n values and the gradient-clip control for `GpuAdam::step_ctl`, written to `ctl`
/// (NORM_CTL floats: norm, clip factor min(1, max_norm / norm), 1 if finite else 0). Same values as
/// `norm` plus the host-side clip decision, without waiting.
pub fn norm_ctl(gpu: &Gpu, s: &mut Scratch, n: usize, x: DevPtr, max_norm: f32, ctl: DevPtr) {
    let blocks = grid_1d(gpu, n).0.min(1024) as usize;
    s.ensure(blocks);
    gpu.launch(gpu.k.sumsq_partial, (blocks as u32, 1, 1), THREADS, &[Arg::I(n as i32), Arg::P(x), Arg::P(s.hi.ptr()), Arg::P(s.lo.ptr())]);
    gpu.launch(gpu.k.norm_clip_ctl, (1, 1, 1), 32, &[Arg::I(blocks as i32), Arg::P(s.hi.ptr()), Arg::P(s.lo.ptr()), Arg::F(max_norm), Arg::P(ctl)]);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adam_device_scalars_match_cpu_powi() {
        let gpu = match Gpu::new(0) {
            Ok(g) => g,
            Err(e) => return println!("skipping: no CUDA GPU ({e})"),
        };
        let mut params = DeviceBuffer::<f32>::zeros(&gpu, 0);
        let grads = DeviceBuffer::<f32>::zeros(&gpu, 0);
        let mut adam = GpuAdam::new(&gpu, 0, 3e-4);
        for (b1, b2) in [(0.9f32, 0.999f32), (0.8, 0.97), (f32::from_bits(0x3f7fffff), f32::from_bits(0x3f7ffffe))] {
            adam.beta1 = b1;
            adam.beta2 = b2;
            adam.set_state(&[], &[], 0);
            for count in (1u64..=4097).chain([65535, 65536, 65537, i32::MAX as u64, i32::MAX as u64 + 1, (1u64 << 53) + 7, u64::MAX]) {
                if count > 4097 {
                    adam.set_state(&[], &[], count - 1);
                }
                adam.step(&gpu, &mut params, &grads);
                let exponent = count.min(i32::MAX as u64) as i32;
                let expected = [adam.lr / (1.0 - b1.powi(exponent)), (1.0 - b2.powi(exponent)).sqrt(), 1.0];
                let scalars = adam.scalars.to_vec();
                for (i, (&actual, &expected)) in scalars.iter().zip(&expected).enumerate() {
                    assert_eq!(actual.to_bits(), expected.to_bits(),
                        "count={count} b1={b1:?}/{:08x} b2={b2:?}/{:08x} scalar={i}: GPU={actual:?} CPU={expected:?}",
                        b1.to_bits(), b2.to_bits());
                }
            }
        }
    }

    #[test]
    fn adam_bias_window_handles_rejection_resume_and_hyperparameter_changes() {
        let gpu = match Gpu::new(0) {
            Ok(g) => g,
            Err(e) => return println!("skipping: no CUDA GPU ({e})"),
        };
        let mut params = DeviceBuffer::from_slice(&gpu, &[1.0f32]);
        let mut expected_params = DeviceBuffer::from_slice(&gpu, &[1.0f32]);
        let good = DeviceBuffer::from_slice(&gpu, &[0.3f32]);
        let bad = DeviceBuffer::from_slice(&gpu, &[f32::NAN]);
        let mut adam = GpuAdam::new(&gpu, 1, 3e-4);
        let mut reference = GpuAdam::new(&gpu, 1, 3e-4);
        adam.set_state(&[0.01], &[0.003], 131);
        reference.set_state(&[0.01], &[0.003], 131);
        let ctl = DeviceBuffer::<f32>::zeros(&gpu, NORM_CTL);
        let mut scratch = Scratch::new(&gpu);
        let mut device_storage = 0;
        let mut host_storage = std::ptr::null();
        for attempt in 0..ADAM_BIAS_WINDOW + 8 {
            if attempt == ADAM_BIAS_WINDOW / 2 {
                adam.lr = 7e-4;
                reference.lr = adam.lr;
            }
            let reject = (ADAM_BIAS_WINDOW - 1..=ADAM_BIAS_WINDOW + 1).contains(&attempt);
            let grads = if reject { &bad } else { &good };
            match attempt % 3 {
                0 => adam.step(&gpu, &mut params, grads),
                1 => {
                    norm_ctl(&gpu, &mut scratch, 1, grads.ptr(), f32::INFINITY, ctl.ptr());
                    adam.step_ctl(&gpu, &mut params, grads, ctl.ptr());
                }
                _ => adam.step_clipped(&gpu, &mut scratch, &mut params, grads, f32::INFINITY, ctl.ptr()),
            }
            if !reject {
                reference.step(&gpu, &mut expected_params, &good);
            }
            assert_eq!(adam.bias_generation, if attempt < ADAM_BIAS_WINDOW { 1 } else { 2 },
                "attempt={attempt}: LR changes must not refill the coefficient window");
            if attempt == 0 {
                device_storage = adam.bias.ptr();
                host_storage = adam.bias_host.as_ptr();
            }
            assert_eq!(adam.bias.ptr(), device_storage);
            assert_eq!(adam.bias_host.as_ptr(), host_storage);
        }
        let expected_count = 131 + ADAM_BIAS_WINDOW as u64 + 8 - 3;
        assert_eq!(adam.steps(), expected_count);
        assert_eq!(params.to_vec()[0].to_bits(), expected_params.to_vec()[0].to_bits());
        assert_eq!(adam.state(), reference.state());

        adam.beta1 = 0.85;
        adam.beta2 = 0.95;
        reference.beta1 = adam.beta1;
        reference.beta2 = adam.beta2;
        adam.step(&gpu, &mut params, &good);
        reference.step(&gpu, &mut expected_params, &good);
        assert_eq!(adam.bias_generation, 3, "beta changes must replace the table");
        assert_eq!(adam.bias_base, expected_count);
        assert_eq!(adam.bias.ptr(), device_storage);
        assert_eq!(adam.bias_host.as_ptr(), host_storage);
        assert_eq!(params.to_vec()[0].to_bits(), expected_params.to_vec()[0].to_bits());
        assert_eq!(adam.state(), reference.state());

        // Saturation must select a valid entry even when restoring the maximum count directly.
        adam.set_state(&[0.01], &[0.003], u64::MAX);
        adam.step(&gpu, &mut params, &good);
        assert_eq!(adam.steps(), u64::MAX);
        assert_eq!(adam.bias_base, u64::MAX);
        let scalars = adam.scalars.to_vec();
        assert_eq!(scalars[0].to_bits(), (adam.lr / (1.0 - adam.beta1.powi(i32::MAX))).to_bits());
        assert_eq!(scalars[1].to_bits(), (1.0 - adam.beta2.powi(i32::MAX)).sqrt().to_bits());
    }
}
