//! Dense f32 matrix kernels.
//!
//! Everything is expressed as one primitive, `gemm_nt`: C = A · Bᵀ, where A (m × k) and B (n × k)
//! are row-major and share the inner dimension k. Other products are formed by transposing an
//! operand first.
//!
//! Speed: cache-blocked in the GotoBLAS style. Blocks of A and B are packed into contiguous
//! micro-panels and an MR × NR tile of C stays in registers (AVX-512 FMA on x86_64, portable
//! autovectorized code elsewhere). Work is split over row/column blocks and, when C is small
//! but k is long (weight gradients), over k as well.
//!
//! Precision (all f32): each register tile accumulates at most KC products (fused multiply-add,
//! one rounding each), then is added into a compensated accumulator (sum + exact rounding error,
//! see `rlf_common::fsum`). The rounding error is therefore bounded by KC instead of growing with
//! k, which matters when k is the batch size (tens of thousands of samples).

use rayon::prelude::*;
use rlf_common::fsum::{CompSum, sum as precise_sum, two_sum};
use std::cell::RefCell;

const MR: usize = 8;
const NR: usize = 32;
const KC: usize = 128;
const MC: usize = 64;
const NC: usize = 128;
/// Below this many multiply-adds, threading costs more than it saves
const PAR_THRESHOLD: usize = 1 << 18;
/// When splitting over k, each split covers at least this many k
const MIN_K_SPLIT: usize = 1024;

#[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
#[inline(always)]
fn fmadd(a: f32, b: f32, c: f32) -> f32 {
    #[cfg(target_feature = "fma")]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(target_feature = "fma"))]
    {
        a * b + c
    }
}

type Tile = [[f32; NR]; MR];

/// tile = Σ_p ap[p] ⊗ bp[p] over kc steps. ap is (kc × MR), bp is (kc × NR), both contiguous.
#[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
#[inline(always)]
fn kernel(kc: usize, ap: &[f32], bp: &[f32], tile: &mut Tile) {
    use std::arch::x86_64::*;
    assert!(ap.len() >= kc * MR && bp.len() >= kc * NR);
    // SAFETY: avx512f is enabled at compile time, and the asserts above bound every load
    unsafe {
        let mut c = [[_mm512_setzero_ps(); 2]; MR];
        let (a, b) = (ap.as_ptr(), bp.as_ptr());
        for p in 0..kc {
            let b0 = _mm512_loadu_ps(b.add(p * NR));
            let b1 = _mm512_loadu_ps(b.add(p * NR + 16));
            for i in 0..MR {
                let av = _mm512_set1_ps(*a.add(p * MR + i));
                c[i][0] = _mm512_fmadd_ps(av, b0, c[i][0]);
                c[i][1] = _mm512_fmadd_ps(av, b1, c[i][1]);
            }
        }
        for i in 0..MR {
            _mm512_storeu_ps(tile[i].as_mut_ptr(), c[i][0]);
            _mm512_storeu_ps(tile[i].as_mut_ptr().add(16), c[i][1]);
        }
    }
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
#[inline(always)]
fn kernel(kc: usize, ap: &[f32], bp: &[f32], tile: &mut Tile) {
    let mut c = [[0.0f32; NR]; MR];
    for (a, b) in ap.chunks_exact(MR).zip(bp.chunks_exact(NR)).take(kc) {
        for i in 0..MR {
            for j in 0..NR {
                c[i][j] = fmadd(a[i], b[j], c[i][j]);
            }
        }
    }
    *tile = c;
}

/// Copies rows [r0, r0 + rows) × cols [p0, p0 + kc) of a row-major matrix (stride k) into
/// micro-panels of W rows each, laid out [panel][p][W], zero-padding the last panel.
fn pack<const W: usize>(src: &[f32], k: usize, r0: usize, rows: usize, p0: usize, kc: usize, dst: &mut Vec<f32>) {
    let panels = rows.div_ceil(W);
    dst.clear();
    dst.resize(panels * kc * W, 0.0);
    for pn in 0..panels {
        let out = &mut dst[pn * kc * W..(pn + 1) * kc * W];
        for w in 0..W.min(rows - pn * W) {
            let row = &src[(r0 + pn * W + w) * k + p0..][..kc];
            for (p, &v) in row.iter().enumerate() {
                out[p * W + w] = v;
            }
        }
    }
}

#[derive(Default)]
struct Scratch {
    ap: Vec<f32>,
    bp: Vec<f32>,
    acc: Vec<f32>,
    comp: Vec<f32>,
}

thread_local! {
    static SCRATCH: RefCell<Scratch> = RefCell::new(Scratch::default());
}

/// Σ over k in [k0, k1) of the (mc × nc) block of C at (i0, j0), into `acc` + `comp` (mc × nc)
fn block(a: &[f32], b: &[f32], k: usize, i0: usize, mc: usize, j0: usize, nc: usize, k0: usize, k1: usize, s: &mut Scratch) {
    s.acc.clear();
    s.acc.resize(mc * nc, 0.0);
    s.comp.clear();
    s.comp.resize(mc * nc, 0.0);
    let mut tile: Tile = [[0.0; NR]; MR];
    let mut p0 = k0;
    while p0 < k1 {
        let kc = KC.min(k1 - p0);
        pack::<MR>(a, k, i0, mc, p0, kc, &mut s.ap);
        pack::<NR>(b, k, j0, nc, p0, kc, &mut s.bp);
        for jr in 0..nc.div_ceil(NR) {
            let bp = &s.bp[jr * kc * NR..(jr + 1) * kc * NR];
            let nr = NR.min(nc - jr * NR);
            for ir in 0..mc.div_ceil(MR) {
                let ap = &s.ap[ir * kc * MR..(ir + 1) * kc * MR];
                kernel(kc, ap, bp, &mut tile);
                let mr = MR.min(mc - ir * MR);
                for i in 0..mr {
                    let o = (ir * MR + i) * nc + jr * NR;
                    let (acc, comp) = (&mut s.acc[o..o + nr], &mut s.comp[o..o + nr]);
                    for ((a, c), &t) in acc.iter_mut().zip(comp.iter_mut()).zip(&tile[i][..nr]) {
                        // Same double-word update as CompSum::add
                        let (sum, err) = two_sum(*a, t);
                        (*a, *c) = two_sum(sum, err + *c);
                    }
                }
            }
        }
        p0 += kc;
    }
}

/// Pointer to C shared between tasks that write disjoint blocks of it
#[derive(Clone, Copy)]
struct SharedMut(*mut f32);
// SAFETY: every task writes a distinct (row block, column block) region
unsafe impl Send for SharedMut {}
unsafe impl Sync for SharedMut {}

/// C (m × n) = A (m × k) · Bᵀ, with B given as (n × k). Optionally adds `bias` (length n) to every
/// row, and adds to the existing C instead of overwriting it when `accumulate` is set.
pub fn gemm_nt(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize, bias: Option<&[f32]>, accumulate: bool) {
    assert_eq!(a.len(), m * k, "A shape");
    assert_eq!(b.len(), n * k, "B shape");
    assert_eq!(c.len(), m * n, "C shape");
    if let Some(bias) = bias {
        assert_eq!(bias.len(), n, "bias shape");
    }
    if m == 0 || n == 0 {
        return;
    }

    let (mb, nb) = (m.div_ceil(MC), n.div_ceil(NC));
    let parallel = m * n * k >= PAR_THRESHOLD;
    let threads = if parallel { rayon::current_num_threads() } else { 1 };
    // Few C blocks but a long k: split k too, so every thread has work
    let ks = if mb * nb < 2 * threads { (2 * threads).div_ceil(mb * nb).min(k / MIN_K_SPLIT).max(1) } else { 1 };
    let k_chunk = k.div_ceil(ks);

    // Folds bias and the old C into the compensated total, then rounds once
    let finish = |dst: &mut f32, j: usize, mut v: CompSum| {
        if let Some(bias) = bias {
            v.add(bias[j]);
        }
        if accumulate {
            v.add(*dst);
        }
        *dst = v.value();
    };

    if ks == 1 {
        let c_ptr = SharedMut(c.as_mut_ptr());
        let task = |t: usize| {
            let (bi, bj) = (t / nb, t % nb);
            let (i0, j0) = (bi * MC, bj * NC);
            let (mc, nc) = (MC.min(m - i0), NC.min(n - j0));
            SCRATCH.with_borrow_mut(|s| {
                block(a, b, k, i0, mc, j0, nc, 0, k, s);
                for i in 0..mc {
                    // SAFETY: rows i0..i0+mc × cols j0..j0+nc belong to this task only, and are in bounds
                    let row = unsafe { std::slice::from_raw_parts_mut({ c_ptr }.0.add((i0 + i) * n + j0), nc) };
                    for (j, dst) in row.iter_mut().enumerate() {
                        finish(dst, j0 + j, CompSum { sum: s.acc[i * nc + j], comp: s.comp[i * nc + j] });
                    }
                }
            });
        };
        if parallel {
            (0..mb * nb).into_par_iter().for_each(task);
        } else {
            (0..mb * nb).for_each(task);
        }
    } else {
        // Each (block, k split) task returns its compensated partial sums, merged per block
        let partials: Vec<Vec<CompSum>> = (0..mb * nb * ks)
            .into_par_iter()
            .map(|t| {
                let (blk, sp) = (t / ks, t % ks);
                let (bi, bj) = (blk / nb, blk % nb);
                let (i0, j0) = (bi * MC, bj * NC);
                let (mc, nc) = (MC.min(m - i0), NC.min(n - j0));
                let (k0, k1) = (sp * k_chunk, ((sp + 1) * k_chunk).min(k));
                SCRATCH.with_borrow_mut(|s| {
                    block(a, b, k, i0, mc, j0, nc, k0, k1.max(k0), s);
                    s.acc.iter().zip(&s.comp).map(|(&sum, &comp)| CompSum { sum, comp }).collect()
                })
            })
            .collect();
        for blk in 0..mb * nb {
            let (bi, bj) = (blk / nb, blk % nb);
            let (i0, j0) = (bi * MC, bj * NC);
            let (mc, nc) = (MC.min(m - i0), NC.min(n - j0));
            let parts = &partials[blk * ks..(blk + 1) * ks];
            for i in 0..mc {
                for j in 0..nc {
                    let mut v = CompSum::default();
                    for p in parts {
                        v.add_comp(p[i * nc + j]);
                    }
                    finish(&mut c[(i0 + i) * n + j0 + j], j0 + j, v);
                }
            }
        }
    }
}

/// dst (cols × rows) = srcᵀ, src is (rows × cols)
pub fn transpose(src: &[f32], dst: &mut [f32], rows: usize, cols: usize) {
    assert_eq!(src.len(), rows * cols);
    assert_eq!(dst.len(), rows * cols);
    const TB: usize = 32;
    // Each task fills TB rows of dst (= TB columns of src)
    let work = |(blk, d): (usize, &mut [f32])| {
        let c0 = blk * TB;
        let nc = d.len() / rows;
        for r0 in (0..rows).step_by(TB) {
            let r1 = (r0 + TB).min(rows);
            for c in 0..nc {
                for r in r0..r1 {
                    d[c * rows + r] = src[r * cols + c0 + c];
                }
            }
        }
    };
    if rows * cols < PAR_THRESHOLD {
        dst.chunks_mut(TB * rows).enumerate().for_each(work);
    } else {
        dst.par_chunks_mut(TB * rows).enumerate().for_each(work);
    }
}

/// out[i] = sum of row i of `a` (rows × cols), accumulated like `gemm_nt`
pub fn row_sums(a: &[f32], rows: usize, cols: usize, out: &mut [f32], accumulate: bool) {
    assert_eq!(a.len(), rows * cols);
    assert_eq!(out.len(), rows);
    let work = |(i, o): (usize, &mut f32)| {
        let s = precise_sum(&a[i * cols..(i + 1) * cols]);
        *o = if accumulate { *o + s } else { s };
    };
    if rows * cols < PAR_THRESHOLD {
        out.iter_mut().enumerate().for_each(work);
    } else {
        out.par_iter_mut().enumerate().for_each(work);
    }
}
