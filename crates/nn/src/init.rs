//! Weight initialization.

use crate::Mlp;
use rlf_common::{CompSum, Rng};

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut s = CompSum::default();
    for (&x, &y) in a.iter().zip(b) {
        s.add(x * y);
    }
    s.value()
}

/// Fills a (rows × cols) matrix with a random (semi-)orthogonal matrix times `gain`: orthonormal
/// rows if rows <= cols, orthonormal columns otherwise. Gram-Schmidt runs twice ("twice is
/// enough"), which brings orthogonality to f32 rounding level.
pub fn orthogonal(w: &mut [f32], rows: usize, cols: usize, gain: f32, rng: &mut Rng) {
    assert_eq!(w.len(), rows * cols);
    // Build `small` orthonormal vectors of length `big`
    let (small, big) = if rows <= cols { (rows, cols) } else { (cols, rows) };
    let mut q: Vec<Vec<f32>> = Vec::with_capacity(small);
    for _ in 0..small {
        let mut v: Vec<f32> = (0..big).map(|_| rng.normal()).collect();
        for _pass in 0..2 {
            for u in &q {
                let d = dot(&v, u);
                v.iter_mut().zip(u).for_each(|(a, &b)| *a = (-d).mul_add(b, *a));
            }
        }
        let inv_norm = 1.0 / dot(&v, &v).sqrt();
        v.iter_mut().for_each(|a| *a *= inv_norm);
        q.push(v);
    }
    for r in 0..rows {
        for c in 0..cols {
            let val = if rows <= cols { q[r][c] } else { q[c][r] };
            w[r * cols + c] = val * gain;
        }
    }
}

/// Orthogonal weights (gain `hidden_gain` for hidden layers, `output_gain` for the last), zero biases.
/// Common choices: hidden √2 for ReLU, policy output 0.01, value output 1.
pub fn init_orthogonal(mlp: &mut Mlp, hidden_gain: f32, output_gain: f32, rng: &mut Rng) {
    let n = mlp.num_layers();
    for l in 0..n {
        let (rows, cols) = (mlp.dims()[l + 1], mlp.dims()[l]);
        let (wr, br) = mlp.layer_ranges(l);
        let gain = if l + 1 == n { output_gain } else { hidden_gain };
        let params = mlp.params_mut();
        orthogonal(&mut params[wr], rows, cols, gain, rng);
        params[br].fill(0.0);
    }
}
