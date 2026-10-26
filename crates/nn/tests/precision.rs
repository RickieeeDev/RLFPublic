//! Numerical tests: every kernel against an independent reference.
//!
//! The framework itself is f32 only. These tests compute the exact answers in f64 purely as a
//! yardstick: measuring an f32 result's error needs a reference that is more precise than it.

use rlf_common::Rng;
use rlf_nn::gemm::{gemm_nt, row_sums, transpose};
use rlf_nn::{Activation, Adam, Mlp, Workspace, init, io};

fn rand_vec(rng: &mut Rng, n: usize, scale: f32) -> Vec<f32> {
    (0..n).map(|_| rng.range_f32(-scale, scale)).collect()
}

/// Max error of `got` vs `want`, relative to the f64 sum of |a_p * b_p| (the condition scale of a dot product)
fn check_gemm(m: usize, n: usize, k: usize, use_bias: bool, accumulate: bool, rng: &mut Rng) {
    let a = rand_vec(rng, m * k, 1.0);
    let b = rand_vec(rng, n * k, 1.0);
    let bias = rand_vec(rng, n, 1.0);
    let init_c = rand_vec(rng, m * n, 1.0);
    let mut c = init_c.clone();
    gemm_nt(&a, &b, &mut c, m, n, k, use_bias.then_some(&bias[..]), accumulate);
    for i in 0..m {
        for j in 0..n {
            let mut want = 0.0f64;
            let mut scale = 0.0f64;
            for p in 0..k {
                let t = a[i * k + p] as f64 * b[j * k + p] as f64;
                want += t;
                scale += t.abs();
            }
            if use_bias {
                want += bias[j] as f64;
                scale += (bias[j] as f64).abs();
            }
            if accumulate {
                want += init_c[i * n + j] as f64;
                scale += (init_c[i * n + j] as f64).abs();
            }
            let err = (c[i * n + j] as f64 - want).abs();
            // Final f32 rounding of the result is up to 2^-24 relative; allow a few ulps of the scale
            assert!(err <= 4.0 * f32::EPSILON as f64 * scale.max(1e-30), "gemm {m}x{n}x{k} at ({i},{j}): got {}, want {want}, err {err:e}, scale {scale}", c[i * n + j]);
        }
    }
}

#[test]
fn gemm_matches_f64_reference() {
    let mut rng = Rng::new(1);
    let shapes = [(1, 1, 1), (1, 7, 3), (3, 5, 7), (4, 4, 16), (4, 4, 17), (5, 9, 15), (17, 13, 33), (64, 70, 300), (9, 6, 1000), (130, 66, 257)];
    for &(m, n, k) in &shapes {
        for (bias, acc) in [(false, false), (true, false), (false, true), (true, true)] {
            check_gemm(m, n, k, bias, acc, &mut rng);
        }
    }
}

#[test]
fn gemm_large_parallel() {
    let mut rng = Rng::new(2);
    check_gemm(257, 129, 513, true, false, &mut rng);
}

/// Long inner dimension (like a weight gradient over a big batch): the blocked f64 flush must keep
/// the error near one f32 rounding, where a plain sequential f32 sum would drift much further.
#[test]
fn gemm_long_k_stays_precise() {
    let mut rng = Rng::new(3);
    let k = 400_000;
    // Positive values so the sum grows large (worst case for naive f32 accumulation)
    let a: Vec<f32> = (0..k).map(|_| rng.range_f32(0.5, 1.5)).collect();
    let b: Vec<f32> = (0..k).map(|_| rng.range_f32(0.5, 1.5)).collect();
    let mut c = [0.0f32];
    gemm_nt(&a, &b, &mut c, 1, 1, k, None, false);
    let want: f64 = a.iter().zip(&b).map(|(&x, &y)| x as f64 * y as f64).sum();
    let naive: f32 = a.iter().zip(&b).fold(0.0f32, |s, (&x, &y)| s + x * y);
    let rel = ((c[0] as f64 - want) / want).abs();
    let naive_rel = ((naive as f64 - want) / want).abs();
    println!("blocked rel err {rel:e}, naive f32 rel err {naive_rel:e}");
    assert!(rel <= f32::EPSILON as f64, "rel err {rel:e}");
    assert!(rel * 10.0 < naive_rel, "blocked ({rel:e}) should beat naive f32 ({naive_rel:e}) by far");
}

#[test]
fn transpose_and_row_sums() {
    let mut rng = Rng::new(4);
    for &(r, c) in &[(1, 1), (3, 70), (33, 31), (500, 300)] {
        let src = rand_vec(&mut rng, r * c, 1.0);
        let mut dst = vec![0.0; r * c];
        transpose(&src, &mut dst, r, c);
        for i in 0..r {
            for j in 0..c {
                assert_eq!(dst[j * r + i], src[i * c + j]);
            }
        }
        let mut sums = vec![0.0; r];
        row_sums(&src, r, c, &mut sums, false);
        for i in 0..r {
            let want: f64 = src[i * c..(i + 1) * c].iter().map(|&x| x as f64).sum();
            assert!((sums[i] as f64 - want).abs() <= 4.0 * f32::EPSILON as f64 * c as f64);
        }
    }
}

// ---- f64 reference MLP ----

fn act_f64(a: Activation, z: f64) -> f64 {
    match a {
        Activation::Identity => z,
        Activation::Relu => z.max(0.0),
        Activation::LeakyRelu(s) => {
            if z < 0.0 {
                z * s as f64
            } else {
                z
            }
        }
        Activation::Tanh => z.tanh(),
    }
}

fn dact_f64(a: Activation, z: f64) -> f64 {
    match a {
        Activation::Identity => 1.0,
        Activation::Relu => (z > 0.0) as u8 as f64,
        Activation::LeakyRelu(s) => {
            if z < 0.0 {
                s as f64
            } else {
                1.0
            }
        }
        Activation::Tanh => 1.0 - z.tanh().powi(2),
    }
}

/// Forward + backward in f64 with the same parameter layout. Returns (outputs, grads).
fn reference(mlp: &Mlp, params: &[f64], x: &[f64], batch: usize, d_out: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let dims = mlp.dims();
    let n = dims.len() - 1;
    let act = |l: usize| if l + 1 == n { mlp.output_act } else { mlp.hidden_act };
    let mut zs: Vec<Vec<f64>> = Vec::new();
    let mut acts: Vec<Vec<f64>> = vec![x.to_vec()];
    for l in 0..n {
        let (i, o) = (dims[l], dims[l + 1]);
        let (wr, br) = mlp.layer_ranges(l);
        let (w, b) = (&params[wr], &params[br]);
        let mut z = vec![0.0; batch * o];
        for r in 0..batch {
            for j in 0..o {
                z[r * o + j] = b[j] + (0..i).map(|p| acts[l][r * i + p] * w[j * i + p]).sum::<f64>();
            }
        }
        acts.push(z.iter().map(|&v| act_f64(act(l), v)).collect());
        zs.push(z);
    }
    let mut grads = vec![0.0; params.len()];
    let mut d = d_out.to_vec();
    for l in (0..n).rev() {
        let (i, o) = (dims[l], dims[l + 1]);
        let (wr, br) = mlp.layer_ranges(l);
        for (dv, &z) in d.iter_mut().zip(&zs[l]) {
            *dv *= dact_f64(act(l), z);
        }
        for r in 0..batch {
            for j in 0..o {
                grads[br.start + j] += d[r * o + j];
                for p in 0..i {
                    grads[wr.start + j * i + p] += d[r * o + j] * acts[l][r * i + p];
                }
            }
        }
        let mut dprev = vec![0.0; batch * i];
        for r in 0..batch {
            for p in 0..i {
                dprev[r * i + p] = (0..o).map(|j| d[r * o + j] * params[wr.start + j * i + p]).sum();
            }
        }
        d = dprev;
    }
    (acts.pop().unwrap(), grads)
}

#[test]
fn mlp_forward_backward_match_f64_reference() {
    let mut rng = Rng::new(5);
    for (hidden, out_act) in [(Activation::Relu, Activation::Identity), (Activation::LeakyRelu(0.01), Activation::Tanh), (Activation::Tanh, Activation::Identity)] {
        let mut mlp = Mlp::new(&[13, 32, 17, 5], hidden, out_act);
        init::init_orthogonal(&mut mlp, 2f32.sqrt(), 1.0, &mut rng);
        // Nonzero biases so they are exercised too
        for l in 0..mlp.num_layers() {
            let (_, br) = mlp.layer_ranges(l);
            for p in &mut mlp.params_mut()[br] {
                *p = rng.range_f32(-0.1, 0.1);
            }
        }
        let batch = 37;
        let x = rand_vec(&mut rng, batch * 13, 1.0);
        let d_out = rand_vec(&mut rng, batch * 5, 1.0);

        let mut ws = Workspace::default();
        let out = mlp.forward(&x, batch, &mut ws).to_vec();
        let mut grads = vec![0.0; mlp.num_params()];
        mlp.backward(&mut ws, &d_out, &mut grads, false, false);

        let p64: Vec<f64> = mlp.params().iter().map(|&p| p as f64).collect();
        let x64: Vec<f64> = x.iter().map(|&v| v as f64).collect();
        let d64: Vec<f64> = d_out.iter().map(|&v| v as f64).collect();
        let (want_out, want_grads) = reference(&mlp, &p64, &x64, batch, &d64);

        let max_rel = |got: &[f32], want: &[f64]| {
            let scale = want.iter().map(|v| v.abs()).fold(0.0, f64::max).max(1e-12);
            got.iter().zip(want).map(|(&g, &w)| (g as f64 - w).abs() / scale).fold(0.0, f64::max)
        };
        let out_err = max_rel(&out, &want_out);
        let grad_err = max_rel(&grads, &want_grads);
        println!("{hidden:?}/{out_act:?}: output rel err {out_err:e}, grad rel err {grad_err:e}");
        assert!(out_err < 1e-5, "output err {out_err:e}");
        assert!(grad_err < 1e-5, "grad err {grad_err:e}");
    }
}

/// The f64 reference itself vs central finite differences of a scalar loss
#[test]
fn reference_matches_finite_differences() {
    let mut rng = Rng::new(6);
    let mut mlp = Mlp::new(&[4, 6, 3], Activation::Tanh, Activation::Identity);
    init::init_orthogonal(&mut mlp, 1.0, 1.0, &mut rng);
    let batch = 5;
    let x: Vec<f64> = (0..batch * 4).map(|_| rng.normal() as f64).collect();
    let w: Vec<f64> = (0..batch * 3).map(|_| rng.normal() as f64).collect();
    // loss = sum(out * w), so dLoss/dOut = w
    let p: Vec<f64> = mlp.params().iter().map(|&v| v as f64).collect();
    let (_, grads) = reference(&mlp, &p, &x, batch, &w);
    let loss = |p: &[f64]| reference(&mlp, p, &x, batch, &w).0.iter().zip(&w).map(|(o, w)| o * w).sum::<f64>();
    let h = 1e-6;
    for i in 0..p.len() {
        let mut pp = p.clone();
        pp[i] += h;
        let lp = loss(&pp);
        pp[i] -= 2.0 * h;
        let lm = loss(&pp);
        let fd = (lp - lm) / (2.0 * h);
        assert!((fd - grads[i]).abs() < 1e-7 * (1.0 + fd.abs()), "param {i}: fd {fd}, analytic {}", grads[i]);
    }
}

#[test]
fn backward_accumulate_sums_grads() {
    let mut rng = Rng::new(7);
    let mut mlp = Mlp::new(&[8, 16, 4], Activation::Relu, Activation::Identity);
    init::init_orthogonal(&mut mlp, 2f32.sqrt(), 1.0, &mut rng);
    let x = rand_vec(&mut rng, 20 * 8, 1.0);
    let d = rand_vec(&mut rng, 20 * 4, 1.0);
    let mut ws = Workspace::default();
    let mut full = vec![0.0; mlp.num_params()];
    mlp.forward(&x, 20, &mut ws);
    mlp.backward(&mut ws, &d, &mut full, false, false);
    let mut split = vec![0.0; mlp.num_params()];
    for (r0, r1) in [(0, 7), (7, 20)] {
        mlp.forward(&x[r0 * 8..r1 * 8], r1 - r0, &mut ws);
        mlp.backward(&mut ws, &d[r0 * 4..r1 * 4], &mut split, r0 > 0, false);
    }
    for (a, b) in full.iter().zip(&split) {
        assert!((a - b).abs() < 1e-5 * (1.0 + a.abs()));
    }
}

#[test]
fn orthogonal_init_is_orthogonal() {
    let mut rng = Rng::new(8);
    for &(r, c) in &[(16, 64), (64, 16), (32, 32)] {
        let mut w = vec![0.0; r * c];
        init::orthogonal(&mut w, r, c, 1.0, &mut rng);
        // Gram matrix of the shorter side must be identity
        let (n, len, at): (usize, usize, Box<dyn Fn(usize, usize) -> f64>) = if r <= c {
            (r, c, Box::new(|v, e| w[v * c + e] as f64))
        } else {
            (c, r, Box::new(|v, e| w[e * c + v] as f64))
        };
        for u in 0..n {
            for v in 0..n {
                let d: f64 = (0..len).map(|e| at(u, e) * at(v, e)).sum();
                let want = if u == v { 1.0 } else { 0.0 };
                assert!((d - want).abs() < 2e-6, "{r}x{c} gram[{u}][{v}] = {d}");
            }
        }
    }
}

#[test]
fn adam_matches_f64_formula() {
    let mut rng = Rng::new(9);
    let n = 50_000;
    let mut p = rand_vec(&mut rng, n, 1.0);
    let mut p64: Vec<f64> = p.iter().map(|&v| v as f64).collect();
    let (mut m64, mut v64) = (vec![0.0f64; n], vec![0.0f64; n]);
    let mut adam = Adam::new(n, 3e-4);
    for t in 1..=10 {
        let g = rand_vec(&mut rng, n, 1.0);
        adam.step(&mut p, &g);
        for i in 0..n {
            let gi = g[i] as f64;
            m64[i] = 0.9 * m64[i] + 0.1 * gi;
            v64[i] = 0.999 * v64[i] + 0.001 * gi * gi;
            let mh = m64[i] / (1.0 - 0.9f64.powi(t));
            let vh = v64[i] / (1.0 - 0.999f64.powi(t));
            p64[i] -= 3e-4 * mh / (vh.sqrt() + 1e-8);
        }
    }
    let max_err = p.iter().zip(&p64).map(|(&a, &b)| (a as f64 - b).abs()).fold(0.0, f64::max);
    assert!(max_err < 1e-6, "adam drift {max_err:e}");
}

#[test]
fn checkpoint_roundtrip_is_bit_exact() {
    let mut rng = Rng::new(10);
    let mut mlp = Mlp::new(&[7, 9, 3], Activation::LeakyRelu(0.05), Activation::Tanh);
    init::init_orthogonal(&mut mlp, 1.3, 0.01, &mut rng);
    let bytes = io::to_bytes(&mlp);
    let back = io::from_bytes(&bytes).unwrap();
    assert_eq!(back.dims(), mlp.dims());
    assert_eq!(back.hidden_act, mlp.hidden_act);
    assert_eq!(back.output_act, mlp.output_act);
    assert!(back.params().iter().zip(mlp.params()).all(|(a, b)| a.to_bits() == b.to_bits()));
    let mut corrupt = bytes.clone();
    corrupt[20] ^= 1;
    assert!(io::from_bytes(&corrupt).is_err());
}

/// A stacked network computes exactly the two networks in sequence, and splits back into them
#[test]
fn stack_runs_both_networks_and_splits_back() {
    let mut rng = Rng::new(31);
    let act = Activation::LeakyRelu(0.01);
    let mut trunk = Mlp::new(&[5, 8, 6], act, act);
    let mut head = Mlp::new(&[6, 7, 3], act, Activation::Identity);
    init::init_orthogonal(&mut trunk, 2f32.sqrt(), 2f32.sqrt(), &mut rng);
    init::init_orthogonal(&mut head, 2f32.sqrt(), 1.0, &mut rng);
    let x = rand_vec(&mut rng, 4 * 5, 1.0);
    let (mut w1, mut w2, mut w3) = (Workspace::default(), Workspace::default(), Workspace::default());
    let feats = trunk.forward(&x, 4, &mut w1).to_vec();
    let want = head.forward(&feats, 4, &mut w2).to_vec();
    let both = Mlp::stack(&trunk, &head);
    assert_eq!(both.dims(), &[5, 8, 6, 7, 3]);
    let got = both.forward(&x, 4, &mut w3);
    assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()));
    let (t2, h2) = both.split(2);
    assert_eq!((t2.dims(), t2.params()), (trunk.dims(), trunk.params()));
    assert_eq!((h2.dims(), h2.params()), (head.dims(), head.params()));
    assert_eq!((t2.output_act, h2.output_act), (act, Activation::Identity));
}
