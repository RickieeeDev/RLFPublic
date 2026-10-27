//! GPU kernels against exact references and the CPU backend.
//!
//! f64 appears here only as the yardstick for measuring f32 error. Tests print a note and pass
//! when no CUDA GPU is available.

use rlf_common::Rng;
use rlf_cuda::ops::{self, GpuAdam, Layout, Scratch};
use rlf_cuda::{DeviceBuffer, Gpu, GpuMlp};
use rlf_nn::{Activation, Adam, Mlp, Workspace, init};
use std::sync::Arc;

fn gpu() -> Option<Arc<Gpu>> {
    match Gpu::new(0) {
        Ok(g) => Some(g),
        Err(e) => {
            println!("skipping: no CUDA GPU ({e})");
            None
        }
    }
}

fn rand_vec(rng: &mut Rng, n: usize, scale: f32) -> Vec<f32> {
    (0..n).map(|_| rng.range_f32(-scale, scale)).collect()
}

/// Logical A'(r, p) and B'(p, c) for each layout
fn a_at(layout: Layout, a: &[f32], m: usize, k: usize, r: usize, p: usize) -> f32 {
    match layout {
        Layout::Nt | Layout::Nn => a[r * k + p],
        Layout::Tn | Layout::Tt => a[p * m + r],
    }
}
fn b_at(layout: Layout, b: &[f32], n: usize, k: usize, p: usize, c: usize) -> f32 {
    match layout {
        Layout::Nt | Layout::Tt => b[c * k + p],
        Layout::Nn | Layout::Tn => b[p * n + c],
    }
}

fn check_gemm(g: &Arc<Gpu>, s: &mut Scratch, layout: Layout, m: usize, n: usize, k: usize, use_bias: bool, accumulate: bool, rng: &mut Rng) {
    let a = rand_vec(rng, m * k, 1.0);
    let b = rand_vec(rng, n * k, 1.0);
    let bias = rand_vec(rng, n, 1.0);
    let c0 = rand_vec(rng, m * n, 1.0);
    let (da, db, dbias) = (DeviceBuffer::from_slice(g, &a), DeviceBuffer::from_slice(g, &b), DeviceBuffer::from_slice(g, &bias));
    let dc = DeviceBuffer::from_slice(g, &c0);
    ops::gemm(g, s, layout, m, n, k, da.ptr(), db.ptr(), dc.ptr(), use_bias.then(|| dbias.ptr()), accumulate, Activation::Identity);
    let c = dc.to_vec();
    for r in 0..m {
        for col in 0..n {
            let (mut want, mut scale) = (0.0f64, 0.0f64);
            for p in 0..k {
                let t = a_at(layout, &a, m, k, r, p) as f64 * b_at(layout, &b, n, k, p, col) as f64;
                want += t;
                scale += t.abs();
            }
            if use_bias {
                want += bias[col] as f64;
                scale += (bias[col] as f64).abs();
            }
            if accumulate {
                want += c0[r * n + col] as f64;
                scale += (c0[r * n + col] as f64).abs();
            }
            let err = (c[r * n + col] as f64 - want).abs();
            assert!(
                err <= 4.0 * f32::EPSILON as f64 * scale.max(1e-30),
                "{layout:?} {m}x{n}x{k} bias={use_bias} acc={accumulate} at ({r},{col}): got {}, want {want}, err {err:e}",
                c[r * n + col]
            );
        }
    }
}

#[test]
fn gemm_all_layouts_match_f64_reference() {
    let Some(g) = gpu() else { return };
    println!("GPU: {} ({} SMs)", g.name, g.sm_count);
    let mut s = Scratch::new(&g);
    let mut rng = Rng::new(1);
    // Edge sizes, multi-block grids, and shapes that trigger the split-k path
    let shapes = [(1, 1, 1), (3, 5, 7), (17, 13, 33), (128, 64, 16), (129, 65, 17), (300, 200, 129), (8, 8, 5000), (70, 33, 20000)];
    for layout in [Layout::Nt, Layout::Nn, Layout::Tn, Layout::Tt] {
        for &(m, n, k) in &shapes {
            for (bias, acc) in [(false, false), (true, false), (true, true)] {
                check_gemm(&g, &mut s, layout, m, n, k, bias, acc, &mut rng);
            }
        }
    }
}

/// GEMMs must reproduce their summation exactly: per output, ordered FP32 FMAs over chunks of
/// kc products (the smallest power of two >= 16 with kc^2 >= k), each chunk added to a plain f32
/// running sum, then bias and old C added as a double word. Includes short pipelines, tails,
/// misaligned slices, and bias + accumulation rounding.
#[test]
fn gemm_preserves_ordered_f32_bits() {
    let Some(g) = gpu() else { return };
    let mut scratch = Scratch::new(&g);
    let mut rng = Rng::new(43);
    // k < 512 keeps these on the unsplit path, independent of the GPU's SM count.
    let shapes = [(1, 1, 0), (3, 5, 1), (17, 13, 15), (17, 13, 16), (129, 65, 17), (35, 36, 32),
        (129, 65, 47), (129, 65, 48), (129, 65, 49), (19, 16, 127), (129, 65, 128), (33, 1024, 129),
        (33, 65, 255), (33, 65, 256), (67, 132, 257), (33, 65, 511),
        // Aligned Tn async staging: one tile, partial next tile, buffer reuse, and fold tails.
        (4, 4, 1), (128, 64, 16), (132, 68, 17), (132, 68, 49), (132, 132, 257)];
    let guard = f32::from_bits(0x4a55aa55);
    for layout in [Layout::Nt, Layout::Nn, Layout::Tn, Layout::Tt] {
        for (m, n, k) in shapes {
            let a = rand_vec(&mut rng, m * k, 1.0);
            let b = rand_vec(&mut rng, n * k, 1.0);
            let bias = rand_vec(&mut rng, n, 0.1);
            let c0 = rand_vec(&mut rng, m * n, 0.1);
            let mut kc = 16;
            while kc * kc < k {
                kc *= 2;
            }
            let mut want = Vec::with_capacity(m * n);
            for r in 0..m {
                for col in 0..n {
                    let (mut hi, mut acc) = (0.0f32, 0.0f32);
                    for p in 0..k {
                        acc = a_at(layout, &a, m, k, r, p).mul_add(b_at(layout, &b, n, k, p, col), acc);
                        if (p + 1) % kc == 0 {
                            hi += acc;
                            acc = 0.0;
                        }
                    }
                    let mut sum = rlf_common::CompSum { sum: hi + acc, comp: 0.0 };
                    sum.add(bias[col]);
                    sum.add(c0[r * n + col]);
                    want.push(sum.value().to_bits());
                }
            }
            for offset in [0, 1] {
                let upload = |data: &[f32]| {
                    let mut padded = vec![guard; offset];
                    padded.extend_from_slice(data);
                    padded.extend_from_slice(&[guard; 4]);
                    DeviceBuffer::from_slice(&g, &padded)
                };
                let (da, db, dc, dbias) = (upload(&a), upload(&b), upload(&c0), upload(&bias));
                ops::gemm(&g, &mut scratch, layout, m, n, k, da.at(offset), db.at(offset), dc.at(offset), Some(dbias.at(offset)), true, Activation::Identity);
                let got = dc.to_vec();
                for (i, (&actual, &expected)) in got[offset..offset + m * n].iter().zip(&want).enumerate() {
                    assert_eq!(actual.to_bits(), expected, "{layout:?} {m}x{n}x{k}, offset {offset}, output {i}");
                }
                assert!(got[..offset].iter().chain(&got[offset + m * n..]).all(|v| v.to_bits() == guard.to_bits()), "output guard overwritten");
            }
        }
    }
}

/// Check both direct-copy and original register-staged Tn against ordered CPU arithmetic.
/// Includes split-K reduction, not just dispatch or agreement between two device paths.
/// Run with RLF_GEMM_WIDE=0/1/2 to exercise every async kernel's thread geometry.
#[test]
fn tn_async_staging_matches_register_staging_bits() {
    let Some(g) = gpu() else { return };
    let mut scratch = Scratch::new(&g);
    let mut rng = Rng::new(53);
    let guard = f32::from_bits(0x4a55aa55);
    let upload = |data: &[f32], offset: usize| {
        let mut padded = vec![guard; offset];
        padded.extend_from_slice(data);
        padded.extend_from_slice(&[guard; 4]);
        DeviceBuffer::from_slice(&g, &padded)
    };
    let shapes = [
        (4, 4, 0), (4, 4, 1), (4, 4, 15), (128, 64, 16),
        (132, 68, 17), (132, 132, 31), (132, 68, 48), (132, 68, 49),
        (132, 132, 257), (12, 20, 8193),
        // Non-vector row strides must retain the scalar/register fallback.
        (131, 68, 49), (132, 67, 49), (13, 19, 8193),
    ];
    for (m, n, k) in shapes {
        let a = rand_vec(&mut rng, m * k, 1.0);
        let b = rand_vec(&mut rng, n * k, 1.0);
        let bias_host = rand_vec(&mut rng, n, 0.1);
        let bias = DeviceBuffer::from_slice(&g, &bias_host);
        let c0 = rand_vec(&mut rng, m * n, 0.1);
        // Long cases deliberately occupy one output tile for all three geometries, so
        // their split count depends only on SM count, not the tile-selection environment.
        let k_chunk = if k < 512 {
            k.max(1)
        } else {
            assert!(m <= 128 && n <= 64);
            let requested_splits = (8 * g.sm_count as usize).max(k.div_ceil(4096)).min(k / 256).max(1);
            k.div_ceil(requested_splits).div_ceil(16) * 16
        };
        let splits = k.div_ceil(k_chunk).max(1);
        let mut kc = 16;
        while kc * kc < k_chunk.min(k) {
            kc *= 2;
        }
        let mut want = Vec::with_capacity(m * n);
        for r in 0..m {
            for col in 0..n {
                let mut sum = rlf_common::CompSum::default();
                for split in 0..splits {
                    let begin = split * k_chunk;
                    let end = (begin + k_chunk).min(k);
                    let padded_end = begin + (end - begin).div_ceil(16) * 16;
                    let (mut hi, mut acc) = (0.0f32, 0.0f32);
                    for p in begin..padded_end {
                        let (av, bv) = if p < end { (a[p * m + r], b[p * n + col]) } else { (0.0, 0.0) };
                        acc = av.mul_add(bv, acc);
                        if (p - begin + 1) % kc == 0 {
                            hi += acc;
                            acc = 0.0;
                        }
                    }
                    let partial = hi + acc;
                    if splits == 1 {
                        sum = rlf_common::CompSum { sum: partial, comp: 0.0 };
                    } else {
                        sum.add(partial);
                    }
                }
                sum.add(bias_host[col]);
                sum.add(c0[r * n + col]);
                want.push(sum.value().to_bits());
            }
        }
        let (reference_a, reference_b, reference_c) = (upload(&a, 1), upload(&b, 1), upload(&c0, 1));
        ops::gemm(&g, &mut scratch, Layout::Tn, m, n, k, reference_a.at(1), reference_b.at(1),
            reference_c.at(1), Some(bias.ptr()), true, Activation::Identity);
        let reference = reference_c.to_vec();
        for (i, (&actual, &expected)) in reference[1..1 + m * n].iter().zip(&want).enumerate() {
            assert_eq!(actual.to_bits(), expected, "ordered CPU Tn {m}x{n}x{k}, split count {splits}, output {i}");
        }
        for (a_offset, b_offset) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
            let (da, db, dc) = (upload(&a, a_offset), upload(&b, b_offset), upload(&c0, 1));
            ops::gemm(&g, &mut scratch, Layout::Tn, m, n, k, da.at(a_offset), db.at(b_offset),
                dc.at(1), Some(bias.ptr()), true, Activation::Identity);
            let got = dc.to_vec();
            for (i, (actual, expected)) in got.iter().zip(&reference).enumerate() {
                assert_eq!(actual.to_bits(), expected.to_bits(),
                    "Tn {m}x{n}x{k}, operand offsets ({a_offset},{b_offset}), element {i}");
            }
            assert!(got[..1].iter().chain(&got[1 + m * n..]).all(|v| v.to_bits() == guard.to_bits()),
                "Tn output guard overwritten");
        }
    }
}

/// Check training-sized matrices against FP64, including all-positive sums and transposition
/// tails. The tolerance is the same as the small GEMM tests.
#[test]
fn large_short_k_gemms_match_f64_reference() {
    let Some(g) = gpu() else { return };
    let mut scratch = Scratch::new(&g);
    let mut rng = Rng::new(47);
    for layout in [Layout::Nt, Layout::Nn] {
        for &(m, n, k, positive) in &[(8192, 128, 128, false), (8193, 131, 129, false), (8192, 128, 1024, true), (8192, 128, 1024, false)] {
            let a: Vec<f32> = (0..m * k).map(|_| if positive { rng.range_f32(0.5, 1.5) } else { rng.range_f32(-1.0, 1.0) }).collect();
            let b: Vec<f32> = (0..n * k).map(|_| if positive { rng.range_f32(0.5, 1.5) } else { rng.range_f32(-1.0, 1.0) }).collect();
            let bias = rand_vec(&mut rng, n, 0.1);
            let (da, db, dbias) = (DeviceBuffer::from_slice(&g, &a), DeviceBuffer::from_slice(&g, &b), DeviceBuffer::from_slice(&g, &bias));
            let c = DeviceBuffer::<f32>::zeros(&g, m * n);
            ops::gemm(&g, &mut scratch, layout, m, n, k, da.ptr(), db.ptr(), c.ptr(), Some(dbias.ptr()), false, Activation::Identity);
            let first = c.to_vec();
            ops::gemm(&g, &mut scratch, layout, m, n, k, da.ptr(), db.ptr(), c.ptr(), Some(dbias.ptr()), false, Activation::Identity);
            assert!(first.iter().zip(c.to_vec()).all(|(a, b)| a.to_bits() == b.to_bits()), "{layout:?}: repeated GEMM differs");
            for r in [0, 1, 31, 32, 63, 127, 128, m / 2, m - 2, m - 1] {
                for col in 0..n {
                    let (mut want, mut scale) = (bias[col] as f64, (bias[col] as f64).abs());
                    for p in 0..k {
                        let term = a_at(layout, &a, m, k, r, p) as f64 * b_at(layout, &b, n, k, p, col) as f64;
                        want += term;
                        scale += term.abs();
                    }
                    let error = (first[r * n + col] as f64 - want).abs();
                    assert!(error <= 4.0 * f32::EPSILON as f64 * scale.max(1e-30), "{layout:?} {m}x{n}x{k} positive={positive} ({r},{col}): {error:e}, scale {scale:e}");
                }
            }
        }
    }
}

#[test]
fn large_mlp_forward_and_backward_match_cpu() {
    let Some(g) = gpu() else { return };
    let mut rng = Rng::new(49);
    let batch = 8192;
    let mlp = random_mlp(&mut rng, &[128, 256, 128], Activation::LeakyRelu(0.01), Activation::Identity);
    let x = rand_vec(&mut rng, batch * 128, 1.0);
    let d = rand_vec(&mut rng, batch * 128, 0.01);
    let mut ws = Workspace::default();
    let cpu = mlp.forward(&x, batch, &mut ws).to_vec();
    let mut cpu_grads = vec![0.0; mlp.num_params()];
    mlp.backward(&mut ws, &d, &mut cpu_grads, false, false);
    let mut gm = GpuMlp::from_cpu(&g, &mlp);
    let (dx, dd) = (DeviceBuffer::from_slice(&g, &x), DeviceBuffer::from_slice(&g, &d));
    let got = gm.forward(&dx, batch).to_vec();
    let mut grads = DeviceBuffer::zeros(&g, gm.num_params());
    gm.backward(&dd, &mut grads, false);
    let (eo, eg) = (max_rel(&got, &cpu), max_rel(&grads.to_vec(), &cpu_grads));
    println!("large MLP: output error {eo:e}, gradient error {eg:e}");
    assert!(eo < 1e-5 && eg < 1e-5, "large MLP disagrees with CPU: output {eo:e}, gradients {eg:e}");
}

#[test]
fn large_gemm_graph_capture_and_thread_cleanup() {
    let Some(g) = gpu() else { return };
    let mut rng = Rng::new(51);
    let (m, n, k) = (8192, 128, 1024);
    let a = DeviceBuffer::from_slice(&g, &rand_vec(&mut rng, m * k, 1.0));
    let b = DeviceBuffer::from_slice(&g, &rand_vec(&mut rng, k * n, 1.0));
    let c = DeviceBuffer::<f32>::zeros(&g, m * n);
    let sums = DeviceBuffer::<f32>::zeros(&g, n);
    for _ in 0..3 {
        std::thread::scope(|scope| scope.spawn(|| {
            let mut scratch = Scratch::new(&g);
            let ep = ops::Epilogue { col_sums: Some((sums.ptr(), false)), ..Default::default() };
            ops::gemm_ex(&g, &mut scratch, Layout::Nn, m, n, k, a.ptr(), b.ptr(), c.ptr(), None, false, Activation::Identity, ep);
            g.sync();
            let graph = g.capture(|| ops::gemm_ex(&g, &mut scratch, Layout::Nn, m, n, k, a.ptr(), b.ptr(), c.ptr(), None, false, Activation::Identity, ep)).unwrap();
            graph.launch();
            let first = c.to_vec();
            graph.launch();
            assert!(first.iter().zip(c.to_vec()).all(|(a, b)| a.to_bits() == b.to_bits()));
        }).join().unwrap());
    }
    // The original thread/context remains usable after the worker streams and workspaces drop.
    assert!(c.to_vec().iter().all(|v| v.is_finite()));
}

#[test]
fn gemm_long_k_stays_precise() {
    let Some(g) = gpu() else { return };
    let mut s = Scratch::new(&g);
    let mut rng = Rng::new(3);
    let k = 400_000;
    let a: Vec<f32> = (0..k).map(|_| rng.range_f32(0.5, 1.5)).collect();
    let b: Vec<f32> = (0..k).map(|_| rng.range_f32(0.5, 1.5)).collect();
    let (da, db, dc) = (DeviceBuffer::from_slice(&g, &a), DeviceBuffer::from_slice(&g, &b), DeviceBuffer::<f32>::zeros(&g, 1));
    ops::gemm(&g, &mut s, Layout::Nt, 1, 1, k, da.ptr(), db.ptr(), dc.ptr(), None, false, Activation::Identity);
    let got = dc.to_vec()[0] as f64;
    let want: f64 = a.iter().zip(&b).map(|(&x, &y)| x as f64 * y as f64).sum();
    let rel = ((got - want) / want).abs();
    println!("GPU long-k rel err {rel:e}");
    assert!(rel <= f32::EPSILON as f64, "rel err {rel:e}");
}

fn random_mlp(rng: &mut Rng, dims: &[usize], hidden: Activation, out: Activation) -> Mlp {
    let mut mlp = Mlp::new(dims, hidden, out);
    init::init_orthogonal(&mut mlp, 2f32.sqrt(), 1.0, rng);
    for l in 0..mlp.num_layers() {
        let (_, br) = mlp.layer_ranges(l);
        for p in &mut mlp.params_mut()[br] {
            *p = rng.range_f32(-0.1, 0.1);
        }
    }
    mlp
}

fn max_rel(a: &[f32], b: &[f32]) -> f32 {
    let scale = b.iter().map(|v| v.abs()).fold(0.0, f32::max).max(1e-12);
    a.iter().zip(b).map(|(x, y)| (x - y).abs() / scale).fold(0.0, f32::max)
}

#[test]
fn mlp_matches_cpu_backend() {
    let Some(g) = gpu() else { return };
    let mut rng = Rng::new(5);
    for (hidden, out_act, batch) in [(Activation::Relu, Activation::Identity, 37), (Activation::LeakyRelu(0.01), Activation::Tanh, 300), (Activation::Tanh, Activation::Identity, 5000)] {
        let mlp = random_mlp(&mut rng, &[29, 128, 70, 9], hidden, out_act);
        let x = rand_vec(&mut rng, batch * 29, 1.0);
        let d = rand_vec(&mut rng, batch * 9, 1.0);

        let mut ws = Workspace::default();
        let cpu_out = mlp.forward(&x, batch, &mut ws).to_vec();
        let mut cpu_grads = vec![0.0; mlp.num_params()];
        let cpu_dx = mlp.backward(&mut ws, &d, &mut cpu_grads, false, true).unwrap().to_vec();

        let mut gm = GpuMlp::from_cpu(&g, &mlp);
        let dx = DeviceBuffer::from_slice(&g, &x);
        let gpu_out = gm.forward(&dx, batch).to_vec()[..batch * 9].to_vec();
        let dd = DeviceBuffer::from_slice(&g, &d);
        let mut grads = DeviceBuffer::zeros(&g, gm.num_params());
        // The input gradient (for a network feeding this one) comes with the parameter gradients
        let d_in = DeviceBuffer::<f32>::zeros(&g, batch * 29);
        gm.backward_ex(&dd, &mut grads, false, Some(rlf_cuda::InputGrad::Write(d_in.ptr())));
        let gpu_grads = grads.to_vec();

        let (eo, eg, ei) = (max_rel(&gpu_out, &cpu_out), max_rel(&gpu_grads, &cpu_grads), max_rel(&d_in.to_vec(), &cpu_dx));
        println!("{hidden:?}/{out_act:?} batch {batch}: output diff {eo:e}, grad diff {eg:e}, input grad diff {ei:e} (relative to max)");
        assert!(eo < 1e-5 && eg < 1e-5 && ei < 1e-5, "GPU and CPU disagree: out {eo:e}, grads {eg:e}, input grads {ei:e}");
    }
}

#[test]
fn backward_accumulate_and_determinism() {
    let Some(g) = gpu() else { return };
    let mut rng = Rng::new(6);
    let mlp = random_mlp(&mut rng, &[16, 64, 4], Activation::Relu, Activation::Identity);
    let x = rand_vec(&mut rng, 3000 * 16, 1.0);
    let d = rand_vec(&mut rng, 3000 * 4, 1.0);
    let mut gm = GpuMlp::from_cpu(&g, &mlp);
    let (dx, dd) = (DeviceBuffer::from_slice(&g, &x), DeviceBuffer::from_slice(&g, &d));
    let run = |gm: &mut GpuMlp| {
        let mut grads = DeviceBuffer::zeros(&g, gm.num_params());
        gm.forward(&dx, 3000);
        gm.backward(&dd, &mut grads, false);
        grads.to_vec()
    };
    let a = run(&mut gm);
    let b = run(&mut gm);
    assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()), "GPU backward is not deterministic");

    // Accumulating twice doubles the gradient
    let mut grads = DeviceBuffer::zeros(&g, gm.num_params());
    for i in 0..2 {
        gm.forward(&dx, 3000);
        gm.backward(&dd, &mut grads, i > 0);
    }
    let twice = grads.to_vec();
    assert!(max_rel(&twice, &a.iter().map(|v| 2.0 * v).collect::<Vec<_>>()) < 1e-6);
}

#[test]
fn adam_is_bit_identical_to_cpu() {
    let Some(g) = gpu() else { return };
    let mut rng = Rng::new(9);
    let n = 100_003;
    let mut p_cpu = rand_vec(&mut rng, n, 1.0);
    let mut p_gpu = DeviceBuffer::from_slice(&g, &p_cpu);
    let mut adam_cpu = Adam::new(n, 3e-4);
    let mut adam_gpu = GpuAdam::new(&g, n, 3e-4);
    for _ in 0..20 {
        let grads = rand_vec(&mut rng, n, 1.0);
        adam_cpu.step(&mut p_cpu, &grads);
        adam_gpu.step(&g, &mut p_gpu, &DeviceBuffer::from_slice(&g, &grads));
    }
    let got = p_gpu.to_vec();
    let mismatches = got.iter().zip(&p_cpu).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    assert_eq!(mismatches, 0, "{mismatches} of {n} params differ from the CPU Adam");
}

#[test]
fn norm_matches_cpu() {
    let Some(g) = gpu() else { return };
    let mut s = Scratch::new(&g);
    let mut rng = Rng::new(10);
    for n in [1, 1000, 1_000_003] {
        let x = rand_vec(&mut rng, n, 1.0);
        let want = rlf_nn::grad_norm(&x);
        let got = ops::norm(&g, &mut s, n, DeviceBuffer::from_slice(&g, &x).ptr());
        assert!((got - want).abs() <= 2.0 * f32::EPSILON * want, "n {n}: gpu {got}, cpu {want}");
    }
}

/// Worker threads that use the GPU and exit must not leak streams or break later work
#[test]
fn short_lived_threads_release_their_streams() {
    let Some(g) = gpu() else { return };
    let data: Vec<f32> = (0..1000).map(|i| i as f32).collect();
    for round in 0..200 {
        let g2 = g.clone();
        let d = data.clone();
        let got = std::thread::spawn(move || {
            let b = DeviceBuffer::from_slice(&g2, &d);
            let mut s = Scratch::new(&g2);
            ops::norm(&g2, &mut s, d.len(), b.ptr())
        })
        .join()
        .unwrap();
        assert!((got - rlf_nn::grad_norm(&data)).abs() <= 1e-3, "round {round}");
    }
    // The main thread still works afterwards
    let b = DeviceBuffer::from_slice(&g, &data);
    assert_eq!(b.to_vec(), data);
}

/// All three tile shapes (forced), all layouts, edge sizes, against the f64 reference
#[test]
fn gemm_narrow_and_wide_tiles_match_f64_reference() {
    let Some(g) = gpu() else { return };
    let mut s = Scratch::new(&g);
    let mut rng = Rng::new(21);
    // Env vars are process-wide: this test sets them for itself only, and resets them
    for wide in ["0", "1", "2"] {
        unsafe { std::env::set_var("RLF_GEMM_WIDE", wide) };
        for layout in [Layout::Nt, Layout::Nn, Layout::Tn, Layout::Tt] {
            for &(m, n, k) in &[(1, 1, 1), (129, 127, 33), (128, 128, 16), (200, 260, 300), (64, 130, 9000), (300, 90, 513)] {
                check_gemm(&g, &mut s, layout, m, n, k, true, false, &mut rng);
            }
        }
    }
    unsafe { std::env::remove_var("RLF_GEMM_WIDE") };
}

/// The fused derivative is bit-identical to act_backward after a plain GEMM; the fused column
/// sums match exact f64 sums. Covers both widths and the k-split path.
#[test]
fn gemm_fused_epilogue_matches_separate_passes() {
    let Some(g) = gpu() else { return };
    let mut s = Scratch::new(&g);
    let mut rng = Rng::new(22);
    for act in [Activation::Relu, Activation::LeakyRelu(0.01), Activation::Tanh] {
        // (m, n, k): wide + narrow, and a shape that takes the k-split path (few blocks, long k)
        for &(m, n, k) in &[(3000, 512, 300), (777, 90, 512), (64, 64, 20000)] {
            let a = rand_vec(&mut rng, m * k, 1.0);
            let b = rand_vec(&mut rng, k * n, 1.0);
            // y as an activation output: for relu/leaky the sign matters, for tanh |y| < 1
            let y: Vec<f32> = (0..m * n).map(|_| rng.range_f32(-0.99, 0.99)).collect();
            let (da, db, dy) = (DeviceBuffer::from_slice(&g, &a), DeviceBuffer::from_slice(&g, &b), DeviceBuffer::from_slice(&g, &y));

            let plain = DeviceBuffer::<f32>::zeros(&g, m * n);
            ops::gemm(&g, &mut s, Layout::Nn, m, n, k, da.ptr(), db.ptr(), plain.ptr(), None, false, Activation::Identity);
            ops::act_backward(&g, m * n, act, dy.ptr(), plain.ptr());
            let want = plain.to_vec();

            let fused = DeviceBuffer::<f32>::zeros(&g, m * n);
            let sums = DeviceBuffer::<f32>::zeros(&g, n);
            let ep = ops::Epilogue { grad_of: Some((dy.ptr(), act)), col_sums: Some((sums.ptr(), false)), ..Default::default() };
            ops::gemm_ex(&g, &mut s, Layout::Nn, m, n, k, da.ptr(), db.ptr(), fused.ptr(), None, false, Activation::Identity, ep);
            let got = fused.to_vec();
            let diff = got.iter().zip(&want).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
            assert_eq!(diff, 0, "{act:?} {m}x{n}x{k}: fused derivative differs in {diff} values");

            let sums = sums.to_vec();
            for c in 0..n {
                let (exact, scale): (f64, f64) = (0..m).map(|r| want[r * n + c] as f64).fold((0.0, 0.0), |(s, a), v| (s + v, a + v.abs()));
                assert!((sums[c] as f64 - exact).abs() <= 4.0 * f32::EPSILON as f64 * scale.max(1e-30), "{act:?} {m}x{n}x{k} col {c}: {} vs {exact}", sums[c]);
            }
        }
    }
}

/// The device-side clip + Adam path gives exactly the parameters of the host path
/// (norm download, host clip decision, scale, Adam), with and without clipping
#[test]
fn device_clip_and_adam_match_host_path_bit_for_bit() {
    let Some(g) = gpu() else { return };
    let mut rng = Rng::new(31);
    let n = 250_007;
    let p0 = rand_vec(&mut rng, n, 1.0);
    for max_norm in [1e9f32, 0.5] {
        let (mut pa, mut pb) = (DeviceBuffer::from_slice(&g, &p0), DeviceBuffer::from_slice(&g, &p0));
        let (mut aa, mut ab) = (GpuAdam::new(&g, n, 3e-4), GpuAdam::new(&g, n, 3e-4));
        let (mut sa, mut sb) = (Scratch::new(&g), Scratch::new(&g));
        let ctl = DeviceBuffer::<f32>::zeros(&g, ops::NORM_CTL);
        for _ in 0..5 {
            let grads = rand_vec(&mut rng, n, 1.0);
            // Host path
            let ga = DeviceBuffer::from_slice(&g, &grads);
            let norm = ops::norm(&g, &mut sa, n, ga.ptr());
            if norm > max_norm && norm.is_finite() {
                ops::scale(&g, n, max_norm / norm, ga.ptr());
            }
            aa.step(&g, &mut pa, &ga);
            // Device path
            let gb = DeviceBuffer::from_slice(&g, &grads);
            ops::norm_ctl(&g, &mut sb, n, gb.ptr(), max_norm, ctl.ptr());
            ab.step_ctl(&g, &mut pb, &gb, ctl.ptr());
            let c = ctl.to_vec();
            assert_eq!(c[0].to_bits(), norm.to_bits(), "norm differs");
        }
        let (a, b) = (pa.to_vec(), pb.to_vec());
        let diff = a.iter().zip(&b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
        assert_eq!(diff, 0, "max_norm {max_norm}: {diff} params differ");
    }
}

/// Loss stats left on the GPU equal the host-summed ones bit for bit
#[test]
fn device_loss_stats_match_host_sums() {
    let Some(g) = gpu() else { return };
    let mut rng = Rng::new(32);
    let (rows, n) = (5000, 90);
    let z = DeviceBuffer::from_slice(&g, &rand_vec(&mut rng, rows * n, 3.0));
    let act = DeviceBuffer::from_slice(&g, &(0..rows).map(|i| (i * 7 % n) as u32).collect::<Vec<u32>>());
    let old = DeviceBuffer::from_slice(&g, &rand_vec(&mut rng, rows, 1.0).iter().map(|v| v - 5.0).collect::<Vec<f32>>());
    let adv = DeviceBuffer::from_slice(&g, &rand_vec(&mut rng, rows, 2.0));
    let d = DeviceBuffer::<f32>::zeros(&g, rows * n);
    let mut s = Scratch::new(&g);
    let host = ops::ppo_policy_loss(&g, &mut s, rows, n, z.ptr(), act.ptr(), old.ptr(), adv.ptr(), 0.2, 0.01, d.ptr());
    let out = DeviceBuffer::<f32>::zeros(&g, ops::POLICY_STATS);
    ops::ppo_policy_loss_to(&g, &mut s, rows, n, z.ptr(), act.ptr(), old.ptr(), adv.ptr(), 0.2, 0.01, d.ptr(), out.ptr());
    let o = out.to_vec();
    let inv_m = 1.0 / rows as f32;
    let v = |k: usize| rlf_common::CompSum { sum: o[2 * k], comp: o[2 * k + 1] }.value() * inv_m;
    assert_eq!(v(0).to_bits(), host.surrogate.to_bits());
    assert_eq!(v(1).to_bits(), host.entropy.to_bits());
    assert_eq!(v(2).to_bits(), host.approx_kl.to_bits());
    assert_eq!(v(3).to_bits(), host.clip_frac.to_bits());
}
