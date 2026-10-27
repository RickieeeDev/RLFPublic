use rlf_cuda::{DeviceBuffer, Gpu, GpuAdam, Scratch, ops};

#[test]
fn rejected_gradient_preserves_optimizer_clock_and_state() {
    let gpu = match Gpu::new(0) {
        Ok(g) => g,
        Err(e) => return println!("skipping: no CUDA GPU ({e})"),
    };
    println!("GPU: {}", gpu.name);
    let original = [1.0f32, -2.0, 0.5];
    let mut params = DeviceBuffer::from_slice(&gpu, &original);
    let grads = DeviceBuffer::from_slice(&gpu, &[0.1f32, f32::NAN, -0.2]);
    let ctl = DeviceBuffer::<f32>::zeros(&gpu, ops::NORM_CTL);
    let mut scratch = Scratch::new(&gpu);
    let mut adam = GpuAdam::new(&gpu, original.len(), 1e-3);
    ops::norm_ctl(&gpu, &mut scratch, original.len(), grads.ptr(), 0.5, ctl.ptr());
    adam.step_ctl(&gpu, &mut params, &grads, ctl.ptr());
    let (m, v, steps) = adam.state();
    assert_eq!(params.to_vec(), original);
    assert!(m.iter().chain(&v).all(|&x| x == 0.0));
    assert_eq!(steps, 0, "a rejected update must not consume Adam bias correction");
    assert_eq!(adam.steps(), 0);
}

fn assert_bits(actual: &[f32], expected: &[f32]) {
    assert_bits_context(actual, expected, "");
}

fn assert_bits_context(actual: &[f32], expected: &[f32], context: &str) {
    assert_eq!(actual.len(), expected.len());
    for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "{context}: element {i}: {a:?} != {b:?}");
    }
}

#[derive(Clone, Copy, Debug)]
enum Path {
    Raw,
    Control,
    Fused,
}

fn update(path: Path, gpu: &Gpu, scratch: &mut Scratch, adam: &mut GpuAdam, params: &mut DeviceBuffer<f32>, grads: &DeviceBuffer<f32>, max_norm: f32, ctl: &DeviceBuffer<f32>) {
    match path {
        Path::Raw => adam.step(gpu, params, grads),
        Path::Control => {
            ops::norm_ctl(gpu, scratch, grads.len(), grads.ptr(), max_norm, ctl.ptr());
            adam.step_ctl(gpu, params, grads, ctl.ptr());
        }
        Path::Fused => adam.step_clipped(gpu, scratch, params, grads, max_norm, ctl.ptr()),
    }
}

#[test]
fn rejection_recovery_and_restore_preserve_nonzero_moments_on_every_path() {
    let gpu = match Gpu::new(0) {
        Ok(g) => g,
        Err(e) => return println!("skipping: no CUDA GPU ({e})"),
    };
    // More than the capped 1024 blocks' first scan pass, with a partial final warp.
    let n = 262_151;
    let original: Vec<_> = (0..n).map(|i| (i as f32 - 500.0) * 0.001).collect();
    let finite: Vec<_> = (0..n).map(|i| ((i % 17) as f32 - 8.0) * 0.13).collect();
    let good = DeviceBuffer::from_slice(&gpu, &finite);
    let ctl = DeviceBuffer::<f32>::zeros(&gpu, ops::NORM_CTL);
    let mut scratch = Scratch::new(&gpu);
    for path in [Path::Raw, Path::Control, Path::Fused] {
        let mut params = DeviceBuffer::from_slice(&gpu, &original);
        let mut adam = GpuAdam::new(&gpu, n, 1e-3);
        for _ in 0..3 {
            update(path, &gpu, &mut scratch, &mut adam, &mut params, &good, 0.5, &ctl);
        }
        let (m, v, t) = adam.state();
        assert_eq!(t, 3);
        assert!(m.iter().any(|&x| x != 0.0));
        assert!(v.iter().any(|&x| x != 0.0));
        let mut reference_params = DeviceBuffer::from_slice(&gpu, &params.to_vec());
        let mut reference = GpuAdam::new(&gpu, n, adam.lr);
        reference.set_state(&m, &v, t);
        assert_eq!(reference.steps(), t);
        // Restore the candidate too: rejecting a resumed update must not consume its clock.
        adam.set_state(&m, &v, t);
        // Invalid lanes span flag blocks, a later grid-stride pass, and the final tail.
        for (index, invalid) in [
            (0, f32::NAN), (256, f32::INFINITY), (65536, f32::NEG_INFINITY),
            (262144, f32::NAN), (n - 1, f32::NEG_INFINITY),
        ] {
            let before_params = params.to_vec();
            let before = adam.state();
            let mut bad = finite.clone();
            bad[index] = invalid;
            let bad = DeviceBuffer::from_slice(&gpu, &bad);
            update(path, &gpu, &mut scratch, &mut adam, &mut params, &bad, 0.5, &ctl);
            let after = adam.state();
            assert_bits(&params.to_vec(), &before_params);
            assert_bits(&after.0, &before.0);
            assert_bits(&after.1, &before.1);
            assert_eq!(after.2, before.2, "{path:?} consumed a rejected step");
            assert_eq!(adam.steps(), before.2);
            update(path, &gpu, &mut scratch, &mut adam, &mut params, &good, 0.5, &ctl);
            update(path, &gpu, &mut scratch, &mut reference, &mut reference_params, &good, 0.5, &ctl);
            let recovered = adam.state();
            let expected = reference.state();
            assert_bits(&params.to_vec(), &reference_params.to_vec());
            assert_bits(&recovered.0, &expected.0);
            assert_bits(&recovered.1, &expected.1);
            assert_eq!(recovered.2, expected.2);
        }
    }
}

#[test]
fn restored_clocks_and_fused_scalars_match_cpu_powi_bit_for_bit() {
    let gpu = match Gpu::new(0) {
        Ok(g) => g,
        Err(e) => return println!("skipping: no CUDA GPU ({e})"),
    };
    let original = [1.0f32, -2.0, 0.5, -0.0, 0.03125];
    let initial_m = [0.04f32, -0.02, 0.003, 0.0, -0.001];
    let initial_v = [0.03f32, 0.01, 0.005, 0.0, 0.002];
    let ctl = DeviceBuffer::<f32>::zeros(&gpu, ops::NORM_CTL);
    let mut scratch = Scratch::new(&gpu);
    let clocks = [
        0, 1, 2, 6, 14, 30, 62, 126, 254, 510, 1022, 2046, 4094, 65534,
        i32::MAX as u64 - 1, i32::MAX as u64, u32::MAX as u64, (1u64 << 53) + 7, u64::MAX - 4,
    ];
    for start in clocks {
        for (b1, b2) in [(0.9f32, 0.999f32), (0.8, 0.97), (f32::from_bits(0x3f7fffff), f32::from_bits(0x3f7ffffe))] {
            for max_norm in [0.25f32, f32::INFINITY] {
                let mut cpu = original;
                let (mut m, mut v) = (initial_m, initial_v);
                let mut params: Vec<_> = (0..3).map(|_| DeviceBuffer::from_slice(&gpu, &original)).collect();
                let mut optimizers: Vec<_> = (0..3).map(|_| {
                    let mut adam = GpuAdam::new(&gpu, original.len(), 3e-4);
                    adam.beta1 = b1;
                    adam.beta2 = b2;
                    adam.set_state(&m, &v, start);
                    adam
                }).collect();
                for offset in 1..=4 {
                    let grads = [0.3f32 * offset as f32, -0.2, 0.1, 0.0, -0.04];
                    let raw = DeviceBuffer::from_slice(&gpu, &grads);
                    let norm = ops::norm(&gpu, &mut scratch, grads.len(), raw.ptr());
                    let factor = if norm > max_norm { max_norm / norm } else { 1.0 };
                    let clipped = grads.map(|g| if factor == 1.0 { g } else { g * factor });
                    let clipped_gpu = DeviceBuffer::from_slice(&gpu, &clipped);
                    let exponent = (start + offset).min(i32::MAX as u64) as i32;
                    let step_size = 3e-4 / (1.0 - b1.powi(exponent));
                    let bc2_sqrt = (1.0 - b2.powi(exponent)).sqrt();
                    for i in 0..cpu.len() {
                        m[i] = (1.0 - b1).mul_add(clipped[i] - m[i], m[i]);
                        v[i] = (1.0 - b2).mul_add(clipped[i] * clipped[i] - v[i], v[i]);
                        cpu[i] -= step_size * m[i] / (v[i].sqrt() / bc2_sqrt + 1e-8);
                    }
                    for (i, path) in [Path::Raw, Path::Control, Path::Fused].into_iter().enumerate() {
                        let input = if i == 0 { &clipped_gpu } else { &raw };
                        update(path, &gpu, &mut scratch, &mut optimizers[i], &mut params[i], input, max_norm, &ctl);
                        let state = optimizers[i].state();
                        let context = format!("start={start} offset={offset} b1={b1:?}/{:08x} b2={b2:?}/{:08x} max_norm={max_norm:?} path={path:?}", b1.to_bits(), b2.to_bits());
                        assert_bits_context(&state.0, &m, &format!("{context} first moments"));
                        assert_bits_context(&state.1, &v, &format!("{context} second moments"));
                        assert_bits_context(&params[i].to_vec(), &cpu, &format!("{context} parameters"));
                        assert_eq!(state.2, start + offset, "{context}");
                        if i != 0 {
                            let control = ctl.to_vec();
                            assert_bits_context(&control, &[norm, factor, 1.0], &format!("{context} norm control"));
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn raw_and_fused_calls_share_one_restored_clock() {
    let gpu = match Gpu::new(0) {
        Ok(g) => g,
        Err(e) => return println!("skipping: no CUDA GPU ({e})"),
    };
    let mut params = DeviceBuffer::from_slice(&gpu, &[1.0f32, -0.5]);
    let mut reference_params = DeviceBuffer::from_slice(&gpu, &[1.0f32, -0.5]);
    let mut adam = GpuAdam::new(&gpu, 2, 1e-3);
    let mut reference = GpuAdam::new(&gpu, 2, 1e-3);
    adam.set_state(&[0.1, -0.2], &[0.01, 0.04], 29);
    reference.set_state(&[0.1, -0.2], &[0.01, 0.04], 29);
    let grads = DeviceBuffer::from_slice(&gpu, &[0.03f32, -0.07]);
    let ctl = DeviceBuffer::<f32>::zeros(&gpu, ops::NORM_CTL);
    let mut scratch = Scratch::new(&gpu);
    for path in [Path::Fused, Path::Raw, Path::Control, Path::Fused] {
        update(path, &gpu, &mut scratch, &mut adam, &mut params, &grads, f32::INFINITY, &ctl);
        reference.step(&gpu, &mut reference_params, &grads);
    }
    assert_bits(&params.to_vec(), &reference_params.to_vec());
    let actual = adam.state();
    let expected = reference.state();
    assert_bits(&actual.0, &expected.0);
    assert_bits(&actual.1, &expected.1);
    assert_eq!(actual.2, 33);
    assert_eq!(actual.2, expected.2);
}
