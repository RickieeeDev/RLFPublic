//! GPU collection kernels against their CPU counterparts

use rlf_common::Rng;
use rlf_cuda::{DeviceBuffer, Gpu, ops};
use rlf_ppo::dist::{log_softmax, sample};
use rlf_ppo::normalize::ObsNormalizer;

fn gpu() -> Option<std::sync::Arc<Gpu>> {
    Gpu::new(0).map_err(|e| println!("skipping: no CUDA GPU ({e})")).ok()
}

#[test]
fn common_logit_shifts_preserve_samples_and_log_probabilities() {
    let Some(g) = gpu() else { return };
    let (rows, n) = (1024, 8);
    let mut rng = Rng::new(17);
    let states: Vec<u32> = (0..rows).flat_map(|i| rng.fork(i as u64).state().into_iter().flat_map(|s| [s as u32, (s >> 32) as u32])).collect();
    let run = |offset| {
        let logits: Vec<f32> = (0..rows * n).map(|i| ((i % n) % 3) as f32 * 8.0 + offset).collect();
        let (dz, dr) = (DeviceBuffer::from_slice(&g, &logits), DeviceBuffer::from_slice(&g, &states));
        let (da, dl) = (DeviceBuffer::<u32>::zeros(&g, rows), DeviceBuffer::<f32>::zeros(&g, rows));
        ops::sample_actions(&g, rows, n, dz.ptr(), dr.ptr(), da.ptr(), dl.ptr());
        (da.to_vec(), dl.to_vec().iter().map(|v| v.to_bits()).collect::<Vec<_>>(), dr.to_vec())
    };
    let want = run(0.0);
    assert_eq!(run(1e8), want);
    assert_eq!(run(-1e8), want);
}

#[test]
fn normalize_matches_cpu_bit_for_bit() {
    let Some(g) = gpu() else { return };
    let mut rng = Rng::new(1);
    let (rows, dim) = (777, 37);
    let mut norm = ObsNormalizer::new(dim);
    let data: Vec<f32> = (0..rows * dim).map(|i| rng.range_f32(-5.0, 5.0) * (1 + i % 7) as f32 + (i % dim) as f32).collect();
    norm.update(&data, rows);
    let mut cpu = vec![0.0f32; rows * dim];
    norm.apply(&data, &mut cpu);
    let mut in_place = data.clone();
    norm.apply_in_place(&mut in_place);
    assert!(in_place.iter().zip(&cpu).all(|(a, b)| a.to_bits() == b.to_bits()));

    let mean: Vec<f32> = (0..dim).map(|i| norm.stats.mean(i)).collect();
    let inv: Vec<f32> = (0..dim).map(|i| 1.0 / norm.stats.std(i, norm.eps)).collect();
    let (dr, dm, di) = (DeviceBuffer::from_slice(&g, &data), DeviceBuffer::from_slice(&g, &mean), DeviceBuffer::from_slice(&g, &inv));
    let out = DeviceBuffer::<f32>::zeros(&g, rows * dim);
    ops::normalize_obs(&g, rows, dim, dr.ptr(), dm.ptr(), di.ptr(), norm.clip, out.ptr());
    let gpu = out.to_vec();
    assert!(gpu.iter().zip(&cpu).all(|(a, b)| a.to_bits() == b.to_bits()), "GPU normalization differs from the CPU");
}

#[test]
fn sampling_matches_cpu_and_advances_the_same_stream() {
    let Some(g) = gpu() else { return };
    let mut rng = Rng::new(2);
    let (rows, n) = (20_000, 90);
    let logits: Vec<f32> = (0..rows * n).map(|_| rng.range_f32(-4.0, 4.0)).collect();
    let mut rngs: Vec<Rng> = (0..rows).map(|i| rng.fork(i as u64)).collect();
    let words: Vec<u32> = rngs.iter().flat_map(|r| r.state().into_iter().flat_map(|s| [s as u32, (s >> 32) as u32])).collect();

    let (dz, dr) = (DeviceBuffer::from_slice(&g, &logits), DeviceBuffer::from_slice(&g, &words));
    let (da, dl) = (DeviceBuffer::<u32>::zeros(&g, rows), DeviceBuffer::<f32>::zeros(&g, rows));
    ops::sample_actions(&g, rows, n, dz.ptr(), dr.ptr(), da.ptr(), dl.ptr());
    let (ga, gl, gs) = (da.to_vec(), dl.to_vec(), dr.to_vec());

    let mut lp = vec![0.0f32; n];
    let mut same = 0;
    for i in 0..rows {
        log_softmax(&logits[i * n..(i + 1) * n], &mut lp);
        let a = sample(&lp, &mut rngs[i]);
        if a == ga[i] as usize {
            same += 1;
            assert!((lp[a] - gl[i]).abs() < 1e-5, "row {i}: logp {} vs {}", lp[a], gl[i]);
        }
        // Both consumed exactly one draw from the same stream
        let st = rngs[i].state();
        for k in 0..4 {
            assert_eq!(gs[i * 8 + 2 * k] as u64 | (gs[i * 8 + 2 * k + 1] as u64) << 32, st[k], "row {i}: RNG state differs");
        }
    }
    // expf/logf may differ from the CPU in the last bit, which can only flip a sample sitting
    // exactly on a CDF boundary
    println!("{same} of {rows} sampled actions identical to the CPU");
    assert!(same as f32 >= 0.999 * rows as f32);
}
