//! The GPU PPO losses against the (finite-difference checked) CPU versions

use rlf_common::Rng;
use rlf_cuda::ops::{self, Scratch};
use rlf_cuda::{DeviceBuffer, Gpu};
use rlf_ppo::dist::log_softmax;
use rlf_ppo::loss::{policy_loss, value_loss};

#[test]
fn tiny_kl_and_large_logit_offsets_stay_accurate() {
    let g = match Gpu::new(0) {
        Ok(g) => g,
        Err(e) => return println!("skipping: no CUDA GPU ({e})"),
    };
    let (rows, n) = (16, 2);
    let actions: Vec<u32> = (0..rows).map(|i| (i % n) as u32).collect();
    let old: Vec<f32> = (0..rows).map(|i| -2f32.ln() + if i % 2 == 0 { 1.0 / 65536.0 } else { -1.0 / 32768.0 }).collect();
    let adv = vec![1.0; rows];
    let mut s = Scratch::new(&g);
    for offset in [0.0f32, 1e8, -1e8] {
        let z = vec![offset; rows * n];
        let mut cpu_grad = vec![0.0; rows * n];
        let cpu = policy_loss(&z, n, &actions, &old, &adv, 0.2, 0.01, &mut cpu_grad);
        let (dz, da, dold, dadv) = (DeviceBuffer::from_slice(&g, &z), DeviceBuffer::from_slice(&g, &actions), DeviceBuffer::from_slice(&g, &old), DeviceBuffer::from_slice(&g, &adv));
        let dg = DeviceBuffer::<f32>::zeros(&g, rows * n);
        let got = ops::ppo_policy_loss(&g, &mut s, rows, n, dz.ptr(), da.ptr(), dold.ptr(), dadv.ptr(), 0.2, 0.01, dg.ptr());
        assert!(cpu.approx_kl > 0.0 && got.approx_kl > 0.0);
        assert!((got.approx_kl - cpu.approx_kl).abs() <= 2e-6 * cpu.approx_kl, "offset {offset}: GPU KL {}, CPU {}", got.approx_kl, cpu.approx_kl);
        assert!((got.entropy - 2f32.ln()).abs() < 2e-7);
        assert!(dg.to_vec().iter().zip(&cpu_grad).all(|(x, y)| (x - y).abs() < 1e-7));
    }
}

#[test]
fn gpu_losses_match_cpu() {
    let g = match Gpu::new(0) {
        Ok(g) => g,
        Err(e) => return println!("skipping: no CUDA GPU ({e})"),
    };
    let mut rng = Rng::new(7);
    let (rows, n) = (3001, 90);
    let z: Vec<f32> = (0..rows * n).map(|_| rng.range_f32(-3.0, 3.0)).collect();
    let actions: Vec<u32> = (0..rows).map(|_| rng.below(n as u64) as u32).collect();
    let mut lp = vec![0.0f32; n];
    let old: Vec<f32> = (0..rows)
        .map(|i| {
            log_softmax(&z[i * n..(i + 1) * n], &mut lp);
            lp[actions[i] as usize] + rng.range_f32(-0.4, 0.4)
        })
        .collect();
    let adv: Vec<f32> = (0..rows).map(|_| rng.range_f32(-2.0, 2.0)).collect();
    let (clip, ent) = (0.2, 0.01);

    let mut d_cpu = vec![0.0f32; rows * n];
    let cpu = policy_loss(&z, n, &actions, &old, &adv, clip, ent, &mut d_cpu);

    let mut s = Scratch::new(&g);
    let (dz, da, dold, dadv) = (DeviceBuffer::from_slice(&g, &z), DeviceBuffer::from_slice(&g, &actions), DeviceBuffer::from_slice(&g, &old), DeviceBuffer::from_slice(&g, &adv));
    let dd = DeviceBuffer::<f32>::zeros(&g, rows * n);
    let gpu = ops::ppo_policy_loss(&g, &mut s, rows, n, dz.ptr(), da.ptr(), dold.ptr(), dadv.ptr(), clip, ent, dd.ptr());
    let d_gpu = dd.to_vec();

    let gpu_loss = gpu.surrogate - ent * gpu.entropy;
    println!("cpu {cpu:?}\ngpu loss {gpu_loss} {gpu:?}");
    assert!((gpu_loss - cpu.loss).abs() < 1e-5);
    assert!((gpu.entropy - cpu.entropy).abs() < 1e-5);
    assert!((gpu.approx_kl - cpu.approx_kl).abs() < 1e-6);
    assert_eq!(gpu.clip_frac, cpu.clip_frac);
    let scale = d_cpu.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    let max_diff = d_cpu.iter().zip(&d_gpu).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!("max grad diff {max_diff:e} (scale {scale:e})");
    assert!(max_diff <= 1e-5 * scale, "gradients differ by {max_diff:e}");

    let v: Vec<f32> = (0..rows).map(|_| rng.range_f32(-3.0, 3.0)).collect();
    let t: Vec<f32> = (0..rows).map(|_| rng.range_f32(-3.0, 3.0)).collect();
    let mut dv_cpu = vec![0.0f32; rows];
    let vl_cpu = value_loss(&v, &t, &mut dv_cpu);
    let (dvv, dt, ddv) = (DeviceBuffer::from_slice(&g, &v), DeviceBuffer::from_slice(&g, &t), DeviceBuffer::<f32>::zeros(&g, rows));
    let vl_gpu = ops::ppo_value_loss(&g, &mut s, rows, dvv.ptr(), dt.ptr(), ddv.ptr());
    assert!((vl_gpu - vl_cpu).abs() <= 1e-6 * vl_cpu, "value loss {vl_gpu} vs {vl_cpu}");
    assert!(ddv.to_vec().iter().zip(&dv_cpu).all(|(a, b)| a.to_bits() == b.to_bits()), "value gradients should be bit-identical");

    // Gather: bit-exact row copies
    let src: Vec<f32> = (0..50 * 7).map(|i| i as f32 * 0.5).collect();
    let idx: Vec<u32> = vec![49, 0, 13, 13, 7];
    let (dsrc, didx, ddst) = (DeviceBuffer::from_slice(&g, &src), DeviceBuffer::from_slice(&g, &idx), DeviceBuffer::<f32>::zeros(&g, 5 * 7));
    ops::gather_rows(&g, 5, 7, didx.ptr(), dsrc.ptr(), ddst.ptr());
    let got = ddst.to_vec();
    for (r, &i) in idx.iter().enumerate() {
        assert_eq!(&got[r * 7..(r + 1) * 7], &src[i as usize * 7..(i as usize + 1) * 7]);
    }
}
