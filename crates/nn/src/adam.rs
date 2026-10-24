//! Adam optimizer and gradient clipping.

use rayon::prelude::*;
use rlf_common::CompSum;
use rlf_common::fsum::sum_map;

const CHUNK: usize = 1 << 14;

#[derive(Clone, Debug)]
pub struct Adam {
    pub lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    m: Vec<f32>,
    v: Vec<f32>,
    t: u64,
}

impl Adam {
    pub fn new(num_params: usize, lr: f32) -> Self {
        Self { lr, beta1: 0.9, beta2: 0.999, eps: 1e-8, m: vec![0.0; num_params], v: vec![0.0; num_params], t: 0 }
    }

    pub fn steps(&self) -> u64 {
        self.t
    }

    pub fn step(&mut self, params: &mut [f32], grads: &[f32]) {
        assert_eq!(params.len(), self.m.len());
        assert_eq!(grads.len(), self.m.len());
        self.t += 1;
        let (b1, b2, eps) = (self.beta1, self.beta2, self.eps);
        // β^t underflows to 0 long before t overflows i32, so the clamp changes nothing
        let t = self.t.min(i32::MAX as u64) as i32;
        let bc1 = 1.0 - b1.powi(t);
        let bc2_sqrt = (1.0 - b2.powi(t)).sqrt();
        let step_size = self.lr / bc1;

        params
            .par_chunks_mut(CHUNK)
            .zip(grads.par_chunks(CHUNK))
            .zip(self.m.par_chunks_mut(CHUNK).zip(self.v.par_chunks_mut(CHUNK)))
            .for_each(|((p, g), (m, v))| {
                for i in 0..p.len() {
                    // m += (1 - β1)(g - m) is the same EMA with one fewer rounding
                    let mi = (1.0 - b1).mul_add(g[i] - m[i], m[i]);
                    let vi = (1.0 - b2).mul_add(g[i] * g[i] - v[i], v[i]);
                    m[i] = mi;
                    v[i] = vi;
                    p[i] -= step_size * mi / (vi.sqrt() / bc2_sqrt + eps);
                }
            });
    }
}

/// L2 norm of the gradients (compensated sum of squares)
pub fn grad_norm(grads: &[f32]) -> f32 {
    let partials: Vec<f32> = grads.par_chunks(CHUNK).map(|c| sum_map(c, |g| g * g)).collect();
    let mut total = CompSum::default();
    for p in partials {
        total.add(p);
    }
    total.value().sqrt()
}

/// Scales the gradients so their global L2 norm is at most `max_norm`. Returns the norm before clipping.
pub fn clip_grad_norm(grads: &mut [f32], max_norm: f32) -> f32 {
    let norm = grad_norm(grads);
    if norm > max_norm && norm > 0.0 {
        let s = max_norm / norm;
        grads.par_chunks_mut(CHUNK).for_each(|c| c.iter_mut().for_each(|g| *g *= s));
    }
    norm
}
