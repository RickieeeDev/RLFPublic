//! Running mean/variance per feature, merged batch by batch with Chan's parallel algorithm.
//!
//! Used for observation and return normalization. The sample count is an integer (an f32 count
//! would stop increasing at 2^24 samples), and the mean and M2 carry compensation terms, so
//! precision holds over billions of samples.

use crate::fsum::{CompSum, two_sum};

#[derive(Clone, Debug)]
pub struct RunningStats {
    pub count: u64,
    mean: Vec<CompSum>,
    /// Sum of squared deviations from the mean (M2)
    m2: Vec<CompSum>,
}

impl RunningStats {
    pub fn new(dim: usize) -> Self {
        Self { count: 0, mean: vec![CompSum::default(); dim], m2: vec![CompSum::default(); dim] }
    }

    pub fn dim(&self) -> usize {
        self.mean.len()
    }

    pub fn mean(&self, i: usize) -> f32 {
        self.mean[i].value()
    }

    /// Population variance (1 until there are at least 2 samples)
    pub fn var(&self, i: usize) -> f32 {
        if self.count < 2 { 1.0 } else { (self.m2[i].value() / self.count as f32).max(0.0) }
    }

    pub fn std(&self, i: usize, eps: f32) -> f32 {
        (self.var(i) + eps).sqrt()
    }

    /// Adds a row-major batch of `rows` samples of `dim` features.
    pub fn update(&mut self, data: &[f32], rows: usize) {
        let dim = self.dim();
        assert_eq!(data.len(), rows * dim);
        if rows == 0 {
            return;
        }
        // Two-pass batch moments with double-word sums, then merge
        let n = rows as f32;
        let mut b_mean = vec![CompSum::default(); dim];
        for row in data.chunks_exact(dim) {
            for (m, &x) in b_mean.iter_mut().zip(row) {
                m.add(x);
            }
        }
        // Double-word mean = sum / n: hi is the rounded quotient, lo the remainder's share
        for m in &mut b_mean {
            let hi = m.sum / n;
            let rem = (-hi).mul_add(n, m.sum); // exact with FMA
            let lo = (rem + m.comp) / n;
            *m = CompSum { sum: hi, comp: lo };
        }
        let mut b_m2 = vec![CompSum::default(); dim];
        for row in data.chunks_exact(dim) {
            for ((s, &x), m) in b_m2.iter_mut().zip(row).zip(&b_mean) {
                // x - hi is exact when they are close (Sterbenz), then the low part is removed
                let d = (x - m.sum) - m.comp;
                s.add(d * d);
            }
        }
        let b_m2: Vec<f32> = b_m2.iter().map(|s| s.value()).collect();
        self.merge(rows as u64, &b_mean, &b_m2);
    }

    /// Merges the moments of another sample set (n_b samples, per-feature double-word mean and M2)
    pub fn merge(&mut self, n_b: u64, mean_b: &[CompSum], m2_b: &[f32]) {
        let n_a = self.count;
        let n = n_a + n_b;
        if n_b == 0 {
            return;
        }
        // Ratios from the exact integer counts (each conversion is a single rounding)
        let frac_b = n_b as f32 / n as f32;
        let cross = n_b as f32 * (n_a as f32 / n as f32);
        for i in 0..self.dim() {
            let (ma, mb) = (self.mean[i], mean_b[i]);
            // delta = mean_b - mean_a in double-word: the high parts cancel exactly when close
            let (dh, de) = two_sum(mb.sum, -ma.sum);
            let delta = dh + (de + (mb.comp - ma.comp));
            self.mean[i].add(delta * frac_b);
            self.m2[i].add(m2_b[i]);
            self.m2[i].add(delta * delta * cross);
        }
        self.count = n;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_direct_computation() {
        let mut rng = crate::Rng::new(1);
        let dim = 3;
        let mut all = Vec::new();
        let mut rs = RunningStats::new(dim);
        for batch in 0..20 {
            let rows = 1 + batch * 7;
            let data: Vec<f32> = (0..rows * dim).map(|_| 1e4 + rng.next_f32() * 3.0).collect();
            rs.update(&data, rows);
            all.extend(data);
        }
        // Exact moments for comparison (test-only f64 yardstick)
        let n = (all.len() / dim) as f64;
        for i in 0..dim {
            let mean = all.iter().skip(i).step_by(dim).map(|&x| x as f64).sum::<f64>() / n;
            let var = all.iter().skip(i).step_by(dim).map(|&x| (x as f64 - mean).powi(2)).sum::<f64>() / n;
            // Mean to within one f32 ulp at 1e4 (~1e-3), variance to 1e-6 relative
            assert!((rs.mean(i) as f64 - mean).abs() < 1e-3, "mean {} vs {mean}", rs.mean(i));
            assert!((rs.var(i) as f64 - var).abs() / var < 1e-6, "var {} vs {var}", rs.var(i));
        }
    }
}
