//! Error-free f32 summation.
//!
//! `two_sum` (Knuth) splits a + b into the rounded sum and its exact rounding error. `CompSum` is a
//! double-word accumulator: the value is `sum + comp`, with |comp| kept below half an ulp of `sum`
//! by renormalizing after every add. That is ~44 bits of precision from two f32s, so long sums
//! stay accurate to one f32 rounding of the result no matter how many terms are added.

/// (s, e) with s = fl(a + b) and s + e = a + b exactly. Branch-free, valid for any magnitudes.
#[inline(always)]
pub fn two_sum(a: f32, b: f32) -> (f32, f32) {
    let s = a + b;
    let bb = s - a;
    let e = (a - (s - bb)) + (b - bb);
    (s, e)
}

/// Double-word (sum + comp) running sum
#[derive(Clone, Copy, Debug, Default)]
pub struct CompSum {
    pub sum: f32,
    pub comp: f32,
}

impl CompSum {
    #[inline(always)]
    pub fn add(&mut self, x: f32) {
        let (s, e) = two_sum(self.sum, x);
        // Renormalize with the general two_sum: after cancellation, comp can outweigh s
        (self.sum, self.comp) = two_sum(s, e + self.comp);
    }

    #[inline(always)]
    pub fn add_comp(&mut self, other: CompSum) {
        let (s, e) = two_sum(self.sum, other.sum);
        (self.sum, self.comp) = two_sum(s, e + (self.comp + other.comp));
    }

    #[inline(always)]
    pub fn value(self) -> f32 {
        self.sum + self.comp
    }
}

/// Sum of a slice: 16 f32 lanes per block of 256, block sums added with compensation
pub fn sum(a: &[f32]) -> f32 {
    sum_map(a, |x| x)
}

/// Σ f(x) over the slice, with the same blocking as `sum`
#[inline(always)]
pub fn sum_map(a: &[f32], f: impl Fn(f32) -> f32) -> f32 {
    const LANES: usize = 16;
    let mut total = CompSum::default();
    for blk in a.chunks(256) {
        let mut acc = [0.0f32; LANES];
        let mut chunks = blk.chunks_exact(LANES);
        for ch in &mut chunks {
            for l in 0..LANES {
                acc[l] += f(ch[l]);
            }
        }
        for (l, &v) in chunks.remainder().iter().enumerate() {
            acc[l] += f(v);
        }
        total.add(pairwise_lanes(acc));
    }
    total.value()
}

/// Pairwise sum of 16 lanes
#[inline(always)]
pub fn pairwise_lanes(mut v: [f32; 16]) -> f32 {
    let mut n = 16;
    while n > 1 {
        n /= 2;
        for i in 0..n {
            v[i] += v[i + n];
        }
    }
    v[0]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_sum_is_exact() {
        let (s, e) = two_sum(1.0, 1e-9);
        assert_eq!(s, 1.0);
        assert_eq!(e, 1e-9);
    }

    #[test]
    fn compensated_beats_naive() {
        // 10M copies of 0.1: naive f32 drifts by ~10%, compensated stays at one rounding
        let n = 10_000_000;
        let mut c = CompSum::default();
        let mut naive = 0.0f32;
        for _ in 0..n {
            c.add(0.1);
            naive += 0.1;
        }
        let exact = 0.1f32 as f64 * n as f64; // test-only yardstick
        assert!(((c.value() as f64 - exact) / exact).abs() < 1e-7);
        assert!(((naive as f64 - exact) / exact).abs() > 1e-2);
    }
}
