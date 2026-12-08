/// Deterministic Xoshiro256** PRNG + standard normal (Box-Muller) + sampling utilities.
#[derive(Clone)]
pub struct Rng {
    s: [u64; 4],
    spare_norm: Option<f64>,
}

impl Rng {
    pub fn seed_from_u64(seed: u64) -> Self {
        let mut x = seed;
        let mut splitmix = || {
            x = x.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            z ^ (z >> 31)
        };
        Self {
            s: [splitmix(), splitmix(), splitmix(), splitmix()],
            spare_norm: None,
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = (self.s[1].wrapping_mul(5)).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
    }

    #[inline]
    pub fn uniform_f32(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next_f32()
    }

    #[inline]
    pub fn range_usize(&mut self, n: usize) -> usize {
        if n <= 1 {
            return 0;
        }
        (self.next_u64() % (n as u64)) as usize
    }

    #[inline]
    pub fn range_bounds(&mut self, lo: usize, hi: usize) -> usize {
        if hi <= lo {
            return lo;
        }
        lo + self.range_usize(hi - lo)
    }

    #[inline]
    pub fn normal_f32(&mut self) -> f32 {
        if let Some(v) = self.spare_norm.take() {
            return v as f32;
        }
        loop {
            let u1 = self.next_f64();
            let u2 = self.next_f64();
            if u1 > 1e-15 {
                let r = (-2.0 * u1.ln()).sqrt();
                let theta = 2.0 * std::f64::consts::PI * u2;
                self.spare_norm = Some(r * theta.sin());
                return (r * theta.cos()) as f32;
            }
        }
    }

    /// Sample `k` distinct elements from `pool` without replacement (partial Fisher-Yates).
    pub fn choose_without_replacement(&mut self, pool: &[usize], k: usize) -> Vec<usize> {
        let n = pool.len();
        if k >= n {
            return pool.to_vec();
        }
        let mut arr = pool.to_vec();
        for i in 0..k {
            let j = i + self.range_usize(n - i);
            arr.swap(i, j);
        }
        arr.truncate(k);
        arr
    }
}
