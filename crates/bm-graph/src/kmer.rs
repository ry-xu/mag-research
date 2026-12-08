// 2-bit packed k-mers up to k = 127 (N = 4 words). Base i (0 = leftmost) sits at bit 2*(k-1-i).

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct Km<const N: usize>(pub [u64; N]);

pub struct Kctx {
    pub k: usize,
    pub masks: [u64; 4],
    pub top_word: usize,
    pub top_bit: u32,
    pub top_mask: u64,
}

impl Kctx {
    pub fn new(k: usize) -> Self {
        let bits = 2 * k;
        let mut masks = [0u64; 4];
        for j in 0..4 {
            let lo = 64 * j;
            if bits >= lo + 64 {
                masks[j] = !0;
            } else if bits > lo {
                masks[j] = (1u64 << (bits - lo)) - 1;
            }
        }
        let p = 2 * (k - 1);
        let top_word = p / 64;
        Kctx { k, masks, top_word, top_bit: (p % 64) as u32, top_mask: masks[top_word] }
    }
}

impl<const N: usize> Km<N> {
    #[inline(always)]
    pub fn zero() -> Self {
        Km([0; N])
    }
    #[inline(always)]
    pub fn empty() -> Self {
        Km([!0u64; N])
    }
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.0[N - 1] == !0u64
    }
    #[cold]
    #[inline(never)]
    fn mask_slow(&mut self, c: &Kctx) {
        let w = &mut self.0;
        w[c.top_word] &= c.top_mask;
        let mut z = c.top_word + 1;
        while z < N {
            w[z] = 0;
            z += 1;
        }
    }
    #[cold]
    #[inline(never)]
    fn set_top_slow(&mut self, b: u8, c: &Kctx) {
        self.0[c.top_word] |= (b as u64) << c.top_bit;
    }
    #[inline(always)]
    pub fn push_right(&mut self, b: u8, c: &Kctx) {
        let w = &mut self.0;
        let mut j = N - 1;
        while j > 0 {
            w[j] = (w[j] << 2) | (w[j - 1] >> 62);
            j -= 1;
        }
        w[0] = (w[0] << 2) | b as u64;
        if c.top_word == N - 1 {
            w[N - 1] &= c.top_mask;
        } else {
            self.mask_slow(c);
        }
    }
    #[inline(always)]
    pub fn push_left(&mut self, b: u8, c: &Kctx) {
        let w = &mut self.0;
        let mut j = 0;
        while j < N - 1 {
            w[j] = (w[j] >> 2) | (w[j + 1] << 62);
            j += 1;
        }
        w[N - 1] >>= 2;
        if c.top_word == N - 1 {
            w[N - 1] |= (b as u64) << c.top_bit;
        } else {
            self.set_top_slow(b, c);
        }
    }
    #[inline(always)]
    pub fn base(&self, i: usize, c: &Kctx) -> u8 {
        let p = 2 * (c.k - 1 - i);
        ((self.0[p / 64] >> (p % 64)) & 3) as u8
    }
    #[inline(always)]
    pub fn hash(&self) -> u64 {
        let mut h: u64 = 0x243F6A8885A308D3;
        for j in 0..N {
            h = (h ^ self.0[j]).wrapping_mul(0x9E3779B97F4A7C15);
            h ^= h >> 29;
        }
        h ^= h >> 32;
        h = h.wrapping_mul(0xD6E8FEB86659FD93);
        h ^ (h >> 32)
    }
    #[inline(always)]
    pub fn revcomp(&self, c: &Kctx) -> Self {
        #[inline(always)]
        fn rc64(mut w: u64) -> u64 {
            w = !w;
            w = ((w & 0x3333_3333_3333_3333) << 2) | ((w >> 2) & 0x3333_3333_3333_3333);
            w = ((w & 0x0F0F_0F0F_0F0F_0F0F) << 4) | ((w >> 4) & 0x0F0F_0F0F_0F0F_0F0F);
            w.swap_bytes()
        }
        let mut tmp = [0u64; N];
        let mut j = 0;
        while j < N {
            tmp[j] = rc64(self.0[N - 1 - j]);
            j += 1;
        }
        let shift = 64 * N - 2 * c.k;
        let ws = shift >> 6;
        let bs = (shift & 63) as u32;
        let mut out = [0u64; N];
        if bs == 0 {
            let mut j = 0;
            while j < N {
                out[j] = if j + ws < N { tmp[j + ws] } else { 0 } & c.masks[j];
                j += 1;
            }
        } else {
            let rs = 64 - bs;
            let mut j = 0;
            while j < N {
                let lo = if j + ws < N { tmp[j + ws] >> bs } else { 0 };
                let hi = if j + ws + 1 < N { tmp[j + ws + 1] << rs } else { 0 };
                out[j] = (lo | hi) & c.masks[j];
                j += 1;
            }
        }
        Km(out)
    }
    pub fn from_codes(s: &[u8], c: &Kctx) -> Self {
        let mut f = Km::zero();
        for &b in &s[..c.k] {
            f.push_right(b, c);
        }
        f
    }
    /// Extract the leftmost `m` bases (m <= 31, m <= k) as a 2-bit u64 (base 0 at MSB 2*(m-1)).
    #[inline(always)]
    pub fn prefix_m(&self, k: usize, m: usize) -> u64 {
        let shift = 2 * (k - m);
        let ws = shift >> 6;
        let bs = (shift & 63) as u32;
        let raw = if bs == 0 {
            self.0[ws]
        } else {
            let lo = self.0[ws] >> bs;
            let hi = if ws + 1 < N { self.0[ws + 1] << (64 - bs) } else { 0 };
            lo | hi
        };
        let mask = if m >= 32 { !0u64 } else { (1u64 << (2 * m)) - 1 };
        raw & mask
    }
    /// Extract the rightmost `m` bases (m <= 31, m <= k) as a 2-bit u64 (base k-m at MSB 2*(m-1)).
    #[inline(always)]
    pub fn suffix_m(&self, m: usize) -> u64 {
        let mask = if m >= 32 { !0u64 } else { (1u64 << (2 * m)) - 1 };
        self.0[0] & mask
    }
}

/// Oriented k-mer: forward string and its reverse complement, kept in sync.
#[derive(Clone, Copy)]
pub struct Okm<const N: usize> {
    pub f: Km<N>,
    pub r: Km<N>,
}

impl<const N: usize> Okm<N> {
    #[inline(always)]
    pub fn new() -> Self {
        Okm { f: Km::zero(), r: Km::zero() }
    }
    #[inline(always)]
    pub fn push(&mut self, b: u8, c: &Kctx) {
        self.f.push_right(b, c);
        self.r.push_left(3 - b, c);
    }
    #[inline(always)]
    pub fn next(&self, b: u8, c: &Kctx) -> Self {
        let mut x = *self;
        x.push(b, c);
        x
    }
    #[inline(always)]
    pub fn prev(&self, b: u8, c: &Kctx) -> Self {
        let mut x = *self;
        x.f.push_left(b, c);
        x.r.push_right(3 - b, c);
        x
    }
    #[inline(always)]
    pub fn flip(&self) -> Self {
        Okm { f: self.r, r: self.f }
    }
    /// canonical key and orientation (0 = forward is canonical)
    #[inline(always)]
    pub fn canon(&self) -> (Km<N>, u8) {
        if self.f <= self.r {
            (self.f, 0)
        } else {
            (self.r, 1)
        }
    }
    #[inline]
    pub fn from_codes(s: &[u8], c: &Kctx) -> Self {
        let f = Km::<N>::from_codes(s, c);
        let r = f.revcomp(c);
        Okm { f, r }
    }
    pub fn from_key(key: &Km<N>, o: u8, c: &Kctx) -> Self {
        let r = key.revcomp(c);
        if o == 0 {
            Okm { f: *key, r }
        } else {
            Okm { f: r, r: *key }
        }
    }
}

#[inline]
pub fn rc_codes(s: &[u8]) -> Vec<u8> {
    s.iter().rev().map(|&b| if b < 4 { 3 - b } else { 4 }).collect()
}

pub const DNA: [u8; 5] = [b'A', b'C', b'G', b'T', b'N'];

#[inline(always)]
pub fn enc(b: u8) -> u8 {
    match b {
        b'A' | b'a' => 0,
        b'C' | b'c' => 1,
        b'G' | b'g' => 2,
        b'T' | b't' => 3,
        _ => 4,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn revcomp_naive<const N: usize>(km: &Km<N>, c: &Kctx) -> Km<N> {
        let mut r = Km::zero();
        for i in 0..c.k {
            r.push_left(3 - km.base(i, c), c);
        }
        r
    }
    fn check_k<const N: usize>(k: usize) {
        let c = Kctx::new(k);
        let mut seed = 0x1234_5678_9ABC_DEF0u64 ^ (k as u64);
        let mut seq = vec![0u8; k];
        for _ in 0..200 {
            for b in &mut seq {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                *b = ((seed >> 62) & 3) as u8;
            }
            let km = Km::<N>::from_codes(&seq, &c);
            assert_eq!(km.revcomp(&c), revcomp_naive(&km, &c), "revcomp mismatch for k={}", k);
            assert_eq!(km.revcomp(&c).revcomp(&c), km, "double revcomp mismatch for k={}", k);
        }
    }
    #[test]
    fn test_swar_revcomp_exact() {
        for &k in &[19, 21, 29, 31] { check_k::<1>(k); }
        for &k in &[33, 39, 55, 59, 63] { check_k::<2>(k); }
        for &k in &[65, 79, 89, 95] { check_k::<3>(k); }
        for &k in &[97, 99, 119, 127] { check_k::<4>(k); }
    }
}
