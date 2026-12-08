//! CPython Random's MT19937 stream, including rejection sampling for shuffle.

const SIZE: usize = 624;

pub struct Random {
    state: [u32; SIZE],
    index: usize,
}

impl Random {
    pub fn from_seed(seed: u64) -> Self {
        // CPython initializes MT from little-endian 32-bit limbs of the integer.
        let key = [seed as u32, (seed >> 32) as u32];
        let key = &key[..if key[1] == 0 { 1 } else { 2 }];
        let mut state = [0_u32; SIZE];
        state[0] = 19_650_218;
        for i in 1..SIZE {
            let value = state[i - 1];
            state[i] = 1_812_433_253_u32
                .wrapping_mul(value ^ (value >> 30))
                .wrapping_add(i as u32);
        }
        let mut i = 1;
        for j in 0..SIZE {
            let value = state[i - 1];
            let limb = j % key.len();
            state[i] = (state[i] ^ (value ^ (value >> 30)).wrapping_mul(1_664_525))
                .wrapping_add(key[limb])
                .wrapping_add(limb as u32);
            i += 1;
            if i == SIZE {
                state[0] = state[SIZE - 1];
                i = 1;
            }
        }
        for _ in 0..SIZE - 1 {
            let value = state[i - 1];
            state[i] = (state[i] ^ (value ^ (value >> 30)).wrapping_mul(1_566_083_941))
                .wrapping_sub(i as u32);
            i += 1;
            if i == SIZE {
                state[0] = state[SIZE - 1];
                i = 1;
            }
        }
        state[0] = 0x8000_0000;
        Self { state, index: SIZE }
    }

    pub fn from_state(words: Vec<u32>) -> Result<Self, &'static str> {
        if words.len() != SIZE + 1 || words[SIZE] as usize > SIZE {
            return Err("invalid Random state");
        }
        Ok(Self {
            state: words[..SIZE].try_into().unwrap(),
            index: words[SIZE] as usize,
        })
    }

    pub fn state(&self) -> Vec<u32> {
        let mut words = self.state.to_vec();
        words.push(self.index as u32);
        words
    }

    fn word(&mut self) -> u32 {
        if self.index == SIZE {
            for i in 0..SIZE {
                let bits =
                    (self.state[i] & 0x8000_0000) | (self.state[(i + 1) % SIZE] & 0x7fff_ffff);
                let odd = if bits & 1 == 1 { 0x9908_b0df } else { 0 };
                self.state[i] = self.state[(i + 397) % SIZE] ^ (bits >> 1) ^ odd;
            }
            self.index = 0;
        }
        let mut word = self.state[self.index];
        self.index += 1;
        word ^= word >> 11;
        word ^= (word << 7) & 0x9d2c_5680;
        word ^= (word << 15) & 0xefc6_0000;
        word ^ (word >> 18)
    }

    pub fn uniform(&mut self) -> f64 {
        let high = (self.word() >> 5) as u64;
        let low = (self.word() >> 6) as u64;
        ((high << 26) + low) as f64 / ((1_u64 << 53) as f64)
    }

    fn below(&mut self, bound: usize) -> usize {
        let bits = usize::BITS - bound.leading_zeros();
        loop {
            let n = (self.word() >> (32 - bits)) as usize;
            if n < bound {
                return n;
            }
        }
    }

    pub fn shuffle<T>(&mut self, values: &mut [T]) {
        for i in (1..values.len()).rev() {
            values.swap(i, self.below(i + 1));
        }
    }

    pub fn sample_indices(&mut self, len: usize, count: usize) -> Vec<usize> {
        // CPython uses a pool for small populations and rejects repeats for large ones.
        let mut result = Vec::with_capacity(count);
        let limit = if count > 5 {
            21 + 4_usize.pow((count * 3).ilog(4) + 1)
        } else {
            21
        };
        if len <= limit {
            let mut pool: Vec<_> = (0..len).collect();
            for i in 0..count {
                let index = self.below(len - i);
                result.push(pool[index]);
                pool[index] = pool[len - i - 1];
            }
        } else {
            while result.len() < count {
                let index = self.below(len);
                if !result.contains(&index) {
                    result.push(index);
                }
            }
        }
        result
    }
}

// SplitMix64 expands one seed into a full Xoshiro state.
pub fn mix64(mut bits: u64) -> u64 {
    bits = (bits ^ (bits >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    bits = (bits ^ (bits >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    bits ^ (bits >> 31)
}

#[derive(Clone, Copy, Debug)]
pub struct Xoshiro([u64; 4]);

impl Xoshiro {
    pub fn new(mut seed: u64) -> Self {
        Self(std::array::from_fn(|_| {
            seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
            mix64(seed)
        }))
    }

    pub fn next(&mut self) -> u64 {
        let [a, b, c, d] = &mut self.0;
        let result = b.wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let shifted = *b << 17;
        *c ^= *a;
        *d ^= *b;
        *b ^= *c;
        *a ^= *d;
        *c ^= shifted;
        *d = d.rotate_left(45);
        result
    }

    pub fn uniform(&mut self) -> f64 {
        (self.next() >> 11) as f64 / ((1_u64 << 53) as f64)
    }

    pub fn below(&mut self, bound: usize) -> usize {
        let bound = bound as u64;
        let threshold = bound.wrapping_neg() % bound;
        loop {
            let product = self.next() as u128 * bound as u128;
            if (product as u64) >= threshold {
                return (product >> 64) as usize;
            }
        }
    }
}
