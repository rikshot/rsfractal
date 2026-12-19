//! What the tests of several modules share.

use crate::mandelbrot::Mandelbrot;

/// Xorshift64: the same sequence every run, for tests over many values.
pub(crate) struct Random(u64);

impl Random {
    pub(crate) fn new() -> Self {
        Self(0x2545_F491_4F6C_DD1D)
    }

    pub(crate) fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// From 0 up to `n`.
    pub(crate) fn below(&mut self, n: u64) -> i32 {
        (self.next() % n) as i32
    }

    /// A non-negative f32 of any bits: any size, infinite or NaN.
    pub(crate) fn any_f32(&mut self) -> f32 {
        f32::from_bits(self.next() as u32 & 0x7FFF_FFFF)
    }
}

/// The bits of every value, so that comparing them tells zeros and NaNs apart.
pub(crate) fn bits(values: &[[f32; 4]]) -> Vec<u32> {
    values.iter().flatten().map(|v| v.to_bits()).collect()
}

/// The regression state `name`, of `tools/states`, as it was saved.
pub(crate) fn state(name: &str) -> Mandelbrot {
    let path = format!("{}/../tools/states/{name}/state.json", env!("CARGO_MANIFEST_DIR"));
    Mandelbrot::load_state(&std::fs::read_to_string(path).unwrap()).unwrap()
}
