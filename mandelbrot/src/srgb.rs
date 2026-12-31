//! Between linear light and sRGB bytes. The shaders use the same tables.

use std::sync::OnceLock;

use colorgrad::Color;

/// The shaders encode through this table too, because an sRGB render target's hardware encoding
/// rounds differently.
pub const SRGB_ENCODE_SIZE: usize = 1 << 16;

pub fn srgb_encode_table() -> &'static [u8; SRGB_ENCODE_SIZE] {
    static TABLE: OnceLock<Box<[u8; SRGB_ENCODE_SIZE]>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = Box::new([0u8; SRGB_ENCODE_SIZE]);
        for (i, slot) in table.iter_mut().enumerate() {
            let c = i as f32 / (SRGB_ENCODE_SIZE - 1) as f32;
            *slot = Color::from_linear_rgba(c, 0.0, 0.0, 1.0).to_rgba8()[0];
        }
        table
    })
}

/// sRGB byte to linear light. Every byte encodes back to itself.
pub fn srgb_decode_table() -> &'static [f32; 256] {
    static TABLE: OnceLock<[f32; 256]> = OnceLock::new();
    TABLE.get_or_init(|| {
        std::array::from_fn(|code| {
            let c = code as f64 / 255.0;
            let linear = if c <= 0.040_45 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            };
            linear as f32
        })
    })
}

/// Must match the shaders bit for bit, so it has no add that a compiler could fuse.
pub fn linear_to_srgb(linear: f32) -> u8 {
    encode_sum(linear, (SRGB_ENCODE_SIZE - 1) as f32)
}

/// Must match `encode` in `accumulate.wgsl`.
#[inline]
pub(crate) fn encode_sum(sum: f32, scale: f32) -> u8 {
    srgb_encode_table()[(sum * scale)
        .clamp(0.0, (SRGB_ENCODE_SIZE - 1) as f32)
        .round_ties_even() as usize]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn srgb_encoding_inverts_the_decoding() {
        for byte in 0..=255u8 {
            let linear = Color::from_rgba8(byte, byte, byte, 255).to_linear_rgba()[0];
            assert_eq!(linear_to_srgb(linear), byte, "byte {byte}");
        }
        assert_eq!(linear_to_srgb(-1.0), 0);
        assert_eq!(linear_to_srgb(2.0), 255);
    }
}
