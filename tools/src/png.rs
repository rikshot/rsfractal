//! Renders as PNG files, and how far two pixels are apart.
use std::path::Path;

use image::RgbaImage;

/// The two images at `a` and `b`, which have to be the same size.
pub fn open_pair(a: &str, b: &str) -> (RgbaImage, RgbaImage) {
    let open = |path| image::open(path).unwrap_or_else(|e| panic!("{path}: {e}")).to_rgba8();
    let images = (open(a), open(b));
    assert_eq!(
        images.0.dimensions(),
        images.1.dimensions(),
        "{a} and {b} differ in size"
    );
    images
}

/// Writes `pixels`, RGBA in rows, to `path`.
pub fn save(path: impl AsRef<Path>, width: usize, height: usize, pixels: &[u8]) {
    let path = path.as_ref();
    image::save_buffer(path, pixels, width as u32, height as u32, image::ColorType::Rgba8)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
}

/// The largest difference between two pixels in any channel.
pub fn worst_channel(a: &[u8; 4], b: &[u8; 4]) -> u8 {
    a.iter().zip(b).map(|(x, y)| x.abs_diff(*y)).max().unwrap_or(0)
}
