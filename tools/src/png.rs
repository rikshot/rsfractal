use std::path::Path;

use image::RgbaImage;

pub fn open(path: &str) -> RgbaImage {
    image::open(path).unwrap_or_else(|e| panic!("{path}: {e}")).to_rgba8()
}

pub fn save(path: impl AsRef<Path>, width: usize, height: usize, pixels: &[u8]) {
    let path = path.as_ref();
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
    }
    image::save_buffer(path, pixels, width as u32, height as u32, image::ColorType::Rgba8)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
}

pub fn worst_channel(a: &[u8; 4], b: &[u8; 4]) -> u8 {
    a.iter().zip(b).map(|(x, y)| x.abs_diff(*y)).max().unwrap_or(0)
}

pub struct Difference {
    /// Pixel counts by worst channel difference.
    worst: [usize; 256],
    pub sum: u64,
    pub squares: u64,
}

impl Difference {
    pub fn of(a: &[u8], b: &[u8]) -> Self {
        assert_eq!(a.len(), b.len(), "renders of two sizes");
        let mut difference = Self {
            worst: [0; 256],
            sum: 0,
            squares: 0,
        };
        for (p, q) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
            difference.worst[worst_channel(p, q) as usize] += 1;
            for (x, y) in p.iter().zip(q) {
                let off = x.abs_diff(*y) as u64;
                difference.sum += off;
                difference.squares += off * off;
            }
        }
        difference
    }

    pub fn past(&self, limit: u8) -> usize {
        self.worst[limit as usize + 1..].iter().sum()
    }
}
