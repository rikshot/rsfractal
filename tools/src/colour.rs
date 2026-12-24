use rsfractal_mandelbrot::antialias::srgb_decode_table;
use rsfractal_mandelbrot::mandelbrot::{Coloring, Mandelbrot};
use rsfractal_mandelbrot::palette;

/// `m` in every colouring, with its name: LCH, then the palettes in index order.
pub fn colourings(m: &Mandelbrot) -> Vec<(&'static str, Mandelbrot)> {
    let mut lch = m.clone();
    lch.coloring = Coloring::LCH;
    let mut all = vec![(palette::lch().name, lch)];
    for (i, palette) in palette::all().iter().enumerate() {
        let mut m = m.clone();
        m.coloring = Coloring::Palette;
        m.selected_palette = i;
        all.push((palette.name, m));
    }
    all
}

pub fn linear([r, g, b, _]: [u8; 4]) -> [f64; 3] {
    [r, g, b].map(|code| srgb_decode_table()[code as usize] as f64)
}
