use rsfractal_mandelbrot::mandelbrot::{Mandelbrot, Rendering};

fn main() {
    divan::main();
}

/// Pixels per work unit of a Smooth render, around the default of 2^8. Smooth
/// is the only path that reads `chunk_size`: Fast splits into tiles.
#[divan::bench(sample_count = 10, args = (4..17).map(|n| usize::pow(2, n)))]
fn chunk_size(chunk_size: usize) {
    let mut mandelbrot = Mandelbrot::default();
    mandelbrot.rendering = Rendering::Smooth;
    mandelbrot.chunk_size = chunk_size;
    let mut buffer = vec![0u8; mandelbrot.width * mandelbrot.height * 4];
    mandelbrot.render(&mut buffer);
}

#[divan::bench(sample_count = 10, args = 1..40)]
fn period_length(period_length: usize) {
    let mut mandelbrot = Mandelbrot::default();
    mandelbrot.period_length = period_length;
    let mut buffer = vec![0u8; mandelbrot.width * mandelbrot.height * 4];
    mandelbrot.render(&mut buffer);
}
