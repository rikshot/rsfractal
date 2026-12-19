//! The Mandelbrot renderer on the GPU: what iterates, colours and averages a
//! frame, apart from what shows it, so that a window and a web page draw with
//! the same one. See [`MandelbrotRenderer`].

pub mod device;
mod renderer;
#[cfg(all(any(test, feature = "testing"), not(target_arch = "wasm32")))]
pub mod testing;
mod timer;

pub use renderer::{
    Accumulation, ColourParams, FRACTAL_FORMAT, FractalResources, Frame, FrameContent, MandelbrotRenderer, PaletteKey,
    Planes, Uniforms, read_back, texture,
};
pub use timer::GpuTimer;
pub use wgpu;
