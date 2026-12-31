//! The GPU renderer, shared by the native window and the web page.

#[cfg(target_arch = "wasm32")]
mod background;
pub mod device;
mod renderer;
#[cfg(all(any(test, feature = "testing"), not(target_arch = "wasm32")))]
pub mod testing;
mod timer;

pub use renderer::{
    Accumulation, ColourParams, FRACTAL_FORMAT, FractalResources, Frame, MandelbrotRenderer, PaletteKey, Planes,
    Uniforms, cleared, read_back, read_buffer, texture,
};
pub use timer::GpuTimer;
pub use wgpu;
