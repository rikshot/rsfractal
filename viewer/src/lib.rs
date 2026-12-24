//! The Mandelbrot viewer, shared by the native window (`gui/`) and the web page
//! (`wasm/`).

mod flight;
mod page;
pub mod paint;
mod viewer;
mod work;

pub use page::{Canvas, Page};
pub use viewer::Viewer;
pub use work::Spawn;
