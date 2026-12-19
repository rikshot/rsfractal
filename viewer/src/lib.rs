//! The viewer: the panel, and what a frame of the fractal takes short of showing
//! it, shared by the two that do: the native window (`gui/`) and the web page
//! (`wasm/`). See [`Viewer`].

mod flight;
mod page;
pub mod paint;
mod viewer;
mod work;

pub use flight::Flight;
pub use page::{Canvas, Page};
pub use viewer::Viewer;
pub use work::Spawn;
