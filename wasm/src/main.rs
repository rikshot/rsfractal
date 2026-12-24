//! The web app: the native viewer on a page. Only [`page`] needs a browser; the rest is tested natively.

// Natively, only the tests use this code.
#![cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]

#[cfg(target_arch = "wasm32")]
mod page;
mod pool;
mod state;

fn main() {
    #[cfg(target_arch = "wasm32")]
    page::open();
    #[cfg(not(target_arch = "wasm32"))]
    eprintln!("This is the web app: build it with `trunk -C wasm build`. `cargo run` starts the viewer.");
}
