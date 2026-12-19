//! The web app: the native viewer ([`rsfractal_viewer`]) on a page, drawn by
//! the browser's GPU where it offers one and by the CPU where it does not. What
//! takes longer than a frame runs on a pool of web workers ([`pool`]).
//!
//! [`page`] is all there is around it, and runs in a browser alone. The rest is
//! plain logic, tested natively: [`state`], for links and saved views.

// Natively there is no page to use it all: the tests do.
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
