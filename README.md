# Rusty fractals

Explore the mandelbrot set in your browser using Rust, WebAssembly and WebWorkers. 

## Tests

The tests run under [cargo-nextest](https://nexte.st), and coverage is measured
with [cargo-llvm-cov](https://github.com/taiki-e/cargo-llvm-cov) through it:

```sh
cargo install --locked cargo-nextest cargo-llvm-cov
cargo nextest run       # the native crates: mandelbrot and gui
cargo cov               # coverage, a summary per file
cargo cov --html        # a browsable report in target/llvm-cov/html
```

The toolchain file pulls in `llvm-tools`, which cargo-llvm-cov needs.

The GUI's renderer tests draw on a real GPU — headless, through wgpu, with no
window — and need an adapter to run. The control panel is tested with
[egui_kittest](https://docs.rs/egui_kittest), which drives it through its
accessibility tree. Only `gui/src/main.rs`, the winit shell that owns the
window and its surface, is left to be exercised by running the app.
