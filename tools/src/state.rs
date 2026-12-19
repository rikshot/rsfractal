//! Saved views: the `state.json` a debug dump, the web app or another tool
//! writes, named by the directory it is in.
use std::path::{Path, PathBuf};

use rsfractal_mandelbrot::mandelbrot::Mandelbrot;

/// The file `arg` names: a `.json` itself, or the `state.json` in a directory.
pub fn path(arg: &str) -> PathBuf {
    if arg.ends_with(".json") {
        arg.into()
    } else {
        Path::new(arg).join("state.json")
    }
}

/// The name of the directory the state is in.
pub fn name(arg: &str) -> String {
    path(arg)
        .canonicalize()
        .ok()
        .and_then(|path| Some(path.parent()?.file_name()?.to_string_lossy().into_owned()))
        .unwrap_or_else(|| "state".into())
}

/// The view saved at `arg`, at `size` if one is given, which keeps the zoom's
/// width. As loaded: its reference is still to be found.
pub fn load(arg: &str, size: Option<(usize, usize)>) -> Mandelbrot {
    let path = path(arg);
    let json = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut m = Mandelbrot::load_state(&json).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    if let Some((width, height)) = size {
        m.set_resolution(width, height);
    }
    m
}

/// [`load`], brought up to date and so ready to draw.
pub fn ready(arg: &str, size: Option<(usize, usize)>) -> Mandelbrot {
    let mut m = load(arg, size);
    m.update_perturbation_state();
    m
}

/// Writes `m` to `<dir>/state.json`, making the directory if need be.
pub fn save(dir: &str, m: &Mandelbrot) {
    std::fs::create_dir_all(dir).unwrap_or_else(|e| panic!("{dir}: {e}"));
    let json = serde_json::to_string_pretty(m).unwrap();
    std::fs::write(Path::new(dir).join("state.json"), json).unwrap_or_else(|e| panic!("{dir}: {e}"));
}

/// The value of a `--size` option, `WxH`.
pub fn parse_size(value: &str) -> Result<(usize, usize), String> {
    value
        .split_once('x')
        .and_then(|(width, height)| Some((width.parse().ok()?, height.parse().ok()?)))
        .ok_or_else(|| "a size is WIDTHxHEIGHT, as 640x360".into())
}
