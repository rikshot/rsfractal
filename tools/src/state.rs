//! Loading and saving views as `state.json` files.
use std::path::{Path, PathBuf};

use rsfractal_mandelbrot::mandelbrot::Mandelbrot;

/// `arg` is a `.json` file, or a directory holding a `state.json`.
pub fn path(arg: &str) -> PathBuf {
    if arg.ends_with(".json") {
        arg.into()
    } else {
        Path::new(arg).join("state.json")
    }
}

pub fn name(arg: &str) -> String {
    path(arg)
        .canonicalize()
        .ok()
        .and_then(|path| Some(path.parent()?.file_name()?.to_string_lossy().into_owned()))
        .unwrap_or_else(|| "state".into())
}

pub fn read(arg: &str) -> String {
    let path = path(arg);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// `size` keeps the horizontal zoom. The reference orbit isn't computed yet; see [`ready`].
pub fn load(arg: &str, size: Option<(usize, usize)>) -> Mandelbrot {
    let mut m = Mandelbrot::load_state(&read(arg)).unwrap_or_else(|e| panic!("{}: {e}", path(arg).display()));
    if let Some((width, height)) = size {
        m.set_resolution(width, height);
    }
    m
}

pub fn ready(arg: &str, size: Option<(usize, usize)>) -> Mandelbrot {
    let mut m = load(arg, size);
    m.update_perturbation_state();
    m
}

pub fn save(dir: &str, m: &Mandelbrot) {
    std::fs::create_dir_all(dir).unwrap_or_else(|e| panic!("{dir}: {e}"));
    std::fs::write(Path::new(dir).join("state.json"), m.save_state()).unwrap_or_else(|e| panic!("{dir}: {e}"));
}

pub fn parse_size(value: &str) -> Result<(usize, usize), String> {
    value
        .split_once('x')
        .and_then(|(width, height)| Some((width.parse().ok()?, height.parse().ok()?)))
        .ok_or_else(|| "a size is WIDTHxHEIGHT, as 640x360".into())
}

#[derive(clap::Args)]
pub struct States {
    /// Saved views: a `state.json`, or the directory holding one.
    #[arg(required = true, value_name = "STATE")]
    pub states: Vec<String>,
}

impl States {
    pub fn load(&self) -> impl Iterator<Item = (String, Mandelbrot)> {
        self.states.iter().map(|state| (name(state), load(state, None)))
    }

    pub fn ready(&self) -> impl Iterator<Item = (String, Mandelbrot)> {
        self.states.iter().map(|state| (name(state), ready(state, None)))
    }
}

#[derive(clap::Args)]
pub struct SizedStates {
    /// Draw at this size, keeping the horizontal zoom.
    #[arg(long, value_name = "WxH", value_parser = parse_size)]
    pub size: Option<(usize, usize)>,
    /// Saved views: a `state.json`, or the directory holding one.
    #[arg(required = true, value_name = "STATE")]
    pub states: Vec<String>,
}

impl SizedStates {
    pub fn load(&self) -> impl Iterator<Item = (String, Mandelbrot)> {
        self.states.iter().map(|state| (name(state), load(state, self.size)))
    }

    pub fn ready(&self) -> impl Iterator<Item = (String, Mandelbrot)> {
        self.states.iter().map(|state| (name(state), ready(state, self.size)))
    }
}
