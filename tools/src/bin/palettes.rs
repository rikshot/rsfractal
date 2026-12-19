//! Looking at colourings side by side.
//!
//! `palettes strips <out.png>`: every colouring as a strip, LCH first and then
//! each palette in index order, 64 pixels a row. A cyclic palette's loop is
//! drawn twice over, so a seam where its end meets its start would show.
//!
//! `palettes sheet <out_dir> <state> [key=json]...`: the state, with the
//! fields given overriding its own (`mapping='"Cyclic"' density=0.5`), drawn
//! once and coloured by every colouring, into `<out_dir>/NN_<name>.png`: LCH as
//! 00, then each palette at its index plus one. Coloured on the CPU as a Smooth
//! render is, and so as the GPU does it, stripes and shading included.
//!
//! `palettes render <out.png> <state> [key=json]...`: the state, with the
//! overrides, in its own colouring.
use rsfractal_mandelbrot::mandelbrot::{Coloring, EscapeFrame, Mandelbrot};
use rsfractal_tools::{png, state};

fn load(arg: &str, overrides: &[String]) -> Mandelbrot {
    let text = std::fs::read_to_string(state::path(arg)).unwrap_or_else(|e| panic!("{arg}: {e}"));
    let mut state: serde_json::Value = serde_json::from_str(&text).expect("a state");
    for field in overrides {
        let (key, value) = field.split_once('=').expect("key=json");
        state[key] = serde_json::from_str(value).unwrap_or_else(|e| panic!("{field}: {e}"));
    }
    let mut m = Mandelbrot::load_state(&state.to_string()).expect("a state");
    m.update_perturbation_state();
    m
}

/// Writes `frame`, coloured as `m` colours it.
fn save_coloured(path: &str, m: &Mandelbrot, frame: &EscapeFrame) {
    let mut pixels = vec![0u8; frame.escape.len() * 4];
    m.colour_escapes(frame, &mut pixels);
    save(path, frame.width, frame.height, &pixels);
}

fn save(path: &str, width: usize, height: usize, pixels: &[u8]) {
    png::save(path, width, height, pixels);
    eprintln!("wrote {path}");
}

/// Every colouring: LCH, then each palette.
fn colourings(m: &Mandelbrot) -> Vec<(Mandelbrot, String)> {
    let mut lch = m.clone();
    lch.coloring = Coloring::LCH;
    let mut all = vec![(lch, "LCH".to_string())];
    for (i, palette) in m.palettes().iter().enumerate() {
        let mut p = m.clone();
        p.coloring = Coloring::Palette;
        p.selected_palette = i;
        all.push((p, palette.name.replace(' ', "_")));
    }
    all
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("strips") => {
            let (width, row) = (1024, 64);
            let all = colourings(&Mandelbrot::default());
            let mut pixels = Vec::with_capacity(width * row * all.len() * 4);
            for (m, _) in &all {
                let lut = m.build_smooth_lut();
                let laps = if m.wraps() { 2.0 } else { 1.0 };
                let line: Vec<u8> = (0..width)
                    .flat_map(|x| {
                        let t = laps * x as f32 / (width - 1) as f32;
                        Mandelbrot::sample_lut(&lut, if laps > 1.0 { m.cycle(t) } else { t })
                    })
                    .collect();
                for _ in 0..row {
                    pixels.extend_from_slice(&line);
                }
            }
            save(&args[1], width, row * all.len(), &pixels);
        }
        Some("sheet") => {
            let m = load(&args[2], &args[3..]);
            let frame = m.escape_frame();
            std::fs::create_dir_all(&args[1]).expect("an output directory");
            for (i, (m, name)) in colourings(&m).iter().enumerate() {
                save_coloured(&format!("{}/{i:02}_{name}.png", args[1]), m, &frame);
            }
        }
        Some("render") => {
            let m = load(&args[2], &args[3..]);
            save_coloured(&args[1], &m, &m.escape_frame());
        }
        _ => {
            eprintln!(
                "palettes strips <out.png> | sheet <out_dir> <state> [key=json]... | render <out.png> <state> [key=json]..."
            );
            std::process::exit(2);
        }
    }
}
