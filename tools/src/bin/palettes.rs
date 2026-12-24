use clap::{Parser, Subcommand};
use rsfractal_mandelbrot::mandelbrot::{EscapeFrame, Mandelbrot};
use rsfractal_tools::colour::colourings;
use rsfractal_tools::{png, state};

/// Renders colourings for side-by-side comparison.
#[derive(Parser)]
#[command(verbatim_doc_comment)]
struct Args {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Draw every colouring as a strip. Cyclic ones run twice, to show any seam.
    Strips {
        /// The PNG to write.
        out: String,
    },
    /// Draw a state in every colouring, as `<OUT_DIR>/NN_<name>.png`.
    Sheet {
        out_dir: String,
        #[command(flatten)]
        view: View,
    },
    /// Draw a state in its own colouring.
    Render {
        /// The PNG to write.
        out: String,
        #[command(flatten)]
        view: View,
    },
}

#[derive(clap::Args)]
struct View {
    /// A saved view: a `state.json`, or the directory holding one.
    state: String,
    /// Fields to override, such as `density=0.5` or `mapping='"Cyclic"'`.
    #[arg(value_name = "KEY=JSON", value_parser = field)]
    overrides: Vec<(String, serde_json::Value)>,
}

fn field(value: &str) -> Result<(String, serde_json::Value), String> {
    let (key, json) = value.split_once('=').ok_or("a field is KEY=JSON")?;
    let json = serde_json::from_str(json).map_err(|e| e.to_string())?;
    Ok((key.into(), json))
}

impl View {
    fn load(&self) -> Mandelbrot {
        let Self { state, overrides } = self;
        let mut json: serde_json::Value =
            serde_json::from_str(&state::read(state)).unwrap_or_else(|e| panic!("{state}: {e}"));
        for (key, value) in overrides {
            json[key] = value.clone();
        }
        let mut m = Mandelbrot::load_state(&json.to_string()).expect("a state");
        m.update_perturbation_state();
        m
    }
}

fn save_coloured(path: &str, m: &Mandelbrot, frame: &EscapeFrame) {
    let mut pixels = vec![0u8; frame.escape.len() * 4];
    m.colour_escapes(frame, &mut pixels);
    save(path, frame.width, frame.height, &pixels);
}

fn save(path: &str, width: usize, height: usize, pixels: &[u8]) {
    png::save(path, width, height, pixels);
    eprintln!("wrote {path}");
}

fn main() {
    match Args::parse().command {
        Command::Strips { out } => {
            let (width, row) = (1024, 64);
            let all = colourings(&Mandelbrot::default());
            let mut pixels = Vec::with_capacity(width * row * all.len() * 4);
            for (_, m) in &all {
                let lut = m.build_smooth_lut();
                let line: Vec<u8> = (0..width)
                    .flat_map(|x| {
                        let along = |laps: f32| laps * x as f32 / (width - 1) as f32;
                        Mandelbrot::sample_lut(&lut, if m.wraps() { m.cycle(along(2.0)) } else { along(1.0) })
                    })
                    .collect();
                for _ in 0..row {
                    pixels.extend_from_slice(&line);
                }
            }
            save(&out, width, row * all.len(), &pixels);
        }
        Command::Sheet { out_dir, view } => {
            let m = view.load();
            let frame = m.escape_frame();
            for (i, (name, m)) in colourings(&m).iter().enumerate() {
                let name = name.replace(' ', "_");
                save_coloured(&format!("{out_dir}/{i:02}_{name}.png"), m, &frame);
            }
        }
        Command::Render { out, view } => {
            let m = view.load();
            save_coloured(&out, &m, &m.escape_frame());
        }
    }
}
