use clap::{Parser, Subcommand};
use rsfractal_mandelbrot::mandelbrot::{Coloring, EscapeFrame, Mandelbrot};
use rsfractal_tools::{png, state};

/// Looking at colourings side by side.
#[derive(Parser)]
#[command(verbatim_doc_comment)]
struct Args {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Every colouring as a strip, LCH first and then each palette in index
    /// order, 64 pixels a row. A cyclic palette's loop is drawn twice over, so a
    /// seam where its end meets its start would show.
    Strips {
        /// The PNG to write.
        out: String,
    },
    /// A state drawn once and coloured by every colouring, into
    /// `<OUT_DIR>/NN_<name>.png`: LCH as 00, then each palette at its index plus
    /// one. Coloured on the CPU as a Smooth render is, and so as the GPU does it,
    /// stripes and shading included.
    Sheet {
        out_dir: String,
        #[command(flatten)]
        view: View,
    },
    /// A state in its own colouring.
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
    /// Fields to override, as `mapping='"Cyclic"' density=0.5`.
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
        let text = std::fs::read_to_string(state::path(state)).unwrap_or_else(|e| panic!("{state}: {e}"));
        let mut json: serde_json::Value = serde_json::from_str(&text).expect("a state");
        for (key, value) in overrides {
            json[key] = value.clone();
        }
        let mut m = Mandelbrot::load_state(&json.to_string()).expect("a state");
        m.update_perturbation_state();
        m
    }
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
    match Args::parse().command {
        Command::Strips { out } => {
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
            save(&out, width, row * all.len(), &pixels);
        }
        Command::Sheet { out_dir, view } => {
            let m = view.load();
            let frame = m.escape_frame();
            std::fs::create_dir_all(&out_dir).expect("an output directory");
            for (i, (m, name)) in colourings(&m).iter().enumerate() {
                save_coloured(&format!("{out_dir}/{i:02}_{name}.png"), m, &frame);
            }
        }
        Command::Render { out, view } => {
            let m = view.load();
            save_coloured(&out, &m, &m.escape_frame());
        }
    }
}
