use clap::Parser;
use rsfractal_mandelbrot::mandelbrot::{Coloring, Mandelbrot, Mapping, Rendering};
use rsfractal_mandelbrot::perturbation::{complex_from_f64, required_precision_bits};
use rsfractal_tools::state;

/// Writes a fixed set of render states to `<OUT>/<name>/state.json`, for the
/// GUI's headless re-render mode. Twelve of the states in tools/states were
/// written by it: from before the dump had the colourings' later fields, which
/// those lack and a load fills in with what is written here.
#[derive(Parser)]
#[command(verbatim_doc_comment)]
struct Args {
    out: String,
}

struct State {
    name: &'static str,
    /// Exact centre as (re, im) plus a small offset, so deep views do not sit
    /// on a preperiodic point and the reference search has work to do.
    centre: (f64, f64),
    offset: (f64, f64),
    zoom: f64,
    rotation_deg: f64,
    rendering: Rendering,
    coloring: Coloring,
    palette: usize,
    exponent: f32,
    max_iterations: usize,
    deep: bool,
}

/// What most of them are: deep Smooth views, upright, coloured by LCH.
const DEEP: State = State {
    name: "",
    centre: (0.0, 1.0),
    offset: (0.0, 0.0),
    zoom: 1.0,
    rotation_deg: 0.0,
    rendering: Rendering::Smooth,
    coloring: Coloring::LCH,
    palette: 0,
    exponent: 1.0,
    max_iterations: 1000,
    deep: true,
};

/// The same, shallow enough for the direct path.
const SHALLOW: State = State {
    centre: (-0.5, 0.0),
    zoom: 2.0,
    deep: false,
    ..DEEP
};

fn main() {
    let Args { out } = Args::parse();
    let states = [
        State {
            name: "shallow_fast_lch",
            rendering: Rendering::Fast,
            ..SHALLOW
        },
        State {
            name: "shallow_smooth_palette",
            coloring: Coloring::Palette,
            palette: 1,
            exponent: 0.7,
            ..SHALLOW
        },
        State {
            name: "mid_smooth_rot",
            centre: (-0.7436439, 0.1318259),
            zoom: 1e-3,
            rotation_deg: 30.0,
            max_iterations: 2000,
            ..SHALLOW
        },
        State {
            name: "mid_fast_rot",
            centre: (-0.7436439, 0.1318259),
            zoom: 1e-3,
            rotation_deg: 30.0,
            rendering: Rendering::Fast,
            max_iterations: 2000,
            ..SHALLOW
        },
        State {
            name: "deep10",
            centre: (-0.743643887037151, 0.131825904205330),
            zoom: 1e-10,
            max_iterations: 5000,
            ..DEEP
        },
        State {
            name: "deep20_i",
            offset: (1.234567e-20, 0.617e-20),
            zoom: 1e-19,
            max_iterations: 4000,
            ..DEEP
        },
        State {
            name: "deep20_i_rot",
            offset: (1.234567e-20, 0.617e-20),
            zoom: 1e-19,
            rotation_deg: 135.0,
            rendering: Rendering::Fast,
            max_iterations: 4000,
            ..DEEP
        },
        State {
            name: "deep45_i",
            offset: (3.21e-45, -1.7e-45),
            zoom: 1e-44,
            coloring: Coloring::Palette,
            palette: 2,
            max_iterations: 6000,
            ..DEEP
        },
        State {
            name: "deep100_i_rot",
            offset: (2.5e-101, 1.1e-101),
            zoom: 1e-100,
            rotation_deg: -60.0,
            exponent: 1.3,
            max_iterations: 8000,
            ..DEEP
        },
        // The deepest zoom there is, on the boundary at i and at the tip.
        State {
            name: "floor_i_rot",
            offset: (3e-301, 1e-301),
            zoom: 1e-300,
            rotation_deg: 40.0,
            exponent: 0.4,
            max_iterations: 1200,
            ..DEEP
        },
        State {
            name: "floor_tip",
            centre: (-2.0, 0.0),
            offset: (2e-301, 1e-301),
            zoom: 1e-300,
            coloring: Coloring::Palette,
            palette: 1,
            exponent: 0.4,
            max_iterations: 1200,
            ..DEEP
        },
        State {
            name: "deep_interior",
            centre: (-1.754877666246693, 0.0),
            zoom: 1e-8,
            max_iterations: 3000,
            ..DEEP
        },
    ];

    for s in states {
        let mut m = Mandelbrot::default();
        m.set_resolution(640, 360);
        m.set_zoom(s.zoom);
        m.rotation = s.rotation_deg.to_radians();
        m.rendering = s.rendering;
        m.coloring = s.coloring;
        m.selected_palette = s.palette;
        m.exponent = s.exponent;
        m.mapping = Mapping::Budget;
        m.max_iterations = s.max_iterations;
        if s.deep {
            let precision = required_precision_bits(s.zoom);
            let hp = complex_from_f64(s.centre.0, s.centre.1, precision)
                + complex_from_f64(s.offset.0, s.offset.1, precision);
            m.position.x = (s.centre.0 + s.offset.0) as f32;
            m.position.y = (s.centre.1 + s.offset.1) as f32;
            m.high_precision_position = Some(hp);
        } else {
            m.position.x = s.centre.0 as f32;
            m.position.y = s.centre.1 as f32;
        }
        let dir = format!("{out}/{}", s.name);
        state::save(&dir, &m);
        println!("{dir}");
    }
}
