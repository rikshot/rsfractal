use std::time::Instant;

use clap::Parser;
use rayon::prelude::*;
use rsfractal_mandelbrot::la::model::{self, AtCandidate, Model, Tally};
use rsfractal_mandelbrot::la::{LaOptions, LaTable};
use rsfractal_mandelbrot::mandelbrot::{Mandelbrot, PerturbationBasis, pixel_centre};
use rsfractal_mandelbrot::perturbation::{LoopTally, ReferenceOrbit, iterate_tallied, tally_perturbation_linear};
use rsfractal_mandelbrot::wide::Cx;
use rsfractal_tools::state;
use rsfractal_tools::timing::time;
use rsfractal_tools::truth::{Errors, Escape, Truth, rendered};

/// Measures the LA prototype (`rsfractal_mandelbrot::la`) on saved views:
/// its table, then per pixel the passes of its measurement loop under each
/// variant, against the same loop with LA off — the production loop's
/// structure, BLA runs and exact steps — and, with `--truth`, how far each
/// variant's escape data strays from the truth.
///
/// Variants:
/// - `loop`, `loop0`: the production loop itself, with the orbit's table (as a
///   view with `linear_approximation` on draws) and without;
/// - `bla`: the model with LA off: what `iterate_carrying` does, pass for
///   pass;
/// - `la`: the production loop's: the longer of the row and the BLA run, latched
///   off at the first failure until the next rebase;
/// - `nolatch`: no latch, rows of any length;
/// - `first`: the row wherever one passes, rather than the longer of the two;
/// - `laonly`: no BLA, exact steps where no row passes;
/// - `la64`: `la` in f64, so its errors are the approximation's alone;
/// - `exact`, `exact64`: neither, only exact steps, in f32 and f64;
/// - a `+at` suffix runs the Approximation Transform first where the view has
///   one under the f32 gate alone; `+atX` also asks its `w`-space copy of the
///   view to be at least `X` wide (`la::model::select_transform`).
///
/// All but `la64` round every operation to f32's 24 bits at f64's exponent
/// range: scaled f32, without its range edge cases. `bla` against truth next
/// to the `cpu` row (the CPU renderer itself) shows how well that stands in
/// for the real loop.
///
/// `--root`, `--scale` and `--drop-tc` change how the table is cut. Heavy: run it
/// under `tools/perf_lock.py shared`.
#[derive(Parser)]
#[command(verbatim_doc_comment)]
struct Args {
    /// Draw at this size instead of the state's, keeping the zoom's width.
    #[arg(long, value_name = "WxH", value_parser = state::parse_size)]
    size: Option<(usize, usize)>,
    /// Override the state's budget.
    #[arg(long, value_name = "N")]
    iterations: Option<usize>,
    /// Measure how far each variant strays from `ground_truth`'s truth, of each
    /// exact pixel centre (`rsfractal_tools::truth`).
    #[arg(long)]
    truth: bool,
    /// Keep the truth here between runs.
    #[arg(long, value_name = "DIR")]
    cache: Option<String>,
    #[arg(long, value_name = "NAME,...", value_delimiter = ',', value_parser = variant,
        default_value = "loop0,loop,bla,la,exact")]
    variants: Vec<Variant>,
    /// Stop at the table, for its size and build time on a long orbit.
    #[arg(long, conflicts_with = "variants")]
    table_only: bool,
    /// The root a block length is taken as.
    #[arg(long, value_name = "R", default_value_t = LaOptions::default().root)]
    root: f64,
    /// `log2` of the scale on both thresholds.
    #[arg(long, value_name = "S", allow_negative_numbers = true, default_value_t = LaOptions::default().scale_log2)]
    scale: i32,
    /// Drop a composite's second half's own `T_c`, as both sources do.
    #[arg(long)]
    drop_tc: bool,
    /// Saved views: a `state.json`, or the directory holding one.
    #[arg(required = true, value_name = "STATE")]
    states: Vec<String>,
}

/// A model, and the least `w`-space extent its transform may have, if it runs
/// one.
type Modelled = (Model, Option<f64>);

#[derive(Clone)]
struct Variant {
    name: String,
    /// `None` for the production loop itself.
    model: Option<Modelled>,
}

/// The variant of this name.
fn variant(name: &str) -> Result<Variant, String> {
    let (base, at) = match name.split_once("+at") {
        Some((base, "")) => (base, Some(0.0)),
        Some((base, extent)) => (base, Some(extent.parse().map_err(|_| "+atX takes a number")?)),
        None => (name, None),
    };
    let model = match base {
        "loop" | "loop0" if at.is_none() => {
            return Ok(Variant {
                name: name.into(),
                model: None,
            });
        }
        "bla" => Model::BLA,
        "la" => Model::LA,
        "nolatch" => Model {
            latch: false,
            min_len: 1,
            ..Model::LA
        },
        "first" => Model {
            longest: false,
            ..Model::LA
        },
        "laonly" => Model {
            bla: false,
            ..Model::LA
        },
        "la64" => Model {
            f32: false,
            ..Model::LA
        },
        "exact" => Model {
            la: false,
            bla: false,
            ..Model::LA
        },
        "exact64" => Model {
            la: false,
            bla: false,
            f32: false,
            ..Model::LA
        },
        _ => return Err("no such variant, see --help".into()),
    };
    let model = Model {
        at: at.is_some(),
        ..model
    };
    Ok(Variant {
        name: name.into(),
        model: Some((model, at)),
    })
}

/// The truth at every exact pixel centre of `m`'s view, kept in `cache`.
fn cached_truth(m: &Mandelbrot, cache: Option<&str>, name: &str) -> Vec<Escape> {
    let path = cache.map(|dir| format!("{dir}/{name}_{}x{}.truth", m.width, m.height));
    if let Some(bytes) = path.as_ref().and_then(|p| std::fs::read(p).ok())
        && bytes.len() == m.width * m.height * 16
    {
        return bytes
            .as_chunks::<16>()
            .0
            .iter()
            .map(|c| {
                let (norm, n) = c.split_at(8);
                (
                    f64::from_le_bytes(norm.try_into().unwrap()),
                    u64::from_le_bytes(n.try_into().unwrap()) as usize,
                )
            })
            .collect();
    }
    let truth = Truth::new(m).escapes(Truth::exact);
    if let Some(path) = path {
        let bytes: Vec<u8> = truth
            .iter()
            .flat_map(|&(norm, n)| norm.to_le_bytes().into_iter().chain((n as u64).to_le_bytes()))
            .collect();
        std::fs::create_dir_all(std::path::Path::new(&path).parent().unwrap()).unwrap();
        std::fs::write(path, bytes).unwrap();
    }
    truth
}

fn main() {
    let options = Args::parse();
    for state in &options.states {
        let name = state::name(state);
        let mut m = state::load(state, options.size);
        if let Some(iterations) = options.iterations {
            m.max_iterations = iterations;
        }
        let (search, ()) = time(|| m.update_perturbation_state());
        let Some(orbit) = m.active_orbit().cloned() else {
            println!("{name}: drawn directly, no table");
            continue;
        };
        let (width, height, max_iterations, bailout) = (m.width, m.height, m.max_iterations, m.bailout);
        let pixels = width * height;

        // The orbit's own table, as the loop takes rows from, unless the
        // table is cut another way.
        let defaults = LaOptions::default();
        let cut = LaOptions {
            root: options.root,
            scale_log2: options.scale,
            restore_tc: !options.drop_tc,
        };
        let cut_as_the_loops =
            cut.scale_log2 == defaults.scale_log2 && cut.root == defaults.root && cut.restore_tc == defaults.restore_tc;
        let own;
        let (build, table) = if cut_as_the_loops {
            time(|| orbit.la_table())
        } else {
            let (build, table) = time(|| LaTable::build(&orbit.values, &cut));
            own = table;
            (build, &own)
        };
        let z = model::orbit_values(&orbit);
        let transforms = model::transforms(&z, &cut);
        let bytes = table.bytes();
        println!(
            "{name}: {width}x{height}, zoom {:.3e}, {max_iterations} iterations, orbit {} (escapes at {}), watched {}; \
             table {} rows in {} stages, {:.1} MB, built in {build:.1} ms (reference search {search:.0} ms)",
            m.zoom.x,
            orbit.values.len(),
            orbit.escape_iteration(),
            orbit.watches_interior(),
            table.rows.len(),
            table.stages.len(),
            bytes as f64 / 1e6,
        );
        for (s, (rows, mean)) in table.stage_summary().into_iter().enumerate() {
            let range = table.stages[s].clone();
            let open = table.rows[range.clone()].iter().filter(|r| r.t != 0.0).count();
            let Some(first) = table.rows.get(range.start).filter(|_| !range.is_empty()) else {
                println!("    stage {s}: no row kept");
                continue;
            };
            println!(
                "    stage {s}: {rows} rows of {mean:.1} on average, {open} open; first row {} long, log2 T {:.1}, log2 T_c {:.1}",
                first.len,
                first.t().log2(),
                first.tc().log2()
            );
        }
        // The view's centre from the reference, which sits `reference_offset`
        // from it.
        let (re, im) = m.reference_offset();
        let offset = [-re, -im];
        let selected = model::select_transform(&transforms, offset, (m.zoom.x, m.zoom.y), width, 0.0);
        for candidate in &transforms {
            println!(
                "    AT stage {}: {} long, log2|AB| {:.1}, w extent {:.3e}, log2 R² {:.1}, log2 T_c {:.1}, |RefC| {:.3e}{}",
                candidate.stage,
                candidate.len,
                candidate.ab.cheb().log2(),
                (candidate.ab.cheb().log2() + m.zoom.x.min(m.zoom.y).log2()).exp2(),
                candidate.sqr_escape.log2(),
                candidate.tc.log2(),
                candidate.ref_c.cheb().to_f64(),
                if selected.is_some_and(|a| a.stage == candidate.stage) {
                    "  <- selected"
                } else {
                    ""
                }
            );
        }

        let truth = options.truth.then(|| {
            let started = Instant::now();
            let truth = cached_truth(&m, options.cache.as_deref(), &name);
            let inside = truth.iter().filter(|p| p.1 >= max_iterations).count();
            println!(
                "    truth and cpu in {:.1}s, {:.1}% inside; cpu vs truth: {}",
                started.elapsed().as_secs_f64(),
                100.0 * inside as f64 / pixels as f64,
                Errors::of(&rendered(&m), &truth, max_iterations)
            );
            truth
        });

        let basis = m.perturbation_basis(width as f64, height as f64);
        let mut base_passes = None;
        let variants = if options.table_only { &[][..] } else { &options.variants };
        for Variant { name, model } in variants {
            let started = Instant::now();
            let (data, tally) = match *model {
                None => production(&orbit, &basis, width, pixels, max_iterations, bailout, name == "loop"),
                Some(model) => modelled(model, &orbit, &z, table, &transforms, offset, &m, &basis, pixels),
            };

            let mut escapes = vec![(0.0, 0); pixels];
            for (index, result) in data {
                escapes[index] = result;
            }
            let per = |v: u64| v as f64 / pixels as f64;
            let passes = per(tally.passes);
            let base = *base_passes.get_or_insert(passes);
            let stages: Vec<String> = tally
                .la_by_stage
                .iter()
                .enumerate()
                .filter(|&(_, &n)| n > 0)
                .map(|(s, &n)| format!("{s}:{:.2}", per(n)))
                .collect();
            println!(
                "  {name:<11} {:7.1} passes ({:5.2}x): rows {:.2} covering {:.0} [{}], runs {:.1}, steps {:.1}; \
                 prepares {:.1}, tests {:.1}, disarms {:.2}, short {:.2}; AT {:.1}% of pixels, {:.1} iterations; \
                 rebases {:.2}, settled {:.1}%; {:.1} iterations ({:.1}s)",
                passes,
                base / passes,
                per(tally.la_rows),
                per(tally.la_iterations),
                stages.join(" "),
                per(tally.bla_runs),
                per(tally.steps),
                per(tally.prepares),
                per(tally.la_tests),
                per(tally.disarms),
                per(tally.short),
                100.0 * per(tally.at_pixels),
                per(tally.at_iterations),
                per(tally.rebases),
                100.0 * per(tally.settled),
                per(tally.iterations),
                started.elapsed().as_secs_f64(),
            );
            if let Some(truth) = &truth {
                println!("  {:<11} vs truth: {}", "", Errors::of(&escapes, truth, max_iterations));
            }
        }
    }
}

/// Each pixel's index and `(|z|², iterations)`.
type Escapes = Vec<(usize, Escape)>;

/// The production loop itself over every pixel, with the orbit's LA table or
/// without, its tally in the model's terms.
#[allow(clippy::too_many_arguments)]
fn production(
    orbit: &ReferenceOrbit,
    basis: &PerturbationBasis,
    width: usize,
    pixels: usize,
    max_iterations: usize,
    bailout: f32,
    linear: bool,
) -> (Escapes, Tally) {
    let (data, tally) = (0..pixels)
        .into_par_iter()
        .map(|index| {
            let (x, y) = pixel_centre(index, width);
            let (d, k) = (basis.at(x, y), basis.scale_exponent);
            let (norm_sq, n, tally) = if linear {
                tally_perturbation_linear(orbit, d, k, max_iterations, bailout, None)
            } else {
                let mut tally = LoopTally {
                    pixels: 1,
                    ..LoopTally::default()
                };
                let (norm_sq, n) = iterate_tallied(orbit, d, k, max_iterations, bailout, &mut tally, None);
                tally.iterations = n as u64;
                (norm_sq, n, tally)
            };
            (vec![(index, (norm_sq as f64, n))], tally)
        })
        .reduce(
            || (Vec::new(), LoopTally::default()),
            |(mut a, ta), (b, tb)| {
                a.extend(b);
                (a, ta.merge(&tb))
            },
        );
    let runs: u64 = tally.runs.iter().sum();
    let covered: u64 = tally.runs.iter().enumerate().map(|(j, &n)| n << j).sum();
    let tally = Tally {
        pixels: tally.pixels,
        iterations: tally.iterations,
        passes: tally.passes,
        la_rows: tally.rows,
        la_iterations: tally.row_iterations,
        bla_runs: runs,
        bla_iterations: covered,
        steps: tally.passes - tally.rows - runs,
        rebases: tally.rebases,
        ..Tally::default()
    };
    (data, tally)
}

/// The measurement model of a variant over every pixel.
#[allow(clippy::too_many_arguments)]
fn modelled(
    (model, extent): Modelled,
    orbit: &ReferenceOrbit,
    z: &[Cx],
    table: &LaTable,
    transforms: &[AtCandidate],
    offset: [f64; 2],
    m: &Mandelbrot,
    basis: &PerturbationBasis,
    pixels: usize,
) -> (Escapes, Tally) {
    let at =
        extent.and_then(|extent| model::select_transform(transforms, offset, (m.zoom.x, m.zoom.y), m.width, extent));
    let (width, max_iterations, bailout) = (m.width, m.max_iterations, m.bailout);
    (0..pixels)
        .into_par_iter()
        .fold(
            || (Vec::new(), Tally::default()),
            |(mut data, mut tally), index| {
                let (x, y) = pixel_centre(index, width);
                let result = model::iterate(
                    orbit,
                    z,
                    table,
                    at,
                    &model,
                    basis.at(x, y),
                    basis.scale_exponent,
                    max_iterations,
                    bailout,
                    &mut tally,
                );
                data.push((index, result));
                (data, tally)
            },
        )
        .reduce(
            || (Vec::new(), Tally::default()),
            |(mut a, mut ta), (b, tb)| {
                a.extend(b);
                ta.add(&tb);
                (a, ta)
            },
        )
}
