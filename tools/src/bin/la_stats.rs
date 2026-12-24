use std::hash::{DefaultHasher, Hash, Hasher};
use std::time::Instant;

use clap::Parser;
use rayon::prelude::*;
use rsfractal_mandelbrot::la::model::{self, Model, Tally};
use rsfractal_mandelbrot::la::{LaOptions, LaTable};
use rsfractal_mandelbrot::mandelbrot::Mandelbrot;
use rsfractal_mandelbrot::perturbation::{LoopTally, ReferenceOrbit, tally_perturbation};
use rsfractal_mandelbrot::wide::Cx;
use rsfractal_tools::state::SizedStates;
use rsfractal_tools::sweep::deltas;
use rsfractal_tools::timing::time;
use rsfractal_tools::truth::{Errors, Escape, Truth, rendered};

/// Measures the LA table on saved views: its size and build time, then the passes
/// per pixel of each variant of the loop, relative to the first.
///
/// - `loop`, `loop0`: the production loop with and without LA rows
/// - `la`, `bla`: models of those two; after a row fails, `la` tries no more until
///   the next rebase
/// - `nolatch`: `la`, but always trying rows, of any length
/// - `first`: `la`, but taking a row even where a BLA run is longer
/// - `laonly`: `la` without BLA runs
/// - `la64`: `la` in f64
/// - `exact`, `exact64`: exact steps only, in f32 and f64
///
/// Slow: run it under `tools/perf_lock.py shared`.
#[derive(Parser)]
#[command(verbatim_doc_comment)]
struct Args {
    /// Override the state's budget.
    #[arg(long, alias = "iterations", value_name = "N")]
    budget: Option<usize>,
    /// Also compare each variant with the truth.
    #[arg(long)]
    truth: bool,
    /// Keep the truth here between runs.
    #[arg(long, value_name = "DIR")]
    cache: Option<String>,
    #[arg(long, value_name = "NAME,...", value_delimiter = ',', value_parser = variant,
        default_value = "loop0,loop,bla,la,exact")]
    variants: Vec<Variant>,
    /// Only build the table.
    #[arg(long, conflicts_with = "variants")]
    table_only: bool,
    /// Larger roots give longer blocks.
    #[arg(long, value_name = "R", default_value_t = LaOptions::default().root)]
    root: f64,
    /// log2 of the scale on both validity thresholds.
    #[arg(long, value_name = "S", allow_negative_numbers = true, default_value_t = LaOptions::default().scale_log2)]
    scale: i32,
    /// Leave the second half's `T_c` out of a merged row's threshold.
    #[arg(long)]
    drop_tc: bool,
    #[command(flatten)]
    views: SizedStates,
}

#[derive(Clone)]
struct Variant {
    name: String,
    /// `None` is the production loop.
    model: Option<Model>,
}

fn variant(name: &str) -> Result<Variant, String> {
    let model = match name {
        "loop" | "loop0" => None,
        "bla" => Some(Model::BLA),
        "la" => Some(Model::LA),
        "nolatch" => Some(Model {
            latch: false,
            min_len: 1,
            ..Model::LA
        }),
        "first" => Some(Model {
            longest: false,
            ..Model::LA
        }),
        "laonly" => Some(Model {
            bla: false,
            ..Model::LA
        }),
        "la64" => Some(Model {
            f32: false,
            ..Model::LA
        }),
        "exact" => Some(Model {
            la: false,
            bla: false,
            ..Model::LA
        }),
        "exact64" => Some(Model {
            la: false,
            bla: false,
            f32: false,
            ..Model::LA
        }),
        _ => return Err("no such variant, see --help".into()),
    };
    Ok(Variant {
        name: name.into(),
        model,
    })
}

fn cached_truth(m: &Mandelbrot, cache: Option<&str>, name: &str) -> Vec<Escape> {
    let mut view = DefaultHasher::new();
    m.save_state().hash(&mut view);
    let path = cache.map(|dir| format!("{dir}/{name}_{:016x}.truth", view.finish()));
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
    for (name, mut m) in options.views.load() {
        if let Some(budget) = options.budget {
            m.max_iterations = budget;
        }
        let (search, ()) = time(|| m.update_perturbation_state());
        let Some(orbit) = m.active_orbit() else {
            println!("{name}: drawn directly, no table");
            continue;
        };
        let (width, height, max_iterations) = (m.width, m.height, m.max_iterations);
        let pixels = width * height;

        let defaults = LaOptions::default();
        let cut = LaOptions {
            root: options.root,
            scale_log2: options.scale,
            restore_tc: !options.drop_tc,
        };
        let cut_as_the_loops =
            cut.scale_log2 == defaults.scale_log2 && cut.root == defaults.root && cut.restore_tc == defaults.restore_tc;
        // Rebuilt to time it, except for an orbit with a short cycle, which has none (`ReferenceOrbit::la_table`).
        let (build, table) = if cut_as_the_loops && orbit.la_table().rows.is_empty() {
            (0.0, LaTable::default())
        } else {
            time(|| LaTable::build(&orbit.values, &cut))
        };
        let z = model::orbit_values(orbit);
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
        for (s, range) in table.stages.iter().enumerate() {
            let rows = &table.rows[range.clone()];
            let Some(first) = rows.first() else {
                println!("    stage {s}: no row kept");
                continue;
            };
            let covered: u64 = rows.iter().map(|row| row.len as u64).sum();
            println!(
                "    stage {s}: {} rows of {:.1} on average, {} open; first row {} long, log2 T {:.1}, log2 T_c {:.1}",
                rows.len(),
                covered as f64 / rows.len() as f64,
                rows.iter().filter(|row| row.t != 0.0).count(),
                first.len,
                first.t().log2(),
                first.tc().log2()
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

        let mut base_passes = None;
        let variants = if options.table_only { &[][..] } else { &options.variants };
        for Variant { name, model } in variants {
            let started = Instant::now();
            let (escapes, tally) = match model {
                None => production(&m, orbit, name == "loop"),
                Some(model) => modelled(&m, orbit, &z, &table, model),
            };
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
                 prepares {:.1}, tests {:.1}, disarms {:.2}, short {:.2}; \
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

fn production(m: &Mandelbrot, orbit: &ReferenceOrbit, rows: bool) -> (Vec<Escape>, Tally) {
    let basis = m.perturbation_basis();
    let mut escapes = vec![(0.0, 0); m.width * m.height];
    let tally = escapes
        .par_iter_mut()
        .zip(deltas(m, &basis))
        .map(|(escape, d)| {
            let k = basis.scale_exponent;
            let (norm_sq, tally) = tally_perturbation(orbit, d, k, m.max_iterations, m.bailout, None, rows);
            *escape = (norm_sq as f64, tally.iterations as usize);
            tally
        })
        .reduce(LoopTally::default, |a, b| a.merge(&b));
    let runs = tally.runs_taken();
    let tally = Tally {
        iterations: tally.iterations,
        passes: tally.passes,
        la_rows: tally.rows,
        la_iterations: tally.row_iterations,
        bla_runs: runs,
        steps: tally.passes - tally.rows - runs,
        rebases: tally.rebases,
        ..Tally::default()
    };
    (escapes, tally)
}

fn modelled(m: &Mandelbrot, orbit: &ReferenceOrbit, z: &[Cx], table: &LaTable, model: &Model) -> (Vec<Escape>, Tally) {
    let basis = m.perturbation_basis();
    let mut escapes = vec![(0.0, 0); m.width * m.height];
    let tally = escapes
        .par_iter_mut()
        .zip(deltas(m, &basis))
        .fold(Tally::default, |mut tally, (escape, d)| {
            let k = basis.scale_exponent;
            *escape = model::iterate(orbit, z, table, model, d, k, m.max_iterations, m.bailout, &mut tally);
            tally
        })
        .reduce(Tally::default, |mut a, b| {
            a.add(&b);
            a
        });
    (escapes, tally)
}
