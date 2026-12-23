use clap::Parser;
use rayon::prelude::*;
use rsfractal_mandelbrot::mandelbrot::pixel_centre;
use rsfractal_mandelbrot::perturbation::{Pass, ReferenceOrbit, Tally, iterate_tallied, unsplit};
use rsfractal_tools::state;
use rsfractal_tools::truth::{Truth, ldexp, perturbed};

/// Which pixels the perturbation loop calls inside that escape, or escaped
/// that are inside, and which pass of the loop made them so.
///
/// Per state: the truth as `ground_truth` takes it (each exact pixel centre,
/// and the floor, each centre as the renderer's f32 `δc` has it), then the
/// production loop with its table and the same loop with an empty one, each
/// counted against both, split by direction.
#[derive(Parser)]
#[command(verbatim_doc_comment)]
struct Args {
    /// Draw at this size instead of the state's, keeping the zoom's width.
    #[arg(long, value_name = "WxH", value_parser = state::parse_size)]
    size: Option<(usize, usize)>,
    /// List the first N pixels the production loop gets wrong against the floor.
    #[arg(long, value_name = "N", default_value_t = 0)]
    show: usize,
    /// Replay this pixel's production loop pass by pass against its floor orbit
    /// and print the passes past which the correction's relative error grew the
    /// most. May be given more than once.
    #[arg(long = "trace", value_name = "INDEX")]
    traces: Vec<usize>,
    /// Saved views: a `state.json`, or the directory holding one.
    #[arg(required = true, value_name = "STATE")]
    states: Vec<String>,
}

#[derive(Default)]
struct Passes(Vec<Pass>);

impl Tally for Passes {
    fn pass(&mut self, pass: &Pass) {
        self.0.push(*pass);
    }
}

/// Inside/out counts of `a` against `b`: called inside but escaping, called
/// escaped but inside.
fn wrong(a: &[usize], b: &[usize], max_iterations: usize) -> (usize, usize) {
    a.iter().zip(b).fold((0, 0), |(capped, escaped), (&p, &q)| {
        (
            capped + (p >= max_iterations && q < max_iterations) as usize,
            escaped + (p < max_iterations && q >= max_iterations) as usize,
        )
    })
}

fn main() {
    let Args {
        size,
        show,
        traces,
        states,
    } = Args::parse();
    for state in states {
        let m = state::ready(&state, size);
        let Some(orbit) = m.active_orbit().cloned() else {
            println!("{state}: drawn directly");
            continue;
        };
        let (width, height, max_iterations, bailout) = (m.width, m.height, m.max_iterations, m.bailout);
        let pixels = width * height;
        let basis = m.perturbation_basis(width as f64, height as f64);
        let reference = Truth::new(&m);
        let counts = |at| -> Vec<usize> { reference.escapes(at).into_iter().map(|(_, n)| n).collect() };
        let (truth, floor) = (counts(Truth::exact), counts(Truth::as_rendered));
        let run = |orbit: &ReferenceOrbit| -> Vec<usize> {
            (0..pixels)
                .into_par_iter()
                .map(|i| {
                    let (x, y) = pixel_centre(i, width);
                    iterate_tallied(
                        orbit,
                        basis.at(x, y),
                        basis.scale_exponent,
                        max_iterations,
                        bailout,
                        &mut (),
                        None,
                    )
                    .1
                })
                .collect()
        };
        let bare = orbit.without_bla();
        let production = run(&orbit);
        let no_table = run(&bare);
        let inside = truth.iter().filter(|&&n| n >= max_iterations).count();
        println!(
            "{state}: {width}x{height}, {max_iterations} iterations, table {} levels, reference {} long, watched {}, {:.1}% inside",
            orbit.bla.levels(),
            orbit.values.len(),
            orbit.watches_interior(),
            100.0 * inside as f64 / pixels as f64
        );
        let pct = |n: usize| 100.0 * n as f64 / pixels as f64;
        for (name, data) in [("floor", &floor), ("production", &production), ("no table", &no_table)] {
            let (c_t, e_t) = wrong(data, &truth, max_iterations);
            let (c_f, e_f) = wrong(data, &floor, max_iterations);
            let counts = data
                .iter()
                .zip(&truth)
                .filter(|&(&p, &q)| p < max_iterations && q < max_iterations && p != q)
                .count();
            println!(
                "  {name:<11} vs truth: capped {:.3}% escaped {:.3}% count {:.3}%   vs floor: capped {:.3}% escaped {:.3}%",
                pct(c_t),
                pct(e_t),
                pct(counts),
                pct(c_f),
                pct(e_f)
            );
        }
        let mut listed = 0;
        for i in 0..pixels {
            if listed >= show {
                break;
            }
            if (production[i] >= max_iterations) != (floor[i] >= max_iterations) {
                println!(
                    "    pixel {i} ({}, {}): truth {} floor {} production {} no table {}",
                    i % width,
                    i / width,
                    truth[i],
                    floor[i],
                    production[i],
                    no_table[i]
                );
                listed += 1;
            }
        }

        // The stored orbit the loops read, not the truth's.
        let values: Vec<[f64; 2]> = orbit.values.iter().map(|&v| unsplit(v)).collect();
        for &index in &traces {
            let (x, y) = pixel_centre(index, width);
            let d = basis.at(x, y);
            let k0 = basis.scale_exponent;
            // Per iteration the reference index and the correction `(w, k)`.
            let mut exact = Vec::new();
            perturbed(&values, d.map(f64::from), k0, max_iterations, bailout as f64, |at| {
                exact.push((at.m, at.w, at.k))
            });
            let mut passes = Passes::default();
            let (_, n_end) = iterate_tallied(&orbit, d, k0, max_iterations, bailout, &mut passes, None);
            println!(
                "  trace pixel {index}: exact f64 around the same orbit {} production {n_end}, {} passes",
                exact.len(),
                passes.0.len()
            );
            let mut n = 0;
            let mut last_error = 0.0f64;
            let describe = |pass: &Pass| {
                let ([b_re, b_im], k_b) = pass.before;
                let ([a_re, a_im], k_a) = pass.after;
                let at = pass.m + pass.stride;
                let z = values[at];
                format!(
                    "m {} stride {} rescaled {} w ({b_re:.4e}, {b_im:.4e})·2^{k_b} → ({a_re:.4e}, {a_im:.4e})·2^{k_a}, Z(end) ({:.4e}, {:.4e})",
                    pass.m, pass.stride, pass.rescaled, z[0], z[1]
                )
            };
            for (p_index, pass) in passes.0.iter().enumerate() {
                n += pass.stride;
                let ([w_re, w_im], k_p) = pass.after;
                let at = pass.m + pass.stride;
                let Some(&(m_t, w_t, k_t)) = exact.get(n - 1) else {
                    println!("    n {n}: past the exact loop's escape");
                    break;
                };
                if m_t != at {
                    println!("    n {n}: production at m {at}, exact at m {m_t}");
                    for earlier in &passes.0[p_index.saturating_sub(4)..=p_index] {
                        println!("      production {}", describe(earlier));
                    }
                    let from = n.saturating_sub(pass.stride + 3);
                    for (j, &(m_e, w_e, k_e)) in exact.iter().enumerate().take(n + 2).skip(from) {
                        println!(
                            "      exact n {} m {m_e} log2|δ| {:.2} w ({:.4e}, {:.4e})·2^{k_e}",
                            j + 1,
                            w_e[0].hypot(w_e[1]).log2() + k_e as f64,
                            w_e[0],
                            w_e[1]
                        );
                    }
                    break;
                }
                let got = [ldexp(w_re as f64, k_p - k_t), ldexp(w_im as f64, k_p - k_t)];
                let error = (got[0] - w_t[0]).hypot(got[1] - w_t[1]) / w_t[0].hypot(w_t[1]);
                if error > 4.0 * last_error.max(1e-6) || n == n_end || n + 600 > (exact.len().min(n_end)) {
                    let ([b_re, b_im], k_b) = pass.before;
                    let lz = |i: usize| values[i][0].hypot(values[i][1]).log2();
                    println!(
                        "    n {n:5} m {:5} stride {:4} rescaled {:5} log2|Z(m)| {:7.1} log2|Z(end)| {:7.1} log2|δ| before {:7.1} after {:7.1} → error {error:.3e}",
                        pass.m,
                        pass.stride,
                        pass.rescaled,
                        lz(pass.m),
                        lz(at),
                        (b_re as f64).hypot(b_im as f64).log2() + k_b as f64,
                        w_t[0].hypot(w_t[1]).log2() + k_t as f64,
                    );
                }
                last_error = last_error.max(error);
            }
        }
    }
}
