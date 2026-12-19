// Compiled between common.wgsl and a fractal shader for the pipelines that sum
// the stripe average (mandelbrot/src/stripes.rs): the loops' `if STRIPED`
// blocks run, and a run of the BLA table reads the reference's sums from the
// table bound here. Its twin, no_stripes.wgsl, is compiled into every other
// pipeline, which then reads nothing here and binds nothing.
const STRIPED: bool = true;

// stripes::StripeTable: per level of runs, the decay over a run's skipped
// terms and the weight they fill; from STRIPE_RUNS on, the reference's own
// weighted stripe sum at each index.
@group(1) @binding(0)
var<storage, read> stripe_table: array<f32>;

fn stripe_table_at(i: u32) -> f32 {
    return stripe_table[i];
}
