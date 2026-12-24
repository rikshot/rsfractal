// Replaced by no_stripes.wgsl in pipelines without stripes.
const STRIPED: bool = true;

// `stripes::StripeTable`: a decay and a weight per run level, then from STRIPE_RUNS on the
// reference's sums.
@group(1) @binding(0)
var<storage, read> stripe_table: array<f32>;

fn stripe_table_at(i: u32) -> f32 {
    return stripe_table[i];
}
