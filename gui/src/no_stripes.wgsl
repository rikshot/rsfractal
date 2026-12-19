// The twin of stripes.wgsl for every pipeline that does not stripe: the loops'
// `if STRIPED` blocks are compiled out, and no table is bound.
const STRIPED: bool = false;

fn stripe_table_at(i: u32) -> f32 {
    return 0.0;
}
