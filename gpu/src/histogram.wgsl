// Bins the escapes' smoothed counts, `range` first and then `count`. Must match histogram.rs
// bit for bit.

struct Counts {
    // !lo and hi as bits, which sort like the (non-negative) values, so both are an atomicMax
    // from zero.
    not_lo: atomic<u32>,
    hi: atomic<u32>,
    bins: array<atomic<u32>, BINS>,
}

@group(0) @binding(0)
var escapes: texture_2d<u32>;

@group(0) @binding(1)
var<storage, read_write> counts: Counts;

var<workgroup> group_not_lo: atomic<u32>;
var<workgroup> group_hi: atomic<u32>;

// `histogram::bin_scale`.
fn histogram_scale(lo: f32, hi: f32) -> f32 {
    let top = log2_(max(hi - lo, 0.0) + 1.0);
    if top > 0.0 {
        return f32(BINS) * stripe_recip(top);
    }
    return 0.0;
}

// `histogram::bin`.
fn histogram_bin(mu: f32, lo: f32, scale: f32) -> u32 {
    let key = log2_(max(mu - lo, 0.0) + 1.0);
    return min(u32(key * scale), BINS - 1u);
}

// Reduced per workgroup first, for less contention.
@compute @workgroup_size(COUNT_TILE, COUNT_TILE)
fn range(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) local: u32) {
    let size = textureDimensions(escapes);
    if id.x < size.x && id.y < size.y {
        let escape = textureLoad(escapes, id.xy, 0).xy;
        if escape.x != NOT_ESCAPED {
            let bits = plane_bits(smoothed_count(bitcast<f32>(escape.y), escape.x));
            atomicMax(&group_not_lo, ~bits);
            atomicMax(&group_hi, bits);
        }
    }
    workgroupBarrier();
    let not_lo = atomicLoad(&group_not_lo);
    if local == 0u && not_lo != 0u {
        atomicMax(&counts.not_lo, not_lo);
        atomicMax(&counts.hi, atomicLoad(&group_hi));
    }
}

@compute @workgroup_size(COUNT_TILE, COUNT_TILE)
fn count(@builtin(global_invocation_id) id: vec3u) {
    let size = textureDimensions(escapes);
    if id.x >= size.x || id.y >= size.y {
        return;
    }
    let escape = textureLoad(escapes, id.xy, 0).xy;
    if escape.x == NOT_ESCAPED {
        return;
    }
    let lo = bitcast<f32>(~atomicLoad(&counts.not_lo));
    let hi = bitcast<f32>(atomicLoad(&counts.hi));
    let mu = smoothed_count(bitcast<f32>(escape.y), escape.x);
    atomicAdd(&counts.bins[histogram_bin(mu, lo, histogram_scale(lo, hi))], 1u);
}
