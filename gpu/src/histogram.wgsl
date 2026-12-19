// The histogram mapping's counts, mandelbrot/src/histogram.rs on the GPU:
// the range of each escaped pixel's smoothed count, then how many fall in
// each bin over it, read from the escape plane the iteration left. Integers
// and atomics throughout, so the order the GPU takes the pixels in cannot
// matter; the key each pixel is counted under is the CPU's arithmetic
// (bin_scale and bin there), under the rules of common.wgsl. The CPU reads
// the counts back and works out the quantiles the colour pass ranks by.
// Compiled as common.wgsl, no_stripes.wgsl and this, and checked: it has no
// loop.

const BINS: u32 = 4096u;

struct Counts {
    // !lo and hi, as bits: for a count that is never negative, the order of
    // the bits is the order of the values, and each is found as a maximum
    // from the zeroed buffer.
    not_lo: atomic<u32>,
    hi: atomic<u32>,
    bins: array<atomic<u32>, 4096>,
}

@group(0) @binding(0)
var escapes: texture_2d<u32>;

@group(0) @binding(1)
var<storage, read_write> counts: Counts;

var<workgroup> group_not_lo: atomic<u32>;
var<workgroup> group_hi: atomic<u32>;

// histogram::bin_scale: bins a key apart over the range, zero for none.
fn histogram_scale(lo: f32, hi: f32) -> f32 {
    let top = log2_(max(hi - lo, 0.0) + 1.0);
    if top > 0.0 {
        return f32(BINS) * stripe_recip(top);
    }
    return 0.0;
}

// histogram::bin.
fn histogram_bin(mu: f32, lo: f32, scale: f32) -> u32 {
    let key = log2_(max(mu - lo, 0.0) + 1.0);
    return min(u32(key * scale), BINS - 1u);
}

// The range, a workgroup's first, so the global atomics see one value from
// each rather than one from each pixel.
@compute @workgroup_size(16, 16)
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

@compute @workgroup_size(16, 16)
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
