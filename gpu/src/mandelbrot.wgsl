// The direct loop. Must match `Mandelbrot::iterate_inner` bit for bit; see common.wgsl.

// Must match `Params` in renderer.rs.
struct Params {
    stripes: Stripes,
    step_x: vec2f,
    step_y: vec2f,
    origin: vec2f,
    bailout: f32,
    max_iterations: u32,
    distance_scale: i32,
    distance_bias: f32,
    // The steps over 2^scale_exponent, for the head starts.
    d_step_x: vec2f,
    d_step_y: vec2f,
    scale_exponent: i32,
}

@group(0) @binding(0)
var<uniform> params: Params;

// Iterations between checks for a finished pixel.
const PASSES: u32 = 128u;

// Steps between tests, which cost as much as a step or two.
const BLOCK: u32 = 16u;
// With stripes the steps cost more, and so does making a block again.
const STRIPED_BLOCK: u32 = 4u;

struct Orbit {
    z: vec2f,
    dz: Dzdc,
    sums: StripeSum,
}

fn step(o: ptr<function, Orbit>, c: vec2f) {
    let z = (*o).z;
    if SHADED {
        (*o).dz = dz_advance((*o).dz, 2.0 * z);
    }
    // Avoids the cancellation in re^2 - im^2.
    (*o).z = vec2f(fma(z.x - z.y, z.x + z.y, c.x), fma(2.0 * z.x, z.y, c.y));
    if STRIPED {
        (*o).sums = stripe_add(params.stripes, density_of(params.stripes), vec2f((*o).sums.sum, (*o).sums.weight), (*o).z);
    }
}

fn four_steps(o: ptr<function, Orbit>, c: vec2f) {
    step(o, c);
    step(o, c);
    step(o, c);
    step(o, c);
}

@compute @workgroup_size(WORKGROUP)
fn iterate() {
    let pixels = region_pixels();

    var pixel: vec2u;
    var c: vec2f;
    var o: Orbit;
    var iterations: u32;
    // |z|^2 at the last escape test.
    var norm: f32;
    // Brent's cycle detection.
    var old: vec2f;
    var brent_power: u32;
    var brent_lambda: u32;
    var done = true;

    loop {
        if done {
            let index = take_pixel();
            if index >= pixels {
                break;
            }
            pixel = pixel_at(index);
            if !in_region(pixel) {
                continue;
            }
            let at = centre_of(pixel);
            c = fma(vec2f(at.x), params.step_x, at.y * params.step_y) + params.origin;
            o.z = vec2f(0.0, 0.0);
            iterations = 0u;
            norm = 0.0;
            if SHADED {
                o.dz = dz_new();
            }
            if STRIPED {
                o.sums = stripe_new();
            }
            old = vec2f(0.0, 0.0);
            brent_power = 1u;
            brent_lambda = 1u;
            // `Mandelbrot::is_interior`.
            let im2 = c.y * c.y;
            let x = c.x - 0.25;
            let q = fma(x, x, im2);
            let p2 = c.x + 1.0;
            done = q * (q + x) < 0.25 * im2 || fma(p2, p2, im2) < 0.0625;
            if !done {
                let start = start_of(at);
                if start.n > 0u {
                    o.z = scaled(start.w, start.k);
                    iterations = start.n;
                    if SHADED {
                        let e = start.k - params.scale_exponent;
                        o.dz = dz_from(start.slope, e);
                    }
                }
            }
        }
        var escaped = false;
        let passes = select(min(PASSES, params.max_iterations - iterations), 0u, done);
        // A point that escapes only gets larger, up to infinity or NaN, so the last step of a block
        // tells. The block is then made again step by step.
        let block = select(BLOCK, STRIPED_BLOCK, STRIPED);
        var singles = passes % block;
        for (var i = passes / block; i > 0u; i--) {
            let before = o;
            // One less than a block. Written out, as a loop is far slower.
            if !STRIPED {
                four_steps(&o, c);
                four_steps(&o, c);
                four_steps(&o, c);
            }
            step(&o, c);
            step(&o, c);
            step(&o, c);
            if bitcast<u32>(norm_sq(o.z)) > bitcast<u32>(params.bailout) {
                o = before;
                singles = block;
                break;
            }
            step(&o, c);
            if SHADED {
                o.dz = dz_normalise(o.dz);
            }
            iterations += block;
            // This finds cycles of any length, as `old` is some blocks back.
            if all(o.z == old) {
                done = true;
                break;
            }
            brent_lambda -= 1u;
            if brent_lambda == 0u {
                old = o.z;
                brent_power *= 2u;
                brent_lambda = brent_power;
            }
        }
        for (var i = select(singles, 0u, done); i > 0u; i--) {
            norm = norm_sq(o.z);
            if norm > params.bailout {
                escaped = true;
                break;
            }
            step(&o, c);
            iterations += 1u;
        }
        if SHADED {
            o.dz = dz_normalise(o.dz);
        }
        done = done || escaped || iterations >= params.max_iterations;
        if done {
            let distance = Distance(params.distance_scale, params.distance_bias);
            var stripes = 0.0;
            if STRIPED {
                stripes = stripe_average(params.stripes, o.sums, norm);
            }
            keep(pixel, escaped, iterations, norm, o.z, stripes, o.dz, distance);
        }
    }
}
