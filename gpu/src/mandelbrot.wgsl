// The direct loop, as Mandelbrot::iterate_inner runs it, operation for
// operation -- see the invariant at the top of mandelbrot/src/float.rs and in
// common.wgsl. Change one side, change both.

// One affine map from pixel to c, rather than a pair of independent ranges: a
// rotated view no longer steps along the axes, so x and y each contribute to
// both components. The viewport size is already divided out of the steps.
struct Params {
    // Read only where the module stripes (stripes.wgsl). First, where a struct
    // in a uniform starts on 16 bytes without padding.
    stripes: Stripes,
    step_x: vec2f,
    step_y: vec2f,
    origin: vec2f,
    bailout: f32,
    max_iterations: u32,
    // Distance's two, read only where SHADED, which also carries dz/dc.
    // Apart, since a struct in a uniform starts on 16 bytes.
    distance_scale: i32,
    distance_bias: f32,
}

@group(0) @binding(0)
var<uniform> params: Params;

// Passes between looks at whether a worker needs a new pixel: 8 to 64 time
// within a few percent of each other.
const PASSES: u32 = 16u;

// Every pixel of the region, shared out among the invocations as pixels.wgsl
// has it: each takes a pixel, iterates it PASSES passes at a time, keeps it
// once it is done and takes another.
@compute @workgroup_size(64)
fn iterate() {
    let pixels = region_pixels();

    // A pixel's state, set where it is taken.
    var pixel = vec2u(0u);
    var c_re = 0.0;
    var c_im = 0.0;
    var z_re = 0.0;
    var z_im = 0.0;
    var iterations = 0u;
    // |z|^2 of the last value tested, which is what an escape is coloured by.
    var norm = 0.0;
    var dz = dz_new();
    var sums = stripe_new();
    // Brent's cycle detection state
    var old_re = 0.0;
    var old_im = 0.0;
    var brent_power = 1u;
    var brent_lambda = 1u;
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
            // Fused throughout, as ViewBasis::at and Mandelbrot::iterate are:
            // see common.wgsl.
            let c = fma(vec2f(at.x), params.step_x, at.y * params.step_y) + params.origin;
            c_re = c.x;
            c_im = c.y;
            z_re = 0.0;
            z_im = 0.0;
            iterations = 0u;
            norm = 0.0;
            if SHADED {
                dz = dz_new();
            }
            if STRIPED {
                sums = stripe_new();
            }
            old_re = 0.0;
            old_im = 0.0;
            brent_power = 1u;
            brent_lambda = 1u;
            let im2 = c_im * c_im;
            let x = c_re - 0.25;
            let q = fma(x, x, im2);
            let p2 = c_re + 1.0;
            done = q * (q + x) < 0.25 * im2 || fma(p2, p2, im2) < 0.0625;
        }
        for (var i = 0u; i < PASSES; i++) {
            if done || iterations >= params.max_iterations {
                done = true;
                break;
            }
            norm = norm_sq(vec2f(z_re, z_im));
            if norm > params.bailout {
                done = true;
                break;
            }
            if SHADED {
                dz = dz_step(dz, 2.0 * vec2f(z_re, z_im));
            }
            // (re - im)(re + im) rather than re^2 - im^2: no cancellation, so
            // the one rounding is relative to the result.
            let new_re = fma(z_re - z_im, z_re + z_im, c_re);
            z_im = fma(2.0 * z_re, z_im, c_im);
            z_re = new_re;
            if STRIPED {
                sums = stripe_add(params.stripes, vec2f(sums.sum, sums.weight), vec2f(z_re, z_im));
            }

            // Brent's cycle detection (exact equality for direct f32 iteration)
            if z_re == old_re && z_im == old_im {
                done = true;
                break;
            }
            brent_lambda -= 1u;
            if brent_lambda == 0u {
                old_re = z_re;
                old_im = z_im;
                brent_power *= 2u;
                brent_lambda = brent_power;
            }

            iterations += 1u;
        }
        if done {
            var planes = not_escaped();
            if norm > params.bailout {
                planes.escape = vec2u(iterations, bitcast<u32>(norm));
                if EXTRA {
                    let distance = Distance(params.distance_scale, params.distance_bias);
                    planes.extra = extra_plane(params.stripes, sums, norm, vec2f(z_re, z_im), dz, distance, SHADED);
                }
            }
            keep(pixel, planes);
        }
    }
}
