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
}

@group(0) @binding(0)
var<uniform> params: Params;

// Iterations between checks for a finished pixel.
const PASSES: u32 = 16u;

@compute @workgroup_size(WORKGROUP)
fn iterate() {
    let pixels = region_pixels();

    var pixel: vec2u;
    var c_re: f32;
    var c_im: f32;
    var z_re: f32;
    var z_im: f32;
    var iterations: u32;
    // |z|^2 at the last escape test.
    var norm: f32;
    var dz: Dzdc;
    var sums: StripeSum;
    // Brent's cycle detection.
    var old_re: f32;
    var old_im: f32;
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
            // `Mandelbrot::is_interior`.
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
            // Avoids the cancellation in re^2 - im^2.
            let new_re = fma(z_re - z_im, z_re + z_im, c_re);
            z_im = fma(2.0 * z_re, z_im, c_im);
            z_re = new_re;
            if STRIPED {
                sums = stripe_add(params.stripes, vec2f(sums.sum, sums.weight), vec2f(z_re, z_im));
            }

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
            let distance = Distance(params.distance_scale, params.distance_bias);
            let escaped = norm > params.bailout;
            keep(pixel, escaped, iterations, norm, vec2f(z_re, z_im), params.stripes, sums, dz, distance);
        }
    }
}
