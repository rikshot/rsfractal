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
    // Distance's two, read only by fs_main_shaded, which also carries dz/dc.
    // Apart, since a struct in a uniform starts on 16 bytes.
    distance_scale: i32,
    distance_bias: f32,
}

@group(0) @binding(0)
var<uniform> params: Params;

// The escape plane alone, for a frame that neither stripes nor shades; with
// the extra plane, for one that stripes (from a module with stripes.wgsl);
// and carrying dz/dc for one that shades.
@fragment
fn fs_main(@builtin(position) input: vec4f) -> @location(0) vec2u {
    return direct(input, false).escape;
}

@fragment
fn fs_main_extra(@builtin(position) input: vec4f) -> Planes {
    return direct(input, false);
}

@fragment
fn fs_main_shaded(@builtin(position) input: vec4f) -> Planes {
    return direct(input, true);
}

fn direct(input: vec4f, shaded: bool) -> Planes {
    // Fused throughout, as ViewBasis::at and Mandelbrot::iterate are: see
    // common.wgsl.
    let c = fma(vec2f(input.x), params.step_x, input.y * params.step_y) + params.origin;
    let c_re = c.x;
    let c_im = c.y;

    var z_re = 0.0;
    var z_im = 0.0;
    var iterations: u32 = 0u;

    // |z|^2 of the last value tested, which is what an escape is coloured by.
    var norm = 0.0;
    var dz = dz_new();
    var sums = stripe_new();
    let im2 = c_im * c_im;
    let x = c_re - 0.25;
    let q = fma(x, x, im2);
    let p2 = c_re + 1.0;
    if q * (q + x) < 0.25 * im2 || fma(p2, p2, im2) < 0.0625 {
        iterations = params.max_iterations;
    } else {
        // Brent's cycle detection state
        var old_re = 0.0;
        var old_im = 0.0;
        var brent_power = 1u;
        var brent_lambda = 1u;

        while iterations < params.max_iterations {
            norm = norm_sq(vec2f(z_re, z_im));
            if norm > params.bailout {
                break;
            }
            if shaded {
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
                iterations = params.max_iterations;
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
    }

    if norm <= params.bailout {
        return not_escaped();
    }
    return Planes(
        vec2u(iterations, bitcast<u32>(norm)),
        extra_plane(params.stripes, sums, norm, vec2f(z_re, z_im), dz, Distance(params.distance_scale, params.distance_bias), shaded),
    );
}
