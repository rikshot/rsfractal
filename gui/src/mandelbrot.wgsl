// One affine map from pixel to c, rather than a pair of independent ranges: a
// rotated view no longer steps along the axes, so x and y each contribute to
// both components. The viewport size is already divided out of the steps.
struct Params {
    step_x: vec2f,
    step_y: vec2f,
    origin: vec2f,
    bailout: f32,
    max_iterations: u32,
    exponent: f32,
}

@group(0) @binding(0)
var<uniform> params: Params;

@fragment
fn fs_main(@builtin(position) input: vec4f) -> @location(0) vec4f {
    let c = input.x * params.step_x + input.y * params.step_y + params.origin;
    let c_re = c.x;
    let c_im = c.y;

    var z_re = 0.0;
    var z_im = 0.0;
    var iterations: u32 = 0u;

    var re2 = 0.0;
    var im2 = c_im * c_im;
    var q = c_re - 0.25;
    q *= q;
    q += im2;

    let p2 = c_re + 1.0;
    if q * (q + (c_re - 0.25)) < 0.25 * im2 || p2 * p2 + im2 < 0.0625 {
        iterations = params.max_iterations;
    } else {
        // Brent's cycle detection state
        var old_re = 0.0;
        var old_im = 0.0;
        var brent_power = 1u;
        var brent_lambda = 1u;

        while iterations < params.max_iterations {
            re2 = z_re * z_re;
            im2 = z_im * z_im;
            if re2 + im2 > params.bailout {
                break;
            }
            let new_re = re2 - im2 + c_re;
            z_im = 2.0 * z_re * z_im + c_im;
            z_re = new_re;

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

    if re2 + im2 <= params.bailout {
        return vec4f(0.0, 0.0, 0.0, 1.0);
    }

    return color_pixel(re2 + im2, iterations, params.max_iterations, params.exponent);
}
