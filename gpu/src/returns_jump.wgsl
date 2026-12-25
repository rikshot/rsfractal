// The inner view of a bent minibrot for pixels that jump over its returns. Must match `Map::jump` in
// returns.rs bit for bit. The pixels that are too close to their neighbours at first, or come too
// close, are left to returns_near.wgsl.

@compute @workgroup_size(WORKGROUP)
fn iterate() {
    let cap = params.max_iterations;
    let pixels = region_pixels();

    var pixel: vec2u;
    var c: Split;
    var own: Own;
    var own_slopes: Own;
    var off: vec2f;
    var walk: Walk;
    walk.state = STAYS;

    loop {
        if walk.state != JUMPING {
            let index = take_pixel();
            if index >= pixels {
                break;
            }
            pixel = pixel_at(index);
            if !in_region(pixel) {
                continue;
            }
            let point = centre_of(pixel);
            if is_black(point) {
                keep_leaving(pixel, false, cap, 0.0, vec2f(0.0, 0.0), dz_new());
                continue;
            }
            let tau = place(point, params.tau_x, params.tau_y, params.tau_origin);
            c = c_at(point);
            off = tau + params.jump_offset;
            own_terms(tau, &own, &own_slopes);
            // The first jump is the tile's.
            let source = start_place(pixel);
            let cell = cell_at(source.word);
            let landed = jump(cell, source.square);
            walk.spread = times(Spread(1.0, params.start_spread), growth(cell, source.square));
            walk.state = JUMPING;
            if walk.spread.exponent >= params.landing {
                walk.dz = dz_across(dz_first(), landed.slope, Entry(source.square, source.twice, vec2f(0.0, 0.0)));
                walk.at = settled(base_of(cell), landed.value);
                walk.n = cell.head;
            } else {
                // The start for following the reference is a longer one.
                let start = start_of(point);
                let e = start.k - params.scale_exponent;
                walk.dz = dz_from(start.slope, e);
                walk.at = landing_beside(reference_at(start.m), scaled(start.w, start.k), tail_at(start.m)).at;
                walk.n = start.n;
                walk.spread = Spread(1.0, start.spread);
                walk.state = select(CLOSE, JUMPING, start.spread >= params.landing);
            }
        }
        if walk.state == JUMPING {
            walk_on(&walk, c, off, &own, &own_slopes);
        }
        if walk.state == CLOSE {
            stray(pixel);
        } else if walk.state != JUMPING {
            keep_leaving(pixel, walk.state == LEFT, min(walk.n, cap), walk.size, walk.zeta, walk.dz);
        }
    }
}
