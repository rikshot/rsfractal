// Compiled into both fractal shaders, after common.wgsl and the stripes' file:
// how their compute passes share a frame's pixels out, and where those go.
//
// A GPU runs its invocations in groups, 32 at a time on most, and a group runs
// until its last one is done. Where a pixel was an invocation of its own, as a
// fragment is, one that took ten thousand iterations among neighbours that took
// four hundred held them all up: on the benchmark flight's deep frames a lane
// spent two thirds of its time waiting. So an invocation here is a worker. It
// takes the next pixel nobody has, iterates it, and takes another, until there
// is none, and a group is idle only at the very end. Which worker draws a pixel
// changes nothing about it.

// Whether the frame writes the extra plane, and carries dz/dc for it.
override EXTRA: bool = false;
override SHADED: bool = false;

// The part of the planes to draw.
struct Region {
    origin: vec2u,
    size: vec2u,
}

@group(2) @binding(0)
var<uniform> region: Region;

// How many of the region's pixels have been taken: zeroed before each pass.
@group(2) @binding(1)
var<storage, read_write> taken: atomic<u32>;

@group(2) @binding(2)
var escapes_out: texture_storage_2d<rg32uint, write>;

// One texel, never written, for a frame without the plane.
@group(2) @binding(3)
var extra_out: texture_storage_2d<rgba32uint, write>;

// A worker looks whether it needs a new pixel only every so many passes, PASSES
// in each shader: taking one holds its whole group up, and one that is done
// waits for the rest of the passes.

// The number of the next pixel nobody has, past region_pixels() once they are
// all taken: each worker takes one such and stops, so the count cannot wrap.
// They are numbered by tiles of 8x8, so that a group's first pixels are
// neighbours, which run alike. A region that is no whole number of tiles has
// numbers past its edge, which in_region tells from its own.
fn take_pixel() -> u32 {
    return atomicAdd(&taken, 1u);
}

fn region_pixels() -> u32 {
    let tiles = (region.size + 7u) / 8u;
    return 64u * tiles.x * tiles.y;
}

fn pixel_at(index: u32) -> vec2u {
    let across = (region.size.x + 7u) / 8u;
    let tile = index / 64u;
    let within = index % 64u;
    return region.origin + 8u * vec2u(tile % across, tile / across) + vec2u(within % 8u, within / 8u);
}

fn in_region(pixel: vec2u) -> bool {
    return all(pixel - region.origin < region.size);
}

// Where a pixel is sampled before any jitter, which the uniforms hold: its
// centre, as a fragment's position is.
fn centre_of(pixel: vec2u) -> vec2f {
    return vec2f(pixel) + 0.5;
}

fn keep(pixel: vec2u, planes: Planes) {
    textureStore(escapes_out, pixel, vec4u(planes.escape, 0u, 0u));
    if EXTRA {
        textureStore(extra_out, pixel, planes.extra);
    }
}
