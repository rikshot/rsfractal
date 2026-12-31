use std::collections::{HashMap, HashSet};
use std::sync::{Arc, LazyLock, Mutex, OnceLock, PoisonError, Weak};
#[cfg(not(target_arch = "wasm32"))]
use std::thread::JoinHandle;

use rsfractal_mandelbrot::antialias::{resolve_scale, srgb_decode_table, subframe_offset};
use rsfractal_mandelbrot::black::{self, Black};
use rsfractal_mandelbrot::cells::{DEEP, Layout, UNIT, WIDE};
use rsfractal_mandelbrot::histogram::{BINS, Bins, HistogramMode, HistogramState, QUANTILES, Quantiles};
use rsfractal_mandelbrot::jumps::{JUMP_TERMS, Jumps, RUNGS, layout_for};
use rsfractal_mandelbrot::la::PackedRow;
use rsfractal_mandelbrot::ladder::Ladder;
use rsfractal_mandelbrot::mandelbrot::{
    COLORING_LUT_SIZE, DirectStarts, LutKey, Mandelbrot, Mapping, NOT_ESCAPED, PerturbationBasis, Place,
    SRGB_ENCODE_SIZE, srgb_encode_table,
};
use rsfractal_mandelbrot::perturbation::{BlaTable, OrbitValue, PINNED_BAILOUT, ReferenceOrbit, fixed_scale};
use rsfractal_mandelbrot::returns::{Map, Places, WORDS_ACROSS};
use rsfractal_mandelbrot::series::{Starts, TERMS, TILE};
use rsfractal_mandelbrot::shading::ShadingParams;
use rsfractal_mandelbrot::stripes::{STRIPE_RUNS, STRIPE_TERMS, StripeTable};

use crate::timer::{GpuTimer, Pace};

mod lattice;
mod pieces;

use lattice::{Lattice, MOST_LINES, Moving, NO_LATTICE};
use pieces::Pieces;

/// Not an sRGB format: the shaders encode with the CPU's own table, because the
/// hardware rounds differently.
pub const FRACTAL_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// The blit's view of the offscreen texture, so that it filters in linear
/// light.
const FRACTAL_VIEW_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

/// Escape count and `|z|²`, as bits: see `keep` in `pixels.wgsl`.
const ESCAPE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg32Uint;

/// Stripe average, log2 of the distance, relief normal.
const EXTRA_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Uint;

/// Must match `Params` in `mandelbrot.wgsl`.
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct Params {
    /// First, because WGSL aligns a struct in a uniform to 16 bytes.
    stripes: StripeParams,
    /// `c = pixel.x * step_x + pixel.y * step_y + origin`.
    step_x: [f32; 2],
    step_y: [f32; 2],
    origin: [f32; 2],
    bailout: f32,
    max_iterations: u32,
    /// The distance estimate's scale and bias, as bits. Zero when not shading.
    distance: [u32; 2],
    /// From [`DirectStarts`].
    d_step_x: [f32; 2],
    d_step_y: [f32; 2],
    scale_exponent: i32,
    padding: i32,
}

/// Must match `Params` in `map.wgsl`.
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct ReturnParams {
    /// See [`Places`].
    unit_steps: [[f32; 2]; 2],
    exact: [[f32; 2]; 3],
    rest: [[f32; 2]; 3],
    tau: [[f32; 2]; 3],
    jump_offset: [f32; 2],
    unit: i32,
    returns: u32,
    max_iterations: u32,
    curve: f32,
    jump_limits: [i32; 2],
    /// `Starts::power` and `Starts::spread`.
    start: [i32; 2],
}

impl ReturnParams {
    fn of(map: &Map, places: &Places, max_iterations: usize) -> Self {
        let jumping = places.jumping.as_ref();
        Self {
            unit_steps: places.unit_steps,
            exact: places.exact,
            rest: places.rest,
            tau: places.tau,
            jump_offset: jumping.map_or([0.0; 2], |jumping| jumping.offset),
            unit: places.unit,
            returns: map.returns() as u32,
            max_iterations: max_iterations as u32,
            curve: map.curve,
            jump_limits: jumping.map_or([0; 2], |jumping| [jumping.limits.apart, jumping.limits.landing]),
            start: (places.starts.as_ref()).map_or([0; 2], |starts| [starts.power, starts.spread]),
        }
    }
}

/// Must match `Stripes` in `common.wgsl`. All zero while stripes are off, so
/// that changing their settings doesn't redraw the frame.
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct StripeParams {
    density: u32,
    alpha: f32,
    beta: f32,
    offset: f32,
}

impl StripeParams {
    fn of(mandelbrot: &Mandelbrot) -> Self {
        mandelbrot
            .stripes
            .setup(mandelbrot.bailout)
            .map_or_else(Self::default, |setup| StripeParams {
                density: setup.density,
                alpha: setup.alpha,
                beta: setup.beta,
                offset: setup.offset,
            })
    }
}

fn distance_of(mandelbrot: &Mandelbrot) -> [u32; 2] {
    if !mandelbrot.shading.active() {
        return [0; 2];
    }
    let params = mandelbrot.shading_params();
    [params.scale as u32, params.bias.to_bits()]
}

/// Must match `PerturbationParams` in `perturbation.wgsl`.
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct PerturbationParams {
    stripes: StripeParams,
    /// As in [`Params`], but for `d` divided by `2^scale_exponent`, which keeps
    /// it near one at any depth.
    d_step_x: [f32; 2],
    d_step_y: [f32; 2],
    d_origin: [f32; 2],
    bailout: f32,
    max_iterations: u32,
    bla_levels: u32,
    bla_level0: u32,
    scale_exponent: i32,
    distance: [u32; 2],
    /// Where the first rows begin in the packed LA starts.
    la_words: u32,
    /// From the c of the view's [`Jumps`] to the reference.
    jump_offset: [f32; 2],
    jump_limits: [i32; 2],
    /// `Starts::power` and `Starts::spread`.
    start: [i32; 2],
    /// `Stripes::steps`
    stripe_steps: u32,
    padding: u32,
}

/// Must match `Colour` in `colour.wgsl`.
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct ColourUniforms {
    exponent: f32,
    inverse_max_iterations: f32,
    striped: u32,
    blend: f32,
    shading: [u32; 8],
}

/// Settings that can change without iterating the frame again.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColourParams {
    uniforms: ColourUniforms,
    /// Only set for [`Mapping::Histogram`].
    histogram: Option<HistogramMode>,
}

impl ColourParams {
    pub fn of(mandelbrot: &Mandelbrot) -> Self {
        let stripes = &mandelbrot.stripes;
        ColourParams {
            uniforms: ColourUniforms {
                exponent: mandelbrot.exponent,
                inverse_max_iterations: mandelbrot.inverse_max_iterations(),
                striped: stripes.enabled as u32,
                blend: if stripes.enabled { stripes.blend } else { 0.0 },
                shading: mandelbrot.shading_params().bits(),
            },
            histogram: (mandelbrot.mapping == Mapping::Histogram).then_some(mandelbrot.histogram),
        }
    }

    /// Does nothing if the frame has no histogram.
    pub fn with_histogram(self, mode: HistogramMode) -> Self {
        Self {
            histogram: self.histogram.and(Some(mode)),
            ..self
        }
    }
}

/// WGSL rounds a uniform struct's size up to a multiple of 16; Rust doesn't.
const fn uniform_size<T>() -> u64 {
    (size_of::<T>() as u64).next_multiple_of(16)
}

// WGSL aligns vec2f to 8 bytes, Rust aligns [f32; 2] to 4. The layouts only
// agree while every vec2f happens to be 8-aligned, so pin the offsets.
const _: () = {
    use std::mem::offset_of;
    assert!(offset_of!(StripeParams, offset) == 12);
    assert!(size_of::<StripeParams>() == 16);

    assert!(offset_of!(Params, stripes) == 0);
    assert!(offset_of!(Params, step_x) == 16);
    assert!(offset_of!(Params, step_y) == 24);
    assert!(offset_of!(Params, origin) == 32);
    assert!(offset_of!(Params, bailout) == 40);
    assert!(offset_of!(Params, max_iterations) == 44);
    assert!(offset_of!(Params, distance) == 48);
    assert!(offset_of!(Params, d_step_x) == 56);
    assert!(offset_of!(Params, d_step_y) == 64);
    assert!(offset_of!(Params, scale_exponent) == 72);
    assert!(size_of::<Params>() == 80);

    assert!(offset_of!(ReturnParams, jump_offset) == 88);
    assert!(offset_of!(ReturnParams, max_iterations) == 104);
    assert!(size_of::<ReturnParams>() == 128);

    assert!(offset_of!(PerturbationParams, stripes) == 0);
    assert!(offset_of!(PerturbationParams, d_step_x) == 16);
    assert!(offset_of!(PerturbationParams, d_step_y) == 24);
    assert!(offset_of!(PerturbationParams, d_origin) == 32);
    assert!(offset_of!(PerturbationParams, bailout) == 40);
    assert!(offset_of!(PerturbationParams, max_iterations) == 44);
    assert!(offset_of!(PerturbationParams, bla_levels) == 48);
    assert!(offset_of!(PerturbationParams, bla_level0) == 52);
    assert!(offset_of!(PerturbationParams, scale_exponent) == 56);
    assert!(offset_of!(PerturbationParams, distance) == 60);
    assert!(offset_of!(PerturbationParams, la_words) == 68);
    assert!(offset_of!(PerturbationParams, jump_offset) == 72);
    assert!(offset_of!(PerturbationParams, jump_limits) == 80);
    assert!(offset_of!(PerturbationParams, start) == 88);
    assert!(offset_of!(PerturbationParams, stripe_steps) == 96);
    assert!(size_of::<PerturbationParams>() == 104);

    assert!(offset_of!(ColourUniforms, shading) == 16);
    assert!(size_of::<ColourUniforms>() == 48);
};

impl Params {
    fn of(mandelbrot: &Mandelbrot, jitter: (f64, f64), starts: Option<&DirectStarts>) -> Self {
        let basis = mandelbrot.jittered_view_basis(jitter);
        Params {
            stripes: StripeParams::of(mandelbrot),
            step_x: basis.step_x,
            step_y: basis.step_y,
            origin: basis.origin,
            bailout: mandelbrot.bailout,
            max_iterations: mandelbrot.max_iterations as u32,
            distance: distance_of(mandelbrot),
            d_step_x: starts.map_or([0.0; 2], |starts| starts.step_x),
            d_step_y: starts.map_or([0.0; 2], |starts| starts.step_y),
            scale_exponent: starts.map_or(0, |starts| starts.scale_exponent),
            padding: 0,
        }
    }
}

impl PerturbationParams {
    fn of(mandelbrot: &Mandelbrot, orbit: &ReferenceOrbit, jitter: (f64, f64)) -> Self {
        let basis = mandelbrot.jittered_perturbation_basis(jitter);
        PerturbationParams {
            stripes: StripeParams::of(mandelbrot),
            d_step_x: basis.d_step_x,
            d_step_y: basis.d_step_y,
            d_origin: basis.d_origin,
            bailout: mandelbrot.bailout,
            max_iterations: mandelbrot.max_iterations as u32,
            bla_levels: orbit.bla.levels() as u32,
            bla_level0: orbit.bla.level0() as u32,
            scale_exponent: basis.scale_exponent,
            distance: distance_of(mandelbrot),
            la_words: mandelbrot.linear_table().map_or(0, |table| table.starts.words() as u32),
            jump_offset: basis.jump_offset,
            jump_limits: [basis.jump_limits.apart, basis.jump_limits.landing],
            start: basis.starts.map_or([0; 2], |starts| [starts.power, starts.spread]),
            stripe_steps: match mandelbrot.stripes.enabled {
                true => mandelbrot.stripes.steps() as u32,
                false => 0,
            },
            padding: 0,
        }
    }
}

#[derive(Clone, Copy)]
enum LoopParams {
    Direct(Params),
    Returning(ReturnParams),
    Perturbation(PerturbationParams),
}

/// Equal `Uniforms` give the same escapes.
#[derive(Clone)]
pub struct Uniforms {
    variant: Variant,
    params: LoopParams,
    /// Compared by address, because the [`ReferenceOrbit`] itself can be
    /// replaced while these stay the same. Weak, so that they can be freed
    /// without their address being reused.
    values: Weak<Vec<OrbitValue>>,
    table: Weak<BlaTable>,
    /// Follows from the rest, so it isn't compared.
    starts: Option<Arc<Starts>>,
    jumps: Option<Arc<Jumps>>,
    inner: Option<Arc<InnerUniforms>>,
    /// For [`Loop::Returning`].
    map: Option<Arc<Map>>,
    black: Option<Arc<Black>>,
}

/// For a view drawn through an inner one.
struct InnerUniforms {
    view: Uniforms,
    ladder: Arc<Ladder>,
}

impl Uniforms {
    /// `jitter` is each sample's offset from the pixel centre, in pixels.
    pub fn of(mandelbrot: &Mandelbrot, jitter: (f64, f64)) -> Self {
        let orbit = mandelbrot.active_orbit();
        let tabled = orbit.filter(|orbit| orbit.bla.levels() > 0);
        let basis = orbit.map(|_| mandelbrot.jittered_perturbation_basis(jitter));
        let direct = match orbit {
            Some(_) => None,
            None => mandelbrot.jittered_direct_starts(jitter),
        };
        let variant = Variant::on(mandelbrot, basis.as_ref());
        let nested = (variant.nesting.outside).then(|| mandelbrot.inner()).flatten();
        let inner = nested.map(|inner| {
            let mut view = match inner.view.returns(jitter) {
                Some((map, places)) => Self::returning(&inner.view, map, places),
                None => Self::of(&inner.view, jitter),
            };
            // The slope goes on with the pixel.
            (view.variant.nesting.within, view.variant.shaded) = (true, true);
            Arc::new(InnerUniforms {
                view,
                ladder: inner.ladder.clone(),
            })
        });
        Self {
            variant,
            inner,
            map: None,
            black: None,
            params: match orbit {
                Some(orbit) => LoopParams::Perturbation(PerturbationParams::of(mandelbrot, orbit, jitter)),
                None => LoopParams::Direct(Params::of(mandelbrot, jitter, direct.as_ref())),
            },
            values: orbit.map_or_else(Weak::new, |orbit| Arc::downgrade(&orbit.values)),
            table: tabled.map_or_else(Weak::new, |orbit| Arc::downgrade(&orbit.bla)),
            jumps: basis.as_ref().and_then(|basis| basis.jumps.clone()),
            starts: basis.map_or_else(|| direct.map(|direct| direct.starts), |basis| basis.starts),
        }
    }

    /// Of an inner view with a [`Map`].
    fn returning(view: &Mandelbrot, map: &Arc<Map>, places: Places) -> Self {
        let mut variant = Variant::on(view, None);
        if let Loop::Returning { kind, .. } = &mut variant.path
            && let Some(jumping) = &places.jumping
        {
            *kind = Returns::Jumping {
                shift: jumping.jumps.key.shift_words() as u8,
            };
        }
        Self {
            variant,
            params: LoopParams::Returning(ReturnParams::of(map, &places, view.max_iterations)),
            values: Weak::new(),
            table: Weak::new(),
            starts: places.starts,
            jumps: places.jumping.map(|jumping| jumping.jumps),
            inner: None,
            map: Some(map.clone()),
            black: places.black,
        }
    }

    fn bytes(&self) -> &[u8] {
        match &self.params {
            LoopParams::Direct(params) => bytemuck::bytes_of(params),
            LoopParams::Returning(params) => bytemuck::bytes_of(params),
            LoopParams::Perturbation(params) => bytemuck::bytes_of(params),
        }
    }

    pub fn perturbed(&self) -> bool {
        matches!(self.params, LoopParams::Perturbation(_))
    }

    fn density(&self) -> u32 {
        match &self.params {
            LoopParams::Direct(params) => params.stripes.density,
            LoopParams::Returning(_) => 0,
            LoopParams::Perturbation(params) => params.stripes.density,
        }
    }

    fn max_iterations(&self) -> u32 {
        match &self.params {
            LoopParams::Direct(params) => params.max_iterations,
            LoopParams::Returning(params) => params.max_iterations,
            LoopParams::Perturbation(params) => params.max_iterations,
        }
    }

    pub fn extra(&self) -> bool {
        self.variant.extra()
    }
}

impl PartialEq for Uniforms {
    fn eq(&self, other: &Self) -> bool {
        self.variant == other.variant
            && self.bytes() == other.bytes()
            && self.values.ptr_eq(&other.values)
            && self.table.ptr_eq(&other.table)
            && self.jumps.as_ref().map(|jumps| jumps.key) == other.jumps.as_ref().map(|jumps| jumps.key)
            && self.inner.as_ref().map(|inner| &inner.view) == other.inner.as_ref().map(|inner| &inner.view)
    }
}

/// Each variant has its own pipeline, so a frame doesn't pay for features it
/// doesn't use.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Variant {
    path: Loop,
    shaded: bool,
    striped: bool,
    /// Iterates a list of points, for a [`Lattice`].
    listed: bool,
    /// Iterates only what the pass before left out.
    strays: bool,
    /// The stripes' density if it is made for one, else zero: see [`Pipelines::get_for`].
    density: u8,
    nesting: Nesting,
}

/// Beside a minibrot: see [`rsfractal_mandelbrot::ladder`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
struct Nesting {
    /// Draws an inner view, for the view around it.
    within: bool,
    /// Takes its pixels from an inner view.
    outside: bool,
}

/// How pixels go from return to return.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Returns {
    /// Each on its own: `returns.wgsl`.
    Alone,
    /// Following the reference, and perhaps jumping, with so many [`JumpKey::shift_words`]: `returns_near.wgsl`.
    Near { jumping: Option<u8> },
    /// Jumping over them: `returns_jump.wgsl`, which leaves a few pixels to `Near`.
    Jumping {
        /// [`JumpKey::shift_words`]
        shift: u8,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Loop {
    Direct,
    /// The inner view of a bent minibrot, with the degree of its [`Map`].
    Returning {
        degree: u8,
        kind: Returns,
    },
    Perturbed {
        /// Stops pixels early once they settle inside the set.
        interior: bool,
        scale: Scale,
    },
}

/// The scale `S` of the perturbation loop's correction `S·w`. All of these draw
/// the same bits, with less work where the view allows it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Scale {
    /// `S` follows the correction, as on the CPU.
    Moving {
        /// The table has runs stored with an exponent.
        scaled: bool,
    },
    /// Like `Moving { scaled: true }`, but also takes rows of the LA table.
    Rows,
    /// For a view without a table: a faster shader, `alone.wgsl`, that leaves a few pixels to
    /// `Moving`.
    Alone,
    /// `jump.wgsl`, for a view with [`Jumps`]. Leaves a few pixels to `Following`.
    Jumping {
        /// [`JumpKey::shift_words`]
        shift: u8,
    },
    /// `follow.wgsl`, which leaves even fewer to `Moving`.
    Following { shift: u8 },
    /// `S` never changes: only valid where [`fixed_scale`] says so.
    Fixed {
        /// The table has runs to look up.
        tabled: bool,
    },
}

impl Variant {
    #[cfg(test)]
    fn of(mandelbrot: &Mandelbrot) -> Self {
        let basis = mandelbrot.active_orbit().map(|_| mandelbrot.perturbation_basis());
        Self::on(mandelbrot, basis.as_ref())
    }

    fn on(mandelbrot: &Mandelbrot, basis: Option<&PerturbationBasis>) -> Self {
        let without_orbit = match mandelbrot.map() {
            Some(map) => Loop::Returning {
                degree: map.degree as u8,
                kind: match map.follows() {
                    true => Returns::Near { jumping: None },
                    false => Returns::Alone,
                },
            },
            None => Loop::Direct,
        };
        Self {
            path: mandelbrot
                .active_orbit()
                .map_or(without_orbit, |orbit| Loop::Perturbed {
                    interior: orbit.watches_interior() && basis.is_none_or(|basis| basis.jumps.is_none()),
                    scale: {
                        let scaled = orbit.bla.scaled();
                        if mandelbrot.linear_table().is_some() {
                            Scale::Rows
                        } else if let Some(jumps) = basis.and_then(|basis| basis.jumps.as_ref()) {
                            Scale::Jumping {
                                shift: jumps.key.shift_words() as u8,
                            }
                        } else if basis.is_some_and(|basis| alone(mandelbrot, orbit, basis)) {
                            Scale::Alone
                        } else if !scaled && fixed_scale(mandelbrot.scale_exponent(), mandelbrot.bailout) {
                            Scale::Fixed {
                                tabled: orbit.bla.levels() > 0,
                            }
                        } else {
                            Scale::Moving { scaled }
                        }
                    },
                }),
            shaded: mandelbrot.shading.active(),
            striped: mandelbrot.stripes.enabled,
            listed: false,
            strays: false,
            density: 0,
            nesting: Nesting {
                within: false,
                outside: mandelbrot.inner().is_some() && basis.is_some_and(|basis| basis.jumps.is_some()),
            },
        }
    }

    /// In the order a session is likely to need them.
    fn all() -> impl Iterator<Item = Self> {
        let perturbed = |interior, scale| Loop::Perturbed { interior, scale };
        let [untabled, tabled] = [false, true].map(|tabled| Scale::Fixed { tabled });
        let [plain, scaled] = [false, true].map(|scaled| Scale::Moving { scaled });
        let paths = [
            perturbed(false, untabled),
            perturbed(false, tabled),
            Loop::Direct,
            perturbed(true, untabled),
            perturbed(true, tabled),
            perturbed(false, Scale::Jumping { shift: 5 }),
            perturbed(false, Scale::Jumping { shift: 3 }),
            perturbed(false, Scale::Jumping { shift: 0 }),
            perturbed(false, Scale::Alone),
            perturbed(false, plain),
            perturbed(false, scaled),
            perturbed(false, Scale::Rows),
            perturbed(true, scaled),
            perturbed(true, plain),
            perturbed(true, Scale::Rows),
        ];
        let nested = |path, shaded, within, listed| Self {
            path,
            shaded,
            striped: false,
            listed,
            strays: false,
            density: 0,
            nesting: Nesting {
                within,
                outside: !within,
            },
        };
        let outside = [0, 3, 5].into_iter().flat_map(move |shift| {
            let path = perturbed(false, Scale::Jumping { shift });
            [(false, false), (true, false), (false, true)].map(|(shaded, listed)| nested(path, shaded, false, listed))
        });
        let within = [Scale::Alone, plain].map(|scale| perturbed(false, scale));
        let jumping = [0, 3, 5].map(|shift| Returns::Jumping { shift });
        let bent = [Returns::Alone, Returns::Near { jumping: None }]
            .into_iter()
            .chain(jumping)
            .flat_map(|kind| {
                (2..=rsfractal_mandelbrot::returns::MOST as u8).map(move |degree| Loop::Returning { degree, kind })
            });
        let within = within.into_iter().chain(bent);
        let within = within.flat_map(move |path| [false, true].map(|listed| nested(path, true, true, listed)));
        let by_minibrots = outside.chain(within);
        // Moving views with shading or stripes build their pipelines when they need them.
        [
            (false, false, false),
            (false, false, true),
            (true, false, false),
            (false, true, false),
            (true, true, false),
        ]
        .into_iter()
        .flat_map(move |(shaded, striped, listed)| {
            paths.map(|path| Self {
                path,
                shaded,
                striped,
                listed,
                strays: false,
                density: 0,
                nesting: Nesting::default(),
            })
        })
        .chain(by_minibrots)
        // Striped frames don't use LA rows.
        .filter(|variant| {
            let skips = |scale| matches!(scale, Scale::Rows | Scale::Alone);
            !(variant.striped && matches!(variant.path, Loop::Perturbed { scale, .. } if skips(scale)))
        })
        .flat_map(Self::passes)
    }

    fn extra(&self) -> bool {
        self.shaded || self.striped
    }

    fn reads_jumps(&self) -> bool {
        match self.path {
            Loop::Direct => false,
            Loop::Returning { kind, .. } => {
                matches!(kind, Returns::Jumping { .. } | Returns::Near { jumping: Some(_) })
            }
            Loop::Perturbed { scale, .. } => matches!(scale, Scale::Jumping { .. } | Scale::Following { .. }),
        }
    }

    /// The variant that draws the pixels this one leaves out, if it leaves any.
    fn for_strays(&self) -> Option<Self> {
        if let Loop::Returning {
            degree,
            kind: Returns::Jumping { shift },
        } = self.path
        {
            return Some(Self {
                path: Loop::Returning {
                    degree,
                    kind: Returns::Near { jumping: Some(shift) },
                },
                strays: true,
                ..*self
            });
        }
        let Loop::Perturbed { interior, scale } = self.path else {
            return None;
        };
        let scale = match scale {
            Scale::Jumping { shift } => Scale::Following { shift },
            Scale::Alone | Scale::Following { .. } => Scale::Moving { scaled: false },
            _ => return None,
        };
        // `Moving` starts its pixels over, without the inner view.
        let nesting = Nesting {
            outside: self.nesting.outside && !matches!(scale, Scale::Moving { .. }),
            ..self.nesting
        };
        Some(Self {
            path: Loop::Perturbed { interior, scale },
            strays: true,
            nesting,
            ..*self
        })
    }

    /// The variants of a frame's passes. The later ones only draw what the one before left out.
    fn passes(self) -> impl Iterator<Item = Self> {
        std::iter::successors(Some(self), Self::for_strays)
    }

    fn constants(&self) -> Vec<(&'static str, f64)> {
        let on = |on: bool| on as u8 as f64;
        let mut constants = vec![
            ("SHADED", on(self.shaded)),
            ("STRIPED", on(self.striped)),
            ("LISTED", on(self.listed)),
            ("STRAYS", on(self.strays)),
            ("DENSITY", self.density as f64),
            ("WITHIN", on(self.nesting.within)),
        ];
        let layout = |layout: &Layout| layout_constants(layout).map(|(name, value)| (name, value as f64));
        if let Loop::Returning { degree, kind } = self.path {
            constants.push(("DEGREE", degree as f64));
            let shift = match kind {
                Returns::Alone => None,
                Returns::Near { jumping } => jumping,
                Returns::Jumping { shift } => Some(shift),
            };
            constants.extend(layout(shift.map_or(&WIDE, |shift| layout_for(shift as usize))));
            if kind != Returns::Alone {
                constants.push(("SHIFT_WORDS", shift.unwrap_or(0) as f64));
            }
            if let Returns::Near { jumping } = kind {
                constants.push(("JUMPS", on(jumping.is_some())));
            }
        }
        if let Loop::Perturbed { interior, scale } = self.path {
            match scale {
                Scale::Alone => {}
                Scale::Jumping { shift } | Scale::Following { shift } => {
                    constants.push(("SHIFT_WORDS", shift as f64));
                    // `striped.wgsl` doesn't declare it.
                    if !(self.striped && matches!(scale, Scale::Jumping { .. })) {
                        constants.push(("NESTED", on(self.nesting.outside)));
                    }
                    constants.extend(layout(layout_for(shift as usize)));
                }
                _ => constants.extend([
                    ("WATCHED", on(interior)),
                    (
                        "SCALED_RUNS",
                        on(matches!(scale, Scale::Moving { scaled: true } | Scale::Rows)),
                    ),
                    ("ROWS", on(scale == Scale::Rows)),
                    ("FIXED_SCALE", on(matches!(scale, Scale::Fixed { .. }))),
                    ("RUNS", on(scale == Scale::Fixed { tabled: true })),
                ]),
            }
        }
        constants
    }
}

/// Whether [`Scale::Alone`] can draw a view.
fn alone(mandelbrot: &Mandelbrot, orbit: &ReferenceOrbit, basis: &PerturbationBasis) -> bool {
    orbit.bla.levels() == 0
        && !orbit.watches_interior()
        && !mandelbrot.stripes.enabled
        && mandelbrot.bailout <= PINNED_BAILOUT
        // Without a head start its pixels would all begin too small.
        && basis.starts.is_some()
}

fn fullscreen_pipeline(
    device: &wgpu::Device,
    module: &wgpu::ShaderModule,
    fragment_entry: &str,
    bind_group_layout: &wgpu::BindGroupLayout,
    texture_format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: None,
        layout: Some(&pipeline_layout(device, &[Some(bind_group_layout)])),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some(fragment_entry),
            compilation_options: Default::default(),
            targets: &[Some(texture_format.into())],
        }),
        cache: None,
        multiview_mask: None,
    })
}

fn pipeline_layout(device: &wgpu::Device, groups: &[Option<&wgpu::BindGroupLayout>]) -> wgpu::PipelineLayout {
    device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: groups,
        immediate_size: 0,
    })
}

fn compute_pipeline(
    device: &wgpu::Device,
    module: &wgpu::ShaderModule,
    entry: &str,
    groups: &[Option<&wgpu::BindGroupLayout>],
    constants: &[(&str, f64)],
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry),
        layout: Some(&pipeline_layout(device, groups)),
        module,
        entry_point: Some(entry),
        compilation_options: wgpu::PipelineCompilationOptions {
            constants,
            ..Default::default()
        },
        cache: None,
    })
}

/// The shaders' names for the parts of a [`Layout`].
fn layout_constants(layout: &Layout) -> [(&'static str, i32); 6] {
    [
        ("CELLS", layout.cells as i32),
        ("WIDTH", layout.width),
        ("NEAR_CELLS", layout.near_cells as i32),
        ("NEAR", layout.near),
        ("LEVELS", layout.levels as i32),
        ("FINEST", layout.finest()),
    ]
}

/// Constants shared with the shaders, prepended to each one.
static SHARED: LazyLock<String> = LazyLock::new(|| {
    [
        ("WORKGROUP", WORKGROUP),
        ("COUNT_TILE", COUNT_TILE),
        ("NOT_ESCAPED", NOT_ESCAPED),
        ("NO_LATTICE", NO_LATTICE),
        ("TERMS", TERMS as u32),
        ("STRIPE_RUNS", STRIPE_RUNS as u32),
        ("STRIPE_TERMS", STRIPE_TERMS as u32),
        ("BINS", BINS as u32),
        ("JUMP_TERMS", JUMP_TERMS as u32),
        ("RUNGS", RUNGS as u32),
        ("QUANTILES", QUANTILES as u32),
        ("SRGB_ENCODE_SIZE", SRGB_ENCODE_SIZE as u32),
        ("CYCLIC", Mapping::Cyclic as u32),
        ("LINEAR", Mapping::Linear as u32),
        ("HISTOGRAM", Mapping::Histogram as u32),
        ("DISTANCE", ShadingParams::DISTANCE),
        ("RELIEF", ShadingParams::RELIEF),
    ]
    .map(|(name, value)| format!("const {name}: u32 = {value}u;\n"))
    .concat()
        + &format!("const UNIT: i32 = {UNIT};\n")
        + &layout_constants(&DEEP)
            .map(|(name, value)| match name {
                "CELLS" | "NEAR_CELLS" | "LEVELS" => format!("override {name}: u32 = {value}u;\n"),
                _ => format!("override {name}: i32 = {value};\n"),
            })
            .concat()
        + &format!(
            "const TILE: f32 = {TILE}.0;\nconst BLACK_TILE: f32 = {}.0;\n",
            black::TILE
        )
});

macro_rules! shader_source {
    ($file:literal) => {
        shader_source!(; $file)
    };
    ($($shared:literal),*; $file:literal) => {
        wgpu::ShaderModuleDescriptor {
            label: Some($file),
            source: wgpu::ShaderSource::Wgsl(
                [SHARED.as_str(), $(include_str!($shared),)* include_str!($file)].concat().into(),
            ),
        }
    };
}

/// Compiles without the counter wgpu adds to every loop to guarantee that it
/// ends, which is slow.
fn fractal_module(device: &wgpu::Device, desc: wgpu::ShaderModuleDescriptor) -> wgpu::ShaderModule {
    let mut checks = wgpu::ShaderRuntimeChecks::checked();
    checks.force_loop_bounding = false;
    // SAFETY: every loop in these shaders ends by itself: the outer ones when
    // the region runs out of pixels, the inner ones at a fixed bound or
    // `max_iterations`. `degenerate_uniforms_still_finish` tests this.
    unsafe { device.create_shader_module_trusted(desc, checks) }
}

pub fn cleared(view: &wgpu::TextureView, colour: wgpu::Color) -> Option<wgpu::RenderPassColorAttachment<'_>> {
    Some(wgpu::RenderPassColorAttachment {
        view,
        depth_slice: None,
        resolve_target: None,
        ops: wgpu::Operations {
            load: wgpu::LoadOp::Clear(colour),
            store: wgpu::StoreOp::Store,
        },
    })
}

fn draw_fullscreen(
    encoder: &mut wgpu::CommandEncoder,
    target: &wgpu::TextureView,
    pipeline: &wgpu::RenderPipeline,
    bind_group: &wgpu::BindGroup,
    timestamps: Option<wgpu::RenderPassTimestampWrites>,
) {
    let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        color_attachments: &[cleared(target, wgpu::Color::BLACK)],
        timestamp_writes: timestamps,
        ..Default::default()
    });
    rpass.set_pipeline(pipeline);
    rpass.set_bind_group(0, bind_group, &[]);
    rpass.draw(0..3, 0..1);
}

/// Must match `Region` in `pixels.wgsl`.
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct Region {
    x: u32,
    y: u32,
    width: u32,
    height: u32,
}

pub(crate) const WORKGROUP: u32 = 64;

/// The counters of `Work` in `pixels.wgsl`, in bytes.
const WORK_HEADER: u64 = 16;

/// Histogram workgroups count squares with this many pixels a side.
const COUNT_TILE: u32 = 16;

/// Enough to fill the GPU, but few enough not to push each other out of its caches: about 14 a core on an Apple M5.
fn most_workgroups(gpu: &str) -> u32 {
    if !gpu.starts_with("Apple") {
        // Browsers don't say which GPU it is.
        512
    } else if gpu.contains("Ultra") {
        1024
    } else if gpu.contains("Max") {
        512
    } else if gpu.contains("Pro") {
        256
    } else {
        136
    }
}

fn uniform<T>() -> wgpu::BindingType {
    wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Uniform,
        has_dynamic_offset: false,
        min_binding_size: wgpu::BufferSize::new(uniform_size::<T>()),
    }
}

const fn storage_binding(read_only: bool) -> wgpu::BindingType {
    wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Storage { read_only },
        has_dynamic_offset: false,
        min_binding_size: None,
    }
}

const STORAGE: wgpu::BindingType = storage_binding(true);

const WRITABLE: wgpu::BindingType = storage_binding(false);

const fn texture_binding(sample_type: wgpu::TextureSampleType) -> wgpu::BindingType {
    wgpu::BindingType::Texture {
        sample_type,
        view_dimension: wgpu::TextureViewDimension::D2,
        multisampled: false,
    }
}

const TEXTURE: wgpu::BindingType = texture_binding(wgpu::TextureSampleType::Float { filterable: true });

const PLANE: wgpu::BindingType = texture_binding(wgpu::TextureSampleType::Uint);

const fn plane_out(format: wgpu::TextureFormat) -> wgpu::BindingType {
    wgpu::BindingType::StorageTexture {
        access: wgpu::StorageTextureAccess::WriteOnly,
        format,
        view_dimension: wgpu::TextureViewDimension::D2,
    }
}

const SAMPLER: wgpu::BindingType = wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering);

fn layout(device: &wgpu::Device, stage: wgpu::ShaderStages, bindings: &[wgpu::BindingType]) -> wgpu::BindGroupLayout {
    let entries: Vec<_> = (0..)
        .zip(bindings)
        .map(|(binding, &ty)| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: stage,
            ty,
            count: None,
        })
        .collect();
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &entries,
    })
}

pub(crate) fn bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    resources: &[wgpu::BindingResource],
) -> wgpu::BindGroup {
    let entries: Vec<_> = (0..)
        .zip(resources)
        .map(|(binding, resource)| wgpu::BindGroupEntry {
            binding,
            resource: resource.clone(),
        })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout,
        entries: &entries,
    })
}

/// Equal keys give equal palette buffers.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct PaletteKey {
    table: LutKey,
    map: [u32; 8],
}

impl PaletteKey {
    pub fn of(mandelbrot: &Mandelbrot) -> Self {
        Self {
            table: mandelbrot.lut_key(),
            map: mandelbrot.palette_map(),
        }
    }
}

/// The palette buffer holds the map, then the table.
const PALETTE_MAP_SIZE: u64 = size_of::<[u32; 8]>() as u64;

pub struct MandelbrotRenderer {
    pipelines: Arc<Pipelines>,
    palette: wgpu::Buffer,
    srgb_encode: wgpu::Buffer,
    palette_written: Option<PaletteKey>,
    params_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    perturbation_params_buffer: wgpu::Buffer,
    region: wgpu::Buffer,
    /// The last view's head starts.
    starts: Mutex<Option<(Weak<Starts>, wgpu::BindGroup)>>,
    /// The last view's jumps.
    jumps: Mutex<Option<JumpBuffers>>,
    /// Holds a count while it is copied within the work list.
    strays: wgpu::Buffer,
    /// One tile without any.
    no_starts: wgpu::TextureView,
    /// Too small to hold a tile.
    no_black: wgpu::TextureView,
    /// That of the last inner view.
    map: Mutex<Option<(Weak<Map>, wgpu::TextureView)>>,
    /// Positions of a lattice's lines.
    lines: wgpu::Buffer,
    /// Says that the planes hold a point per pixel.
    no_lattice: wgpu::Buffer,
    lattice: Option<Lattice>,
    /// Times the exact frames of a window.
    pace: Option<Pace>,
    exact_ms: f64,
    perturbation: Option<PerturbationBuffers>,
    /// Draws the inner view of a view beside a minibrot.
    inner: Option<Box<InnerRenderer>>,
    /// Bound while stripes are off, because the shader always declares the table.
    no_stripes: wgpu::BindGroup,
    stripes: Option<StripeBuffers>,
    colour_pipeline: wgpu::RenderPipeline,
    colour_layout: wgpu::BindGroupLayout,
    colour_params: wgpu::Buffer,
    /// Bound when a frame has no extra plane.
    no_extra: wgpu::TextureView,
    histogram: Histogram,
    offscreen: Option<OffscreenTarget>,
    anchor: Option<Anchor>,
    /// For later subframes, so that they don't overwrite the anchor's planes.
    scratch: Option<Planes>,
    blit_pipeline: wgpu::RenderPipeline,
    blit_bind_group_layout: wgpu::BindGroupLayout,
    blit_sampler: wgpu::Sampler,
    accumulate_params: wgpu::Buffer,
    srgb_decode: wgpu::Buffer,
    accumulation: Option<Accumulation>,
    #[cfg(any(test, feature = "testing"))]
    iterations_drawn: std::sync::atomic::AtomicUsize,
}

struct InnerRenderer {
    renderer: MandelbrotRenderer,
    planes: Planes,
    /// For the points of a [`Lattice`], whose list they share.
    listed: Mutex<Option<Arc<Planes>>>,
}

impl InnerRenderer {
    fn listed(&self, outer: &Planes) -> Arc<Planes> {
        let mut last = self.listed.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(planes) = &*last
            && planes.work == outer.work
            && planes.size() == outer.size()
        {
            return planes.clone();
        }
        let renderer = &self.renderer;
        let device = &renderer.pipelines.device;
        let planes = renderer.planes_with(device, outer.size(), true, outer.work.clone(), &renderer.no_lattice);
        last.insert(Arc::new(planes)).clone()
    }
}

/// The last frame iterated, kept so that it can be recoloured. Later subframes
/// don't replace it.
struct Anchor {
    planes: Planes,
    /// Set once the whole frame has been iterated.
    escapes: Option<Uniforms>,
    /// The histogram mode these escapes were last counted for.
    counted: Option<HistogramMode>,
}

pub struct Planes {
    escape: wgpu::Texture,
    extra: Option<wgpu::Texture>,
    colour_bind_group: wgpu::BindGroup,
    histogram_bind_group: wgpu::BindGroup,
    work_bind_group: wgpu::BindGroup,
    /// `Work` in `pixels.wgsl`.
    work: wgpu::Buffer,
}

/// `histogram.wgsl` counts the escapes into bins. The CPU reads them back and
/// builds the table, so that it matches the CPU renderer's to the bit.
///
/// To avoid waiting for the counts, the window draws a Live frame with the
/// previous table and recolours it later ([`Self::lags`]), and a Smoothed
/// frame's counts only affect the next frame.
struct Histogram {
    pipelines: Arc<Pipelines>,
    /// `!lo`, `hi`, then the bins.
    counts: wgpu::Buffer,
    readback: wgpu::Buffer,
    table: wgpu::Buffer,
    state: HistogramState,
    /// Counts not yet in the table.
    pending: Option<Pending>,
}

struct Pending {
    mode: HistogramMode,
    /// Whether the frame they came from must be recoloured.
    due: bool,
    counts: Counts,
}

enum Counts {
    Sent(wgpu::SubmissionIndex),
    /// `None` if no pixel escaped.
    Read(Option<Quantiles>),
}

const COUNT_WORDS: usize = 2 + BINS;

impl Histogram {
    fn new(device: &wgpu::Device, pipelines: Arc<Pipelines>) -> Self {
        let words = |label, count: usize, usage| buffer(device, label, (count * size_of::<u32>()) as u64, usage);
        use wgpu::BufferUsages as Usage;
        Self {
            pipelines,
            counts: words(
                "histogram counts",
                COUNT_WORDS,
                Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST,
            ),
            readback: words("histogram readback", COUNT_WORDS, Usage::MAP_READ | Usage::COPY_DST),
            table: words("histogram table", 2 * QUANTILES + 1, Usage::STORAGE | Usage::COPY_DST),
            state: HistogramState::default(),
            pending: None,
        }
    }

    /// Submits `encoder` and passes that count `planes`' escapes, and leaves
    /// the counts pending. Calls `arrived` once they can be read.
    fn send(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mut encoder: wgpu::CommandEncoder,
        planes: &Planes,
        (mode, due): (HistogramMode, bool),
        arrived: impl FnOnce() + Send + 'static,
    ) {
        self.settle(device, queue);
        encoder.clear_buffer(&self.counts, 0, None);
        {
            let (width, height) = planes.size();
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_bind_group(0, &planes.histogram_bind_group, &[]);
            for pipeline in self.pipelines.count() {
                pass.set_pipeline(pipeline);
                pass.dispatch_workgroups(width.div_ceil(COUNT_TILE), height.div_ceil(COUNT_TILE), 1);
            }
        }
        encoder.copy_buffer_to_buffer(&self.counts, 0, &self.readback, 0, None);
        let submission = queue.submit(std::iter::once(encoder.finish()));
        self.readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |_| arrived());
        self.pending = Some(Pending {
            mode,
            due,
            counts: Counts::Sent(submission),
        });
    }

    fn read(&self, device: &wgpu::Device, submission: wgpu::SubmissionIndex) -> Bins {
        // Don't wait for frames queued after it.
        device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })
            .expect("the GPU finishes the counts");
        let slice = self.readback.slice(..);
        let bins = Bins::from_words(bytemuck::cast_slice(&slice.get_mapped_range().unwrap()));
        self.readback.unmap();
        bins
    }

    fn count(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: wgpu::CommandEncoder,
        planes: &Planes,
        mode: HistogramMode,
    ) {
        self.send(device, queue, encoder, planes, (mode, true), || ());
        self.settle(device, queue);
    }

    /// Moves any pending counts into the table.
    fn settle(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        if let Some(Pending { mode, counts, .. }) = self.pending.take() {
            let new = match counts {
                Counts::Sent(submission) => Quantiles::of(&self.read(device, submission)),
                Counts::Read(quantiles) => quantiles,
            };
            if self.state.update(new, mode).is_some() {
                self.write_table(queue);
            }
        }
    }

    /// Takes the window's state out while an image is rendered.
    fn set_aside(&mut self, device: &wgpu::Device) -> (HistogramState, Option<Pending>) {
        let pending = self.pending.take().map(|pending| Pending {
            counts: match pending.counts {
                Counts::Sent(submission) => Counts::Read(Quantiles::of(&self.read(device, submission))),
                read => read,
            },
            ..pending
        });
        (std::mem::take(&mut self.state), pending)
    }

    fn restore(&mut self, queue: &wgpu::Queue, (state, pending): (HistogramState, Option<Pending>)) {
        (self.state, self.pending) = (state, pending);
        self.write_table(queue);
    }

    /// Whether a frame can use the existing table without being counted.
    fn keeps(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, mode: HistogramMode) -> bool {
        self.settle(device, queue);
        mode == HistogramMode::Frozen && self.state.table().is_some()
    }

    fn lags(&self) -> bool {
        self.pending.as_ref().is_some_and(|pending| pending.due)
    }

    /// Whether a frame uses the previous table instead of waiting for its
    /// counts.
    fn follows(&self, mode: HistogramMode) -> bool {
        mode == HistogramMode::Smoothed && self.state.table().is_some()
    }

    fn write_table(&self, queue: &wgpu::Queue) {
        if let Some(table) = self.state.table() {
            queue.write_buffer(&self.table, 0, bytemuck::cast_slice(&table.words()));
        }
    }
}

impl Planes {
    fn has_room_for_strays(&self) -> bool {
        let (width, height) = self.size();
        self.work.size() >= WORK_HEADER + 4 * width as u64 * height as u64
    }

    fn size(&self) -> (u32, u32) {
        texture_size(&self.escape)
    }

    fn fit(&self, (width, height): (u32, u32), extra: bool) -> bool {
        self.size() == (width, height) && (self.extra.is_some() || !extra)
    }
}

pub struct Accumulation {
    subframe: wgpu::Texture,
    subframe_view: wgpu::TextureView,
    bind_group: wgpu::BindGroup,
}

/// Pipelines that [`MandelbrotRenderer::precompile`] builds at a time.
#[cfg(not(target_arch = "wasm32"))]
const COMPILERS: usize = 4;

/// Built on first use, or by [`MandelbrotRenderer::precompile`].
struct Pipelines {
    device: wgpu::Device,
    most_workgroups: u32,
    /// One per loop, by the index in [`Self::build`].
    modules: [OnceLock<wgpu::ShaderModule>; 9],
    direct_layout: wgpu::BindGroupLayout,
    perturbation_layout: wgpu::BindGroupLayout,
    stripe_layout: wgpu::BindGroupLayout,
    starts_layout: wgpu::BindGroupLayout,
    work_layout: wgpu::BindGroupLayout,
    built: Mutex<HashMap<Variant, wgpu::ComputePipeline>>,
    /// Those that [`Self::build_apart`] has begun.
    building: Mutex<HashSet<Variant>>,
    carry_layout: wgpu::BindGroupLayout,
    carry: OnceLock<wgpu::ComputePipeline>,
    count_layout: wgpu::BindGroupLayout,
    count: OnceLock<[wgpu::ComputePipeline; 2]>,
    average_layout: wgpu::BindGroupLayout,
    average: OnceLock<[wgpu::RenderPipeline; 2]>,
}

impl Pipelines {
    fn new(device: &wgpu::Device) -> Self {
        let average = [uniform::<f32>(), TEXTURE, WRITABLE, STORAGE, STORAGE];
        let average_layout = layout(device, wgpu::ShaderStages::FRAGMENT, &average);
        let layout = |bindings: &[_]| layout(device, wgpu::ShaderStages::COMPUTE, bindings);
        Self {
            device: device.clone(),
            most_workgroups: most_workgroups(&device.adapter_info().name),
            modules: Default::default(),
            // The larger of the two that use it.
            direct_layout: layout(&[uniform::<ReturnParams>()]),
            perturbation_layout: layout(&[
                uniform::<PerturbationParams>(),
                STORAGE,
                STORAGE,
                STORAGE,
                STORAGE,
                STORAGE,
                STORAGE,
            ]),
            stripe_layout: layout(&[STORAGE]),
            // The head starts, then an inner view's planes, or a `Map` and the black areas.
            starts_layout: layout(&[PLANE, PLANE, PLANE]),
            work_layout: layout(&[
                uniform::<Region>(),
                WRITABLE,
                plane_out(ESCAPE_FORMAT),
                plane_out(EXTRA_FORMAT),
                uniform::<[f32; MOST_LINES]>(),
            ]),
            carry_layout: layout(&lattice::carry_layout()),
            carry: OnceLock::new(),
            built: Default::default(),
            building: Default::default(),
            count_layout: layout(&[PLANE, WRITABLE]),
            count: OnceLock::new(),
            average_layout,
            average: OnceLock::new(),
        }
    }

    fn carry(&self) -> &wgpu::ComputePipeline {
        self.carry.get_or_init(|| {
            let module = self.device.create_shader_module(shader_source!("carry.wgsl"));
            compute_pipeline(&self.device, &module, "carry_over", &[Some(&self.carry_layout)], &[])
        })
    }

    fn count(&self) -> &[wgpu::ComputePipeline; 2] {
        self.count.get_or_init(|| {
            let module = self
                .device
                .create_shader_module(shader_source!("common.wgsl"; "histogram.wgsl"));
            let groups = [Some(&self.count_layout)];
            ["range", "count"].map(|entry| compute_pipeline(&self.device, &module, entry, &groups, &[]))
        })
    }

    /// The first pass starts the sums, the second adds to them. Both draw the
    /// mean so far.
    fn average(&self) -> &[wgpu::RenderPipeline; 2] {
        self.average.get_or_init(|| {
            let module = self
                .device
                .create_shader_module(shader_source!("fullscreen.wgsl"; "accumulate.wgsl"));
            ["fs_first", "fs_add"]
                .map(|entry| fullscreen_pipeline(&self.device, &module, entry, &self.average_layout, FRACTAL_FORMAT))
        })
    }

    /// A pipeline made for this density, if it is ready. Until then the one for any density, which draws the same.
    fn get_for(self: &Arc<Self>, variant: Variant, density: u32) -> wgpu::ComputePipeline {
        if !variant.striped {
            return self.get(variant);
        }
        let own = Variant {
            density: density as u8,
            ..variant
        };
        if let Some(pipeline) = self.built.lock().expect("nothing panics holding it").get(&own) {
            return pipeline.clone();
        }
        self.build_apart(own);
        self.get(variant)
    }

    /// Whether [`Self::get`] returns at once. If not, it soon will.
    fn ready(self: &Arc<Self>, variant: Variant) -> bool {
        let ready = self
            .built
            .lock()
            .expect("nothing panics holding it")
            .contains_key(&variant);
        if !ready {
            self.build_apart(variant);
        }
        ready
    }

    /// Without holding up the frame.
    fn build_apart(self: &Arc<Self>, variant: Variant) {
        if !self.building.lock().expect("nothing panics holding it").insert(variant) {
            return;
        }
        let pipelines = self.clone();
        #[cfg(not(target_arch = "wasm32"))]
        std::thread::spawn(move || pipelines.get(variant));
        #[cfg(target_arch = "wasm32")]
        wasm_bindgen_futures::spawn_local(async move {
            pipelines.build_in_background(variant).await;
        });
    }

    /// Whether it held up the GPU, if that was idle.
    #[cfg(target_arch = "wasm32")]
    async fn build_in_background(&self, variant: Variant) -> bool {
        let (pipeline, blocked) = crate::background::compute_pipeline(&self.device, || self.build(variant)).await;
        let mut built = self.built.lock().expect("nothing panics holding it");
        built.entry(variant).or_insert(pipeline);
        blocked
    }

    /// Builds without the lock, so that precompiling doesn't block a frame.
    fn get(&self, variant: Variant) -> wgpu::ComputePipeline {
        let built = || self.built.lock().expect("nothing panics holding it");
        if let Some(pipeline) = built().get(&variant) {
            return pipeline.clone();
        }
        let pipeline = self.build(variant);
        built().entry(variant).or_insert(pipeline).clone()
    }

    fn build(&self, variant: Variant) -> wgpu::ComputePipeline {
        let perturbed = matches!(variant.path, Loop::Perturbed { .. });
        let index = match variant.path {
            Loop::Direct => 0,
            Loop::Returning { kind, .. } => match kind {
                Returns::Alone => 5,
                Returns::Near { .. } => 6,
                Returns::Jumping { .. } => 8,
            },
            Loop::Perturbed { scale, .. } => match scale {
                Scale::Alone => 1,
                Scale::Jumping { .. } if variant.striped => 7,
                Scale::Jumping { .. } => 2,
                Scale::Following { .. } => 3,
                _ => 4,
            },
        };
        let module = self.modules[index].get_or_init(|| {
            let source = match index {
                0 => shader_source!("common.wgsl", "pixels.wgsl", "starts.wgsl"; "mandelbrot.wgsl"),
                1 => shader_source!("common.wgsl", "pixels.wgsl", "starts.wgsl", "reference.wgsl"; "alone.wgsl"),
                2 => shader_source!("common.wgsl", "pixels.wgsl", "starts.wgsl", "reference.wgsl", "split.wgsl", "table.wgsl", "jumping.wgsl", "ladder.wgsl"; "jump.wgsl"),
                3 => shader_source!("common.wgsl", "pixels.wgsl", "starts.wgsl", "reference.wgsl", "split.wgsl", "table.wgsl", "jumping.wgsl", "ladder.wgsl", "sums.wgsl"; "follow.wgsl"),
                4 => shader_source!("common.wgsl", "pixels.wgsl", "starts.wgsl", "reference.wgsl"; "perturbation.wgsl"),
                5 => shader_source!("common.wgsl", "pixels.wgsl", "split.wgsl", "map.wgsl", "own.wgsl"; "returns.wgsl"),
                6 => shader_source!("common.wgsl", "pixels.wgsl", "starts.wgsl", "split.wgsl", "table.wgsl", "map.wgsl", "own.wgsl", "walk.wgsl"; "returns_near.wgsl"),
                7 => shader_source!("common.wgsl", "pixels.wgsl", "starts.wgsl", "reference.wgsl", "split.wgsl", "table.wgsl", "jumping.wgsl", "sums.wgsl"; "striped.wgsl"),
                _ => shader_source!("common.wgsl", "pixels.wgsl", "starts.wgsl", "split.wgsl", "table.wgsl", "map.wgsl", "own.wgsl", "walk.wgsl"; "returns_jump.wgsl"),
            };
            fractal_module(&self.device, source)
        });
        let view = match perturbed {
            false => &self.direct_layout,
            true => &self.perturbation_layout,
        };
        // The stripe table, or the jumps, which are never used together.
        let stripes = (index != 0 && index != 5).then_some(&self.stripe_layout);
        let groups = [Some(view), stripes, Some(&self.work_layout), Some(&self.starts_layout)];
        compute_pipeline(&self.device, module, "iterate", &groups, &variant.constants())
    }
}

struct JumpBuffers {
    jumps: Weak<Jumps>,
    starts: Weak<Starts>,
    cells: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

struct StripeBuffers {
    source: Weak<StripeTable>,
    bind_group: wgpu::BindGroup,
}

struct PerturbationBuffers {
    source: Weak<ReferenceOrbit>,
    /// A rebuilt table can share the same values.
    values: Weak<Vec<OrbitValue>>,
    orbit: wgpu::Buffer,
    reference: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

struct OffscreenTarget {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    bind_group: wgpu::BindGroup,
}

/// wgpu rejects empty storage buffers. Written through the queue, because
/// mapping at creation clears the buffer first, and in a browser copies it
/// twice more.
pub(crate) fn storage(device: &wgpu::Device, queue: &wgpu::Queue, contents: &[u8]) -> wgpu::Buffer {
    use wgpu::BufferUsages as Usage;
    let storage = buffer(
        device,
        "storage",
        contents.len().max(16) as u64,
        Usage::STORAGE | Usage::COPY_DST,
    );
    queue.write_buffer(&storage, 0, contents);
    storage
}

fn sums_size(width: u32, height: u32) -> u64 {
    3 * size_of::<f32>() as u64 * width as u64 * height as u64
}

fn largest_binding(device: &wgpu::Device) -> u64 {
    let limits = device.limits();
    limits.max_storage_buffer_binding_size.min(limits.max_buffer_size)
}

pub(crate) fn buffer(device: &wgpu::Device, label: &str, size: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage,
        mapped_at_creation: false,
    })
}

pub fn texture(
    device: &wgpu::Device,
    label: &str,
    size: (u32, u32),
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
) -> wgpu::Texture {
    texture_seen_as(device, label, size, format, usage, &[])
}

fn texture_seen_as(
    device: &wgpu::Device,
    label: &str,
    (width, height): (u32, u32),
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
    view_formats: &[wgpu::TextureFormat],
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats,
    })
}

fn texture_size(texture: &wgpu::Texture) -> (u32, u32) {
    (texture.width(), texture.height())
}

/// The timestamps that a pass writes: where it begins, if all of the frame begins there, and the same for the end.
fn part_of<'a>(
    timestamps: &Option<wgpu::ComputePassTimestampWrites<'a>>,
    begins: bool,
    ends: bool,
) -> Option<wgpu::ComputePassTimestampWrites<'a>> {
    let writes = timestamps.clone()?;
    let writes = wgpu::ComputePassTimestampWrites {
        beginning_of_pass_write_index: writes.beginning_of_pass_write_index.filter(|_| begins),
        end_of_pass_write_index: writes.end_of_pass_write_index.filter(|_| ends),
        ..writes
    };
    // A pass must write at least one of the two.
    let some = writes.beginning_of_pass_write_index.is_some() || writes.end_of_pass_write_index.is_some();
    some.then_some(writes)
}

fn texels(device: &wgpu::Device, queue: &wgpu::Queue, size: (u32, u32), texels: &[u8]) -> wgpu::TextureView {
    let usage = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST;
    let texture = texture(device, "texels", size, wgpu::TextureFormat::Rgba32Uint, usage);
    queue.write_texture(
        texture.as_image_copy(),
        texels,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(16 * size.0),
            rows_per_image: None,
        },
        texture.size(),
    );
    texture.create_view(&Default::default())
}

/// With an inner view's planes, or with a [`Map`].
fn starts_group(
    pipelines: &Pipelines,
    starts: &wgpu::TextureView,
    [first, second]: &[Option<wgpu::TextureView>; 2],
) -> wgpu::BindGroup {
    let views = [
        starts,
        first.as_ref().unwrap_or(starts),
        second.as_ref().unwrap_or(starts),
    ];
    let views = views.map(wgpu::BindingResource::TextureView);
    bind_group(&pipelines.device, &pipelines.starts_layout, &views)
}

/// Bound in place of an extra plane that the frame doesn't need.
fn no_extra(device: &wgpu::Device) -> wgpu::TextureView {
    let usage = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING;
    texture(device, "no extra plane", (1, 1), EXTRA_FORMAT, usage).create_view(&Default::default())
}

impl MandelbrotRenderer {
    // In a browser the pipelines aren't `Send`, and stay on one thread.
    #[cfg_attr(target_arch = "wasm32", allow(clippy::arc_with_non_send_sync))]
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, surface_format: wgpu::TextureFormat) -> Self {
        Self::with(device, queue, surface_format, Arc::new(Pipelines::new(device)))
    }

    fn with(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        surface_format: wgpu::TextureFormat,
        pipelines: Arc<Pipelines>,
    ) -> Self {
        use wgpu::BufferUsages as Usage;
        let uniform_buffer = |label, size| buffer(device, label, size, Usage::UNIFORM | Usage::COPY_DST);

        let palette = buffer(
            device,
            "palette",
            PALETTE_MAP_SIZE + (COLORING_LUT_SIZE * size_of::<[f32; 4]>()) as u64,
            Usage::STORAGE | Usage::COPY_DST,
        );

        let no_stripes = bind_group(
            device,
            &pipelines.stripe_layout,
            &[storage(device, queue, &[0; 4]).as_entire_binding()],
        );
        let params_buffer = uniform_buffer("direct uniforms", uniform_size::<ReturnParams>());

        let fragment_layout = |bindings: &[_]| layout(device, wgpu::ShaderStages::FRAGMENT, bindings);

        let colour_layout = fragment_layout(&[
            uniform::<ColourUniforms>(),
            STORAGE,
            STORAGE,
            PLANE,
            PLANE,
            STORAGE,
            STORAGE,
        ]);
        let colour_module =
            device.create_shader_module(shader_source!("common.wgsl", "fullscreen.wgsl"; "colour.wgsl"));
        let colour_pipeline = fullscreen_pipeline(device, &colour_module, "fs_colour", &colour_layout, FRACTAL_FORMAT);
        let no_extra = no_extra(device);

        let blit_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let blit_bind_group_layout = fragment_layout(&[TEXTURE, SAMPLER]);
        let blit_module = device.create_shader_module(shader_source!("fullscreen.wgsl"; "blit.wgsl"));
        // The blit samples in linear light, so a non-sRGB surface needs the
        // shader to encode.
        let blit_entry = if surface_format.is_srgb() {
            "fs_main"
        } else {
            "fs_encode"
        };
        let blit_pipeline = fullscreen_pipeline(
            device,
            &blit_module,
            blit_entry,
            &blit_bind_group_layout,
            surface_format,
        );

        Self {
            accumulate_params: uniform_buffer("accumulate uniforms", uniform_size::<f32>()),
            srgb_decode: storage(device, queue, bytemuck::cast_slice(srgb_decode_table())),
            accumulation: None,
            bind_group: bind_group(device, &pipelines.direct_layout, &[params_buffer.as_entire_binding()]),
            params_buffer,
            perturbation_params_buffer: uniform_buffer("perturbation uniforms", uniform_size::<PerturbationParams>()),
            region: uniform_buffer("region", uniform_size::<Region>()),
            starts: Mutex::default(),
            jumps: Mutex::default(),
            strays: buffer(device, "strays", 4, Usage::COPY_SRC | Usage::COPY_DST),
            no_starts: texels(device, queue, (TERMS as u32 + 2, 1), &[0; 16 * (TERMS + 2)]),
            no_black: texels(device, queue, (1, 1), &[0; 16]),
            map: Mutex::default(),
            lines: uniform_buffer("lines", uniform_size::<[f32; MOST_LINES]>()),
            no_lattice: storage(device, queue, &NO_LATTICE.to_le_bytes()),
            lattice: None,
            pace: Pace::new(device, queue),
            exact_ms: 0.0,
            perturbation: None,
            inner: None,
            no_stripes,
            stripes: None,
            histogram: Histogram::new(device, Arc::clone(&pipelines)),
            pipelines,
            palette,
            srgb_encode: storage(device, queue, srgb_encode_table()),
            palette_written: None,
            colour_pipeline,
            colour_layout,
            colour_params: uniform_buffer("colour uniforms", uniform_size::<ColourUniforms>()),
            no_extra,
            offscreen: None,
            anchor: None,
            scratch: None,
            blit_pipeline,
            blit_bind_group_layout,
            blit_sampler,
            #[cfg(any(test, feature = "testing"))]
            iterations_drawn: Default::default(),
        }
    }

    /// Builds the pipelines that a frame may need later.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn precompile(&self) -> JoinHandle<()> {
        let pipelines = Arc::clone(&self.pipelines);
        std::thread::Builder::new()
            .name("pipelines".into())
            .spawn(move || {
                pipelines.average();
                pipelines.carry();
                pipelines.count();
                let variants = Mutex::new(Variant::all());
                let next = || variants.lock().expect("nothing panics holding it").next();
                std::thread::scope(|scope| {
                    for _ in 0..COMPILERS {
                        scope.spawn(|| {
                            while let Some(variant) = next() {
                                pipelines.get(variant);
                            }
                        });
                    }
                });
            })
            .expect("a thread to build the pipelines on")
    }

    /// Builds the pipelines that a frame may need later, one at a time, as the page is in use. Gives up in a browser
    /// where that stops the GPU: there are over 200, and frames would hardly be drawn until the last.
    #[cfg(target_arch = "wasm32")]
    pub fn precompile(&self) {
        let pipelines = Arc::downgrade(&self.pipelines);
        wasm_bindgen_futures::spawn_local(async move {
            for variant in Variant::all() {
                let Some(pipelines) = pipelines.upgrade() else {
                    return;
                };
                crate::background::idle(&pipelines.device).await;
                let new = pipelines
                    .building
                    .lock()
                    .expect("nothing panics holding it")
                    .insert(variant);
                if new && pipelines.build_in_background(variant).await {
                    return;
                }
            }
        });
    }

    /// Whether the pipelines for a frame are built. If not, they soon are.
    fn ready(&self, uniforms: &Uniforms, listed: bool) -> bool {
        let inner = uniforms.inner.as_ref();
        let inner = inner.is_none_or(|inner| self.ready(&inner.view, listed));
        let variant = Variant {
            listed,
            ..uniforms.variant
        };
        // Asks for all of them, even if the first isn't.
        variant
            .passes()
            .fold(inner, |ready, variant| self.pipelines.ready(variant) && ready)
    }

    /// How long the last exact frame of a window took, in milliseconds. Zero until one is timed, or if
    /// the device can't tell.
    pub fn exact_ms(&self) -> f64 {
        self.exact_ms
    }

    #[cfg(any(test, feature = "testing"))]
    pub fn set_exact_ms(&mut self, ms: f64) {
        (self.exact_ms, self.pace) = (ms, None);
    }

    /// For a moving frame: the points it iterated, and how much coarser than usual it was.
    pub fn moving_quality(&self) -> Option<(usize, f64)> {
        self.lattice.as_ref().map(|lattice| lattice.last)
    }

    /// Uploads what `mandelbrot` needs and frees what it doesn't. Call it every
    /// frame.
    ///
    /// Returns false if the orbit or a table is too big to bind: that view must
    /// be drawn on the CPU.
    #[must_use]
    pub fn sync(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, mandelbrot: &Mandelbrot) -> bool {
        self.write_palette(queue, mandelbrot);
        if !mandelbrot.antialiasing {
            (self.scratch, self.accumulation) = (None, None);
        }
        let Some(orbit) = mandelbrot.active_orbit() else {
            // Zooming out keeps the orbit for later, so wait until nobody holds
            // it.
            if self
                .perturbation
                .as_ref()
                .is_some_and(|buffers| buffers.values.strong_count() == 0)
            {
                (self.perturbation, self.stripes, self.inner) = (None, None, None);
            }
            return true;
        };
        if !self.upload_orbit(device, queue, orbit) {
            return false;
        }
        match mandelbrot.stripe_table() {
            // Shorter than the orbit, so it fits if the orbit did.
            Some(table) => self.upload_stripes(device, queue, &table),
            None => self.stripes = None,
        }
        self.sync_inner(device, queue, mandelbrot)
    }

    fn sync_inner(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, mandelbrot: &Mandelbrot) -> bool {
        let Some(inner) = mandelbrot.inner() else {
            self.inner = None;
            return true;
        };
        let size = (mandelbrot.width as u32, mandelbrot.height as u32);
        let mut own = match self.inner.take() {
            Some(own) if own.planes.fit(size, true) => own,
            _ => {
                let renderer = Self::with(device, queue, FRACTAL_FORMAT, self.pipelines.clone());
                let planes = renderer.planes(device, size, true);
                Box::new(InnerRenderer {
                    renderer,
                    planes,
                    listed: Mutex::default(),
                })
            }
        };
        let synced = own.renderer.sync(device, queue, &inner.view);
        self.inner = Some(own);
        synced
    }

    /// The shader interpolates the table itself, as [`Mandelbrot::sample_lut`]
    /// does: a filtering sampler would quantise the weight.
    fn write_palette(&mut self, queue: &wgpu::Queue, mandelbrot: &Mandelbrot) {
        let palette = PaletteKey::of(mandelbrot);
        let written = self.palette_written.replace(palette);
        if written != Some(palette) {
            queue.write_buffer(&self.palette, 0, bytemuck::cast_slice(&palette.map));
        }
        if written.is_none_or(|written| written.table != palette.table) {
            let table = mandelbrot.build_smooth_lut();
            queue.write_buffer(&self.palette, PALETTE_MAP_SIZE, bytemuck::cast_slice(&table));
        }
    }

    fn upload_stripes(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, table: &Arc<StripeTable>) {
        if let Some(buffers) = &self.stripes
            && Weak::as_ptr(&buffers.source) == Arc::as_ptr(table)
        {
            return;
        }
        debug_assert!(table.values().len() > STRIPE_RUNS);
        let buffer = storage(device, queue, bytemuck::cast_slice(table.values()));
        self.stripes = Some(StripeBuffers {
            source: Arc::downgrade(table),
            bind_group: bind_group(device, &self.pipelines.stripe_layout, &[buffer.as_entire_binding()]),
        });
    }

    fn upload_orbit(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, orbit: &Arc<ReferenceOrbit>) -> bool {
        if let Some(buffers) = &self.perturbation
            && Weak::as_ptr(&buffers.source) == Arc::as_ptr(orbit)
        {
            return true;
        }
        let bla = &orbit.bla;
        // A binding can't be empty, so bind an unused row if there is no LA
        // table.
        let table = orbit.paying_rows();
        let unread = [PackedRow::default()];
        let rows = table.map_or(&unread[..], |table| &table.rows);
        // Views without a table can jump, which reads the orbit's tails instead.
        let coefficients: &[u8] = match bla.levels() {
            0 => bytemuck::cast_slice(&orbit.tails),
            _ => bytemuck::cast_slice(bla.coefficients()),
        };
        let largest = (orbit.values.len() * size_of::<OrbitValue>())
            .max(coefficients.len())
            .max(size_of_val(bla.radii()))
            .max(size_of_val(rows)) as u64;
        // Taken even if the upload fails, so that a stale table is never used.
        let resident = self.perturbation.take();
        if largest > largest_binding(device) {
            return false;
        }

        let (values, reference) = match resident {
            Some(buffers) if Weak::as_ptr(&buffers.values) == Arc::as_ptr(&orbit.values) => {
                (buffers.orbit, buffers.reference)
            }
            _ => (
                storage(device, queue, bytemuck::cast_slice(&orbit.values)),
                storage(device, queue, bytemuck::cast_slice(&orbit.reference)),
            ),
        };
        let starts = table.map_or_else(|| vec![[0; 4]], |table| table.starts.packed());
        let bind_group = bind_group(
            device,
            &self.pipelines.perturbation_layout,
            &[
                self.perturbation_params_buffer.as_entire_binding(),
                values.as_entire_binding(),
                reference.as_entire_binding(),
                storage(device, queue, coefficients).as_entire_binding(),
                storage(device, queue, bytemuck::cast_slice(bla.radii())).as_entire_binding(),
                storage(device, queue, bytemuck::cast_slice(rows)).as_entire_binding(),
                storage(device, queue, bytemuck::cast_slice(&starts)).as_entire_binding(),
            ],
        );
        self.perturbation = Some(PerturbationBuffers {
            source: Arc::downgrade(orbit),
            values: Arc::downgrade(&orbit.values),
            orbit: values,
            reference,
            bind_group,
        });
        true
    }

    pub fn planes(&self, device: &wgpu::Device, size: (u32, u32), extra: bool) -> Planes {
        // Room for every pixel as a stray.
        let bytes = WORK_HEADER + 4 * size.0 as u64 * size.1 as u64;
        let work = buffer(
            device,
            "pixels taken",
            bytes.min(largest_binding(device)),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        );
        self.planes_with(device, size, extra, work, &self.no_lattice)
    }

    /// `work` and `screen` are a [`Lattice`]'s.
    fn planes_with(
        &self,
        device: &wgpu::Device,
        size: (u32, u32),
        extra: bool,
        work: wgpu::Buffer,
        screen: &wgpu::Buffer,
    ) -> Planes {
        let usage =
            wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC;
        let escape = texture(device, "escape plane", size, ESCAPE_FORMAT, usage);
        let escape_view = escape.create_view(&Default::default());
        let extra = extra.then(|| texture(device, "extra plane", size, EXTRA_FORMAT, usage));
        let extra_view = match &extra {
            Some(extra) => extra.create_view(&Default::default()),
            None => self.no_extra.clone(),
        };
        let colour_bind_group = bind_group(
            device,
            &self.colour_layout,
            &[
                self.colour_params.as_entire_binding(),
                self.palette.as_entire_binding(),
                self.srgb_encode.as_entire_binding(),
                wgpu::BindingResource::TextureView(&escape_view),
                wgpu::BindingResource::TextureView(&extra_view),
                self.histogram.table.as_entire_binding(),
                screen.as_entire_binding(),
            ],
        );
        let histogram_bind_group = bind_group(
            device,
            &self.pipelines.count_layout,
            &[
                wgpu::BindingResource::TextureView(&escape_view),
                self.histogram.counts.as_entire_binding(),
            ],
        );
        let work_bind_group = bind_group(
            device,
            &self.pipelines.work_layout,
            &[
                self.region.as_entire_binding(),
                work.as_entire_binding(),
                wgpu::BindingResource::TextureView(&escape_view),
                wgpu::BindingResource::TextureView(&extra_view),
                self.lines.as_entire_binding(),
            ],
        );
        Planes {
            escape,
            extra,
            colour_bind_group,
            histogram_bind_group,
            work_bind_group,
            work,
        }
    }

    fn fitted(&self, device: &wgpu::Device, planes: Option<Planes>, size: (u32, u32), extra: bool) -> Planes {
        planes
            .filter(|planes| planes.fit(size, extra))
            .unwrap_or_else(|| self.planes(device, size, extra))
    }

    /// Whether the anchor already holds `frame`'s escapes. If not, readies its
    /// planes for them.
    fn fit_anchor(&mut self, device: &wgpu::Device, frame: &Frame) -> bool {
        if let Some(anchor) = &self.anchor
            && anchor.planes.size() == frame.size
            && anchor.escapes.as_ref() == Some(&frame.uniforms)
        {
            return true;
        }
        let planes = self.anchor.take().map(|anchor| anchor.planes);
        self.anchor = Some(Anchor {
            planes: self.fitted(device, planes, frame.size, frame.uniforms.extra()),
            escapes: None,
            counted: None,
        });
        false
    }

    /// The histogram mode to count the anchor for, if any. Later subframes use
    /// their first frame's table.
    fn uncounted(&self, frame: &Frame) -> Option<HistogramMode> {
        let mode = frame.colour.histogram?;
        let counted = self.anchor.as_ref().is_some_and(|anchor| anchor.counted == Some(mode));
        (frame.index == 0 && !counted).then_some(mode)
    }

    /// Needs [`Self::sync`] first. `region` defaults to all of `planes`.
    fn iterate(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        planes: &Planes,
        uniforms: &Uniforms,
        region: Option<Region>,
        timestamps: Option<wgpu::ComputePassTimestampWrites>,
    ) {
        let region = region.unwrap_or_else(|| {
            let (width, height) = planes.size();
            Region {
                x: 0,
                y: 0,
                width,
                height,
            }
        });
        if let Some(inner) = &uniforms.inner {
            let own = self.inner.as_ref().expect("synced");
            let first = part_of(&timestamps, true, false);
            own.renderer
                .iterate(queue, encoder, &own.planes, &inner.view, Some(region), first);
        }
        encoder.clear_buffer(&planes.work, 0, Some(WORK_HEADER));
        let rest = part_of(&timestamps, uniforms.inner.is_none(), true);
        self.iterate_in(queue, encoder, planes, uniforms, region, rest);
    }

    /// Iterates the points in the planes' work list, of a lattice of `size` lines.
    fn iterate_listed(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        planes: &Planes,
        uniforms: &Uniforms,
        [width, height]: [u32; 2],
        timestamps: Option<wgpu::ComputePassTimestampWrites>,
    ) {
        let mut uniforms = uniforms.clone();
        uniforms.variant.listed = true;
        let region = Region {
            x: 0,
            y: 0,
            width,
            height,
        };
        if let Some(inner) = &uniforms.inner {
            let own = self.inner.as_ref().expect("synced");
            let first = part_of(&timestamps, true, false);
            own.renderer
                .iterate_listed(queue, encoder, &own.listed(planes), &inner.view, [width, height], first);
            // Not the list, only the strays.
            encoder.clear_buffer(&planes.work, 8, Some(8));
        }
        let rest = part_of(&timestamps, uniforms.inner.is_none(), true);
        self.iterate_in(queue, encoder, planes, &uniforms, region, rest);
    }

    /// Where the lines of a [`Lattice`] are, in pixels.
    fn write_lines(&self, queue: &wgpu::Queue, at: &[f32]) {
        queue.write_buffer(&self.lines, 0, bytemuck::cast_slice(at));
        if let Some(inner) = &self.inner {
            inner.renderer.write_lines(queue, at);
        }
    }

    fn iterate_in(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        planes: &Planes,
        uniforms: &Uniforms,
        region: Region,
        timestamps: Option<wgpu::ComputePassTimestampWrites>,
    ) {
        #[cfg(any(test, feature = "testing"))]
        self.iterations_drawn.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        debug_assert!(planes.extra.is_some() || !uniforms.extra(), "planes made for the frame");
        let jumps = uniforms
            .jumps
            .as_ref()
            .zip(uniforms.starts.as_ref())
            .map(|(jumps, starts)| {
                let ladder = uniforms.inner.as_ref().map(|inner| &*inner.ladder);
                self.jumps_group(queue, jumps, starts, ladder)
            });
        let (buffer, view, stripes) = match uniforms.params {
            LoopParams::Direct(_) => (&self.params_buffer, &self.bind_group, None),
            LoopParams::Returning(_) => (&self.params_buffer, &self.bind_group, Some(&self.no_stripes)),
            LoopParams::Perturbation(_) => {
                let orbit = self.perturbation.as_ref().expect("the view's orbit, synced");
                let stripes = match uniforms.variant.striped {
                    true => &self.stripes.as_ref().expect("its stripe table, synced").bind_group,
                    false => &self.no_stripes,
                };
                (&self.perturbation_params_buffer, &orbit.bind_group, Some(stripes))
            }
        };
        queue.write_buffer(buffer, 0, uniforms.bytes());
        queue.write_buffer(&self.region, 0, bytemuck::bytes_of(&region));
        let view_of = |texture: &wgpu::Texture| texture.create_view(&Default::default());
        let more = match (&uniforms.map, uniforms.inner.as_ref().and(self.inner.as_ref())) {
            (Some(map), _) => [
                Some(self.map_view(queue, map)),
                Some(match &uniforms.black {
                    Some(black) => self.black_view(queue, black),
                    None => self.no_black.clone(),
                }),
            ],
            (None, Some(inner)) => {
                let listed = uniforms.variant.listed.then(|| inner.listed(planes));
                let planes = listed.as_deref().unwrap_or(&inner.planes);
                [Some(view_of(&planes.escape)), planes.extra.as_ref().map(view_of)]
            }
            (None, None) => [None, None],
        };
        let starts = self.starts_group(queue, uniforms.starts.as_ref(), more);
        let mut run = |variant: Variant, timestamps| {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: timestamps,
            });
            pass.set_pipeline(&self.pipelines.get_for(variant, uniforms.density()));
            pass.set_bind_group(0, view, &[]);
            if let Some(table) = jumps.as_ref().filter(|_| variant.reads_jumps()).or(stripes) {
                pass.set_bind_group(1, table, &[]);
            }
            pass.set_bind_group(2, &planes.work_bind_group, &[]);
            pass.set_bind_group(3, &starts, &[]);
            let workgroups = (region.width * region.height).div_ceil(WORKGROUP);
            pass.dispatch_workgroups(workgroups.min(self.pipelines.most_workgroups), 1, 1);
            drop(pass);
            // The strays are taken from the start.
            encoder.clear_buffer(&planes.work, 0, Some(4));
            if !variant.strays {
                // They end where this pass left off. A buffer can't be copied to itself.
                encoder.copy_buffer_to_buffer(&planes.work, 8, &self.strays, 0, 4);
                encoder.copy_buffer_to_buffer(&self.strays, 0, &planes.work, 12, 4);
            }
        };
        let passes: Vec<Variant> = uniforms.variant.passes().collect();
        let &[first, .., last] = &passes[..] else {
            run(uniforms.variant, timestamps);
            return;
        };
        if !planes.has_room_for_strays() {
            let variant = Variant { strays: false, ..last };
            run(variant, timestamps);
            return;
        }
        for variant in passes {
            run(variant, part_of(&timestamps, variant == first, variant == last));
        }
    }

    /// The bind group with a view's jumps and the cells its tiles start from, uploaded if they aren't the last ones.
    fn jumps_group(
        &self,
        queue: &wgpu::Queue,
        jumps: &Arc<Jumps>,
        starts: &Arc<Starts>,
        ladder: Option<&Ladder>,
    ) -> wgpu::BindGroup {
        let mut last = self.jumps.lock().unwrap_or_else(PoisonError::into_inner);
        let ladder = ladder.map(Ladder::words).unwrap_or_default();
        let cells = [
            bytemuck::cast_slice(&starts.cells),
            bytemuck::cast_slice(&starts.stripes),
            bytemuck::cast_slice(&ladder),
        ]
        .concat();
        let cells = &cells[..];
        let end = size_of_val(&jumps.words[..]) as u64;
        if let Some(buffers) = &mut *last
            && end + cells.len() as u64 <= buffers.cells.size()
        {
            let new_table = Weak::as_ptr(&buffers.jumps) != Arc::as_ptr(jumps);
            if new_table {
                queue.write_buffer(&buffers.cells, 0, bytemuck::cast_slice(&jumps.words));
                buffers.jumps = Arc::downgrade(jumps);
            }
            if new_table || Weak::as_ptr(&buffers.starts) != Arc::as_ptr(starts) {
                queue.write_buffer(&buffers.cells, end, cells);
                buffers.starts = Arc::downgrade(starts);
            }
            return buffers.bind_group.clone();
        }
        let device = &self.pipelines.device;
        let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let buffer = buffer(device, "jumps", end + cells.len() as u64, usage);
        queue.write_buffer(&buffer, 0, bytemuck::cast_slice(&jumps.words));
        queue.write_buffer(&buffer, end, cells);
        let bind_group = bind_group(device, &self.pipelines.stripe_layout, &[buffer.as_entire_binding()]);
        *last = Some(JumpBuffers {
            jumps: Arc::downgrade(jumps),
            starts: Arc::downgrade(starts),
            cells: buffer,
            bind_group: bind_group.clone(),
        });
        bind_group
    }

    fn black_view(&self, queue: &wgpu::Queue, black: &Black) -> wgpu::TextureView {
        const TEXELS: usize = size_of::<black::Tile>() / 16;
        let size = (black.across * TEXELS, black.tiles.len() / black.across);
        let tiles = bytemuck::cast_slice(&black.tiles);
        texels(&self.pipelines.device, queue, (size.0 as u32, size.1 as u32), tiles)
    }

    fn map_view(&self, queue: &wgpu::Queue, map: &Arc<Map>) -> wgpu::TextureView {
        let mut last = self.map.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((of, view)) = &*last
            && Weak::as_ptr(of) == Arc::as_ptr(map)
        {
            return view.clone();
        }
        let words = map.words();
        let size = (WORDS_ACROSS as u32, (words.len() / WORDS_ACROSS) as u32);
        let view = texels(&self.pipelines.device, queue, size, bytemuck::cast_slice(&words));
        *last = Some((Arc::downgrade(map), view.clone()));
        view
    }

    /// The bind group with a view's head starts, uploaded if they aren't the last ones.
    fn starts_group(
        &self,
        queue: &wgpu::Queue,
        starts: Option<&Arc<Starts>>,
        more: [Option<wgpu::TextureView>; 2],
    ) -> wgpu::BindGroup {
        const TEXELS: u32 = TERMS as u32 + 2;
        let Some(starts) = starts else {
            return starts_group(&self.pipelines, &self.no_starts, &more);
        };
        let mut last = self.starts.lock().unwrap_or_else(PoisonError::into_inner);
        let plain = more.iter().all(Option::is_none);
        if let Some((of, group)) = &*last
            && Weak::as_ptr(of) == Arc::as_ptr(starts)
            && plain
        {
            return group.clone();
        }
        let across = starts.across as u32;
        let size = (across * TEXELS, starts.tiles.len() as u32 / across);
        let tiles = bytemuck::cast_slice(&starts.tiles);
        let view = texels(&self.pipelines.device, queue, size, tiles);
        let group = starts_group(&self.pipelines, &view, &more);
        // What else there is may be replaced.
        *last = plain.then(|| (Arc::downgrade(starts), group.clone()));
        group
    }

    pub fn colour(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        planes: &Planes,
        target: &wgpu::TextureView,
        colour: &ColourParams,
        timestamps: Option<wgpu::RenderPassTimestampWrites>,
    ) {
        queue.write_buffer(&self.colour_params, 0, bytemuck::bytes_of(&colour.uniforms));
        draw_fullscreen(
            encoder,
            target,
            &self.colour_pipeline,
            &planes.colour_bind_group,
            timestamps,
        );
    }

    /// Iterates into `planes`, then colours into `target`. `timer` covers both.
    #[allow(clippy::too_many_arguments)]
    pub fn draw(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        planes: &Planes,
        target: &wgpu::TextureView,
        uniforms: &Uniforms,
        colour: &ColourParams,
        timer: Option<&GpuTimer>,
    ) {
        self.draw_lagging(device, queue, encoder, planes, target, (uniforms, colour), timer, false);
    }

    /// With `lag`, a Live frame uses the previous table and leaves its counts
    /// pending.
    #[allow(clippy::too_many_arguments)]
    fn draw_lagging(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        planes: &Planes,
        target: &wgpu::TextureView,
        (uniforms, colour): (&Uniforms, &ColourParams),
        timer: Option<&GpuTimer>,
        lag: bool,
    ) {
        let pixels = planes.size().0 as usize * planes.size().1 as usize;
        // The planes stay borrowed while the pass is recorded, so the clock is taken out.
        let mut pace = self.pace.take_if(|_| lag && timer.is_none());
        let begins = match &mut pace {
            Some(pace) => pace.times(pixels),
            None => timer.map(GpuTimer::begins),
        };
        match colour
            .histogram
            .filter(|&mode| !self.histogram.keeps(device, queue, mode))
        {
            None => self.iterate(queue, encoder, planes, uniforms, None, begins),
            Some(mode) => {
                // Submitted before the colour pass, because the counts may have
                // to be read back first.
                let mut iteration = device.create_command_encoder(&Default::default());
                self.iterate(queue, &mut iteration, planes, uniforms, None, begins);
                if self.histogram.follows(mode) || (lag && self.histogram.state.table().is_some()) {
                    let due = mode == HistogramMode::Live;
                    self.histogram
                        .send(device, queue, iteration, planes, (mode, due), || ());
                } else {
                    self.histogram.count(device, queue, iteration, planes, mode);
                }
            }
        }
        self.pace = pace.or_else(|| self.pace.take());
        self.colour(queue, encoder, planes, target, colour, timer.map(GpuTimer::ends));
    }

    /// Whether the device can bind the sums for anti-aliasing this size.
    pub fn refines(&self, (width, height): (u32, u32)) -> bool {
        sums_size(width, height) <= largest_binding(&self.pipelines.device)
    }

    pub fn accumulation(&self, device: &wgpu::Device, width: u32, height: u32) -> Option<Accumulation> {
        if !self.refines((width, height)) {
            return None;
        }
        // COPY_DST because the window copies its first subframe in.
        let subframe = texture(
            device,
            "subframe",
            (width, height),
            FRACTAL_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST,
        );
        let subframe_view = subframe.create_view(&Default::default());
        let sums = buffer(device, "sums", sums_size(width, height), wgpu::BufferUsages::STORAGE);
        let bind_group = bind_group(
            device,
            &self.pipelines.average_layout,
            &[
                self.accumulate_params.as_entire_binding(),
                wgpu::BindingResource::TextureView(&subframe_view),
                sums.as_entire_binding(),
                self.srgb_decode.as_entire_binding(),
                self.srgb_encode.as_entire_binding(),
            ],
        );
        Some(Accumulation {
            subframe,
            subframe_view,
            bind_group,
        })
    }

    /// Draws the mean so far into `target`. `samples` includes this subframe.
    pub fn add_subframe(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        accumulation: &Accumulation,
        target: &wgpu::TextureView,
        samples: usize,
        timestamps: Option<wgpu::RenderPassTimestampWrites>,
    ) {
        let [first, add] = self.pipelines.average();
        let pipeline = if samples <= 1 {
            first
        } else {
            queue.write_buffer(&self.accumulate_params, 0, bytemuck::bytes_of(&resolve_scale(samples)));
            add
        };
        draw_fullscreen(encoder, target, pipeline, &accumulation.bind_group, timestamps);
    }

    #[cfg(any(test, feature = "testing"))]
    pub fn iterations_drawn(&self) -> usize {
        self.iterations_drawn.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Returns false if there is no frame yet or the device can't bind the
    /// sums.
    fn prepare_refinement(&mut self, device: &wgpu::Device, uniforms: &Uniforms) -> bool {
        let Some(size @ (width, height)) = self.offscreen.as_ref().map(|o| texture_size(&o.texture)) else {
            return false;
        };
        if self
            .accumulation
            .as_ref()
            .is_none_or(|a| texture_size(&a.subframe) != size)
        {
            self.accumulation = self.accumulation(device, width, height);
        }
        let scratch = self.scratch.take();
        self.scratch = Some(self.fitted(device, scratch, size, uniforms.extra()));
        self.accumulation.is_some()
    }

    /// Subframe 0 is the plain frame, already in the offscreen target: the
    /// first refinement adds it too.
    fn average(&self, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder, colour: &ColourParams, index: usize) {
        let (Some(offscreen), Some(accumulation), Some(scratch)) = (&self.offscreen, &self.accumulation, &self.scratch)
        else {
            return;
        };
        if index <= 1 {
            encoder.copy_texture_to_texture(
                offscreen.texture.as_image_copy(),
                accumulation.subframe.as_image_copy(),
                offscreen.texture.size(),
            );
            self.add_subframe(queue, encoder, accumulation, &offscreen.view, 1, None);
        }
        self.colour(queue, encoder, scratch, &accumulation.subframe_view, colour, None);
        self.add_subframe(queue, encoder, accumulation, &offscreen.view, index + 1, None);
    }

    fn ensure_offscreen(&mut self, device: &wgpu::Device, size: (u32, u32)) {
        if self
            .offscreen
            .as_ref()
            .is_some_and(|offscreen| texture_size(&offscreen.texture) == size)
        {
            return;
        }
        let texture = texture_seen_as(
            device,
            "offscreen",
            size,
            FRACTAL_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC,
            &[FRACTAL_VIEW_FORMAT],
        );
        let view = texture.create_view(&Default::default());
        let srgb_view = texture.create_view(&wgpu::TextureViewDescriptor {
            format: Some(FRACTAL_VIEW_FORMAT),
            ..Default::default()
        });
        let bind_group = bind_group(
            device,
            &self.blit_bind_group_layout,
            &[
                wgpu::BindingResource::TextureView(&srgb_view),
                wgpu::BindingResource::Sampler(&self.blit_sampler),
            ],
        );
        self.offscreen = Some(OffscreenTarget {
            texture,
            view,
            bind_group,
        });
    }

    fn show(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        frame: &Frame,
        timer: Option<&GpuTimer>,
    ) {
        let Frame { uniforms, colour, .. } = frame;
        self.ensure_offscreen(device, frame.size);
        // The frame on screen may be waiting for its counts, which are back by
        // now.
        if self.histogram.lags() {
            self.histogram.settle(device, queue);
        }
        if let Some(pace) = &mut self.pace
            && let Some((ms, _)) = pace.advance(device, encoder)
        {
            self.exact_ms = ms;
        }
        if let Some(moving) = &frame.moving
            && colour
                .histogram
                .is_none_or(|mode| self.histogram.keeps(device, queue, mode))
        {
            self.show_moving(device, queue, encoder, moving, uniforms, colour, timer);
            return;
        }
        self.lattice = None;
        if frame.index > 0 {
            if !self.prepare_refinement(device, uniforms) {
                return;
            }
            let scratch = self.scratch.as_ref().expect("prepared");
            self.iterate(queue, encoder, scratch, uniforms, None, None);
        } else if !self.fit_anchor(device, frame) {
            let Anchor { planes, .. } = self.anchor.take().expect("made above");
            let target = &self.offscreen.as_ref().expect("made above").view.clone();
            self.draw_lagging(device, queue, encoder, &planes, target, (uniforms, colour), timer, true);
            self.anchor = Some(Anchor {
                planes,
                escapes: Some(uniforms.clone()),
                counted: colour.histogram,
            });
            return;
        } else if let Some(mode) = self.uncounted(frame)
            && let Some(anchor) = &mut self.anchor
        {
            if !self.histogram.keeps(device, queue, mode) {
                let encoder = device.create_command_encoder(&Default::default());
                self.histogram.count(device, queue, encoder, &anchor.planes, mode);
            }
            anchor.counted = Some(mode);
        }
        self.finish(device, queue, encoder, frame, timer);
    }

    /// Draws an iterated frame or subframe into the offscreen target.
    fn finish(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        frame: &Frame,
        timer: Option<&GpuTimer>,
    ) {
        self.ensure_offscreen(device, frame.size);
        if frame.index > 0 {
            self.average(queue, encoder, &frame.colour, frame.index);
        } else if let (Some(offscreen), Some(anchor)) = (&self.offscreen, &self.anchor) {
            let writes = timer.map(GpuTimer::writes);
            self.colour(queue, encoder, &anchor.planes, &offscreen.view, &frame.colour, writes);
        }
    }

    /// Returns RGBA bytes, or `None` if the GPU can't hold the reference orbit.
    pub fn render_to_image(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mandelbrot: &Mandelbrot,
    ) -> Option<Vec<u8>> {
        self.render_to_image_antialiased(device, queue, mandelbrot, 1)
    }

    /// Matches [`Mandelbrot::render_antialiased`] to the bit. Also `None` if
    /// the device can't bind the sums.
    pub fn render_to_image_antialiased(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mandelbrot: &Mandelbrot,
        samples: usize,
    ) -> Option<Vec<u8>> {
        let (width, height) = (mandelbrot.width as u32, mandelbrot.height as u32);
        if !self.sync(device, queue, mandelbrot) {
            return None;
        }
        let accumulation = match samples {
            0 | 1 => None,
            _ => Some(self.accumulation(device, width, height)?),
        };
        // Each subframe has its own histogram, as on the CPU.
        let colour = ColourParams::of(mandelbrot).with_histogram(HistogramMode::Live);
        let windows = self.histogram.set_aside(device);
        let uniforms = |index| Uniforms::of(mandelbrot, subframe_offset(index));
        let planes = self.planes(device, (width, height), uniforms(0).extra());
        let texture = texture(
            device,
            "image",
            (width, height),
            FRACTAL_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        );
        let view = texture.create_view(&Default::default());
        // One submission per subframe, because each one rewrites the uniforms.
        for index in 0..samples.max(1) {
            let mut encoder = device.create_command_encoder(&Default::default());
            let target = accumulation.as_ref().map_or(&view, |a| &a.subframe_view);
            self.draw(
                device,
                queue,
                &mut encoder,
                &planes,
                target,
                &uniforms(index),
                &colour,
                None,
            );
            if let Some(accumulation) = &accumulation {
                self.add_subframe(queue, &mut encoder, accumulation, &view, index + 1, None);
            }
            queue.submit(std::iter::once(encoder.finish()));
        }
        self.histogram.restore(queue, windows);
        Some(read_back(device, queue, &texture))
    }
}

/// Returns the texels row by row, without padding.
pub fn read_back(device: &wgpu::Device, queue: &wgpu::Queue, texture: &wgpu::Texture) -> Vec<u8> {
    let texel = texture.format().block_copy_size(None).expect("a colour format");
    let row = texture.width() * texel;
    let padded = wgpu::util::align_to(row, wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let staging = buffer(
        device,
        "readback",
        padded as u64 * texture.height() as u64,
        wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
    );
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded),
                rows_per_image: None,
            },
        },
        texture.size(),
    );
    queue.submit(std::iter::once(encoder.finish()));
    read_buffer(device, &staging, |bytes| {
        let rows: Vec<_> = bytes
            .chunks(padded as usize)
            .map(|line| &line[..row as usize])
            .collect();
        rows.concat()
    })
}

/// Waits for the GPU. `buffer` must be mappable.
pub fn read_buffer<T>(device: &wgpu::Device, buffer: &wgpu::Buffer, read: impl FnOnce(&[u8]) -> T) -> T {
    let slice = buffer.slice(..);
    slice.map_async(wgpu::MapMode::Read, |result| result.expect("a buffer to be read"));
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("the GPU finishes its work");
    let read = read(&slice.get_mapped_range().unwrap());
    buffer.unmap();
    read
}

pub struct FractalResources {
    pub renderer: MandelbrotRenderer,
    /// `None` if the CPU drew the frame on screen.
    frame: Option<Frame>,
    pub needs_render: bool,
    pub timer: Option<GpuTimer>,
    pieces: Option<Pieces>,
}

impl FractalResources {
    pub fn new(renderer: MandelbrotRenderer) -> Self {
        Self {
            renderer,
            frame: None,
            needs_render: false,
            timer: None,
            pieces: None,
        }
    }

    /// For web pages, which can't wait for the GPU: [`Self::draw`] draws a
    /// piece at a time, so keep calling it while [`Self::needs_render`] is set.
    /// `clock` returns milliseconds, from any origin.
    pub fn in_pieces(renderer: MandelbrotRenderer, clock: fn() -> f64) -> Self {
        Self {
            pieces: Some(Pieces::new(clock)),
            // A page hears when the GPU is done, and a browser may fail to make timers.
            ..Self::new(MandelbrotRenderer { pace: None, ..renderer })
        }
    }

    /// Whether a frame is half drawn.
    pub fn begun(&self) -> bool {
        self.pieces.as_ref().is_some_and(Pieces::begun)
    }

    /// Drops an unfinished frame. A subframe may only follow a finished one.
    pub fn put(&mut self, frame: Frame) {
        self.frame = Some(frame);
        self.needs_render = true;
        if let Some(pieces) = &mut self.pieces {
            pieces.restart();
        }
    }

    /// Shows a frame that the CPU drew, as RGBA rows.
    pub fn upload(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, size: (u32, u32), pixels: &[u8]) {
        self.renderer.ensure_offscreen(device, size);
        let texture = self.shown().expect("made above");
        queue.write_texture(
            texture.as_image_copy(),
            pixels,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(size.0 * 4),
                rows_per_image: None,
            },
            texture.size(),
        );
        (self.frame, self.needs_render) = (None, false);
    }

    /// Whether the frame on screen has the previous frame's histogram, and must
    /// be drawn again.
    pub fn lags(&self) -> bool {
        self.frame.is_some() && self.renderer.histogram.lags()
    }

    /// The previous frame stays on screen until the new one is done.
    pub fn draw(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder) {
        let (true, Some(frame)) = (self.needs_render, &self.frame) else {
            return;
        };
        self.needs_render = match &mut self.pieces {
            Some(pieces) => !pieces.advance(&mut self.renderer, (device, queue), frame),
            None => {
                self.renderer.show(device, queue, encoder, frame, self.timer.as_ref());
                false
            }
        };
    }

    pub fn paint(&self, pass: &mut wgpu::RenderPass) {
        if let Some(offscreen) = &self.renderer.offscreen {
            pass.set_pipeline(&self.renderer.blit_pipeline);
            pass.set_bind_group(0, &offscreen.bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
    }

    pub fn shown(&self) -> Option<&wgpu::Texture> {
        self.renderer.offscreen.as_ref().map(|offscreen| &offscreen.texture)
    }

    #[cfg(any(test, feature = "testing"))]
    pub fn drawn(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> Vec<u8> {
        let mut encoder = device.create_command_encoder(&Default::default());
        self.draw(device, queue, &mut encoder);
        queue.submit(std::iter::once(encoder.finish()));
        read_back(device, queue, self.shown().expect("a frame was drawn"))
    }
}

pub struct Frame {
    size: (u32, u32),
    place: Place,
    uniforms: Uniforms,
    colour: ColourParams,
    /// Zero for the plain frame, otherwise an anti-aliasing subframe.
    index: usize,
    moving: Option<Moving>,
}

impl Frame {
    pub fn of(mandelbrot: &Mandelbrot, colour: ColourParams, index: usize) -> Self {
        Self {
            size: (mandelbrot.width as u32, mandelbrot.height as u32),
            place: mandelbrot.place(),
            uniforms: Uniforms::of(mandelbrot, subframe_offset(index)),
            colour,
            index,
            moving: None,
        }
    }

    /// A frame of a view that zooms or pans steadily: much faster, but only close to the exact one,
    /// because it reuses the last frame's points.
    pub fn moving(mandelbrot: &Mandelbrot, colour: ColourParams) -> Self {
        Self {
            moving: Some(Moving::of(mandelbrot)),
            ..Self::of(mandelbrot, colour, 0)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{SMALL_BINDING, gpu, in_the_bulb, resources, run_kernel, seahorse, small_gpu, unbindable};
    use rsfractal_mandelbrot::mandelbrot::{Coloring, DENSITY_RANGE, EscapeFrame, MIN_ZOOM, PIXEL_CENTRE, Rendering};
    use rsfractal_mandelbrot::nucleus::nucleus;
    use rsfractal_mandelbrot::perturbation::complex_from_f64;
    use rsfractal_mandelbrot::shading::Shading;
    use rsfractal_mandelbrot::testing::{SEAHORSE, inside, minibrot, ready, tabled};

    fn deepest((re, im): (f64, f64), width: usize, height: usize) -> Mandelbrot {
        let mut m = Mandelbrot::default();
        m.max_iterations = 3000;
        m.rendering = Rendering::Smooth;
        m.rotation = 0.5;
        m.set_resolution(width, height);
        m.set_centre(complex_from_f64(re, im, 1060) + complex_from_f64(3e-301, 1e-301, 1060));
        m.set_zoom(1e-301);
        assert_eq!(m.zoom.x, MIN_ZOOM);
        m.update_perturbation_state();
        m
    }

    impl MandelbrotRenderer {
        fn iterated(
            &mut self,
            device: &wgpu::Device,
            queue: &wgpu::Queue,
            mandelbrot: &Mandelbrot,
        ) -> Option<(Planes, wgpu::CommandEncoder)> {
            let size = (mandelbrot.width as u32, mandelbrot.height as u32);
            if !self.sync(device, queue, mandelbrot) {
                return None;
            }
            let uniforms = Uniforms::of(mandelbrot, PIXEL_CENTRE);
            let planes = self.planes(device, size, uniforms.extra());
            let mut encoder = device.create_command_encoder(&Default::default());
            self.iterate(queue, &mut encoder, &planes, &uniforms, None, None);
            Some((planes, encoder))
        }

        fn bins(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, mandelbrot: &Mandelbrot) -> Option<Bins> {
            let (planes, encoder) = self.iterated(device, queue, mandelbrot)?;
            self.histogram
                .send(device, queue, encoder, &planes, (HistogramMode::Live, true), || ());
            let Counts::Sent(submission) = self.histogram.pending.take()?.counts else {
                return None;
            };
            Some(self.histogram.read(device, submission))
        }

        fn escape_frame(
            &mut self,
            device: &wgpu::Device,
            queue: &wgpu::Queue,
            mandelbrot: &Mandelbrot,
        ) -> Option<EscapeFrame> {
            let (planes, encoder) = self.iterated(device, queue, mandelbrot)?;
            queue.submit(std::iter::once(encoder.finish()));
            let extra = planes
                .extra
                .as_ref()
                .map(|extra| bytemuck::cast_slice(&read_back(device, queue, extra)).to_vec());
            Some(EscapeFrame {
                width: mandelbrot.width,
                height: mandelbrot.height,
                escape: bytemuck::cast_slice(&read_back(device, queue, &planes.escape)).to_vec(),
                extra,
            })
        }
    }

    fn both_shadings() -> Shading {
        Shading {
            distance: true,
            relief: true,
            ..Default::default()
        }
    }

    fn built(renderer: &MandelbrotRenderer) -> HashSet<Variant> {
        let built = renderer.pipelines.built.lock().unwrap();
        // Those for one density come from other threads.
        built.keys().copied().filter(|variant| variant.density == 0).collect()
    }

    fn perturbed(renderer: &MandelbrotRenderer, scaled: bool, shaded: bool, striped: bool) -> bool {
        built(renderer).iter().any(|variant| {
            reads_exponents(variant) == Some(scaled) && (variant.shaded, variant.striped) == (shaded, striped)
        })
    }

    fn reads_exponents(variant: &Variant) -> Option<bool> {
        match variant.path {
            Loop::Direct | Loop::Returning { .. } => None,
            Loop::Perturbed { scale, .. } => Some(matches!(scale, Scale::Moving { scaled: true } | Scale::Rows)),
        }
    }

    /// Share of pixels with a channel off by more than `threshold`.
    fn differing(a: &[u8], b: &[u8], threshold: u8) -> f64 {
        let n = a
            .chunks(4)
            .zip(b.chunks(4))
            .filter(|(p, q)| p.iter().zip(*q).any(|(x, y)| x.abs_diff(*y) > threshold));
        n.count() as f64 / (a.len() / 4) as f64
    }

    /// The pipelines that drawing with `variants` builds.
    fn with_strays<const N: usize>(variants: [Variant; N]) -> HashSet<Variant> {
        variants.into_iter().flat_map(Variant::passes).collect()
    }

    /// The variants that draw a view, and its inner ones.
    fn needed(uniforms: &Uniforms) -> HashSet<Variant> {
        let inner = uniforms.inner.iter().flat_map(|inner| needed(&inner.view));
        uniforms.variant.passes().chain(inner).collect()
    }

    /// Every deep state jumps here, even where it doesn't pay: beside minibrots with pixels that have to follow the
    /// reference, and ones that jump.wgsl and follow.wgsl both leave out.
    #[test]
    fn jumps_draw_alike_on_both() {
        let (device, queue) = gpu();
        let mut renderer = MandelbrotRenderer::new(&device, &queue, FRACTAL_FORMAT);
        let mut jumped = [0; 3];
        let wide = [2e-5, 1.4e-5, 7e-6, 3e-6, 3e-7, 4e-8, 5e-9, 6e-10, 7e-11, 8e-12];
        let wide = wide.map(|zoom| (format!("seahorse {zoom:e}"), seahorse(zoom, 640, 360, 3000)));
        let states = regression_states(80, 45)
            .into_iter()
            .map(|(name, m)| (name.to_string(), m));
        for (name, mut m) in states.chain(wide) {
            m.stripes.enabled = false;
            m.rendering = Rendering::Smooth;
            m.update_perturbation_state();
            let Some(orbit) = m.active_orbit().filter(|orbit| !orbit.watches_interior()) else {
                continue;
            };
            m.offer_reference(&Arc::new(orbit.without_bla()));
            for shading in [Shading::default(), both_shadings()] {
                for rotation in [0.0, 0.7] {
                    m.shading = shading;
                    m.rotation = rotation;
                    m.update_perturbation_state();
                    m.always_jump();
                    if let Loop::Perturbed {
                        scale: Scale::Jumping { shift },
                        ..
                    } = Variant::of(&m).path
                    {
                        let case = format!("{name}, shaded {}, turned by {rotation}", shading.active());
                        draws_alike(&mut renderer, &device, &queue, &m, &case);
                        jumped[shift as usize / 2] += 1;
                    }
                }
            }
        }
        assert!(jumped.iter().all(|cases| *cases >= 12), "{jumped:?}");
    }

    /// The shaders look for an escape every four steps, by when a point can be infinite or NaN.
    #[test]
    fn escapes_are_found_between_checks() {
        let (device, queue) = gpu();
        let mut renderer = MandelbrotRenderer::new(&device, &queue, FRACTAL_FORMAT);
        let mut alone = 0;
        for (zoom, deep) in [(0.5, false), (1e-20, true)] {
            for budget in [1, 2, 3, 5, 66, 1999] {
                for bailout in [4.0, 1e10, 1e18] {
                    for shaded in [false, true] {
                        let mut m = seahorse(zoom, 65, 49, budget);
                        m.bailout = bailout;
                        if shaded {
                            m.shading = both_shadings();
                        }
                        m.update_perturbation_state();
                        assert_eq!(m.perturbation_active(), deep);
                        let what = format!("zoom {zoom:e}, {budget} steps, bailout {bailout:e}, shaded {shaded}");
                        draws_alike(&mut renderer, &device, &queue, &m, &what);
                        alone += Variant::of(&m).for_strays().is_some() as usize;
                    }
                }
            }
        }
        assert!(alone > 0);
    }

    /// Beside a minibrot the correction gets too small for the fast shaders, if there is no table to draw it with.
    #[test]
    fn the_fast_shaders_strays_are_drawn_like_the_rest() {
        let (device, queue) = gpu();
        for scale in [Scale::Alone, Scale::Jumping { shift: 0 }] {
            for shaded in [false, true] {
                let mut m = ready("minibrot60", 64, 36);
                m.rendering = Rendering::Smooth;
                if shaded {
                    m.shading = both_shadings();
                }
                let orbit = m.active_orbit().unwrap().without_bla();
                m.offer_reference(&Arc::new(orbit));
                if scale != Scale::Alone {
                    m.update_perturbation_state();
                    m.leave_out_inner();
                }
                let interior = false;
                assert_eq!(Variant::of(&m).path, Loop::Perturbed { interior, scale });
                let mut renderer = MandelbrotRenderer::new(&device, &queue, FRACTAL_FORMAT);
                let (planes, encoder) = renderer.iterated(&device, &queue, &m).unwrap();
                queue.submit([encoder.finish()]);
                let staging = buffer(
                    &device,
                    "strays",
                    WORK_HEADER,
                    wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                );
                let mut encoder = device.create_command_encoder(&Default::default());
                encoder.copy_buffer_to_buffer(&planes.work, 0, &staging, 0, WORK_HEADER);
                queue.submit([encoder.finish()]);
                let header: [u32; 4] = read_buffer(&device, &staging, bytemuck::pod_read_unaligned);
                assert!(header[2] > 0, "no strays");
                draws_alike(&mut renderer, &device, &queue, &m, "strays");
            }
        }
    }

    #[test]
    fn the_gpu_draws_what_the_cpu_draws() {
        let (device, queue) = gpu();
        let mut shallow = seahorse(0.01, 96, 64, 500);
        shallow.coloring = Coloring::Palette;
        shallow.exponent = 0.7;
        let mut turned = seahorse(1e-3, 96, 64, 2000);
        turned.rotation = 0.5;
        let deep = seahorse(1e-20, 96, 64, 3000);
        let mut deep_turned = seahorse(1e-12, 96, 64, 5000);
        deep_turned.rotation = -1.0;
        deep_turned.exponent = 1.3;
        deep_turned.update_perturbation_state();
        let untabled = seahorse(1e-6, 96, 64, 3000);
        assert!(!shallow.perturbation_active() && !turned.perturbation_active());
        assert!(deep.perturbation_active() && deep_turned.perturbation_active());
        assert_eq!(untabled.active_orbit().map(|orbit| orbit.bla.levels()), Some(0));
        assert!(deep.perturbation_basis().starts.is_some());
        for m in [shallow, turned, deep, deep_turned, untabled] {
            let mut renderer = MandelbrotRenderer::new(&device, &queue, FRACTAL_FORMAT);
            draws_alike(&mut renderer, &device, &queue, &m, &format!("zoom {:e}", m.zoom.x));
            assert_eq!(built(&renderer), needed(&Uniforms::of(&m, PIXEL_CENTRE)));
            // LA rows always use scaled runs.
            let plain = m.active_orbit().is_some_and(|orbit| !orbit.bla.scaled()) && m.linear_table().is_none();
            assert_eq!(perturbed(&renderer, false, false, false), plain, "zoom {:e}", m.zoom.x);
        }
    }

    #[test]
    fn every_quality_and_colouring_draws_alike_on_both() {
        let (device, queue) = gpu();
        let shallow = seahorse(0.01, 96, 64, 500);
        let deep = seahorse(1e-20, 96, 64, 3000);
        let mut renderer = MandelbrotRenderer::new(&device, &queue, FRACTAL_FORMAT);
        let (sparse, dense) = (*DENSITY_RANGE.start(), *DENSITY_RANGE.end());
        for base in [shallow, deep] {
            for (coloring, palette, mapping, (exponent, density, phase), rendering) in [
                (Coloring::LCH, 0, Mapping::Budget, (0.5, 1.0, 0.0), Rendering::Fast),
                (Coloring::LCH, 0, Mapping::Budget, (1.0, 1.0, 0.0), Rendering::Smooth),
                (Coloring::LCH, 0, Mapping::Budget, (2.5, 1.0, 0.0), Rendering::Fast),
                (
                    Coloring::Palette,
                    0,
                    Mapping::Budget,
                    (1.0, 1.0, 0.0),
                    Rendering::Smooth,
                ),
                (Coloring::Palette, 1, Mapping::Budget, (0.7, 1.0, 0.0), Rendering::Fast),
                (
                    Coloring::Palette,
                    2,
                    Mapping::Budget,
                    (2.0, 1.0, 0.0),
                    Rendering::Smooth,
                ),
                (
                    Coloring::LCH,
                    0,
                    Mapping::Cyclic,
                    (1.0, 1.0 / 24.0, 0.0),
                    Rendering::Smooth,
                ),
                (Coloring::LCH, 0, Mapping::Cyclic, (1.0, 0.5, 0.7), Rendering::Fast),
                (Coloring::LCH, 0, Mapping::Cyclic, (1.0, sparse, 0.5), Rendering::Smooth),
                (
                    Coloring::Palette,
                    1,
                    Mapping::Cyclic,
                    (1.0, 2.0, 0.3),
                    Rendering::Smooth,
                ),
                (
                    Coloring::Palette,
                    2,
                    Mapping::Cyclic,
                    (1.0, dense, 0.999),
                    Rendering::Fast,
                ),
            ] {
                let mut m = base.clone();
                m.coloring = coloring;
                m.selected_palette = palette;
                m.mapping = mapping;
                m.exponent = exponent;
                m.density = density;
                m.phase = phase;
                m.rendering = rendering;
                let case = format!("{coloring} {palette}, {mapping} {exponent} {density} {phase}, {rendering}");
                draws_alike(&mut renderer, &device, &queue, &m, &case);
            }
            for (coloring, palette, mapping, (period, phase), reverse, rendering) in [
                (
                    Coloring::Palette,
                    3,
                    Mapping::Cyclic,
                    (64, 0.3),
                    false,
                    Rendering::Smooth,
                ),
                (
                    Coloring::Palette,
                    3,
                    Mapping::Linear,
                    (1, 0.0),
                    false,
                    Rendering::Smooth,
                ),
                (Coloring::Palette, 9, Mapping::Linear, (7, 0.9), true, Rendering::Fast),
                (
                    Coloring::Palette,
                    13,
                    Mapping::Linear,
                    (1000, 0.5),
                    false,
                    Rendering::Smooth,
                ),
                (
                    Coloring::Palette,
                    4,
                    Mapping::Linear,
                    (64, 0.25),
                    true,
                    Rendering::Smooth,
                ),
                (
                    Coloring::Palette,
                    14,
                    Mapping::Budget,
                    (64, 0.0),
                    true,
                    Rendering::Smooth,
                ),
                (Coloring::Palette, 11, Mapping::Cyclic, (64, 0.7), true, Rendering::Fast),
                (Coloring::LCH, 0, Mapping::Linear, (33, 0.1), true, Rendering::Smooth),
            ] {
                let mut m = base.clone();
                (m.coloring, m.selected_palette, m.mapping) = (coloring, palette, mapping);
                (m.period, m.phase, m.reverse, m.rendering) = (period, phase, reverse, rendering);
                m.density = 0.7;
                let case = format!("{coloring} {palette}, {mapping} {period} {phase}, reversed {reverse}, {rendering}");
                draws_alike(&mut renderer, &device, &queue, &m, &case);
            }
        }
    }

    /// The views in `tools/states`.
    fn regression_states(width: usize, height: usize) -> Vec<(&'static str, Mandelbrot)> {
        [
            "deep_interior",
            "deep10",
            "deep100_i_rot",
            "deep100_relief",
            "deep20_i",
            "deep20_i_rot",
            "deep45_i",
            "deep45_stripes_relief",
            "floor_i_rot",
            "floor_tip",
            "mid_fast_rot",
            "mid_smooth_rot",
            "mid_stripes",
            "minibrot298",
            "minibrot6",
            "minibrot6_edge",
            "minibrot13_edge",
            "minibrot60",
            "shallow_fast_lch",
            "shallow_smooth_palette",
        ]
        .into_iter()
        .map(|name| (name, ready(name, width, height)))
        .collect()
    }

    #[test]
    fn stripes_draw_alike_on_both_on_every_state() {
        use rsfractal_mandelbrot::palette;
        use rsfractal_mandelbrot::stripes::Stripes;
        let (device, queue) = gpu();
        let states = regression_states(48, 27);
        let cyclic = palette::all().iter().position(|p| p.cyclic).unwrap();
        let settings = [
            (5, 1.0, 16.0),
            (1, 0.5, 1.0),
            (32, 1.0, 4096.0),
            (3, 0.0, 3.0),
            (8, 0.8, 64.0),
        ];
        let mut renderer = MandelbrotRenderer::new(&device, &queue, FRACTAL_FORMAT);
        let mut scaled_and_plain = [false; 2];
        for (view, (name, base)) in states.iter().enumerate() {
            draws_alike(&mut renderer, &device, &queue, base, &format!("{name}, no stripes"));
            for case in [view % settings.len(), (view + 2) % settings.len()] {
                let (density, blend, memory) = settings[case];
                let mut m = base.clone();
                m.stripes = Stripes {
                    enabled: true,
                    density,
                    blend,
                    memory,
                };
                if case % 2 == 1 {
                    m.coloring = Coloring::Palette;
                    m.selected_palette = cyclic;
                    m.mapping = Mapping::Cyclic;
                }
                if case == 4 || view % 3 == 0 {
                    m.shading = both_shadings();
                }
                m.update_perturbation_state();
                if let Some(orbit) = m.active_orbit() {
                    scaled_and_plain[orbit.bla.scaled() as usize] = true;
                }
                let case = format!(
                    "{name}, stripes {density} {blend} {memory}, shaded {}",
                    m.shading.active()
                );
                m.rendering = Rendering::Smooth;
                let cpu = draws_alike(&mut renderer, &device, &queue, &m, &case);
                let plain = {
                    let mut plain = m.clone();
                    plain.stripes.enabled = false;
                    // Striped frames don't use LA rows.
                    plain.linear_approximation = false;
                    plain.image(1)
                };
                let escaped = plain.chunks(4).filter(|p| *p != [0, 0, 0, 0xFF]).count();
                if blend == 0.0 {
                    // The plain frame starts from the series, which rounds
                    // differently.
                    assert!(differing(&cpu, &plain, 16) <= 0.1, "{case}: nothing blended in");
                } else if escaped * 2 > plain.len() / 4 {
                    assert!(differing(&cpu, &plain, 0) > 0.2, "{case}: no stripes to see");
                }
                if !m.shading.active() {
                    m.rendering = Rendering::Fast;
                    draws_alike(&mut renderer, &device, &queue, &m, &format!("{case}, Fast"));
                }
            }
        }
        assert_eq!(scaled_and_plain, [true, true]);
        for (scaled, shaded) in [(false, false), (false, true), (true, false), (true, true)] {
            assert!(perturbed(&renderer, scaled, shaded, true));
        }
    }

    /// [`Scale::Fixed`] must match the CPU, whose scale always moves.
    #[test]
    fn one_scale_draws_what_a_moving_one_does() {
        let (device, queue) = gpu();
        let mut paths = HashSet::new();
        let mut renderer = None;
        let mut views: Vec<_> = [3e-7, 1e-8, 1e-10, 1e-13, 1e-16, 1e-20, 1e-24, 1e-27, 7e-28, 1e-29]
            .into_iter()
            .map(|zoom| (format!("{zoom:e}"), seahorse(zoom, 96, 64, 4000)))
            .collect();
        views.extend(
            regression_states(96, 54)
                .into_iter()
                .filter(|(name, m)| m.perturbation_active() && (name.starts_with("deep1") || name.starts_with("deep_")))
                .map(|(name, m)| (name.to_string(), m)),
        );
        // One that would jump if it could choose.
        let mut runs = seahorse(1e-16, 96, 64, 4000);
        let orbit = runs.active_orbit().unwrap().with_bla(runs.max_delta((0.0, 0.0)));
        runs.offer_reference(&Arc::new(orbit));
        views.push(("with its table".to_string(), runs));
        // The period-31 minibrot near c = i, whose reference settles.
        let mut minibrot = Mandelbrot::load_state(
            r#"{"width":96,"height":54,"position":{"x":3.1644801189347354e-11,"y":1.000000000137703},
            "zoom":{"x":8e-21,"y":4.5e-21},"rotation":0.0,"rendering":"Smooth","bailout":65536.0,
            "max_iterations":40000,"coloring":"LCH","exponent":1.0,
            "selected_palette":0,"high_precision_position":"0.0000000000000000000000000000000000100010110010110011100000111100110011011010010110111101101000010000010000000100110100001001110101+1.0000000000000000000000000000000010010111011001111111010001110000111111010010111111001001001011111010000111111011110111001111000110i"}"#,
        )
        .unwrap();
        minibrot.update_perturbation_state();
        for zoom in [2.4e-22, 5e-22, 8e-22, 8e-21] {
            for rows in [true, false] {
                let mut m = minibrot.clone();
                m.set_zoom(zoom);
                m.update_perturbation_state();
                m.keep_table();
                m.linear_approximation = rows;
                views.push((format!("a minibrot by i at {zoom:e}, rows {rows}"), m));
            }
        }
        // The period-81 minibrot, also zoomed out, where pixels are watched for
        // settling.
        let beside = ready("minibrot60", 96, 54);
        let mut whole = beside.clone();
        whole.set_zoom(128.0 * beside.zoom.x);
        whole.max_iterations = 20000;
        whole.set_centre(nucleus(&whole.centre(), 81).unwrap().c);
        whole.update_perturbation_state();
        assert!(whole.active_orbit().unwrap().watches_interior());
        views.push(("minibrot60".to_string(), beside));
        views.push(("minibrot60, tabled".to_string(), tabled("minibrot60", 96, 54)));
        views.push(("minibrot60, whole".to_string(), whole));
        for (name, base) in &views {
            for (shaded, striped) in [(false, false), (true, false), (false, true), (true, true)] {
                let mut m = base.clone();
                m.rendering = Rendering::Smooth;
                m.stripes.enabled = striped;
                m.shading = if shaded { both_shadings() } else { Shading::default() };
                if let Loop::Perturbed { interior, scale } = Variant::of(&m).path {
                    paths.insert((interior, scale));
                }
                let renderer = renderer.get_or_insert_with(|| MandelbrotRenderer::new(&device, &queue, FRACTAL_FORMAT));
                let case = format!("{name}, shaded {shaded}, striped {striped}");
                draws_alike(renderer, &device, &queue, &m, &case);
            }
        }
        for path in [
            (false, Scale::Fixed { tabled: false }),
            (false, Scale::Fixed { tabled: true }),
            (true, Scale::Fixed { tabled: true }),
            (false, Scale::Rows),
            (true, Scale::Rows),
        ] {
            assert!(paths.contains(&path), "{path:?} of {paths:?}");
        }
        assert!(paths.iter().any(|(_, scale)| matches!(scale, Scale::Moving { .. })));
    }

    /// Zooms `m` in for some frames and returns the last, drawn moving, and the exact image.
    fn flown(m: &mut Mandelbrot, frames: usize) -> (Vec<u8>, Vec<u8>) {
        let (device, queue) = gpu();
        let mut resources = resources(&device, &queue);
        let mut shown = Vec::new();
        for _ in 0..frames {
            m.zoom_toward_offset((0.2 * m.zoom.x, -0.1 * m.zoom.y), 0.96);
            m.update_perturbation_state();
            assert!(resources.renderer.sync(&device, &queue, m));
            resources.put(Frame::moving(m, ColourParams::of(m)));
            shown = resources.drawn(&device, &queue);
        }
        let exact = resources.renderer.render_to_image(&device, &queue, m).unwrap();
        (shown, exact)
    }

    /// The share of pixels that differ by more than 16 levels from every exact pixel next to them.
    fn misplaced(shown: &[u8], exact: &[u8], width: usize) -> f64 {
        let (shown, exact) = (shown.as_chunks::<4>().0, exact.as_chunks::<4>().0);
        let near = |p: &[u8; 4], q: &[u8; 4]| p.iter().zip(q).all(|(a, b)| a.abs_diff(*b) <= 16);
        let height = shown.len() / width;
        let wrong = (0..shown.len()).filter(|&i| {
            let (x, y) = (i % width, i / width);
            let rows = y.saturating_sub(2)..(y + 3).min(height);
            !rows.into_iter().any(|row| {
                (x.saturating_sub(2)..(x + 3).min(width)).any(|column| near(&shown[i], &exact[row * width + column]))
            })
        });
        wrong.count() as f64 / shown.len() as f64
    }

    #[test]
    fn a_moving_view_looks_like_the_exact_one() {
        let mut views: Vec<_> = [(0.05, 500), (1e-6, 2000), (1e-20, 3000)]
            .map(|(zoom, budget)| (format!("zoom {zoom:e}"), seahorse(zoom, 160, 120, budget)))
            .into();
        // Through their inner views.
        views.extend(["minibrot6", "minibrot13_edge", "minibrot60"].map(|name| {
            let mut m = ready(name, 160, 120);
            m.rendering = Rendering::Smooth;
            assert!(m.inner().is_some());
            (name.to_string(), m)
        }));
        for (name, view) in views {
            for look in 0..3 {
                if look == 1 && view.inner().is_some() {
                    // Stripes don't use it.
                    continue;
                }
                let mut m = view.clone();
                m.stripes.enabled = look == 1;
                if look == 2 {
                    m.shading = both_shadings();
                }
                let (shown, exact) = flown(&mut m, 40);
                let wrong = misplaced(&shown, &exact, m.width);
                // An exact frame sampled off the pixels' centres is as good as it can get.
                let mut moved = vec![0; exact.len()];
                m.render_cancellable(&mut moved, (0.4, -0.4), None).unwrap();
                let best = misplaced(&moved, &exact, m.width);
                assert!(wrong <= best + 0.01, "{name}, look {look}: {wrong} against {best}");
            }
        }
    }

    /// Points that reached the old budget must not stay black.
    #[test]
    fn a_raised_budget_reaches_the_points_kept() {
        let mut m = seahorse(1e-3, 96, 72, 200);
        let (device, queue) = gpu();
        let mut resources = resources(&device, &queue);
        let mut black = Vec::new();
        for frame in 0..80 {
            if frame == 40 {
                m.max_iterations = 2000;
            }
            m.zoom_toward_offset((0.0, 0.0), 0.999);
            assert!(resources.renderer.sync(&device, &queue, &m));
            resources.put(Frame::moving(&m, ColourParams::of(&m)));
            let shown = resources.drawn(&device, &queue);
            black.push(shown.as_chunks::<4>().0.iter().filter(|p| p[..3] == [0; 3]).count());
        }
        let exact = m.image(1);
        let exact = exact.as_chunks::<4>().0.iter().filter(|p| p[..3] == [0; 3]).count();
        assert!(black[39] > 2 * exact + 100, "{} before, {exact} exactly", black[39]);
        assert!(black[79] < exact + 100, "{} after, {exact} exactly", black[79]);
    }

    #[test]
    fn an_exact_frame_after_a_moving_one_reuses_nothing() {
        let (device, queue) = gpu();
        let mut resources = resources(&device, &queue);
        let mut m = seahorse(0.01, 64, 48, 500);
        for _ in 0..3 {
            m.zoom_toward_offset((0.0, 0.0), 0.96);
            assert!(resources.renderer.sync(&device, &queue, &m));
            resources.put(Frame::moving(&m, ColourParams::of(&m)));
            resources.drawn(&device, &queue);
            assert!(resources.renderer.moving_quality().is_some());
        }
        resources.put(frame(&m, 0));
        assert!(resources.drawn(&device, &queue) == m.image(1));
        assert!(resources.renderer.moving_quality().is_none());
    }

    #[test]
    fn precompiled_pipelines_fill_in_and_draw_alike() {
        let (device, queue) = gpu();
        let states = regression_states(48, 27);
        let (_, relief) = states.iter().find(|(name, _)| *name == "deep100_relief").unwrap();
        let mut renderer = MandelbrotRenderer::new(&device, &queue, FRACTAL_FORMAT);
        draws_alike(&mut renderer, &device, &queue, relief, "deep100_relief, built here");
        assert_eq!(built(&renderer), with_strays([Variant::of(relief)]));
        let pipelines = &renderer.pipelines;
        assert!(pipelines.average.get().is_none() && pipelines.count.get().is_none());
        let own = renderer.pipelines.get(Variant::of(relief));
        let precompiling = renderer.precompile();
        draws_alike(&mut renderer, &device, &queue, relief, "deep100_relief, meanwhile");
        precompiling.join().unwrap();
        assert!(renderer.pipelines.get(Variant::of(relief)) == own);
        let every: HashSet<_> = Variant::all().collect();
        assert_eq!(every.len(), 225);
        assert_eq!(built(&renderer), every);
        let pipelines = &renderer.pipelines;
        assert!(pipelines.average.get().is_some() && pipelines.count.get().is_some());
        let mut drawn = HashSet::new();
        for (name, base) in &states {
            for (stripes, shaded) in [(false, true), (true, false), (true, true)] {
                let mut m = base.clone();
                m.rendering = Rendering::Smooth;
                m.stripes.enabled |= stripes;
                if shaded {
                    m.shading = both_shadings();
                }
                m.update_perturbation_state();
                drawn.insert(Variant::of(&m));
                let case = format!("{name}, stripes {stripes}, shaded {shaded}");
                draws_alike(&mut renderer, &device, &queue, &m, &case);
            }
        }
        for scaled in [false, true] {
            assert!(drawn.iter().any(|v| reads_exponents(v) == Some(scaled)));
        }
        assert_eq!(built(&renderer), every, "none was built besides");
    }

    /// From far outside the minibrot to deep inside, through the inner view.
    #[test]
    fn minibrots_draw_alike_on_both() {
        let (device, queue) = gpu();
        let mut renderer = MandelbrotRenderer::new(&device, &queue, FRACTAL_FORMAT);
        let mut nested = 0;
        for name in ["minibrot60", "minibrot298"] {
            for (scale, rotation) in [(64.0, 0.0), (8.0, 0.7), (1.0, 0.0), (0.125, 0.3), (0.016, 0.0)] {
                let mut m = ready(name, 96, 54);
                m.rendering = Rendering::Smooth;
                m.rotation = rotation;
                m.set_zoom(scale * m.zoom.x);
                m.update_perturbation_state();
                for shading in [Shading::default(), both_shadings()] {
                    m.shading = shading;
                    nested += Variant::of(&m).nesting.outside as usize;
                    let case = format!("{name} times {scale}, shaded {}", shading.active());
                    draws_alike(&mut renderer, &device, &queue, &m, &case);
                }
            }
        }
        assert!(nested >= 12, "{nested}");
    }

    /// Larger ones are bent, and need a [`Map`].
    #[test]
    fn minibrots_of_all_sizes_draw_alike_on_both() {
        let (device, queue) = gpu();
        let mut renderer = MandelbrotRenderer::new(&device, &queue, FRACTAL_FORMAT);
        let (mut maps, mut views) = (HashSet::new(), Vec::new());
        for (near, radius, width, periods) in [
            (SEAHORSE, 1e-4, 4e-7, 300),
            (SEAHORSE, 1e-6, 1e-6, 100),
            (SEAHORSE, 1e-8, 2.3e-8, 20),
            (SEAHORSE, 1e-11, 1.9e-15, 100),
            ((-0.101096363845, 0.956286510809), 1e-6, 2.2e-12, 300),
            ((-1.7490812690237, 0.0), 1e-10, 4.9e-18, 300),
        ] {
            let m = minibrot(near.into(), radius, width, periods, (96, 54));
            views.push((format!("the minibrot by {near:?} at {width}"), m));
        }
        // Too small for f32 without a reference.
        views.extend(["minibrot6_edge", "minibrot13_edge"].map(|name| (name.to_string(), ready(name, 96, 54))));
        for (name, mut m) in views {
            m.rendering = Rendering::Smooth;
            for shading in [Shading::default(), both_shadings()] {
                m.shading = shading;
                let uniforms = Uniforms::of(&m, PIXEL_CENTRE);
                let inner = &uniforms.inner.as_ref().expect("an inner view").view;
                maps.extend(inner.map.as_ref().map(|map| (map.degree, map.follows())));
                let case = format!("{name}, shaded {}", shading.active());
                draws_alike(&mut renderer, &device, &queue, &m, &case);
            }
        }
        assert!(maps.len() > 3, "{maps:?}");
    }

    /// Where the inner view jumps too.
    #[test]
    fn views_deep_inside_minibrots_draw_alike_on_both() {
        let (device, queue) = gpu();
        let mut renderer = MandelbrotRenderer::new(&device, &queue, FRACTAL_FORMAT);
        let mut jumped = 0;
        for (centre, width, budget) in [
            (SEAHORSE, 1e-3, 2000),
            (SEAHORSE, 1e-8, 5000),
            (SEAHORSE, 1e-13, 20000),
            ((0.0, 1.0), 1e-6, 3000),
        ] {
            let mut m = inside("minibrot60", centre.into(), width, budget, (96, 54));
            m.rendering = Rendering::Smooth;
            m.always_jump();
            for shading in [Shading::default(), both_shadings()] {
                m.shading = shading;
                let uniforms = Uniforms::of(&m, PIXEL_CENTRE);
                let inner = uniforms.inner.as_ref();
                jumped += inner.is_some_and(|inner| inner.view.jumps.is_some()) as usize;
                let case = format!("{centre:?} at {width}, shaded {}", shading.active());
                draws_alike(&mut renderer, &device, &queue, &m, &case);
            }
        }
        assert!(jumped >= 2, "{jumped}");
    }

    #[test]
    fn pipelines_for_one_density_draw_alike() {
        let (device, queue) = gpu();
        let mut renderer = MandelbrotRenderer::new(&device, &queue, FRACTAL_FORMAT);
        let states = regression_states(48, 27);
        // Every state with a few densities, and every density with a state.
        let densities = |state: usize| [1, 2, 5, 8 + state as u32, 32 - state as u32 % 8];
        let cases = states.iter().enumerate();
        for ((name, base), density) in cases.flat_map(|(i, state)| densities(i).map(|density| (state, density))) {
            let mut m = base.clone();
            m.rendering = Rendering::Smooth;
            (m.stripes.enabled, m.stripes.density) = (true, density);
            m.update_perturbation_state();
            let own = Variant {
                density: density as u8,
                ..Variant::of(&m)
            };
            renderer.pipelines.get(own);
            draws_alike(
                &mut renderer,
                &device,
                &queue,
                &m,
                &format!("{name}, density {density}"),
            );
        }
    }

    /// Random inputs reach values that a small frame may not.
    #[test]
    fn the_stripe_arithmetic_is_the_cpus_on_the_gpu() {
        use rsfractal_mandelbrot::float::{fma, log2};
        use rsfractal_mandelbrot::stripes::{STRIPE_DENSITY_RANGE, StripeSetup, blend, stripe_average, stripe_term};
        let (device, queue) = gpu();
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut inputs: Vec<[f32; 4]> = Vec::new();
        const ITEMS: usize = 1 << 16;
        for item in 0..ITEMS {
            let length = (next() * 80.0 - 40.0).exp();
            let angle = next() * std::f64::consts::TAU;
            let (mut re, mut im) = ((length * angle.cos()) as f32, (length * angle.sin()) as f32);
            match item % 16 {
                0 => im = 0.0,
                1 => re = -0.0,
                2 => (re, im) = (0.0, 0.0),
                // Squares near `TERM_FLOOR`, and subnormal ones.
                3 => (re, im) = ((next() * 6.0 - 56.0).exp2() as f32, (next() * 5.0 - 67.0).exp2() as f32),
                _ => {}
            }
            let density = *STRIPE_DENSITY_RANGE.start() + item as u32 % *STRIPE_DENSITY_RANGE.end();
            let alpha = (1.0 / (1.0 + next() * 4095.0)) as f32;
            let weight = next() as f32 + 1e-3;
            let before = if item % 7 == 0 { 0.0 } else { weight * next() as f32 };
            let sums = [weight * next() as f32, weight, before * next() as f32, before];
            let bailout = (next() * 50.0 + 2.0).exp2() as f32;
            let norm = (bailout as f64).powf(1.0 + next() * 1.2) as f32;
            let (t, share) = (next() as f32, if item % 5 == 0 { 1.0 } else { next() as f32 });
            let offset = 1.0 + log2(0.5 * log2(bailout));
            inputs.extend([[re, im, density as f32, alpha], sums, [norm, t, share, offset]]);
        }
        let kernel = r#"
@group(0) @binding(0) var<storage, read> inputs: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> outputs: array<vec4f>;

@compute @workgroup_size(WORKGROUP)
fn twins(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x;
    if 3u * i >= arrayLength(&inputs) {
        return;
    }
    let a = inputs[3u * i];
    let b = inputs[3u * i + 1u];
    let c = inputs[3u * i + 2u];
    let stripes = Stripes(u32(a.z), a.w, 1.0 - a.w, c.w);
    let sums = StripeSum(b.x, b.y, b.z, b.w);
    let added = stripe_add(stripes, stripes.density, b.xy, a.xy);
    // The loops' average, as the colour pass blends it in.
    let average = stripe_average(stripes, sums, c.x);
    outputs[i] = vec4f(
        stripe_term(a.xy, u32(a.z)),
        added.sum,
        stripe_blend(c.z, average, c.y, false),
        stripe_blend(c.z, average, c.y, true),
    );
}
"#;
        // Moves the bindings out of the kernel's group.
        let colour = include_str!("colour.wgsl").replace("@group(0)", "@group(1)");
        let source = [&SHARED, include_str!("common.wgsl"), &colour, kernel].concat();
        let module = fractal_module(
            &device,
            wgpu::ShaderModuleDescriptor {
                label: None,
                source: wgpu::ShaderSource::Wgsl(source.into()),
            },
        );
        let gpu = run_kernel(&device, &queue, &module, "twins", &inputs, ITEMS);

        let mut wrong = [0usize; 4];
        let mut examples = Vec::new();
        for (item, got) in gpu.iter().enumerate() {
            let [a, sums, c] = [inputs[3 * item], inputs[3 * item + 1], inputs[3 * item + 2]];
            let setup = StripeSetup {
                density: a[2] as u32,
                alpha: a[3],
                beta: 1.0 - a[3],
                offset: c[3],
                steps: 0,
            };
            let term = stripe_term(a[0], a[1], setup.density);
            let average = stripe_average(&setup, sums, c[0]);
            let want = [
                term,
                fma(setup.beta, sums[0], setup.alpha * term),
                blend(c[2], average, c[1], false),
                blend(c[2], average, c[1], true),
            ];
            for (count, (got, want)) in wrong.iter_mut().zip(got.iter().zip(want)) {
                *count += (got.to_bits() != want.to_bits()) as usize;
            }
            if got.iter().zip(want).any(|(got, want)| got.to_bits() != want.to_bits()) && examples.len() < 4 {
                examples.push((a, sums, c, *got, want));
            }
        }
        assert_eq!(wrong, [0; 4], "of {ITEMS}: term, sum, position, wrapped: {examples:?}");
    }

    /// Returns the CPU's image. Fast may differ where it filled a capped
    /// region.
    fn draws_alike(
        renderer: &mut MandelbrotRenderer,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        m: &Mandelbrot,
        case: &str,
    ) -> Vec<u8> {
        let (cpu, gpu) = (m.image(1), renderer.render_to_image(device, queue, m).unwrap());
        let differing: Vec<_> = cpu.chunks(4).zip(gpu.chunks(4)).filter(|(p, q)| p != q).collect();
        match m.rendering {
            Rendering::Smooth => assert!(differing.is_empty(), "{case}: {} pixels differ", differing.len()),
            Rendering::Fast => {
                assert!(differing.iter().all(|(p, _)| *p == [0, 0, 0, 0xFF]), "{case}");
                assert!(differing.len() * 1000 < cpu.len() / 4, "{case}: {}", differing.len());
            }
        }
        cpu
    }

    #[test]
    fn shading_draws_alike_on_both() {
        let (device, queue) = gpu();
        let mut turned = seahorse(1e-3, 64, 40, 2000);
        turned.rotation = 0.5;
        let views = [
            seahorse(0.01, 64, 40, 500),
            turned,
            seahorse(1e-6, 64, 40, 3000),
            seahorse(1e-20, 64, 40, 3000),
            deepest((0.0, 1.0), 64, 40),
            ready("minibrot60", 64, 36),
            tabled("minibrot60", 64, 36),
            ready("minibrot298", 64, 36),
            ready("deep_interior", 64, 36),
            ready("deep10", 64, 36),
        ];
        assert!(views[8].active_orbit().unwrap().watches_interior());
        assert_eq!(views[2].active_orbit().map(|orbit| orbit.bla.levels()), Some(0));
        let shadings = [
            Shading {
                distance: true,
                ..Default::default()
            },
            Shading {
                relief: true,
                ..Default::default()
            },
            Shading {
                distance: true,
                relief: true,
                light_angle: 200.0,
                light_height: 0.3,
                relief_strength: 1.0,
                specular: 2.0,
            },
        ];
        let mut renderer = MandelbrotRenderer::new(&device, &queue, FRACTAL_FORMAT);
        for base in views {
            for (i, shading) in shadings.into_iter().enumerate() {
                let renderings: &[Rendering] = if i == 2 {
                    &[Rendering::Smooth, Rendering::Fast]
                } else {
                    &[Rendering::Smooth]
                };
                for &rendering in renderings {
                    let mut m = base.clone();
                    m.shading = shading;
                    m.rendering = rendering;
                    let case = format!("zoom {:e}, {shading:?}, {rendering}", m.zoom.x);
                    let cpu = draws_alike(&mut renderer, &device, &queue, &m, &case);
                    // The distance only darkens pixels near the boundary.
                    if shading.relief && rendering == Rendering::Smooth {
                        let mut plain = m.clone();
                        plain.shading = Shading::default();
                        let unshaded = plain.image(1);
                        let escaped = unshaded.chunks(4).filter(|p| *p != [0, 0, 0, 0xFF]).count();
                        let changed = cpu.chunks(4).zip(unshaded.chunks(4)).filter(|(p, q)| p != q).count();
                        assert!(
                            escaped == 0 || changed * 2 > escaped,
                            "{case}: {changed} of {escaped} shaded"
                        );
                    }
                }
            }
        }
        assert!(perturbed(&renderer, true, true, false) && perturbed(&renderer, false, true, false));
    }

    /// Here the deltas underflow f32 once a period.
    #[test]
    fn the_gpu_draws_beside_a_deep_minibrot() {
        let (device, queue) = gpu();
        for name in ["minibrot60", "minibrot298"] {
            let m = tabled(name, 48, 27);
            assert!(m.active_orbit().unwrap().never_escapes());
            let mut renderer = MandelbrotRenderer::new(&device, &queue, FRACTAL_FORMAT);
            let drawn = draws_alike(&mut renderer, &device, &queue, &m, name);
            assert!(m.active_orbit().unwrap().bla.scaled());
            assert!(perturbed(&renderer, true, false, false) && !perturbed(&renderer, false, false, false));
            let coloured = (0..27)
                .flat_map(|y| (0..16).map(move |x| (y * 48 + x) * 4))
                .filter(|&i| drawn[i..i + 3] != [0, 0, 0])
                .count();
            assert!(coloured > 16 * 27 * 9 / 10, "{coloured} coloured");
        }
    }

    #[test]
    fn the_gpu_watches_for_settling_as_the_cpu_does() {
        let (device, queue) = gpu();
        let m = ready("deep_interior", 48, 27);
        assert!(m.active_orbit().unwrap().watches_interior());
        let mut renderer = MandelbrotRenderer::new(&device, &queue, FRACTAL_FORMAT);
        let drawn = draws_alike(&mut renderer, &device, &queue, &m, "deep_interior");
        assert!(
            drawn.chunks(4).all(|p| p == [0, 0, 0, 0xFF]),
            "the nucleus's view is all inside"
        );
    }

    #[test]
    fn an_escape_on_the_last_iteration_is_the_cap_on_both() {
        let (device, queue) = gpu();
        let mut m = seahorse(1e-20, 48, 32, 3000);
        let escaping = m
            .escape_data()
            .into_iter()
            .map(|(_, n)| n)
            .filter(|&n| n < 3000)
            .max()
            .unwrap();
        m.max_iterations = escaping;
        m.update_perturbation_state();
        let last = m
            .escape_data()
            .iter()
            .filter(|&&(norm, n)| n == escaping && norm > m.bailout)
            .count();
        assert!(last > 0, "no pixel escapes on the last iteration");
        let mut renderer = MandelbrotRenderer::new(&device, &queue, FRACTAL_FORMAT);
        draws_alike(&mut renderer, &device, &queue, &m, "escaping on the last iteration");
    }

    #[test]
    fn the_gpu_draws_what_the_cpu_draws_at_the_deepest_zoom() {
        let (device, queue) = gpu();
        for (re, im) in [(0.0, 1.0), (-2.0, 0.0)] {
            let mut m = deepest((re, im), 96, 64);
            if re < 0.0 {
                m.mapping = Mapping::Cyclic;
                m.density = 0.3;
            }
            assert!(m.perturbation_active());

            let mut renderer = MandelbrotRenderer::new(&device, &queue, FRACTAL_FORMAT);
            let cpu = draws_alike(&mut renderer, &device, &queue, &m, &format!("{re}+{im}i"));
            let colours: HashSet<&[u8]> = cpu.chunks(4).collect();
            assert!(
                colours.len() > 10,
                "{re}+{im}i: a flat frame, {} colours",
                colours.len()
            );
        }
    }

    /// wgpu's loop guard is off in these shaders.
    #[test]
    fn degenerate_uniforms_still_finish() {
        // Kept low: macOS drops a draw, and other programs' draws with it, if
        // one pixel holds the GPU for about 45 ms.
        const CAP: u32 = 10_000;
        let (device, queue) = gpu();
        let mut deep = seahorse(1e-20, 16, 16, 3000);
        deep.stripes.enabled = true;
        let mut renderer = MandelbrotRenderer::new(&device, &queue, FRACTAL_FORMAT);
        assert!(renderer.sync(&device, &queue, &deep));
        let LoopParams::Perturbation(perturbation) = Uniforms::of(&deep, PIXEL_CENTRE).params else {
            panic!("a deep view is drawn by perturbation");
        };
        let direct = Params::of(&deep, PIXEL_CENTRE, None);
        let mut jumping = seahorse(1e-20, 16, 16, 3000);
        jumping.always_jump();
        let jumping = Uniforms::of(&jumping, PIXEL_CENTRE);
        assert!(jumping.jumps.is_some());
        let nan = [f32::NAN; 2];
        let mut degenerate = Vec::new();
        for variant in Variant::all() {
            let distance = match variant.shaded {
                true => [i32::MIN as u32, f32::NAN.to_bits()],
                false => [0; 2],
            };
            let stripes = match variant.striped {
                true => StripeParams {
                    density: u32::MAX,
                    alpha: f32::NAN,
                    beta: f32::INFINITY,
                    offset: f32::NAN,
                },
                false => StripeParams::default(),
            };
            let params = match variant.path {
                Loop::Direct => vec![LoopParams::Direct(Params {
                    step_x: nan,
                    origin: nan,
                    bailout: f32::INFINITY,
                    max_iterations: CAP,
                    distance,
                    stripes,
                    ..direct
                })],
                Loop::Returning { .. } => [0, f32::NAN.to_bits(), f32::INFINITY.to_bits()]
                    .map(|bits| ReturnParams {
                        max_iterations: CAP,
                        ..bytemuck::cast([bits; size_of::<ReturnParams>() / 4])
                    })
                    .map(LoopParams::Returning)
                    .to_vec(),
                Loop::Perturbed { .. } => vec![
                    LoopParams::Perturbation(PerturbationParams {
                        d_step_x: nan,
                        d_origin: nan,
                        bailout: f32::INFINITY,
                        max_iterations: CAP,
                        scale_exponent: i32::MIN,
                        distance,
                        stripes,
                        ..perturbation
                    }),
                    LoopParams::Perturbation(PerturbationParams {
                        d_step_x: [f32::INFINITY; 2],
                        bailout: f32::NAN,
                        max_iterations: CAP,
                        scale_exponent: i32::MAX,
                        distance,
                        stripes,
                        ..perturbation
                    }),
                ],
            };
            let jumps = matches!(
                variant.path,
                Loop::Perturbed {
                    scale: Scale::Jumping { .. } | Scale::Following { .. },
                    ..
                }
            );
            let of = |params| Uniforms {
                variant,
                params,
                jumps: jumping.jumps.clone().filter(|_| jumps),
                starts: jumping.starts.clone().filter(|_| jumps),
                ..Uniforms::of(&deep, PIXEL_CENTRE)
            };
            degenerate.extend(params.into_iter().map(of));
        }
        let planes = renderer.planes(&device, (16, 16), true);
        let mut colour = ColourParams::of(&deep);
        let nan_colour = ColourParams {
            uniforms: ColourUniforms {
                exponent: f32::NAN,
                inverse_max_iterations: f32::INFINITY,
                striped: 1,
                blend: f32::NAN,
                shading: std::array::from_fn(|i| match i {
                    0 => 3,
                    1..=6 => f32::NAN.to_bits(),
                    _ => 0,
                }),
            },
            histogram: None,
        };
        for (i, uniforms) in degenerate.into_iter().enumerate() {
            if i == 1 {
                colour = nan_colour;
            }
            let target = texture(
                &device,
                "target",
                (16, 16),
                FRACTAL_FORMAT,
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            );
            let view = target.create_view(&Default::default());
            let mut encoder = device.create_command_encoder(&Default::default());
            renderer.draw(&device, &queue, &mut encoder, &planes, &view, &uniforms, &colour, None);
            queue.submit(std::iter::once(encoder.finish()));
            device
                .poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: Some(std::time::Duration::from_secs(30)),
                })
                .expect("the draw finishes");
            // A draw that the system gave up on also finishes, so check the
            // pixels.
            let drawn = read_back(&device, &queue, &target);
            assert!(
                drawn.as_chunks::<4>().0.iter().all(|pixel| pixel[3] == 255),
                "case {i} was not drawn"
            );
        }
    }

    #[test]
    fn the_gpu_antialiases_as_the_cpu_does() {
        let (device, queue) = gpu();
        let mut shallow = seahorse(0.01, 72, 48, 500);
        shallow.coloring = Coloring::Palette;
        let mut turned = seahorse(1e-3, 72, 48, 2000);
        turned.rotation = 0.5;
        let mut deep = seahorse(1e-12, 72, 48, 5000);
        deep.rotation = -1.0;
        deep.update_perturbation_state();
        let inside = in_the_bulb(seahorse(1e-6, 72, 48, 3000));
        assert!(deep.perturbation_active());
        assert!(inside.active_orbit().unwrap().watches_interior());
        let mut renderer = MandelbrotRenderer::new(&device, &queue, FRACTAL_FORMAT);
        for base in [shallow, turned, deep, inside] {
            for (samples, shaded, striped) in [(1, false, false), (7, false, false), (7, true, false), (5, true, true)]
            {
                let mut m = base.clone();
                m.shading.distance = shaded;
                m.shading.relief = shaded;
                m.stripes.enabled = striped;
                let gpu = renderer
                    .render_to_image_antialiased(&device, &queue, &m, samples)
                    .unwrap();
                let case = format!(
                    "zoom {:e}, {samples} samples, shaded {shaded}, striped {striped}",
                    m.zoom.x
                );
                assert!(m.image(samples) == gpu, "{case}");
            }
        }
    }

    #[test]
    fn the_gpu_iterates_what_the_cpu_iterates() {
        let (device, queue) = gpu();
        let states = regression_states(48, 27);
        let mut renderer = MandelbrotRenderer::new(&device, &queue, FRACTAL_FORMAT);
        for (name, base) in &states {
            for (striped, shaded) in [(false, false), (true, false), (false, true), (true, true)] {
                let mut m = base.clone();
                m.rendering = Rendering::Smooth;
                m.stripes.enabled = striped;
                if !shaded {
                    m.shading = Shading::default();
                } else if !m.shading.active() {
                    m.shading = both_shadings();
                }
                let case = format!("{name}, striped {striped}, shaded {shaded}");
                let cpu = m.escape_frame();
                let gpu = renderer.escape_frame(&device, &queue, &m).unwrap();
                assert_eq!(cpu.extra.is_some(), striped || shaded, "{case}");
                assert_eq!(cpu.extra.is_some(), gpu.extra.is_some(), "{case}");
                let differing = cpu.escape.iter().zip(&gpu.escape).filter(|(a, b)| a != b).count();
                assert_eq!(differing, 0, "{case}: escapes");
                if let (Some(a), Some(b)) = (&cpu.extra, &gpu.extra) {
                    let differing: Vec<_> = a
                        .iter()
                        .zip(b)
                        .zip(&cpu.escape)
                        .filter(|((a, b), _)| a != b)
                        .map(|((a, b), e)| (a.map(f32::from_bits), b.map(f32::from_bits), e[0], f32::from_bits(e[1])))
                        .take(4)
                        .collect();
                    assert!(differing.is_empty(), "{case}: the extra plane {differing:?}");
                }
                let mut coloured = vec![0; m.width * m.height * 4];
                m.colour_escapes(&cpu, &mut coloured);
                assert!(coloured == m.image(1), "{case}: coloured");
            }
        }
    }

    #[test]
    fn a_change_of_colours_alone_recolours_without_iterating() {
        let (device, queue) = gpu();
        let mut m = seahorse(1e-12, 64, 40, 3000);
        (m.stripes.enabled, m.shading.distance, m.shading.relief) = (true, true, true);
        let mut resources = resources(&device, &queue);
        let mut show = |m: &Mandelbrot, index: usize| {
            assert!(resources.renderer.sync(&device, &queue, m));
            resources.put(frame(m, index));
            (resources.drawn(&device, &queue), resources.renderer.iterations_drawn())
        };
        assert!(m.perturbation_active());
        let (shown, iterated) = show(&m, 0);
        assert!(shown == m.image(1));
        type Change = fn(&mut Mandelbrot);
        let changes: [Change; 8] = [
            |m| m.coloring = Coloring::Palette,
            |m| m.mapping = Mapping::Cyclic,
            |m| m.phase = 0.375,
            |m| (m.mapping, m.period) = (Mapping::Linear, 9),
            |m| m.exponent = 0.6,
            |m| m.stripes.blend = 0.9,
            |m| m.shading.light_angle = 200.0,
            |m| m.shading.distance = false,
        ];
        for (case, change) in changes.iter().enumerate() {
            change(&mut m);
            let (shown, now) = show(&m, 0);
            assert_eq!(now, iterated, "change {case}: iterated");
            assert!(shown == m.image(1), "change {case}");
        }
        // The subframe must not overwrite the anchor's planes.
        let (refined, now) = show(&m, 1);
        assert_eq!(now, iterated + 1);
        assert!(refined != m.image(1));
        m.phase = 0.75;
        assert!(show(&m, 0) == (m.image(1), iterated + 1));
        let first = m.clone();
        m.set_resolution(40, 64);
        m.update_perturbation_state();
        assert!(show(&m, 0) == (m.image(1), iterated + 2));
        assert!(show(&first, 0) == (first.image(1), iterated + 3));
    }

    #[test]
    fn the_histogram_counts_and_draws_alike_on_both() {
        let (device, queue) = gpu();
        let states = regression_states(48, 27);
        let mut renderer = MandelbrotRenderer::new(&device, &queue, FRACTAL_FORMAT);
        for (view, (name, base)) in states.iter().enumerate() {
            let mut m = base.clone();
            (m.mapping, m.rendering) = (Mapping::Histogram, Rendering::Smooth);
            let cpu = Bins::of(&m.escape_frame());
            let gpu = renderer.bins(&device, &queue, &m).unwrap();
            assert_eq!(
                (cpu.lo.to_bits(), cpu.hi.to_bits()),
                (gpu.lo.to_bits(), gpu.hi.to_bits()),
                "{name}"
            );
            assert!(cpu.counts == gpu.counts, "{name}: the counts");
            (m.density, m.phase) = ([1.0, 0.5, 3.0][view % 3], [0.0, 0.3, 0.9][view % 3]);
            if view % 4 == 1 {
                m.stripes.enabled = true;
            }
            if view % 4 == 2 {
                m.shading = both_shadings();
            }
            draws_alike(&mut renderer, &device, &queue, &m, &format!("{name}, histogram"));
            // Fast iterates every pixel for a histogram, so here it must match
            // exactly.
            m.rendering = Rendering::Fast;
            assert!(
                m.image(1) == renderer.render_to_image(&device, &queue, &m).unwrap(),
                "{name}, Fast"
            );
            if view % 5 == 0 {
                let gpu = renderer.render_to_image_antialiased(&device, &queue, &m, 3).unwrap();
                assert!(m.image(3) == gpu, "{name}, anti-aliased");
            }
        }
    }

    #[test]
    fn the_histograms_table_follows_the_frames_as_its_mode_says() {
        let (device, queue) = gpu();
        let (width, height) = (48u32, 32u32);
        let mut m = seahorse(1e-4, width as usize, height as usize, 2000);
        m.mapping = Mapping::Histogram;
        let mut resources = resources(&device, &queue);
        let show = |resources: &mut FractalResources, m: &Mandelbrot| {
            assert!(resources.renderer.sync(&device, &queue, m));
            resources.put(frame(m, 0));
            resources.drawn(&device, &queue)
        };
        // The CPU's copy of the table. Once it exists, Live and Smoothed frames
        // use the previous one.
        let mut twin = HistogramState::default();
        let mut late = None;
        for mode in [HistogramMode::Live, HistogramMode::Smoothed, HistogramMode::Frozen] {
            m.histogram = mode;
            let mut view = m.clone();
            for frame in 0..4 {
                let escapes = view.escape_frame();
                let own = Quantiles::of(&Bins::of(&escapes));
                if let Some((counts, mode)) = late.take() {
                    twin.update(counts, mode);
                }
                let table = match mode {
                    HistogramMode::Frozen => twin.update(own, mode).cloned(),
                    _ if twin.table().is_none() => twin.update(own, mode).cloned(),
                    _ => {
                        late = Some((own, mode));
                        twin.table().cloned()
                    }
                };
                let mut cpu = vec![0u8; (width * height * 4) as usize];
                view.colour_escapes_with(&escapes, table.as_ref(), &mut cpu);
                assert!(show(&mut resources, &view) == cpu, "{mode}, frame {frame}");
                let renderer = &resources.renderer;
                assert_eq!(
                    renderer.histogram.pending.is_some(),
                    late.is_some(),
                    "{mode}, frame {frame}"
                );
                assert_eq!(resources.lags(), mode == HistogramMode::Live && late.is_some());
                if mode == HistogramMode::Live && frame % 2 == 1 {
                    // Drawn again, it uses its own counts.
                    let (counts, mode) = late.take().unwrap();
                    twin.update(counts, mode);
                    let settled = show(&mut resources, &view);
                    assert!(!resources.lags());
                    let renderer = &mut resources.renderer;
                    assert!(settled == view.image(1), "{mode}, frame {frame}, settled");
                    let waited = renderer.render_to_image(&device, &queue, &view).unwrap();
                    assert!(settled == waited, "{mode}, frame {frame}: settled as waited for");
                }
                view.zoom_toward_offset((0.0, 0.0), 0.5);
                view.update_perturbation_state();
            }
        }
        m.mapping = Mapping::Cyclic;
        m.histogram = HistogramMode::Live;
        show(&mut resources, &m);
        m.mapping = Mapping::Histogram;
        assert!(show(&mut resources, &m) == m.image(1));
        m.histogram = HistogramMode::Frozen;
        let iterated = resources.renderer.iterations_drawn();
        let frozen = resources.renderer.histogram.state.table().cloned();
        let mut deeper = m.clone();
        deeper.zoom_toward_offset((0.0, 0.0), 0.25);
        deeper.update_perturbation_state();
        let mut cpu = vec![0u8; (width * height * 4) as usize];
        deeper.colour_escapes_with(&deeper.escape_frame(), frozen.as_ref(), &mut cpu);
        assert!(show(&mut resources, &deeper) == cpu);
        let renderer = &resources.renderer;
        assert_eq!(renderer.iterations_drawn(), iterated + 1);
        assert_eq!(renderer.histogram.state.table(), frozen.as_ref());
        assert!(cpu != deeper.image(1), "a live table would rank the zoom anew");
    }

    #[test]
    fn a_dump_changes_nothing_in_the_window() {
        let (device, queue) = gpu();
        for mode in [HistogramMode::Live, HistogramMode::Smoothed] {
            let [plain, dumped] = [false, true].map(|dumps| {
                let mut resources = resources(&device, &queue);
                let mut m = seahorse(1e-4, 48, 32, 2000);
                (m.mapping, m.histogram) = (Mapping::Histogram, mode);
                let mut shown = Vec::new();
                for step in 0..4 {
                    for index in [0, 1, 0] {
                        assert!(resources.renderer.sync(&device, &queue, &m));
                        resources.put(frame(&m, index));
                        shown.push(resources.drawn(&device, &queue));
                        if dumps {
                            let lags = resources.lags();
                            let image = resources.renderer.render_to_image(&device, &queue, &m).unwrap();
                            assert!(image == m.image(1), "{mode}, step {step}");
                            assert_eq!(resources.lags(), lags, "{mode}, step {step}");
                        }
                    }
                    m.zoom_toward_offset((0.0, 0.0), 0.5);
                    m.update_perturbation_state();
                }
                shown
            });
            for (i, (plain, dumped)) in plain.iter().zip(&dumped).enumerate() {
                assert!(plain == dumped, "{mode}, frame {i}");
            }
        }
    }

    #[test]
    fn sums_the_gpu_cannot_bind_are_not_made() {
        // The sums take 12 bytes for each of 20,000 pixels.
        let (device, queue) = small_gpu();
        let mut m = Mandelbrot::default();
        m.set_resolution(200, 100);
        let mut renderer = MandelbrotRenderer::new(&device, &queue, FRACTAL_FORMAT);
        assert!(renderer.render_to_image_antialiased(&device, &queue, &m, 4).is_none());
        assert!(renderer.render_to_image_antialiased(&device, &queue, &m, 1).is_some());

        // First there is no frame to refine, then the sums are too big.
        let uniforms = Uniforms::of(&m, subframe_offset(1));
        assert!(!renderer.prepare_refinement(&device, &uniforms));
        renderer.ensure_offscreen(&device, (200, 100));
        assert!(!renderer.prepare_refinement(&device, &uniforms));

        let m = unbindable(1e-7, 16, 8);
        assert!(m.perturbation_active());
        assert!(renderer.render_to_image_antialiased(&device, &queue, &m, 4).is_none());
    }

    #[test]
    fn uniforms_follow_the_view_and_compare_bitwise() {
        let of = |m: &Mandelbrot| Uniforms::of(m, PIXEL_CENTRE);
        let (shallow, deep) = (seahorse(0.01, 32, 32, 1000), seahorse(1e-20, 32, 32, 1000));
        assert!(matches!(of(&shallow).params, LoopParams::Direct(_)) && !of(&shallow).perturbed());
        let LoopParams::Perturbation(params) = of(&deep).params else {
            panic!("a deep view is drawn by perturbation");
        };
        let table = &deep.active_orbit().unwrap().bla;
        assert_eq!(
            (params.bla_levels, params.bla_level0),
            (table.levels() as u32, table.level0() as u32)
        );
        for m in [&shallow, &deep] {
            let mut other = m.clone();
            assert!(of(m) == of(&other));
            other.bailout = 16.0;
            assert!(of(m) != of(&other));
        }
        assert!(of(&shallow) != of(&deep));
        assert!(
            of(&deep) != of(&seahorse(1e-20, 32, 32, 1000)),
            "another orbit, if its twin"
        );

        // Zooming out and back rebuilds the table around the same orbit.
        let mut minibrot = ready("minibrot60", 32, 32);
        assert!(of(&minibrot).inner.is_some());
        minibrot.stripes.enabled = true;
        minibrot.update_perturbation_state();
        let before = of(&minibrot);
        for zoom in [2.0, 0.5] {
            minibrot.zoom_toward_offset((0.0, 0.0), zoom);
            minibrot.update_perturbation_state();
        }
        let after = of(&minibrot);
        assert!(before.bytes() == after.bytes() && before.values.ptr_eq(&after.values));
        assert!(minibrot.active_orbit().unwrap().bla.levels() > 0 && before != after);
    }

    #[test]
    fn sync_uploads_only_what_changed() {
        let (device, queue) = gpu();
        let mut m = seahorse(1e-20, 64, 48, 3000);
        let mut renderer = MandelbrotRenderer::new(&device, &queue, FRACTAL_FORMAT);
        assert!(renderer.sync(&device, &queue, &m));
        let uploaded = |r: &MandelbrotRenderer| {
            let b = r.perturbation.as_ref().unwrap();
            (b.orbit.clone(), b.bind_group.clone(), Weak::as_ptr(&b.source))
        };
        let first = uploaded(&renderer);
        assert_eq!(first.2, Arc::as_ptr(m.active_orbit().unwrap()));

        assert!(renderer.sync(&device, &queue, &m));
        assert!(uploaded(&renderer) == first, "the same orbit is not uploaded again");

        // A wider view rebuilds the table around the same orbit.
        m.zoom_toward_offset((0.0, 0.0), 1.5);
        m.update_perturbation_state();
        assert!(renderer.sync(&device, &queue, &m));
        let rebuilt = uploaded(&renderer);
        assert!(rebuilt.0 == first.0, "the orbit's buffer is kept");
        assert!(rebuilt.1 != first.1 && rebuilt.2 != first.2, "the table is new");

        let mut shallow = seahorse(0.01, 64, 48, 300);
        for coloring in [Coloring::Palette, Coloring::LCH] {
            m.coloring = coloring;
            shallow.coloring = coloring;
            for view in [&m, &shallow] {
                assert!(renderer.render_to_image(&device, &queue, view).unwrap() == view.image(1));
            }
            assert_eq!(renderer.palette_written, Some(PaletteKey::of(&m)));
        }

        for (mapping, density, phase) in [
            (Mapping::Cyclic, 0.25, 0.0),
            (Mapping::Cyclic, 3.0, 0.5),
            (Mapping::Budget, 3.0, 0.5),
        ] {
            for view in [&mut m, &mut shallow] {
                (view.mapping, view.density, view.phase) = (mapping, density, phase);
            }
            for view in [&m, &shallow] {
                assert!(renderer.render_to_image(&device, &queue, view).unwrap() == view.image(1));
            }
            assert_eq!(renderer.palette_written, Some(PaletteKey::of(&m)));
        }

        let stripes = |r: &MandelbrotRenderer| Weak::as_ptr(&r.stripes.as_ref().unwrap().source);
        m.stripes.enabled = true;
        assert!(renderer.sync(&device, &queue, &m));
        let table = stripes(&renderer);
        assert_eq!(table, Arc::as_ptr(&m.stripe_table().unwrap()));
        assert!(renderer.sync(&device, &queue, &m));
        assert_eq!(stripes(&renderer), table, "the same table is not uploaded again");
        m.stripes.density += 1;
        assert!(renderer.sync(&device, &queue, &m));
        assert_ne!(stripes(&renderer), table);
        shallow.stripes.enabled = true;
        assert!(shallow.stripe_table().is_none());
        for view in [&m, &shallow] {
            assert!(renderer.render_to_image(&device, &queue, view).unwrap() == view.image(1));
        }

        m.stripes.enabled = false;
        assert!(renderer.sync(&device, &queue, &m) && renderer.stripes.is_none());
        m.stripes.enabled = true;
        assert!(renderer.sync(&device, &queue, &m) && renderer.stripes.is_some());

        renderer.ensure_offscreen(&device, (64, 48));
        assert!(m.antialiasing && renderer.prepare_refinement(&device, &Uniforms::of(&m, subframe_offset(1))));
        assert!(renderer.sync(&device, &queue, &m));
        assert!(renderer.accumulation.is_some() && renderer.scratch.is_some());
        m.antialiasing = false;
        assert!(renderer.sync(&device, &queue, &m));
        assert!(renderer.accumulation.is_none() && renderer.scratch.is_none());

        assert!(renderer.perturbation.is_some() && renderer.stripes.is_some());
        drop(m);
        assert!(renderer.sync(&device, &queue, &shallow));
        assert!(renderer.perturbation.is_none() && renderer.stripes.is_none());
    }

    #[test]
    fn an_orbit_past_the_binding_limit_is_left_to_the_cpu() {
        let (device, queue) = small_gpu();
        let (short, long) = (seahorse(1e-20, 32, 32, 40), unbindable(1e-20, 32, 32));
        assert!(short.active_orbit().unwrap().values.len() * 16 <= SMALL_BINDING);
        assert!(long.active_orbit().unwrap().values.len() * 16 > SMALL_BINDING);
        let mut renderer = MandelbrotRenderer::new(&device, &queue, FRACTAL_FORMAT);
        assert!(renderer.render_to_image(&device, &queue, &short).is_some());
        assert!(renderer.perturbation.is_some());

        assert!(renderer.render_to_image(&device, &queue, &long).is_none());
        assert!(!renderer.sync(&device, &queue, &long) && renderer.perturbation.is_none());
        let shallow = seahorse(0.01, 32, 32, 500);
        assert!(renderer.render_to_image(&device, &queue, &shallow).is_some());
    }

    /// Also returns how often it waited for the GPU.
    /// The frame, and how many pieces it took.
    fn pieced(resources: &mut FractalResources, (device, queue): (&wgpu::Device, &wgpu::Queue)) -> (Vec<u8>, usize) {
        assert!(resources.needs_render, "a frame was put up");
        let before = resources.renderer.iterations_drawn();
        loop {
            let mut encoder = device.create_command_encoder(&Default::default());
            resources.draw(device, queue, &mut encoder);
            if !resources.needs_render {
                let pieces = resources.renderer.iterations_drawn() - before;
                return (read_back(device, queue, resources.shown().unwrap()), pieces);
            }
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            std::thread::yield_now();
        }
    }

    /// Draws once, without waiting for the GPU.
    fn draw_once(resources: &mut FractalResources, (device, queue): (&wgpu::Device, &wgpu::Queue)) {
        let mut encoder = device.create_command_encoder(&Default::default());
        resources.draw(device, queue, &mut encoder);
        queue.submit(std::iter::once(encoder.finish()));
    }

    /// Each piece takes 40 ms on this clock, the target, so its size never
    /// grows.
    fn steady() -> f64 {
        static TICKS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        40.0 * TICKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) as f64
    }

    fn in_pieces(device: &wgpu::Device, queue: &wgpu::Queue) -> FractalResources {
        FractalResources::in_pieces(MandelbrotRenderer::new(device, queue, FRACTAL_FORMAT), steady)
    }

    fn frame(m: &Mandelbrot, index: usize) -> Frame {
        Frame::of(m, ColourParams::of(m), index)
    }

    #[test]
    fn a_frame_in_pieces_is_the_whole_one() {
        let (device, queue) = gpu();
        let gpu = (&device, &queue);
        let shallow = seahorse(0.01, 96, 64, 500);
        let deep = seahorse(1e-20, 96, 64, 3000);
        let mut dressed = deep.clone();
        (
            dressed.shading.distance,
            dressed.shading.relief,
            dressed.stripes.enabled,
        ) = (true, true, true);
        let mut ranked = vec![];
        for mode in [HistogramMode::Live, HistogramMode::Smoothed, HistogramMode::Frozen] {
            let mut m = shallow.clone();
            (m.mapping, m.histogram) = (Mapping::Histogram, mode);
            ranked.push(m);
        }
        for m in [shallow, deep, dressed].iter().chain(&ranked) {
            let mut pieced_up = in_pieces(&device, &queue);
            assert!(pieced_up.renderer.sync(&device, &queue, m));
            pieced_up.put(frame(m, 0));
            let (plain, pieces) = pieced(&mut pieced_up, gpu);
            assert!(plain == m.image(1), "{} {}", m.zoom.x, m.histogram);
            assert!(pieces >= 4, "{pieces} pieces");

            let mut refined = vec![];
            for index in 1..4 {
                pieced_up.put(frame(m, index));
                refined = pieced(&mut pieced_up, gpu).0;
            }
            if m.mapping != Mapping::Histogram {
                assert!(refined == m.image(4));
            }

            let mut other = m.clone();
            other.selected_palette = 7;
            (other.mapping, other.histogram) = (Mapping::Histogram, HistogramMode::Live);
            assert!(pieced_up.renderer.sync(&device, &queue, &other));
            let iterated = pieced_up.renderer.iterations_drawn();
            pieced_up.put(frame(&other, 0));
            assert!(pieced(&mut pieced_up, gpu).0 == other.image(1));
            assert_eq!(pieced_up.renderer.iterations_drawn(), iterated);
        }
    }

    /// A minibrot's budget is so high that a frame takes many pieces, although they are quick.
    #[test]
    fn quick_pieces_do_not_wait_for_each_other() {
        fn quick() -> f64 {
            static TICKS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            0.25 * TICKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) as f64
        }
        let (device, queue) = gpu();
        let mut m = seahorse(0.01, 960, 540, 500);
        let renderer = MandelbrotRenderer::new(&device, &queue, FRACTAL_FORMAT);
        let mut resources = FractalResources::in_pieces(renderer, quick);
        assert!(resources.renderer.sync(&device, &queue, &m));
        // Learns how fast the GPU is.
        for _ in 0..3 {
            m.pan(1.0, 0.0);
            resources.put(frame(&m, 0));
            pieced(&mut resources, (&device, &queue));
        }
        m.max_iterations = 1 << 19;
        resources.put(frame(&m, 0));
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let before = resources.renderer.iterations_drawn();
        draw_once(&mut resources, (&device, &queue));
        assert_eq!(resources.renderer.iterations_drawn() - before, 8);
        assert!(resources.needs_render, "a frame of {} pieces", 960 * 540 / (1 << 15));
        let (drawn, _) = pieced(&mut resources, (&device, &queue));
        assert!(drawn == m.image(1));
        // Its subframe is known to be as quick, and isn't cut.
        resources.put(frame(&m, 1));
        assert_eq!(pieced(&mut resources, (&device, &queue)).1, 1);
        assert!(
            resources.renderer.exact_ms() < 11.0,
            "{}",
            resources.renderer.exact_ms()
        );
        // Nor is a zoom in, which shows nothing new. A pan does.
        for (shift, whole) in [(0.0, true), (400.0, false)] {
            m.zoom_toward(0.5, 0.5, 0.96);
            m.pan(shift, 0.0);
            resources.put(frame(&m, 0));
            let (_, pieces) = pieced(&mut resources, (&device, &queue));
            assert_eq!(pieces == 1, whole, "{pieces}");
        }
    }

    #[test]
    fn a_page_moves_like_a_window() {
        let (device, queue) = gpu();
        for (zoom, mapping) in [
            (1e-3, Mapping::Budget),
            (1e-12, Mapping::Budget),
            (1e-3, Mapping::Histogram),
        ] {
            let (mut window, mut page) = (resources(&device, &queue), in_pieces(&device, &queue));
            let mut m = seahorse(zoom, 96, 64, 2000);
            (m.mapping, m.histogram) = (mapping, HistogramMode::Frozen);
            let still = frame(&m, 0);
            for resources in [&mut window, &mut page] {
                assert!(resources.renderer.sync(&device, &queue, &m));
                resources.put(frame(&m, 0));
            }
            assert!(window.drawn(&device, &queue) == pieced(&mut page, (&device, &queue)).0);
            while !page.renderer.ready(&still.uniforms, true) {
                std::thread::yield_now();
            }
            for step in 0..6 {
                m.zoom_toward(0.4, 0.6, 0.96);
                m.update_perturbation_state();
                for resources in [&mut window, &mut page] {
                    assert!(resources.renderer.sync(&device, &queue, &m));
                    resources.put(Frame::moving(&m, ColourParams::of(&m)));
                }
                let windows = window.drawn(&device, &queue);
                assert!(windows == pieced(&mut page, (&device, &queue)).0, "{zoom}, step {step}");
                assert!(page.renderer.moving_quality().is_some());
            }
            for resources in [&mut window, &mut page] {
                resources.put(frame(&m, 0));
            }
            assert!(pieced(&mut page, (&device, &queue)).0 == window.drawn(&device, &queue));
            assert!(page.renderer.moving_quality().is_none(), "the points are freed");
        }
    }

    #[test]
    fn a_page_keeps_its_picture_until_the_next_ones_pipelines_are_built() {
        let (device, queue) = gpu();
        let mut page = in_pieces(&device, &queue);
        let shallow = seahorse(0.01, 96, 64, 500);
        assert!(page.renderer.sync(&device, &queue, &shallow));
        page.put(frame(&shallow, 0));
        draw_once(&mut page, (&device, &queue));
        assert!(page.needs_render && !page.begun() && page.renderer.iterations_drawn() == 0);
        let before = pieced(&mut page, (&device, &queue)).0;

        let deep = seahorse(1e-12, 96, 64, 3000);
        assert!(page.renderer.sync(&device, &queue, &deep));
        page.put(frame(&deep, 0));
        let drawn = page.renderer.iterations_drawn();
        draw_once(&mut page, (&device, &queue));
        assert!(page.needs_render && page.renderer.iterations_drawn() == drawn);
        assert!(read_back(&device, &queue, page.shown().unwrap()) == before);
        assert!(pieced(&mut page, (&device, &queue)).0 == deep.image(1));
    }

    #[test]
    fn a_zoom_in_pieces_is_ranked_as_the_windows() {
        let (device, queue) = gpu();
        for mode in [HistogramMode::Live, HistogramMode::Smoothed, HistogramMode::Frozen] {
            let (mut window, mut page) = (resources(&device, &queue), in_pieces(&device, &queue));
            let mut alike = |m: &Mandelbrot, index: usize, what: &str| {
                for resources in [&mut window, &mut page] {
                    assert!(resources.renderer.sync(&device, &queue, m));
                    resources.put(frame(m, index));
                }
                let mut whole = window.drawn(&device, &queue);
                if window.lags() {
                    window.put(frame(m, index));
                    whole = window.drawn(&device, &queue);
                }
                let (pieced, _) = pieced(&mut page, (&device, &queue));
                assert!(whole == pieced, "{mode}, {} {what}", m.zoom.x);
            };
            let mut m = seahorse(1e-4, 96, 64, 2000);
            (m.mapping, m.histogram) = (Mapping::Histogram, mode);
            for _ in 0..4 {
                alike(&m, 0, "iterated");
                alike(&m, 1, "refined");
                alike(&m, 2, "refined again");
                let mut other = m.clone();
                other.selected_palette = 7;
                alike(&other, 0, "recoloured");
                m.zoom_toward_offset((0.0, 0.0), 0.5);
                m.update_perturbation_state();
            }
            let mut cyclic = m.clone();
            cyclic.mapping = Mapping::Cyclic;
            alike(&cyclic, 0, "cyclic");
            alike(&m, 0, "ranked after all");
            m.zoom_toward_offset((0.0, 0.0), 0.5);
            m.update_perturbation_state();
            alike(&m, 0, "iterated after that");
        }
    }

    #[test]
    fn a_frame_given_up_part_way_leaves_nothing_behind() {
        let (device, queue) = gpu();
        let mut given_up = seahorse(0.01, 96, 64, 500);
        (given_up.mapping, given_up.histogram) = (Mapping::Histogram, HistogramMode::Live);
        let mut kept = seahorse(0.003, 64, 48, 400);
        (kept.mapping, kept.histogram) = (Mapping::Histogram, HistogramMode::Live);
        let mut resources = in_pieces(&device, &queue);
        // Both views need the same GPU data, so one sync is enough.
        assert!(resources.renderer.sync(&device, &queue, &given_up));
        let mut finished = 0;
        for steps in 1..12 {
            let before = resources.shown().cloned();
            resources.put(frame(&given_up, 0));
            for _ in 0..steps {
                let mut encoder = device.create_command_encoder(&Default::default());
                resources.draw(&device, &queue, &mut encoder);
                device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            }
            if resources.needs_render {
                assert!(resources.shown().cloned() == before);
            } else {
                let drawn = read_back(&device, &queue, resources.shown().unwrap());
                assert!(drawn == given_up.image(1), "drawn in {steps}");
                finished += 1;
            }
            for next in [&given_up, &kept] {
                resources.put(frame(next, 0));
                let drawn = pieced(&mut resources, (&device, &queue)).0;
                assert!(drawn == next.image(1), "given up after {steps}");
            }
        }
        assert!((1..11).contains(&finished), "{finished} of 11 were finished");
    }

    #[test]
    fn a_cpu_frame_is_shown_at_once() {
        let (device, queue) = gpu();
        let m = seahorse(0.01, 64, 48, 300);
        let mut resources = in_pieces(&device, &queue);
        resources.upload(&device, &queue, (64, 48), &m.image(1));
        assert!(resources.drawn(&device, &queue) == m.image(1));
        resources.put(frame(&m, 0));
        let mut encoder = device.create_command_encoder(&Default::default());
        resources.draw(&device, &queue, &mut encoder);
        assert!(resources.needs_render);
        let mut other = m.clone();
        other.set_resolution(40, 30);
        resources.upload(&device, &queue, (40, 30), &other.image(1));
        assert!(!resources.needs_render && resources.drawn(&device, &queue) == other.image(1));
    }
}
