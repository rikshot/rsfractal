use std::collections::{HashMap, HashSet};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, OnceLock, PoisonError, Weak};
#[cfg(not(target_arch = "wasm32"))]
use std::thread::JoinHandle;

use rsfractal_mandelbrot::antialias::{resolve_scale, subframe_offset};
use rsfractal_mandelbrot::black::Black;
use rsfractal_mandelbrot::cells::WIDE;
use rsfractal_mandelbrot::histogram::{BINS, Bins, HistogramMode, HistogramState, QUANTILES, Quantiles};
use rsfractal_mandelbrot::jumps::{Jumps, RUNGS, layout_for};
use rsfractal_mandelbrot::ladder::Ladder;
use rsfractal_mandelbrot::mandelbrot::{
    COLORING_LUT_SIZE, DirectStarts, LutKey, Mandelbrot, Mapping, PerturbationBasis, Place,
};
use rsfractal_mandelbrot::perturbation::{BlaTable, OrbitValue, PINNED_BAILOUT, ReferenceOrbit, fixed_scale};
use rsfractal_mandelbrot::returns::{Map, Places, WORDS_ACROSS};
use rsfractal_mandelbrot::series::{Starts, TERMS};
use rsfractal_mandelbrot::shader;
use rsfractal_mandelbrot::srgb::{srgb_decode_table, srgb_encode_table};
use rsfractal_mandelbrot::stripes::{STRIPE_RUNS, StripeTable};

use crate::timer::{GpuTimer, Pace, Timed};

mod lattice;
mod pieces;

use lattice::{Kind, Lattice, MOST_LINES, NEW_LINE, NO_LATTICE};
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

/// Must match `PerturbationParams` in `reference.wgsl`.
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
    /// `Stripes::steps`
    stripe_steps: u32,
    /// From the c of the view's [`Jumps`] to the reference.
    jump_offset: [f32; 2],
    jump_limits: [i32; 2],
    /// `Starts::power` and `Starts::spread`.
    start: [i32; 2],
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

    /// Whether pixels are coloured by rank. Then all that escape count, black or not.
    fn ranks(&self) -> bool {
        self.histogram.is_some()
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
    assert!(size_of::<Params>() == 76);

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
    assert!(offset_of!(PerturbationParams, stripe_steps) == 68);
    assert!(offset_of!(PerturbationParams, jump_offset) == 72);
    assert!(offset_of!(PerturbationParams, jump_limits) == 80);
    assert!(offset_of!(PerturbationParams, start) == 88);
    assert!(size_of::<PerturbationParams>() == 96);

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
        }
    }
}

impl PerturbationParams {
    fn of(mandelbrot: &Mandelbrot, orbit: &ReferenceOrbit, basis: &PerturbationBasis) -> Self {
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
            stripe_steps: match mandelbrot.stripes.enabled {
                true => mandelbrot.stripes.steps() as u32,
                false => 0,
            },
            jump_offset: basis.jump_offset,
            jump_limits: [basis.jump_limits.apart, basis.jump_limits.landing],
            start: (basis.starts.as_ref()).map_or([0; 2], |starts| [starts.power, starts.spread]),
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
            params: match orbit.zip(basis.as_ref()) {
                Some((orbit, basis)) => LoopParams::Perturbation(PerturbationParams::of(mandelbrot, orbit, basis)),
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
        let kind = match &places.jumping {
            Some(jumping) => Returns::Jumping {
                shift: jumping.jumps.key.shift_words() as u8,
            },
            None if map.follows() => Returns::Near { jumping: None },
            None => Returns::Alone,
        };
        Self {
            variant: Variant::plain(Loop::Returning {
                degree: map.degree as u8,
                kind,
            }),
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

    #[cfg(any(test, feature = "testing"))]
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

/// How to draw a view.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Variant {
    path: Loop,
    shaded: bool,
    striped: bool,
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
        let path = mandelbrot.active_orbit().map_or(Loop::Direct, |orbit| Loop::Perturbed {
            interior: orbit.watches_interior() && basis.is_none_or(|basis| basis.jumps.is_none()),
            scale: {
                let scaled = orbit.bla.scaled();
                if let Some(jumps) = basis.and_then(|basis| basis.jumps.as_ref()) {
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
        });
        Self {
            shaded: mandelbrot.shading.active(),
            striped: mandelbrot.stripes.enabled,
            nesting: Nesting {
                within: false,
                outside: mandelbrot.inner().is_some() && basis.is_some_and(|basis| basis.jumps.is_some()),
            },
            ..Self::plain(path)
        }
    }

    fn plain(path: Loop) -> Self {
        Self {
            path,
            shaded: false,
            striped: false,
            nesting: Nesting::default(),
        }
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
            nesting,
            ..*self
        })
    }

    /// The variants of a frame's passes. The later ones only draw what the one before left out.
    fn passes(self) -> impl Iterator<Item = Self> {
        std::iter::successors(Some(self), Self::for_strays)
    }

    fn shader(&self) -> Shader {
        let file = match self.path {
            Loop::Direct => File::Direct,
            Loop::Returning { kind, .. } => match kind {
                Returns::Alone => File::Returns,
                Returns::Near { .. } => File::ReturnsNear,
                Returns::Jumping { .. } => File::ReturnsJump,
            },
            Loop::Perturbed { scale, .. } => match scale {
                Scale::Alone => File::Alone,
                Scale::Jumping { .. } if self.striped => File::Striped,
                Scale::Jumping { .. } => File::Jump,
                Scale::Following { .. } => File::Follow,
                Scale::Moving { .. } | Scale::Fixed { .. } => File::Perturbation,
            },
        };
        Shader {
            file,
            shaded: self.shaded,
            striped: self.striped,
            density: 0,
        }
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

/// Constants shared with the shaders, prepended to each one.
static SHARED: LazyLock<String> = LazyLock::new(|| {
    shader::constants()
        + &[
            ("WORKGROUP", WORKGROUP),
            ("COUNT_TILE", COUNT_TILE),
            ("LISTED_TILE", LISTED_TILE),
            ("NO_LATTICE", NO_LATTICE),
            ("NEW_LINE", NEW_LINE),
            ("MOST_LINES", MOST_LINES as u32),
        ]
        .map(|(name, value)| format!("const {name}: u32 = {value}u;\n"))
        .concat()
        + &format!("const WIDE_WIDTH: i32 = {};\n", WIDE.width)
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

/// A fractal shader, with what is compiled into it. What else a loop has to know is in [`Settings`]: a page compiles
/// every shader before it draws, and each choice here doubles many of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Shader {
    file: File,
    shaded: bool,
    striped: bool,
    /// The only stripe density it can draw, or zero for any: see [`Pipelines::fastest`].
    density: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum File {
    Direct,
    Returns,
    ReturnsNear,
    ReturnsJump,
    Alone,
    Striped,
    Jump,
    Follow,
    Perturbation,
}

impl Shader {
    /// How many of [`Self::all`] a page compiles before it draws: those of all views without shading and stripes, but for
    /// a few inner ones.
    #[cfg(any(test, target_arch = "wasm32"))]
    const FIRST: usize = 8;

    /// All that a view can need, those of most views first. None is for one density.
    fn all() -> impl Iterator<Item = Self> {
        use File::*;
        let any = [Direct, Follow, Perturbation];
        // An inner view is always shaded, as its slope goes on with the pixel.
        let returns = [Returns, ReturnsNear, ReturnsJump];
        let modes: [(bool, bool, &[&[File]]); 5] = [
            (false, false, &[&any, &[Alone, Jump]]),
            (true, false, &[&returns]),
            (true, false, &[&any, &[Alone, Jump]]),
            (false, true, &[&any, &[Striped]]),
            (true, true, &[&any, &[Striped]]),
        ];
        let modes = modes.map(|(shaded, striped, files)| {
            let of = |file| Self {
                file,
                shaded,
                striped,
                density: 0,
            };
            files.iter().copied().flatten().copied().map(of).collect::<Vec<_>>()
        });
        modes.into_iter().flatten()
    }

    #[rustfmt::skip]
    fn source(self) -> wgpu::ShaderModuleDescriptor<'static> {
        match self.file {
            File::Direct => shader_source!("common.wgsl", "pixels.wgsl", "starts.wgsl"; "mandelbrot.wgsl"),
            File::Returns => shader_source!("common.wgsl", "pixels.wgsl", "split.wgsl", "map.wgsl", "own.wgsl"; "returns.wgsl"),
            File::ReturnsNear => shader_source!("common.wgsl", "pixels.wgsl", "starts.wgsl", "split.wgsl", "table.wgsl", "map.wgsl", "own.wgsl", "walk.wgsl"; "returns_near.wgsl"),
            File::ReturnsJump => shader_source!("common.wgsl", "pixels.wgsl", "starts.wgsl", "split.wgsl", "table.wgsl", "map.wgsl", "own.wgsl", "walk.wgsl"; "returns_jump.wgsl"),
            File::Alone => shader_source!("common.wgsl", "pixels.wgsl", "starts.wgsl", "reference.wgsl"; "alone.wgsl"),
            File::Striped => shader_source!("common.wgsl", "pixels.wgsl", "starts.wgsl", "reference.wgsl", "split.wgsl", "table.wgsl", "jumping.wgsl", "sums.wgsl"; "striped.wgsl"),
            File::Jump => shader_source!("common.wgsl", "pixels.wgsl", "starts.wgsl", "reference.wgsl", "split.wgsl", "table.wgsl", "jumping.wgsl", "ladder.wgsl"; "jump.wgsl"),
            File::Follow => shader_source!("common.wgsl", "pixels.wgsl", "starts.wgsl", "reference.wgsl", "split.wgsl", "table.wgsl", "jumping.wgsl", "ladder.wgsl", "sums.wgsl"; "follow.wgsl"),
            File::Perturbation => shader_source!("common.wgsl", "pixels.wgsl", "starts.wgsl", "reference.wgsl"; "perturbation.wgsl"),
        }
    }
}

/// What the loops have to know of a view and a pass, besides the view's parameters. Must match `Settings` in
/// `pixels.wgsl`.
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct Settings {
    /// Iterates only what the pass before left out.
    strays: u32,
    /// One for the points of a [`Lattice`], two for [`Planes::tiles`].
    listed: u32,
    /// [`Nesting::within`] and [`Nesting::outside`].
    within: u32,
    nested: u32,
    /// Of [`Loop::Returning`], and whether its pixels jump.
    degree: u32,
    jumps: u32,
    /// Of [`Loop::Perturbed`]: its `interior`, then what the [`Scale`] says.
    watched: u32,
    fixed_scale: u32,
    runs: u32,
    scaled_runs: u32,
    /// [`JumpKey::shift_words`]
    shift_words: u32,
    /// The table's [`Layout`], and what follows from it.
    cells: u32,
    width: i32,
    near_cells: u32,
    near: i32,
    levels: u32,
    finest: i32,
    large: u32,
    small: u32,
    first_start: u32,
}

impl Settings {
    /// For the first pass of a view. The later ones only set `strays`.
    fn of(variant: &Variant, listed: u32) -> Self {
        let on = |on: bool| on as u32;
        let mut settings = Self {
            listed,
            within: on(variant.nesting.within),
            nested: on(variant.nesting.outside),
            ..Self::default()
        };
        let shift = match variant.path {
            Loop::Direct => None,
            Loop::Returning { degree, kind } => {
                settings.degree = degree as u32;
                let shift = match kind {
                    Returns::Alone => None,
                    Returns::Near { jumping } => jumping,
                    Returns::Jumping { shift } => Some(shift),
                };
                settings.jumps = on(shift.is_some());
                shift
            }
            Loop::Perturbed { interior, scale } => {
                settings.watched = on(interior);
                match scale {
                    Scale::Alone => None,
                    Scale::Jumping { shift } | Scale::Following { shift } => Some(shift),
                    Scale::Moving { scaled } => {
                        settings.scaled_runs = on(scaled);
                        None
                    }
                    Scale::Fixed { tabled } => {
                        (settings.fixed_scale, settings.runs) = (1, on(tabled));
                        None
                    }
                }
            }
        };
        let layout = shift.map_or(&WIDE, |shift| layout_for(shift as usize));
        let (large, small, levels) = (layout.large() as u32, layout.small() as u32, layout.levels as u32);
        Self {
            shift_words: shift.unwrap_or(0) as u32,
            cells: layout.cells as u32,
            width: layout.width,
            near_cells: layout.near_cells as u32,
            near: layout.near,
            levels,
            finest: layout.finest(),
            large,
            small,
            first_start: large + RUNGS as u32 + levels * small,
            ..settings
        }
    }
}

/// How far apart the [`Settings`] of a view's first pass and of the later ones are. A dynamic offset has to be a multiple
/// of this.
const SETTINGS_APART: u64 = 256;

const SETTINGS_SIZE: Option<wgpu::BufferSize> = wgpu::BufferSize::new(uniform_size::<Settings>());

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

/// What to iterate.
#[derive(Clone, Copy)]
enum Points {
    All,
    In(Region),
    /// Those in the planes' work list, of a lattice with so many columns and rows.
    Listed([u32; 2]),
    /// So many of the [`Planes::tiles`], from this one on.
    Tiles(u32, u32),
}

/// A rectangle of pixels.
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct Region {
    x: u32,
    y: u32,
    width: u32,
    height: u32,
}

impl Region {
    fn whole([width, height]: [u32; 2]) -> Self {
        Self {
            x: 0,
            y: 0,
            width,
            height,
        }
    }
}

/// Must match `Region` in `pixels.wgsl`.
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct RegionUniforms {
    region: Region,
    first: u32,
    tiles: u32,
}

pub(crate) const WORKGROUP: u32 = 64;

/// The counters of `Work` in `pixels.wgsl`, in bytes.
const WORK_HEADER: u64 = 16;

/// The words that `solid.wgsl` lists a tile of 8x8 pixels in.
const LISTED_TILE: u32 = 3;

fn tiles_of((width, height): (u32, u32)) -> u32 {
    width.div_ceil(8) * height.div_ceil(8)
}

/// Room for every pixel as a stray, besides all tiles.
fn work_size(size: (u32, u32)) -> u64 {
    WORK_HEADER + 4 * (size.0 as u64 * size.1 as u64 + (LISTED_TILE * tiles_of(size)) as u64)
}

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

fn area((width, height): (u32, u32)) -> f64 {
    width as f64 * height as f64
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
    /// Those of the first pass, then of the later ones.
    settings: wgpu::Buffer,
    starts: LastTexture<Starts>,
    /// The last view's jumps.
    jumps: Mutex<Option<JumpBuffers>>,
    /// Holds a count while it is copied within the work list.
    strays: wgpu::Buffer,
    /// One tile without any.
    no_starts: wgpu::TextureView,
    /// Too small to hold a tile.
    no_black: wgpu::TextureView,
    map: LastTexture<Map>,
    black: LastTexture<Black>,
    /// Positions of a lattice's lines.
    lines: wgpu::Buffer,
    /// Says that the planes hold a point per pixel.
    no_lattice: wgpu::Buffer,
    lattice: Option<Lattice>,
    /// Times the frames of a window.
    pace: Option<Pace>,
    /// How long the last exact frame of a window took, in milliseconds a pixel.
    exact_ms: f64,
    perturbation: Option<PerturbationBuffers>,
    /// Draws the inner view of a view beside a minibrot.
    inner: Option<Box<InnerRenderer>>,
    /// Bound while stripes are off, because the shader always declares the table.
    no_stripes: wgpu::BindGroup,
    stripes: Option<StripeBuffers>,
    colour_params: wgpu::Buffer,
    /// Bound when a frame has no extra plane.
    no_extra: wgpu::TextureView,
    histogram: Histogram,
    offscreen: Option<OffscreenTarget>,
    anchor: Option<Anchor>,
    /// For later subframes, so that they don't overwrite the anchor's planes.
    scratch: Option<Planes>,
    accumulate_params: wgpu::Buffer,
    srgb_decode: wgpu::Buffer,
    accumulation: Option<Accumulation>,
    #[cfg(any(test, feature = "testing"))]
    iterations_drawn: std::sync::atomic::AtomicUsize,
}

struct InnerRenderer {
    renderer: MandelbrotRenderer,
    planes: Arc<Planes>,
    /// For what an outer view lists, in whose `work` they look.
    listed: Mutex<Option<Arc<Planes>>>,
}

impl InnerRenderer {
    fn listed(&self, outer: &Planes) -> Arc<Planes> {
        let mut last = held(&self.listed);
        if let Some(planes) = &*last
            && planes.work == outer.work
            && planes.size() == outer.size()
        {
            return planes.clone();
        }
        let renderer = &self.renderer;
        let device = &renderer.pipelines.device;
        let (own, work) = (&self.planes, outer.work.clone());
        let planes = if own.size() == outer.size() {
            let textures = (own.escape.clone(), own.extra.clone());
            renderer.planes_over(device, textures, work, &renderer.no_lattice)
        } else {
            renderer.planes_with(device, outer.size(), true, work, &renderer.no_lattice)
        };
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
    escape: wgpu::TextureView,
    extra: Option<wgpu::TextureView>,
    colour_bind_group: wgpu::BindGroup,
    histogram_bind_group: wgpu::BindGroup,
    work_bind_group: wgpu::BindGroup,
    /// `Work` in `pixels.wgsl`.
    work: wgpu::Buffer,
    /// How many tiles `work` may list, if only those are left to iterate: see [`MandelbrotRenderer::leave_out_solid`].
    tiles: Option<u32>,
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
        self.work.size() >= work_size(self.size())
    }

    /// What is left to iterate.
    fn points(&self) -> Points {
        self.tiles.map_or(Points::All, |tiles| Points::Tiles(0, tiles))
    }

    fn size(&self) -> (u32, u32) {
        texture_size(self.escape.texture())
    }

    fn fit(&self, (width, height): (u32, u32), extra: bool) -> bool {
        self.size() == (width, height) && (self.extra.is_some() || !extra)
    }
}

pub struct Accumulation {
    subframe: wgpu::TextureView,
    bind_group: wgpu::BindGroup,
}

/// No panic leaves what these hold half changed.
fn held<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Pipelines that [`MandelbrotRenderer::precompile`] builds at a time.
#[cfg(not(target_arch = "wasm32"))]
const COMPILERS: usize = 4;

/// A device's pipelines. Each is built when it is first used, unless [`Self::compile`] or
/// [`MandelbrotRenderer::precompile`] was sooner.
pub struct Pipelines {
    device: wgpu::Device,
    most_workgroups: u32,
    /// By [`File`].
    modules: [OnceLock<wgpu::ShaderModule>; 9],
    direct_layout: wgpu::BindGroupLayout,
    perturbation_layout: wgpu::BindGroupLayout,
    table_layout: wgpu::BindGroupLayout,
    starts_layout: wgpu::BindGroupLayout,
    work_layout: wgpu::BindGroupLayout,
    /// By [`Shader::all`].
    fractal: HashMap<Shader, OnceLock<wgpu::ComputePipeline>>,
    /// Those for one stripe density.
    dense: Mutex<HashMap<Shader, wgpu::ComputePipeline>>,
    /// Those that are built in the background now.
    coming: Mutex<HashSet<Shader>>,
    /// Those for the last frame's density that a page has yet to compile.
    #[cfg(target_arch = "wasm32")]
    wanted: Mutex<Vec<Shader>>,
    carry_layout: wgpu::BindGroupLayout,
    carry: OnceLock<wgpu::ComputePipeline>,
    solid_layout: wgpu::BindGroupLayout,
    solid: OnceLock<wgpu::ComputePipeline>,
    count_layout: wgpu::BindGroupLayout,
    count: OnceLock<[wgpu::ComputePipeline; 2]>,
    average_layout: wgpu::BindGroupLayout,
    average: OnceLock<[wgpu::RenderPipeline; 2]>,
    colour_layout: wgpu::BindGroupLayout,
    colour: wgpu::RenderPipeline,
    blit_layout: wgpu::BindGroupLayout,
    blit_sampler: wgpu::Sampler,
    /// For the surface of the renderer that these were made for.
    blit: OnceLock<wgpu::RenderPipeline>,
}

impl Pipelines {
    // In a browser the pipelines aren't `Send`, and stay on one thread.
    #[cfg_attr(target_arch = "wasm32", allow(clippy::arc_with_non_send_sync))]
    pub fn new(device: &wgpu::Device) -> Arc<Self> {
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
        let blit_layout = fragment_layout(&[TEXTURE, SAMPLER]);
        let layout = |bindings: &[_]| layout(device, wgpu::ShaderStages::COMPUTE, bindings);
        Arc::new(Self {
            device: device.clone(),
            most_workgroups: most_workgroups(&device.adapter_info().name),
            modules: Default::default(),
            // The larger of the two that use it.
            direct_layout: layout(&[uniform::<ReturnParams>()]),
            perturbation_layout: layout(&[uniform::<PerturbationParams>(), STORAGE, STORAGE, STORAGE, STORAGE]),
            table_layout: layout(&[STORAGE]),
            // The head starts, then an inner view's planes, or a `Map` and the black areas.
            starts_layout: layout(&[PLANE, PLANE, PLANE]),
            work_layout: layout(&[
                uniform::<RegionUniforms>(),
                WRITABLE,
                plane_out(ESCAPE_FORMAT),
                plane_out(EXTRA_FORMAT),
                uniform::<[f32; MOST_LINES]>(),
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: SETTINGS_SIZE,
                },
            ]),
            carry_layout: layout(&lattice::carry_layout()),
            carry: OnceLock::new(),
            fractal: Shader::all().map(|shader| (shader, OnceLock::new())).collect(),
            dense: Mutex::default(),
            coming: Mutex::default(),
            #[cfg(target_arch = "wasm32")]
            wanted: Mutex::default(),
            solid_layout: layout(&[TEXTURE, WRITABLE, plane_out(ESCAPE_FORMAT)]),
            solid: OnceLock::new(),
            count_layout: layout(&[PLANE, WRITABLE]),
            count: OnceLock::new(),
            average_layout: fragment_layout(&[uniform::<f32>(), TEXTURE, WRITABLE, STORAGE, STORAGE]),
            average: OnceLock::new(),
            colour: fullscreen_pipeline(device, &colour_module, "fs_colour", &colour_layout, FRACTAL_FORMAT),
            colour_layout,
            blit: OnceLock::new(),
            blit_layout,
            blit_sampler: device.create_sampler(&wgpu::SamplerDescriptor {
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
        })
    }

    /// What most views need, for a page to await before its first frame. Asks for all at once, as Chrome compiles them
    /// on many threads. Calls `progress` with how many are done, and of how many. The rest is for
    /// [`MandelbrotRenderer::compile_another`].
    #[cfg(target_arch = "wasm32")]
    pub async fn compile(&self, mut progress: impl FnMut(usize, usize)) {
        (self.average(), self.carry(), self.solid(), self.count());
        let coming: Vec<_> = Shader::all()
            .take(Shader::FIRST)
            .map(|shader| {
                (
                    shader,
                    crate::compile::compute_pipeline(&self.device, move || self.build(shader)),
                )
            })
            .collect();
        let all = coming.len();
        progress(0, all);
        for (i, (shader, pipeline)) in coming.into_iter().enumerate() {
            let _ = self.fractal[&shader].set(pipeline.await);
            progress(i + 1, all);
        }
    }

    fn blit(&self, surface_format: wgpu::TextureFormat) -> &wgpu::RenderPipeline {
        self.blit.get_or_init(|| {
            let source = shader_source!("fullscreen.wgsl"; "blit.wgsl");
            let module = self.device.create_shader_module(source);
            // The blit samples in linear light, so a non-sRGB surface needs the
            // shader to encode.
            let entry = if surface_format.is_srgb() {
                "fs_main"
            } else {
                "fs_encode"
            };
            fullscreen_pipeline(&self.device, &module, entry, &self.blit_layout, surface_format)
        })
    }

    fn carry(&self) -> &wgpu::ComputePipeline {
        self.carry.get_or_init(|| {
            let module = self.device.create_shader_module(shader_source!("carry.wgsl"));
            compute_pipeline(&self.device, &module, "carry_over", &[Some(&self.carry_layout)], &[])
        })
    }

    fn solid(&self) -> &wgpu::ComputePipeline {
        self.solid.get_or_init(|| {
            let module = self.device.create_shader_module(shader_source!("solid.wgsl"));
            compute_pipeline(&self.device, &module, "solid", &[Some(&self.solid_layout)], &[])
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

    #[cfg(target_arch = "wasm32")]
    fn compile_in_background(self: &Arc<Self>, shader: Shader) {
        if !held(&self.coming).insert(shader) {
            return;
        }
        let pipelines = self.clone();
        wasm_bindgen_futures::spawn_local(async move {
            let build = || pipelines.build(shader);
            let pipeline = crate::compile::compute_pipeline(&pipelines.device, build).await;
            pipelines.keep(shader, pipeline);
        });
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn compile_in_background(self: &Arc<Self>, shader: Shader) {
        if held(&self.coming).insert(shader) {
            let pipelines = self.clone();
            std::thread::spawn(move || pipelines.keep(shader, pipelines.build(shader)));
        }
    }

    fn keep(&self, shader: Shader, pipeline: wgpu::ComputePipeline) {
        match self.fractal.get(&shader) {
            Some(place) => drop(place.set(pipeline)),
            None => drop(held(&self.dense).insert(shader, pipeline)),
        }
        held(&self.coming).remove(&shader);
    }

    /// A pipeline made for this stripe density, once it is built. Until then the one for any, which draws the same, but
    /// takes up to 1.8 times as long.
    fn fastest(self: &Arc<Self>, shader: Shader, density: u32) -> wgpu::ComputePipeline {
        if shader.striped {
            let own = Shader { density, ..shader };
            if let Some(pipeline) = held(&self.dense).get(&own) {
                return pipeline.clone();
            }
            self.want(own);
        }
        self.get(shader).clone()
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn want(self: &Arc<Self>, shader: Shader) {
        self.compile_in_background(shader);
    }

    /// Leaves it to [`MandelbrotRenderer::compile_another`].
    #[cfg(target_arch = "wasm32")]
    fn want(&self, shader: Shader) {
        let mut wanted = held(&self.wanted);
        // The density may be on its way elsewhere.
        wanted.retain(|other| other.density == shader.density);
        if !wanted.contains(&shader) && !held(&self.coming).contains(&shader) {
            wanted.push(shader);
        }
    }

    /// Whether [`Self::get`] returns at once. If not, a page has it soon.
    #[cfg(target_arch = "wasm32")]
    fn ready(self: &Arc<Self>, shader: Shader) -> bool {
        let ready = self.fractal[&shader].get().is_some();
        if !ready {
            self.compile_in_background(shader);
        }
        ready
    }

    fn get(&self, shader: Shader) -> &wgpu::ComputePipeline {
        self.fractal[&shader].get_or_init(|| self.build(shader))
    }

    fn build(&self, shader: Shader) -> wgpu::ComputePipeline {
        let module = self.modules[shader.file as usize].get_or_init(|| fractal_module(&self.device, shader.source()));
        let view = match shader.file {
            File::Direct | File::Returns | File::ReturnsNear | File::ReturnsJump => &self.direct_layout,
            _ => &self.perturbation_layout,
        };
        // Of the stripes, or of the jumps, which are never used together.
        let table = match shader.file {
            File::Direct | File::Returns => None,
            _ => Some(&self.table_layout),
        };
        let groups = [Some(view), table, Some(&self.work_layout), Some(&self.starts_layout)];
        let constants = [
            ("SHADED", shader.shaded as u8 as f64),
            ("STRIPED", shader.striped as u8 as f64),
            ("DENSITY", shader.density as f64),
        ];
        compute_pipeline(&self.device, module, "iterate", &groups, &constants)
    }
}

struct JumpBuffers {
    jumps: Weak<Jumps>,
    starts: Weak<Starts>,
    buffer: wgpu::Buffer,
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

/// `timestamps` for a pass that may not be the frame's first or last.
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

/// Rows of `across` items, 16 bytes to a texel.
fn texels<T: bytemuck::Pod>(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    across: usize,
    items: &[T],
) -> wgpu::TextureView {
    let row = across * size_of::<T>();
    let size = (row as u32 / 16, (items.len() / across) as u32);
    let usage = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST;
    let texture = texture(device, "texels", size, wgpu::TextureFormat::Rgba32Uint, usage);
    queue.write_texture(
        texture.as_image_copy(),
        bytemuck::cast_slice(items),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(row as u32),
            rows_per_image: None,
        },
        texture.size(),
    );
    texture.create_view(&Default::default())
}

/// What was last uploaded, and from what.
type LastTexture<T> = Mutex<Option<(Weak<T>, wgpu::TextureView)>>;

fn uploaded<T>(
    last: &LastTexture<T>,
    source: &Arc<T>,
    upload: impl FnOnce() -> wgpu::TextureView,
) -> wgpu::TextureView {
    let mut last = held(last);
    if let Some((of, view)) = &*last
        && Weak::as_ptr(of) == Arc::as_ptr(source)
    {
        return view.clone();
    }
    let view = upload();
    *last = Some((Arc::downgrade(source), view.clone()));
    view
}

/// Bound in place of an extra plane that the frame doesn't need.
fn no_extra(device: &wgpu::Device) -> wgpu::TextureView {
    let usage = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING;
    texture(device, "no extra plane", (1, 1), EXTRA_FORMAT, usage).create_view(&Default::default())
}

impl MandelbrotRenderer {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, surface_format: wgpu::TextureFormat) -> Self {
        let pipelines = Pipelines::new(device);
        pipelines.blit(surface_format);
        Self::with(device, queue, pipelines)
    }

    fn with(device: &wgpu::Device, queue: &wgpu::Queue, pipelines: Arc<Pipelines>) -> Self {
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
            &pipelines.table_layout,
            &[storage(device, queue, &[0; 4]).as_entire_binding()],
        );
        let params_buffer = uniform_buffer("direct uniforms", uniform_size::<ReturnParams>());

        Self {
            accumulate_params: uniform_buffer("accumulate uniforms", uniform_size::<f32>()),
            srgb_decode: storage(device, queue, bytemuck::cast_slice(srgb_decode_table())),
            accumulation: None,
            bind_group: bind_group(device, &pipelines.direct_layout, &[params_buffer.as_entire_binding()]),
            params_buffer,
            perturbation_params_buffer: uniform_buffer("perturbation uniforms", uniform_size::<PerturbationParams>()),
            region: uniform_buffer("region", uniform_size::<RegionUniforms>()),
            settings: uniform_buffer("settings", 2 * SETTINGS_APART),
            starts: Mutex::default(),
            jumps: Mutex::default(),
            strays: buffer(device, "strays", 4, Usage::COPY_SRC | Usage::COPY_DST),
            no_starts: texels(device, queue, TERMS + 2, &[[0u32; 4]; TERMS + 2]),
            no_black: texels(device, queue, 1, &[[0u32; 4]]),
            map: Mutex::default(),
            black: Mutex::default(),
            lines: uniform_buffer("lines", uniform_size::<[f32; MOST_LINES]>()),
            no_lattice: storage(device, queue, &NO_LATTICE.to_le_bytes()),
            lattice: None,
            pace: None,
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
            colour_params: uniform_buffer("colour uniforms", uniform_size::<ColourUniforms>()),
            no_extra: no_extra(device),
            offscreen: None,
            anchor: None,
            scratch: None,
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
                pipelines.solid();
                pipelines.count();
                let shaders = Mutex::new(Shader::all());
                let next = || held(&shaders).next();
                std::thread::scope(|scope| {
                    for _ in 0..COMPILERS {
                        scope.spawn(|| {
                            while let Some(shader) = next() {
                                pipelines.get(shader);
                            }
                        });
                    }
                });
            })
            .expect("a thread to build the pipelines on")
    }

    /// Has a page compile one more pipeline that a view may need later, unless one is under way. For when it has nothing
    /// to draw, as Firefox draws nothing meanwhile. Returns whether to call it again.
    #[cfg(target_arch = "wasm32")]
    pub fn compile_another(&self) -> bool {
        let pipelines = &self.pipelines;
        if !held(&pipelines.coming).is_empty() {
            return true;
        }
        let wanted = held(&pipelines.wanted).pop();
        let next = wanted.or_else(|| Shader::all().find(|shader| pipelines.fractal[shader].get().is_none()));
        if let Some(shader) = next {
            pipelines.compile_in_background(shader);
        }
        next.is_some()
    }

    /// Whether the pipelines for a frame are compiled. If not, they soon are.
    #[cfg(target_arch = "wasm32")]
    fn ready(&self, uniforms: &Uniforms) -> bool {
        let inner = uniforms.inner.as_ref().is_none_or(|inner| self.ready(&inner.view));
        // Asks for all of them, even if the first isn't.
        uniforms
            .variant
            .passes()
            .fold(inner, |ready, variant| self.pipelines.ready(variant.shader()) && ready)
    }

    /// Frees the points kept for moving frames.
    fn drop_lattice(&mut self) {
        self.lattice = None;
        if let Some(inner) = &mut self.inner {
            inner.listed = Mutex::default();
        }
    }

    /// What a frame that can reuse points needs. One whose histogram has to be counted can't.
    fn reuses<'a>(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, frame: &'a Frame) -> Option<&'a Kind> {
        let kind = frame.moving.as_ref()?;
        let kept = |mode| self.histogram.keeps(device, queue, mode);
        frame.colour.histogram.is_none_or(kept).then_some(kind)
    }

    /// How long an exact frame of this size takes, in milliseconds, if it is like the last one timed. Zero until then, or
    /// if the device can't tell.
    pub fn exact_ms(&self, size: (u32, u32)) -> f64 {
        self.exact_ms * area(size)
    }

    fn exact_took(&mut self, ms: f64, size: (u32, u32)) {
        self.exact_ms = ms / area(size);
    }

    #[cfg(any(test, feature = "testing"))]
    pub fn set_exact_ms(&mut self, ms: f64, size: (u32, u32)) {
        self.exact_took(ms, size);
        self.pace = None;
    }

    /// The points that a moving frame iterated.
    pub fn moving_points(&self) -> Option<usize> {
        self.lattice.as_ref().map(|lattice| lattice.new_points)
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
        self.sync_loops(device, queue, mandelbrot)
    }

    fn sync_loops(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, mandelbrot: &Mandelbrot) -> bool {
        let Some(orbit) = mandelbrot.active_orbit() else {
            // Zooming out keeps the orbit for later, so wait until nobody holds
            // it.
            if self
                .perturbation
                .as_ref()
                .is_some_and(|buffers| buffers.values.strong_count() == 0)
            {
                (self.perturbation, self.stripes, self.inner) = (None, None, None);
                self.jumps = Mutex::default();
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
        let mut own = self.inner.take().unwrap_or_else(|| {
            let renderer = Self {
                lines: self.lines.clone(),
                ..Self::with(device, queue, self.pipelines.clone())
            };
            Box::new(InnerRenderer {
                planes: Arc::new(renderer.planes(device, size, true)),
                renderer,
                listed: Mutex::default(),
            })
        });
        if !own.planes.fit(size, true) {
            own.planes = Arc::new(own.renderer.planes(device, size, true));
        }
        let synced = own.renderer.sync_loops(device, queue, &inner.view);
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
            bind_group: bind_group(device, &self.pipelines.table_layout, &[buffer.as_entire_binding()]),
        });
    }

    fn upload_orbit(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, orbit: &Arc<ReferenceOrbit>) -> bool {
        if let Some(buffers) = &self.perturbation
            && Weak::as_ptr(&buffers.source) == Arc::as_ptr(orbit)
        {
            return true;
        }
        let bla = &orbit.bla;
        // Views without a table can jump, which reads the orbit's tails instead.
        let coefficients: &[u8] = match bla.levels() {
            0 => bytemuck::cast_slice(&orbit.tails),
            _ => bytemuck::cast_slice(bla.coefficients()),
        };
        let largest = (orbit.values.len() * size_of::<OrbitValue>())
            .max(coefficients.len())
            .max(size_of_val(bla.radii())) as u64;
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
        let bind_group = bind_group(
            device,
            &self.pipelines.perturbation_layout,
            &[
                self.perturbation_params_buffer.as_entire_binding(),
                values.as_entire_binding(),
                reference.as_entire_binding(),
                storage(device, queue, coefficients).as_entire_binding(),
                storage(device, queue, bytemuck::cast_slice(bla.radii())).as_entire_binding(),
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
        let work = buffer(
            device,
            "pixels taken",
            work_size(size).min(largest_binding(device)),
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
        let plane = |label, format| texture(device, label, size, format, usage).create_view(&Default::default());
        let escape = plane("escape plane", ESCAPE_FORMAT);
        let extra = extra.then(|| plane("extra plane", EXTRA_FORMAT));
        self.planes_over(device, (escape, extra), work, screen)
    }

    fn planes_over(
        &self,
        device: &wgpu::Device,
        (escape, extra): (wgpu::TextureView, Option<wgpu::TextureView>),
        work: wgpu::Buffer,
        screen: &wgpu::Buffer,
    ) -> Planes {
        let bound_extra = extra.as_ref().unwrap_or(&self.no_extra);
        let colour_bind_group = bind_group(
            device,
            &self.pipelines.colour_layout,
            &[
                self.colour_params.as_entire_binding(),
                self.palette.as_entire_binding(),
                self.srgb_encode.as_entire_binding(),
                wgpu::BindingResource::TextureView(&escape),
                wgpu::BindingResource::TextureView(bound_extra),
                self.histogram.table.as_entire_binding(),
                screen.as_entire_binding(),
            ],
        );
        let histogram_bind_group = bind_group(
            device,
            &self.pipelines.count_layout,
            &[
                wgpu::BindingResource::TextureView(&escape),
                self.histogram.counts.as_entire_binding(),
            ],
        );
        let work_bind_group = bind_group(
            device,
            &self.pipelines.work_layout,
            &[
                self.region.as_entire_binding(),
                work.as_entire_binding(),
                wgpu::BindingResource::TextureView(&escape),
                wgpu::BindingResource::TextureView(bound_extra),
                self.lines.as_entire_binding(),
                wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &self.settings,
                    offset: 0,
                    size: SETTINGS_SIZE,
                }),
            ],
        );
        Planes {
            escape,
            extra,
            colour_bind_group,
            histogram_bind_group,
            work_bind_group,
            work,
            tiles: None,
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

    /// Needs [`Self::sync`] first.
    fn iterate(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        planes: &Planes,
        uniforms: &Uniforms,
        points: Points,
        timestamps: Option<wgpu::ComputePassTimestampWrites>,
    ) {
        #[cfg(any(test, feature = "testing"))]
        self.iterations_drawn.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        debug_assert!(planes.extra.is_some() || !uniforms.extra(), "planes made for the frame");
        let device = &self.pipelines.device;
        let listed = match points {
            Points::All | Points::In(_) => 0,
            Points::Listed(_) => 1,
            Points::Tiles(..) => 2,
        };
        let region = match points {
            Points::All => Region::whole(planes.size().into()),
            Points::In(region) => region,
            Points::Listed(size) => Region::whole(size),
            Points::Tiles(..) => Region::whole(planes.size().into()),
        };
        let (first, tiles) = match points {
            Points::Tiles(first, tiles) => (first, tiles),
            _ => (0, 0),
        };
        let within = uniforms.inner.as_ref().map(|inner| {
            let own = self.inner.as_ref().expect("synced");
            let within = if listed > 0 {
                own.listed(planes)
            } else {
                own.planes.clone()
            };
            let first = part_of(&timestamps, true, false);
            own.renderer
                .iterate(queue, encoder, &within, &inner.view, points, first);
            within
        });
        let timestamps = part_of(&timestamps, within.is_none(), true);
        // The list was made before this.
        let from = if listed > 0 { 8 } else { 0 };
        encoder.clear_buffer(&planes.work, from, Some(WORK_HEADER - from));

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
        let parts = RegionUniforms { region, first, tiles };
        queue.write_buffer(&self.region, 0, bytemuck::bytes_of(&parts));
        let starts = match &uniforms.starts {
            Some(starts) => uploaded(&self.starts, starts, || {
                texels(device, queue, starts.across, &starts.tiles)
            }),
            None => self.no_starts.clone(),
        };
        let [first, second] = match (&uniforms.map, &within) {
            (Some(map), _) => [
                uploaded(&self.map, map, || texels(device, queue, WORDS_ACROSS, &map.words())),
                match &uniforms.black {
                    Some(black) => uploaded(&self.black, black, || texels(device, queue, black.across, &black.tiles)),
                    None => self.no_black.clone(),
                },
            ],
            (None, Some(within)) => [
                within.escape.clone(),
                within.extra.clone().expect("an inner view's planes have it"),
            ],
            (None, None) => [starts.clone(), starts.clone()],
        };
        let starts = [&starts, &first, &second].map(wgpu::BindingResource::TextureView);
        let starts = bind_group(device, &self.pipelines.starts_layout, &starts);
        let settings = Settings::of(&uniforms.variant, listed);
        for (at, strays) in [(0, 0), (SETTINGS_APART, 1)] {
            let settings = Settings { strays, ..settings };
            queue.write_buffer(&self.settings, at, bytemuck::bytes_of(&settings));
        }
        let mut passes: Vec<Variant> = uniforms.variant.passes().collect();
        if !planes.has_room_for_strays() {
            // The last one can draw any pixel.
            passes.drain(..passes.len() - 1);
        }
        for (i, &variant) in passes.iter().enumerate() {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: part_of(&timestamps, i == 0, i + 1 == passes.len()),
            });
            pass.set_pipeline(&self.pipelines.fastest(variant.shader(), uniforms.density()));
            pass.set_bind_group(0, view, &[]);
            if let Some(table) = jumps.as_ref().filter(|_| variant.reads_jumps()).or(stripes) {
                pass.set_bind_group(1, table, &[]);
            }
            let strays = i > 0;
            pass.set_bind_group(2, &planes.work_bind_group, &[strays as u32 * SETTINGS_APART as u32]);
            pass.set_bind_group(3, &starts, &[]);
            let workgroups = match points {
                Points::Tiles(..) => tiles,
                _ => (region.width * region.height).div_ceil(WORKGROUP),
            };
            pass.dispatch_workgroups(workgroups.min(self.pipelines.most_workgroups), 1, 1);
            drop(pass);
            // The strays are taken from the start.
            encoder.clear_buffer(&planes.work, 0, Some(4));
            if !strays {
                // They end where this pass left off. A buffer can't be copied to itself.
                encoder.copy_buffer_to_buffer(&planes.work, 8, &self.strays, 0, 4);
                encoder.copy_buffer_to_buffer(&self.strays, 0, &planes.work, 12, 4);
            }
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
        let device = &self.pipelines.device;
        let ladder = ladder.map(Ladder::words).unwrap_or_default();
        let parts: [&[u8]; 3] = [
            bytemuck::cast_slice(&starts.cells),
            bytemuck::cast_slice(&starts.stripes),
            bytemuck::cast_slice(&ladder),
        ];
        let end = size_of_val(&jumps.words[..]) as u64;
        let size = end + parts.iter().map(|part| part.len() as u64).sum::<u64>();
        let mut last = held(&self.jumps);
        let mut buffers = last
            .take()
            .filter(|last| size <= last.buffer.size())
            .unwrap_or_else(|| {
                let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
                let buffer = buffer(device, "jumps", size, usage);
                JumpBuffers {
                    jumps: Weak::new(),
                    starts: Weak::new(),
                    bind_group: bind_group(device, &self.pipelines.table_layout, &[buffer.as_entire_binding()]),
                    buffer,
                }
            });
        let new_table = Weak::as_ptr(&buffers.jumps) != Arc::as_ptr(jumps);
        if new_table {
            queue.write_buffer(&buffers.buffer, 0, bytemuck::cast_slice(&jumps.words));
            buffers.jumps = Arc::downgrade(jumps);
        }
        if new_table || Weak::as_ptr(&buffers.starts) != Arc::as_ptr(starts) {
            let mut at = end;
            for part in parts {
                queue.write_buffer(&buffers.buffer, at, part);
                at += part.len() as u64;
            }
            buffers.starts = Arc::downgrade(starts);
        }
        let group = buffers.bind_group.clone();
        *last = Some(buffers);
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
            &self.pipelines.colour,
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
        // The planes stay borrowed while the pass is recorded, so the clock is taken out.
        let mut pace = self.pace.take_if(|_| lag && timer.is_none());
        let begins = match &mut pace {
            Some(pace) => pace.times(Timed::Frame(planes.size())),
            None => timer.map(GpuTimer::begins),
        };
        match colour
            .histogram
            .filter(|&mode| !self.histogram.keeps(device, queue, mode))
        {
            None => self.iterate(queue, encoder, planes, uniforms, planes.points(), begins),
            Some(mode) => {
                // Submitted before the colour pass, because the counts may have
                // to be read back first.
                let mut iteration = device.create_command_encoder(&Default::default());
                self.iterate(queue, &mut iteration, planes, uniforms, planes.points(), begins);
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
        )
        .create_view(&Default::default());
        let sums = buffer(device, "sums", sums_size(width, height), wgpu::BufferUsages::STORAGE);
        let bind_group = bind_group(
            device,
            &self.pipelines.average_layout,
            &[
                self.accumulate_params.as_entire_binding(),
                wgpu::BindingResource::TextureView(&subframe),
                sums.as_entire_binding(),
                self.srgb_decode.as_entire_binding(),
                self.srgb_encode.as_entire_binding(),
            ],
        );
        Some(Accumulation { subframe, bind_group })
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

    /// Leaves the black areas of the `plain` frame out of its subframes, to be drawn in `planes`.
    fn leave_out_solid(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        plain: &wgpu::TextureView,
        planes: &mut Planes,
    ) {
        let bindings = [
            wgpu::BindingResource::TextureView(plain),
            planes.work.as_entire_binding(),
            wgpu::BindingResource::TextureView(&planes.escape),
        ];
        let bind_group = bind_group(device, &self.pipelines.solid_layout, &bindings);
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.clear_buffer(&planes.work, 0, Some(WORK_HEADER));
        {
            let (width, height) = planes.size();
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(self.pipelines.solid());
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(width.div_ceil(64), height.div_ceil(64), 1);
        }
        queue.submit(std::iter::once(encoder.finish()));
        planes.tiles = Some(tiles_of(planes.size()));
    }

    /// Returns false if there is no frame yet or the device can't bind the
    /// sums.
    fn prepare_refinement(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, frame: &Frame) -> bool {
        let Some(size @ (width, height)) = self.offscreen.as_ref().map(|o| texture_size(o.view.texture())) else {
            return false;
        };
        if self
            .accumulation
            .as_ref()
            .is_none_or(|a| texture_size(a.subframe.texture()) != size)
        {
            self.accumulation = self.accumulation(device, width, height);
        }
        let scratch = self.scratch.take();
        let mut scratch = self.fitted(device, scratch, size, frame.uniforms.extra());
        // The plain frame is on show until the first subframe is added.
        if frame.index == 1 {
            scratch.tiles = None;
            if let Some(plain) = self.offscreen.as_ref().filter(|_| !frame.colour.ranks()) {
                self.leave_out_solid(device, queue, &plain.view, &mut scratch);
            }
        }
        self.scratch = Some(scratch);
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
            let plain = offscreen.view.texture();
            encoder.copy_texture_to_texture(
                plain.as_image_copy(),
                accumulation.subframe.texture().as_image_copy(),
                plain.size(),
            );
            self.add_subframe(queue, encoder, accumulation, &offscreen.view, 1, None);
        }
        self.colour(queue, encoder, scratch, &accumulation.subframe, colour, None);
        self.add_subframe(queue, encoder, accumulation, &offscreen.view, index + 1, None);
    }

    fn ensure_offscreen(&mut self, device: &wgpu::Device, size: (u32, u32)) {
        if self
            .offscreen
            .as_ref()
            .is_some_and(|offscreen| texture_size(offscreen.view.texture()) == size)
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
            &self.pipelines.blit_layout,
            &[
                wgpu::BindingResource::TextureView(&srgb_view),
                wgpu::BindingResource::Sampler(&self.pipelines.blit_sampler),
            ],
        );
        self.offscreen = Some(OffscreenTarget { view, bind_group });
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
        let results = self.pace.as_mut().map(|pace| pace.advance(device, encoder));
        for (ms, what) in results.into_iter().flatten() {
            match (what, &mut self.lattice) {
                (Timed::Frame(size), _) => self.exact_took(ms, size),
                (Timed::Points(points), Some(lattice)) => lattice.took(points, ms),
                (Timed::Points(_), None) => {}
            }
        }
        if let Some(kind) = self.reuses(device, queue, frame) {
            self.show_moving(device, queue, encoder, frame, kind, timer);
            return;
        }
        self.drop_lattice();
        if frame.index > 0 {
            if !self.prepare_refinement(device, queue, frame) {
                return;
            }
            let scratch = self.scratch.as_ref().expect("prepared");
            self.iterate(queue, encoder, scratch, uniforms, scratch.points(), None);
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
        let mut planes = self.planes(device, (width, height), uniforms(0).extra());
        let texture = texture(
            device,
            "image",
            (width, height),
            FRACTAL_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        );
        let view = texture.create_view(&Default::default());
        // One submission per subframe, because each one rewrites the uniforms.
        let target = accumulation.as_ref().map_or(&view, |a| &a.subframe);
        for index in 0..samples.max(1) {
            if index == 1 && !colour.ranks() {
                self.leave_out_solid(device, queue, target, &mut planes);
            }
            let mut encoder = device.create_command_encoder(&Default::default());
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
pub(crate) fn read_buffer<T>(device: &wgpu::Device, buffer: &wgpu::Buffer, read: impl FnOnce(&[u8]) -> T) -> T {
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
    /// For a window, which times its frames.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, surface_format: wgpu::TextureFormat) -> Self {
        let mut renderer = MandelbrotRenderer::new(device, queue, surface_format);
        renderer.pace = Pace::new(device, queue);
        Self::with(renderer, None)
    }

    fn with(renderer: MandelbrotRenderer, pieces: Option<Pieces>) -> Self {
        Self {
            renderer,
            frame: None,
            needs_render: false,
            timer: None,
            pieces,
        }
    }

    /// For web pages, which can't wait for the GPU: [`Self::draw`] draws a
    /// piece at a time, so keep calling it while [`Self::needs_render`] is set.
    /// `pipelines` should be compiled. `clock` returns milliseconds, from any origin.
    pub fn in_pieces(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        surface_format: wgpu::TextureFormat,
        pipelines: Arc<Pipelines>,
        clock: fn() -> f64,
    ) -> Self {
        pipelines.blit(surface_format);
        let renderer = MandelbrotRenderer::with(device, queue, pipelines);
        Self::with(renderer, Some(Pieces::new(clock)))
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
            let blit = self.renderer.pipelines.blit.get().expect("made with the renderer");
            pass.set_pipeline(blit);
            pass.set_bind_group(0, &offscreen.bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
    }

    pub fn shown(&self) -> Option<&wgpu::Texture> {
        self.renderer
            .offscreen
            .as_ref()
            .map(|offscreen| offscreen.view.texture())
    }

    #[cfg(any(test, feature = "testing"))]
    pub fn draw_once(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let mut encoder = device.create_command_encoder(&Default::default());
        self.draw(device, queue, &mut encoder);
        queue.submit(std::iter::once(encoder.finish()));
    }

    #[cfg(any(test, feature = "testing"))]
    pub fn drawn(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> Vec<u8> {
        self.draw_once(device, queue);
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
    /// Set if it reuses the last frame's points.
    moving: Option<Kind>,
}

impl Frame {
    /// The plain frame, from the view's [`Uniforms`] at the pixels' centres.
    pub fn plain(mandelbrot: &Mandelbrot, uniforms: Uniforms, colour: ColourParams) -> Self {
        Self {
            size: (mandelbrot.width as u32, mandelbrot.height as u32),
            place: mandelbrot.place(),
            uniforms,
            colour,
            index: 0,
            moving: None,
        }
    }

    pub fn of(mandelbrot: &Mandelbrot, colour: ColourParams, index: usize) -> Self {
        let uniforms = Uniforms::of(mandelbrot, subframe_offset(index));
        Self {
            index,
            ..Self::plain(mandelbrot, uniforms, colour)
        }
    }

    /// For a view that zooms or pans steadily: much faster, but only close to the exact frame, because it reuses the
    /// last one's points.
    pub fn moving(self, mandelbrot: &Mandelbrot) -> Self {
        Self {
            moving: Some(Kind::of(mandelbrot)),
            ..self
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{SMALL_BINDING, gpu, in_the_bulb, resources, run_kernel, seahorse, small_gpu, unbindable};
    use rsfractal_mandelbrot::antialias::SOLID_MARGIN;
    use rsfractal_mandelbrot::mandelbrot::{Coloring, DENSITY_RANGE, EscapeFrame, MIN_ZOOM, PIXEL_CENTRE, Rendering};
    use rsfractal_mandelbrot::nucleus::nucleus;
    use rsfractal_mandelbrot::perturbation::complex_from_f64;
    use rsfractal_mandelbrot::shading::Shading;
    use rsfractal_mandelbrot::testing::{Random, SEAHORSE, inside, minibrot, ready, tabled};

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
            self.iterate(queue, &mut encoder, &planes, &uniforms, Points::All, None);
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
                .map(|extra| bytemuck::cast_slice(&read_back(device, queue, extra.texture())).to_vec());
            Some(EscapeFrame {
                width: mandelbrot.width,
                height: mandelbrot.height,
                escape: bytemuck::cast_slice(&read_back(device, queue, planes.escape.texture())).to_vec(),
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

    fn built(renderer: &MandelbrotRenderer) -> HashSet<Shader> {
        let built = renderer
            .pipelines
            .fractal
            .iter()
            .filter(|(_, built)| built.get().is_some());
        built.map(|(shader, _)| *shader).collect()
    }

    /// Whether one of `drawn` was a deep view with this shading and stripes, whose table has exponents if `scaled`.
    fn perturbed(drawn: &HashSet<Variant>, scaled: bool, shaded: bool, striped: bool) -> bool {
        drawn.iter().any(|variant| {
            reads_exponents(variant) == Some(scaled) && (variant.shaded, variant.striped) == (shaded, striped)
        })
    }

    fn reads_exponents(variant: &Variant) -> Option<bool> {
        match variant.path {
            Loop::Direct | Loop::Returning { .. } => None,
            Loop::Perturbed { scale, .. } => Some(scale == Scale::Moving { scaled: true }),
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

    /// The variants that draw a view, and its inner ones.
    fn passes(uniforms: &Uniforms) -> HashSet<Variant> {
        let inner = uniforms.inner.iter().flat_map(|inner| passes(&inner.view));
        uniforms.variant.passes().chain(inner).collect()
    }

    fn needed(uniforms: &Uniforms) -> HashSet<Shader> {
        passes(uniforms).iter().map(Variant::shader).collect()
    }

    /// Every way to draw a view.
    fn every_variant() -> Vec<Variant> {
        let returns = [Returns::Alone, Returns::Near { jumping: None }]
            .into_iter()
            .chain([0, 3, 5].map(|shift| Returns::Jumping { shift }))
            .flat_map(|kind| {
                (2..=rsfractal_mandelbrot::returns::MOST as u8).map(move |degree| Loop::Returning { degree, kind })
            });
        let scales = [false, true]
            .into_iter()
            .flat_map(|on| [Scale::Fixed { tabled: on }, Scale::Moving { scaled: on }])
            .flat_map(|scale| [false, true].map(|interior| Loop::Perturbed { interior, scale }));
        let jumping = [0, 3, 5].map(|shift| Scale::Jumping { shift });
        let jumping = jumping.map(|scale| Loop::Perturbed { interior: false, scale });
        let alone = Loop::Perturbed {
            interior: false,
            scale: Scale::Alone,
        };
        let modes = [(false, false), (true, false), (false, true), (true, true)];
        let nested = |within, outside| Nesting { within, outside };
        let views = [Loop::Direct]
            .into_iter()
            .chain(scales)
            .chain(jumping)
            .flat_map(|path| {
                modes.map(|(shaded, striped)| Variant {
                    shaded,
                    striped,
                    ..Variant::plain(path)
                })
            });
        let plain = [false, true].map(|shaded| Variant {
            shaded,
            ..Variant::plain(alone)
        });
        let outside = jumping.into_iter().flat_map(|path| {
            [false, true].map(|shaded| Variant {
                shaded,
                nesting: nested(false, true),
                ..Variant::plain(path)
            })
        });
        let within = returns.chain(jumping).chain([alone]).map(|path| Variant {
            shaded: true,
            nesting: nested(true, false),
            ..Variant::plain(path)
        });
        views
            .chain(plain)
            .chain(outside)
            .chain(within)
            .flat_map(Variant::passes)
            .collect()
    }

    /// Every deep state, made to jump even where it doesn't pay.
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

    /// How many were taken, how many are listed, the strays and where they end.
    fn work_header(device: &wgpu::Device, queue: &wgpu::Queue, planes: &Planes) -> [u32; 4] {
        let usage = wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST;
        let staging = buffer(device, "work header", WORK_HEADER, usage);
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&planes.work, 0, &staging, 0, WORK_HEADER);
        queue.submit([encoder.finish()]);
        read_buffer(device, &staging, bytemuck::pod_read_unaligned)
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
                let header = work_header(&device, &queue, &planes);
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
        }
    }

    #[test]
    fn every_quality_and_colouring_draws_alike_on_both() {
        use Coloring::{LCH, Palette};
        use Mapping::{Budget, Cyclic, Linear};
        use Rendering::{Fast, Smooth};
        let (device, queue) = gpu();
        let shallow = seahorse(0.01, 96, 64, 500);
        let deep = seahorse(1e-20, 96, 64, 3000);
        let mut renderer = MandelbrotRenderer::new(&device, &queue, FRACTAL_FORMAT);
        let (sparse, dense) = (*DENSITY_RANGE.start(), *DENSITY_RANGE.end());
        for base in [shallow, deep] {
            for (coloring, palette, mapping, (exponent, density, phase), rendering) in [
                (LCH, 0, Budget, (0.5, 1.0, 0.0), Fast),
                (LCH, 0, Budget, (1.0, 1.0, 0.0), Smooth),
                (LCH, 0, Budget, (2.5, 1.0, 0.0), Fast),
                (Palette, 0, Budget, (1.0, 1.0, 0.0), Smooth),
                (Palette, 1, Budget, (0.7, 1.0, 0.0), Fast),
                (Palette, 2, Budget, (2.0, 1.0, 0.0), Smooth),
                (LCH, 0, Cyclic, (1.0, 1.0 / 24.0, 0.0), Smooth),
                (LCH, 0, Cyclic, (1.0, 0.5, 0.7), Fast),
                (LCH, 0, Cyclic, (1.0, sparse, 0.5), Smooth),
                (Palette, 1, Cyclic, (1.0, 2.0, 0.3), Smooth),
                (Palette, 2, Cyclic, (1.0, dense, 0.999), Fast),
            ] {
                let mut m = base.clone();
                (m.coloring, m.selected_palette, m.mapping) = (coloring, palette, mapping);
                (m.exponent, m.density, m.phase, m.rendering) = (exponent, density, phase, rendering);
                let case = format!("{coloring} {palette}, {mapping} {exponent} {density} {phase}, {rendering}");
                draws_alike(&mut renderer, &device, &queue, &m, &case);
            }
            for (coloring, palette, mapping, (period, phase), reverse, rendering) in [
                (Palette, 3, Cyclic, (64, 0.3), false, Smooth),
                (Palette, 3, Linear, (1, 0.0), false, Smooth),
                (Palette, 9, Linear, (7, 0.9), true, Fast),
                (Palette, 13, Linear, (1000, 0.5), false, Smooth),
                (Palette, 4, Linear, (64, 0.25), true, Smooth),
                (Palette, 14, Budget, (64, 0.0), true, Smooth),
                (Palette, 11, Cyclic, (64, 0.7), true, Fast),
                (LCH, 0, Linear, (33, 0.1), true, Smooth),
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
        let mut drawn = HashSet::new();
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
                drawn.insert(Variant::of(&m));
                let cpu = draws_alike(&mut renderer, &device, &queue, &m, &case);
                let plain = {
                    let mut plain = m.clone();
                    plain.stripes.enabled = false;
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
            assert!(perturbed(&drawn, scaled, shaded, true));
        }
    }

    /// [`Scale::Fixed`] must match the CPU, whose scale always moves.
    #[test]
    fn one_scale_draws_what_a_moving_one_does() {
        let (device, queue) = gpu();
        let mut paths = HashSet::new();
        let mut renderer = MandelbrotRenderer::new(&device, &queue, FRACTAL_FORMAT);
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
            let mut m = minibrot.clone();
            m.set_zoom(zoom);
            m.update_perturbation_state();
            m.keep_table();
            views.push((format!("a minibrot by i at {zoom:e}"), m));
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
                let case = format!("{name}, shaded {shaded}, striped {striped}");
                draws_alike(&mut renderer, &device, &queue, &m, &case);
            }
        }
        for path in [
            (false, Scale::Fixed { tabled: false }),
            (false, Scale::Fixed { tabled: true }),
            (true, Scale::Fixed { tabled: true }),
        ] {
            assert!(paths.contains(&path), "{path:?} of {paths:?}");
        }
        assert!(paths.iter().any(|(_, scale)| matches!(scale, Scale::Moving { .. })));
    }

    /// Zooms `m` in for some frames and returns the last, drawn moving, and the exact image.
    fn flown(
        resources: &mut FractalResources,
        (device, queue): (&wgpu::Device, &wgpu::Queue),
        m: &mut Mandelbrot,
        frames: usize,
    ) -> (Vec<u8>, Vec<u8>) {
        // Drops the points of the last flight.
        assert!(resources.renderer.sync(device, queue, m));
        resources.put(frame(m, 0));
        let mut shown = resources.drawn(device, queue);
        for _ in 0..frames {
            m.zoom_toward_offset((0.2 * m.zoom.x, -0.1 * m.zoom.y), 0.96);
            m.update_perturbation_state();
            assert!(resources.renderer.sync(device, queue, m));
            resources.put(frame(m, 0).moving(m));
            shown = resources.drawn(device, queue);
        }
        let exact = resources.renderer.render_to_image(device, queue, m).unwrap();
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
        let (device, queue) = gpu();
        let mut resources = resources(&device, &queue);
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
                let (shown, exact) = flown(&mut resources, (&device, &queue), &mut m, 40);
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
        for step in 0..80 {
            if step == 40 {
                m.max_iterations = 2000;
            }
            m.zoom_toward_offset((0.0, 0.0), 0.999);
            assert!(resources.renderer.sync(&device, &queue, &m));
            resources.put(frame(&m, 0).moving(&m));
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
            resources.put(frame(&m, 0).moving(&m));
            resources.drawn(&device, &queue);
            assert!(resources.renderer.moving_points().is_some());
        }
        resources.put(frame(&m, 0));
        assert!(resources.drawn(&device, &queue) == m.image(1));
        assert!(resources.renderer.moving_points().is_none());
    }

    #[test]
    fn precompiled_pipelines_fill_in_and_draw_alike() {
        let (device, queue) = gpu();
        let states = regression_states(48, 27);
        let (_, relief) = states.iter().find(|(name, _)| *name == "deep100_relief").unwrap();
        let mut renderer = MandelbrotRenderer::new(&device, &queue, FRACTAL_FORMAT);
        draws_alike(&mut renderer, &device, &queue, relief, "deep100_relief, built here");
        assert_eq!(built(&renderer), needed(&Uniforms::of(relief, PIXEL_CENTRE)));
        let pipelines = &renderer.pipelines;
        assert!(pipelines.average.get().is_none() && pipelines.count.get().is_none());
        let precompiling = renderer.precompile();
        draws_alike(&mut renderer, &device, &queue, relief, "deep100_relief, meanwhile");
        precompiling.join().unwrap();
        let every: HashSet<_> = Shader::all().collect();
        assert_eq!(
            (every.len(), Shader::all().count()),
            (21, 21),
            "a page has to compile them all"
        );
        assert_eq!(built(&renderer), every);
        let first: HashSet<_> = Shader::all().take(Shader::FIRST).collect();
        for zoom in [0.5, 1e-3, 1e-6, 1e-12, 1e-20] {
            let needed = needed(&Uniforms::of(&seahorse(zoom, 48, 27, 2000), PIXEL_CENTRE));
            assert!(needed.is_subset(&first), "{zoom:e} needs {needed:?}");
        }
        let pipelines = &renderer.pipelines;
        assert!(pipelines.average.get().is_some() && pipelines.count.get().is_some());
        assert!(every_variant().iter().all(|variant| every.contains(&variant.shader())));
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
                let needed = needed(&Uniforms::of(&m, PIXEL_CENTRE));
                assert!(needed.is_subset(&every), "{name}, stripes {stripes}, shaded {shaded}");
            }
        }
        for scaled in [false, true] {
            assert!(drawn.iter().any(|v| reads_exponents(v) == Some(scaled)));
        }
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
    fn stripes_of_any_density_draw_alike() {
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
            let what = format!("{name}, density {density}");
            draws_alike(&mut renderer, &device, &queue, &m, &format!("{what}, by any pipelines"));
            let pipelines = &renderer.pipelines;
            for variant in Variant::of(&m).passes() {
                let own = Shader {
                    density,
                    ..variant.shader()
                };
                pipelines.keep(own, pipelines.build(own));
            }
            draws_alike(&mut renderer, &device, &queue, &m, &what);
        }
    }

    /// Random inputs reach values that a small frame may not.
    #[test]
    fn the_stripe_arithmetic_is_the_cpus_on_the_gpu() {
        use rsfractal_mandelbrot::float::{fma, log2};
        use rsfractal_mandelbrot::stripes::{STRIPE_DENSITY_RANGE, StripeSetup, blend, stripe_average, stripe_term};
        let (device, queue) = gpu();
        let mut random = Random::new();
        let mut next = || random.unit();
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
        let mut drawn = HashSet::new();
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
                    drawn.insert(Variant::of(&m));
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
        assert!(perturbed(&drawn, true, true, false) && perturbed(&drawn, false, true, false));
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
            assert_eq!(reads_exponents(&Variant::of(&m)), Some(true));
            let coloured = (0..27)
                .flat_map(|y| (0..16).map(move |x| (y * 48 + x) * 4))
                .filter(|&i| drawn[i..i + 3] != [0, 0, 0])
                .count();
            assert!(coloured > 16 * 27 * 9 / 10, "{coloured} coloured");
        }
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
        for variant in every_variant() {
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

    /// By every kind of loop, at sizes that don't fill the last tiles, in one go and in pieces.
    #[test]
    fn subframes_leave_solid_black_out() {
        let (device, queue) = gpu();
        let size = (133, 75);
        let mut home = Mandelbrot::default();
        home.max_iterations = 300;
        let views = [
            ("home", home),
            ("minibrot", minibrot(SEAHORSE.into(), 1e-4, 6.5e-6, 300, size)),
            ("small minibrot", ready("minibrot60", size.0, size.1)),
            ("edge of a minibrot", ready("minibrot6_edge", size.0, size.1)),
        ];
        for (name, base) in views {
            for shaded in [false, true] {
                let mut m = base.clone();
                m.rendering = Rendering::Smooth;
                m.set_resolution(size.0, size.1);
                if shaded {
                    m.shading = both_shadings();
                }
                m.update_perturbation_state();
                let image = m.image(4);
                let plain = m.image(1);
                let black = |x: usize, y: usize| plain[4 * (y * size.0 + x)..][..3] == [0; 3];
                let solid = |x: usize, y: usize| {
                    let near =
                        |at: usize, end: usize| at.saturating_sub(SOLID_MARGIN)..(at + SOLID_MARGIN + 1).min(end);
                    near(y, size.1).all(|y| near(x, size.0).all(|x| black(x, y)))
                };
                let pixels = (0..size.1).flat_map(|y| (0..size.0).map(move |x| (x, y)));
                let open: HashSet<_> = pixels
                    .filter(|&(x, y)| !solid(x, y))
                    .map(|(x, y)| (x / 8, y / 8))
                    .collect();
                assert!(open.len() < tiles_of((size.0 as u32, size.1 as u32)) as usize);
                let mut renderer = MandelbrotRenderer::new(&device, &queue, FRACTAL_FORMAT);
                let whole = renderer.render_to_image_antialiased(&device, &queue, &m, 4).unwrap();
                assert!(image == whole, "{name}, shaded {shaded}");
                for mut resources in [resources(&device, &queue), in_pieces(&device, &queue)] {
                    // First another view, whose planes the next one's subframes get.
                    let other = seahorse(1e-3, size.0, size.1, 500);
                    for view in [&other, &m] {
                        assert!(resources.renderer.sync(&device, &queue, view));
                        for index in 0..4 {
                            resources.put(frame(view, index));
                            pieced(&mut resources, (&device, &queue));
                        }
                    }
                    let shown = read_back(&device, &queue, resources.shown().unwrap());
                    assert!(image == shown, "{name}, shaded {shaded}, in a window or page");
                    let [_, listed, ..] = work_header(&device, &queue, resources.renderer.scratch.as_ref().unwrap());
                    assert_eq!(listed as usize, open.len(), "{name}, shaded {shaded}");
                }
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
        let frame = Frame::of(&m, ColourParams::of(&m), 1);
        assert!(!renderer.prepare_refinement(&device, &queue, &frame));
        renderer.ensure_offscreen(&device, (200, 100));
        assert!(!renderer.prepare_refinement(&device, &queue, &frame));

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
        let frame = Frame::of(&m, ColourParams::of(&m), 1);
        assert!(m.antialiasing && renderer.prepare_refinement(&device, &queue, &frame));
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

    /// The frame, and how many pieces it took.
    fn pieced(resources: &mut FractalResources, (device, queue): (&wgpu::Device, &wgpu::Queue)) -> (Vec<u8>, usize) {
        assert!(resources.needs_render, "a frame was put up");
        let before = resources.renderer.iterations_drawn();
        loop {
            resources.draw_once(device, queue);
            if !resources.needs_render {
                let pieces = resources.renderer.iterations_drawn() - before;
                return (read_back(device, queue, resources.shown().unwrap()), pieces);
            }
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            std::thread::yield_now();
        }
    }

    /// Each piece takes 40 ms on this clock, the target, so its size never
    /// grows.
    fn steady() -> f64 {
        static TICKS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        40.0 * TICKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) as f64
    }

    fn in_pieces(device: &wgpu::Device, queue: &wgpu::Queue) -> FractalResources {
        FractalResources::in_pieces(device, queue, FRACTAL_FORMAT, Pipelines::new(device), steady)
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
        let mut resources =
            FractalResources::in_pieces(&device, &queue, FRACTAL_FORMAT, Pipelines::new(&device), quick);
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
        resources.draw_once(&device, &queue);
        assert_eq!(resources.renderer.iterations_drawn() - before, 8);
        assert!(resources.needs_render, "a frame of {} pieces", 960 * 540 / (1 << 15));
        let (drawn, _) = pieced(&mut resources, (&device, &queue));
        assert!(drawn == m.image(1));
        // Its subframe is known to be as quick, and isn't cut.
        resources.put(frame(&m, 1));
        assert_eq!(pieced(&mut resources, (&device, &queue)).1, 1);
        assert!(
            resources.renderer.exact_ms((960, 540)) < 11.0,
            "{}",
            resources.renderer.exact_ms((960, 540))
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
            for resources in [&mut window, &mut page] {
                assert!(resources.renderer.sync(&device, &queue, &m));
                resources.put(frame(&m, 0));
            }
            assert!(window.drawn(&device, &queue) == pieced(&mut page, (&device, &queue)).0);
            for step in 0..6 {
                m.zoom_toward(0.4, 0.6, 0.96);
                m.update_perturbation_state();
                for resources in [&mut window, &mut page] {
                    assert!(resources.renderer.sync(&device, &queue, &m));
                    resources.put(frame(&m, 0).moving(&m));
                }
                let windows = window.drawn(&device, &queue);
                assert!(windows == pieced(&mut page, (&device, &queue)).0, "{zoom}, step {step}");
                assert!(page.renderer.moving_points().is_some());
            }
            for resources in [&mut window, &mut page] {
                resources.put(frame(&m, 0));
            }
            assert!(pieced(&mut page, (&device, &queue)).0 == window.drawn(&device, &queue));
            assert!(page.renderer.moving_points().is_none(), "the points are freed");
        }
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
                resources.draw_once(&device, &queue);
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
        resources.draw_once(&device, &queue);
        assert!(resources.needs_render);
        let mut other = m.clone();
        other.set_resolution(40, 30);
        resources.upload(&device, &queue, (40, 30), &other.image(1));
        assert!(!resources.needs_render && resources.drawn(&device, &queue) == other.image(1));
    }
}
