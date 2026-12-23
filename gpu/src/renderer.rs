use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, Weak};
#[cfg(not(target_arch = "wasm32"))]
use std::thread::JoinHandle;

use rsfractal_mandelbrot::antialias::{resolve_scale, srgb_decode_table, subframe_offset};
use rsfractal_mandelbrot::histogram::{BINS, Bins, HistogramMode, HistogramState, QUANTILES, Quantiles};
use rsfractal_mandelbrot::la::PackedRow;
use rsfractal_mandelbrot::mandelbrot::{COLORING_LUT_SIZE, Coloring, Mandelbrot, Mapping, srgb_encode_table};
use rsfractal_mandelbrot::perturbation::{OrbitValue, ReferenceOrbit, fixed_scale};
use rsfractal_mandelbrot::series::TERMS;
use rsfractal_mandelbrot::stripes::{STRIPE_RUNS, StripeTable};

use wgpu::util::DeviceExt;

use crate::timer::GpuTimer;

mod pieces;

use pieces::Pieces;

/// The format every fractal target is rendered in — the offscreen texture, the
/// image a dump reads back, the CPU path's upload. Fixed rather than the
/// surface's, since only the blit writes to the surface: pixels are RGBA end to
/// end and nothing swaps channels for a BGRA swapchain.
///
/// Not an sRGB format, though the bytes are sRGB: the shaders encode them
/// through the CPU's own table, where an sRGB target's hardware encode is off
/// by a code value for one input in seventy. The blit reads the same texture
/// through [`FRACTAL_VIEW_FORMAT`], to filter it in linear light.
pub const FRACTAL_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// How the blit sees the offscreen texture: as the sRGB it holds.
const FRACTAL_VIEW_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

/// What an iteration pipeline writes each pixel's escape into, for the colour
/// pass to read: its count and `|z|²` as bits, `Planes::escape` in
/// `common.wgsl`. Integer, so that no conversion touches a bit on the way.
const ESCAPE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg32Uint;

/// Where a frame that stripes or shades writes the rest: the stripe average,
/// the distance's log2 and the relief's normal, `Planes::extra`.
const EXTRA_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Uint;

/// The direct loop's uniforms: `Params` in `mandelbrot.wgsl`.
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct Params {
    /// First, since WGSL starts a struct in a uniform on 16 bytes.
    stripes: StripeParams,
    /// `c = pixel.x * step_x + pixel.y * step_y + origin`. Two step vectors
    /// rather than one, because a rotated view no longer moves along the axes.
    step_x: [f32; 2],
    step_y: [f32; 2],
    origin: [f32; 2],
    bailout: f32,
    max_iterations: u32,
    /// The distance estimate's scale and bias, as bits: all of the shading
    /// the loops need. Zero for a frame that does not shade.
    distance: [u32; 2],
}

/// The stripe average's constants for a frame, `Stripes` in `common.wgsl`:
/// [`StripeSetup`](rsfractal_mandelbrot::stripes::StripeSetup), as the CPU
/// uses it, but for the blend, which is the colour pass's. All zero while the
/// stripes are off, so a change to settings that are not drawn changes no
/// frame.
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

/// [`Params::distance`], for either loop's uniforms.
fn distance_of(mandelbrot: &Mandelbrot, viewport_width: f64) -> [u32; 2] {
    if !mandelbrot.shading.active() {
        return [0; 2];
    }
    let params = mandelbrot.shading_params(viewport_width);
    [params.scale as u32, params.bias.to_bits()]
}

/// The perturbation loop's uniforms: `PerturbationParams` in
/// `perturbation.wgsl`.
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct PerturbationParams {
    /// As [`Params::stripes`].
    stripes: StripeParams,
    /// The same map as [`Params`], carrying `d` pre-divided by the initial
    /// scale `2^scale_exponent` so every term stays of order one at any depth.
    d_step_x: [f32; 2],
    d_step_y: [f32; 2],
    d_origin: [f32; 2],
    bailout: f32,
    max_iterations: u32,
    /// The table's size: zero for an empty one, and the shader then takes
    /// every iteration exactly.
    bla_levels: u32,
    bla_level0: u32,
    scale_exponent: i32,
    /// As [`Params::distance`].
    distance: [u32; 2],
    /// Where the starts' first rows begin in the LA table's index:
    /// [`Starts::words`](rsfractal_mandelbrot::la::Starts::words).
    la_words: u32,
    /// The frame's head start, [`PerturbationBasis::start`], none where `skip`
    /// is zero.
    skip: u32,
    skip_exponent: i32,
    series: [[f32; 4]; TERMS],
}

/// The colour pass's uniforms: `Colour` in `colour.wgsl`.
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct ColourUniforms {
    exponent: f32,
    inverse_max_iterations: f32,
    /// Nonzero where the frame stripes: the extra plane holds the average,
    /// blended in by `blend`.
    striped: u32,
    blend: f32,
    /// [`Mandelbrot::shading_params`], as bits, with the scale and bias,
    /// which the loops took, zeroed. A mode of zero shades nothing.
    shading: [u32; 10],
}

/// What the colour pass colours a frame's planes with, beyond the palette
/// buffer. Everything here changes the colours alone, so a frame whose
/// uniforms are unchanged is recoloured from its planes, not iterated again.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColourParams {
    uniforms: ColourUniforms,
    /// How the table a frame is ranked by is kept, for [`Mapping::Histogram`]
    /// alone.
    histogram: Option<HistogramMode>,
}

impl ColourParams {
    pub fn of(mandelbrot: &Mandelbrot, viewport_width: u32) -> Self {
        let mut shading = mandelbrot.shading_params(viewport_width as f64).bits();
        (shading[1], shading[8]) = (0, 0);
        let stripes = mandelbrot.stripes.setup(mandelbrot.bailout);
        ColourParams {
            uniforms: ColourUniforms {
                exponent: mandelbrot.exponent,
                inverse_max_iterations: mandelbrot.inverse_max_iterations(),
                striped: stripes.is_some() as u32,
                blend: stripes.map_or(0.0, |setup| setup.blend),
                shading,
            },
            histogram: (mandelbrot.mapping == Mapping::Histogram).then_some(mandelbrot.histogram),
        }
    }

    /// These colours with the histogram's table kept as `mode` says, where
    /// the frame is ranked by one: Frozen while the flight flies.
    pub fn with_histogram(self, mode: HistogramMode) -> Self {
        Self {
            histogram: self.histogram.and(Some(mode)),
            ..self
        }
    }
}

/// A uniform struct is bound at the size WGSL rounds it up to, which is larger
/// than the bytes Rust packs the fields into. Only the trailing gap differs, so
/// a short write into a buffer of this size leaves nothing the shader reads.
const fn uniform_size<T>() -> u64 {
    (size_of::<T>() as u64).next_multiple_of(16)
}

// WGSL gives vec2f an alignment of 8, Rust gives [f32; 2] one of 4, and the two
// layouts agree only because every vec2f member lands on an 8-aligned offset.
// Inserting a scalar would silently desync the shader, so pin the offsets.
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
    assert!(size_of::<Params>() == 56);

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
    assert!(offset_of!(PerturbationParams, skip) == 72);
    assert!(offset_of!(PerturbationParams, skip_exponent) == 76);
    assert!(offset_of!(PerturbationParams, series) == 80);
    assert!(size_of::<PerturbationParams>() == 80 + 16 * TERMS);

    // The shading starts on 16 bytes, as a struct in a uniform does.
    assert!(offset_of!(ColourUniforms, shading) == 16);
    assert!(size_of::<ColourUniforms>() == 56);
};

impl Params {
    fn of(mandelbrot: &Mandelbrot, (width, height): (f64, f64), jitter: (f64, f64)) -> Self {
        // Shared with the CPU path, so the two cannot disagree about where a
        // pixel is or which way the view is turned.
        let basis = mandelbrot.jittered_view_basis(width, height, jitter);
        Params {
            stripes: StripeParams::of(mandelbrot),
            step_x: basis.step_x,
            step_y: basis.step_y,
            origin: basis.origin,
            bailout: mandelbrot.bailout,
            max_iterations: mandelbrot.max_iterations as u32,
            distance: distance_of(mandelbrot, width),
        }
    }
}

impl PerturbationParams {
    /// `orbit` is the view's active one.
    fn of(mandelbrot: &Mandelbrot, orbit: &ReferenceOrbit, (width, height): (f64, f64), jitter: (f64, f64)) -> Self {
        // Shared with the CPU path, so the two cannot disagree about where a
        // pixel is or how the correction is scaled.
        let basis = mandelbrot.jittered_perturbation_basis(width, height, jitter);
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
            distance: distance_of(mandelbrot, width),
            la_words: mandelbrot.linear_table().map_or(0, |table| table.starts.words() as u32),
            skip: basis.start.map_or(0, |start| start.skip as u32),
            skip_exponent: basis.start.map_or(0, |start| start.exponent),
            series: basis.start.map_or([[0.0; 4]; TERMS], |start| start.terms),
        }
    }
}

#[derive(Clone, Copy)]
enum LoopParams {
    Direct(Params),
    Perturbation(PerturbationParams),
}

/// What one draw's escapes are iterated from: a function of the view alone,
/// whatever the GPU holds of it.
#[derive(Clone, Copy)]
pub struct Uniforms {
    variant: Variant,
    params: LoopParams,
}

impl Uniforms {
    /// For drawing `mandelbrot` on a `width × height` target, every pixel
    /// sampled `jitter` pixels from its centre.
    pub fn of(mandelbrot: &Mandelbrot, (width, height): (u32, u32), jitter: (f64, f64)) -> Self {
        let size = (width as f64, height as f64);
        Self {
            variant: Variant::of(mandelbrot),
            params: match mandelbrot.active_orbit() {
                Some(orbit) => LoopParams::Perturbation(PerturbationParams::of(mandelbrot, orbit, size, jitter)),
                None => LoopParams::Direct(Params::of(mandelbrot, size, jitter)),
            },
        }
    }

    fn bytes(&self) -> &[u8] {
        match &self.params {
            LoopParams::Direct(params) => bytemuck::bytes_of(params),
            LoopParams::Perturbation(params) => bytemuck::bytes_of(params),
        }
    }

    /// Whether it is iterated around a reference.
    #[cfg(any(test, feature = "testing"))]
    pub fn perturbed(&self) -> bool {
        matches!(self.params, LoopParams::Perturbation(_))
    }

    /// The budget: the most iterations a pixel of the frame takes.
    fn max_iterations(&self) -> u32 {
        match &self.params {
            LoopParams::Direct(params) => params.max_iterations,
            LoopParams::Perturbation(params) => params.max_iterations,
        }
    }

    /// Whether the frame writes the extra plane as well as the escape plane.
    pub fn extra(&self) -> bool {
        self.variant.extra()
    }
}

/// Bitwise, as the GPU would see them: equal uniforms draw the same image.
impl PartialEq for Uniforms {
    fn eq(&self, other: &Self) -> bool {
        self.variant == other.variant && self.bytes() == other.bytes()
    }
}

/// Which of the iteration pipelines draws a frame: its loop, and what that
/// carries. Each is a pipeline of its own rather than a branch in one, so that
/// a frame pays for nothing it does not draw.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Variant {
    path: Loop,
    /// Carries `∂z/∂c`, for the shading.
    shaded: bool,
    /// Sums the stripe average, and binds its table: compiled with
    /// `stripes.wgsl` where the others are with `no_stripes.wgsl`.
    striped: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Loop {
    Direct,
    Perturbed {
        /// Watches each pixel for settling inside the set, as the CPU does:
        /// [`ReferenceOrbit::watches_interior`].
        interior: bool,
        scale: Scale,
    },
}

/// How the perturbation loop holds the scale `S` of its correction, `S·w`.
/// Every one draws the same bits: each leaves out what its views never need.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Scale {
    /// It follows the correction, as the CPU's loop has it, at any depth.
    Moving {
        /// Reads runs stored over an exponent, for a table that has any:
        /// [`BlaTable::scaled`](rsfractal_mandelbrot::perturbation::BlaTable::scaled).
        scaled: bool,
    },
    /// As `Moving`, `scaled`, taking rows of the LA table too:
    /// [`Mandelbrot::linear_table`].
    Rows,
    /// One holds for the whole of every pixel: [`fixed_scale`].
    Fixed {
        /// Looks runs up, for a table that has any.
        tabled: bool,
    },
}

impl Variant {
    fn of(mandelbrot: &Mandelbrot) -> Self {
        Self {
            path: mandelbrot.active_orbit().map_or(Loop::Direct, |orbit| Loop::Perturbed {
                interior: orbit.watches_interior(),
                scale: {
                    let size = (mandelbrot.width as f64, mandelbrot.height as f64);
                    let exponent = mandelbrot.perturbation_basis(size.0, size.1).scale_exponent;
                    let scaled = orbit.bla.scaled();
                    if mandelbrot.linear_table().is_some() {
                        Scale::Rows
                    } else if !scaled && fixed_scale(exponent, mandelbrot.bailout) {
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
        }
    }

    /// Every one there is, in the order a session is likely to want them
    /// precompiled: its first frame, direct and plain, builds its own meanwhile.
    #[cfg(not(target_arch = "wasm32"))]
    fn all() -> impl Iterator<Item = Self> {
        let perturbed = |interior, scale| Loop::Perturbed { interior, scale };
        // In the order a zoom in comes to them.
        let [untabled, tabled] = [false, true].map(|tabled| Scale::Fixed { tabled });
        let [plain, scaled] = [false, true].map(|scaled| Scale::Moving { scaled });
        let paths = [
            perturbed(false, untabled),
            perturbed(false, tabled),
            Loop::Direct,
            perturbed(true, untabled),
            perturbed(true, tabled),
            perturbed(false, scaled),
            perturbed(false, plain),
            perturbed(false, Scale::Rows),
            perturbed(true, scaled),
            perturbed(true, plain),
            perturbed(true, Scale::Rows),
        ];
        [(false, false), (true, false), (false, true), (true, true)]
            .into_iter()
            .flat_map(move |(shaded, striped)| paths.map(|path| Self { path, shaded, striped }))
            // A striped frame takes no rows.
            .filter(|variant| !(variant.striped && matches!(variant.path, Loop::Perturbed { scale: Scale::Rows, .. })))
    }

    /// Whether it writes the extra plane as well as the escape plane.
    fn extra(&self) -> bool {
        self.shaded || self.striped
    }

    /// The overridable constants that make it of its shader: what it carries,
    /// and what its loop never needs, compiled out. See each in the shaders.
    fn constants(&self) -> Vec<(&'static str, f64)> {
        let mut constants = vec![("EXTRA", self.extra()), ("SHADED", self.shaded)];
        if let Loop::Perturbed { interior, scale } = self.path {
            constants.extend([
                ("WATCHED", interior),
                (
                    "SCALED_RUNS",
                    matches!(scale, Scale::Moving { scaled: true } | Scale::Rows),
                ),
                ("ROWS", scale == Scale::Rows),
                ("FIXED_SCALE", matches!(scale, Scale::Fixed { .. })),
                ("TABLED", scale != Scale::Fixed { tabled: false }),
            ]);
        }
        constants
            .into_iter()
            .map(|(name, on)| (name, on as u8 as f64))
            .collect()
    }
}

/// Every render pipeline draws a full-screen triangle with identical
/// fixed-function state, replacing what its target holds; only the shader, its
/// bind group layout and the target's format differ.
fn fullscreen_pipeline(
    device: &wgpu::Device,
    module: &wgpu::ShaderModule,
    fragment_entry: &str,
    bind_group_layout: &wgpu::BindGroupLayout,
    texture_format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(bind_group_layout)],
        immediate_size: 0,
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: None,
        layout: Some(&layout),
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
            targets: &[Some(wgpu::ColorTargetState {
                format: texture_format,
                blend: Some(wgpu::BlendState {
                    color: wgpu::BlendComponent::REPLACE,
                    alpha: wgpu::BlendComponent::REPLACE,
                }),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        cache: None,
        multiview_mask: None,
    })
}

/// A shader over the planes: `common.wgsl`, which they all share, then whether
/// it stripes, `stripes.wgsl` or `no_stripes.wgsl`, and its own file.
macro_rules! shader_source {
    ($stripes:literal, $file:literal) => {
        wgpu::ShaderModuleDescriptor {
            label: Some($file),
            source: wgpu::ShaderSource::Wgsl(
                concat!(include_str!("common.wgsl"), include_str!($stripes), include_str!($file)).into(),
            ),
        }
    };
}

/// A fractal shader: [`shader_source`], with `pixels.wgsl`, which shares a
/// frame's pixels out, before its own file.
macro_rules! fractal_source {
    ($stripes:literal, $file:literal) => {
        wgpu::ShaderModuleDescriptor {
            label: Some($file),
            source: wgpu::ShaderSource::Wgsl(
                concat!(
                    include_str!("common.wgsl"),
                    include_str!($stripes),
                    include_str!("pixels.wgsl"),
                    include_str!($file)
                )
                .into(),
            ),
        }
    };
}

/// Compiles a fractal shader without the counter wgpu otherwise threads
/// through every loop to stop it running forever. The iteration loops are
/// nearly all these shaders do, and that counter cost 10-20% of a frame.
fn fractal_module(device: &wgpu::Device, desc: wgpu::ShaderModuleDescriptor) -> wgpu::ShaderModule {
    let mut checks = wgpu::ShaderRuntimeChecks::checked();
    checks.force_loop_bounding = false;
    // SAFETY: dropping the counter asks only that no loop in the shader can run
    // forever, and each in these shaders counts up to a bound it cannot pass.
    // A worker's outer loop, in either shader, takes a pixel whenever it has
    // none, and there are only so many to take (pixels.wgsl). With one, every
    // turn makes at least one pass of the loops inside it, which count up to
    // PASSES and TABLE_PASSES: a pinned pixel that comes off its pin before its
    // first pass makes that pass in the other loop. In mandelbrot.wgsl a pass
    // that does not finish the pixel adds one to `iterations`, up to
    // `max_iterations`. In perturbation.wgsl it adds `stride` to `n`: at least
    // one -- a run's or a row's length, or one for an exact or rescaled step --
    // and never past `cap - n`, so `n` cannot wrap; the interior watch and
    // `rescaled_step` are straight-line code inside that pass. `bla_lookup`
    // counts `level` up to `bla_levels`, and `climb` up to 64. The colouring in
    // common.wgsl has one loop, `stripe_term`'s, which counts `bit` up to six.
    // `degenerate_uniforms_still_finish` draws both with uniforms of NaN and
    // infinity. Bounds checks stay.
    unsafe { device.create_shader_module_trusted(desc, checks) }
}

/// Clears the target and draws one full-screen triangle through `pipeline`,
/// timing the pass when given `timestamps` to write.
fn draw_fullscreen(
    encoder: &mut wgpu::CommandEncoder,
    target: &wgpu::TextureView,
    pipeline: &wgpu::RenderPipeline,
    bind_group: &wgpu::BindGroup,
    timestamps: Option<wgpu::RenderPassTimestampWrites>,
) {
    let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: target,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                store: wgpu::StoreOp::Store,
            },
            depth_slice: None,
        })],
        timestamp_writes: timestamps,
        ..Default::default()
    });
    rpass.set_pipeline(pipeline);
    rpass.set_bind_group(0, bind_group, &[]);
    rpass.draw(0..3, 0..1);
}

/// Part of a frame, in pixels from its top left: `Region` in `pixels.wgsl`.
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct Region {
    x: u32,
    y: u32,
    width: u32,
    height: u32,
}

/// The invocations of an iteration shader's workgroup.
const WORKGROUP: u32 = 64;

/// The most workgroups an iteration pass is shared among. Enough workers to
/// fill a GPU however many it runs at once, some tens of thousands, and few
/// enough that each draws many pixels of a frame, which is what evens them out:
/// on an RTX 3060 128 took 1.4x the time, and 2048 the same.
const MOST_WORKGROUPS: u32 = 512;

fn uniform_entry(binding: u32, size: u64) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: wgpu::BufferSize::new(size),
        },
        count: None,
    }
}

fn texture_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

/// A plane the colour pass loads texels of, unfiltered.
fn plane_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Uint,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn sampler_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

fn storage_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// A storage buffer the fragment shader writes as well as reads.
fn writable_storage_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        ..storage_entry(binding)
    }
}

/// `entry` as a compute shader's.
fn in_compute(entry: wgpu::BindGroupLayoutEntry) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        visibility: wgpu::ShaderStages::COMPUTE,
        ..entry
    }
}

/// A plane an iteration shader stores texels of.
fn plane_out_entry(binding: u32, format: wgpu::TextureFormat) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    }
}

fn layout(device: &wgpu::Device, entries: &[wgpu::BindGroupLayoutEntry]) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries })
}

/// A bind group with `resources` at bindings 0, 1, 2, … in order.
fn bind_group(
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

/// What the palette buffer is written from: the colouring its table is baked
/// from, and the map ahead of the table, [`Mandelbrot::palette_map`]. Equal
/// keys, equal buffers.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct PaletteKey {
    table: (Coloring, usize, bool),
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

/// The palette buffer's map, ahead of the table, in bytes: two `vec4f`s'
/// worth, which is where WGSL starts the table after it.
const PALETTE_MAP_SIZE: u64 = size_of::<[u32; 8]>() as u64;

/// Fills the palette the shaders read: [`Mandelbrot::palette_map`], then
/// [`Mandelbrot::build_smooth_lut`], the CPU's own table in linear light,
/// interpolated in the shader as [`Mandelbrot::sample_lut`] interpolates it. A
/// filtering sampler would quantise the weight to seven bits. Rewritten in
/// place when the colouring changes, so nothing bound to it has to be rebuilt
/// — the table only when it is a different one, which a new density or phase
/// is not.
fn write_palette(queue: &wgpu::Queue, palette: &wgpu::Buffer, mandelbrot: &Mandelbrot, table: bool) {
    queue.write_buffer(palette, 0, bytemuck::cast_slice(&mandelbrot.palette_map()));
    if table {
        queue.write_buffer(
            palette,
            PALETTE_MAP_SIZE,
            bytemuck::cast_slice(&mandelbrot.build_smooth_lut()),
        );
    }
}

pub struct MandelbrotRenderer {
    /// What iterates the frames. Shared with the thread of
    /// [`Self::precompile`].
    pipelines: Arc<Pipelines>,
    palette: wgpu::Buffer,
    /// [`srgb_encode_table`], which never changes.
    srgb_encode: wgpu::Buffer,
    /// What the palette was written from, so [`Self::sync`] rewrites it only
    /// when that changes.
    palette_written: PaletteKey,
    params_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    perturbation_params_buffer: wgpu::Buffer,
    /// The part of the planes an iteration pass draws, a [`Region`], and the
    /// count of its pixels taken so far.
    region: wgpu::Buffer,
    taken: wgpu::Buffer,
    perturbation: Option<PerturbationBuffers>,
    /// The table of the frame being striped, [`Mandelbrot::stripe_table`].
    stripes: Option<StripeBuffers>,
    /// The colour pass, `colour.wgsl`: a frame's planes into its colours.
    colour_pipeline: wgpu::RenderPipeline,
    colour_layout: wgpu::BindGroupLayout,
    colour_params: wgpu::Buffer,
    /// What a colour pass, and an iteration pass, bind for the extra plane of
    /// a frame that has none: one texel, never read or written.
    no_extra: wgpu::TextureView,
    /// The histogram mapping's counts and table: see [`Histogram`].
    histogram: Histogram,
    // Render at logical resolution, then scale to surface
    offscreen: Option<OffscreenTarget>,
    /// The planes of the frame the offscreen target shows: what a change of
    /// colours alone is recoloured from. Made at its size, and kept until
    /// that changes.
    anchor: Option<Planes>,
    /// How the histogram's table was kept when it was last brought up to date
    /// with the anchor, if it has been since the anchor was iterated.
    counted: Option<HistogramMode>,
    /// The planes anti-aliasing's subframes after the first are iterated
    /// into, so that the anchor's survive them: made when a view is first
    /// refined.
    scratch: Option<Planes>,
    blit_pipeline: wgpu::RenderPipeline,
    blit_bind_group_layout: wgpu::BindGroupLayout,
    blit_sampler: wgpu::Sampler,
    /// Anti-aliasing's average, `accumulate.wgsl`: the pass that starts the
    /// sums from a first subframe and the one that adds each later one, both
    /// writing the mean so far into their target.
    accumulate_first: wgpu::RenderPipeline,
    accumulate_add: wgpu::RenderPipeline,
    accumulate_layout: wgpu::BindGroupLayout,
    /// The add pass's [`resolve_scale`].
    accumulate_params: wgpu::Buffer,
    /// [`srgb_decode_table`], which never changes.
    srgb_decode: wgpu::Buffer,
    /// The window's sums and subframe, made at its size when a still view is
    /// first refined, and kept until the size changes.
    accumulation: Option<Accumulation>,
    /// Iteration passes drawn, for the tests that a recolouring draws none.
    #[cfg(test)]
    iterations_drawn: std::sync::atomic::AtomicUsize,
}

/// A frame's escapes, as the iteration pipelines write them for the colour
/// pass: [`ESCAPE_FORMAT`] and, for a frame that stripes or shades,
/// [`EXTRA_FORMAT`], eight and sixteen bytes a pixel.
pub struct Planes {
    escape: wgpu::Texture,
    extra: Option<(wgpu::Texture, wgpu::TextureView)>,
    /// The colour pass's bindings, these planes among them.
    colour_bind_group: wgpu::BindGroup,
    /// The histogram's counting passes', the escape plane and the counts.
    histogram_bind_group: wgpu::BindGroup,
    /// The iteration passes', which write these planes: group 2 of both
    /// fractal shaders, `pixels.wgsl`.
    work_bind_group: wgpu::BindGroup,
}

/// [`Mapping::Histogram`] on the GPU: `histogram.wgsl` counts a frame's
/// escapes into bins, the CPU reads the counts back and works out the table
/// the colour pass ranks by, [`Quantiles`], kept across frames as the
/// [`HistogramMode`] says. Read back rather than worked out on the GPU too,
/// at the cost of waiting for the frame's iteration: the table is then the
/// CPU's own, to the bit, from counts that are exact in any order.
///
/// Only Live has to wait, since its frame is ranked by its own counts, and in
/// the window it does not: the frame is coloured at once by the table as it
/// is, the last frame's, and recoloured from its planes by its own once its
/// counts are back, which costs a colour pass (see [`Self::lags`]). A
/// Smoothed frame is ranked by the table as it was, its counts blended in
/// when the next frame is drawn: they are back by then, so neither waits, and
/// a table with a half-life of eight frames moves one frame later. Frozen
/// counts only the frame that makes its table. A dump, and the first frame
/// with no table yet, wait.
struct Histogram {
    range: wgpu::ComputePipeline,
    count: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    /// `!lo`, `hi` and the bins, as the passes count them.
    counts: wgpu::Buffer,
    readback: wgpu::Buffer,
    /// The table the colour pass reads, [`Quantiles::words`].
    table: wgpu::Buffer,
    state: HistogramState,
    /// The mode a frame was counted by whose counts are on their way back,
    /// not waited for, and their submission: blended in by [`Self::settle`]
    /// before anything else is counted or ranked by the table, or, for a Live
    /// frame, shown.
    pending: Option<(HistogramMode, wgpu::SubmissionIndex)>,
}

/// The counts' size in words: `!lo`, `hi`, the bins.
const COUNT_WORDS: usize = 2 + BINS;

impl Histogram {
    fn new(device: &wgpu::Device) -> Self {
        let layout = layout(
            device,
            &[in_compute(plane_entry(0)), in_compute(writable_storage_entry(1))],
        );
        let module = device.create_shader_module(shader_source!("no_stripes.wgsl", "histogram.wgsl"));
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = |entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let words = |label, count: usize, usage| buffer(device, label, (count * size_of::<u32>()) as u64, usage);
        use wgpu::BufferUsages as Usage;
        Self {
            range: pipeline("range"),
            count: pipeline("count"),
            layout,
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

    /// Counts `planes`' escapes after what `encoder` holds, submitted with
    /// it, and copies the counts out for reading, once the counts on their
    /// way back before them are in the table; the submission. `arrived` is
    /// called once they can be read.
    fn send(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mut encoder: wgpu::CommandEncoder,
        planes: &Planes,
        arrived: impl FnOnce() + Send + 'static,
    ) -> wgpu::SubmissionIndex {
        self.settle(device, queue);
        encoder.clear_buffer(&self.counts, 0, None);
        {
            let (width, height) = planes.size();
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_bind_group(0, &planes.histogram_bind_group, &[]);
            for pipeline in [&self.range, &self.count] {
                pass.set_pipeline(pipeline);
                pass.dispatch_workgroups(width.div_ceil(16), height.div_ceil(16), 1);
            }
        }
        encoder.copy_buffer_to_buffer(&self.counts, 0, &self.readback, 0, None);
        let submission = queue.submit(std::iter::once(encoder.finish()));
        self.readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |_| arrived());
        submission
    }

    /// The counts [`Self::send`] sent in `submission`, waited for, and the
    /// table they make kept as `mode` says, written for the colour pass.
    fn receive(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mode: HistogramMode,
        submission: wgpu::SubmissionIndex,
    ) -> Bins {
        // That submission alone, not the frames queued after it.
        device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })
            .expect("the GPU finishes the counts");
        let slice = self.readback.slice(..);
        let bins = Bins::from_words(bytemuck::cast_slice(&slice.get_mapped_range().unwrap()));
        self.readback.unmap();
        if let Some(table) = self.state.update(Quantiles::of(&bins), mode) {
            queue.write_buffer(&self.table, 0, bytemuck::cast_slice(&table.words()));
        }
        bins
    }

    /// The counts on their way back, if any, into the table: the last
    /// frame's, which are back by the time the next is drawn.
    fn settle(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        if let Some((mode, submission)) = self.pending.take() {
            self.receive(device, queue, mode, submission);
        }
    }

    /// Whether a frame kept as `mode` says is ranked by the table as it is,
    /// any counts on their way back settled first: Frozen, with one made.
    fn keeps(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, mode: HistogramMode) -> bool {
        self.settle(device, queue);
        mode == HistogramMode::Frozen && self.state.table().is_some()
    }

    /// Whether the counts on their way back are a Live frame's: the frame on
    /// show, ranked by the table they replace, is not the frame they make.
    fn lags(&self) -> bool {
        matches!(self.pending, Some((HistogramMode::Live, _)))
    }

    /// The table as it is, written for the colour pass again: after a dump,
    /// which ranked its image by tables of its own.
    fn restore(&self, queue: &wgpu::Queue) {
        if let Some(table) = self.state.table() {
            queue.write_buffer(&self.table, 0, bytemuck::cast_slice(&table.words()));
        }
    }
}

impl Planes {
    fn size(&self) -> (u32, u32) {
        (self.escape.width(), self.escape.height())
    }

    /// Whether these are `width × height`, with the extra plane if `extra`.
    fn fit(&self, (width, height): (u32, u32), extra: bool) -> bool {
        self.size() == (width, height) && (self.extra.is_some() || !extra)
    }
}

/// Where anti-aliased subframes are drawn and summed, at one size.
pub struct Accumulation {
    /// Each subframe in turn, drawn by the fractal pipelines as a frame is.
    subframe: wgpu::Texture,
    subframe_view: wgpu::TextureView,
    /// Three f32 sums a pixel, in linear light: twelve bytes a pixel, and a
    /// subframe's four besides.
    _sums: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

/// The iteration pipelines, each built when it is first wanted: where a frame
/// draws through it, or ahead of one by [`MandelbrotRenderer::precompile`].
struct Pipelines {
    device: wgpu::Device,
    /// The two fractal shaders, without the stripes and with them.
    modules: [[OnceLock<wgpu::ShaderModule>; 2]; 2],
    direct_layout: wgpu::BindGroupLayout,
    perturbation_layout: wgpu::BindGroupLayout,
    /// Group 1 of the striped perturbation pipelines: the stripe table.
    stripe_layout: wgpu::BindGroupLayout,
    /// Group 2 of them all: [`Planes::work_bind_group`].
    work_layout: wgpu::BindGroupLayout,
    built: Mutex<HashMap<Variant, wgpu::ComputePipeline>>,
}

impl Pipelines {
    fn new(device: &wgpu::Device) -> Self {
        Self {
            device: device.clone(),
            modules: Default::default(),
            direct_layout: layout(device, &[in_compute(uniform_entry(0, uniform_size::<Params>()))]),
            perturbation_layout: layout(
                device,
                &[
                    uniform_entry(0, uniform_size::<PerturbationParams>()),
                    storage_entry(1),
                    storage_entry(2),
                    storage_entry(3),
                    storage_entry(4),
                    storage_entry(5),
                    storage_entry(6),
                ]
                .map(in_compute),
            ),
            stripe_layout: layout(device, &[in_compute(storage_entry(0))]),
            work_layout: layout(
                device,
                &[
                    in_compute(uniform_entry(0, uniform_size::<Region>())),
                    in_compute(writable_storage_entry(1)),
                    plane_out_entry(2, ESCAPE_FORMAT),
                    plane_out_entry(3, EXTRA_FORMAT),
                ],
            ),
            built: Default::default(),
        }
    }

    /// `variant`'s pipeline, built here if it is not there yet: some 50 ms,
    /// unless Metal has its shader cached. Built with nothing locked, so that
    /// one being precompiled holds up no frame: a frame that wants the same one
    /// meanwhile builds its own, and the first there is kept.
    fn get(&self, variant: Variant) -> wgpu::ComputePipeline {
        let built = || self.built.lock().expect("nothing panics holding it");
        if let Some(pipeline) = built().get(&variant) {
            return pipeline.clone();
        }
        let pipeline = self.build(variant);
        built().entry(variant).or_insert(pipeline).clone()
    }

    fn build(&self, variant: Variant) -> wgpu::ComputePipeline {
        let perturbed = variant.path != Loop::Direct;
        let module = self.modules[perturbed as usize][variant.striped as usize].get_or_init(|| {
            let source = match (perturbed, variant.striped) {
                (false, false) => fractal_source!("no_stripes.wgsl", "mandelbrot.wgsl"),
                (false, true) => fractal_source!("stripes.wgsl", "mandelbrot.wgsl"),
                (true, false) => fractal_source!("no_stripes.wgsl", "perturbation.wgsl"),
                (true, true) => fractal_source!("stripes.wgsl", "perturbation.wgsl"),
            };
            fractal_module(&self.device, source)
        });
        let view = match perturbed {
            false => &self.direct_layout,
            true => &self.perturbation_layout,
        };
        // Only the perturbed loop takes runs, whose stripes the table has.
        let stripes = (perturbed && variant.striped).then_some(&self.stripe_layout);
        let layout = self.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(view), stripes, Some(&self.work_layout)],
            immediate_size: 0,
        });
        self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: Some(&layout),
            module,
            entry_point: Some("iterate"),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &variant.constants(),
                ..Default::default()
            },
            cache: None,
        })
    }
}

/// A row of the LA table as `Row` in `perturbation.wgsl` reads it.
fn row_words(row: &PackedRow) -> [u32; 12] {
    let [a_re, a_im] = row.a.map(f32::to_bits);
    let [b_re, b_im] = row.b.map(f32::to_bits);
    let (t, tc) = (row.t.to_bits(), row.tc.to_bits());
    let [a_exp, b_exp, t_exp, tc_exp] = [row.a_exp, row.b_exp, row.t_exp, row.tc_exp].map(|e| e as u32);
    [
        a_re,
        a_im,
        b_re,
        b_im,
        a_exp,
        b_exp,
        t,
        t_exp,
        tc,
        tc_exp,
        row.len,
        row.coarser,
    ]
}

/// The stripe table of the frame being drawn, [`Mandelbrot::stripe_table`].
struct StripeBuffers {
    /// Which table this is, held weakly like [`PerturbationBuffers::source`].
    source: Weak<StripeTable>,
    bind_group: wgpu::BindGroup,
}

/// The orbit and its BLA table, bound together by the perturbation pipeline.
struct PerturbationBuffers {
    /// What these were built from, so a repeat upload can be skipped. Weak, so
    /// an orbit the view has dropped is freed rather than kept for comparison —
    /// and its address, held, cannot be reused by the next one meanwhile.
    source: Weak<ReferenceOrbit>,
    /// The orbit's values alone: a table rebuilt for a wider view shares them,
    /// and keeps their buffers.
    values: Weak<Vec<OrbitValue>>,
    orbit: wgpu::Buffer,
    /// The same values whole, [`ReferenceOrbit::reference`].
    reference: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

struct OffscreenTarget {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    bind_group: wgpu::BindGroup,
    width: u32,
    height: u32,
}

/// A storage buffer holding `contents`. A zero-length storage buffer fails
/// validation; the shader guards both cases anyway — it rejects a reference
/// shorter than two entries, and an empty table reaches it as zero levels.
fn storage(device: &wgpu::Device, contents: &[u8]) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: if contents.is_empty() { &[0u8; 16] } else { contents },
        usage: wgpu::BufferUsages::STORAGE,
    })
}

/// The largest storage buffer `device` can bind, in bytes.
fn largest_binding(device: &wgpu::Device) -> u64 {
    let limits = device.limits();
    limits.max_storage_buffer_binding_size.min(limits.max_buffer_size)
}

/// An empty buffer of `size` bytes, for `usage`.
pub(crate) fn buffer(device: &wgpu::Device, label: &str, size: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage,
        mapped_at_creation: false,
    })
}

/// A `width × height` texture of `format`, for `usage`.
pub fn texture(
    device: &wgpu::Device,
    label: &str,
    (width, height): (u32, u32),
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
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
        view_formats: &[],
    })
}

impl MandelbrotRenderer {
    /// `surface_format` is the blit's target, the only one that is the window's.
    // A browser's pipelines stay on the thread that made them, and so does the
    // `Arc` there.
    #[cfg_attr(target_arch = "wasm32", allow(clippy::arc_with_non_send_sync))]
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mandelbrot: &Mandelbrot,
        surface_format: wgpu::TextureFormat,
    ) -> Self {
        use wgpu::BufferUsages as Usage;
        let uniform_buffer = |label, size| buffer(device, label, size, Usage::UNIFORM | Usage::COPY_DST);

        let palette = buffer(
            device,
            "palette",
            PALETTE_MAP_SIZE + (COLORING_LUT_SIZE * size_of::<[f32; 4]>()) as u64,
            Usage::STORAGE | Usage::COPY_DST,
        );
        write_palette(queue, &palette, mandelbrot, true);

        let pipelines = Pipelines::new(device);
        let params_buffer = uniform_buffer("direct uniforms", uniform_size::<Params>());

        let colour_layout = layout(
            device,
            &[
                uniform_entry(0, uniform_size::<ColourUniforms>()),
                storage_entry(1),
                storage_entry(2),
                plane_entry(3),
                plane_entry(4),
                storage_entry(5),
            ],
        );
        // Checked, unlike the loops' modules: its one loop, the histogram's
        // search, is ten steps.
        let colour_module = device.create_shader_module(shader_source!("no_stripes.wgsl", "colour.wgsl"));
        let colour_pipeline = fullscreen_pipeline(device, &colour_module, "fs_colour", &colour_layout, FRACTAL_FORMAT);
        let no_extra = texture(
            device,
            "no extra plane",
            (1, 1),
            EXTRA_FORMAT,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
        )
        .create_view(&Default::default());

        let blit_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let blit_bind_group_layout = layout(device, &[texture_entry(0), sampler_entry(1)]);
        let blit_module = device.create_shader_module(wgpu::include_wgsl!("blit.wgsl"));
        // The fractal is sampled in linear light; a linear surface needs it encoded.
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

        let accumulate_layout = layout(
            device,
            &[
                uniform_entry(0, uniform_size::<f32>()),
                texture_entry(1),
                writable_storage_entry(2),
                storage_entry(3),
                storage_entry(4),
            ],
        );
        let accumulate_module = device.create_shader_module(wgpu::include_wgsl!("accumulate.wgsl"));
        let accumulate =
            |entry: &str| fullscreen_pipeline(device, &accumulate_module, entry, &accumulate_layout, FRACTAL_FORMAT);

        Self {
            accumulate_first: accumulate("fs_first"),
            accumulate_add: accumulate("fs_add"),
            accumulate_layout,
            accumulate_params: uniform_buffer("accumulate uniforms", uniform_size::<f32>()),
            srgb_decode: storage(device, bytemuck::cast_slice(srgb_decode_table())),
            accumulation: None,
            bind_group: bind_group(device, &pipelines.direct_layout, &[params_buffer.as_entire_binding()]),
            params_buffer,
            perturbation_params_buffer: uniform_buffer("perturbation uniforms", uniform_size::<PerturbationParams>()),
            region: uniform_buffer("region", uniform_size::<Region>()),
            taken: buffer(
                device,
                "pixels taken",
                size_of::<u32>() as u64,
                Usage::STORAGE | Usage::COPY_DST,
            ),
            perturbation: None,
            stripes: None,
            pipelines: Arc::new(pipelines),
            palette,
            srgb_encode: storage(device, srgb_encode_table()),
            palette_written: PaletteKey::of(mandelbrot),
            colour_pipeline,
            colour_layout,
            colour_params: uniform_buffer("colour uniforms", uniform_size::<ColourUniforms>()),
            no_extra,
            histogram: Histogram::new(device),
            offscreen: None,
            anchor: None,
            counted: None,
            scratch: None,
            blit_pipeline,
            blit_bind_group_layout,
            blit_sampler,
            #[cfg(test)]
            iterations_drawn: Default::default(),
        }
    }

    /// Builds every iteration pipeline on a thread of its own, so that the
    /// first frame to want one need not wait while it is built. One that is
    /// not there yet is built by the frame, as it would be without this:
    /// nothing waits for the thread. Not in a browser, whose pipelines belong
    /// to the thread that made the device.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn precompile(&self) -> JoinHandle<()> {
        let pipelines = Arc::clone(&self.pipelines);
        std::thread::Builder::new()
            .name("pipelines".into())
            .spawn(move || {
                for variant in Variant::all() {
                    pipelines.get(variant);
                }
            })
            .expect("a thread to build the pipelines on")
    }

    /// Brings what the GPU holds up to date with `mandelbrot`: the palette when
    /// the colouring changed, and the reference orbit and the tables that go
    /// with it when a new one is active. Does nothing when nothing changed, so
    /// it is called every frame rather than on the changes a caller would have
    /// to spot.
    ///
    /// Whether the GPU then holds what drawing `mandelbrot` takes. It does not
    /// where a deep view's orbit or table is past what the device can bind:
    /// that view is left to the CPU.
    #[must_use]
    pub fn sync(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, mandelbrot: &Mandelbrot) -> bool {
        let palette = PaletteKey::of(mandelbrot);
        if palette != self.palette_written {
            write_palette(
                queue,
                &self.palette,
                mandelbrot,
                palette.table != self.palette_written.table,
            );
            self.palette_written = palette;
        }
        let Some(orbit) = mandelbrot.active_orbit() else {
            // A view merely zoomed out keeps its orbit, and these with it, to
            // come back to. One nobody holds any more is up to 184 MB.
            if self
                .perturbation
                .as_ref()
                .is_some_and(|buffers| buffers.values.strong_count() == 0)
            {
                (self.perturbation, self.stripes) = (None, None);
            }
            return true;
        };
        if !self.upload_orbit(device, orbit) {
            return false;
        }
        // Shorter than the orbit it was built from, so it fits where that does.
        if let Some(table) = mandelbrot.stripe_table() {
            self.upload_stripes(device, &table);
        }
        true
    }

    /// Uploads a stripe table, unless it is already resident.
    fn upload_stripes(&mut self, device: &wgpu::Device, table: &Arc<StripeTable>) {
        if let Some(buffers) = &self.stripes
            && Weak::as_ptr(&buffers.source) == Arc::as_ptr(table)
        {
            return;
        }
        debug_assert!(table.values().len() > STRIPE_RUNS);
        let buffer = storage(device, bytemuck::cast_slice(table.values()));
        self.stripes = Some(StripeBuffers {
            source: Arc::downgrade(table),
            bind_group: bind_group(device, &self.pipelines.stripe_layout, &[buffer.as_entire_binding()]),
        });
    }

    /// Uploads `orbit` and its BLA table, unless they are already resident.
    /// False, and nothing resident, where one of them is past what the device
    /// can bind.
    fn upload_orbit(&mut self, device: &wgpu::Device, orbit: &Arc<ReferenceOrbit>) -> bool {
        if let Some(buffers) = &self.perturbation
            && Weak::as_ptr(&buffers.source) == Arc::as_ptr(orbit)
        {
            return true;
        }
        let bla = &orbit.bla;
        // The LA table's, where the view takes its rows; otherwise one that is
        // never read, as a binding has to hold one.
        let (rows, starts) = match orbit.paying_rows() {
            Some(table) => (table.rows.iter().map(row_words).collect(), table.starts.packed()),
            None => (vec![[0; 12]], vec![[0; 4]]),
        };
        let largest = (orbit.values.len() * size_of::<OrbitValue>())
            .max(size_of_val(bla.coefficients()))
            .max(size_of_val(bla.radii()))
            .max(size_of_val(&rows[..])) as u64;
        // Taken rather than kept: a table the view no longer uses would draw
        // it wrongly.
        let resident = self.perturbation.take();
        if largest > largest_binding(device) {
            return false;
        }

        let (values, reference) = match resident {
            Some(buffers) if Weak::as_ptr(&buffers.values) == Arc::as_ptr(&orbit.values) => {
                (buffers.orbit, buffers.reference)
            }
            _ => (
                storage(device, bytemuck::cast_slice(&orbit.values)),
                storage(device, bytemuck::cast_slice(&orbit.reference)),
            ),
        };
        let bind_group = bind_group(
            device,
            &self.pipelines.perturbation_layout,
            &[
                self.perturbation_params_buffer.as_entire_binding(),
                values.as_entire_binding(),
                reference.as_entire_binding(),
                storage(device, bytemuck::cast_slice(bla.coefficients())).as_entire_binding(),
                storage(device, bytemuck::cast_slice(bla.radii())).as_entire_binding(),
                storage(device, bytemuck::cast_slice(&rows)).as_entire_binding(),
                storage(device, bytemuck::cast_slice(&starts)).as_entire_binding(),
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

    /// Planes for a `width × height` frame, the extra one too where `extra`.
    pub fn planes(&self, device: &wgpu::Device, (width, height): (u32, u32), extra: bool) -> Planes {
        let usage =
            wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC;
        let escape = texture(device, "escape plane", (width, height), ESCAPE_FORMAT, usage);
        let escape_view = escape.create_view(&Default::default());
        let extra = extra.then(|| {
            let extra = texture(device, "extra plane", (width, height), EXTRA_FORMAT, usage);
            let view = extra.create_view(&Default::default());
            (extra, view)
        });
        let colour_bind_group = bind_group(
            device,
            &self.colour_layout,
            &[
                self.colour_params.as_entire_binding(),
                self.palette.as_entire_binding(),
                self.srgb_encode.as_entire_binding(),
                wgpu::BindingResource::TextureView(&escape_view),
                wgpu::BindingResource::TextureView(extra.as_ref().map_or(&self.no_extra, |(_, view)| view)),
                self.histogram.table.as_entire_binding(),
            ],
        );
        let histogram_bind_group = bind_group(
            device,
            &self.histogram.layout,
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
                self.taken.as_entire_binding(),
                wgpu::BindingResource::TextureView(&escape_view),
                wgpu::BindingResource::TextureView(extra.as_ref().map_or(&self.no_extra, |(_, view)| view)),
            ],
        );
        Planes {
            escape,
            extra,
            colour_bind_group,
            histogram_bind_group,
            work_bind_group,
        }
    }

    /// `slot`'s planes, made again unless they already fit a `size` frame
    /// that writes the extra plane where `extra`.
    fn ensure_planes(&self, device: &wgpu::Device, slot: &mut Option<Planes>, size: (u32, u32), extra: bool) {
        if slot.as_ref().is_none_or(|planes| !planes.fit(size, extra)) {
            *slot = Some(self.planes(device, size, extra));
        }
    }

    /// Makes the anchor planes ones `uniforms`' frame of `size` can be iterated
    /// into, its escapes not counted yet.
    fn fit_anchor(&mut self, device: &wgpu::Device, size: (u32, u32), uniforms: &Uniforms) {
        let mut anchor = self.anchor.take();
        self.ensure_planes(device, &mut anchor, size, uniforms.extra());
        (self.anchor, self.counted) = (anchor, None);
    }

    /// The mode the escapes `content` is coloured from are still to be counted
    /// by, if they are: counted once a mode since they were iterated, and never
    /// for a subframe, which is ranked by its frame's table.
    fn uncounted(&self, content: &FrameContent) -> Option<HistogramMode> {
        match content {
            FrameContent::Gpu { colour, .. } | FrameContent::Recolour(colour) => colour.histogram,
            _ => None,
        }
        .filter(|&mode| self.counted != Some(mode))
    }

    /// Writes `uniforms` and iterates the pipeline they are for into `planes`,
    /// which must have the extra plane if the frame writes one: all of them, or
    /// `region` alone. Times the pass when given `timestamps` to write.
    /// [`Self::sync`] has the view's buffers resident.
    fn iterate(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        planes: &Planes,
        uniforms: &Uniforms,
        region: Option<Region>,
        timestamps: Option<wgpu::RenderPassTimestampWrites>,
    ) {
        #[cfg(test)]
        self.iterations_drawn.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        debug_assert!(planes.extra.is_some() || !uniforms.extra(), "planes made for the frame");
        let (buffer, view, stripes) = match uniforms.params {
            LoopParams::Direct(_) => (&self.params_buffer, &self.bind_group, None),
            LoopParams::Perturbation(_) => {
                let orbit = self.perturbation.as_ref().expect("the view's orbit, synced");
                let stripes = uniforms
                    .variant
                    .striped
                    .then(|| &self.stripes.as_ref().expect("its stripe table, synced").bind_group);
                (&self.perturbation_params_buffer, &orbit.bind_group, stripes)
            }
        };
        let region = region.unwrap_or_else(|| {
            let (width, height) = planes.size();
            Region {
                x: 0,
                y: 0,
                width,
                height,
            }
        });
        queue.write_buffer(buffer, 0, uniforms.bytes());
        queue.write_buffer(&self.region, 0, bytemuck::bytes_of(&region));
        encoder.clear_buffer(&self.taken, 0, None);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: None,
            timestamp_writes: timestamps.map(|writes| wgpu::ComputePassTimestampWrites {
                query_set: writes.query_set,
                beginning_of_pass_write_index: writes.beginning_of_pass_write_index,
                end_of_pass_write_index: writes.end_of_pass_write_index,
            }),
        });
        pass.set_pipeline(&self.pipelines.get(uniforms.variant));
        pass.set_bind_group(0, view, &[]);
        if let Some(stripes) = stripes {
            pass.set_bind_group(1, stripes, &[]);
        }
        pass.set_bind_group(2, &planes.work_bind_group, &[]);
        let workgroups = (region.width * region.height).div_ceil(WORKGROUP);
        pass.dispatch_workgroups(workgroups.min(MOST_WORKGROUPS), 1, 1);
    }

    /// Writes `colour` and colours `planes` into `target`, timing the pass
    /// when given `timestamps` to write.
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

    /// A whole frame into `target`: iterated into `planes`, then coloured.
    /// `timer` times both passes together. A frame ranked by the histogram
    /// is counted between the two, unless its table is frozen and made.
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

    /// [`Self::draw`], a Live frame, if `lag`, ranked by the table as it is
    /// rather than wait for its own counts, which are left on their way back:
    /// the window's, recoloured once they are (see [`Histogram`]).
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
        let mode = match colour.histogram {
            Some(mode) if !self.histogram.keeps(device, queue, mode) => mode,
            _ => return self.draw_uncounted(queue, encoder, planes, target, uniforms, colour, timer),
        };
        // Iterated in a submission of its own, which the counts follow.
        let mut iteration = device.create_command_encoder(&Default::default());
        self.iterate(
            queue,
            &mut iteration,
            planes,
            uniforms,
            None,
            timer.map(GpuTimer::begins),
        );
        let defer = mode == HistogramMode::Smoothed || (lag && mode == HistogramMode::Live);
        if defer && self.histogram.state.table().is_some() {
            let submission = self.histogram.send(device, queue, iteration, planes, || ());
            self.histogram.pending = Some((mode, submission));
        } else {
            self.count(device, queue, iteration, planes, mode);
        }
        self.colour(queue, encoder, planes, target, colour, timer.map(GpuTimer::ends));
    }

    /// [`Self::draw`] with the histogram's table as it is: for a subframe,
    /// which is ranked by its frame's.
    #[allow(clippy::too_many_arguments)]
    fn draw_uncounted(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        planes: &Planes,
        target: &wgpu::TextureView,
        uniforms: &Uniforms,
        colour: &ColourParams,
        timer: Option<&GpuTimer>,
    ) {
        self.iterate(queue, encoder, planes, uniforms, None, timer.map(GpuTimer::begins));
        self.colour(queue, encoder, planes, target, colour, timer.map(GpuTimer::ends));
    }

    /// Counts `planes`' escapes, after what `encoder` holds, which is
    /// submitted with the counting; reads the counts back, waiting for them;
    /// and keeps the table they make as `mode` says, written for the colour
    /// pass.
    fn count(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: wgpu::CommandEncoder,
        planes: &Planes,
        mode: HistogramMode,
    ) -> Bins {
        let submission = self.histogram.send(device, queue, encoder, planes, || ());
        self.histogram.receive(device, queue, mode, submission)
    }

    /// Whether the frame on show is a Live histogram frame ranked by the last
    /// frame's table, its own counts on their way back: the window comes back
    /// for it, to recolour it by them.
    pub fn lags(&self) -> bool {
        self.histogram.lags()
    }

    /// Somewhere to draw and sum `width × height` subframes, or `None` if the
    /// sums are past what the device can bind: that view is not refined.
    pub fn accumulation(&self, device: &wgpu::Device, width: u32, height: u32) -> Option<Accumulation> {
        let size = 3 * size_of::<f32>() as u64 * width as u64 * height as u64;
        if size > largest_binding(device) {
            return None;
        }
        // COPY_DST for the window's first subframe, already drawn offscreen.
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
        let sums = buffer(device, "sums", size, wgpu::BufferUsages::STORAGE);
        let bind_group = bind_group(
            device,
            &self.accumulate_layout,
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
            _sums: sums,
            bind_group,
        })
    }

    /// Adds the subframe `accumulation` holds to its sums, as the `samples`th,
    /// and draws the mean of all `samples` into `target`, timing the pass when
    /// given `timestamps` to write. The first starts the sums afresh.
    pub fn add_subframe(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        accumulation: &Accumulation,
        target: &wgpu::TextureView,
        samples: usize,
        timestamps: Option<wgpu::RenderPassTimestampWrites>,
    ) {
        let pipeline = if samples <= 1 {
            &self.accumulate_first
        } else {
            queue.write_buffer(&self.accumulate_params, 0, bytemuck::bytes_of(&resolve_scale(samples)));
            &self.accumulate_add
        };
        draw_fullscreen(encoder, target, pipeline, &accumulation.bind_group, timestamps);
    }

    /// Draws subframe `index` of the frame the offscreen target holds, from its
    /// `uniforms` and `colour`, and leaves the mean of subframes `0..=index`
    /// there in its place. Subframe 0 is the plain frame, already in the
    /// target: the first refinement starts the sums from it. The subframes are
    /// iterated into planes of their own, so the anchor's, which the plain
    /// frame was coloured from, can still be recoloured. False, and nothing
    /// drawn, for a view whose sums the device cannot bind.
    fn refine(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        (uniforms, colour): (&Uniforms, &ColourParams),
        index: usize,
    ) -> bool {
        if !self.prepare_refinement(device, uniforms) {
            return false;
        }
        let scratch = self.scratch.as_ref().expect("prepared");
        self.iterate(queue, encoder, scratch, uniforms, None, None);
        self.average(queue, encoder, colour, index);
        true
    }

    /// Makes what [`Self::refine`] draws the next subframe into, at the size of
    /// the frame on show: the sums and planes. False where the device cannot
    /// bind the sums, or there is no frame.
    fn prepare_refinement(&mut self, device: &wgpu::Device, uniforms: &Uniforms) -> bool {
        let Some(size @ (width, height)) = self.offscreen.as_ref().map(|o| (o.width, o.height)) else {
            return false;
        };
        if self
            .accumulation
            .as_ref()
            .is_none_or(|a| (a.subframe.width(), a.subframe.height()) != size)
        {
            self.accumulation = self.accumulation(device, width, height);
        }
        let mut scratch = self.scratch.take();
        self.ensure_planes(device, &mut scratch, size, uniforms.extra());
        self.scratch = scratch;
        self.accumulation.is_some()
    }

    /// Colours the subframe the scratch planes hold, as the `index`th after the
    /// plain frame, and leaves the mean so far in the offscreen target.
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

    fn ensure_offscreen(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        if let Some(off) = &self.offscreen
            && off.width == width
            && off.height == height
        {
            return;
        }
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("offscreen"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: FRACTAL_FORMAT,
            // COPY_SRC so what was drawn can be read back and checked.
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[FRACTAL_VIEW_FORMAT],
        });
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
            width,
            height,
        });
    }

    /// The frame `content` of a `width × height` view into the offscreen
    /// target: iterated into the anchor planes and coloured, recoloured from
    /// them, refined, or uploaded from the CPU.
    fn show(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        (width, height): (u32, u32),
        content: &FrameContent,
        timer: Option<&GpuTimer>,
    ) {
        self.ensure_offscreen(device, width, height);
        // A Live frame's counts, back by now, are in the table before
        // anything else is shown; the frame they were sent with is
        // recoloured by them before it is refined.
        if self.histogram.lags() {
            self.histogram.settle(device, queue);
            if let FrameContent::Subframe { colour, .. } = content {
                self.show(
                    device,
                    queue,
                    encoder,
                    (width, height),
                    &FrameContent::Recolour(*colour),
                    None,
                );
            }
        }
        match content {
            FrameContent::Gpu { uniforms, colour } => {
                self.fit_anchor(device, (width, height), uniforms);
                let anchor = self.anchor.take().expect("made above");
                let target = &self.offscreen.as_ref().expect("made above").view.clone();
                self.draw_lagging(device, queue, encoder, &anchor, target, (uniforms, colour), timer, true);
                self.counted = colour.histogram;
                self.anchor = Some(anchor);
            }
            FrameContent::Recolour(colour) => {
                // Only after a frame of the same uniforms at this size, so
                // the anchor holds it.
                let Some(anchor) = self.anchor.take() else {
                    return;
                };
                if anchor.size() == (width, height) {
                    // Counted afresh where the frame has not been since it
                    // was iterated, or the table is to be kept another way.
                    if let Some(mode) = self.uncounted(content) {
                        if !self.histogram.keeps(device, queue, mode) {
                            let encoder = device.create_command_encoder(&Default::default());
                            self.count(device, queue, encoder, &anchor, mode);
                        }
                        self.counted = Some(mode);
                    }
                    let target = &self.offscreen.as_ref().expect("made above").view;
                    self.colour(queue, encoder, &anchor, target, colour, timer.map(GpuTimer::writes));
                }
                self.anchor = Some(anchor);
            }
            FrameContent::Subframe {
                uniforms,
                colour,
                index,
            } => {
                self.refine(device, queue, encoder, (uniforms, colour), *index);
            }
            FrameContent::Cpu(pixels) => self.upload(queue, pixels),
        }
    }

    /// Writes `pixels`, a frame the CPU drew, into the offscreen target, which is
    /// of its size.
    fn upload(&self, queue: &wgpu::Queue, pixels: &[u8]) {
        let Some(offscreen) = &self.offscreen else {
            return;
        };
        queue.write_texture(
            offscreen.texture.as_image_copy(),
            pixels,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(offscreen.width * 4),
                rows_per_image: None,
            },
            offscreen.texture.size(),
        );
    }

    /// What is left of `content` once its planes are iterated, and counted if
    /// they are to be: coloured into the offscreen target, averaged into it, or
    /// uploaded.
    fn finish(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        (width, height): (u32, u32),
        content: &FrameContent,
    ) {
        self.ensure_offscreen(device, width, height);
        match content {
            FrameContent::Gpu { colour, .. } | FrameContent::Recolour(colour) => {
                if let (Some(offscreen), Some(anchor)) = (&self.offscreen, &self.anchor) {
                    self.colour(queue, encoder, anchor, &offscreen.view, colour, None);
                }
            }
            FrameContent::Subframe { colour, index, .. } => self.average(queue, encoder, colour, *index),
            FrameContent::Cpu(pixels) => self.upload(queue, pixels),
        }
    }

    /// Draws `mandelbrot` on the GPU at its own resolution and reads it back as
    /// RGBA bytes, for a dump; `None` when the GPU cannot hold its reference.
    pub fn render_to_image(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mandelbrot: &Mandelbrot,
    ) -> Option<Vec<u8>> {
        self.render_to_image_antialiased(device, queue, mandelbrot, 1)
    }

    /// [`Self::render_to_image`] anti-aliased: the mean of `samples` subframes,
    /// as [`Mandelbrot::render_antialiased`] draws it on the CPU, to the bit.
    /// `None` as well when the device cannot bind the sums.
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
        // Each subframe ranked by its own table, as the CPU's are, and none
        // of it kept for the window's frames.
        let colour = ColourParams::of(mandelbrot, width).with_histogram(HistogramMode::Live);
        // The window's counts on their way back are its table's, not the image's.
        self.histogram.settle(device, queue);
        let kept = std::mem::take(&mut self.histogram.state);
        let uniforms = |index| Uniforms::of(mandelbrot, (width, height), subframe_offset(index));
        let planes = self.planes(device, (width, height), uniforms(0).extra());
        let texture = texture(
            device,
            "image",
            (width, height),
            FRACTAL_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        );
        let view = texture.create_view(&Default::default());
        // A submission a subframe: each writes the uniforms its passes read.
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
        self.histogram.state = kept;
        self.histogram.restore(queue);
        // The window's frame is counted again before it is recoloured.
        self.counted = None;
        Some(read_back(device, queue, &texture))
    }
}

/// The contents of `texture`, read back row by row without the padding a copy
/// to a buffer has to have: four bytes a texel for a frame, eight or sixteen
/// for a plane.
pub fn read_back(device: &wgpu::Device, queue: &wgpu::Queue, texture: &wgpu::Texture) -> Vec<u8> {
    let (width, height) = (texture.width(), texture.height());
    let texel = texture.format().block_copy_size(None).expect("a colour format");
    let unpadded_bytes_per_row = width * texel;
    let padded_bytes_per_row = wgpu::util::align_to(unpadded_bytes_per_row, wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);

    let staging_buffer = buffer(
        device,
        "readback",
        (padded_bytes_per_row * height) as u64,
        wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
    );

    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &staging_buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_bytes_per_row),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit(std::iter::once(encoder.finish()));

    let buffer_slice = staging_buffer.slice(..);
    let (sender, receiver) = std::sync::mpsc::channel();
    buffer_slice.map_async(wgpu::MapMode::Read, move |result| {
        sender.send(result).unwrap();
    });
    let _ = device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    receiver.recv().unwrap().unwrap();

    let data = buffer_slice.get_mapped_range().unwrap();
    let mut result = Vec::with_capacity((unpadded_bytes_per_row * height) as usize);
    for row in data.chunks(padded_bytes_per_row as usize) {
        result.extend_from_slice(&row[..unpadded_bytes_per_row as usize]);
    }
    drop(data);
    staging_buffer.unmap();
    result
}

/// What shows the fractal holds of it from one frame to the next: the renderer,
/// and the frame to draw.
pub struct FractalResources {
    pub renderer: MandelbrotRenderer,
    /// Replaced, after the perturbation update, whenever the view changed.
    pub frame: Option<Frame>,
    /// Set true when `frame` is replaced, and cleared once it is drawn.
    pub needs_render: bool,
    /// Times each GPU frame's pass, for the headless flight.
    pub timer: Option<GpuTimer>,
    /// How far the frame has come, where it is drawn in pieces.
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

    /// [`Self::new`] for what may not wait for the GPU, as a web page's thread
    /// may not: [`Self::draw`] then takes a frame as far as it goes without, a
    /// piece at a time, and is to be called again while [`Self::needs_render`].
    /// `clock` is the time in milliseconds, from any origin.
    pub fn in_pieces(renderer: MandelbrotRenderer, clock: fn() -> f64) -> Self {
        Self {
            pieces: Some(Pieces::new(clock)),
            ..Self::new(renderer)
        }
    }

    /// Has the next paint draw `content` at `size`. Of a frame put before it and
    /// not drawn to its end, nothing is shown.
    pub fn put(&mut self, (width, height): (u32, u32), content: FrameContent) {
        self.frame = Some(Frame { width, height, content });
        self.needs_render = true;
        if let Some(pieces) = &mut self.pieces {
            pieces.restart();
        }
    }

    /// Shows `pixels`, a frame of `size` the CPU drew, in place of any other: as
    /// [`Self::put`] does of [`FrameContent::Cpu`], for a caller that keeps them.
    pub fn upload(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, size: (u32, u32), pixels: &[u8]) {
        self.renderer.ensure_offscreen(device, size.0, size.1);
        self.renderer.upload(queue, pixels);
        (self.frame, self.needs_render) = (None, false);
    }

    /// Draws the frame last [`Self::put`] offscreen, if it is not drawn yet: to
    /// its end, or [`Self::in_pieces`] as far as it goes without waiting. The
    /// frame before it stays on show until then. A [`FrameContent::Recolour`] or
    /// a subframe is of the frame on show, so it is only to follow one that was
    /// drawn to its end.
    pub fn draw(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder) {
        let (true, Some(frame)) = (self.needs_render, &self.frame) else {
            return;
        };
        self.needs_render = match &mut self.pieces {
            Some(pieces) => !pieces.advance(&mut self.renderer, (device, queue), frame),
            None => {
                let size = (frame.width, frame.height);
                self.renderer
                    .show(device, queue, encoder, size, &frame.content, self.timer.as_ref());
                false
            }
        };
    }

    /// Scales the frame last drawn onto the whole of `pass`'s viewport; nothing
    /// before there is one.
    pub fn paint(&self, pass: &mut wgpu::RenderPass) {
        if let Some(offscreen) = &self.renderer.offscreen {
            pass.set_pipeline(&self.renderer.blit_pipeline);
            pass.set_bind_group(0, &offscreen.bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
    }

    /// The frame last drawn; `None` before there is one.
    pub fn shown(&self) -> Option<&wgpu::Texture> {
        self.renderer.offscreen.as_ref().map(|offscreen| &offscreen.texture)
    }

    /// [`Self::draw`], submitted, and read back: what is then on show.
    #[cfg(any(test, feature = "testing"))]
    pub fn drawn(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> Vec<u8> {
        let mut encoder = device.create_command_encoder(&Default::default());
        self.draw(device, queue, &mut encoder);
        queue.submit(std::iter::once(encoder.finish()));
        read_back(device, queue, self.shown().expect("a frame was drawn"))
    }
}

/// One frame of the fractal at `width × height`, drawn into the offscreen
/// texture by [`FractalResources::draw`].
pub struct Frame {
    pub width: u32,
    pub height: u32,
    pub content: FrameContent,
}

pub enum FrameContent {
    /// Iterated by the GPU from these uniforms into the anchor planes, and
    /// coloured from them.
    Gpu { uniforms: Uniforms, colour: ColourParams },
    /// The frame on show coloured again from its planes: what changed was the
    /// colours alone.
    Recolour(ColourParams),
    /// Rendered on the CPU already: RGBA, row-major, uploaded as they are.
    Cpu(Vec<u8>),
    /// Subframe `index` of the GPU frame the offscreen target holds, drawn
    /// from these uniforms and averaged into it: see
    /// [`MandelbrotRenderer::refine`].
    Subframe {
        uniforms: Uniforms,
        colour: ColourParams,
        index: usize,
    },
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{gpu, gpu_binding_at_most, in_the_bulb, resources, seahorse};
    use rsfractal_mandelbrot::mandelbrot::{DENSITY_RANGE, EscapeFrame, MIN_ZOOM, PIXEL_CENTRE, Rendering};
    use rsfractal_mandelbrot::perturbation::complex_from_f64;
    use rsfractal_mandelbrot::shading::Shading;
    use std::collections::HashSet;

    /// At the deepest zoom there is, turned, beside the boundary point given.
    fn deepest((re, im): (f64, f64), width: usize, height: usize) -> Mandelbrot {
        let mut m = Mandelbrot::default();
        m.max_iterations = 3000;
        m.rendering = Rendering::Smooth;
        m.rotation = 0.5;
        m.set_resolution(width, height);
        m.high_precision_position = Some(complex_from_f64(re, im, 1060) + complex_from_f64(3e-301, 1e-301, 1060));
        m.set_zoom(1e-301);
        assert_eq!(m.zoom.x, MIN_ZOOM);
        m.update_perturbation_state();
        m
    }

    impl MandelbrotRenderer {
        /// `mandelbrot` iterated into planes of its own, in the encoder to submit;
        /// `None` when the GPU cannot hold its reference.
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
            let uniforms = Uniforms::of(mandelbrot, size, PIXEL_CENTRE);
            let planes = self.planes(device, size, uniforms.extra());
            let mut encoder = device.create_command_encoder(&Default::default());
            self.iterate(queue, &mut encoder, &planes, &uniforms, None, None);
            Some((planes, encoder))
        }

        /// `mandelbrot`'s escapes counted on the GPU, as its histogram's table
        /// is made from them.
        fn bins(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, mandelbrot: &Mandelbrot) -> Option<Bins> {
            let (planes, encoder) = self.iterated(device, queue, mandelbrot)?;
            Some(self.count(device, queue, encoder, &planes, HistogramMode::Live))
        }

        /// Iteration passes drawn so far.
        fn iterations_drawn(&self) -> usize {
            self.iterations_drawn.load(std::sync::atomic::Ordering::Relaxed)
        }

        /// `mandelbrot` iterated on the GPU into planes, read back in
        /// [`Mandelbrot::escape_frame`]'s layout, to compare with the CPU's.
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
                .map(|(texture, _)| bytemuck::cast_slice(&read_back(device, queue, texture)).to_vec());
            Some(EscapeFrame {
                width: mandelbrot.width,
                height: mandelbrot.height,
                escape: bytemuck::cast_slice(&read_back(device, queue, &planes.escape)).to_vec(),
                extra,
            })
        }
    }

    /// Both ways of shading at once.
    fn both_shadings() -> Shading {
        Shading {
            distance: true,
            relief: true,
            ..Default::default()
        }
    }

    /// The iteration pipelines `renderer` has built.
    fn built(renderer: &MandelbrotRenderer) -> HashSet<Variant> {
        renderer.pipelines.built.lock().unwrap().keys().copied().collect()
    }

    /// Whether one of them is a perturbation pipeline for a table over
    /// exponents, if `scaled`, or with none, that carries `shaded` and
    /// `striped`.
    fn perturbed(renderer: &MandelbrotRenderer, scaled: bool, shaded: bool, striped: bool) -> bool {
        built(renderer).iter().any(|variant| {
            reads_exponents(variant) == Some(scaled) && (variant.shaded, variant.striped) == (shaded, striped)
        })
    }

    /// Whether a perturbation pipeline reads runs stored over an exponent.
    fn reads_exponents(variant: &Variant) -> Option<bool> {
        match variant.path {
            Loop::Direct => None,
            Loop::Perturbed { scale, .. } => Some(matches!(scale, Scale::Moving { scaled: true } | Scale::Rows)),
        }
    }

    /// Share of pixels whose channels differ by more than `threshold`.
    fn differing(a: &[u8], b: &[u8], threshold: u8) -> f64 {
        let n = a
            .chunks(4)
            .zip(b.chunks(4))
            .filter(|(p, q)| p.iter().zip(*q).any(|(x, y)| x.abs_diff(*y) > threshold));
        n.count() as f64 / (a.len() / 4) as f64
    }

    /// The CPU and the GPU run the same arithmetic, fused the same way, and
    /// look the palette up and encode it the same way, so they draw the same
    /// image to the bit: direct and perturbed, turned or not, either
    /// colouring, any exponent. Before the arithmetic was pinned down, the
    /// compiler's own fusing tipped escapes by hundreds of iterations on up to
    /// 9% of a frame, and the sampler and the sRGB target moved a code value
    /// on 2–6% of the rest.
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
        // Perturbation with an empty table, which the shader runs without the
        // lookup.
        let untabled = seahorse(1e-6, 96, 64, 3000);
        assert!(!shallow.perturbation_active() && !turned.perturbation_active());
        assert!(deep.perturbation_active() && deep_turned.perturbation_active());
        assert_eq!(untabled.active_orbit().map(|orbit| orbit.bla.levels()), Some(0));
        // And from the frame's head start, which leaves most deep views' tables
        // nothing to do; the_gpu_draws_beside_a_deep_minibrot has one that does.
        assert!(deep.perturbation_basis(96.0, 64.0).start.is_some());
        for m in [shallow, turned, deep, deep_turned, untabled] {
            let mut renderer = MandelbrotRenderer::new(&device, &queue, &m, FRACTAL_FORMAT);
            let gpu = renderer.render_to_image(&device, &queue, &m).unwrap();
            let cpu = m.image(1);
            assert_eq!(differing(&cpu, &gpu, 0), 0.0, "zoom {:e}", m.zoom.x);
            // A frame builds the one pipeline it draws through. A table with
            // no run stored over an exponent has one that never reads any.
            assert_eq!(built(&renderer), HashSet::from([Variant::of(&m)]));
            // The LA table's rows, where they pay, always do.
            let plain = m.active_orbit().is_some_and(|orbit| !orbit.bla.scaled()) && m.linear_table().is_none();
            assert_eq!(perturbed(&renderer, false, false, false), plain, "zoom {:e}", m.zoom.x);
        }
    }

    /// Fast and Smooth draw one image on the CPU, and the GPU, which has no
    /// quality setting, draws it too, to the bit: for every colouring and
    /// exponent, direct and perturbed. All three run one arithmetic and look up
    /// one palette table the same way. The one difference allowed is Fast's
    /// own: a capped region it filled rather than iterated can hide an escaping
    /// channel finer than a pixel, which the GPU, iterating every pixel, draws.
    #[test]
    fn every_quality_and_colouring_draws_alike_on_both() {
        let (device, queue) = gpu();
        let shallow = seahorse(0.01, 96, 64, 500);
        let deep = seahorse(1e-20, 96, 64, 3000);
        let mut renderer = MandelbrotRenderer::new(&device, &queue, &shallow, FRACTAL_FORMAT);
        let (sparse, dense) = (*DENSITY_RANGE.start(), *DENSITY_RANGE.end());
        for base in [shallow, deep] {
            // Every palette, both qualities, both mappings; exponents that
            // spread the counts over the fast-turning start of LCH and over the
            // whole table, and densities and phases from one end to the other.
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
            // The linear mapping, from a period of one iteration up, the
            // palettes that wrap rather than fold, and reversed tables.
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

    /// The regression state saved as `json`, `width × height`.
    fn state(json: &str, width: usize, height: usize) -> Mandelbrot {
        let mut m = Mandelbrot::load_state(json).unwrap();
        m.set_resolution(width, height);
        m.update_perturbation_state();
        m
    }

    /// The seventeen regression states (`tools/states`), at a size a test can
    /// afford: their views as they are saved, around their own references.
    fn regression_states(width: usize, height: usize) -> Vec<(&'static str, Mandelbrot)> {
        macro_rules! states {
            ($($name:literal),*) => {
                [$(($name, include_str!(concat!("../../tools/states/", $name, "/state.json")))),*]
            };
        }
        states!(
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
            "minibrot60",
            "shallow_fast_lch",
            "shallow_smooth_palette"
        )
        .into_iter()
        .map(|(name, json)| (name, state(json, width, height)))
        .collect()
    }

    /// Stripes draw one image on both, to the bit, on every regression state:
    /// direct and perturbed, through runs over exponents and plain ones,
    /// beside minibrots where passes land below f32's range, around a
    /// reference whose pixels are watched for settling, at the deepest zoom;
    /// with and without the shading on top, round a palette that wraps and
    /// along one that does not; and Fast draws Smooth's image. A blend of
    /// nothing draws the frame without stripes, and with stripes off every
    /// state still draws alike, through the pipelines that do not stripe.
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
        let mut renderer = MandelbrotRenderer::new(&device, &queue, &states[0].1, FRACTAL_FORMAT);
        let mut scaled_and_plain = [false; 2];
        for (view, (name, base)) in states.iter().enumerate() {
            draws_alike(&mut renderer, &device, &queue, base, &format!("{name}, no stripes"));
            // Two settings a state, in turn, so that each meets several.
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
                    // Which a striped frame takes none of.
                    plain.linear_approximation = false;
                    plain.image(1)
                };
                let escaped = plain.chunks(4).filter(|p| *p != [0, 0, 0, 0xFF]).count();
                if blend == 0.0 {
                    // A plain frame by perturbation has a head start, where a
                    // striped one takes every step, and rounds apart from it.
                    let apart = if m.perturbation_active() { 0.1 } else { 0.0 };
                    assert!(differing(&cpu, &plain, 16) <= apart, "{case}: nothing blended in");
                } else if escaped * 2 > plain.len() / 4 {
                    assert!(differing(&cpu, &plain, 0) > 0.2, "{case}: no stripes to see");
                }
                if case.contains("shaded false") {
                    m.rendering = Rendering::Fast;
                    draws_alike(&mut renderer, &device, &queue, &m, &format!("{case}, Fast"));
                }
            }
        }
        // Tables with exponents and without both drew striped.
        assert_eq!(scaled_and_plain, [true, true]);
        for (scaled, shaded) in [(false, false), (false, true), (true, false), (true, true)] {
            assert!(perturbed(&renderer, scaled, shaded, true));
        }
    }

    /// One scale serves from where perturbation takes over down to 2^-90, and
    /// not where a bailout far out would take a square past f32's range.
    #[test]
    fn one_scale_serves_the_shallower_views() {
        for (exponent, bailout, fixed) in [
            (1, 4.0, true),
            (-24, 65536.0, true),
            (-90, 65536.0, true),
            (-91, 65536.0, false),
            (-1000, 4.0, false),
            (-1, 1e18, true),
            (-24, 1e18, false),
        ] {
            assert_eq!(fixed_scale(exponent, bailout), fixed, "2^{exponent}, bailout {bailout}");
        }
    }

    /// The loop with one scale draws what the CPU draws, whose own moves, to
    /// the bit: at depths all the way down to where it hands over and just past
    /// it, over a table and over none, around a reference that escapes and one
    /// that is watched, and with the shading and the stripes.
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
        // Around the minibrot of period 31 and size 8e-22 near c = i, whose
        // reference settles and whose period is long enough for runs to pay, and
        // the LA table's rows: with them, and without.
        let minibrot = r#"{"width":96,"height":54,"position":{"x":3.1644801189347354e-11,"y":1.000000000137703},
            "zoom":{"x":8e-21,"y":4.5e-21},"rotation":0.0,"rendering":"Smooth","bailout":65536.0,
            "max_iterations":40000,"chunk_size":256,"period_length":20,"coloring":"LCH","exponent":1.0,
            "selected_palette":0,"high_precision_position":"0.0000000000000000000000000000000000100010110010110011100000111100110011011010010110111101101000010000010000000100110100001001110101+1.0000000000000000000000000000000010010111011001111111010001110000111111010010111111001001001011111010000111111011110111001111000110i"}"#;
        for zoom in [2.4e-22, 5e-22, 8e-22, 8e-21] {
            for rows in [true, false] {
                let mut m = state(minibrot, 96, 54);
                m.set_zoom(zoom);
                m.update_perturbation_state();
                m.linear_approximation = rows;
                views.push((format!("a minibrot by i at {zoom:e}, rows {rows}"), m));
            }
        }
        // Beside the one of period 81, whose rows pay, and out to where it is
        // whole in the frame, around a period of its nucleus, which is watched.
        let beside = state(include_str!("../../tools/states/minibrot60/state.json"), 96, 54);
        let mut whole = beside.clone();
        whole.set_zoom(128.0 * beside.zoom.x);
        whole.max_iterations = 20000;
        assert!(whole.place_reference_at_nucleus(true));
        views.push(("minibrot60".to_string(), beside));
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
                let renderer =
                    renderer.get_or_insert_with(|| MandelbrotRenderer::new(&device, &queue, &m, FRACTAL_FORMAT));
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

    /// Every pipeline there is is precompiled in the background, filling in
    /// beside what a frame built for itself, which draws on meanwhile; and they
    /// draw what the CPU draws, to the bit: shaded, striped and both, over
    /// tables with exponents and plain ones.
    #[test]
    fn precompiled_pipelines_fill_in_and_draw_alike() {
        let (device, queue) = gpu();
        let states = regression_states(48, 27);
        let (_, relief) = states.iter().find(|(name, _)| *name == "deep100_relief").unwrap();
        let mut renderer = MandelbrotRenderer::new(&device, &queue, relief, FRACTAL_FORMAT);
        draws_alike(&mut renderer, &device, &queue, relief, "deep100_relief, built here");
        assert_eq!(built(&renderer), HashSet::from([Variant::of(relief)]));
        let own = renderer.pipelines.get(Variant::of(relief));
        let precompiling = renderer.precompile();
        draws_alike(&mut renderer, &device, &queue, relief, "deep100_relief, meanwhile");
        precompiling.join().unwrap();
        assert!(renderer.pipelines.get(Variant::of(relief)) == own);
        let every: HashSet<_> = Variant::all().collect();
        assert_eq!(every.len(), 40);
        assert_eq!(built(&renderer), every);
        let mut drawn = HashSet::new();
        for (name, base) in &states {
            for (stripes, shaded) in [(false, true), (true, false), (true, true)] {
                let mut m = base.clone();
                m.rendering = Rendering::Smooth;
                m.stripes.enabled |= stripes;
                if shaded {
                    m.shading = both_shadings();
                }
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

    /// The stripes' arithmetic in `common.wgsl` is the CPU's, to the bit, on
    /// inputs from every part of its range: the term at any length and
    /// direction of `z` and every density, a sum's step, and the position from
    /// any sums, round a palette that wraps and along one that does not. Run
    /// as a compute kernel over random inputs, which reach what a frame's few
    /// thousand pixels may not.
    #[test]
    fn the_stripe_arithmetic_is_the_cpus_on_the_gpu() {
        use rsfractal_mandelbrot::float::{fma, log2};
        use rsfractal_mandelbrot::stripes::{STRIPE_DENSITY_RANGE, StripeSetup, stripe_position, stripe_term};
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
                _ => {}
            }
            let density = *STRIPE_DENSITY_RANGE.start() + item as u32 % *STRIPE_DENSITY_RANGE.end();
            let alpha = (1.0 / (1.0 + next() * 4095.0)) as f32;
            let weight = next() as f32 + 1e-3;
            let before = if item % 7 == 0 { 0.0 } else { weight * next() as f32 };
            let sums = [weight * next() as f32, weight, before * next() as f32, before];
            let bailout = (next() * 50.0 + 2.0).exp2() as f32;
            let norm = (bailout as f64).powf(1.0 + next() * 1.2) as f32;
            let (t, blend) = (next() as f32, if item % 5 == 0 { 1.0 } else { next() as f32 });
            let offset = 1.0 + log2(0.5 * log2(bailout));
            inputs.extend([[re, im, density as f32, alpha], sums, [norm, t, blend, offset]]);
        }
        let kernel = r#"
@group(0) @binding(0) var<storage, read> inputs: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> outputs: array<vec4f>;

@compute @workgroup_size(64)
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
    let added = stripe_add(stripes, b.xy, a.xy);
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
        // The colour pass's bindings out of the kernel's way.
        let colour = include_str!("colour.wgsl").replace("@group(0)", "@group(1)");
        let source = [
            include_str!("common.wgsl"),
            include_str!("no_stripes.wgsl"),
            &colour,
            kernel,
        ]
        .concat();
        let module = fractal_module(
            &device,
            wgpu::ShaderModuleDescriptor {
                label: None,
                source: wgpu::ShaderSource::Wgsl(source.into()),
            },
        );
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: Some("twins"),
            compilation_options: Default::default(),
            cache: None,
        });
        let input = storage(&device, bytemuck::cast_slice(&inputs));
        let size = (ITEMS * size_of::<[f32; 4]>()) as u64;
        use wgpu::BufferUsages as Usage;
        let output = buffer(&device, "output", size, Usage::STORAGE | Usage::COPY_SRC);
        let staging = buffer(&device, "staging", size, Usage::MAP_READ | Usage::COPY_DST);
        let group = bind_group(
            &device,
            &pipeline.get_bind_group_layout(0),
            &[input.as_entire_binding(), output.as_entire_binding()],
        );
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups((ITEMS / 64) as u32, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&output, 0, &staging, 0, size);
        queue.submit(std::iter::once(encoder.finish()));
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, |result| result.unwrap());
        device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: Some(std::time::Duration::from_secs(30)),
            })
            .unwrap();
        let gpu: Vec<[f32; 4]> = bytemuck::cast_slice(&staging.slice(..).get_mapped_range().unwrap()).to_vec();

        let mut wrong = [0usize; 4];
        let mut examples = Vec::new();
        for (item, got) in gpu.iter().enumerate() {
            let [a, sums, c] = [inputs[3 * item], inputs[3 * item + 1], inputs[3 * item + 2]];
            let setup = StripeSetup {
                density: a[2] as u32,
                alpha: a[3],
                beta: 1.0 - a[3],
                blend: c[2],
                offset: c[3],
            };
            let term = stripe_term(a[0], a[1], setup.density);
            let want = [
                term,
                fma(setup.beta, sums[0], setup.alpha * term),
                stripe_position(&setup, sums, c[0], c[1], false),
                stripe_position(&setup, sums, c[0], c[1], true),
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

    /// The CPU and the GPU draw `m` alike: to the bit in Smooth, and in Fast
    /// but for the capped regions it fills. The CPU's image.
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

    /// Every way of shading — the distance estimate, the relief, both, the
    /// light from anywhere — carries `∂z/∂c` through the direct loop, the
    /// perturbation loop with and without its table, the interior watch, and
    /// beside minibrots where `z` passes below f32's range, and the CPU, in
    /// either quality, and the GPU shade it alike, to the bit.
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
            state(include_str!("../../tools/states/minibrot60/state.json"), 64, 36),
            state(include_str!("../../tools/states/minibrot298/state.json"), 64, 36),
            state(include_str!("../../tools/states/deep_interior/state.json"), 64, 36),
            state(include_str!("../../tools/states/deep10/state.json"), 64, 36),
        ];
        assert!(views[7].active_orbit().unwrap().watches_interior());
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
        let mut renderer = MandelbrotRenderer::new(&device, &queue, &views[0], FRACTAL_FORMAT);
        for base in views {
            for (i, shading) in shadings.into_iter().enumerate() {
                // Fast shades as it traces, and is checked once a view.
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
                    // The relief lights every escaped pixel; the distance
                    // darkens only those near the boundary, which a view can
                    // be without.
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
        // Tables with exponents and without both drew shaded.
        assert!(perturbed(&renderer, true, true, false) && perturbed(&renderer, false, true, false));
    }

    /// Beside minibrots at 1e-60 and 3e-298 the deltas pass through f32's
    /// underflow once a period, and the shader collapsed every pixel onto the
    /// reference inside the minibrot: a black frame where half of it escapes.
    /// It draws what the CPU draws, to the bit, and the outside third is in
    /// colour.
    #[test]
    fn the_gpu_draws_beside_a_deep_minibrot() {
        let (device, queue) = gpu();
        for json in [
            include_str!("../../tools/states/minibrot60/state.json"),
            include_str!("../../tools/states/minibrot298/state.json"),
        ] {
            let m = state(json, 48, 27);
            assert!(m.active_orbit().unwrap().never_escapes());
            let mut renderer = MandelbrotRenderer::new(&device, &queue, &m, FRACTAL_FORMAT);
            let gpu = renderer.render_to_image(&device, &queue, &m).unwrap();
            let cpu = m.image(1);
            assert_eq!(differing(&cpu, &gpu, 0), 0.0, "zoom {:e}", m.zoom.x);
            // Runs over a minibrot's period are stored over exponents, which
            // the pipelines that read them fold into the scale.
            assert!(m.active_orbit().unwrap().bla.scaled());
            assert!(perturbed(&renderer, true, false, false) && !perturbed(&renderer, false, false, false));
            let coloured = (0..27)
                .flat_map(|y| (0..16).map(move |x| (y * 48 + x) * 4))
                .filter(|&i| gpu[i..i + 3] != [0, 0, 0])
                .count();
            assert!(coloured > 16 * 27 * 9 / 10, "{coloured} coloured");
        }
    }

    /// Around a reference that settles fast — a minibrot's nucleus — both
    /// watch each pixel for settling inside the set, the GPU through a
    /// pipeline of its own, and still draw one image.
    #[test]
    fn the_gpu_watches_for_settling_as_the_cpu_does() {
        let (device, queue) = gpu();
        let m = state(include_str!("../../tools/states/deep_interior/state.json"), 48, 27);
        assert!(m.active_orbit().unwrap().watches_interior());
        let mut renderer = MandelbrotRenderer::new(&device, &queue, &m, FRACTAL_FORMAT);
        let gpu = renderer.render_to_image(&device, &queue, &m).unwrap();
        assert_eq!(differing(&m.image(1), &gpu, 0), 0.0);
        assert!(
            gpu.chunks(4).all(|p| p == [0, 0, 0, 0xFF]),
            "the nucleus's view is all inside"
        );
    }

    /// A pixel can escape on the very last iteration the budget allows — a
    /// run of the table can end exactly there — which the CPU counts as
    /// reaching the cap, and so does the GPU.
    #[test]
    fn an_escape_on_the_last_iteration_is_the_cap_on_both() {
        let (device, queue) = gpu();
        let mut m = seahorse(1e-20, 48, 32, 3000);
        // A budget of exactly some pixel's escape count.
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
        let mut renderer = MandelbrotRenderer::new(&device, &queue, &m, FRACTAL_FORMAT);
        let gpu = renderer.render_to_image(&device, &queue, &m).unwrap();
        assert_eq!(differing(&m.image(1), &gpu, 0), 0.0);
    }

    /// At the deepest zoom there is, where the scale exponent both loops start
    /// from is near the bottom of f64's range, they still draw the same image —
    /// on the boundary at i and at the tip, -2, turned; the tip coloured
    /// cyclically.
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

            let mut renderer = MandelbrotRenderer::new(&device, &queue, &m, FRACTAL_FORMAT);
            let gpu = renderer.render_to_image(&device, &queue, &m).unwrap();
            let cpu = m.image(1);
            assert_eq!(differing(&cpu, &gpu, 0), 0.0, "{re}+{im}i");
            let colours: std::collections::HashSet<&[u8]> = cpu.chunks(4).collect();
            assert!(
                colours.len() > 10,
                "{re}+{im}i: a flat frame, {} colours",
                colours.len()
            );
        }
    }

    /// The shaders are compiled without wgpu's guard against endless loops
    /// (`fractal_module`), so every loop has to end however wrong its inputs:
    /// uniforms of NaN and infinity, where no comparison a loop could end on
    /// holds and no pixel ever escapes, still finish, at the iteration cap --
    /// on all the pipelines, shaded or not, the shading's own uniforms NaN.
    #[test]
    fn degenerate_uniforms_still_finish() {
        // Low, as macOS takes a pixel that holds the GPU for some 45 ms while
        // another program wants it for a hang: it drops the draw, and the draws
        // of every program beside it.
        const CAP: u32 = 10_000;
        let (device, queue) = gpu();
        let mut deep = seahorse(1e-20, 16, 16, 3000);
        // With a stripe table bound.
        deep.stripes.enabled = true;
        let mut renderer = MandelbrotRenderer::new(&device, &queue, &deep, FRACTAL_FORMAT);
        assert!(renderer.sync(&device, &queue, &deep));
        let LoopParams::Perturbation(perturbation) = Uniforms::of(&deep, (16, 16), PIXEL_CENTRE).params else {
            panic!("a deep view is drawn by perturbation");
        };
        let direct = Params::of(&deep, (16.0, 16.0), PIXEL_CENTRE);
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
            degenerate.extend(params.into_iter().map(|params| Uniforms { variant, params }));
        }
        let planes = renderer.planes(&device, (16, 16), true);
        // The colours of NaN too: the exponent, the blend and the light.
        let mut colour = ColourParams::of(&deep, 16);
        let nan_colour = ColourParams {
            uniforms: ColourUniforms {
                exponent: f32::NAN,
                inverse_max_iterations: f32::INFINITY,
                striped: 1,
                blend: f32::NAN,
                shading: std::array::from_fn(|i| match i {
                    0 => 3,
                    2..=7 => f32::NAN.to_bits(),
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
            // A draw the system gave up on is over too, but leaves nothing behind.
            let drawn = read_back(&device, &queue, &target);
            assert!(
                drawn.as_chunks::<4>().0.iter().all(|pixel| pixel[3] == 255),
                "case {i} was not drawn"
            );
        }
    }

    /// An anti-aliased image is the same on both, to the bit: each subframe is
    /// drawn alike, jittered through the same basis, and the subframes are
    /// averaged alike. Direct and perturbed, turned, watching for the interior,
    /// and in both colourings.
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
        let mut renderer = MandelbrotRenderer::new(&device, &queue, &shallow, FRACTAL_FORMAT);
        for base in [shallow, turned, deep, inside] {
            // Shaded and striped too: a subframe carries `∂z/∂c` and a
            // stripe sum as a frame does.
            for (samples, shaded, striped) in [(1, false, false), (7, false, false), (7, true, false), (5, true, true)]
            {
                let mut m = base.clone();
                m.shading.distance = shaded;
                m.shading.relief = shaded;
                m.stripes.enabled = striped;
                let gpu = renderer
                    .render_to_image_antialiased(&device, &queue, &m, samples)
                    .unwrap();
                let mut cpu = vec![0u8; gpu.len()];
                m.render_antialiased(&mut cpu, samples);
                let case = format!(
                    "zoom {:e}, {samples} samples, shaded {shaded}, striped {striped}",
                    m.zoom.x
                );
                assert_eq!(differing(&cpu, &gpu, 0), 0.0, "{case}");
            }
        }
    }

    /// The GPU's iteration pipelines leave the escapes the CPU's loops do, to
    /// the bit — counts, `|z|²`, the stripe average, the distance and the
    /// normal — on every regression state, plain, striped, shaded and both: a
    /// stricter test than the images', where escapes an ulp apart can colour
    /// alike. And the CPU colours its escapes into its own render.
    #[test]
    fn the_gpu_iterates_what_the_cpu_iterates() {
        let (device, queue) = gpu();
        let states = regression_states(48, 27);
        let mut renderer = MandelbrotRenderer::new(&device, &queue, &states[0].1, FRACTAL_FORMAT);
        for (name, base) in &states {
            for (striped, shaded) in [(false, false), (true, false), (false, true), (true, true)] {
                let mut m = base.clone();
                m.rendering = Rendering::Smooth;
                m.stripes.enabled = striped;
                // The state's own shading where it has one.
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

    /// A change of colours alone recolours the frame on show from its planes,
    /// iterating nothing, into the image a fresh render in the new colours
    /// draws, to the bit: the palette, the mapping and its phase, the
    /// exponent, the stripes' blend, the light, the shading's mode. A still
    /// refined meanwhile keeps the planes it was coloured from.
    #[test]
    fn a_change_of_colours_alone_recolours_without_iterating() {
        let (device, queue) = gpu();
        let (width, height) = (64u32, 40u32);
        let mut m = seahorse(1e-12, width as usize, height as usize, 3000);
        (m.stripes.enabled, m.shading.distance, m.shading.relief) = (true, true, true);
        let mut resources = resources(&device, &queue, &m);
        let mut show = |m: &Mandelbrot, content: FrameContent| {
            assert!(resources.renderer.sync(&device, &queue, m));
            resources.put((width, height), content);
            (resources.drawn(&device, &queue), resources.renderer.iterations_drawn())
        };
        let uniforms = Uniforms::of(&m, (width, height), PIXEL_CENTRE);
        assert!(uniforms.perturbed());
        let colour = ColourParams::of(&m, width);
        let (shown, iterated) = show(&m, FrameContent::Gpu { uniforms, colour });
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
            let (shown, now) = show(&m, FrameContent::Recolour(ColourParams::of(&m, width)));
            assert_eq!(now, iterated, "change {case}: iterated");
            assert!(shown == m.image(1), "change {case}");
        }
        // A subframe iterates into planes of its own; the anchor's still
        // recolour.
        let subframe = FrameContent::Subframe {
            uniforms: Uniforms::of(&m, (width, height), subframe_offset(1)),
            colour: ColourParams::of(&m, width),
            index: 1,
        };
        let (refined, now) = show(&m, subframe);
        assert_eq!(now, iterated + 1);
        assert!(refined != m.image(1));
        m.phase = 0.75;
        let (shown, _) = show(&m, FrameContent::Recolour(ColourParams::of(&m, width)));
        assert!(shown == m.image(1));
        // A recolouring at a size the anchor is not draws nothing new.
        resources.put((8, 8), FrameContent::Recolour(ColourParams::of(&m, 8)));
        resources.drawn(&device, &queue);
    }

    /// The histogram mapping on both, to the bit: the GPU's atomics count
    /// what the CPU counts, its range and every bin, on every regression
    /// state; the table made from the counts ranks alike on both, so every
    /// state draws alike, striped and shaded too, anti-aliased, and in Fast.
    #[test]
    fn the_histogram_counts_and_draws_alike_on_both() {
        let (device, queue) = gpu();
        let states = regression_states(48, 27);
        let mut renderer = MandelbrotRenderer::new(&device, &queue, &states[0].1, FRACTAL_FORMAT);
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
            // Fast takes Smooth's escapes for it: a region it fills could
            // hide some, and move every rank.
            m.rendering = Rendering::Fast;
            assert!(
                m.image(1) == renderer.render_to_image(&device, &queue, &m).unwrap(),
                "{name}, Fast"
            );
            if view % 5 == 0 {
                let gpu = renderer.render_to_image_antialiased(&device, &queue, &m, 3).unwrap();
                let mut cpu = vec![0u8; gpu.len()];
                m.render_antialiased(&mut cpu, 3);
                assert!(cpu == gpu, "{name}, anti-aliased");
            }
        }
    }

    /// In the window the table follows the frames as its mode says, and each
    /// frame is the one the CPU colours from its own escapes and the same
    /// table, kept the same way, to the bit, a frame late so that none waits
    /// for its counts: Live, each frame its own, drawn by the last frame's and
    /// recoloured by its own once still, to the image a dump waits for;
    /// Smoothed, blended over a zoom; Frozen, kept from the first. A frame
    /// recoloured into the histogram from another mapping counts its planes
    /// first; one frozen counts nothing.
    #[test]
    fn the_histograms_table_follows_the_frames_as_its_mode_says() {
        let (device, queue) = gpu();
        let (width, height) = (48u32, 32u32);
        let mut m = seahorse(1e-4, width as usize, height as usize, 2000);
        m.mapping = Mapping::Histogram;
        let mut resources = resources(&device, &queue, &m);
        let show = |resources: &mut FractalResources, m: &Mandelbrot, iterate: bool| {
            assert!(resources.renderer.sync(&device, &queue, m));
            let colour = ColourParams::of(m, width);
            let content = match iterate {
                true => FrameContent::Gpu {
                    uniforms: Uniforms::of(m, (width, height), PIXEL_CENTRE),
                    colour,
                },
                false => FrameContent::Recolour(colour),
            };
            resources.put((width, height), content);
            resources.drawn(&device, &queue)
        };
        // The table carries over from mode to mode, on both. A Smoothed or
        // Live frame is ranked by the table as it was, once there is one, its
        // counts taken in before the next frame is drawn, whatever its mode;
        // Live's, too, before a still frame is recoloured by them.
        let mut twin = HistogramState::default();
        let mut late = None;
        for mode in [HistogramMode::Live, HistogramMode::Smoothed, HistogramMode::Frozen] {
            m.histogram = mode;
            let mut view = m.clone();
            for frame in 0..4 {
                let escapes = view.escape_frame();
                let own = Mandelbrot::histogram_of(&escapes);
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
                assert!(show(&mut resources, &view, true) == cpu, "{mode}, frame {frame}");
                let renderer = &resources.renderer;
                assert_eq!(
                    renderer.histogram.pending.is_some(),
                    late.is_some(),
                    "{mode}, frame {frame}"
                );
                assert_eq!(renderer.lags(), mode == HistogramMode::Live && late.is_some());
                if mode == HistogramMode::Live && frame % 2 == 1 {
                    // Still: recoloured by its own table, the image drawn
                    // waiting for its counts, and the CPU's.
                    let (counts, mode) = late.take().unwrap();
                    twin.update(counts, mode);
                    let settled = show(&mut resources, &view, false);
                    let renderer = &mut resources.renderer;
                    assert!(!renderer.lags());
                    assert!(settled == view.image(1), "{mode}, frame {frame}, settled");
                    let waited = renderer.render_to_image(&device, &queue, &view).unwrap();
                    assert!(settled == waited, "{mode}, frame {frame}: settled as waited for");
                }
                view.zoom_toward_offset((0.0, 0.0), 0.5);
                view.update_perturbation_state();
            }
        }
        // Into the histogram from another mapping, on the same escapes.
        m.mapping = Mapping::Cyclic;
        m.histogram = HistogramMode::Live;
        show(&mut resources, &m, true);
        m.mapping = Mapping::Histogram;
        assert!(show(&mut resources, &m, false) == m.image(1));
        // Frozen: the table the frame on show was ranked by, whatever comes.
        m.histogram = HistogramMode::Frozen;
        let iterated = resources.renderer.iterations_drawn();
        let frozen = resources.renderer.histogram.state.table().cloned();
        let mut deeper = m.clone();
        deeper.zoom_toward_offset((0.0, 0.0), 0.25);
        deeper.update_perturbation_state();
        let mut cpu = vec![0u8; (width * height * 4) as usize];
        deeper.colour_escapes_with(&deeper.escape_frame(), frozen.as_ref(), &mut cpu);
        assert!(show(&mut resources, &deeper, true) == cpu);
        let renderer = &resources.renderer;
        assert_eq!(renderer.iterations_drawn(), iterated + 1);
        assert_eq!(renderer.histogram.state.table(), frozen.as_ref());
        assert!(cpu != deeper.image(1), "a live table would rank the zoom anew");
    }

    /// Sums past what the device can bind are not made: that view is drawn
    /// plain rather than refined, and an anti-aliased dump has no GPU image.
    #[test]
    fn sums_the_gpu_cannot_bind_are_not_made() {
        // Room for the palette and the encode table, 64 KiB each, but not for
        // twelve bytes a pixel over twenty thousand pixels.
        let (device, queue) = gpu_binding_at_most(128 << 10);
        let mut m = Mandelbrot::default();
        m.set_resolution(200, 100);
        let mut renderer = MandelbrotRenderer::new(&device, &queue, &m, FRACTAL_FORMAT);
        assert!(renderer.render_to_image_antialiased(&device, &queue, &m, 4).is_none());
        assert!(renderer.render_to_image_antialiased(&device, &queue, &m, 1).is_some());

        // Nothing on show yet, nothing to refine; then sums too large to make.
        let uniforms = Uniforms::of(&m, (200, 100), subframe_offset(1));
        let colour = ColourParams::of(&m, 200);
        let mut encoder = device.create_command_encoder(&Default::default());
        assert!(!renderer.refine(&device, &queue, &mut encoder, (&uniforms, &colour), 1));
        renderer.ensure_offscreen(&device, 200, 100);
        assert!(!renderer.refine(&device, &queue, &mut encoder, (&uniforms, &colour), 1));

        // Nor is a view whose reference the device cannot hold: the period-3
        // bulb's runs the whole budget.
        m.set_resolution(16, 8);
        m.set_zoom(1e-7);
        m.max_iterations = 10_000;
        let m = in_the_bulb(m);
        assert!(m.perturbation_active());
        assert!(renderer.render_to_image_antialiased(&device, &queue, &m, 4).is_none());
    }

    /// Uniforms describe the view alone, a deep one by its orbit's table,
    /// whatever the GPU holds; and compare bitwise and by kind.
    #[test]
    fn uniforms_follow_the_view_and_compare_bitwise() {
        let of = |m: &Mandelbrot| Uniforms::of(m, (32, 32), PIXEL_CENTRE);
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
    }

    /// An orbit is uploaded once; a table rebuilt around the same orbit keeps
    /// the orbit's buffer; both are kept for a view that is shallow meanwhile,
    /// and dropped once nothing holds the orbit any more; a new colouring
    /// rewrites the palette, which both pipelines then draw with.
    #[test]
    fn sync_uploads_only_what_changed() {
        let (device, queue) = gpu();
        let mut m = seahorse(1e-20, 64, 48, 3000);
        let mut renderer = MandelbrotRenderer::new(&device, &queue, &m, FRACTAL_FORMAT);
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
            assert_eq!(renderer.palette_written, PaletteKey::of(&m));
        }

        // A new mapping, density or phase rewrites the map ahead of the table,
        // and only that: the table is the same one.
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
            assert_eq!(renderer.palette_written, PaletteKey::of(&m));
        }

        // The stripe table is uploaded once for its orbit and settings, and
        // again for new settings; a direct view needs none.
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

        // Kept, drawing a shallow view, while something holds the orbit.
        assert!(renderer.perturbation.is_some() && renderer.stripes.is_some());
        drop(m);
        assert!(renderer.sync(&device, &queue, &shallow));
        assert!(renderer.perturbation.is_none() && renderer.stripes.is_none());
    }

    /// An orbit past what the device can bind is not uploaded — where binding
    /// it would fail validation and take the process down — and one resident
    /// before it is dropped, so nothing describes it; the view is left to the
    /// CPU. A shallow view, which needs no orbit, still draws.
    #[test]
    fn an_orbit_past_the_binding_limit_is_left_to_the_cpu() {
        // Room for the palette and the encode table, 64 KiB each, which every
        // draw binds; a real device's floor is 128 MiB.
        const LIMIT: usize = 128 << 10;
        let (device, queue) = gpu_binding_at_most(LIMIT as u64);
        let short = seahorse(1e-20, 32, 32, 40);
        let long = in_the_bulb(seahorse(1e-20, 32, 32, 10_000));
        assert!(short.active_orbit().unwrap().values.len() * 16 <= LIMIT);
        assert!(long.active_orbit().unwrap().values.len() * 16 > LIMIT);
        let mut renderer = MandelbrotRenderer::new(&device, &queue, &long, FRACTAL_FORMAT);
        assert!(renderer.render_to_image(&device, &queue, &short).is_some());
        assert!(renderer.perturbation.is_some());

        assert!(renderer.render_to_image(&device, &queue, &long).is_none());
        assert!(!renderer.sync(&device, &queue, &long) && renderer.perturbation.is_none());
        let shallow = seahorse(0.01, 32, 32, 500);
        assert!(renderer.render_to_image(&device, &queue, &shallow).is_some());
    }

    /// The frame `resources` was last given, drawn in pieces, and how many
    /// times the GPU was waited for on the way.
    fn pieced(resources: &mut FractalResources, (device, queue): (&wgpu::Device, &wgpu::Queue)) -> (Vec<u8>, usize) {
        assert!(resources.needs_render, "a frame was put up");
        let mut waits = 0;
        loop {
            let mut encoder = device.create_command_encoder(&Default::default());
            resources.draw(device, queue, &mut encoder);
            if !resources.needs_render {
                return (read_back(device, queue, resources.shown().unwrap()), waits);
            }
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            waits += 1;
        }
    }

    /// A clock by which every piece takes as long as it should: a thousand
    /// pixels to start with, and no more from one to the next than that.
    fn steady() -> f64 {
        static TICKS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        40.0 * TICKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) as f64
    }

    /// [`resources`] that draw in pieces, by that clock.
    fn in_pieces(device: &wgpu::Device, queue: &wgpu::Queue, m: &Mandelbrot) -> FractalResources {
        FractalResources::in_pieces(MandelbrotRenderer::new(device, queue, m, FRACTAL_FORMAT), steady)
    }

    fn whole(m: &Mandelbrot, index: usize) -> (Uniforms, ColourParams) {
        let size = (m.width as u32, m.height as u32);
        (
            Uniforms::of(m, size, subframe_offset(index)),
            ColourParams::of(m, size.0),
        )
    }

    /// Drawn in pieces, a frame is the one drawn whole, to the bit: direct and
    /// perturbed, shaded and striped, ranked by a histogram however its table is
    /// kept; and so is it recoloured, and refined.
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
            let size = (96, 64);
            let mut pieced_up = in_pieces(&device, &queue, m);
            assert!(pieced_up.renderer.sync(&device, &queue, m));
            let (uniforms, colour) = whole(m, 0);
            pieced_up.put(size, FrameContent::Gpu { uniforms, colour });
            let (plain, waits) = pieced(&mut pieced_up, gpu);
            assert!(plain == m.image(1), "{} {}", m.zoom.x, m.histogram);
            assert!(waits >= 4, "{waits} pieces");

            // Averaged with its subframes.
            let mut refined = vec![];
            for index in 1..4 {
                let (uniforms, colour) = whole(m, index);
                pieced_up.put(
                    size,
                    FrameContent::Subframe {
                        uniforms,
                        colour,
                        index,
                    },
                );
                refined = pieced(&mut pieced_up, gpu).0;
            }
            if m.mapping != Mapping::Histogram {
                assert!(refined == m.image(4));
            }

            // Other colours, of the same escapes.
            let mut other = m.clone();
            other.selected_palette = 7;
            (other.mapping, other.histogram) = (Mapping::Histogram, HistogramMode::Live);
            assert!(pieced_up.renderer.sync(&device, &queue, &other));
            pieced_up.put(size, FrameContent::Recolour(ColourParams::of(&other, 96)));
            assert!(pieced(&mut pieced_up, gpu).0 == other.image(1));
        }
    }

    /// A frame given up part way, at any of its steps, leaves nothing of itself
    /// in the one drawn in its place, at its size or another; and the one on show
    /// stays until then.
    #[test]
    fn a_frame_given_up_part_way_leaves_nothing_behind() {
        let (device, queue) = gpu();
        let mut given_up = seahorse(0.01, 96, 64, 500);
        (given_up.mapping, given_up.histogram) = (Mapping::Histogram, HistogramMode::Live);
        let mut kept = seahorse(0.003, 64, 48, 400);
        (kept.mapping, kept.histogram) = (Mapping::Histogram, HistogramMode::Live);
        let mut resources = in_pieces(&device, &queue, &given_up);
        let mut finished = 0;
        for steps in 1..12 {
            let before = resources.shown().cloned();
            let (uniforms, colour) = whole(&given_up, 0);
            resources.put((96, 64), FrameContent::Gpu { uniforms, colour });
            for _ in 0..steps {
                let mut encoder = device.create_command_encoder(&Default::default());
                resources.draw(&device, &queue, &mut encoder);
                device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            }
            if resources.needs_render {
                assert!(resources.shown().cloned() == before);
            } else {
                // Not given up after all: its own frame, by its own counts.
                let drawn = read_back(&device, &queue, resources.shown().unwrap());
                assert!(drawn == given_up.image(1), "drawn in {steps}");
                finished += 1;
            }
            let (uniforms, colour) = whole(&kept, 0);
            resources.put((64, 48), FrameContent::Gpu { uniforms, colour });
            let drawn = pieced(&mut resources, (&device, &queue)).0;
            assert!(drawn == kept.image(1), "given up after {steps}");
        }
        assert!((1..11).contains(&finished), "{finished} of 11 were finished");
    }

    /// A CPU frame goes up in one step, between two drawn in pieces.
    #[test]
    fn a_cpu_frame_is_shown_at_once() {
        let (device, queue) = gpu();
        let m = seahorse(0.01, 64, 48, 300);
        let mut resources = in_pieces(&device, &queue, &m);
        resources.put((64, 48), FrameContent::Cpu(m.image(1)));
        let (shown, waits) = pieced(&mut resources, (&device, &queue));
        assert!(shown == m.image(1) && waits == 0);

        // Or straight away, from a buffer the caller keeps, in place of a frame
        // begun and not finished.
        let (uniforms, colour) = whole(&m, 0);
        resources.put((64, 48), FrameContent::Gpu { uniforms, colour });
        let mut encoder = device.create_command_encoder(&Default::default());
        resources.draw(&device, &queue, &mut encoder);
        assert!(resources.needs_render);
        let mut other = m.clone();
        other.set_resolution(40, 30);
        resources.upload(&device, &queue, (40, 30), &other.image(1));
        assert!(!resources.needs_render && resources.drawn(&device, &queue) == other.image(1));
    }
}
