//! Draws a zooming view fast by keeping most of the last frame's points.
//!
//! The points are where a set of columns crosses a set of rows, at any spacing. As the view zooms
//! in, the lines move apart, and new ones are only added where the gap gets too wide. The faster
//! the picture moves at a point, the wider the gap may be, so the edges are coarser than the
//! centre. If the new points would take longer than [`BUDGET_MS`], only the widest gaps get a line,
//! and the whole picture gets coarser until the view is easier.
//!
//! The result is close to the exact frame but not equal to it.

use rsfractal_mandelbrot::mandelbrot::{Mandelbrot, Place};
use rsfractal_mandelbrot::stripes::Stripes;

use super::{
    ColourParams, MandelbrotRenderer, PLANE, Planes, STORAGE, Uniforms, WORK_HEADER, WRITABLE, bind_group, buffer,
    plane_out, uniform, uniform_size,
};
use crate::timer::{GpuTimer, Pace};

/// For the iteration alone. A 60 Hz frame is 16.7 ms.
const BUDGET_MS: f64 = 10.0;

/// The most pixels between lines where nothing moves.
const GAP: f64 = 1.5;

/// The average gap, relative to the widest: splitting halves a gap, so they range over a factor of
/// two.
const MEAN_GAP: f64 = 0.74;

/// How much wider the gap may be per pixel that the picture moves in a frame.
const GAP_PER_SPEED: f64 = 0.08;

/// If even the parts with no lines yet have too many points, their gaps are widened in steps of this
/// much, up to [`COARSEST`].
const COARSER: f64 = 1.25;
const COARSEST: f64 = 16.0;

const NEW_LINE: u32 = u32::MAX;

/// The most new points in a frame, until the first are timed.
const FIRST_POINTS: usize = 100_000;

/// In place of the first pixel's column, if the planes hold a point per pixel.
pub(super) const NO_LATTICE: u32 = u32::MAX;

/// As many lines as fit the uniform buffer that the fractal shaders read.
pub(super) const MOST_LINES: usize = 1 << 14;

/// What the points' values depend on besides their position.
#[derive(Clone, PartialEq)]
struct Kind {
    size: (u32, u32),
    rotation: f64,
    bailout: f32,
    shaded: bool,
    stripes: Stripes,
}

/// Lets a [`super::Frame`] reuse points.
pub(super) struct Moving {
    place: Place,
    kind: Kind,
    budget: u32,
}

impl Moving {
    pub(super) fn of(mandelbrot: &Mandelbrot) -> Self {
        Self {
            place: mandelbrot.place(),
            kind: Kind {
                size: (mandelbrot.width as u32, mandelbrot.height as u32),
                rotation: mandelbrot.rotation,
                bailout: mandelbrot.bailout,
                shaded: mandelbrot.shading.active(),
                stripes: mandelbrot.stripes,
            },
            budget: mandelbrot.max_iterations as u32,
        }
    }
}

/// How a coordinate moved since the last frame: `x` is now at `x * scale + offset`.
#[derive(Clone, Copy)]
struct Motion {
    scale: f64,
    offset: f64,
}

impl Motion {
    fn moved(self, x: f64) -> f64 {
        x * self.scale + self.offset
    }

    /// Pixels per frame at `x`.
    fn speed(self, x: f64) -> f64 {
        (x - (x - self.offset) / self.scale).abs()
    }
}

/// A column or row of points.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Line {
    /// In pixels.
    at: f64,
    /// Its index in the last frame, or [`NEW_LINE`].
    from: u32,
}

/// How many lines to add.
#[derive(Clone, Copy)]
struct Effort {
    /// The share of the gaps to split, of those that are too wide. The widest go first.
    split: f64,
    /// How much wider than now the gaps may be where there are no lines yet.
    coarse: f64,
}

/// The lines for `size` pixels: the `old` ones that are still useful, and new ones.
fn next_lines(old: &[f64], size: u32, motion: Motion, effort: Effort) -> Vec<Line> {
    let size = size as f64;
    let gap = |x: f64| GAP.max(GAP_PER_SPEED * motion.speed(x));
    let new = |at: f64| Line { at, from: NEW_LINE };

    // Drop a line if the gap without it is still narrow enough. The margin stops a gap that was
    // just split from closing again.
    let mut kept: Vec<Line> = Vec::with_capacity(old.len());
    let mut coming = (0..)
        .zip(old)
        .map(|(from, &x)| Line {
            at: motion.moved(x),
            from,
        })
        .filter(|line| line.at > -0.5 * gap(0.0) && line.at < size + 0.5 * gap(size))
        .peekable();
    while let Some(line) = coming.next() {
        let spare = matches!((kept.last(), coming.peek()), (Some(last), Some(next))
            if next.at - last.at <= 0.9 * gap(line.at));
        if !spare {
            kept.push(line);
        }
    }

    // How wide each gap is, relative to the limit there.
    let wide: Vec<f64> = kept
        .windows(2)
        .map(|pair| (pair[1].at - pair[0].at) / gap(0.5 * (pair[0].at + pair[1].at)))
        .collect();
    let wanted = wide.iter().sum::<f64>() / MEAN_GAP;
    let coarse = (wanted / wide.len().max(1) as f64).max(1.0) * effort.coarse;
    let splits = ((wanted - wide.len() as f64) * effort.split).max(0.0) as usize;
    let splits = splits.min(wide.len());
    let limit = match splits {
        0 => f64::INFINITY,
        _ => {
            let mut widest = wide.clone();
            *widest.select_nth_unstable_by(splits - 1, |a, b| b.total_cmp(a)).1
        }
    };

    // New lines from `from` on, until one is within half a gap of `to`. The gaps range evenly over a
    // factor of two, as splitting leaves them, so that they don't all split in the same frame.
    let march = |from: f64, to: f64| {
        let towards = (to - from).signum();
        let mut at = from;
        (0..).map_while(move |i: u32| {
            let step = coarse * gap(at) * (-(i as f64 * 0.618_034).fract()).exp2();
            at += towards * step;
            ((to - at) * towards > 0.0).then_some(at)
        })
    };
    let mut lines: Vec<Line> = Vec::with_capacity(size as usize);
    let (Some(first), Some(last)) = (kept.first(), kept.last()) else {
        lines.extend(march(-0.5 * gap(0.0), size + 0.5 * gap(size)).map(new));
        return lines;
    };
    lines.extend(march(first.at, -0.5 * gap(0.0)).map(new));
    lines.reverse();
    for (i, &line) in kept.iter().enumerate() {
        lines.push(line);
        let Some(&wide) = wide.get(i) else {
            break;
        };
        let next = kept[i + 1].at;
        if wide > 4.0 * coarse {
            lines.extend(march(line.at, next - 0.3 * coarse * gap(next)).map(new));
        } else if wide >= limit {
            lines.push(new(0.5 * (line.at + next)));
        }
    }
    lines.extend(march(last.at, size + 0.5 * gap(size)).map(new));
    lines
}

/// The line nearest to each pixel's centre.
fn nearest(lines: &[Line], size: u32) -> impl Iterator<Item = u32> {
    let mut line = 0;
    (0..size).map(move |pixel| {
        let centre = pixel as f64 + 0.5;
        while line + 1 < lines.len() && (lines[line + 1].at - centre).abs() <= (lines[line].at - centre).abs() {
            line += 1;
        }
        line as u32
    })
}

struct Plan {
    columns: Vec<Line>,
    rows: Vec<Line>,
}

impl Plan {
    fn new(old: [&[f64]; 2], (width, height): (u32, u32), [x, y]: [Motion; 2], effort: Effort) -> Self {
        Self {
            columns: next_lines(old[0], width, x, effort),
            rows: next_lines(old[1], height, y, effort),
        }
    }

    /// The points on a new column or row.
    fn new_points(&self) -> usize {
        let kept = |lines: &[Line]| lines.iter().filter(|line| line.from != NEW_LINE).count();
        self.columns.len() * self.rows.len() - kept(&self.columns) * kept(&self.rows)
    }

    /// The finest plan with at most `most` new points.
    fn finest(old: [&[f64]; 2], size: (u32, u32), motion: [Motion; 2], most: usize) -> Self {
        let plan = |split, coarse| Self::new(old, size, motion, Effort { split, coarse });
        let fits = |plan: &Self| {
            let lines = plan.columns.len() <= size.0 as usize && plan.rows.len() <= size.1 as usize;
            lines && plan.new_points() <= most
        };
        let mut coarse = 1.0;
        let mut best = plan(0.0, coarse);
        while !fits(&best) && coarse < COARSEST {
            coarse *= COARSER;
            best = plan(0.0, coarse);
        }
        // Halve the range of the share until it's close enough.
        let mut share = 0.0;
        for halvings in 0..=10 {
            let step = 0.5f64.powi(halvings);
            let finer = plan(share + step, coarse);
            if fits(&finer) {
                share += step;
                best = finer;
                if share >= 1.0 {
                    break;
                }
            }
        }
        best
    }

    /// The average gap relative to a full quality frame's, for a given motion.
    fn coarseness(&self, [x, y]: [Motion; 2]) -> f64 {
        let along = |lines: &[Line], motion: Motion| {
            let gaps = lines.windows(2).map(|pair| {
                let middle = 0.5 * (pair[0].at + pair[1].at);
                (pair[1].at - pair[0].at) / (MEAN_GAP * GAP.max(GAP_PER_SPEED * motion.speed(middle)))
            });
            gaps.sum::<f64>() / (lines.len().max(2) - 1) as f64
        };
        (along(&self.columns, x) * along(&self.rows, y)).sqrt()
    }
}

/// The most points for the next frame, after `points` took `ms`.
fn paced(most: usize, points: usize, ms: f64) -> usize {
    // Fewer don't help: the time is then that of the slowest point alone, which can take 100,000
    // steps.
    const FEWEST: usize = 20_000;
    let change = match BUDGET_MS / ms.max(0.01) {
        spare if spare > 1.3 => spare.min(4.0).sqrt(),
        tight => tight.clamp(0.7, 1.05),
    };
    let fitting = (points as f64 * change) as usize;
    if ms > BUDGET_MS {
        most.min(fitting).max(FEWEST)
    } else {
        // The frame may not have needed all it was allowed.
        most.max(fitting)
    }
}

/// Must match `Carry` in `carry.wgsl`.
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
struct Carry {
    size: [u32; 2],
    budget: u32,
    zoom: f32,
    seed: u32,
    padding: [u32; 3],
}

/// The last frame's points, and what the next needs to take them over.
pub(super) struct Lattice {
    kind: Kind,
    place: Place,
    columns: Vec<f64>,
    rows: Vec<f64>,
    /// The first holds the last frame.
    planes: [Planes; 2],
    /// `carries[i]` copies from the planes that were first when it was made at `i`.
    carries: [wgpu::BindGroup; 2],
    work: wgpu::Buffer,
    /// Each pixel's column, then row.
    screen: wgpu::Buffer,
    lines_from: wgpu::Buffer,
    params: wgpu::Buffer,
    /// `None` if [`Self::took`] is told instead.
    pace: Option<Pace>,
    /// The most new points in a frame, set by how long the last ones took.
    most_points: usize,
    /// The last frame's new points, and [`Plan::coarseness`].
    pub(super) last: (usize, f64),
    frames: u32,
}

pub(super) fn carry_layout() -> [wgpu::BindingType; 7] {
    [
        uniform::<Carry>(),
        STORAGE,
        PLANE,
        PLANE,
        plane_out(super::ESCAPE_FORMAT),
        plane_out(super::EXTRA_FORMAT),
        WRITABLE,
    ]
}

impl Lattice {
    fn new(renderer: &MandelbrotRenderer, device: &wgpu::Device, queue: &wgpu::Queue, moving: &Moving) -> Self {
        use wgpu::BufferUsages as Usage;
        let size @ (width, height) = moving.kind.size;
        let words = |label, count: u32, usage| buffer(device, label, 4 * count as u64, usage | Usage::COPY_DST);
        // Room for every point as a stray too.
        let work = words(
            "listed pixels",
            4 + 2 * width * height,
            Usage::STORAGE | Usage::COPY_SRC,
        );
        let screen = words("lines of the screen", width + height, Usage::STORAGE);
        let lines_from = words("lines kept", width + height, Usage::STORAGE);
        let params = buffer(
            device,
            "carry uniforms",
            uniform_size::<Carry>(),
            Usage::UNIFORM | Usage::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        );
        let extra = moving.kind.shaded || moving.kind.stripes.enabled;
        let planes = [(); 2].map(|()| renderer.planes_with(device, size, extra, work.clone(), &screen));
        // A dispatch can't read and write the same texture, even an unused one.
        let no_extra = super::no_extra(device);
        let carry = |from: &Planes, to: &Planes| {
            let view = |texture: &wgpu::Texture| texture.create_view(&Default::default());
            let extra = |planes: &Planes, none: &wgpu::TextureView| planes.extra.as_ref().map_or(none.clone(), view);
            bind_group(
                device,
                &renderer.pipelines.carry_layout,
                &[
                    params.as_entire_binding(),
                    lines_from.as_entire_binding(),
                    wgpu::BindingResource::TextureView(&view(&from.escape)),
                    wgpu::BindingResource::TextureView(&extra(from, &no_extra)),
                    wgpu::BindingResource::TextureView(&view(&to.escape)),
                    wgpu::BindingResource::TextureView(&extra(to, &renderer.no_extra)),
                    work.as_entire_binding(),
                ],
            )
        };
        Self {
            carries: [carry(&planes[0], &planes[1]), carry(&planes[1], &planes[0])],
            planes,
            kind: moving.kind.clone(),
            place: moving.place.clone(),
            columns: Vec::new(),
            rows: Vec::new(),
            work,
            screen,
            lines_from,
            params,
            pace: renderer.pace.as_ref().and_then(|_| Pace::new(device, queue)),
            most_points: FIRST_POINTS,
            last: (0, 1.0),
            frames: 0,
        }
    }

    pub(super) fn took(&mut self, points: usize, ms: f64) {
        self.most_points = paced(self.most_points, points, ms);
    }
}

impl MandelbrotRenderer {
    /// Draws a frame of a moving view into the offscreen target, and keeps its points for the next.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn show_moving(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        moving: &Moving,
        uniforms: &Uniforms,
        colour: &ColourParams,
        timer: Option<&GpuTimer>,
    ) {
        let mut lattice = match self.lattice.take() {
            Some(lattice) if lattice.kind == moving.kind => lattice,
            _ => Lattice::new(self, device, queue, moving),
        };
        if let Some(pace) = &mut lattice.pace
            && let Some((ms, points)) = pace.advance(device, encoder)
        {
            lattice.took(points, ms);
        }

        let (scale, [x, y]) = moving.place.motion_from(&lattice.place);
        let motion = [x, y].map(|offset| Motion { scale, offset });
        let old = [&lattice.columns[..], &lattice.rows[..]];
        let plan = Plan::finest(old, moving.kind.size, motion, lattice.most_points);
        let points = plan.new_points();
        lattice.last = (points, plan.coarseness(motion));
        let Plan { columns, rows } = plan;

        let size = [columns.len() as u32, rows.len() as u32];
        let both = || columns.iter().chain(&rows);
        let from: Vec<u32> = both().map(|line| line.from).collect();
        let at: Vec<f32> = both().map(|line| line.at as f32).collect();
        let screen: Vec<u32> = nearest(&columns, moving.kind.size.0)
            .chain(nearest(&rows, moving.kind.size.1))
            .collect();
        queue.write_buffer(&lattice.lines_from, 0, bytemuck::cast_slice(&from));
        self.write_lines(queue, &at);
        queue.write_buffer(&lattice.screen, 0, bytemuck::cast_slice(&screen));
        lattice.frames = lattice.frames.wrapping_add(1);
        let params = Carry {
            size,
            budget: moving.budget,
            zoom: scale.log2() as f32,
            seed: lattice.frames,
            padding: [0; 3],
        };
        queue.write_buffer(&lattice.params, 0, bytemuck::bytes_of(&params));

        encoder.clear_buffer(&lattice.work, 0, Some(WORK_HEADER));
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("carry"),
                timestamp_writes: timer.map(GpuTimer::begins),
            });
            pass.set_pipeline(self.pipelines.carry());
            pass.set_bind_group(0, &lattice.carries[0], &[]);
            pass.dispatch_workgroups(size[0].div_ceil(8), size[1].div_ceil(8), 1);
        }
        // From here on, the first planes hold this frame.
        lattice.planes.swap(0, 1);
        lattice.carries.swap(0, 1);
        let writes = lattice.pace.as_mut().and_then(|pace| pace.times(points));
        self.iterate_listed(queue, encoder, &lattice.planes[0], uniforms, size, writes);
        let target = &self.offscreen.as_ref().expect("made for the frame").view;
        let ends = timer.map(GpuTimer::ends);
        self.colour(queue, encoder, &lattice.planes[0], target, colour, ends);

        lattice.place = moving.place.clone();
        lattice.columns = columns.iter().map(|line| line.at).collect();
        lattice.rows = rows.iter().map(|line| line.at).collect();
        self.lattice = Some(lattice);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ZOOM: Motion = Motion {
        scale: 1.0 / 0.96,
        offset: -400.0 / 24.0,
    };

    fn positions(lines: &[Line]) -> Vec<f64> {
        lines.iter().map(|line| line.at).collect()
    }

    const FULL: Effort = Effort {
        split: 1.0,
        coarse: 1.0,
    };

    fn assert_covers(lines: &[Line], size: u32, motion: Motion) {
        let gap = |x: f64| 1.25 * GAP.max(GAP_PER_SPEED * motion.speed(x));
        assert!(lines[0].at <= 0.5 * gap(0.0) && lines[lines.len() - 1].at >= size as f64 - 0.5 * gap(size as f64));
        for pair in lines.windows(2) {
            let (a, b) = (pair[0].at, pair[1].at);
            assert!(a < b && b - a <= gap(a).max(gap(b)), "{a} to {b}");
        }
    }

    #[test]
    fn a_zoom_adds_few_lines_and_leaves_no_wide_gap() {
        let (size, focus) = (1000, 400.0);
        let mut old = Vec::new();
        for frame in 0..80 {
            let lines = next_lines(&old, size, ZOOM, FULL);
            assert_covers(&lines, size, ZOOM);
            for line in lines.iter().filter(|line| line.from != NEW_LINE) {
                assert_eq!(line.at, ZOOM.moved(old[line.from as usize]));
            }
            let new = lines.iter().filter(|line| line.from == NEW_LINE).count();
            assert!(
                frame == 0 || new * 100 < 5 * size as usize,
                "{new} of {} lines",
                lines.len()
            );
            old = positions(&lines);
        }
        // Fine around the focus.
        let near = old.iter().filter(|&&x| (x - focus).abs() < 50.0).count();
        assert!(near > 80, "{near}");
    }

    #[test]
    fn other_motions_are_covered_too() {
        let still = Motion {
            scale: 1.0,
            offset: 0.0,
        };
        let first = next_lines(&[], 1000, still, FULL);
        assert_covers(&first, 1000, still);
        assert!(first.iter().all(|line| line.from == NEW_LINE));
        // Nothing moved, so nothing is new.
        let again = next_lines(&positions(&first), 1000, still, FULL);
        assert!(again.iter().all(|line| line.from != NEW_LINE));
        // A zoom out, and pans, one of them off the old lines altogether.
        for (scale, offset) in [(0.96, 20.0), (1.0, 300.0), (1.0, -300.0), (1.0, 5000.0)] {
            let motion = Motion { scale, offset };
            assert_covers(&next_lines(&positions(&first), 1000, motion, FULL), 1000, motion);
        }
    }

    #[test]
    fn a_costly_view_gets_coarser_and_recovers() {
        let size = (1000, 600);
        let motion = [ZOOM, ZOOM];
        let mut old = [Vec::new(), Vec::new()];
        let mut fly = |frames: usize, most: usize| {
            let mut coarse = 0.0;
            for frame in 0..frames {
                let plan = Plan::finest([&old[0], &old[1]], size, motion, most);
                assert!(plan.new_points() <= most, "{} at {frame}", plan.new_points());
                coarse = plan.coarseness(motion);
                old = [positions(&plan.columns), positions(&plan.rows)];
            }
            coarse
        };
        let settled = fly(80, usize::MAX);
        assert!(settled < 1.1, "{settled}");
        let costly = fly(80, 3_000);
        assert!((1.5..5.0).contains(&costly), "{costly}");
        let recovered = fly(80, 60_000);
        assert!(recovered < 1.1, "{recovered}");
    }

    #[test]
    fn the_points_settle_at_what_the_budget_allows() {
        // A fixed cost, for the slowest point, and one per point.
        let ms = |points: usize| 3.0 + points as f64 * 1e-4;
        let mut most = FIRST_POINTS;
        let mut points = FIRST_POINTS;
        for _ in 0..30 {
            most = paced(most, points, ms(points));
            points = most.min(1_000_000);
        }
        assert!(
            (0.8 * BUDGET_MS..=1.3 * BUDGET_MS).contains(&ms(points)),
            "{}",
            ms(points)
        );
        // A frame that needs fewer keeps its allowance.
        assert_eq!(paced(50_000, 100, 1.0), 50_000);
    }

    #[test]
    fn each_pixel_takes_its_nearest_line() {
        let lines = [0.2, 1.4, 4.0].map(|at| Line { at, from: NEW_LINE });
        assert_eq!(nearest(&lines, 5).collect::<Vec<_>>(), [0, 1, 1, 2, 2]);
    }
}
