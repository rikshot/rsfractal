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
    Frame, MandelbrotRenderer, PLANE, Planes, Points, STORAGE, WORK_HEADER, WRITABLE, bind_group, buffer, plane_out,
    uniform, uniform_size,
};
use crate::timer::GpuTimer;
use crate::timer::Timed;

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

pub(super) const NEW_LINE: u32 = u32::MAX;

/// The most new points in a frame, until the first are timed.
const FIRST_POINTS: usize = 100_000;

/// In place of the first pixel's column, if the planes hold a point per pixel.
pub(super) const NO_LATTICE: u32 = u32::MAX;

/// As many lines as fit the uniform buffer that the fractal shaders read.
pub(super) const MOST_LINES: usize = 1 << 14;

/// What the points' values depend on besides their position.
#[derive(Clone, PartialEq)]
pub(super) struct Kind {
    size: (u32, u32),
    rotation: f64,
    bailout: f32,
    shaded: bool,
    stripes: Stripes,
}

impl Kind {
    pub(super) fn of(mandelbrot: &Mandelbrot) -> Self {
        Self {
            size: (mandelbrot.width as u32, mandelbrot.height as u32),
            rotation: mandelbrot.rotation,
            bailout: mandelbrot.bailout,
            shaded: mandelbrot.shading.active(),
            stripes: mandelbrot.stripes,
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

    /// The widest gap between lines at `x`.
    fn gap(self, x: f64) -> f64 {
        GAP.max(GAP_PER_SPEED * self.speed(x))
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

/// What the lines for some pixels start from.
struct Kept {
    /// Beyond the first and the last pixel, by half a gap.
    ends: (f64, f64),
    motion: Motion,
    /// The old ones that are still useful.
    lines: Vec<Line>,
    /// How wide each gap is, relative to the limit there.
    wide: Vec<f64>,
}

impl Kept {
    fn new(old: &[f64], size: u32, motion: Motion) -> Self {
        let size = size as f64;
        let ends = (-0.5 * motion.gap(0.0), size + 0.5 * motion.gap(size));
        // Drop a line if the gap without it is still narrow enough. The margin stops a gap that was
        // just split from closing again.
        let mut lines: Vec<Line> = Vec::with_capacity(old.len());
        let mut coming = (0..)
            .zip(old)
            .map(|(from, &x)| Line {
                at: motion.moved(x),
                from,
            })
            .filter(|line| line.at > ends.0 && line.at < ends.1)
            .peekable();
        while let Some(line) = coming.next() {
            let spare = matches!((lines.last(), coming.peek()), (Some(last), Some(next))
                if next.at - last.at <= 0.9 * motion.gap(line.at));
            if !spare {
                lines.push(line);
            }
        }
        let wide = lines
            .windows(2)
            .map(|pair| (pair[1].at - pair[0].at) / motion.gap(0.5 * (pair[0].at + pair[1].at)))
            .collect();
        Self {
            ends,
            motion,
            lines,
            wide,
        }
    }

    /// The kept lines and new ones.
    fn filled(&self, effort: Effort) -> Vec<Line> {
        let Self {
            ends: (start, end),
            motion,
            lines: kept,
            wide,
        } = self;
        let new = |at: f64| Line { at, from: NEW_LINE };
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
                let step = coarse * motion.gap(at) * (-(i as f64 * 0.618_034).fract()).exp2();
                at += towards * step;
                ((to - at) * towards > 0.0).then_some(at)
            })
        };
        let mut lines: Vec<Line> = Vec::with_capacity(kept.len() + splits);
        let (Some(first), Some(last)) = (kept.first(), kept.last()) else {
            lines.extend(march(*start, *end).map(new));
            return lines;
        };
        lines.extend(march(first.at, *start).map(new));
        lines.reverse();
        for (i, &line) in kept.iter().enumerate() {
            lines.push(line);
            let Some(&wide) = wide.get(i) else {
                break;
            };
            let next = kept[i + 1].at;
            if wide > 4.0 * coarse {
                lines.extend(march(line.at, next - 0.3 * coarse * motion.gap(next)).map(new));
            } else if wide >= limit {
                lines.push(new(0.5 * (line.at + next)));
            }
        }
        lines.extend(march(last.at, *end).map(new));
        lines
    }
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
    /// The points on a new column or row.
    fn new_points(&self) -> usize {
        let kept = |lines: &[Line]| lines.iter().filter(|line| line.from != NEW_LINE).count();
        self.columns.len() * self.rows.len() - kept(&self.columns) * kept(&self.rows)
    }

    /// The finest plan with at most `most` new points.
    fn finest(old: [&[f64]; 2], size: (u32, u32), [x, y]: [Motion; 2], most: usize) -> Self {
        let (columns, rows) = (Kept::new(old[0], size.0, x), Kept::new(old[1], size.1, y));
        let plan = |split, coarse| {
            let effort = Effort { split, coarse };
            Self {
                columns: columns.filled(effort),
                rows: rows.filled(effort),
            }
        };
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
    /// The most new points in a frame, set by how long the last ones took.
    most_points: usize,
    /// The last frame's.
    pub(super) new_points: usize,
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
    fn new(renderer: &MandelbrotRenderer, device: &wgpu::Device, kind: &Kind, place: &Place) -> Self {
        use wgpu::BufferUsages as Usage;
        let size @ (width, height) = kind.size;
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
            Usage::UNIFORM | Usage::COPY_DST,
        );
        let extra = kind.shaded || kind.stripes.enabled;
        let planes = [(); 2].map(|()| renderer.planes_with(device, size, extra, work.clone(), &screen));
        // A dispatch can't read and write the same texture, even an unused one.
        let no_extra = super::no_extra(device);
        let carry = |from: &Planes, to: &Planes| {
            bind_group(
                device,
                &renderer.pipelines.carry_layout,
                &[
                    params.as_entire_binding(),
                    lines_from.as_entire_binding(),
                    wgpu::BindingResource::TextureView(&from.escape),
                    wgpu::BindingResource::TextureView(from.extra.as_ref().unwrap_or(&no_extra)),
                    wgpu::BindingResource::TextureView(&to.escape),
                    wgpu::BindingResource::TextureView(to.extra.as_ref().unwrap_or(&renderer.no_extra)),
                    work.as_entire_binding(),
                ],
            )
        };
        Self {
            carries: [carry(&planes[0], &planes[1]), carry(&planes[1], &planes[0])],
            planes,
            kind: kind.clone(),
            place: place.clone(),
            columns: Vec::new(),
            rows: Vec::new(),
            work,
            screen,
            lines_from,
            params,
            most_points: FIRST_POINTS,
            new_points: 0,
            frames: 0,
        }
    }

    pub(super) fn took(&mut self, points: usize, ms: f64) {
        self.most_points = paced(self.most_points, points, ms);
    }
}

impl MandelbrotRenderer {
    /// Draws a frame of a moving view into the offscreen target, and keeps its points for the next.
    pub(super) fn show_moving(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        frame: &Frame,
        kind: &Kind,
        timer: Option<&GpuTimer>,
    ) {
        let mut lattice = match self.lattice.take() {
            Some(lattice) if lattice.kind == *kind => lattice,
            _ => Lattice::new(self, device, kind, &frame.place),
        };

        let (scale, [x, y]) = frame.place.motion_from(&lattice.place);
        let motion = [x, y].map(|offset| Motion { scale, offset });
        let old = [&lattice.columns[..], &lattice.rows[..]];
        let plan = Plan::finest(old, kind.size, motion, lattice.most_points);
        let points = plan.new_points();
        lattice.new_points = points;
        let Plan { columns, rows } = plan;

        let size = [columns.len() as u32, rows.len() as u32];
        let both = || columns.iter().chain(&rows);
        let from: Vec<u32> = both().map(|line| line.from).collect();
        let at: Vec<f32> = both().map(|line| line.at as f32).collect();
        let screen: Vec<u32> = nearest(&columns, kind.size.0)
            .chain(nearest(&rows, kind.size.1))
            .collect();
        queue.write_buffer(&lattice.lines_from, 0, bytemuck::cast_slice(&from));
        queue.write_buffer(&self.lines, 0, bytemuck::cast_slice(&at));
        queue.write_buffer(&lattice.screen, 0, bytemuck::cast_slice(&screen));
        lattice.frames = lattice.frames.wrapping_add(1);
        let params = Carry {
            size,
            budget: frame.uniforms.max_iterations(),
            zoom: scale.log2() as f32,
            seed: lattice.frames,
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
        let mut pace = self.pace.take();
        let writes = pace.as_mut().and_then(|pace| pace.times(Timed::Points(points)));
        self.iterate(
            queue,
            encoder,
            &lattice.planes[0],
            &frame.uniforms,
            Points::Listed(size),
            writes,
        );
        self.pace = pace;
        let target = &self.offscreen.as_ref().expect("made for the frame").view;
        let ends = timer.map(GpuTimer::ends);
        self.colour(queue, encoder, &lattice.planes[0], target, &frame.colour, ends);

        lattice.place = frame.place.clone();
        lattice.columns = columns.iter().map(|line| line.at).collect();
        lattice.rows = rows.iter().map(|line| line.at).collect();
        self.lattice = Some(lattice);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn next_lines(old: &[f64], size: u32, motion: Motion, effort: Effort) -> Vec<Line> {
        Kept::new(old, size, motion).filled(effort)
    }

    /// The average gap relative to a full quality frame's.
    fn coarseness(plan: &Plan, [x, y]: [Motion; 2]) -> f64 {
        let along = |lines: &[Line], motion: Motion| {
            let gaps = lines.windows(2).map(|pair| {
                let middle = 0.5 * (pair[0].at + pair[1].at);
                (pair[1].at - pair[0].at) / (MEAN_GAP * motion.gap(middle))
            });
            gaps.sum::<f64>() / (lines.len().max(2) - 1) as f64
        };
        (along(&plan.columns, x) * along(&plan.rows, y)).sqrt()
    }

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
        let gap = |x: f64| 1.25 * motion.gap(x);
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
                coarse = coarseness(&plan, motion);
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
