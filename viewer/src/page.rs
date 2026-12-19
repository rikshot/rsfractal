//! The viewer on a web page, whose frames may not wait for anything: a browser
//! forbids its main thread to, be it for the GPU, for another thread, or, to the
//! visitor's mind, for seconds of a thread's own work.
//!
//! So everything a window's frame does in place is here begun and then looked in
//! on, a frame at a time: the GPU draws in pieces
//! ([`FractalResources::in_pieces`]); the benchmark flight's step, and a frame
//! drawn by the CPU, run on another thread as a search for a reference does
//! anywhere. Meanwhile the frame before stays on show. The images are the
//! window's own.
//!
//! A frame under way is let finish when the view moves on, as a drag would
//! otherwise show nothing until it stopped; one the visitor has left altogether,
//! by a reset say, is given up.

use std::time::Duration;

use rsfractal_gpu::{FractalResources, FrameContent, wgpu};
use rsfractal_mandelbrot::antialias::Refinement;
use rsfractal_mandelbrot::cancel::{Cancel, Cancelled};
use rsfractal_mandelbrot::flight;
use rsfractal_mandelbrot::mandelbrot::{Mandelbrot, PIXEL_CENTRE};

use crate::viewer::{FrameKey, Screen, Viewer};
use crate::work::{Spawn, Work, finished};

/// The largest frame the CPU anti-aliases on a page, in pixels: a little over
/// 4K UHD. The sums take twelve bytes a pixel and the subframe four more, in a
/// heap of a gigabyte; past this the frame stays plain rather than risk running
/// out.
const MAX_REFINED_AREA: usize = 1 << 23;

/// A viewer on a web page. Its panel is the viewer's own ([`Viewer::ui`]); its
/// frames are drawn by [`Self::prepare`].
pub struct Page {
    pub viewer: Viewer,
    step: Option<Work<Step>>,
    render: Option<Work<Render>>,
    /// The frame a CPU render under way refines, if it draws a subframe: a
    /// change of the view makes that worthless.
    refines: Option<FrameKey>,
    /// The CPU's frame on show, which its subframes are averaged into, or a
    /// buffer to draw the next into.
    pixels: Vec<u8>,
}

/// What a page shows its frames on.
pub enum Canvas<'a> {
    /// The browser's GPU: frames are drawn by [`crate::paint::FractalCallback`],
    /// whose resources these are.
    Gpu(&'a wgpu::Device, &'a wgpu::Queue, &'a mut FractalResources),
    /// No GPU: the CPU draws every frame, and egui shows it.
    Texture(&'a egui::Context),
}

/// A step of the flight, and the view it led to, its reference found.
struct Step {
    route: flight::Flight,
    view: Mandelbrot,
    /// Whether it flies on.
    alive: bool,
}

/// A frame drawn by the CPU, or the next subframe of one. Cancelled, it is drawn
/// part way, and only its buffers are of use.
struct Render {
    /// The view it is of, its reference found.
    view: Mandelbrot,
    pixels: Vec<u8>,
    refinement: Refinement,
    samples: usize,
}

impl Page {
    /// A page that runs its work by `spawn`, and draws by the CPU alone unless
    /// it has a `gpu`.
    pub fn new(spawn: Spawn, gpu: bool) -> Self {
        let mut viewer = Viewer::default();
        viewer.spawn = spawn;
        viewer.gpu_rendering = gpu;
        viewer.dense = true;
        if !gpu {
            viewer.screen = Screen::Texture(None);
        }
        Self {
            viewer,
            step: None,
            render: None,
            refines: None,
            pixels: Vec::new(),
        }
    }

    /// Prepares this frame of the fractal, after egui has applied this frame's
    /// input, as [`Viewer::prepare_fractal`] does a window's: takes up what is
    /// finished, and begins what is due, without waiting for either. How long
    /// until the next frame is to look for what is still to come, if anything
    /// is.
    pub fn prepare(&mut self, mut canvas: Canvas) -> Option<Duration> {
        let left = std::mem::take(&mut self.viewer.left);
        if left {
            self.abandon();
        }
        self.viewer.take_reference();
        self.take_render(&mut canvas);
        // A frame on its way to the GPU's screen.
        let drawing = matches!(&canvas, Canvas::Gpu(_, _, resources) if resources.needs_render);
        // Once the frame of the step before has been drawn, so that each is.
        if !drawing && self.render.is_none() {
            self.take_step();
        }
        let viewer = &mut self.viewer;
        if let (Some(flight), None) = (&viewer.flight, &self.step) {
            self.step = Some(Step::start(
                viewer.spawn,
                flight.route.clone(),
                viewer.mandelbrot.clone(),
            ));
        }

        if let (true, Canvas::Gpu(device, queue, resources)) = (viewer.gpu_rendering, &mut canvas) {
            let subframe = matches!(
                resources.frame.as_ref().map(|frame| &frame.content),
                Some(FrameContent::Subframe { .. })
            );
            let moved = viewer.last_frame_key.as_ref() != Some(&viewer.keys(&viewer.mandelbrot, true).0);
            if drawing && !left && !(subframe && moved) {
                return Some(Duration::ZERO);
            }
            viewer.update_reference_deferred();
            if resources.renderer.sync(device, queue, &viewer.mandelbrot) {
                // A frame the CPU was drawing until now is the GPU's to draw.
                if let Some(work) = self.render.take() {
                    work.cancel.cancel();
                }
                let refining = viewer.prepare_frame(resources, true);
                return if refining || resources.needs_render {
                    Some(Duration::ZERO)
                } else {
                    self.poll()
                };
            }
        } else if let Some(work) = viewer.reference_work.take() {
            // The CPU's frames find the reference themselves.
            work.cancel.cancel();
        }
        self.render_ahead();
        self.poll()
    }

    /// How long until a frame is to look for the work under way, if any is.
    fn poll(&self) -> Option<Duration> {
        let working = self.step.is_some() || self.render.is_some();
        // As often as frames come: each step and render is a frame to show.
        working
            .then_some(Duration::ZERO)
            .or_else(|| self.viewer.reference_poll())
    }

    /// Gives up what is being worked out and drawn of the view as it was.
    fn abandon(&self) {
        for cancel in [
            self.step.as_ref().map(|work| &work.cancel),
            self.render.as_ref().map(|work| &work.cancel),
        ] {
            cancel.inspect(|cancel| cancel.cancel());
        }
    }

    /// Takes up the flight's step, once it is done, unless the flight has ended
    /// meanwhile.
    fn take_step(&mut self) {
        let Some((cancel, step)) = finished(&mut self.step) else {
            return;
        };
        let viewer = &mut self.viewer;
        let Some(flight) = viewer.flight.as_mut().filter(|_| !cancel.is_cancelled()) else {
            return;
        };
        viewer.mandelbrot.follow(&step.view);
        viewer.mandelbrot.update_high_precision_position();
        if let Some(reference) = step.view.reference_update() {
            viewer.mandelbrot.adopt_reference(reference);
        }
        flight.route = step.route;
        if !step.alive {
            viewer.flight = None;
        }
    }

    /// Shows the CPU's frame, once it is done.
    fn take_render(&mut self, canvas: &mut Canvas) {
        let Some((cancel, render)) = finished(&mut self.render) else {
            return;
        };
        let viewer = &mut self.viewer;
        self.refines = None;
        (self.pixels, viewer.refinement) = (render.pixels, render.refinement);
        if cancel.is_cancelled() {
            // What was on show was drawn over: it is due again.
            viewer.last_frame_key = None;
            return;
        }
        let (key, colour_key) = viewer.keys(&render.view, false);
        match canvas {
            Canvas::Gpu(device, queue, resources) => resources.upload(device, queue, key.size, &self.pixels),
            Canvas::Texture(ctx) => {
                let size = [key.size.0 as usize, key.size.1 as usize];
                // Opaque, so premultiplied as it is.
                let image = egui::ColorImage::from_rgba_premultiplied(size, &self.pixels);
                match &mut viewer.screen {
                    Screen::Texture(Some(texture)) => texture.set(image, egui::TextureOptions::LINEAR),
                    screen => {
                        let texture = ctx.load_texture("fractal", image, egui::TextureOptions::LINEAR);
                        *screen = Screen::Texture(Some(texture));
                    }
                }
            }
        }
        (viewer.last_frame_key, viewer.last_colour_key) = (Some(key), Some(colour_key));
        viewer.subframes = render.samples;
        if let Some(reference) = render.view.reference_update() {
            viewer.mandelbrot.adopt_reference(reference);
        }
    }

    /// Begins the CPU's next frame, where the view has changed since the one on
    /// show, or its next subframe, unless one is under way.
    fn render_ahead(&mut self) {
        let viewer = &mut self.viewer;
        // Measured against the view as it is, for the key of its frame.
        viewer.mandelbrot.update_perturbation_state_deferred();
        let (key, colour_key) = viewer.keys(&viewer.mandelbrot, false);
        if let Some(work) = &self.render {
            if self.refines.as_ref().is_some_and(|refined| *refined != key) {
                work.cancel.cancel();
            }
            return;
        }
        let current =
            viewer.last_frame_key.as_ref() == Some(&key) && viewer.last_colour_key.as_ref() == Some(&colour_key);
        let refinable = viewer.mandelbrot.width * viewer.mandelbrot.height <= MAX_REFINED_AREA;
        let subframe = match (current, refinable && viewer.wants_subframe()) {
            (false, _) => None,
            (true, true) => Some(viewer.subframes),
            (true, false) => return,
        };
        let render = Render {
            view: viewer.mandelbrot.clone(),
            pixels: std::mem::take(&mut self.pixels),
            refinement: std::mem::take(&mut viewer.refinement),
            samples: subframe.unwrap_or(0) + 1,
        };
        self.refines = subframe.is_some().then_some(key);
        self.render = Some(render.start(viewer.spawn));
    }
}

impl Step {
    fn start(spawn: Spawn, mut route: flight::Flight, mut view: Mandelbrot) -> Work<Self> {
        let cancel = Cancel::new();
        let stop = cancel.clone();
        Work::start(spawn, cancel, move || {
            let alive = route.advance_cancellable(&mut view, Some(&stop)).unwrap_or(false);
            // Cancelled, the step is not taken up.
            let _ = view.update_perturbation_state_cancellable(Some(&stop));
            view.stripe_table();
            Self { route, view, alive }
        })
    }
}

impl Render {
    /// Draws the frame, or the subframe that makes it `samples`, elsewhere.
    fn start(mut self, spawn: Spawn) -> Work<Self> {
        let cancel = Cancel::new();
        let stop = cancel.clone();
        Work::start(spawn, cancel, move || {
            // Cancelled, the frame is not taken up.
            let _ = self.draw(&stop);
            self
        })
    }

    fn draw(&mut self, stop: &Cancel) -> Result<(), Cancelled> {
        if self.samples > 1 {
            if self.samples == 2 {
                self.refinement.restart();
            }
            return self.refinement.refine(&self.view, &mut self.pixels, Some(stop));
        }
        self.view.update_perturbation_state_cancellable(Some(stop))?;
        self.pixels.resize(self.view.width * self.view.height * 4, 0);
        self.view.render_cancellable(&mut self.pixels, PIXEL_CENTRE, Some(stop))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flight::Flight;
    use crate::work::thread;
    use rsfractal_gpu::testing::{gpu, gpu_binding_at_most, in_the_bulb, seahorse};
    use rsfractal_gpu::{FRACTAL_FORMAT, MandelbrotRenderer, read_back};
    use rsfractal_mandelbrot::histogram::HistogramMode;
    use rsfractal_mandelbrot::mandelbrot::{Coloring, Mapping};
    use std::time::Instant;

    /// Seahorse Valley at `zoom`, small, on a page.
    fn page(zoom: f64, gpu: bool) -> Page {
        let mut page = Page::new(thread, gpu);
        page.viewer.mandelbrot = seahorse(zoom, 64, 48, 2000);
        page.viewer.mandelbrot.samples = 3;
        page
    }

    fn clock() -> f64 {
        static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
        START.get_or_init(Instant::now).elapsed().as_secs_f64() * 1e3
    }

    /// What a page is shown by, on `gpu`.
    struct Browser {
        device: wgpu::Device,
        queue: wgpu::Queue,
        resources: FractalResources,
    }

    impl Browser {
        fn new((device, queue): (wgpu::Device, wgpu::Queue), page: &Page) -> Self {
            let renderer = MandelbrotRenderer::new(&device, &queue, &page.viewer.mandelbrot, FRACTAL_FORMAT);
            Self {
                resources: FractalResources::in_pieces(renderer, clock),
                device,
                queue,
            }
        }

        /// A frame of the page, as it draws one: the viewer's, then its
        /// callback's. Whether it wants another.
        fn frame(&mut self, page: &mut Page) -> bool {
            page.viewer.tick(web_time::Instant::now());
            let next = page.prepare(Canvas::Gpu(&self.device, &self.queue, &mut self.resources));
            let mut encoder = self.device.create_command_encoder(&Default::default());
            self.resources.draw(&self.device, &self.queue, &mut encoder);
            self.queue.submit(std::iter::once(encoder.finish()));
            // As the browser does between frames; nothing is waited for.
            self.device.poll(wgpu::PollType::Poll).unwrap();
            next.is_some() || self.resources.needs_render
        }

        /// Frames until the viewer wants no more: what is then on show.
        fn rest(&mut self, page: &mut Page) -> Vec<u8> {
            let start = Instant::now();
            while self.frame(page) {
                assert!(
                    start.elapsed() < Duration::from_secs(30),
                    "the page never comes to rest"
                );
                std::thread::sleep(Duration::from_millis(1));
            }
            read_back(
                &self.device,
                &self.queue,
                self.resources.shown().expect("a frame on show"),
            )
        }
    }

    /// The view as it is, anti-aliased if it is to be, as the window draws it.
    fn wanted(page: &Page) -> Vec<u8> {
        let view = &page.viewer.mandelbrot;
        view.image(if view.antialiasing { view.samples } else { 1 })
    }

    /// A page at rest shows the window's own image: shallow and deep, whose
    /// reference is searched for meanwhile, plain and averaged, drawn by the GPU
    /// or the CPU; and after each change, of the view or of its colours alone.
    #[test]
    fn a_page_comes_to_rest_on_the_windows_image() {
        for (zoom, by_gpu) in [(0.01, true), (1e-12, true), (0.01, false), (1e-12, false)] {
            let mut page = page(zoom, true);
            page.viewer.gpu_rendering = by_gpu;
            let mut screen = Browser::new(gpu(), &page);
            type Change = fn(&mut Viewer);
            let changes: [(&str, Change); 8] = [
                ("nothing", |_| {}),
                ("a pan", |v| v.mandelbrot.pan(9.0, -5.0)),
                ("a zoom", |v| v.mandelbrot.zoom_toward(0.2, 0.6, 0.5)),
                ("colours", |v| v.mandelbrot.coloring = Coloring::LCH),
                ("stripes", |v| v.mandelbrot.stripes.enabled = true),
                ("a size", |v| v.mandelbrot.set_resolution(50, 70)),
                ("no averaging", |v| v.mandelbrot.antialiasing = false),
                ("a histogram", |v| {
                    (v.mandelbrot.mapping, v.mandelbrot.histogram) = (Mapping::Histogram, HistogramMode::Live)
                }),
            ];
            for (what, change) in changes {
                change(&mut page.viewer);
                let shown = screen.rest(&mut page);
                assert_eq!(page.viewer.mandelbrot.perturbation_active(), zoom < 1e-6);
                assert!(shown == wanted(&page), "{what} at {zoom}, by the GPU: {by_gpu}");
            }
        }
    }

    /// No frame of a page waits: with work under way that takes seconds, each is
    /// over at once, and the frame before stays on show.
    #[test]
    fn no_frame_waits_for_the_work_under_way() {
        for by_gpu in [true, false] {
            let mut page = page(0.01, true);
            page.viewer.gpu_rendering = by_gpu;
            let mut screen = Browser::new(gpu(), &page);
            let before = screen.rest(&mut page);
            // Deep, and at a budget whose search alone takes a while.
            let view = &mut page.viewer.mandelbrot;
            view.set_zoom(1e-30);
            view.update_high_precision_position();
            view.max_iterations = 1 << 19;
            let mut longest = Duration::ZERO;
            for _ in 0..5 {
                let start = Instant::now();
                let canvas = Canvas::Gpu(&screen.device, &screen.queue, &mut screen.resources);
                assert!(page.prepare(canvas).is_some());
                longest = longest.max(start.elapsed());
            }
            assert!(longest < Duration::from_millis(60), "{longest:?}");
            assert!(read_back(&screen.device, &screen.queue, screen.resources.shown().unwrap()) == before);
            // Left altogether, it is not waited for either.
            page.viewer.show(Mandelbrot::default());
            page.viewer.mandelbrot.set_resolution(64, 48);
            page.viewer.mandelbrot.samples = 2;
            let start = Instant::now();
            assert!(screen.rest(&mut page) == wanted(&page));
            assert!(start.elapsed() < Duration::from_secs(5), "{:?}", start.elapsed());
        }
    }

    /// The benchmark on a page flies the route it flies everywhere, its steps
    /// taken off the page's thread and each of its frames drawn, by either
    /// renderer; and a flight ended part way does not move the view after.
    #[test]
    fn the_flight_flies_its_route() {
        for by_gpu in [true, false] {
            let mut page = page(0.01, true);
            page.viewer.gpu_rendering = by_gpu;
            let mut screen = Browser::new(gpu(), &page);
            page.viewer.start_flight();
            let mut route = flight::Flight::new();
            let mut window = page.viewer.mandelbrot.clone();
            while page.viewer.flight.as_ref().unwrap().route.frames() < 6 {
                let before = page.viewer.flight.as_ref().unwrap().route.frames();
                screen.frame(&mut page);
                let frames = page.viewer.flight.as_ref().unwrap().route.frames();
                assert!(frames <= before + 1, "a step no frame showed");
                if frames > before {
                    route.advance(&mut window);
                    assert_eq!(page.viewer.mandelbrot.zoom.x, window.zoom.x);
                    assert_eq!(page.viewer.mandelbrot.position.x, window.position.x);
                }
            }
            page.viewer.flight = None;
            let rested = screen.rest(&mut page);
            assert_eq!(page.viewer.mandelbrot.zoom.x, window.zoom.x);
            assert!(rested == wanted(&page));
        }
    }

    /// A flight at its end stops flying.
    #[test]
    fn a_finished_flight_ends() {
        let mut page = page(0.01, true);
        let mut screen = Browser::new(gpu(), &page);
        page.viewer.flight = Some(Flight::ending());
        let start = Instant::now();
        while page.viewer.flight.is_some() {
            screen.frame(&mut page);
            assert!(start.elapsed() < Duration::from_secs(30));
        }
    }

    /// A reference the GPU cannot bind is drawn by the CPU, on a page too.
    #[test]
    fn a_reference_the_gpu_cannot_bind_is_drawn_by_the_cpu() {
        let mut page = page(1e-9, true);
        page.viewer.mandelbrot.max_iterations = 10_000;
        page.viewer.mandelbrot = in_the_bulb(page.viewer.mandelbrot);
        let mut screen = Browser::new(gpu_binding_at_most(128 << 10), &page);
        let shown = screen.rest(&mut page);
        assert!(screen.resources.frame.is_none(), "there is none of the GPU's");
        assert!(shown == wanted(&page));
    }

    /// A change of renderer ends what was under way for the other, which would
    /// only be drawn over.
    #[test]
    fn a_change_of_renderer_ends_the_others_work() {
        let mut page = page(1e-12, true);
        page.viewer.gpu_rendering = false;
        let mut screen = Browser::new(gpu(), &page);
        screen.frame(&mut page);
        assert!(page.render.is_some());
        page.viewer.gpu_rendering = true;
        screen.frame(&mut page);
        assert!(page.render.is_none());
        assert!(screen.rest(&mut page) == wanted(&page));

        // Out of its reference's reach, so that another is searched for.
        page.viewer.mandelbrot.max_iterations *= 8;
        screen.frame(&mut page);
        assert!(page.viewer.reference_work.is_some());
        page.viewer.gpu_rendering = false;
        screen.frame(&mut page);
        assert!(page.viewer.reference_work.is_none() && page.render.is_some());
        assert!(screen.rest(&mut page) == wanted(&page));
    }

    /// Without a GPU the CPU's frames are egui's to show, and the panel offers no
    /// GPU to draw on.
    #[test]
    fn a_page_without_a_gpu_shows_the_cpus_frames() {
        let mut page = page(0.01, false);
        let ctx = egui::Context::default();
        let start = Instant::now();
        while page.prepare(Canvas::Texture(&ctx)).is_some() {
            assert!(start.elapsed() < Duration::from_secs(30));
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(page.viewer.subframes, 3);
        let Screen::Texture(Some(texture)) = &page.viewer.screen else {
            panic!("the frame is in a texture");
        };
        assert_eq!(texture.resolution(), [64, 48]);
        assert!(page.pixels == wanted(&page));
        assert!(page.viewer.mandelbrot.image(1) != page.pixels, "averaged");
    }
}
