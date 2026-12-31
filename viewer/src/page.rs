//! The viewer on a web page, where the main thread must never block. The GPU
//! draws in pieces and CPU work runs on other threads; both are polled each frame.

use std::time::Duration;

use rsfractal_gpu::{FractalResources, wgpu};
use rsfractal_mandelbrot::cancel::Cancelled;
use rsfractal_mandelbrot::mandelbrot::Mandelbrot;

use crate::flight::Step;
use crate::viewer::{CpuFrame, Screen, Viewer};
use crate::work::{self, Spawn, Work, finished};

/// A little over 4K: refining takes 16 bytes a pixel, and the wasm heap is at
/// most 1 GiB.
const MAX_REFINED_AREA: usize = 1 << 23;

pub struct Page {
    pub viewer: Viewer,
    step: Option<Work<Step>>,
    render: Option<Work<Render>>,
    /// The render is a subframe, useless once the view changes.
    refining: bool,
}

pub enum Canvas<'a> {
    Gpu(&'a wgpu::Device, &'a wgpu::Queue, &'a mut FractalResources),
    /// Without a GPU, egui shows the CPU's frames.
    Texture(&'a egui::Context),
}

struct Render {
    view: Mandelbrot,
    frame: CpuFrame,
    samples: usize,
}

impl Page {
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
            refining: false,
        }
    }

    /// Call after egui has applied the frame's input. Never waits; returns how
    /// soon to call again for work in progress.
    pub fn prepare(&mut self, mut canvas: Canvas) -> Option<Duration> {
        let left = std::mem::take(&mut self.viewer.left);
        if left {
            self.abandon();
        }
        self.viewer.take_reference();
        self.take_render(&mut canvas);
        let drawing = matches!(&canvas, Canvas::Gpu(_, _, resources) if resources.needs_render);
        // Wait for the last step's frame, so that every step is shown.
        if !drawing && self.render.is_none() {
            self.take_step();
        }
        let viewer = &mut self.viewer;
        if let (Some(flight), None) = (&viewer.flight, &self.step) {
            let (route, view) = (flight.route.clone(), viewer.mandelbrot.clone());
            self.step = Some(Work::start(viewer.spawn, move |stop| Step::fly(route, view, stop)));
        }

        if let (true, Canvas::Gpu(device, queue, resources)) = (viewer.gpu_rendering, &mut canvas) {
            // Finish a frame even if the view has moved, or a drag would show nothing.
            // A subframe isn't worth it.
            let moved = || !viewer.escapes_shown(&viewer.keys(&viewer.mandelbrot, true).0);
            if drawing && resources.begun() && !left && !(viewer.subframes > 1 && moved()) {
                return Some(Duration::ZERO);
            }
            viewer.update_reference_deferred();
            if resources.renderer.sync(device, queue, &viewer.mandelbrot) {
                work::stop(&self.render);
                self.render = None;
                let refining = viewer.prepare_frame(resources);
                return if refining || resources.needs_render {
                    Some(Duration::ZERO)
                } else {
                    self.poll()
                };
            }
        } else {
            // CPU renders find their own reference.
            work::stop(&viewer.reference_work);
            viewer.reference_work = None;
        }
        self.render_ahead();
        self.poll()
    }

    fn poll(&self) -> Option<Duration> {
        let working = self.step.is_some() || self.render.is_some();
        working.then_some(Duration::ZERO).or_else(|| self.viewer.wakes_in())
    }

    fn abandon(&self) {
        work::stop(&self.step);
        work::stop(&self.render);
    }

    fn take_step(&mut self) {
        let Some((cancel, step)) = finished(&mut self.step) else {
            return;
        };
        let viewer = &mut self.viewer;
        let Some(flight) = viewer.flight.as_mut().filter(|_| !cancel.is_cancelled()) else {
            return;
        };
        step.lead(&mut viewer.mandelbrot);
        flight.route = step.route;
        if !step.alive {
            viewer.flight = None;
        }
    }

    fn take_render(&mut self, canvas: &mut Canvas) {
        let Some((cancel, Render { view, frame, samples })) = finished(&mut self.render) else {
            return;
        };
        let viewer = &mut self.viewer;
        self.refining = false;
        viewer.cpu_frame = frame;
        if cancel.is_cancelled() {
            // The buffer on show was drawn over: force a redraw.
            viewer.last_keys = None;
            return;
        }
        let keys = viewer.keys(&view, false);
        let (size, pixels) = (keys.0.size, &viewer.cpu_frame.pixels);
        match canvas {
            Canvas::Gpu(device, queue, resources) => resources.upload(device, queue, size, pixels),
            Canvas::Texture(ctx) => {
                let size = [size.0 as usize, size.1 as usize];
                // Opaque, so already premultiplied.
                let image = egui::ColorImage::from_rgba_premultiplied(size, pixels);
                match &mut viewer.screen {
                    Screen::Texture(Some(texture)) => texture.set(image, egui::TextureOptions::LINEAR),
                    screen => {
                        let texture = ctx.load_texture("fractal", image, egui::TextureOptions::LINEAR);
                        *screen = Screen::Texture(Some(texture));
                    }
                }
            }
        }
        (viewer.last_keys, viewer.subframes) = (Some(keys), samples);
        if let Some(reference) = view.reference_update() {
            viewer.mandelbrot.adopt_reference(reference);
        }
    }

    fn render_ahead(&mut self) {
        let viewer = &mut self.viewer;
        // Must come first: the frame's keys depend on it.
        viewer.mandelbrot.update_perturbation_state_deferred();
        let keys = viewer.keys(&viewer.mandelbrot, false);
        if self.render.is_some() {
            if self.refining && !viewer.escapes_shown(&keys.0) {
                work::stop(&self.render);
            }
            return;
        }
        let refinable = viewer.mandelbrot.width * viewer.mandelbrot.height <= MAX_REFINED_AREA;
        let Some(samples) = viewer.due(&keys).filter(|&samples| samples == 1 || refinable) else {
            return;
        };
        let mut view = viewer.mandelbrot.clone();
        let mut frame = std::mem::take(&mut viewer.cpu_frame);
        self.refining = samples > 1;
        self.render = Some(Work::start(viewer.spawn, move |stop| {
            let mut draw = || -> Result<(), Cancelled> {
                // A subframe uses its frame's reference.
                if samples == 1 {
                    view.update_perturbation_state_cancellable(Some(stop))?;
                }
                frame.draw(&view, samples, Some(stop))
            };
            // `take_render` discards a cancelled frame.
            let _ = draw();
            Render { view, frame, samples }
        }));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flight::Flight;
    use crate::work::thread;
    use rsfractal_gpu::testing::{gpu, seahorse, small_gpu, unbindable};
    use rsfractal_gpu::{FRACTAL_FORMAT, MandelbrotRenderer, read_back};
    use rsfractal_mandelbrot::flight;
    use rsfractal_mandelbrot::histogram::HistogramMode;
    use rsfractal_mandelbrot::mandelbrot::{Coloring, Mapping};
    use std::time::Instant;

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

    struct Browser {
        device: wgpu::Device,
        queue: wgpu::Queue,
        resources: FractalResources,
    }

    impl Browser {
        fn new((device, queue): (wgpu::Device, wgpu::Queue)) -> Self {
            let renderer = MandelbrotRenderer::new(&device, &queue, FRACTAL_FORMAT);
            Self {
                resources: FractalResources::in_pieces(renderer, clock),
                device,
                queue,
            }
        }

        /// Returns whether the page wants another.
        fn frame(&mut self, page: &mut Page) -> bool {
            page.viewer.tick(web_time::Instant::now());
            let next = page.prepare(Canvas::Gpu(&self.device, &self.queue, &mut self.resources));
            let mut encoder = self.device.create_command_encoder(&Default::default());
            self.resources.draw(&self.device, &self.queue, &mut encoder);
            self.queue.submit(std::iter::once(encoder.finish()));
            self.device.poll(wgpu::PollType::Poll).unwrap();
            next.is_some() || self.resources.needs_render
        }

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

    fn wanted(page: &Page) -> Vec<u8> {
        let view = &page.viewer.mandelbrot;
        view.image(if view.antialiasing { view.samples } else { 1 })
    }

    #[test]
    fn a_page_comes_to_rest_on_the_windows_image() {
        for (zoom, by_gpu) in [(0.01, true), (1e-12, true), (0.01, false), (1e-12, false)] {
            let mut page = page(zoom, true);
            page.viewer.gpu_rendering = by_gpu;
            let mut screen = Browser::new(gpu());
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

    /// As in the window, and with nothing else to wake the page.
    #[test]
    fn a_heavy_view_moved_by_hand_reuses_points_until_it_holds_still() {
        let mut page = page(1e-3, true);
        page.viewer.mandelbrot.antialiasing = false;
        let mut screen = Browser::new(gpu());
        screen.rest(&mut page);
        let reuses = |screen: &Browser| screen.resources.renderer.moving_quality().is_some();
        for (exact_ms, heavy) in [(1.0, false), (100.0, true)] {
            let start = Instant::now();
            loop {
                screen.resources.renderer.set_exact_ms(exact_ms);
                page.viewer.by_hand().zoom_toward(0.5, 0.5, 0.99);
                page.viewer.moved = Some(web_time::Instant::now());
                screen.frame(&mut page);
                // The pipelines are built meanwhile.
                if reuses(&screen) || start.elapsed() > Duration::from_secs(if heavy { 20 } else { 1 }) {
                    break;
                }
            }
            assert_eq!(reuses(&screen), heavy);
        }
        let start = Instant::now();
        while reuses(&screen) {
            page.viewer.tick(web_time::Instant::now());
            let canvas = Canvas::Gpu(&screen.device, &screen.queue, &mut screen.resources);
            let wait = page.prepare(canvas).expect("the exact frame is still to come");
            std::thread::sleep(wait);
            let mut encoder = screen.device.create_command_encoder(&Default::default());
            screen.resources.draw(&screen.device, &screen.queue, &mut encoder);
            screen.queue.submit(std::iter::once(encoder.finish()));
            screen.device.poll(wgpu::PollType::Poll).unwrap();
            assert!(start.elapsed() < Duration::from_secs(5), "never exact");
        }
        assert!(screen.rest(&mut page) == wanted(&page));
    }

    #[test]
    fn no_frame_waits_for_the_work_under_way() {
        for by_gpu in [true, false] {
            let mut page = page(0.01, true);
            page.viewer.gpu_rendering = by_gpu;
            let mut screen = Browser::new(gpu());
            let before = screen.rest(&mut page);
            // The reference search alone takes a while here.
            let view = &mut page.viewer.mandelbrot;
            view.set_zoom(1e-30);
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
            page.viewer.show(Mandelbrot::default());
            page.viewer.mandelbrot.set_resolution(64, 48);
            page.viewer.mandelbrot.samples = 2;
            let start = Instant::now();
            assert!(screen.rest(&mut page) == wanted(&page));
            assert!(start.elapsed() < Duration::from_secs(5), "{:?}", start.elapsed());
        }
    }

    #[test]
    fn the_flight_flies_its_route() {
        for by_gpu in [true, false] {
            let mut page = page(0.01, true);
            page.viewer.gpu_rendering = by_gpu;
            let mut screen = Browser::new(gpu());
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

    #[test]
    fn a_finished_flight_ends() {
        let mut page = page(0.01, true);
        let mut screen = Browser::new(gpu());
        page.viewer.flight = Some(Flight::ending());
        let start = Instant::now();
        while page.viewer.flight.is_some() {
            screen.frame(&mut page);
            assert!(start.elapsed() < Duration::from_secs(30));
        }
    }

    #[test]
    fn a_reference_the_gpu_cannot_bind_is_drawn_by_the_cpu() {
        let mut page = page(1e-9, true);
        page.viewer.mandelbrot = unbindable(1e-9, 64, 48);
        page.viewer.mandelbrot.samples = 3;
        let mut screen = Browser::new(small_gpu());
        let shown = screen.rest(&mut page);
        assert!(!page.viewer.cpu_frame.pixels.is_empty());
        assert!(shown == wanted(&page));
    }

    #[test]
    fn a_change_of_renderer_ends_the_others_work() {
        let mut page = page(1e-12, true);
        page.viewer.gpu_rendering = false;
        let mut screen = Browser::new(gpu());
        screen.frame(&mut page);
        assert!(page.render.is_some());
        page.viewer.gpu_rendering = true;
        screen.frame(&mut page);
        assert!(page.render.is_none());
        assert!(screen.rest(&mut page) == wanted(&page));

        // Out of the reference's reach, so a new search starts.
        page.viewer.mandelbrot.max_iterations *= 8;
        screen.frame(&mut page);
        assert!(page.viewer.reference_work.is_some());
        page.viewer.gpu_rendering = false;
        screen.frame(&mut page);
        assert!(page.viewer.reference_work.is_none() && page.render.is_some());
        assert!(screen.rest(&mut page) == wanted(&page));
    }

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
        let shown = &page.viewer.cpu_frame.pixels;
        assert!(
            *shown == wanted(&page) && *shown != page.viewer.mandelbrot.image(1),
            "averaged"
        );
    }
}
