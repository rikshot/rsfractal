//! The page around the viewer: its canvas and GPU, the link in its address, the
//! files it saves and loads, and what it says when something fails.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use eframe::{WebRunner, egui, egui_wgpu};
use js_sys::Reflect;
use rsfractal_gpu::device::request;
use rsfractal_gpu::{FractalResources, MandelbrotRenderer, wgpu};
use rsfractal_mandelbrot::mandelbrot::Mandelbrot;
use rsfractal_viewer::{Canvas, Page, paint};
use wasm_bindgen::closure::Closure;
use wasm_bindgen::{JsCast, JsValue};
use wasm_bindgen_futures::{JsFuture, spawn_local};
use web_sys::{Blob, BlobPropertyBag, Document, HtmlAnchorElement, HtmlCanvasElement, HtmlInputElement, Url, Window};
use web_time::Instant;

use crate::pool::{self, describe};
use crate::state::{self, Address};

/// How often the page looks to its address and its GPU, in milliseconds. Every
/// pointer move changes the view, and Safari refuses a page that replaces its
/// address more than a hundred times in thirty seconds.
const TICK_MS: i32 = 400;

/// Below this many CSS pixels across, the page opens with its panel put away:
/// beside it there would be little left of the fractal.
const NARROW: f64 = 700.0;

thread_local! {
    /// What runs the app. It hears of panics too, from whichever thread.
    static RUNNER: WebRunner = WebRunner::new();
}

/// Opens the page: the app on its canvas, and beside it the workers it draws
/// with, whose jobs wait for them.
pub fn open() {
    let _ = eframe::WebLogger::init(log::LevelFilter::Warn);
    // Before anything can panic.
    let runner = RUNNER.with(WebRunner::clone);
    if !Reflect::get(&window(), &"crossOriginIsolated".into()).is_ok_and(|v| v.is_truthy()) {
        // Which is what the page's message says until it is given another.
        return say(None);
    }
    spawn_local(async move {
        // The workers load while the GPU is found.
        let workers = pool::start(pool::thread_count(window().navigator().hardware_concurrency()));
        let gpu = Gpu::request().await;
        if let Err(message) = run(&runner, Mandelbrot::default(), gpu, Vec::new()).await {
            return say(Some(&message));
        }
        every(TICK_MS, tick);
        match workers.await.map(|started| started.shortfall()) {
            Ok(None) => {}
            Ok(Some(short)) => {
                with_app(|app| {
                    app.standing.push(short);
                    app.context.request_repaint();
                });
            }
            Err(message) => say(Some(&message)),
        }
    });
}

/// Runs the app on the page's canvas, opened on `view`, with `standing` to say.
async fn run(runner: &WebRunner, view: Mandelbrot, gpu: Option<Gpu>, standing: Vec<String>) -> Result<(), String> {
    let canvas = document()
        .get_element_by_id("view")
        .and_then(|element| element.dyn_into::<HtmlCanvasElement>().ok())
        .ok_or("The page has no canvas to draw on.")?;
    let mut options = eframe::WebOptions {
        renderer: eframe::Renderer::Glow,
        ..Default::default()
    };
    let mut lost = None;
    if let Some(gpu) = gpu {
        options.renderer = eframe::Renderer::Wgpu;
        options.wgpu_options.wgpu_setup = egui_wgpu::WgpuSetup::Existing(gpu.setup);
        lost = Some(gpu.lost);
    }
    let app = move |context: &eframe::CreationContext| -> Result<Box<dyn eframe::App>, _> {
        Ok(Box::new(App::new(context, view, lost, standing)))
    };
    runner
        .start(canvas, options, Box::new(app))
        .await
        .map_err(|e| format!("The page could not start drawing: {}", describe(&e)))
}

/// The browser's GPU, and whether it has been lost since.
struct Gpu {
    setup: egui_wgpu::WgpuSetupExisting,
    lost: Arc<AtomicBool>,
}

impl Gpu {
    /// None where the browser has no WebGPU, or no GPU for it.
    async fn request() -> Option<Self> {
        let offered = Reflect::get(&window().navigator(), &"gpu".into());
        if offered.is_ok_and(|gpu| gpu.is_falsy()) {
            return None;
        }
        let instance = wgpu::Instance::default();
        let (adapter, device, queue) = request(&instance, None)
            .await
            .inspect_err(|e| log::warn!("No WebGPU: {e}"))
            .ok()?;
        let lost = Arc::new(AtomicBool::new(false));
        let flag = lost.clone();
        device.set_device_lost_callback(move |reason, message| {
            log::error!("The GPU was lost ({reason:?}): {message}");
            flag.store(true, Ordering::Relaxed);
        });
        let setup = egui_wgpu::WgpuSetupExisting {
            instance,
            adapter,
            device,
            queue,
        };
        Some(Self { setup, lost })
    }
}

struct App {
    page: Page,
    address: Address,
    /// The address's fragment when the page last looked, so that a bad one is
    /// complained of once.
    seen: String,
    /// Whether the GPU drawing it has been lost, where one is.
    lost: Option<Arc<AtomicBool>>,
    context: egui::Context,
    /// What holds for as long as the page is open: threads that did not start.
    standing: Vec<String>,
    /// What went wrong last: a link or a file that did not load.
    notice: Option<String>,
}

/// Something asked for on the panel that is the page's to do.
#[derive(Clone, Copy)]
enum Wish {
    /// Hand the visitor the view as a file.
    Save,
    /// Ask the visitor for such a file, and show its view.
    Load,
}

impl App {
    /// An app on `view`, or on the address's where that links to one, drawn by
    /// the GPU of `context` if it has one.
    fn new(
        context: &eframe::CreationContext,
        view: Mandelbrot,
        lost: Option<Arc<AtomicBool>>,
        standing: Vec<String>,
    ) -> Self {
        let gpu = context.wgpu_render_state.as_ref();
        let mut page = Page::new(pool::spawn, gpu.is_some());
        page.viewer.show_ui = window()
            .inner_width()
            .ok()
            .and_then(|width| width.as_f64())
            .is_none_or(|width| width >= NARROW);
        page.viewer.show(view);
        if let Some(state) = gpu {
            let (device, queue) = (&state.device, &state.queue);
            let renderer = MandelbrotRenderer::new(device, queue, &page.viewer.mandelbrot, state.target_format);
            paint::install(&mut state.renderer.write(), FractalResources::in_pieces(renderer, now));
        }
        let mut app = Self {
            page,
            address: Address::new(),
            seen: String::new(),
            lost,
            context: context.egui_ctx.clone(),
            standing,
            notice: None,
        };
        app.follow_link();
        app
    }

    /// Says `message` in the panel, where it can be read even if that was put
    /// away.
    fn notify(&mut self, message: String) {
        log::warn!("{message}");
        self.notice = Some(message);
        self.page.viewer.show_ui = true;
        self.context.request_repaint();
    }

    fn show(&mut self, view: Mandelbrot) {
        self.notice = None;
        self.page.viewer.show(view);
        self.context.request_repaint();
    }

    /// Shows the view the address links to: as the page opens, and when the
    /// visitor follows another link to the page.
    fn follow_link(&mut self) {
        let fragment = window().location().hash().unwrap_or_default();
        if fragment == self.seen {
            return;
        }
        self.seen.clone_from(&fragment);
        // A link's own characters need no escaping, but whatever passed it on
        // may have escaped them all the same.
        let fragment = js_sys::decode_uri_component(&fragment).map_or(fragment, String::from);
        match self.address.follow(&fragment) {
            Ok(Some(view)) => self.show(view),
            Ok(None) => {}
            Err(message) => self.notify(message),
        }
    }

    /// Keeps the address a link to what is on the screen.
    fn write_link(&mut self) {
        // Replaced rather than pushed: a history entry per move would bury the
        // page the visitor came from.
        if let Some(fragment) = self.address.write(state::to_link(&self.page.viewer.mandelbrot))
            && let Ok(history) = window().history()
        {
            let _ = history.replace_state_with_url(&JsValue::NULL, "", Some(&fragment));
        }
    }

    fn grant(&mut self, wish: Wish) {
        let done = match wish {
            Wish::Save => download("state.json", &state::to_json(&self.page.viewer.mandelbrot)),
            Wish::Load => choose_file(),
        };
        if let Err(e) = done {
            self.notify(format!("The browser refused: {}", describe(&e)));
        }
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let viewer = &mut self.page.viewer;
        viewer.tick(Instant::now());
        let mut wish = None;
        let buttons = |ui: &mut egui::Ui| {
            for (label, what) in [("Save View", Wish::Save), ("Load View", Wish::Load)] {
                if ui.button(label).clicked() {
                    wish = Some(what);
                }
            }
        };
        viewer.ui(ui, buttons, |ui| {
            for note in self.standing.iter().chain(&self.notice) {
                ui.colored_label(egui::Color32::LIGHT_RED, note);
            }
        });
        let next = match frame.wgpu_render_state() {
            Some(state) => {
                let mut renderer = state.renderer.write();
                let resources = paint::resources(&mut renderer);
                self.page.prepare(Canvas::Gpu(&state.device, &state.queue, resources))
            }
            None => self.page.prepare(Canvas::Texture(ui.ctx())),
        };
        if let Some(delay) = next {
            ui.ctx().request_repaint_after(delay);
        }
        if let Some(wish) = wish {
            self.grant(wish);
        }
    }

    fn as_any_mut(&mut self) -> Option<&mut dyn std::any::Any> {
        Some(self)
    }
}

/// The running app, unless it panicked.
fn with_app<T>(with: impl FnOnce(&mut App) -> T) -> Option<T> {
    RUNNER.with(|runner| runner.app_mut::<App>().map(|mut app| with(&mut app)))
}

/// What the page looks to now and then.
fn tick() {
    if let Some(panic) = RUNNER.with(WebRunner::panic_summary) {
        // Panics abort on wasm32, taking a worker with them and whatever the
        // page was waiting for from it, so the app is over either way.
        let message = panic.message();
        return say(Some(&format!(
            "rsfractal crashed: {message}. Reload the page to go on."
        )));
    }
    let lost = with_app(|app| {
        // The visitor's own change of the address first, or it would be
        // written over.
        app.follow_link();
        app.write_link();
        let lost = app.lost.as_ref().is_some_and(|lost| lost.load(Ordering::Relaxed));
        lost.then(|| app.page.viewer.mandelbrot.clone())
    });
    if let Some(view) = lost.flatten() {
        spawn_local(go_on_without_gpu(view));
    }
}

/// Starts the app over on `view`, drawn by the CPU: a browser takes the GPU from
/// a page that kept it too long, or when its driver restarts.
async fn go_on_without_gpu(view: Mandelbrot) {
    let runner = RUNNER.with(WebRunner::clone);
    runner.destroy();
    // A canvas keeps to the first kind of context it gave.
    let fresh = document().get_element_by_id("view").and_then(|old| {
        let fresh = old.clone_node().ok()?;
        old.replace_with_with_node_1(&fresh).ok()
    });
    let standing = "The browser took the GPU from this page, so the CPU draws. Reload to try the GPU again.";
    let gone_on = match fresh {
        Some(()) => run(&runner, view, None, vec![standing.into()]).await,
        None => Err("The browser took the GPU from this page. Reload to go on.".into()),
    };
    if let Err(message) = gone_on {
        say(Some(&message));
    }
}

/// Puts `message` over the page, or the one it holds to begin with: nothing more
/// is to come of it.
fn say(message: Option<&str>) {
    let Some(place) = document().get_element_by_id("message") else {
        return;
    };
    if message.is_some() {
        place.set_text_content(message);
    }
    log::error!("{}", place.text_content().unwrap_or_default());
    let _ = place.remove_attribute("hidden");
}

/// Offers `text` to the visitor as a file to save, named `name`.
fn download(name: &str, text: &str) -> Result<(), JsValue> {
    let options = BlobPropertyBag::new();
    options.set_type("application/json");
    let blob = Blob::new_with_str_sequence_and_options(&js_sys::Array::of1(&text.into()), &options)?;
    let url = Url::create_object_url_with_blob(&blob)?;
    let link: HtmlAnchorElement = document().create_element("a")?.unchecked_into();
    link.set_href(&url);
    link.set_download(name);
    link.click();
    // Not at once: a browser may still be reading it as the click returns.
    let revoke = Closure::once_into_js(move || drop(Url::revoke_object_url(&url)));
    window().set_timeout_with_callback_and_timeout_and_arguments_0(revoke.unchecked_ref(), 60_000)?;
    Ok(())
}

/// Has the visitor choose a `state.json` to load, saved here or by the native
/// viewer.
fn choose_file() -> Result<(), JsValue> {
    let input: HtmlInputElement = document().create_element("input")?.unchecked_into();
    input.set_type("file");
    input.set_accept(".json,application/json");
    let chosen = input.clone();
    let changed = Closure::once_into_js(move || {
        if let Some(file) = chosen.files().and_then(|files| files.get(0)) {
            spawn_local(load(file));
        }
    });
    input.set_onchange(Some(changed.unchecked_ref()));
    input.click();
    Ok(())
}

async fn load(file: web_sys::File) {
    let text = JsFuture::from(file.text()).await.map_err(|e| describe(&e));
    let view = text.and_then(|text| state::from_json(&text.as_string().unwrap_or_default()));
    with_app(|app| match view {
        Ok(view) => app.show(view),
        Err(message) => app.notify(format!("Could not load {}: {message}", file.name())),
    });
}

/// Calls `then` every `ms` milliseconds, for good.
fn every(ms: i32, then: fn()) {
    let then = Closure::<dyn Fn()>::new(then).into_js_value();
    let _ = window().set_interval_with_callback_and_timeout_and_arguments_0(then.unchecked_ref(), ms);
}

/// The time in milliseconds since the page opened.
fn now() -> f64 {
    window().performance().map_or(0.0, |performance| performance.now())
}

fn window() -> Window {
    web_sys::window().expect("the page's own thread has a window")
}

fn document() -> Document {
    window().document().expect("a window has a document")
}
