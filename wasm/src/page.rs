//! The page around the viewer: canvas, GPU, address, files and error messages.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use eframe::{WebRunner, egui, egui_wgpu};
use js_sys::Reflect;
use rsfractal_gpu::device::request;
use rsfractal_gpu::{FractalResources, Pipelines, wgpu};
use rsfractal_mandelbrot::mandelbrot::Mandelbrot;
use rsfractal_mandelbrot::series::spare_this_thread;
use rsfractal_viewer::{Canvas, Page, paint};
use wasm_bindgen::closure::Closure;
use wasm_bindgen::{JsCast, JsValue};
use wasm_bindgen_futures::{JsFuture, spawn_local};
use web_sys::{Blob, BlobPropertyBag, Document, HtmlAnchorElement, HtmlCanvasElement, HtmlInputElement, Url, Window};
use web_time::Instant;

use crate::pool::{self, describe};
use crate::state::{self, Address};

/// Safari refuses more than 100 `replaceState` calls in 30 s.
const TICK_MS: i32 = 400;

/// How long the page has to be left alone before it compiles more shaders, or Firefox would stall between two turns of the
/// wheel.
const QUIET: Duration = Duration::from_secs(1);

/// How soon to look again whether one is compiled.
const COMPILING: Duration = Duration::from_millis(50);

/// In CSS pixels. The panel starts hidden on a page narrower than this.
const NARROW: f64 = 700.0;

thread_local! {
    static RUNNER: WebRunner = WebRunner::new();
}

pub fn open() {
    let _ = eframe::WebLogger::init(log::LevelFilter::Warn);
    // First, because this installs the panic hook.
    RUNNER.with(|_| ());
    spare_this_thread();
    if !Reflect::get(&window(), &"crossOriginIsolated".into()).is_ok_and(|v| v.is_truthy()) {
        // initializer.js shows the reason.
        wasm_bindgen::throw_str("the page is not cross-origin isolated");
    }
    spawn_local(async move {
        let workers = pool::start(pool::thread_count(window().navigator().hardware_concurrency()));
        let gpu = Gpu::request().await;
        if let Err(message) = run(Mandelbrot::default(), gpu, Vec::new()).await {
            return say(&message);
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
            Err(message) => say(&message),
        }
    });
}

async fn run(view: Mandelbrot, gpu: Option<Gpu>, standing: Vec<String>) -> Result<(), String> {
    let canvas = document()
        .get_element_by_id("view")
        .and_then(|element| element.dyn_into::<HtmlCanvasElement>().ok())
        .ok_or("The page has no canvas to draw on.")?;
    let mut options = eframe::WebOptions {
        renderer: eframe::Renderer::Glow,
        ..Default::default()
    };
    let (mut lost, mut pipelines) = (None, None);
    if let Some(gpu) = gpu {
        options.renderer = eframe::Renderer::Wgpu;
        options.wgpu_options.wgpu_setup = egui_wgpu::WgpuSetup::Existing(gpu.setup);
        (lost, pipelines) = (Some(gpu.lost), Some(gpu.pipelines));
    }
    let app = move |context: &eframe::CreationContext| -> Result<Box<dyn eframe::App>, _> {
        Ok(Box::new(App::new(context, view, lost, pipelines, standing)))
    };
    RUNNER
        .with(WebRunner::clone)
        .start(canvas, options, Box::new(app))
        .await
        .map_err(|e| format!("The page could not start drawing: {}", describe(&e)))
}

struct Gpu {
    setup: egui_wgpu::WgpuSetupExisting,
    lost: Arc<AtomicBool>,
    /// With what most views need compiled.
    pipelines: Arc<Pipelines>,
}

impl Gpu {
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
        let pipelines = Pipelines::new(&device);
        pipelines.compile(loading).await;
        let setup = egui_wgpu::WgpuSetupExisting {
            instance,
            adapter,
            device,
            queue,
        };
        Some(Self { setup, lost, pipelines })
    }
}

struct App {
    page: Page,
    address: Address,
    /// The fragment last looked at, so that a bad link is reported once.
    seen: String,
    lost: Option<Arc<AtomicBool>>,
    context: egui::Context,
    standing: Vec<String>,
    notice: Option<String>,
    /// The loading screen is on show, until there is a picture.
    loading: bool,
    /// When there was last something to draw, or any input.
    busy: Instant,
}

#[derive(Clone, Copy)]
enum Wish {
    Save,
    Load,
}

impl App {
    fn new(
        context: &eframe::CreationContext,
        view: Mandelbrot,
        lost: Option<Arc<AtomicBool>>,
        pipelines: Option<Arc<Pipelines>>,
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
        let mut app = Self {
            page,
            address: Address::new(),
            seen: String::new(),
            lost,
            context: context.egui_ctx.clone(),
            standing,
            notice: None,
            loading: true,
            busy: Instant::now(),
        };
        app.follow_link();
        if let Some((state, pipelines)) = gpu.zip(pipelines) {
            let (device, queue) = (&state.device, &state.queue);
            let clock = || eframe::web::now_sec() * 1e3;
            let resources = FractalResources::in_pieces(device, queue, state.target_format, pipelines, clock);
            paint::install(&mut state.renderer.write(), resources);
        }
        app
    }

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

    fn follow_link(&mut self) {
        let fragment = window().location().hash().unwrap_or_default();
        if fragment == self.seen {
            return;
        }
        self.seen.clone_from(&fragment);
        // Whatever passed the link on may have percent-encoded it.
        let fragment = js_sys::decode_uri_component(&fragment).map_or(fragment, String::from);
        match self.address.follow(&fragment) {
            Ok(Some(view)) => self.show(view),
            Ok(None) => {}
            Err(message) => self.notify(message),
        }
    }

    fn write_link(&mut self) {
        // Replaced, not pushed, so that moving the view does not fill the history.
        if let Some(fragment) = self.address.write(state::to_link(&self.page.viewer.mandelbrot))
            && let Ok(history) = window().history()
        {
            let _ = history.replace_state_with_url(&JsValue::NULL, "", Some(&fragment));
        }
    }

    fn grant(&mut self, wish: Wish) {
        let done = match wish {
            Wish::Save => download("state.json", &self.page.viewer.mandelbrot.save_state()),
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
                let next = self.page.prepare(Canvas::Gpu(&state.device, &state.queue, resources));
                if self.loading && resources.shown().is_some() {
                    self.loading = false;
                    loaded();
                }
                if next.is_some() || ui.input(|input| !input.events.is_empty()) {
                    self.busy = Instant::now();
                }
                next.or_else(|| match QUIET.checked_sub(self.busy.elapsed()) {
                    Some(wait) => Some(wait),
                    None => resources.renderer.compile_another().then_some(COMPILING),
                })
            }
            None => {
                if std::mem::take(&mut self.loading) {
                    loaded();
                }
                self.page.prepare(Canvas::Texture(ui.ctx()))
            }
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

/// `None` if the app has panicked.
fn with_app<T>(with: impl FnOnce(&mut App) -> T) -> Option<T> {
    RUNNER.with(|runner| runner.app_mut::<App>().map(|mut app| with(&mut app)))
}

fn tick() {
    if let Some(panic) = RUNNER.with(WebRunner::panic_summary) {
        // Panics abort on wasm32, so the app cannot continue.
        let message = panic.message();
        return say(&format!("rsfractal crashed: {message}. Reload the page to go on."));
    }
    let lost = with_app(|app| {
        // Follow before writing, or a link the visitor just entered is overwritten.
        app.follow_link();
        app.write_link();
        let lost = app.lost.as_ref().is_some_and(|lost| lost.load(Ordering::Relaxed));
        lost.then(|| app.page.viewer.mandelbrot.clone())
    });
    if let Some(view) = lost.flatten() {
        spawn_local(go_on_without_gpu(view));
    }
}

/// Browsers take the GPU from a page that keeps it busy too long, or when the driver restarts.
async fn go_on_without_gpu(view: Mandelbrot) {
    RUNNER.with(WebRunner::destroy);
    // A canvas cannot change its context type, so replace it.
    let fresh = document().get_element_by_id("view").and_then(|old| {
        let fresh = old.clone_node().ok()?;
        old.replace_with_with_node_1(&fresh).ok()
    });
    let standing = "The browser took the GPU from this page, so the CPU draws. Reload to try the GPU again.";
    let gone_on = match fresh {
        Some(()) => run(view, None, vec![standing.into()]).await,
        None => Err("The browser took the GPU from this page. Reload to go on.".into()),
    };
    if let Err(message) = gone_on {
        say(&message);
    }
}

/// Shows how many shaders are compiled, and of how many.
fn loading(done: usize, all: usize) {
    if let Some(bar) = document().query_selector("#loading progress").ok().flatten() {
        let _ = bar.set_attribute("max", &all.to_string());
        let _ = bar.set_attribute("value", &done.to_string());
    }
    if let Some(label) = document().query_selector("#loading label").ok().flatten() {
        label.set_text_content(Some("Compiling shaders…"));
    }
}

fn loaded() {
    if let Some(screen) = document().get_element_by_id("loading") {
        let _ = screen.set_attribute("hidden", "");
    }
}

fn say(message: &str) {
    log::error!("{message}");
    loaded();
    if let Some(place) = document().get_element_by_id("message") {
        place.set_text_content(Some(message));
        let _ = place.remove_attribute("hidden");
    }
}

fn download(name: &str, text: &str) -> Result<(), JsValue> {
    let options = BlobPropertyBag::new();
    options.set_type("application/json");
    let blob = Blob::new_with_str_sequence_and_options(&js_sys::Array::of1(&text.into()), &options)?;
    let url = Url::create_object_url_with_blob(&blob)?;
    let link: HtmlAnchorElement = document().create_element("a")?.unchecked_into();
    link.set_href(&url);
    link.set_download(name);
    link.click();
    // Revoked later: the browser may still be reading it when the click returns.
    let revoke = Closure::once_into_js(move || drop(Url::revoke_object_url(&url)));
    window().set_timeout_with_callback_and_timeout_and_arguments_0(revoke.unchecked_ref(), 60_000)?;
    Ok(())
}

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

fn every(ms: i32, then: fn()) {
    let then = Closure::<dyn Fn()>::new(then).into_js_value();
    let _ = window().set_interval_with_callback_and_timeout_and_arguments_0(then.unchecked_ref(), ms);
}

fn window() -> Window {
    web_sys::window().expect("the page's own thread has a window")
}

fn document() -> Document {
    window().document().expect("a window has a document")
}
