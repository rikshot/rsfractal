//! The web app: a panel, a canvas and its input, around renders that run on a
//! pool of web workers ([`pool`]). What is plain logic lives in modules of its
//! own, tested natively: [`render`] for the view and its renders, [`geometry`]
//! for where pixels land, [`gesture`] for what the pointers ask of the view,
//! [`input`] for what the controls accept, [`state`] for links and saved views,
//! [`panel`] for what the panel says.

mod geometry;
mod gesture;
mod input;
mod panel;
mod pool;
mod render;
mod state;

use std::sync::OnceLock;
use std::time::Duration;

use futures::channel::oneshot;
use js_sys::Uint8ClampedArray;
use leptos::ev;
use leptos::html::{Canvas, Div};
use leptos::prelude::*;
use leptos::task::spawn_local;
use rsfractal_mandelbrot::mandelbrot::Mandelbrot;
use wasm_bindgen::closure::Closure;
use wasm_bindgen::{JsCast, JsValue};
use wasm_bindgen_futures::JsFuture;
use web_sys::{
    Blob, BlobPropertyBag, CanvasRenderingContext2d, ContextAttributes2d, HtmlAnchorElement, HtmlCanvasElement,
    HtmlInputElement, ImageData, MediaQueryList, PointerEvent, Url, WheelEvent,
};

use crate::geometry::{Fit, Geometry};
use crate::gesture::Gestures;
use crate::input::Resolution;
use crate::panel::Panel;
use crate::render::{Frame, Queue, Shown, View};
use crate::state::Address;

/// The first panic's message, from whichever thread had it. A render that
/// panics never reports back — panics abort on wasm32, taking the worker with
/// them — so the page polls this to say why nothing more is coming.
static PANIC: OnceLock<String> = OnceLock::new();

/// Shown on a page the browser has not cross-origin isolated. On a host that
/// cannot send the headers, coi-serviceworker.js provides them; this is what
/// is left when the browser will not run it, as in a private window.
const NOT_ISOLATED: &str = "rsfractal renders on WebAssembly threads, which a browser allows only on a \
    cross-origin isolated page, and it has not isolated this one. The page's service worker sets that \
    up on https or localhost, but not in a private window or with service workers turned off: try a \
    regular window.";

/// How long the address waits after a change to the view before it is
/// brought up to date (see [`Address`]).
const LINK_DELAY: Duration = Duration::from_millis(400);

/// `self.crossOriginIsolated`, which web-sys leaves out. A browser too old
/// to know it has no shared memory either.
fn cross_origin_isolated() -> bool {
    js_sys::Reflect::get(&window(), &"crossOriginIsolated".into()).is_ok_and(|v| v.is_truthy())
}

pub fn main() {
    std::panic::set_hook(Box::new(|info| {
        console_error_panic_hook::hook(info);
        let _ = PANIC.set(info.to_string());
    }));
    mount_to_body(Page);
}

/// The canvas's 2D context, and an `ImageData` of the frame's size to copy
/// frames through. The pool shares the wasm heap, and `ImageData` refuses a
/// view of shared memory, so each frame is copied once into this buffer and
/// from there into the canvas. Both are kept from one frame to the next: a
/// fresh pair would be 33 MB of garbage per frame at 4K.
struct Surface {
    context: CanvasRenderingContext2d,
    buffer: Option<(Uint8ClampedArray, ImageData)>,
}

impl Surface {
    fn new(canvas: &HtmlCanvasElement) -> Result<Self, JsValue> {
        let attributes = ContextAttributes2d::new();
        attributes.set_alpha(false);
        let context = canvas
            .get_context_with_context_options("2d", &attributes)?
            .ok_or("the canvas has no 2D context")?
            .dyn_into()?;
        Ok(Self { context, buffer: None })
    }

    fn paint(&mut self, canvas: &HtmlCanvasElement, frame: &Frame) -> Result<(), JsValue> {
        let (width, height) = (frame.geometry.width as u32, frame.geometry.height as u32);
        // Resizing clears the canvas, so it waits for the first frame of the new
        // size rather than blanking the old one while that renders.
        if (canvas.width(), canvas.height()) != (width, height) {
            canvas.set_width(width);
            canvas.set_height(height);
        }
        let (buffer, image) = match self.buffer.take() {
            Some((buffer, image)) if (image.width(), image.height()) == (width, height) => (buffer, image),
            _ => {
                let buffer = Uint8ClampedArray::new_with_length(width * height * 4);
                let image = ImageData::new_with_js_u8_clamped_array_and_sh(&buffer, width, height)?;
                (buffer, image)
            }
        };
        buffer.copy_from(&frame.pixels);
        self.context.put_image_data(&image, 0.0, 0.0)?;
        self.buffer = Some((buffer, image));
        Ok(())
    }
}

/// Everything the page's handlers share: handles into the reactive arena, so
/// the whole of it is `Copy`.
#[derive(Clone, Copy)]
struct App {
    view: RwSignal<View>,
    resolution: RwSignal<Resolution>,
    /// The stage's size in CSS pixels: the box the frame is fitted into.
    stage_size: RwSignal<(f64, f64)>,
    shown: RwSignal<Option<Shown>>,
    rendering: RwSignal<bool>,
    /// The render threads: `None` while they start.
    threads: RwSignal<Option<pool::Started>>,
    /// Whether the panel shows.
    panel: RwSignal<bool>,
    /// What stops the page from rendering.
    error: RwSignal<Option<String>>,
    /// What went wrong without stopping it: a link or a file that did not load.
    notice: RwSignal<Option<String>>,
    /// Fills the panel's fields again from the view, as each is otherwise
    /// filled only when its own value changes ([`panel`]'s `shows`).
    refill: Trigger,
    /// The address, kept a link to the view on the screen.
    link: StoredValue<Address, LocalStorage>,
    queue: StoredValue<Queue, LocalStorage>,
    /// The last frame's pixel buffer, for the next render to fill.
    spare: StoredValue<Vec<u8>, LocalStorage>,
    surface: StoredValue<Option<Surface>, LocalStorage>,
    gestures: StoredValue<Gestures, LocalStorage>,
    /// The media query that matches the device pixel ratio the frame was
    /// sized for, kept so that its listener stays alive.
    density: StoredValue<Option<MediaQueryList>, LocalStorage>,
    canvas: NodeRef<Canvas>,
    stage: NodeRef<Div>,
}

impl App {
    fn new() -> Self {
        let view = View::new(Mandelbrot::default());
        // The default view is what an address without a link shows, so it
        // is left without one until the view changes.
        let link = state::to_link(view.mandelbrot());
        Self {
            view: RwSignal::new(view),
            resolution: RwSignal::new(Resolution::Window),
            stage_size: RwSignal::new((0.0, 0.0)),
            shown: RwSignal::new(None),
            // The page asks for its first render as it mounts.
            rendering: RwSignal::new(true),
            threads: RwSignal::new(None),
            panel: RwSignal::new(true),
            error: RwSignal::new(None),
            notice: RwSignal::new(None),
            refill: Trigger::new(),
            link: StoredValue::new_local(Address::new(link)),
            queue: StoredValue::new_local(Queue::default()),
            spare: StoredValue::new_local(Vec::new()),
            surface: StoredValue::new_local(None),
            gestures: StoredValue::new_local(Gestures::default()),
            density: StoredValue::new_local(None),
            canvas: NodeRef::new(),
            stage: NodeRef::new(),
        }
    }

    fn fail(self, message: String) {
        leptos::logging::error!("{message}");
        self.error.set(Some(message));
        // Where it can be read, even if the panel was put away.
        self.panel.set(true);
    }

    fn notify(self, message: String) {
        leptos::logging::warn!("{message}");
        self.notice.set(Some(message));
        self.panel.set(true);
    }

    /// Starts the worker pool the renders run on, from here rather than from
    /// the loader so that nothing can ask for a render before the pool exists.
    fn start_pool(self) {
        // Without it the memory cannot be shared, and no worker can start.
        if !cross_origin_isolated() {
            self.fail(NOT_ISOLATED.into());
            return;
        }
        let threads = pool::thread_count(window().navigator().hardware_concurrency());
        spawn_local(async move {
            match pool::start(threads).await {
                Ok(started) => {
                    if let Some(failure) = &started.failure {
                        leptos::logging::warn!("Rendering on {} threads: {failure}", started.threads);
                    }
                    self.threads.set(Some(started));
                    self.queue.update_value(Queue::ready);
                    self.pump();
                }
                Err(message) => self.fail(message),
            }
        });
    }

    /// Changes the view and asks for a render of it.
    fn edit(self, edit: impl FnOnce(&mut View)) {
        self.view.update(edit);
        self.pump();
        self.schedule_link();
    }

    /// Puts the view's link in the address before long, so that the address
    /// is always a link to what is on the screen.
    fn schedule_link(self) {
        if self.link.try_update_value(Address::schedule) == Some(true) {
            set_timeout(move || self.write_link(), LINK_DELAY);
        }
    }

    fn write_link(self) {
        let link = self.view.with_untracked(|view| state::to_link(view.mandelbrot()));
        // Replaced rather than pushed: a history entry per move would bury
        // the page the visitor came from.
        if let Some(Some(fragment)) = self.link.try_update_value(|address| address.write(link))
            && let Ok(history) = window().history()
        {
            let _ = history.replace_state_with_url(&JsValue::NULL, "", Some(&fragment));
        }
    }

    /// Shows the view the address links to: as the page opens, and when the
    /// visitor follows another link to the page. The page's own updates to
    /// the address are not followed, nor is a fragment that names no view.
    fn follow_link(self) {
        let fragment = window().location().hash().unwrap_or_default();
        // A link's own characters need no escaping, but whatever passed it
        // on may have escaped them all the same.
        let fragment = js_sys::decode_uri_component(&fragment).map_or(fragment, String::from);
        match self.link.try_update_value(|address| address.follow(&fragment)) {
            Some(Ok(Some(mandelbrot))) => {
                self.notice.set(None);
                self.edit(|view| view.load(mandelbrot));
            }
            Some(Err(message)) => self.notify(message),
            _ => {}
        }
    }

    /// Downloads the view as the native viewer's `state.json`.
    fn save(self) {
        let json = self.view.with_untracked(|view| state::to_json(view.mandelbrot()));
        if let Err(e) = download("state.json", &json) {
            self.notify(format!("Could not save the view: {}", pool::describe(&e)));
        }
    }

    /// Loads the view from a file chosen in `input`: a `state.json` saved
    /// here, or by the native viewer.
    fn load(self, input: HtmlInputElement) {
        let Some(file) = input.files().and_then(|files| files.get(0)) else {
            return;
        };
        // Cleared, so that choosing the same file again loads it again.
        input.set_value("");
        spawn_local(async move {
            let text = JsFuture::from(file.text())
                .await
                .map(|text| text.as_string().unwrap_or_default());
            match text
                .map_err(|e| pool::describe(&e))
                .and_then(|text| state::from_json(&text))
            {
                Ok(mandelbrot) => {
                    self.notice.set(None);
                    self.edit(|view| view.load(mandelbrot));
                }
                Err(message) => self.notify(format!("Could not load {}: {message}", file.name())),
            }
        });
    }

    /// Starts the render the view has due, unless one is running: then it
    /// starts once that one lands.
    fn pump(self) {
        let due = self.view.with_untracked(View::due);
        if self.queue.try_update_value(|queue| queue.start(due)) == Some(true) {
            self.start_render();
        }
    }

    fn start_render(self) {
        let pixels = self.spare.try_update_value(std::mem::take).unwrap_or_default();
        let Some(job) = self.view.try_update_untracked(|view| view.job(pixels)) else {
            return;
        };
        self.rendering.set(true);
        spawn_local(async move {
            let (sender, receiver) = oneshot::channel();
            // The queue starts nothing before the pool is up; a job spawned
            // before then would be dropped, and its frame would never come.
            pool::spawn(move || {
                let _ = sender.send(job.run());
            });
            // A render that panics aborts its worker and never answers;
            // `check_panic` reports it.
            if let Ok(frame) = receiver.await {
                self.show(frame);
            }
            self.queue.update_value(Queue::finish);
            self.rendering.set(false);
            // The next: a change made meanwhile, the flight's next step, or
            // the next subframe of a view that holds still.
            self.pump();
        });
    }

    fn show(self, mut frame: Frame) {
        let moved = self.view.try_update_untracked(|view| view.adopt(&mut frame));
        if moved == Some(true) {
            // The flight moved the view: the panel and the address follow it.
            self.view.notify();
            self.schedule_link();
        }
        if frame.aborted {
            // Given up for a change: the frame on show stays until the
            // change's own lands, and the buffer goes round again.
            self.spare.set_value(frame.pixels);
            return;
        }
        if let Some(canvas) = self.canvas.get_untracked() {
            let painted = self.surface.try_update_value(|surface| {
                let surface = match surface {
                    Some(surface) => surface,
                    None => surface.insert(Surface::new(&canvas)?),
                };
                surface.paint(&canvas, &frame)
            });
            if let Some(Err(e)) = painted {
                self.fail(format!("Could not draw the frame: {e:?}"));
            }
        }
        self.shown.set(Some(Shown {
            geometry: frame.geometry,
            stats: frame.stats,
        }));
        self.spare.set_value(frame.pixels);
    }

    fn check_panic(self) {
        if let Some(message) = PANIC.get()
            && self.error.with_untracked(Option::is_none)
        {
            self.fail(panel::crashed(message));
        }
    }

    /// Re-reads the stage's size, and re-sizes a frame that follows it.
    fn measure(self) {
        let Some(stage) = self.stage.get_untracked() else {
            return;
        };
        let rect = stage.get_bounding_client_rect();
        let size = (rect.width(), rect.height());
        // A window with no area — minimised, or not laid out yet — has no
        // frame to fit; the view keeps the size it had.
        if !(size.0 >= 1.0 && size.1 >= 1.0) {
            return;
        }
        if self.stage_size.get_untracked() != size {
            self.stage_size.set(size);
        }
        self.fit_resolution();
    }

    fn fit_resolution(self) {
        let (width, height) = self
            .resolution
            .get_untracked()
            .size(self.stage_size.get_untracked(), window().device_pixel_ratio());
        if self.frame_size() != (width, height) {
            self.edit(|view| view.resize(width, height));
        }
    }

    /// Re-sizes a frame drawn in device pixels when their ratio to CSS pixels
    /// changes without the window's size changing: the window moved to a
    /// screen of another density. A media query matches one ratio, so each
    /// change sets up the query for the next.
    fn watch_density(self) {
        let window = window();
        let Some(query) = input::density_query(window.device_pixel_ratio()) else {
            return;
        };
        let Ok(Some(list)) = window.match_media(&query) else {
            return;
        };
        let changed = Closure::once_into_js(move || {
            self.fit_resolution();
            self.watch_density();
        });
        list.set_onchange(Some(changed.unchecked_ref()));
        // The old query would fire again were the ratio to come back, into a
        // listener already spent.
        if let Some(Some(old)) = self.density.try_update_value(|density| density.replace(list)) {
            old.set_onchange(None);
        }
    }

    /// An event's position in the stage, in CSS pixels.
    fn stage_point(self, client_x: i32, client_y: i32) -> Option<(f64, f64)> {
        let rect = self.stage.get_untracked()?.get_bounding_client_rect();
        Some((client_x as f64 - rect.left(), client_y as f64 - rect.top()))
    }

    /// Where the view's frame sits in the stage. The canvas may still hold an
    /// older frame, but the preview transform shows it where this one goes, so
    /// what is under the pointer is always the view's own pixel.
    fn fit(self) -> Fit {
        Fit::contain(self.frame_size(), self.stage_size.get_untracked())
    }

    /// The size of the view's frames, in pixels.
    fn frame_size(self) -> (usize, usize) {
        self.view
            .with_untracked(|view| (view.mandelbrot().width, view.mandelbrot().height))
    }

    fn pointer_down(self, ev: PointerEvent) {
        if ev.button() != 0 {
            return;
        }
        let Some(at) = self.stage_point(ev.client_x(), ev.client_y()) else {
            return;
        };
        let taken = self.gestures.try_update_value(|g| g.down(ev.pointer_id(), at));
        self.hold();
        if taken == Some(true)
            && let Some(stage) = self.stage.get_untracked()
        {
            // Keeps the drag when the pointer leaves the stage, under the panel.
            let _ = stage.set_pointer_capture(ev.pointer_id());
        }
    }

    fn pointer_move(self, ev: PointerEvent) {
        let Some(to) = self.stage_point(ev.client_x(), ev.client_y()) else {
            return;
        };
        if let Some(Some(step)) = self.gestures.try_update_value(|g| g.moved(ev.pointer_id(), to)) {
            let fit = self.fit();
            self.edit(|view| view.edit(|m| step.apply(fit, m)));
        }
    }

    /// A press let go where it went down is a click: zoom in on that point,
    /// or out with shift held.
    fn pointer_up(self, ev: PointerEvent) {
        if let Some(Some(at)) = self.gestures.try_update_value(|g| g.up(ev.pointer_id()))
            && let Some(pixel) = gesture::click_pixel(self.fit(), at, self.frame_size())
        {
            let out = ev.shift_key();
            self.edit(|view| view.edit(|m| gesture::click(m, pixel, out)));
        }
        // After the click's own render has started, so no subframe goes
        // before it.
        self.hold();
    }

    /// The browser took a pointer back, or the stage lost its capture.
    fn pointer_cancel(self, ev: PointerEvent) {
        self.gestures.update_value(|g| g.cancel(ev.pointer_id()));
        self.hold();
    }

    /// Holds the refinement of a still view while a pointer is down, as a
    /// change is likely on its way and would wait for a subframe under way;
    /// once none is down, it goes on.
    fn hold(self) {
        let held = self.gestures.with_value(Gestures::pressed);
        self.view.update_untracked(|view| view.hold(held));
        self.pump();
    }

    /// Zooms about the point under the pointer, which stays where it is.
    fn wheel(self, ev: WheelEvent) {
        ev.prevent_default();
        let factor = input::wheel_zoom(ev.delta_y(), ev.delta_mode(), self.stage_size.get_untracked().1);
        let Some(pixel) = self
            .stage_point(ev.client_x(), ev.client_y())
            .filter(|_| factor != 1.0)
            .and_then(|at| self.fit().to_bitmap(at))
        else {
            return;
        };
        self.edit(|view| view.edit(|m| gesture::wheel(m, pixel, factor)));
    }

    /// Applies a field's value if `parse` takes it, then puts the view's own
    /// values back in the fields: the field shows what the view took — its
    /// value brought into range, or the last good one in place of one `parse`
    /// would not take — even where that is the value it showed before.
    fn field<T>(self, ev: &ev::Event, parse: impl Fn(&str) -> Option<T>, apply: impl FnOnce(&mut View, T)) {
        if let Some(value) = parse(&event_target_value(ev)) {
            self.edit(|view| apply(view, value));
        }
        self.refill.notify();
    }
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
    set_timeout(move || drop(Url::revoke_object_url(&url)), Duration::from_secs(60));
    Ok(())
}

#[component]
fn Page() -> impl IntoView {
    let app = App::new();

    // The stage is measured once it is on the page, and again whenever the
    // window changes; a frame that follows the window is re-sized to match.
    Effect::new(move |_| {
        if app.stage.get().is_some() {
            app.measure();
        }
    });
    window_event_listener(ev::resize, move |_| app.measure());
    window_event_listener(ev::hashchange, move |_| app.follow_link());
    app.watch_density();
    app.follow_link();
    window_event_listener(ev::keydown, move |ev| {
        let target = ev
            .target()
            .and_then(|target| target.dyn_into::<web_sys::Element>().ok())
            .map(|element| element.tag_name());
        if panel::toggles(
            &ev.key(),
            ev.ctrl_key() || ev.meta_key() || ev.alt_key(),
            target.as_deref(),
        ) {
            app.panel.update(|shown| *shown = !*shown);
        }
    });
    set_interval(move || app.check_panic(), Duration::from_millis(500));
    app.start_pool();
    app.pump();

    // Until a render of the view lands, the frame on the canvas is moved to
    // where the view would show it. `None` before the first frame; `Some(None)`
    // when the frame is too far from the view to stand in for it.
    let preview = Memo::new(move |_| {
        let size = app.stage_size.get();
        app.shown.with(|shown| {
            let shown = shown.as_ref()?;
            Some(
                app.view
                    .with(|view| geometry::preview(&shown.geometry, &Geometry::of(view.mandelbrot()), size)),
            )
        })
    });

    view! {
        <main class="size-full">
            <div
                node_ref=app.stage
                class="fixed inset-0 touch-none select-none"
                on:pointerdown=move |ev| app.pointer_down(ev)
                on:pointermove=move |ev| app.pointer_move(ev)
                on:pointerup=move |ev| app.pointer_up(ev)
                on:pointercancel=move |ev| app.pointer_cancel(ev)
                on:lostpointercapture=move |ev| app.pointer_cancel(ev)
                on:wheel=move |ev| app.wheel(ev)
            >
                <canvas
                    node_ref=app.canvas
                    class="absolute inset-0 size-full object-contain origin-top-left"
                    style:transform=move || geometry::transform(preview.get())
                    style:visibility=move || geometry::visibility(preview.get())
                    style:image-rendering=move || {
                        let frame = app
                            .shown
                            .with(|shown| shown.as_ref().map(|shown| (shown.geometry.width, shown.geometry.height)));
                        geometry::image_rendering(frame, app.stage_size.get())
                    }
                />
            </div>
            <Panel app />
        </main>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A frame that lands is shown, and its buffer kept for the next render to
    /// fill. The canvas is not on a page here, so there is nothing to paint.
    #[test]
    fn a_frame_that_lands_is_shown_and_its_buffer_kept() {
        Owner::new().with(|| {
            let app = App::new();
            app.view.update(|view| view.edit(|m| m.set_resolution(48, 27)));
            let frame = app
                .view
                .try_update_untracked(|view| view.job(Vec::new()))
                .unwrap()
                .run();
            let (pixels, stats) = (frame.pixels.as_ptr(), frame.stats);
            app.show(frame);
            app.shown.with_untracked(|shown| {
                let shown = shown.as_ref().unwrap();
                assert_eq!((shown.geometry.width, shown.geometry.height), (48, 27));
                assert_eq!(shown.stats, stats);
            });
            assert_eq!(
                app.spare.with_value(|spare| (spare.as_ptr(), spare.len())),
                (pixels, 48 * 27 * 4)
            );
            assert!(app.error.with_untracked(Option::is_none));
        });
    }

    /// A frame given up for a change is not shown — the one on show stays —
    /// but its buffer still goes round for the next render.
    #[test]
    fn a_frame_given_up_is_not_shown() {
        Owner::new().with(|| {
            let app = App::new();
            let job = app.view.try_update_untracked(|view| view.job(Vec::new())).unwrap();
            app.view.update(View::reset);
            let frame = job.run();
            assert!(frame.aborted);
            let pixels = frame.pixels.as_ptr();
            app.show(frame);
            assert!(app.shown.with_untracked(Option::is_none));
            assert_eq!(app.spare.with_value(|spare| spare.as_ptr()), pixels);
        });
    }

    /// A render that panics never answers; the page notices, says so once,
    /// and keeps an error it was already showing.
    #[test]
    fn a_crashed_render_stops_the_page() {
        Owner::new().with(|| {
            let app = App::new();
            app.check_panic();
            assert!(app.error.with_untracked(Option::is_none));

            PANIC
                .set("panicked at render.rs:1:1: capacity overflow".into())
                .unwrap();
            app.panel.set(false);
            app.check_panic();
            let error = app.error.get_untracked().unwrap();
            assert!(
                error.starts_with("The renderer crashed") && error.ends_with("capacity overflow"),
                "{error}"
            );
            assert!(app.panel.get_untracked(), "the panel shows the error");

            app.error.set(Some("Could not draw the frame".into()));
            app.check_panic();
            assert_eq!(app.error.get_untracked().as_deref(), Some("Could not draw the frame"));
        });
    }
}
