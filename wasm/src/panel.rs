//! The panel: the view's settings, and what the page has to say about the
//! view and its renders. What it says is plain text from the page's state; the
//! panel as a whole is rendered to HTML in the native tests, which check what
//! it shows for a state, while what its controls do goes through [`App`].

use std::ops::{Bound, RangeBounds};
use std::str::FromStr;

use leptos::prelude::*;
use rsfractal_mandelbrot::antialias::MAX_SAMPLES;
use rsfractal_mandelbrot::mandelbrot::{
    BAILOUT_RANGE, Coloring, DENSITY_RANGE, EXPONENT_RANGE, MAX_ITERATIONS, Mandelbrot, Mapping, PERIOD_RANGE,
};
use rsfractal_mandelbrot::shading::{LIGHT_HEIGHT_RANGE, SPECULAR_RANGE};
use rsfractal_mandelbrot::stripes::{STRIPE_DENSITY_RANGE, STRIPE_MEMORY_RANGE};
use strum::IntoEnumIterator;
use wasm_bindgen::JsCast;
use web_sys::HtmlInputElement;

use crate::App;
use crate::input::{self, Resolution};
use crate::pool::Started;
use crate::render::{Benchmark, Shown, View};

/// The panel over the stage's top-left corner, which H puts away and brings
/// back.
#[component]
pub fn Panel(app: App) -> impl IntoView {
    let mandelbrot = move |read: fn(&Mandelbrot) -> String| app.view.with(|view| read(view.mandelbrot()));
    let palettes: StoredValue<Vec<&'static str>> = StoredValue::new(app.view.with_untracked(|view| {
        view.mandelbrot()
            .palettes()
            .iter()
            .map(|palette| palette.name)
            .collect()
    }));

    view! {
        <header
            class="absolute left-0 top-0 m-4 p-4 rounded-lg bg-slate-700 opacity-50 z-1"
            class:hidden=move || !app.panel.get()
        >
            <h1 class="text-2xl">"rsfractal"</h1>
            <hr class="my-2" />
            <p class="text-sm">
                "Click: zoom in · Shift-click: zoom out" <br />
                "Drag: pan · Scroll or pinch: zoom · H: hide this panel" <br />
                "The address links to this view."
            </p>
            <hr class="my-2" />
            <Button on:click=move |_| app.edit(View::reset)>"Reset View"</Button>
            <Button on:click=move |_| app.save()>"Save View"</Button>
            // A label, so a click on it opens the hidden field's file picker.
            <label class="inline-block my-1 mr-2 px-2 h-8 leading-8 cursor-pointer hover:bg-white hover:text-black rounded-md border border-white">
                "Load View"
                <input
                    type="file"
                    accept=".json,application/json"
                    class="hidden"
                    on:change=move |ev| {
                        if let Some(input) = ev.target().and_then(|t| t.dyn_into::<HtmlInputElement>().ok()) {
                            app.load(input);
                        }
                    }
                />
            </label>
            <Fly app />
            <hr class="my-2" />
            <label class="text-base" for="resolution">
                "Resolution:"
            </label>
            <Select
                attr:id="resolution"
                on:change=move |ev| {
                    if let Some(resolution) = Resolution::parse(&event_target_value(&ev)) {
                        app.resolution.set(resolution);
                        app.fit_resolution();
                    }
                }
                prop:value=move || app.resolution.get().key()
            >
                {Resolution::all()
                    .map(|resolution| {
                        view! {
                            <option
                                value=resolution.key()
                                selected=move || app.resolution.get() == resolution
                            >
                                {resolution.label()}
                            </option>
                        }
                    })
                    .collect_view()}
            </Select>
            <br />
            <Choice
                app
                id="rendering"
                label="Rendering:"
                read=|m| m.rendering
                apply=|view, rendering| view.edit(|m| m.rendering = rendering)
            />
            <br />
            <Number
                app
                id="max_iterations"
                label="Max Iterations:"
                range=1..=MAX_ITERATIONS
                parse=input::iterations
                read=|m| m.max_iterations
                apply=|view, iterations| view.edit(|m| m.max_iterations = iterations)
            />
            <br />
            <Number
                app
                id="bailout"
                label="Bailout:"
                range={*BAILOUT_RANGE.start()..}
                parse=input::bailout
                read=|m| m.bailout
                apply=|view, bailout| view.edit(|m| m.bailout = bailout)
            />
            <Antialiasing app />
            <hr class="my-2" />
            <Choice
                app
                id="coloring"
                label="Coloring:"
                read=|m| m.coloring
                apply=|view, coloring| view.restyle(|m| m.coloring = coloring)
            />
            <Show when=shows(app, |m| m.coloring == Coloring::Palette)>
                <Select
                    attr:id="palette"
                    on:change=move |ev| {
                        let count = palettes.with_value(Vec::len);
                        app.field(
                            &ev,
                            |text| input::palette(text, count),
                            |view, index| view.restyle(|m| m.selected_palette = index),
                        )
                    }
                    prop:value=shows(app, |m| m.selected_palette.to_string())
                >
                    {palettes
                        .get_value()
                        .into_iter()
                        .enumerate()
                        .map(|(index, name)| {
                            view! {
                                <option
                                    value=index.to_string()
                                    selected=shows(app, move |m| m.selected_palette == index)
                                >
                                    {name}
                                </option>
                            }
                        })
                        .collect_view()}
                </Select>
            </Show>
            <Switch
                app
                id="reverse"
                label="Reverse"
                class="text-base ml-2"
                title="Runs the colouring from its end to its start"
                read=|m| m.reverse
                apply=|view, reverse| view.restyle(|m| m.reverse = reverse)
            />
            <br />
            <Choice
                app
                id="mapping"
                label="Mapping:"
                title="Budget: the palette spans the iteration budget once, so a new budget recolours the frame. Cyclic: it repeats with each doubling of a pixel's escape count, whatever the budget. Linear: it repeats every so many iterations of the count. Histogram: it spreads evenly over the pixels, by each one's rank among the frame's escapes."
                read=|m| m.mapping
                apply=|view, mapping| view.restyle(|m| m.mapping = mapping)
            />
            <br />
            <Show when=shows(app, |m| m.mapping == Mapping::Budget)>
                <Number
                    app
                    id="exponent"
                    label="Exponent:"
                    step="0.01"
                    range=EXPONENT_RANGE
                    parse=input::exponent
                    read=|m| m.exponent
                    apply=|view, exponent| view.restyle(|m| m.exponent = exponent)
                />
            </Show>
            <Show when=shows(app, |m| matches!(m.mapping, Mapping::Cyclic | Mapping::Histogram))>
                <Number
                    app
                    id="density"
                    label="Density:"
                    title="Palette cycles per doubling of the escape count; under Histogram, from the frame's earliest escape to its latest"
                    step="any"
                    range=DENSITY_RANGE
                    parse=input::density
                    read=|m| m.density
                    apply=|view, density| view.restyle(|m| m.density = density)
                />
                <br />
            </Show>
            <Show when=shows(app, |m| m.mapping == Mapping::Linear)>
                <Number
                    app
                    id="period"
                    label="Period:"
                    title="Iterations of the escape count per palette cycle"
                    step="1"
                    range=PERIOD_RANGE
                    parse=input::period
                    read=|m| m.period
                    apply=|view, period| view.restyle(|m| m.period = period)
                />
                <br />
            </Show>
            <Show when=shows(app, |m| m.mapping != Mapping::Budget)>
                <Number
                    app
                    id="phase"
                    label="Phase:"
                    step="0.05"
                    range=0.0..=1.0
                    parse=input::phase
                    read=|m| m.phase
                    apply=|view, phase| view.restyle(|m| m.phase = phase)
                />
            </Show>
            <Shading app />
            <Stripes app />
            <hr class="my-2" />
            <label class="text-base" for="rotation">
                "Rotation:"
            </label>
            <input
                id="rotation"
                type="range"
                class="ml-2 align-middle"
                min=-180
                max=180
                step=1
                // Turned live while the slider moves; the reference is placed
                // anew once it is let go, as in the native viewer, since each
                // search can cost a high-precision orbit at depth. Until then
                // the old one still renders correctly.
                on:input=move |ev| {
                    app.field(
                        &ev,
                        input::degrees,
                        |view, degrees| view.edit(|m| m.rotation = degrees.to_radians()),
                    )
                }
                on:change=move |_| app.edit(View::replace_reference)
                prop:value=shows(app, degrees)
            />
            <span class="ml-2">{move || mandelbrot(|m| format!("{}°", degrees(m)))}</span>
            <hr class="my-2" />
            <p class="text-sm">{move || mandelbrot(centre)}</p>
            <p class="text-sm">
                {move || {
                    app.shown.with(|shown| {
                        app.threads.with(|threads| {
                            status(
                                shown.as_ref(),
                                threads.as_ref(),
                                app.rendering.get(),
                                app.error.with(Option::is_some),
                            )
                        })
                    })
                }}
            </p>
            {move || app.error.get().map(|message| view! { <p class="text-sm text-red-400">{message}</p> })}
            {move || app.notice.get().map(|message| view! { <p class="text-sm text-amber-300">{message}</p> })}
        </header>
    }
}

/// The benchmark flight: the button that sets it off and stops it, and what
/// it has done.
#[component]
fn Fly(app: App) -> impl IntoView {
    let flying = move || app.view.with(View::flying);
    view! {
        <Button
            attr:title="The benchmark: an endless zoom from the default view that steers itself towards the most finely structured part of the view, sizing the iterations to it, so that each frame costs more than the last. New colours, shading or stripes leave it flying; any other change to the view stops it."
            on:click=move |_| {
                app.edit(|view| if view.flying() { view.stop_flight() } else { view.start_flight() })
            }
        >
            {move || if flying() { "Stop" } else { "Fly" }}
        </Button>
        {move || {
            app.view.with(View::benchmark).map(|b| view! { <p class="text-sm">{benchmark(&b)}</p> })
        }}
    }
}

/// Anti-aliasing: whether a still view is refined, to how many samples, and
/// how many it has so far.
#[component]
fn Antialiasing(app: App) -> impl IntoView {
    view! {
        <br />
        <Switch
            app
            id="antialiasing"
            label="Anti-aliasing"
            title="Once the view is still, draws it again with each pixel sampled off its centre, and averages the samples: detail finer than a pixel stops speckling. A change shows the plain frame, as fast as ever, and starts again."
            read=|m| m.antialiasing
            apply=View::set_antialiasing
        />
        <Show when=shows(app, |m| m.antialiasing)>
            <Number
                app
                id="samples"
                label="Samples:"
                class="text-base ml-2"
                range=1..=MAX_SAMPLES
                parse=input::samples
                read=|m| m.samples
                apply=View::set_samples
            />
            <span class="ml-2 text-sm">
                {move || {
                    app.shown.with(|shown| app.view.with(|view| drawn(shown.as_ref(), view.mandelbrot().samples)))
                }}
            </span>
        </Show>
    }
}

/// Stripe-average colouring: whether it is on, and while it is, its density,
/// its share of the colour and how many iterations it remembers.
#[component]
fn Stripes(app: App) -> impl IntoView {
    view! {
        <br />
        <Switch
            app
            id="stripes"
            label="Stripes"
            title="Stripe average: bands that flow along the filaments, from the direction each iteration points in."
            read=|m| m.stripes.enabled
            apply=|view, on| view.restyle(|m| m.stripes.enabled = on)
        />
        <Show when=shows(app, |m| m.stripes.enabled)>
            <br />
            <Number
                app
                id="stripe_density"
                label="Stripe density:"
                title="Stripes per turn of each iteration's direction"
                step="1"
                range=STRIPE_DENSITY_RANGE
                parse=input::stripe_density
                read=|m| m.stripes.density
                apply=|view, density| view.restyle(|m| m.stripes.density = density)
            />
            <br />
            <Number
                app
                id="stripe_blend"
                label="Stripe blend:"
                title="How much of the colour the stripes choose, against the escape count"
                step="0.05"
                range=0.0..=1.0
                parse=input::stripe_blend
                read=|m| m.stripes.blend
                apply=|view, blend| view.restyle(|m| m.stripes.blend = blend)
            />
            <br />
            <Number
                app
                id="stripe_memory"
                label="Stripe memory:"
                title="About how many of the last iterations the stripes average: short keeps them sharp at any depth, long draws the classic stripe average"
                step="any"
                range=STRIPE_MEMORY_RANGE
                parse=input::stripe_memory
                read=|m| m.stripes.memory
                apply=|view, memory| view.restyle(|m| m.stripes.memory = memory)
            />
        </Show>
    }
}

/// Distance and relief shading, each on or off, and while the relief is on,
/// where its light comes from and how it lights the colours.
#[component]
fn Shading(app: App) -> impl IntoView {
    view! {
        <br />
        <span class="text-base">"Shading:"</span>
        <Switch
            app
            id="distance"
            label="Distance"
            class="text-base ml-2"
            title="Darkens toward the set by each pixel's distance from it, so filaments finer than a pixel show as lines."
            read=|m| m.shading.distance
            apply=|view, on| view.restyle(|m| m.shading.distance = on)
        />
        <Switch
            app
            id="relief"
            label="Relief"
            class="text-base ml-2"
            title="Lights the colours as a landscape sloping down to the set."
            read=|m| m.shading.relief
            apply=|view, on| view.restyle(|m| m.shading.relief = on)
        />
        <Show when=shows(app, |m| m.shading.relief)>
            <br />
            <Number
                app
                id="light_angle"
                label="Light angle:"
                title="Where the light comes from, in degrees counter-clockwise from the screen's right: it stays put as the view turns"
                step="1"
                range=0.0..=360.0
                parse=input::light_angle
                read=|m| m.shading.light_angle
                apply=|view, angle| view.restyle(|m| m.shading.light_angle = angle)
            />
            <br />
            <Number
                app
                id="light_height"
                label="Light height:"
                title="Low rakes across the slopes; high lights them flat"
                step="0.1"
                range=LIGHT_HEIGHT_RANGE
                parse=input::light_height
                read=|m| m.shading.light_height
                apply=|view, height| view.restyle(|m| m.shading.light_height = height)
            />
            <br />
            <Number
                app
                id="relief_strength"
                label="Relief strength:"
                title="How much of the colour the relief's light and shade replace"
                step="0.05"
                range=0.0..=1.0
                parse=input::relief_strength
                read=|m| m.shading.relief_strength
                apply=|view, strength| view.restyle(|m| m.shading.relief_strength = strength)
            />
            <br />
            <Number
                app
                id="highlight"
                label="Highlight:"
                title="How bright the slopes that face the light shine, 0 for not at all"
                step="0.05"
                range=SPECULAR_RANGE
                parse=input::highlight
                read=|m| m.shading.specular
                apply=|view, highlight| view.restyle(|m| m.shading.specular = highlight)
            />
        </Show>
    }
}

/// A number field with its label. It shows `read` of the view; what is typed
/// in it goes through `parse`, and `apply` puts it into the view. `range` only
/// tells the browser how far its spinner goes: `parse` does the holding.
#[component]
fn Number<T: ToString + 'static>(
    app: App,
    id: &'static str,
    label: &'static str,
    #[prop(default = "text-base")] class: &'static str,
    #[prop(optional)] title: Option<&'static str>,
    #[prop(optional)] step: Option<&'static str>,
    range: impl RangeBounds<T> + 'static,
    parse: fn(&str) -> Option<T>,
    read: fn(&Mandelbrot) -> T,
    apply: fn(&mut View, T),
) -> impl IntoView {
    let limit = |bound: Bound<&T>| match bound {
        Bound::Included(limit) => Some(limit.to_string()),
        _ => None,
    };
    view! {
        <label class=class for=id>
            {label}
        </label>
        <Input
            attr:id=id
            attr:r#type="number"
            attr:title=title
            attr:step=step
            attr:min=limit(range.start_bound())
            attr:max=limit(range.end_bound())
            on:change=move |ev| app.field(&ev, parse, apply)
            prop:value=shows(app, move |m| read(m).to_string())
        />
    }
}

/// A checkbox with its label: on while `read` of the view is, and `apply`
/// switches it.
#[component]
fn Switch(
    app: App,
    id: &'static str,
    label: &'static str,
    #[prop(default = "text-base")] class: &'static str,
    title: &'static str,
    read: fn(&Mandelbrot) -> bool,
    apply: fn(&mut View, bool),
) -> impl IntoView {
    view! {
        <label class=class for=id title=title>
            {label}
        </label>
        <input
            id=id
            type="checkbox"
            class="ml-1 align-middle"
            on:change=move |ev| {
                let on = event_target_checked(&ev);
                app.edit(|view| apply(view, on))
            }
            prop:checked=shows(app, read)
        />
    }
}

/// A select of every `T` there is, by name, with its label: `read` of the
/// view is the one chosen, and `apply` chooses another.
#[component]
fn Choice<T>(
    app: App,
    id: &'static str,
    label: &'static str,
    #[prop(optional)] title: Option<&'static str>,
    read: fn(&Mandelbrot) -> T,
    apply: fn(&mut View, T),
) -> impl IntoView
where
    T: IntoEnumIterator + FromStr + ToString + PartialEq + Copy + Send + Sync + 'static,
{
    view! {
        <label class="text-base" for=id>
            {label}
        </label>
        <Select
            attr:id=id
            attr:title=title
            on:change=move |ev| app.field(&ev, |text| T::from_str(text).ok(), apply)
            prop:value=shows(app, move |m| read(m).to_string())
        >
            {T::iter()
                .map(|choice| {
                    view! {
                        <option value=choice.to_string() selected=shows(app, move |m| read(m) == choice)>
                            {choice.to_string()}
                        </option>
                    }
                })
                .collect_view()}
        </Select>
    }
}

/// What a control shows of the view, for its `prop:value`, `prop:checked` or
/// `selected`: `read` of the view, through a memo, so that the control is set
/// again only when what it shows changes. The view changes far more often —
/// with every frame of the flight — and each time the browser would put the
/// view's value back over whatever is being typed into the field. Set again,
/// too, whenever a field puts the view's values back ([`App::field`]): the
/// value it took may be the one it had.
fn shows<T>(
    app: App,
    read: impl Fn(&Mandelbrot) -> T + Send + Sync + 'static,
) -> impl Fn() -> T + Copy + Send + Sync + 'static
where
    T: Clone + PartialEq + Send + Sync + 'static,
{
    let value = Memo::new(move |_| app.view.with(|view| read(view.mandelbrot())));
    move || {
        app.refill.track();
        value.get()
    }
}

#[component]
fn Button(children: Children) -> impl IntoView {
    view! {
        <button class="my-1 mr-2 px-2 h-8 hover:bg-white hover:text-black rounded-md border border-white">
            {children()}
        </button>
    }
}

#[component]
fn Input() -> impl IntoView {
    view! {
        <input class="my-1 ml-2 px-2 h-8 hover:bg-white hover:text-black rounded-md border border-white" />
    }
}

#[component]
fn Select(children: Children) -> impl IntoView {
    view! {
        <select class="my-1 ml-2 px-2 h-8 hover:bg-white hover:text-black rounded-md border border-white">
            {children()}
        </select>
    }
}

/// The status line: the frame on the canvas, and what is still to come — the
/// render threads while they start, or how few started, and the render under
/// way — unless an error has `stopped` the page, after which neither is.
pub fn status(shown: Option<&Shown>, threads: Option<&Started>, rendering: bool, stopped: bool) -> String {
    let mut line = shown.map(Shown::describe).unwrap_or_default();
    if !stopped {
        match threads.map(Started::shortfall) {
            None => line.push_str(" · starting the render threads…"),
            Some(Some(threads)) => line.push_str(&format!(" · on {threads}")),
            Some(None) => {}
        }
        if rendering {
            line.push_str(" · rendering…");
        }
    }
    line
}

/// How far the anti-aliasing of the frame on show has got, of `samples`.
pub fn drawn(shown: Option<&Shown>, samples: usize) -> String {
    let drawn = shown.map_or(0, |shown| shown.stats.samples.min(samples));
    format!("{drawn} of {samples} drawn")
}

/// The flight's readout: its score, and what its last frame saw.
pub fn benchmark(b: &Benchmark) -> String {
    format!(
        "Frame {} in {:.1} s, {:.1} frames/s · deepest escape {}, {:.1}% at the cap",
        b.frames,
        b.seconds(),
        b.rate(),
        b.deepest,
        b.capped * 100.0
    )
}

/// Where the view is.
pub fn centre(m: &Mandelbrot) -> String {
    format!(
        "Centre ({:.6}, {:.6}), zoom {:.2e}",
        m.position.x, m.position.y, m.zoom.x
    )
}

/// The view's rotation, in the rotation slider's whole degrees.
pub fn degrees(m: &Mandelbrot) -> String {
    format!("{:.0}", m.rotation.to_degrees())
}

/// Whether a key pressed toggles the panel: H, with no modifier held, unless it
/// was typed into a field — `target` is the tag of the element it went to.
pub fn toggles(key: &str, modified: bool, target: Option<&str>) -> bool {
    let typing = target.is_some_and(|tag| matches!(tag, "INPUT" | "SELECT" | "TEXTAREA"));
    !typing && !modified && key.eq_ignore_ascii_case("h")
}

/// What the page says once a render has panicked, with the panic's message.
pub fn crashed(message: &str) -> String {
    format!("The renderer crashed; reload the page to start again. {message}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::Geometry;
    use crate::render::Stats;
    use rsfractal_mandelbrot::mandelbrot::Rendering;

    fn shown() -> Shown {
        let mut m = Mandelbrot::default();
        m.set_resolution(640, 360);
        Shown {
            geometry: Geometry::of(&m),
            stats: Stats {
                millis: 25.0,
                perturbation: None,
                samples: 1,
            },
        }
    }

    #[test]
    fn the_status_line_says_what_is_still_to_come() {
        let shown = shown();
        let full = Started::new(8, 8, None).unwrap();
        let short = Started::new(8, 5, Some("worker 6: it did not start within 10 s".into())).unwrap();
        // As the page opens: no frame, no threads.
        assert_eq!(
            status(None, None, true, false),
            " · starting the render threads… · rendering…"
        );
        assert_eq!(
            status(Some(&shown), Some(&full), false, false),
            "640 × 360 in 25 ms, direct"
        );
        assert_eq!(
            status(Some(&shown), Some(&short), true, false),
            "640 × 360 in 25 ms, direct · on 5 of 8 threads · rendering…"
        );
        // Once an error has stopped the page, neither is coming.
        assert_eq!(status(Some(&shown), None, true, true), "640 × 360 in 25 ms, direct");
        assert_eq!(status(None, Some(&short), true, true), "");
    }

    #[test]
    fn the_view_is_described_in_round_numbers() {
        let mut m = Mandelbrot::default();
        (m.position.x, m.position.y) = (-0.743_643_9, 0.131_825_9);
        m.zoom.x = 3.2e-5;
        m.rotation = -std::f64::consts::FRAC_PI_3;
        assert_eq!(centre(&m), "Centre (-0.743644, 0.131826), zoom 3.20e-5");
        assert_eq!(degrees(&m), "-60");
        m.rotation = 0.0;
        assert_eq!(degrees(&m), "0");
    }

    #[test]
    fn h_toggles_the_panel_unless_it_is_typed() {
        assert!(toggles("h", false, None));
        assert!(toggles("H", false, Some("BODY")));
        assert!(!toggles("j", false, None));
        // A shortcut of the browser's, or of the system's.
        assert!(!toggles("h", true, Some("BODY")));
        for field in ["INPUT", "SELECT", "TEXTAREA"] {
            assert!(!toggles("h", false, Some(field)), "{field}");
        }
    }

    /// The panel as the page shows it for the state of `app`, as HTML.
    fn rendered(app: App) -> String {
        // Read once, as the page reads it when it first draws: untracked, as
        // nothing here will re-render it.
        untrack(|| view! { <Panel app /> }.to_html())
    }

    /// The values of the options marked selected in the `<select>` with
    /// this id, or `None` without one.
    fn chosen(html: &str, id: &str) -> Option<Vec<String>> {
        let start = html.find(&format!("<select id=\"{id}\""))?;
        let select = &html[start..start + html[start..].find("</select>")?];
        Some(
            select
                .split("<option value=\"")
                .skip(1)
                .filter(|option| option.split('>').next().is_some_and(|tag| tag.ends_with(" selected")))
                .map(|option| option[..option.find('"').unwrap()].to_string())
                .collect(),
        )
    }

    /// An `<input>` with this id.
    fn field(html: &str, id: &str) -> bool {
        html.contains(&format!("<input id=\"{id}\""))
    }

    /// Whether the panel is put away.
    fn hidden(html: &str) -> bool {
        let header = &html[..html.find('>').unwrap()];
        assert!(header.starts_with("<header "), "{header}");
        header.ends_with(" hidden\"")
    }

    #[test]
    fn the_panel_shows_the_views_settings() {
        Owner::new().with(|| {
            let app = App::new();
            let html = rendered(app);
            assert_eq!(chosen(&html, "resolution").unwrap(), ["window"]);
            assert_eq!(chosen(&html, "rendering").unwrap(), ["Fast"]);
            assert_eq!(chosen(&html, "coloring").unwrap(), ["Palette"]);
            assert_eq!(chosen(&html, "mapping").unwrap(), ["Cyclic"]);
            // Every resolution is offered, in the order they are listed.
            assert!(html.contains(
                "<option value=\"device\">Window, device pixels</option><option value=\"320x180\">320 × 180</option>"
            ));
            // A new view is coloured by Ultra, round by the octave: a density
            // and a phase, and no exponent or period. Either way round.
            assert_eq!(chosen(&html, "palette").unwrap(), ["3"]);
            assert!(!field(&html, "exponent") && field(&html, "density") && field(&html, "phase"));
            assert!(!field(&html, "period") && field(&html, "reverse"));
            // Stripes are off, and their settings put away.
            assert!(field(&html, "stripes") && !field(&html, "stripe_density"));
            assert!(html.contains("<span class=\"ml-2\">0°</span>"));
            assert!(html.contains("Centre (-0.500000, 0.000000), zoom 2.00e0"));
            assert!(html.contains(&format!("max=\"{}\"", MAX_ITERATIONS)));

            app.resolution.set(Resolution::Fixed(1280, 720));
            app.view.update(|view| {
                view.edit(|m| {
                    m.rendering = Rendering::Smooth;
                    m.coloring = Coloring::Palette;
                    m.selected_palette = 1;
                    m.mapping = Mapping::Linear;
                    m.rotation = -std::f64::consts::FRAC_PI_2;
                    m.stripes.enabled = true;
                })
            });
            let html = rendered(app);
            assert_eq!(chosen(&html, "resolution").unwrap(), ["1280x720"]);
            assert_eq!(chosen(&html, "rendering").unwrap(), ["Smooth"]);
            assert_eq!(chosen(&html, "coloring").unwrap(), ["Palette"]);
            assert_eq!(chosen(&html, "mapping").unwrap(), ["Linear"]);
            assert_eq!(chosen(&html, "palette").unwrap(), ["1"]);
            let names = app.view.with(|view| view.mandelbrot().palettes().len());
            assert_eq!(
                html.matches("<option value=\"").count(),
                9 + 2 + 2 + Mapping::iter().count() + names
            );
            assert!(!field(&html, "exponent") && !field(&html, "density") && field(&html, "phase"));
            assert!(field(&html, "period"));
            assert!(field(&html, "stripe_density") && field(&html, "stripe_blend") && field(&html, "stripe_memory"));

            // The budget's exponent, and nothing of the cyclic mappings'.
            app.view
                .update(|view| view.edit(|m| (m.coloring, m.mapping) = (Coloring::LCH, Mapping::Budget)));
            let html = rendered(app);
            assert_eq!(chosen(&html, "palette"), None);
            assert!(field(&html, "exponent") && !field(&html, "density") && !field(&html, "phase"));
            assert!(html.contains("<span class=\"ml-2\">-90°</span>"));
        });
    }

    /// The shading's two switches, and the relief's light only while the
    /// relief is on.
    #[test]
    fn the_panel_shows_the_shading() {
        Owner::new().with(|| {
            let app = App::new();
            let light = ["light_angle", "light_height", "relief_strength", "highlight"];
            let html = rendered(app);
            assert!(field(&html, "distance") && field(&html, "relief"));
            assert!(light.iter().all(|id| !field(&html, id)), "{html}");

            app.view.update(|view| view.restyle(|m| m.shading.relief = true));
            let html = rendered(app);
            assert!(light.iter().all(|id| field(&html, id)), "{html}");
            assert!(html.contains(&format!("max=\"{}\"", LIGHT_HEIGHT_RANGE.end())));
        });
    }

    /// A field is set again when what it shows changes, and when the fields
    /// are filled again, but not with every change to the view — each frame
    /// of a flight, or a new colouring — which would put the view's value
    /// over whatever is being typed into it.
    #[test]
    fn a_field_is_set_again_only_when_its_value_changes() {
        use std::sync::{Arc, Mutex};

        Owner::new().with(|| {
            let app = App::new();
            app.view.update(|view| view.edit(|m| m.set_resolution(48, 27)));
            let set = Arc::new(Mutex::new(Vec::new()));
            let value = shows(app, |m| m.bailout.to_string());
            let _field = ImmediateEffect::new_isomorphic({
                let set = set.clone();
                move || set.lock().unwrap().push(value())
            });
            let sets = || set.lock().unwrap().clone();
            assert_eq!(sets(), ["65536"]);

            app.view.update(View::start_flight);
            for _ in 0..3 {
                let job = app.view.try_update_untracked(|view| view.job(Vec::new())).unwrap();
                let mut frame = job.run();
                // As the page takes a frame of the flight up: the view moves.
                assert_eq!(app.view.try_update_untracked(|view| view.adopt(&mut frame)), Some(true));
                app.view.notify();
            }
            app.view.update(|view| view.restyle(|m| m.reverse = true));
            assert!(app.view.with_untracked(View::flying));
            assert_eq!(sets(), ["65536"]);

            app.view.update(|view| view.edit(|m| m.bailout = 1e6));
            assert_eq!(sets(), ["65536", "1000000"]);
            app.refill.notify();
            assert_eq!(sets(), ["65536", "1000000", "1000000"]);
        });
    }

    #[test]
    fn the_panel_reports_the_renders_and_what_went_wrong() {
        Owner::new().with(|| {
            let app = App::new();
            let status = |html: &str| {
                let end = html.rfind("</p>").unwrap();
                html[html[..end].rfind('>').unwrap() + 1..end].to_string()
            };
            let html = rendered(app);
            assert!(!hidden(&html), "the panel shows as the page opens");
            assert_eq!(status(&html), " · starting the render threads… · rendering…");

            let mut m = Mandelbrot::default();
            m.set_resolution(640, 360);
            app.shown.set(Some(Shown {
                geometry: Geometry::of(&m),
                stats: Stats {
                    millis: 31.6,
                    perturbation: Some((2000, 7)),
                    samples: 1,
                },
            }));
            app.threads.set(Some(
                Started::new(10, 3, Some("worker 4: it did not start".into())).unwrap(),
            ));
            app.rendering.set(false);
            assert_eq!(
                status(&rendered(app)),
                "640 × 360 in 32 ms, perturbation: orbit of 2000, 7 BLA levels · on 3 of 10 threads"
            );

            // Put away, the panel comes back to say what went wrong.
            app.panel.set(false);
            assert!(hidden(&rendered(app)));
            app.notify("The link's zoom is not one this page can draw.".into());
            let html = rendered(app);
            assert!(!hidden(&html));
            assert!(html.contains("<p class=\"text-sm text-amber-300\">The link's zoom"));
            app.panel.set(false);
            app.rendering.set(true);
            app.fail("Could not draw the frame".into());
            let html = rendered(app);
            assert!(!hidden(&html));
            assert!(html.contains("<p class=\"text-sm text-red-400\">Could not draw the frame</p>"));
            // Nothing more is coming once an error has stopped the page.
            assert!(html.contains("7 BLA levels</p>"), "{html}");
        });
    }

    /// The anti-aliasing's count, and the flight's button and readout.
    #[test]
    fn the_panel_shows_the_antialiasing_and_the_flight() {
        Owner::new().with(|| {
            let app = App::new();
            let html = rendered(app);
            assert!(field(&html, "antialiasing") && field(&html, "samples"));
            assert!(html.contains("0 of 16 drawn"), "{html}");
            assert!(html.contains(">Fly</button>"), "{html}");
            assert!(!html.contains("frames/s"));

            let mut shown = shown();
            shown.stats.samples = 5;
            app.shown.set(Some(shown));
            app.view.update(|view| {
                view.set_samples(8);
                view.start_flight();
            });
            let html = rendered(app);
            assert!(html.contains("5 of 8 drawn"), "{html}");
            assert!(html.contains(">Stop</button>"), "{html}");
            assert!(
                html.contains("<p class=\"text-sm\">Frame 0 in 0.0 s, 0.0 frames/s"),
                "{html}"
            );

            // Off, there is no count to set; stopped, the readout stays.
            app.view.update(|view| {
                view.set_antialiasing(false);
                view.stop_flight();
            });
            let html = rendered(app);
            assert!(field(&html, "antialiasing") && !field(&html, "samples"));
            assert!(html.contains(">Fly</button>") && html.contains("frames/s"), "{html}");
        });
    }

    #[test]
    fn the_readouts_say_how_far_the_frame_and_the_flight_have_got() {
        let mut shown = shown();
        assert_eq!(drawn(None, 16), "0 of 16 drawn");
        assert_eq!(drawn(Some(&shown), 16), "1 of 16 drawn");
        shown.stats.samples = 12;
        assert_eq!(drawn(Some(&shown), 8), "8 of 8 drawn", "more drawn than now asked for");

        let mut view = View::new(Mandelbrot::default());
        view.start_flight();
        let b = view.benchmark().unwrap();
        assert_eq!(
            benchmark(&b),
            "Frame 0 in 0.0 s, 0.0 frames/s · deepest escape 0, 0.0% at the cap"
        );
    }

    #[test]
    fn a_crash_says_to_reload_and_why() {
        let message = crashed("panicked at src/main.rs:1:1: out of memory");
        assert!(
            message.starts_with("The renderer crashed; reload the page"),
            "{message}"
        );
        assert!(message.ends_with("out of memory"), "{message}");
    }
}
