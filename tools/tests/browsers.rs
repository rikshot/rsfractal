//! The built web app in Chromium, Firefox and WebKit, by GPU and by CPU. Firefox has a GPU only in a window, so one
//! opens. The pictures are kept in `target/browsers`.
//!
//! `RSFRACTAL_SITE` names a page to test instead of `wasm/dist`, such as the published one.

use std::collections::HashSet;
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant, SystemTime};

use image::RgbaImage;
use playwright_rs::protocol::{BrowserContextOptions, WaitForFunctionOptions};
use playwright_rs::{Browser, LaunchOptions, Page, Playwright, ScreenshotClip, ScreenshotOptions, Viewport};
use rsfractal_tools::png::Difference;
use tokio::time::sleep;

const VIEWPORT: Viewport = Viewport {
    width: 1000,
    height: 700,
};

/// Pixels to a point, by GPU. Firefox opens a window, and only draws at the screen's own scale: a Mac's is Retina.
const SCALE: f64 = if cfg!(target_os = "macos") { 2.0 } else { 1.0 };

/// Left of the panel, whose frame rate keeps changing.
const FRACTAL: ScreenshotClip = ScreenshotClip {
    x: 0.0,
    y: 0.0,
    width: 640.0,
    height: 700.0,
};

/// An empty corner of the panel.
const PANEL: ScreenshotClip = ScreenshotClip {
    x: 900.0,
    y: 650.0,
    width: 90.0,
    height: 40.0,
};

/// The button that starts the benchmark.
const BENCHMARK: (f64, f64) = (735.0, 552.0);

/// Notes when each new picture is coloured. Pictures can come much more seldom than the page's own frames.
const COUNT_PICTURES: &str = r#"window.pictures = [];
if (window.GPUDevice) {
  const make = GPUDevice.prototype.createRenderPipeline, use = GPURenderPassEncoder.prototype.setPipeline;
  const colours = new WeakSet();
  GPUDevice.prototype.createRenderPipeline = function (d) {
    const made = make.call(this, d);
    if (d.fragment?.entryPoint === "fs_colour") colours.add(made);
    return made;
  };
  GPURenderPassEncoder.prototype.setPipeline = function (pipeline) {
    if (colours.has(pipeline)) pictures.push(performance.now());
    return use.call(this, pipeline);
  };
}"#;

/// Where the mouse zooms and drags.
const AT: (f64, f64) = (300.0, 280.0);

/// For a picture to come to rest, or the page to load.
const PATIENCE: Duration = Duration::from_secs(30);

const HIDE_GPU: &str = "delete Navigator.prototype.gpu";

/// Answers which GPU to use before the page asks. An empty page has no storage.
const KEEP_GPU: &str = "try { localStorage.setItem('gpu-kept', 'yes'); } catch {}";

/// Whatever this machine has.
const SLOW_GPU: &str = r#"Object.defineProperty(Navigator.prototype, "userAgent", { get: () => "Windows Chrome/ Edg/" });
WebGLRenderingContext.prototype.getParameter = () => "ANGLE (Intel, Intel(R) UHD Graphics (0x00009BC4) Direct3D11, D3D11)";"#;

/// Makes the shaders new on every page, so that they take as long as on a first visit: macOS remembers those it has
/// compiled.
const NEW_SHADERS: &str = r#"if (window.GPUDevice) {
  const make = GPUDevice.prototype.createShaderModule;
  const never = `if params.max_iterations == ${3e9 + Math.floor(Math.random() * 1e9)}u { return; }`;
  GPUDevice.prototype.createShaderModule = function (d) {
    return make.call(this, { ...d, code: d.code.replace(/fn iterate\(.*\) \{/, (start) => start + never) });
  };
}"#;

const VIEWS: [(&str, &str); 7] = [
    ("home", ""),
    ("seahorse", "#re=-0.7436439&im=0.1318259&zoom=1e-3&iter=2000"),
    ("deep", "#re=-1.7490812690237&im=0.00000000000001&zoom=1e-10&iter=5000"),
    (
        "minibrot",
        "#re=0x0.0000000000000000000000017466595f4d91671a8d33457f7c49ebed26b9306f197e5bac4488af5a8b1f6b0225b6faae\
         &im=0x1.000000000000000000000000e93978729a6b8e52c2e0094eb60e92c65639b2d9a55d9266770cc20af8304c72a4\
         &zoom=3.7e-61&iter=8100",
    ),
    (
        "striped",
        "#re=-0.7436439&im=0.1318259&zoom=1e-2&iter=1000&stripes=4&blend=0.6&memory=24&relief=1",
    ),
    (
        "deep-striped",
        "#re=-0.7436439&im=0.1318259&zoom=1e-9&iter=5000&stripes=5&blend=0.6&memory=24",
    ),
    // Its pixels jump over the returns of a bent minibrot.
    (
        "minibrot-edge",
        "#re=-0x0.be5f709482354fe77e50a24354af4b39c988c026b90325fdab\
         &im=0x0.21bf55d4fd8c2b56d22b1ecf97d5634f11740f7b5be85308a3&zoom=2.986e-12&iter=23400",
    ),
];

macro_rules! in_each_browser {
    ($($browser:ident),*) => {$(
        mod $browser {
            const NAME: &str = stringify!($browser);

            #[tokio::test]
            async fn draws_every_view() {
                super::draws_every_view(NAME, true).await;
            }

            #[tokio::test]
            async fn draws_every_view_without_a_gpu() {
                super::draws_every_view(NAME, false).await;
            }

            #[tokio::test]
            async fn follows_the_hand() {
                super::follows_the_hand(NAME, true).await;
            }

            #[tokio::test]
            async fn flies_smoothly() {
                super::flies_smoothly(NAME).await;
            }

            #[tokio::test]
            async fn follows_the_hand_without_a_gpu() {
                super::follows_the_hand(NAME, false).await;
            }
        }
    )*};
}

in_each_browser!(chromium, firefox, webkit);

async fn draws_every_view(browser: &str, gpu: bool) {
    let tab = Tab::open(browser, gpu, "views").await;
    for (name, link) in VIEWS {
        tab.visit(link).await;
        tab.rest(name).await;
    }
    tab.close().await;
}

async fn follows_the_hand(browser: &str, gpu: bool) {
    let tab = Tab::open(browser, gpu, "hand").await;
    let (mouse, (x, y)) = (tab.page.mouse(), AT);
    tab.visit("").await;
    tab.rest("before").await;

    mouse.move_to(x, y, None).await.unwrap();
    for _ in 0..5 {
        mouse.wheel(0.0, -120.0).await.unwrap();
    }
    let wheeled = tab.address_after("").await;
    let zoom = zoom_of(&wheeled);
    assert!(zoom > 0.0 && zoom < 2.0, "the wheel zooms in: {wheeled}");

    mouse.down(None).await.unwrap();
    for step in 1..=5 {
        // As slow as a hand, or all of it would fall into one frame.
        sleep(Duration::from_millis(40)).await;
        let step = f64::from(step);
        mouse.move_to(x + 20.0 * step, y + 10.0 * step, None).await.unwrap();
    }
    sleep(Duration::from_millis(40)).await;
    mouse.up(None).await.unwrap();
    let dragged = tab.address_after(&wheeled).await;
    assert_eq!(zoom_of(&dragged), zoom, "a drag only pans");

    // Or it would count as a third click.
    sleep(Duration::from_millis(600)).await;
    mouse.dblclick(x, y, None).await.unwrap();
    let clicked = tab.address_after(&dragged).await;
    let ratio = zoom_of(&clicked) / zoom;
    assert!((ratio - 0.25).abs() < 1e-6, "a double click zooms in {ratio} times");
    let after = tab.rest("after").await;

    let panel = tab.shoot(PANEL).await;
    tab.page.keyboard().press("h", None).await.unwrap();
    sleep(Duration::from_millis(600)).await;
    tab.rest("no-panel").await;
    assert!(panel != tab.shoot(PANEL).await, "H puts the panel away");

    // A page that lags behind is at rest too, on an earlier view.
    tab.visit(&clicked).await;
    let afresh = tab.rest("after-afresh").await;
    let share = Difference::of(&after, &afresh).past(32) as f64 / after.pixels().len() as f64;
    assert!(
        share < 0.02,
        "{:.1}% of the picture is not the address's",
        100.0 * share
    );
    tab.close().await;
}

/// It should do 60 a second, but not every GPU is fast.
async fn flies_smoothly(browser: &str) {
    let tab = Tab::open(browser, true, "flight").await;
    tab.page.add_init_script(COUNT_PICTURES).await.unwrap();
    tab.visit("").await;
    tab.rest("before").await;
    let mouse = tab.page.mouse();
    mouse.move_to(BENCHMARK.0, BENCHMARK.1, None).await.unwrap();
    sleep(Duration::from_millis(100)).await;
    mouse.click(BENCHMARK.0, BENCHMARK.1, None).await.unwrap();
    // The first frames are easy, so only the last 6 s count.
    sleep(Duration::from_secs(10)).await;
    let count = "() => { const from = performance.now() - 6000; return pictures.filter((at) => at > from).length; }";
    let rate = tab.page.evaluate::<f64>(count, ()).await.unwrap() / 6.0;
    println!("{rate:.0} pictures a second");
    fs::write(tab.pictures.join("after.png"), tab.page.screenshot(None).await.unwrap()).unwrap();
    assert!(rate > 0.0, "the benchmark isn't flying: was its button moved?");
    assert!(rate > 30.0, "only {rate:.0} pictures a second");
    tab.close().await;
}

/// Before the page can be used, and until the answer is to keep it.
#[tokio::test]
async fn chromium_asks_which_gpu_to_use() {
    let tab = Tab::fresh("chromium", true, "choice").await;
    tab.page.add_init_script(SLOW_GPU).await.unwrap();
    let asks = "() => document.getElementById('gpu').open";
    let text = "() => document.getElementById('gpu').innerText";
    tab.visit("").await;
    assert!(tab.page.evaluate::<bool>(asks, ()).await.unwrap());
    let choice: String = tab.page.evaluate(text, ()).await.unwrap();
    assert!(
        choice.contains("Keep Intel") && !choice.contains("msedge.exe"),
        "{choice}"
    );
    fs::write(
        tab.pictures.join("choice.png"),
        tab.page.screenshot(None).await.unwrap(),
    )
    .unwrap();

    // Without Windows' settings.
    let fast = "{ const link = document.querySelector('#gpu a'); link.removeAttribute('href'); link.click(); }";
    tab.page.evaluate_expression(fast).await.unwrap();
    let steps: String = tab.page.evaluate(text, ()).await.unwrap();
    assert!(
        steps.contains("Microsoft Edge") && steps.contains("msedge.exe"),
        "{steps}"
    );
    fs::write(tab.pictures.join("steps.png"), tab.page.screenshot(None).await.unwrap()).unwrap();

    tab.visit("").await;
    assert!(
        tab.page.evaluate::<bool>(asks, ()).await.unwrap(),
        "it is still the slow one"
    );
    let keep = "document.querySelector('#gpu button').click()";
    tab.page.evaluate_expression(keep).await.unwrap();
    assert!(!tab.page.evaluate::<bool>(asks, ()).await.unwrap());
    tab.visit("").await;
    assert!(!tab.page.evaluate::<bool>(asks, ()).await.unwrap(), "it was kept");
    tab.close().await;
}

/// Only Chromium can be told to crash it.
#[tokio::test]
async fn chromium_outlives_its_gpu() {
    let tab = Tab::open("chromium", true, "crash").await;
    tab.visit(VIEWS[1].1).await;
    tab.rest("before").await;
    let before = tab.address().await;
    // The page puts another canvas in its place.
    let mark = "document.getElementById('view').marked = true";
    tab.page.evaluate_expression(mark).await.unwrap();
    let devtools = tab.browser.new_browser_cdp_session().await.unwrap();
    // Has no answer if the crash comes first.
    let crash = devtools.send("Browser.crashGpuProcess", None);
    let _ = tokio::time::timeout(Duration::from_secs(2), crash).await;
    tab.until("() => !document.getElementById('view').marked").await;
    tab.rest("after").await;
    assert_eq!(tab.address().await, before);
    // The restarted app has no pointer position until the pointer moves.
    let mouse = tab.page.mouse();
    mouse.move_to(AT.0, AT.1, None).await.unwrap();
    mouse.wheel(0.0, -120.0).await.unwrap();
    tab.address_after(&before).await;
    tab.browser.close().await.unwrap();
}

struct Tab {
    _playwright: Playwright,
    browser: Browser,
    page: Page,
    site: String,
    gpu: bool,
    pictures: PathBuf,
}

impl Tab {
    async fn open(name: &str, gpu: bool, test: &str) -> Self {
        let tab = Self::fresh(name, gpu, test).await;
        tab.page.add_init_script(KEEP_GPU).await.unwrap();
        tab
    }

    async fn fresh(name: &str, gpu: bool, test: &str) -> Self {
        let site = std::env::var("RSFRACTAL_SITE").unwrap_or_else(|_| serve(built_page()));
        let playwright = Playwright::launch().await.unwrap();
        let options = LaunchOptions::new();
        let browser = match name {
            "chromium" => {
                // Playwright's default is a smaller build without a GPU.
                let mut options = options.channel(name.into());
                if gpu {
                    options = options.args(vec![format!("--force-device-scale-factor={SCALE}")]);
                }
                playwright.chromium().launch_with_options(options)
            }
            "firefox" => playwright.firefox().launch_with_options(options.headless(!gpu)),
            _ => playwright.webkit().launch_with_options(options),
        };
        let browser = browser
            .await
            .expect("a browser, from `playwright-rs install`: see Tests in README.md");
        let context = BrowserContextOptions::builder()
            .viewport(VIEWPORT)
            .device_scale_factor(if gpu { SCALE } else { 1.0 })
            .build();
        let page = browser.new_context_with_options(context).await.unwrap();
        let page = page.new_page().await.unwrap();
        let script = if gpu { NEW_SHADERS } else { HIDE_GPU };
        page.add_init_script(script).await.unwrap();

        let by = if gpu { "gpu" } else { "cpu" };
        let pictures = root().join(format!("target/browsers/{name}-{by}-{test}"));
        fs::create_dir_all(&pictures).unwrap();
        Self {
            _playwright: playwright,
            browser,
            page,
            site,
            gpu,
            pictures,
        }
    }

    async fn visit(&self, link: &str) {
        // A change of the fragment alone would not load the page.
        self.page.goto("about:blank", None).await.unwrap();
        self.page.goto(&format!("{}{link}", self.site), None).await.unwrap();
        let isolated: bool = self.page.evaluate("() => self.crossOriginIsolated", ()).await.unwrap();
        assert!(isolated, "the page may use threads");
        // It compiles its shaders first.
        self.until("() => document.getElementById('loading').hidden").await;
        // Playwright's scale is only for show in some browsers, and the mouse would miss.
        let fits = "() => { const view = document.getElementById('view');
            return view.width === view.clientWidth * devicePixelRatio; }";
        self.until(fits).await;
        // The page would draw on the CPU without a word.
        let adapter = "async () => !!(await navigator.gpu?.requestAdapter())";
        let gpu: bool = self.page.evaluate(adapter, ()).await.unwrap();
        assert_eq!(gpu, self.gpu, "whether the browser has a GPU");
    }

    async fn shoot(&self, clip: ScreenshotClip) -> Vec<u8> {
        let options = ScreenshotOptions::builder().clip(clip).build();
        self.page.screenshot(options).await.unwrap()
    }

    /// The picture, once it stays the same.
    async fn rest(&self, name: &str) -> RgbaImage {
        let start = Instant::now();
        let mut last = vec![];
        loop {
            sleep(Duration::from_millis(350)).await;
            let png = self.shoot(FRACTAL).await;
            fs::write(self.pictures.join(format!("{name}.png")), &png).unwrap();
            let late = start.elapsed() > PATIENCE;
            if png == last || late {
                let picture = image::load_from_memory(&png).unwrap().into_rgba8();
                let colours = picture.pixels().step_by(7).collect::<HashSet<_>>().len();
                // Before the first frame it is black, and at rest too.
                if !late && colours > 50 {
                    println!("{name}: at rest after {:.1} s", start.elapsed().as_secs_f64());
                    return picture;
                }
                let errors = self.errors();
                assert!(!late, "{name} never comes to rest, with {colours} colours: {errors:?}");
            }
            last = png;
        }
    }

    async fn address(&self) -> String {
        self.page.evaluate("() => location.hash", ()).await.unwrap()
    }

    /// The address once it has changed from `before` and stays the same. The page writes it every 400 ms.
    async fn address_after(&self, before: &str) -> String {
        self.until(&format!("() => location.hash !== '{before}'")).await;
        let mut address = self.address().await;
        loop {
            sleep(Duration::from_millis(900)).await;
            let now = self.address().await;
            if now == address {
                return now;
            }
            address = now;
        }
    }

    async fn until(&self, condition: &str) {
        let options = WaitForFunctionOptions::default().timeout(PATIENCE.as_secs_f64() * 1e3);
        if let Err(error) = self.page.wait_for_function(condition, options).await {
            panic!("{condition}: {error}");
        }
    }

    /// What the page has logged as an error, or thrown.
    fn errors(&self) -> Vec<String> {
        let mut errors = self.page.page_errors();
        let logged = self
            .page
            .console_messages()
            .into_iter()
            .filter(|message| message.type_() == "error");
        errors.extend(logged.map(|message| message.text().to_owned()));
        errors
    }

    async fn close(self) {
        let quiet = "() => document.getElementById('message').hidden";
        assert!(
            self.page.evaluate::<bool>(quiet, ()).await.unwrap(),
            "the page complains"
        );
        self.browser.close().await.unwrap();
        let errors = self.errors();
        assert!(errors.is_empty(), "in the console: {errors:?}");
    }
}

fn zoom_of(address: &str) -> f64 {
    let zoom = address.split(['#', '&']).find_map(|part| part.strip_prefix("zoom="));
    zoom.unwrap_or_else(|| panic!("no zoom in {address:?}"))
        .parse()
        .unwrap()
}

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_owned()
}

/// Built anew if its sources have changed. Every test has its own process, so all but the first wait for a lock.
fn built_page() -> PathBuf {
    let root = root();
    let lock = fs::File::create(root.join("target/browsers.lock")).unwrap();
    lock.lock().unwrap();
    let dist = root.join("wasm/dist");
    let built = fs::metadata(dist.join("index.html")).and_then(|page| page.modified());
    let sources = [
        ".cargo",
        "Cargo.toml",
        "Cargo.lock",
        "mandelbrot",
        "gpu",
        "viewer",
        "wasm/src",
        "wasm/Cargo.toml",
        "wasm/rust-toolchain",
        "wasm/index.html",
        "wasm/initializer.js",
        "wasm/Trunk.toml",
    ];
    if !built.is_ok_and(|built| sources.iter().all(|source| changed(&root.join(source)) <= built)) {
        let trunk = Command::new("trunk")
            .args(["-C", "wasm", "build", "--release"])
            .current_dir(&root)
            // Cargo sets both to stable, and the page needs the nightly of wasm/rust-toolchain.
            .env_remove("RUSTUP_TOOLCHAIN")
            .env_remove("CARGO")
            .status();
        assert!(trunk.expect("trunk is installed").success(), "the page can't be built");
    }
    dist
}

fn changed(path: &Path) -> SystemTime {
    let own = fs::metadata(path).and_then(|entry| entry.modified()).unwrap();
    let inside = fs::read_dir(path).into_iter().flatten().flatten();
    inside.map(|entry| changed(&entry.path())).fold(own, SystemTime::max)
}

/// Serves the files in `folder` with the headers that threads need. Returns the address.
fn serve(folder: PathBuf) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = format!("http://{}/", listener.local_addr().unwrap());
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let folder = folder.clone();
            // A browser may well hang up early.
            std::thread::spawn(move || answer(stream, &folder).ok());
        }
    });
    address
}

fn answer(mut stream: TcpStream, folder: &Path) -> std::io::Result<()> {
    let mut lines = BufReader::new(stream.try_clone()?).lines();
    let request = lines.next().transpose()?.unwrap_or_default();
    while lines.next().transpose()?.is_some_and(|line| !line.is_empty()) {}
    let path = request.split([' ', '?']).nth(1).unwrap_or_default();
    let path = Path::new(match path.trim_start_matches('/') {
        "" => "index.html",
        path => path,
    });
    let inside = path.components().all(|part| matches!(part, Component::Normal(_)));
    let (status, body) = match fs::read(folder.join(path)) {
        Ok(body) if inside => ("200 OK", body),
        _ => ("404 Not Found", vec![]),
    };
    let kind = match path.extension().and_then(|extension| extension.to_str()) {
        Some("html") => "text/html",
        Some("js") => "text/javascript",
        Some("wasm") => "application/wasm",
        _ => "application/octet-stream",
    };
    write!(
        stream,
        "HTTP/1.1 {status}\r\nContent-Type: {kind}\r\nContent-Length: {}\r\nConnection: close\r\n\
         Cross-Origin-Opener-Policy: same-origin\r\nCross-Origin-Embedder-Policy: require-corp\r\n\r\n",
        body.len()
    )?;
    stream.write_all(&body)
}
