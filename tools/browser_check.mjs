#!/usr/bin/env node
// Checks that the built web app (wasm/dist) works in a headless browser, on a
// temporary profile.
//
//   node tools/browser_check.mjs chrome|firefox [--window] [--no-gpu] [--shots DIR] [--link '#re=...']
//
// --window  shows the browser: Firefox has WebGPU only then
// --no-gpu  hides WebGPU, to test the CPU fallback
// --shots   saves screenshots in DIR
// --link    opens only that link

import { spawn } from "node:child_process";
import { createServer } from "node:http";
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { extname, join, normalize } from "node:path";
import { parseArgs } from "node:util";
import { inflateSync } from "node:zlib";

const usage = (error) => {
  if (error) console.error(error.message);
  console.error("usage: node tools/browser_check.mjs chrome|firefox [--window] [--no-gpu] [--shots DIR] [--link '#re=...']");
  process.exit(2);
};
const options = { window: { type: "boolean" }, "no-gpu": { type: "boolean" }, shots: { type: "string" }, link: { type: "string" } };
let parsed;
try {
  parsed = parseArgs({ options, allowPositionals: true });
} catch (error) {
  usage(error);
}
const { window: windowed, "no-gpu": noGpu, shots, link } = parsed.values;
const [browser, ...more] = parsed.positionals;
if (!["chrome", "firefox"].includes(browser) || more.length) usage();
if (shots) mkdirSync(shots, { recursive: true });
const root = new URL("../wasm/dist/", import.meta.url).pathname;
const [WIDTH, HEIGHT] = [1000, 700];
/// In milliseconds.
const REST_LIMIT = 30000;
const sleep = (ms) => new Promise((done) => setTimeout(done, ms));

const TYPES = { ".html": "text/html", ".js": "text/javascript", ".wasm": "application/wasm" };
const server = createServer((request, response) => {
  const path = normalize(new URL(request.url, "http://x").pathname).replace(/\/$/, "/index.html");
  try {
    const body = readFileSync(join(root, path));
    response.writeHead(200, {
      "Content-Type": TYPES[extname(path)] ?? "application/octet-stream",
      "Cross-Origin-Opener-Policy": "same-origin",
      "Cross-Origin-Embedder-Policy": "require-corp",
    });
    response.end(body);
  } catch {
    response.writeHead(404).end();
  }
});
await new Promise((up) => server.listen(0, "127.0.0.1", up));
const site = `http://127.0.0.1:${server.address().port}/`;

const profile = mkdtempSync(join(tmpdir(), "rsfractal-browser-"));
const [binary, flags] = {
  chrome: [
    process.env.CHROME ?? "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    [...(windowed ? [] : ["--headless=new"]), `--user-data-dir=${profile}`, "--remote-debugging-port=0", "--no-first-run",
      "--no-default-browser-check", "--use-mock-keychain", "--hide-scrollbars", `--window-size=${WIDTH},${HEIGHT}`, "about:blank"],
  ],
  firefox: [
    process.env.FIREFOX ?? "/Applications/Firefox.app/Contents/MacOS/firefox",
    [...(windowed ? [] : ["--headless"]), "--no-remote", "--profile", profile, "--remote-debugging-port", "0", `--width=${WIDTH}`, `--height=${HEIGHT}`],
  ],
}[browser];
const child = spawn(binary, flags, { stdio: ["ignore", "ignore", "pipe"] });
process.on("exit", () => {
  child.kill();
  rmSync(profile, { recursive: true, force: true, maxRetries: 5 });
});
const endpoint = await new Promise((found, failed) => {
  let log = "";
  child.stderr.on("data", (data) => {
    log += data;
    const url = log.match(/(?:DevTools|WebDriver BiDi) listening on (ws:\S+)/);
    if (url) found(url[1]);
  });
  child.on("exit", () => failed(new Error(`${browser} did not start: ${log.slice(-500)}`)));
  setTimeout(() => failed(new Error(`${browser} did not answer: ${log.slice(-500)}`)), 30000).unref();
});

const socket = new WebSocket(browser === "chrome" ? endpoint : `${endpoint}/session`);
await new Promise((open, failed) => ((socket.onopen = open), (socket.onerror = failed)));
const pending = new Map();
const logged = [];
let [next, session] = [1, undefined];
const log = (level, text) => logged.push({ level, text });
socket.onmessage = ({ data }) => {
  const message = JSON.parse(data);
  if (message.id) {
    const { done, failed } = pending.get(message.id);
    pending.delete(message.id);
    if (message.error) failed(new Error(message.message ?? message.error.message ?? message.error));
    else done(message.result);
  } else if (message.method === "Runtime.consoleAPICalled") {
    log(message.params.type, message.params.args.map((a) => a.value ?? a.description).join(" "));
  } else if (message.method === "Runtime.exceptionThrown") {
    log("error", message.params.exceptionDetails.exception?.description ?? message.params.exceptionDetails.text);
  } else if (message.method === "Log.entryAdded") {
    log(message.params.entry.level, message.params.entry.text);
  } else if (message.method === "log.entryAdded") {
    log(message.params.level, message.params.text);
  }
};
const send = (method, params = {}) =>
  new Promise((done, failed) => {
    pending.set(next, { done, failed });
    socket.send(JSON.stringify({ id: next++, method, params, ...(session && { sessionId: session }) }));
  });

const HIDE_GPU = "delete Navigator.prototype.gpu";
/// Makes the shaders new on every page, so that they take as long as on a first visit: macOS remembers those it has
/// compiled.
const NEW_SHADERS = `if (window.GPUDevice) {
  const make = GPUDevice.prototype.createShaderModule;
  const never = "if params.max_iterations == " + (3e9 + Math.floor(Math.random() * 1e9)) + "u { return; }";
  GPUDevice.prototype.createShaderModule = function (d) {
    return make.call(this, { ...d, code: d.code.replace(/fn iterate\\(.*\\) \\{/, (start) => start + never) });
  };
}`;
const PRELOAD = noGpu ? HIDE_GPU : NEW_SHADERS;
let page;
if (browser === "chrome") {
  const { targetInfos } = await send("Target.getTargets");
  const { targetId } = targetInfos.find((t) => t.type === "page");
  session = (await send("Target.attachToTarget", { targetId, flatten: true })).sessionId;
  for (const domain of ["Page", "Runtime", "Log"]) await send(`${domain}.enable`);
  await send("Emulation.setDeviceMetricsOverride", { width: WIDTH, height: HEIGHT, deviceScaleFactor: 1, mobile: false });
  await send("Page.addScriptToEvaluateOnNewDocument", { source: PRELOAD });
  const mouse = (type, x, y, more = {}) => send("Input.dispatchMouseEvent", { type, x, y, ...more });
  page = {
    open: (url) => send("Page.navigate", { url }),
    run: async (expression) =>
      (await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true })).result.value,
    shoot: async () => Buffer.from((await send("Page.captureScreenshot", { format: "png" })).data, "base64"),
    wheel: (x, y, deltaY) => mouse("mouseWheel", x, y, { deltaX: 0, deltaY }),
    move: (x, y, held) => mouse("mouseMoved", x, y, held ? { button: "left", buttons: 1 } : {}),
    press: (x, y, n) => mouse("mousePressed", x, y, { button: "left", buttons: 1, clickCount: n }),
    release: (x, y, n) => mouse("mouseReleased", x, y, { button: "left", clickCount: n }),
    key: async (key) => {
      for (const type of ["keyDown", "keyUp"])
        await send("Input.dispatchKeyEvent", { type, key, code: `Key${key.toUpperCase()}`, ...(type === "keyDown" && { text: key }) });
    },
  };
} else {
  await send("session.new", { capabilities: {} });
  await send("session.subscribe", { events: ["log.entryAdded"] });
  // Not the first tab: BiDi may not control the browser's start page.
  const { context } = await send("browsingContext.create", { type: "tab" });
  await send("browsingContext.setViewport", { context, viewport: { width: WIDTH, height: HEIGHT }, ...(!windowed && { devicePixelRatio: 1 }) });
  await send("script.addPreloadScript", { functionDeclaration: `() => { ${PRELOAD} }` });
  const act = (type, id, actions) =>
    send("input.performActions", { context, actions: [{ type, id, ...(type === "pointer" && { parameters: { pointerType: "mouse" } }), actions }] });
  const at = (x, y) => ({ type: "pointerMove", x: Math.round(x), y: Math.round(y) });
  page = {
    open: (url) => send("browsingContext.navigate", { context, url, wait: "interactive" }),
    run: async (expression) =>
      (await send("script.evaluate", { expression, target: { context }, awaitPromise: true })).result?.value,
    shoot: async () => Buffer.from((await send("browsingContext.captureScreenshot", { context })).data, "base64"),
    wheel: (x, y, deltaY) => act("wheel", "wheel", [{ type: "scroll", x, y, deltaX: 0, deltaY }]),
    move: (x, y) => act("pointer", "mouse", [at(x, y)]),
    press: () => act("pointer", "mouse", [{ type: "pointerDown", button: 0 }]),
    release: () => act("pointer", "mouse", [{ type: "pointerUp", button: 0 }]),
    key: (key) => act("key", "keys", [{ type: "keyDown", value: key }, { type: "keyUp", value: key }]),
  };
}

/// Reads only 8-bit, non-interlaced PNGs, which is what browsers write.
function decode(png) {
  const [width, height] = [png.readUInt32BE(16), png.readUInt32BE(20)];
  const channels = { 2: 3, 6: 4 }[png[25]];
  const parts = [];
  for (let at = 8; at < png.length; ) {
    const length = png.readUInt32BE(at);
    if (png.toString("latin1", at + 4, at + 8) === "IDAT") parts.push(png.subarray(at + 8, at + 8 + length));
    at += length + 12;
  }
  const raw = inflateSync(Buffer.concat(parts));
  const stride = width * channels;
  const out = Buffer.alloc(stride * height);
  for (let y = 0; y < height; y++) {
    const filter = raw[y * (stride + 1)];
    for (let i = 0; i < stride; i++) {
      const a = i >= channels ? out[y * stride + i - channels] : 0;
      const b = y > 0 ? out[(y - 1) * stride + i] : 0;
      const c = i >= channels && y > 0 ? out[(y - 1) * stride + i - channels] : 0;
      const p = a + b - c;
      const [pa, pb, pc] = [Math.abs(p - a), Math.abs(p - b), Math.abs(p - c)];
      const paeth = pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
      out[y * stride + i] = raw[y * (stride + 1) + 1 + i] + [0, a, b, (a + b) >> 1, paeth][filter];
    }
  }
  return { width, height, channels, data: out };
}

function colours({ width, height, channels, data }) {
  const seen = new Set();
  for (let y = 10; y < height - 10; y += 3)
    for (let x = 10; x < width * 0.6; x += 3) seen.add(data.readUIntBE((y * width + x) * channels, 3));
  return seen.size;
}

/// Leaves out the panel, whose frame rate keeps changing.
function left({ width, height, channels, data }) {
  const rows = [];
  for (let y = 0; y < height; y++) rows.push(data.subarray(y * width * channels, (y * width + Math.floor(width * 0.7)) * channels));
  return Buffer.concat(rows);
}

/// The share of bytes that clearly differ.
function difference(one, other) {
  const [a, b] = [one, other].map((png) => left(decode(png)));
  let differing = 0;
  for (let i = 0; i < a.length; i++) differing += Math.abs(a[i] - b[i]) > 32;
  return differing / a.length;
}

let failures = 0;
const check = (good, what) => {
  console.log(`${good ? "ok  " : "FAIL"} ${what}`);
  if (!good) failures++;
};

/// Takes screenshots until two in a row match.
async function rest(name) {
  const start = performance.now();
  let [last, png, seen] = [null, null, 0];
  while (performance.now() - start < REST_LIMIT) {
    await sleep(350);
    png = await page.shoot();
    const picture = decode(png);
    const now = left(picture);
    seen = colours(picture);
    if (last?.equals(now) && seen > 50) break;
    last = now;
  }
  const took = performance.now() - start;
  if (shots) writeFileSync(join(shots, `${browser}${noGpu ? "-no-gpu" : ""}-${name}.png`), png);
  check(seen > 50 && took < REST_LIMIT, `${name}: ${seen} colours, at rest after ${(took / 1000).toFixed(1)} s`);
  return png;
}

const address = () => page.run("location.hash");

try {
  const VIEWS = link ? { link } : {
    home: "",
    seahorse: "#re=-0.7436439&im=0.1318259&zoom=1e-3&iter=2000",
    deep: "#re=-1.7490812690237&im=0.00000000000001&zoom=1e-10&iter=5000",
    minibrot:
      "#re=0x0.0000000000000000000000017466595f4d91671a8d33457f7c49ebed26b9306f197e5bac4488af5a8b1f6b0225b6faae" +
      "&im=0x1.000000000000000000000000e93978729a6b8e52c2e0094eb60e92c65639b2d9a55d9266770cc20af8304c72a4&zoom=3.7e-61&iter=8100",
    striped: "#re=-0.7436439&im=0.1318259&zoom=1e-2&iter=1000&stripes=4&blend=0.6&memory=24&relief=1",
    "deep-striped": "#re=-0.7436439&im=0.1318259&zoom=1e-9&iter=5000&stripes=5&blend=0.6&memory=24",
    // Its pixels jump over the returns of a bent minibrot.
    "minibrot-edge":
      "#re=-0x0.be5f709482354fe77e50a24354af4b39c988c026b90325fdab" +
      "&im=0x0.21bf55d4fd8c2b56d22b1ecf97d5634f11740f7b5be85308a3&zoom=2.986e-12&iter=23400",
  };
  for (const [name, fragment] of Object.entries(VIEWS)) {
    await page.open("about:blank");
    await page.open(site + fragment);
    if (name === "home" || link) {
      check(await page.run("self.crossOriginIsolated"), "the page is cross-origin isolated");
      const gpu = await page.run("navigator.gpu ? navigator.gpu.requestAdapter().then((a) => a ? 'yes' : 'no adapter') : 'no'");
      console.log(`     WebGPU: ${gpu}`);
    }
    await rest(name);
  }
  if (!link) await drive();
  errorsSoFar();
  if (!link && !noGpu && browser === "chrome") await crash();
} catch (error) {
  check(false, String(error.stack ?? error));
  errorsSoFar();
} finally {
  socket.close();
  child.removeAllListeners("exit");
  const gone = new Promise((done) => child.on("exit", done));
  child.kill();
  await Promise.race([gone, sleep(5000)]);
  server.close();
  server.closeAllConnections();
}
process.exit(failures ? 1 : 0);

async function drive() {
  await page.open("about:blank");
  await page.open(site);
  const before = await rest("driven-0");
  const zoom = async () => Number(new URLSearchParams((await address()).slice(1)).get("zoom") ?? 2);
  const [x, y] = [WIDTH * 0.3, HEIGHT * 0.4];
  await page.move(x, y);
  for (let i = 0; i < 5; i++) await page.wheel(x, y, -120);
  await sleep(900);
  const wheeled = await zoom();
  check(wheeled < 2 && wheeled > 0, `the wheel zooms in, and the address follows: zoom ${wheeled}`);
  const pressed = await address();
  await page.press(x, y, 1);
  for (let i = 1; i <= 5; i++) {
    await sleep(40);
    await page.move(x + 20 * i, y + 10 * i, true);
  }
  await sleep(40);
  await page.release(x + 100, y + 50, 1);
  await sleep(900);
  check((await address()) !== pressed && (await zoom()) === wheeled, "a drag pans");
  await sleep(600);
  await page.move(x, y);
  for (const n of [1, 2]) {
    await page.press(x, y, n);
    await page.release(x, y, n);
  }
  await sleep(900);
  check(Math.abs((await zoom()) / wheeled - 0.25) < 1e-6, `a double click zooms in four times: zoom ${await zoom()}`);
  const after = await rest("driven-1");
  check(!after.equals(before), "the picture changed");
  await page.key("h");
  await sleep(600);
  const bare = await rest("no-panel");
  check(!bare.equals(after), "H puts the panel away");
  check(await page.run("document.getElementById('message').hidden"), "the page has nothing to complain of");
  // A page that lags behind shows an earlier view, which has changed too.
  const link = await address();
  await page.open("about:blank");
  await page.open(site + link);
  const share = difference(after, await rest("driven-1-afresh"));
  check(share < 0.02, `the picture is the address's: ${(100 * share).toFixed(2)}% differs from it opened afresh`);
}

/// The page must come back with the same view, drawn by the CPU.
async function crash() {
  const before = await address();
  const root = session;
  session = undefined;
  await send("Browser.crashGpuProcess").catch(() => {});
  session = root;
  await sleep(1500);
  await rest("gpu-crashed");
  check((await address()) === before, "the view outlives the GPU");
  // The restarted app has no pointer position until the pointer moves.
  await page.move(WIDTH * 0.3, HEIGHT * 0.4);
  await page.wheel(WIDTH * 0.3, HEIGHT * 0.4, -120);
  await sleep(900);
  check((await address()) !== before, "and can still be zoomed");
}

function errorsSoFar() {
  check(!logged.some(({ level }) => level === "error"), "no errors in the console");
  for (const { level, text } of logged.filter(({ level }) => ["error", "warning", "warn"].includes(level)).slice(0, 12))
    console.log(`     ${level}: ${String(text).slice(0, 400)}`);
}
