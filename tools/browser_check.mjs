#!/usr/bin/env node
// Opens the built web app (wasm/dist) in a browser of its own and checks that it
// draws: headless, on a temporary profile, so no tab or login of yours is near.
//
//   node tools/browser_check.mjs chrome|firefox [--no-gpu] [--shots DIR] [--link '#re=...']
//
// It serves wasm/dist with the two isolation headers, opens the app on a few
// links in turn, and for each waits for the picture to come to rest, saves a
// screenshot and checks that the fractal is not blank. It then drives the app
// as a visitor does, by the wheel, a drag, a double click and the H key, and
// checks that the address follows, and at the end that nothing was logged as an
// error; in Chrome it then crashes the GPU's process, which the page has to
// outlive. --no-gpu hides WebGPU from the page, for its fallback to the CPU.
// --link opens that link alone.
// Chrome is driven over its DevTools protocol, Firefox over WebDriver BiDi.
// A headless Firefox has no WebGPU adapter, so there this checks the fallback.

import { spawn } from "node:child_process";
import { createServer } from "node:http";
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { extname, join, normalize } from "node:path";
import { inflateSync } from "node:zlib";

const args = process.argv.slice(2);
const browser = args.find((a) => a === "chrome" || a === "firefox");
if (!browser) {
  console.error("usage: node tools/browser_check.mjs chrome|firefox [--no-gpu] [--shots DIR]");
  process.exit(2);
}
const noGpu = args.includes("--no-gpu");
const shots = args.includes("--shots") ? args[args.indexOf("--shots") + 1] : null;
if (shots) mkdirSync(shots, { recursive: true });
const link = args.includes("--link") ? args[args.indexOf("--link") + 1] : null;
const root = new URL("../wasm/dist/", import.meta.url).pathname;
const [WIDTH, HEIGHT] = [1000, 700];
const sleep = (ms) => new Promise((done) => setTimeout(done, ms));

// --- the page's server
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

// --- the browser
const profile = mkdtempSync(join(tmpdir(), "rsfractal-browser-"));
const [binary, flags] = {
  chrome: [
    process.env.CHROME ?? "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    ["--headless=new", `--user-data-dir=${profile}`, "--remote-debugging-port=0", "--no-first-run",
      "--no-default-browser-check", "--use-mock-keychain", "--hide-scrollbars", `--window-size=${WIDTH},${HEIGHT}`, "about:blank"],
  ],
  firefox: [
    process.env.FIREFOX ?? "/Applications/Firefox.app/Contents/MacOS/firefox",
    ["--headless", "--no-remote", "--profile", profile, "--remote-debugging-port", "0", `--width=${WIDTH}`, `--height=${HEIGHT}`],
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

// --- one socket, with its commands and events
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

// --- what the two protocols say differently
const HIDE_GPU = "delete Navigator.prototype.gpu";
let page;
if (browser === "chrome") {
  const { targetInfos } = await send("Target.getTargets");
  const { targetId } = targetInfos.find((t) => t.type === "page");
  session = (await send("Target.attachToTarget", { targetId, flatten: true })).sessionId;
  for (const domain of ["Page", "Runtime", "Log"]) await send(`${domain}.enable`);
  await send("Emulation.setDeviceMetricsOverride", { width: WIDTH, height: HEIGHT, deviceScaleFactor: 1, mobile: false });
  if (noGpu) await send("Page.addScriptToEvaluateOnNewDocument", { source: HIDE_GPU });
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
  // A tab of its own: the first is the browser's start page, which is off limits.
  const { context } = await send("browsingContext.create", { type: "tab" });
  await send("browsingContext.setViewport", { context, viewport: { width: WIDTH, height: HEIGHT }, devicePixelRatio: 1 });
  if (noGpu) await send("script.addPreloadScript", { functionDeclaration: `() => { ${HIDE_GPU} }` });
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

/// The pixels of an 8-bit, non-interlaced PNG, which is what browsers write.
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

/// How many colours the part of the page left of the panel has.
function colours(png) {
  const { width, height, channels, data } = decode(png);
  const seen = new Set();
  for (let y = 10; y < height - 10; y += 3)
    for (let x = 10; x < width * 0.6; x += 3) seen.add(data.readUIntBE((y * width + x) * channels, 3));
  return seen.size;
}

let failures = 0;
const check = (good, what) => {
  console.log(`${good ? "ok  " : "FAIL"} ${what}`);
  if (!good) failures++;
};

/// Screenshots until two in a row are alike, but for the panel's frame rate:
/// what the app comes to rest on, and how long that took.
async function rest(name, limit = 30000) {
  const start = performance.now();
  const left = (png) => {
    const { width, height, channels, data } = decode(png);
    const rows = [];
    for (let y = 0; y < height; y++) rows.push(data.subarray(y * width * channels, (y * width + Math.floor(width * 0.7)) * channels));
    return Buffer.concat(rows);
  };
  let [last, png] = [null, null];
  while (performance.now() - start < limit) {
    await sleep(350);
    png = await page.shoot();
    const now = left(png);
    if (last?.equals(now) && colours(png) > 50) break;
    last = now;
  }
  const took = performance.now() - start;
  if (shots) writeFileSync(join(shots, `${browser}${noGpu ? "-no-gpu" : ""}-${name}.png`), png);
  check(colours(png) > 50 && took < limit, `${name}: ${colours(png)} colours, at rest after ${(took / 1000).toFixed(1)} s`);
  return png;
}

try {
  const VIEWS = link ? { link } : {
    home: "",
    seahorse: "#re=-0.7436439&im=0.1318259&zoom=1e-3&iter=2000",
    deep: "#re=-1.7490812690237&im=0.00000000000001&zoom=1e-10&iter=5000",
    striped: "#re=-0.7436439&im=0.1318259&zoom=1e-2&iter=1000&stripes=4&blend=0.6&memory=24&relief=1",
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

/// Opens the page afresh and uses it as a visitor does.
async function drive() {
  await page.open("about:blank");
  await page.open(site);
  const before = await rest("driven-0");
  const zoom = async () => Number(new URLSearchParams((await page.run("location.hash")).slice(1)).get("zoom") ?? 2);
  const [x, y] = [WIDTH * 0.3, HEIGHT * 0.4];
  await page.move(x, y);
  for (let i = 0; i < 5; i++) await page.wheel(x, y, -120);
  await sleep(900);
  const wheeled = await zoom();
  check(wheeled < 2 && wheeled > 0, `the wheel zooms in, and the address follows: zoom ${wheeled}`);
  const address = await page.run("location.hash");
  await page.press(x, y, 1);
  for (let i = 1; i <= 5; i++) {
    // Over a few frames, as by hand.
    await sleep(40);
    await page.move(x + 20 * i, y + 10 * i, true);
  }
  await sleep(40);
  await page.release(x + 100, y + 50, 1);
  await sleep(900);
  check((await page.run("location.hash")) !== address && (await zoom()) === wheeled, "a drag pans");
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
}

/// Has the GPU's process crash, which takes the GPU from the page: the same view
/// comes back, drawn by the CPU, and can still be moved.
async function crash() {
  const address = await page.run("location.hash");
  const root = session;
  session = undefined;
  await send("Browser.crashGpuProcess").catch(() => {});
  session = root;
  await sleep(1500);
  await rest("gpu-crashed");
  check((await page.run("location.hash")) === address, "the view outlives the GPU");
  // The page started over, and knows of no pointer until it moves.
  await page.move(WIDTH * 0.3, HEIGHT * 0.4);
  await page.wheel(WIDTH * 0.3, HEIGHT * 0.4, -120);
  await sleep(900);
  check((await page.run("location.hash")) !== address, "and can still be zoomed");
}

function errorsSoFar() {
  check(!logged.some(({ level }) => level === "error"), "no errors in the console");
  for (const { level, text } of logged.filter(({ level }) => ["error", "warning", "warn"].includes(level)).slice(0, 12))
    console.log(`     ${level}: ${String(text).slice(0, 400)}`);
}
