// Trunk's loader hooks: shows an error if the app fails to load.

// The maker of the GPU in use, if it may be the slower of two. The page asks for the faster one, but on Windows no browser
// listens, or says so. None tells whether there are two either.
function slowGpu() {
  if (!navigator.userAgent.includes("Windows")) return null;
  const gl = document.createElement("canvas").getContext("webgl");
  if (!gl) return null;
  const info = gl.getExtension("WEBGL_debug_renderer_info");
  // Such as "ANGLE (AMD, AMD Radeon(TM) Graphics (0x00001638) Direct3D11 vs_5_0 ps_5_0, D3D11)". Firefox names a similar
  // one instead.
  const name = gl.getParameter(info ? info.UNMASKED_RENDERER_WEBGL : gl.RENDERER);
  gl.getExtension("WEBGL_lose_context")?.loseContext();
  if (/Radeon (\(TM\) )?(RX|PRO)|Arc\(TM\) [AB]\d/i.test(name)) return null;
  return name.match(/AMD|Intel/)?.[0] ?? null;
}

// By what the user agent says, as Edge also claims to be Chrome.
const BROWSERS = [
  ["Edg/", "Microsoft Edge", "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe"],
  ["Firefox/", "Firefox", "C:\\Program Files\\Mozilla Firefox\\firefox.exe"],
  ["Chrome/", "Google Chrome", "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe"],
];

// Asks for the choice that no browser gives. A page can't switch itself, but it can open the setting that does. Asks
// again on the next visit, unless the answer was to keep this one.
function askForGpu() {
  const key = "gpu-kept";
  try {
    if (localStorage.getItem(key)) return;
  } catch {
    // Without storage it asks every time.
  }
  const maker = slowGpu();
  if (!maker) return;
  const dialog = document.getElementById("gpu");
  const [, browser, path] = BROWSERS.find(([mark]) => navigator.userAgent.includes(mark)) ?? ["", "your browser", ""];
  for (const place of dialog.querySelectorAll(".maker")) place.textContent = maker;
  for (const place of dialog.querySelectorAll(".browser")) place.textContent = browser;
  dialog.querySelector("code").textContent = path;
  dialog.querySelector("a").addEventListener("click", () => {
    document.getElementById("gpu-choice").hidden = true;
    document.getElementById("gpu-steps").hidden = false;
  });
  dialog.querySelector("button").addEventListener("click", () => {
    try {
      localStorage.setItem(key, "yes");
    } catch {}
    dialog.close();
  });
  dialog.showModal();
}

export default function initializer() {
  if (self.crossOriginIsolated) askForGpu();
  return {
    onFailure: (error) => {
      console.error("Loading rsfractal failed:", error);
      const message = document.getElementById("message");
      // If not isolated, the message in index.html already says why.
      if (self.crossOriginIsolated) message.textContent = `rsfractal failed to load: ${error}`;
      message.hidden = false;
      document.getElementById("loading").hidden = true;
    },
  };
}
