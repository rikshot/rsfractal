// Trunk's loader hooks. The app starts its own worker pool once it is loaded
// (see `App::start_pool` in src/main.rs), so nothing here has to wait for it.
export default function initializer() {
  return {
    onStart: () => {
      console.time("rsfractal loaded");
    },
    onProgress: ({ current, total }) => {
      if (total) {
        console.debug("Loading...", Math.round((current / total) * 100), "%");
      }
    },
    onComplete: () => {
      console.timeEnd("rsfractal loaded");
    },
    onSuccess: () => {},
    onFailure: (error) => {
      console.error("Loading rsfractal failed:", error);
      // The page is empty until the app mounts, so say what went wrong there.
      const show = () => {
        if (window.coiReloading) return;
        const message = document.createElement("p");
        message.style.cssText = "padding: 1rem; color: white; font-family: sans-serif";
        // Shared WebAssembly memory, which the worker pool needs, exists only
        // on a cross-origin isolated page.
        message.textContent = self.crossOriginIsolated
          ? `rsfractal failed to load: ${error}`
          : "rsfractal renders on WebAssembly threads, which a browser allows only on a " +
            "cross-origin isolated page, and it has not isolated this one. The page's " +
            "service worker sets that up on https or localhost, but not in a private " +
            "window or with service workers turned off: try a regular window.";
        document.body.append(message);
      };
      // On a first visit coi-serviceworker.js installs itself and reloads the
      // page, isolated; the load can fail before it gets that far. So while a
      // service worker may yet take over, the message waits for the reload.
      const takingOver =
        !self.crossOriginIsolated && window.isSecureContext && navigator.serviceWorker?.controller === null;
      if (takingOver) {
        setTimeout(show, 3000);
      } else {
        show();
      }
    },
  };
}
