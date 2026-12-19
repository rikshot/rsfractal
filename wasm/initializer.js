// Trunk's loader hooks. The app starts its own worker pool once it is loaded
// (see `open` in src/page.rs), so nothing here has to wait for it.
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
      // There is no app to say what went wrong, so the page does.
      const show = () => {
        if (window.coiReloading) return;
        const message = document.getElementById("message");
        // On a page that is not isolated, that is why: there is no shared
        // memory for the workers. The message says so already.
        if (self.crossOriginIsolated) message.textContent = `rsfractal failed to load: ${error}`;
        message.hidden = false;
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
