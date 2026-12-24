// Trunk's loader hooks: shows an error if the app fails to load.
export default function initializer() {
  return {
    onFailure: (error) => {
      console.error("Loading rsfractal failed:", error);
      const show = () => {
        if (window.coiReloading) return;
        const message = document.getElementById("message");
        // If not isolated, the message in index.html already says why.
        if (self.crossOriginIsolated) message.textContent = `rsfractal failed to load: ${error}`;
        message.hidden = false;
      };
      // On a first visit, give coi-serviceworker.js time to reload the page.
      const mayReload = !self.crossOriginIsolated && window.isSecureContext && navigator.serviceWorker;
      if (mayReload) {
        setTimeout(show, 3000);
      } else {
        show();
      }
    },
  };
}
