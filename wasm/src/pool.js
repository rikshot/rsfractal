// The render threads: web workers that each instantiate the app's module on
// its shared memory and run one rayon thread there (see src/pool.rs).
//
// This file runs twice over. On the page, `startWorkers` spawns the workers
// and `runWorkers` sets them going; in each worker, a copy of it waits to be
// told which module and memory to load. It is fetched once and spawned from a
// blob, as wasm-bindgen-rayon does, so the worker inherits the page's
// cross-origin isolation rather than needing the headers on a response of its
// own.

const INIT = "rsfractal_worker_init";
const READY = "rsfractal_worker_ready";
const FAILED = "rsfractal_worker_failed";
const RUN = "rsfractal_worker_run";

if (typeof WorkerGlobalScope !== "undefined" && self instanceof WorkerGlobalScope) {
  self.addEventListener("message", async function init({ data }) {
    if (data?.type !== INIT) return;
    self.removeEventListener("message", init);
    let app;
    try {
      app = await import(data.mainJS);
      await app.default({ module_or_path: data.module, memory: data.memory });
    } catch (error) {
      postMessage({ type: FAILED, message: String(error) });
      return;
    }
    // Takes its thread only when told to, once the pool is built and the
    // thread is waiting for it. A worker the page gave up on is never told,
    // and is ended once it answers.
    self.addEventListener("message", ({ data }) => {
      if (data?.type === RUN) app.rsfractal_pool_thread();
    });
    postMessage({ type: READY });
  });
}

// Kept for the page's lifetime: Firefox collects a worker that shares memory
// with the page but is referenced by nothing (bug 1702191), and its thread
// with it.
const workers = [];

/// How a worker's start went: null once it is ready, or why not, and whether
/// it may yet be loading.
function started(worker, timeout) {
  return new Promise((resolve) => {
    const finish = (failure) => {
      clearTimeout(timer);
      worker.removeEventListener("message", answer);
      worker.removeEventListener("error", error);
      resolve(failure);
    };
    const answer = ({ data }) => {
      if (data?.type === READY) finish(null);
      else if (data?.type === FAILED) finish({ message: data.message, stalled: false });
    };
    // A script that fails to load gives a bare `error` event, with no message
    // in some browsers, and never answers.
    const error = (event) =>
      finish({ message: event.message || "its script failed to load", stalled: false });
    const timer = setTimeout(
      () => finish({ message: `it did not start within ${timeout / 1000} s`, stalled: true }),
      timeout,
    );
    worker.addEventListener("message", answer);
    worker.addEventListener("error", error);
  });
}

/// Starts up to `count` workers on `module` and `memory`, one after another,
/// each given `timeout` ms to load. Resolves to `[started, failure]`: how many
/// are ready, and why the next one is not, or null.
///
/// One at a time because WebKit fails module workers whose script loads
/// overlap when a service worker serves the page, as coi-serviceworker does
/// on hosts without the headers (WebKit bug 322883): the later ones get a
/// bare `error` and never run. A worker that fails or stalls ends the start-up there, and
/// the pool makes do with those before it.
export async function startWorkers(module, memory, mainJS, count, timeout) {
  let source;
  try {
    const signal = AbortSignal.timeout?.(timeout);
    source = URL.createObjectURL(await (await fetch(import.meta.url, { signal })).blob());
  } catch (error) {
    return [0, `the worker's script could not be fetched: ${error}`];
  }
  let failure = null;
  try {
    while (workers.length < count) {
      const worker = new Worker(source, { type: "module", name: `rsfractal ${workers.length + 1}` });
      try {
        // Throws on a page that is not cross-origin isolated, where the
        // memory cannot be shared.
        worker.postMessage({ type: INIT, module, memory, mainJS });
      } catch (error) {
        worker.terminate();
        throw error;
      }
      const start = await started(worker, timeout);
      if (start !== null) {
        failure = `worker ${workers.length + 1}: ${start.message}`;
        if (start.stalled) {
          // Ended now, it might be inside the module, holding the allocator's
          // lock, say, which would then stay held for good. Once it answers it
          // is idle and outside the pool.
          worker.addEventListener("message", () => worker.terminate());
        } else {
          worker.terminate();
        }
        break;
      }
      workers.push(worker);
    }
  } catch (error) {
    failure = String(error);
  } finally {
    URL.revokeObjectURL(source);
  }
  return [workers.length, failure];
}

/// Sets every ready worker taking its thread from the pool.
export function runWorkers() {
  for (const worker of workers) worker.postMessage({ type: RUN });
}
