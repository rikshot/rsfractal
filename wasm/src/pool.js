// The render threads for src/pool.rs. This file runs on the page and in the
// workers, which are spawned from a blob of it to inherit the page's
// cross-origin isolation.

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
    // RUN comes once the pool has queued a thread for this worker.
    self.addEventListener("message", ({ data }) => {
      if (data?.type === RUN) app.rsfractal_pool_thread();
    });
    postMessage({ type: READY });
  });
}

// Firefox garbage-collects a running worker that shares memory if nothing
// references it (bug 1702191).
const workers = [];

/// Resolves to null once the worker is ready, else to why not. A `stalled`
/// worker may still be loading.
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
    // Some browsers give no message when the script fails to load.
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

/// Resolves to `[started, failure]`: how many workers are ready, and why the
/// first of the others is not, or null.
export async function startWorkers(module, memory, mainJS, count, timeout) {
  const signal = AbortSignal.timeout?.(timeout);
  const source = URL.createObjectURL(await (await fetch(import.meta.url, { signal })).blob());
  const start = async (_, index) => {
    const name = `rsfractal ${index + 1}`;
    const worker = new Worker(source, { type: "module", name });
    worker.postMessage({ type: INIT, module, memory, mainJS });
    const failure = await started(worker, timeout);
    if (failure === null) {
      workers.push(worker);
      return null;
    }
    if (failure.stalled) {
      // Terminated now, it might leave the allocator locked for good. Once
      // it answers, it is idle.
      worker.addEventListener("message", () => worker.terminate());
    } else {
      worker.terminate();
    }
    return `worker ${index + 1}: ${failure.message}`;
  };
  const failures = await Promise.all(Array.from({ length: count }, start));
  URL.revokeObjectURL(source);
  return [workers.length, failures.find((failure) => failure !== null) ?? null];
}

export function runWorkers() {
  for (const worker of workers) worker.postMessage({ type: RUN });
}
