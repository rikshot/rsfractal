//! The render pool: one rayon thread per web worker.
//!
//! The page's thread must never block: browsers trap `Atomics.wait` there. So rayon's locks spin (`web_spin_lock`), the
//! threads are queued before any worker asks for one, and `build_global` is avoided, as it waits for them to start.

use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::sync::{Mutex, OnceLock};

use js_sys::{Array, JsString, Promise};
use rayon::{ThreadBuilder, ThreadPool, ThreadPoolBuilder};
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::JsFuture;

const WORKER_TIMEOUT_MS: u32 = 10_000;

/// Each worker takes a stack from the 1 GB heap.
const MAX_THREADS: usize = 64;

/// Browsers may leave out `navigator.hardwareConcurrency` or misreport it.
pub fn thread_count(hardware_concurrency: f64) -> usize {
    if hardware_concurrency.is_finite() && hardware_concurrency >= 1.0 {
        (hardware_concurrency as usize).min(MAX_THREADS)
    } else {
        4
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Started {
    pub threads: usize,
    pub asked: usize,
    pub failure: Option<String>,
}

impl Started {
    pub fn new(asked: usize, threads: usize, failure: Option<String>) -> Result<Self, String> {
        if threads == 0 {
            let why = failure.unwrap_or_else(|| "no reason was given".into());
            return Err(format!(
                "The render threads did not start: {why}. Reload the page to try again."
            ));
        }
        Ok(Self {
            threads,
            asked,
            failure,
        })
    }

    pub fn shortfall(&self) -> Option<String> {
        let why = self.failure.as_deref().unwrap_or("no reason was given");
        (self.threads < self.asked).then(|| format!("Running on {} of {} threads: {why}.", self.threads, self.asked))
    }
}

#[wasm_bindgen(module = "/src/pool.js")]
extern "C" {
    #[wasm_bindgen(js_name = startWorkers)]
    fn start_workers(module: JsValue, memory: JsValue, main_js: JsString, count: usize, timeout: u32) -> Promise;

    #[wasm_bindgen(js_name = runWorkers)]
    fn run_workers();
}

#[wasm_bindgen]
extern "C" {
    /// `import.meta.url`: the app's JavaScript module, which each worker imports.
    #[wasm_bindgen(thread_local_v2, js_namespace = ["import", "meta"], js_name = url)]
    static MAIN_JS: JsString;
}

static THREADS: OnceLock<Mutex<Receiver<ThreadBuilder>>> = OnceLock::new();
static POOL: OnceLock<ThreadPool> = OnceLock::new();

/// The workers start loading at the call, before the future is polled.
pub fn start(asked: usize) -> impl Future<Output = Result<Started, String>> {
    let sender = queue(asked);
    let (module, memory) = (wasm_bindgen::module(), wasm_bindgen::memory());
    let main_js = MAIN_JS.with(Clone::clone);
    let workers = start_workers(module, memory, main_js, asked, WORKER_TIMEOUT_MS);
    async move {
        let answer = JsFuture::from(workers)
            .await
            .map_err(|e| format!("The render threads did not start: {}", describe(&e)))?;
        let answer = Array::from(&answer);
        let threads = answer.get(0).as_f64().unwrap_or_default() as usize;
        let started = Started::new(asked, threads, answer.get(1).as_string())?;
        build(started.threads, sender)?;
        run_workers();
        Ok(started)
    }
}

fn queue(asked: usize) -> SyncSender<ThreadBuilder> {
    let (sender, receiver) = sync_channel(asked);
    THREADS
        .set(Mutex::new(receiver))
        .expect("the render threads are started once");
    sender
}

/// `sender` must have room for every thread, or this blocks.
fn build(threads: usize, sender: SyncSender<ThreadBuilder>) -> Result<(), String> {
    let pool = ThreadPoolBuilder::new()
        .num_threads(threads)
        .spawn_handler(move |thread| {
            sender.send(thread).expect("the receiver is static");
            Ok(())
        })
        .build()
        .map_err(|e| format!("The render threads did not start: {e}"))?;
    POOL.set(pool).expect("the render pool is built once");
    // Only this thread calls `spawn`, so no job is added meanwhile.
    for job in std::mem::take(&mut *WAITING.lock().unwrap()) {
        spawn(job);
    }
    Ok(())
}

type Job = Box<dyn FnOnce() + Send>;

/// Jobs spawned before the pool was built.
static WAITING: Mutex<Vec<Job>> = Mutex::new(Vec::new());

pub fn spawn(job: Job) {
    match POOL.get() {
        Some(pool) => pool.spawn(job),
        None => WAITING.lock().unwrap().push(job),
    }
}

/// Each worker calls this once the pool is built (see src/pool.js).
#[wasm_bindgen]
pub fn rsfractal_pool_thread() {
    let thread = THREADS.get().and_then(|threads| threads.lock().ok()?.recv().ok());
    if let Some(thread) = thread {
        thread.run();
    }
}

pub fn describe(error: &JsValue) -> String {
    error
        .dyn_ref::<js_sys::Error>()
        .map(|e| String::from(e.message()))
        .or_else(|| error.as_string())
        .unwrap_or_else(|| format!("{error:?}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pool_has_a_thread_per_core_within_reason() {
        assert_eq!(thread_count(10.0), 10);
        assert_eq!(thread_count(1.0), 1);
        assert_eq!(thread_count(1e6), MAX_THREADS);
        for nonsense in [0.0, -3.0, f64::NAN, f64::INFINITY] {
            assert_eq!(thread_count(nonsense), 4, "{nonsense}");
        }
    }

    #[test]
    fn a_start_with_no_threads_is_an_error_that_says_why() {
        let error = Started::new(8, 0, Some("worker 1: it did not start within 10 s".into())).unwrap_err();
        assert!(error.contains("worker 1: it did not start within 10 s"), "{error}");
        assert!(Started::new(8, 0, None).unwrap_err().contains("no reason"));

        let full = Started::new(8, 8, None).unwrap();
        assert_eq!(full.shortfall(), None);
        let short = Started::new(8, 5, Some("worker 6: its script failed to load".into())).unwrap();
        assert_eq!(
            short.shortfall().as_deref(),
            Some("Running on 5 of 8 threads: worker 6: its script failed to load.")
        );
    }

    /// The only test that touches the pool's statics, because tests may share a process.
    #[test]
    fn workers_take_the_queued_threads_and_run_the_renders() {
        rsfractal_pool_thread();
        let (early, ran) = std::sync::mpsc::channel();
        spawn(Box::new(move || early.send(rayon::current_num_threads()).unwrap()));
        assert!(ran.try_recv().is_err());

        let sender = queue(8);
        // Must not wait for the threads to start: no worker runs yet.
        build(3, sender).unwrap();
        let workers: Vec<_> = (0..3).map(|_| std::thread::spawn(rsfractal_pool_thread)).collect();
        let mut reached = POOL.get().unwrap().broadcast(|thread| thread.index());
        reached.sort();
        assert_eq!(reached, [0, 1, 2]);
        assert_eq!(ran.recv(), Ok(3));

        let (done, finished) = std::sync::mpsc::channel();
        for job in 0..6 {
            let done = done.clone();
            spawn(Box::new(move || {
                let thread = rayon::current_thread_index();
                done.send((job, thread, rayon::current_num_threads())).unwrap();
            }));
        }
        let mut jobs: Vec<_> = (0..6).map(|_| finished.recv().unwrap()).collect();
        jobs.sort();
        for (job, (ran, thread, threads)) in jobs.into_iter().enumerate() {
            assert_eq!((ran, threads), (job, 3));
            assert!(thread.is_some_and(|thread| thread < 3), "{thread:?}");
        }
        // One worker too many returns instead of waiting.
        rsfractal_pool_thread();
        assert!(workers.iter().all(|worker| !worker.is_finished()));
    }
}
