//! The pool the renders run on: one rayon thread per web worker, each worker
//! an instance of the app's module on the page's shared memory.
//!
//! This does what wasm-bindgen-rayon did, differently where the page needs it:
//! - It cannot hang. Each worker has a deadline and its errors are heard, so
//!   the start ends with a pool or a reason; wasm-bindgen-rayon waited for
//!   every worker's word, forever if one never loaded.
//! - Workers start one at a time (see src/pool.js), which Safari needs behind
//!   a service worker; if one fails, the pool runs on those before it.
//! - The page's thread never waits on the workers. A browser traps a wait
//!   there ("Atomics.wait cannot be called in this context"), so rayon's own
//!   locks spin on it instead (its `web_spin_lock` feature, which
//!   wasm-bindgen-rayon turned on and Cargo.toml now does). The rest is
//!   ordered so that nothing else can wait: the threads are queued for the
//!   workers before any worker asks for one, and the pool is one of its own,
//!   from [`ThreadPoolBuilder::build`], which, unlike `build_global`, does not
//!   wait for its threads to start.

use std::io;
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};

use js_sys::{Array, JsString, Promise};
use rayon::{ThreadBuilder, ThreadPool, ThreadPoolBuilder};
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::JsFuture;

/// How long one worker may take to load before the start gives up on it: a
/// module fetch and instantiation, a fraction of a second even on a phone.
pub const WORKER_TIMEOUT_MS: u32 = 10_000;

/// The most workers the page starts. Each holds a module instance, a stack in
/// the one-gigabyte heap and a JavaScript realm of its own, and they start
/// one after another; past this many, the start would take seconds for little
/// gain in a render that is already short.
const MAX_THREADS: usize = 64;

/// The pool size for `navigator.hardwareConcurrency`, which a browser may
/// leave out or report as it likes.
pub fn thread_count(hardware_concurrency: f64) -> usize {
    if hardware_concurrency.is_finite() && hardware_concurrency >= 1.0 {
        (hardware_concurrency as usize).min(MAX_THREADS)
    } else {
        4
    }
}

/// What came of the start: how many threads the pool has, of how many asked
/// for, and why the rest did not start.
#[derive(Clone, Debug, PartialEq)]
pub struct Started {
    pub threads: usize,
    pub asked: usize,
    pub failure: Option<String>,
}

impl Started {
    /// The start's outcome, or the error to show when no worker started.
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

    /// The outcome from the workers' answer: how many started, as JavaScript
    /// counted them, and why the next one did not.
    fn answered(asked: usize, started: Option<f64>, failure: Option<String>) -> Result<Self, String> {
        let threads = started.map_or(0, |n| n as usize).min(asked);
        Self::new(asked, threads, failure)
    }

    /// What to tell the visitor when the pool is short of threads.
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
    /// The URL of the app's JavaScript module, which each worker imports to
    /// load the module: `import.meta.url`, read there.
    #[wasm_bindgen(thread_local_v2, js_namespace = ["import", "meta"], js_name = url)]
    static MAIN_JS: JsString;
}

/// Where the workers take their rayon threads from.
static THREADS: OnceLock<Mutex<Receiver<ThreadBuilder>>> = OnceLock::new();
static POOL: OnceLock<ThreadPool> = OnceLock::new();

/// Starts the workers, which load from the call on; what it returns waits for
/// them, and builds the pool on those that started.
pub fn start(asked: usize) -> impl Future<Output = Result<Started, String>> {
    let loading = queue(asked).map(|sender| {
        let (module, memory) = (wasm_bindgen::module(), wasm_bindgen::memory());
        let main_js = MAIN_JS.with(Clone::clone);
        let workers = start_workers(module, memory, main_js, asked, WORKER_TIMEOUT_MS);
        (sender, JsFuture::from(workers))
    });
    async move {
        let (sender, workers) = loading?;
        let answer = workers
            .await
            .map_err(|e| format!("The render threads did not start: {}", describe(&e)))?;
        let answer = Array::from(&answer);
        let started = Started::answered(asked, answer.get(0).as_f64(), answer.get(1).as_string())?;
        build(started.threads, sender)?;
        run_workers();
        Ok(started)
    }
}

/// Sets up the queue that up to `asked` workers take their threads from, and
/// returns its end for the pool to put them in.
fn queue(asked: usize) -> Result<SyncSender<ThreadBuilder>, String> {
    let (sender, receiver) = sync_channel(asked);
    if THREADS.set(Mutex::new(receiver)).is_err() {
        return Err("The render threads were started twice.".into());
    }
    Ok(sender)
}

/// Builds the pool on `threads` threads, each put in `sender` for a worker to
/// take. The channel has room for a thread per worker, and no worker is
/// waiting on it yet, so sending neither waits nor has a waiting worker to
/// wake.
fn build(threads: usize, sender: SyncSender<ThreadBuilder>) -> Result<(), String> {
    let pool = ThreadPoolBuilder::new()
        .num_threads(threads)
        .spawn_handler(move |thread| {
            sender
                .send(thread)
                .map_err(|_| io::Error::other("the render threads stopped waiting"))
        })
        .build()
        .map_err(|e| format!("The render threads did not start: {e}"))?;
    POOL.set(pool)
        .map_err(|_| "The render pool was built twice.".to_string())?;
    // Only the page's thread spawns, and this is it: none is added meanwhile.
    for job in std::mem::take(&mut *waiting()) {
        spawn(job);
    }
    Ok(())
}

type Job = Box<dyn FnOnce() + Send>;

/// The jobs spawned before the pool was up.
static WAITING: Mutex<Vec<Job>> = Mutex::new(Vec::new());

fn waiting() -> MutexGuard<'static, Vec<Job>> {
    WAITING.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Runs `job` on the pool, once it is up.
pub fn spawn(job: Job) {
    match POOL.get() {
        Some(pool) => pool.spawn(job),
        None => waiting().push(job),
    }
}

/// A worker's life once the pool is built: it takes a thread and runs it for
/// good.
#[wasm_bindgen]
pub fn rsfractal_pool_thread() {
    let thread = THREADS.get().and_then(|threads| threads.lock().ok()?.recv().ok());
    if let Some(thread) = thread {
        thread.run();
    }
}

/// An exception's message.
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
        // Left out, or reported as nonsense.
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

    #[test]
    fn the_workers_answer_is_held_to_what_was_asked() {
        assert_eq!(Started::answered(8, Some(8.0), None), Started::new(8, 8, None));
        // A count past the ask, or none, or nonsense: the pool cannot have
        // more threads than were queued, and a start with none is an error.
        assert_eq!(Started::answered(8, Some(12.0), None).unwrap().threads, 8);
        let failure = Some("worker 4: its script failed to load".to_string());
        assert_eq!(
            Started::answered(8, Some(3.0), failure.clone()),
            Started::new(8, 3, failure.clone())
        );
        assert!(
            Started::answered(8, None, failure.clone())
                .unwrap_err()
                .contains("worker 4")
        );
        assert!(Started::answered(8, Some(f64::NAN), None).is_err());
        assert!(Started::answered(8, Some(-1.0), None).is_err());
    }

    /// The pool as the page runs it, with threads standing in for the workers.
    /// Everything that touches the pool's statics is in this one test, so that
    /// it holds under a harness that runs tests side by side in one process.
    #[test]
    fn workers_take_the_queued_threads_and_run_the_renders() {
        // Before the start there is no thread to take, and a job waits.
        rsfractal_pool_thread();
        let (early, ran) = std::sync::mpsc::channel();
        spawn(Box::new(move || early.send(rayon::current_num_threads()).unwrap()));
        assert!(ran.try_recv().is_err());

        let sender = queue(8).unwrap();
        assert!(queue(8).unwrap_err().contains("twice"));
        // Built before any worker runs, as on the page, whose thread may not
        // wait for them: building must not wait for its threads to start.
        build(3, sender).unwrap();
        let workers: Vec<_> = (0..3).map(|_| std::thread::spawn(rsfractal_pool_thread)).collect();
        // Each worker runs one of the pool's threads: a broadcast reaches all
        // three, and returns only once it has.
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
        // A worker past the pool's threads finds none left, and none coming:
        // it returns rather than wait for good.
        rsfractal_pool_thread();
        // The others run their threads for good.
        assert!(workers.iter().all(|worker| !worker.is_finished()));

        let (sender, _waiting) = sync_channel(3);
        assert!(build(3, sender).unwrap_err().contains("twice"));
    }

    #[test]
    fn a_pool_whose_threads_cannot_be_queued_is_an_error() {
        let (sender, receiver) = sync_channel(2);
        drop(receiver);
        let error = build(2, sender).unwrap_err();
        assert!(
            error.contains("did not start") && error.contains("stopped waiting"),
            "{error}"
        );
    }
}
