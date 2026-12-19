//! What would hold up a frame, worked out on another thread meanwhile.

use std::sync::mpsc::{Receiver, TryRecvError, channel};

use rsfractal_mandelbrot::cancel::Cancel;

/// Runs a task on another thread: one of its own, or a pool's.
pub type Spawn = fn(Box<dyn FnOnce() + Send>);

/// A thread for each task: what a window spawns with.
pub fn thread(task: Box<dyn FnOnce() + Send>) {
    std::thread::spawn(task);
}

/// A job under way, and where its answer is to come.
pub(crate) struct Work<T> {
    /// Stops it, and marks what it answers as given up.
    pub(crate) cancel: Cancel,
    answer: Receiver<T>,
}

impl<T: Send + 'static> Work<T> {
    /// Starts `job`, which `cancel` stops.
    pub(crate) fn start(spawn: Spawn, cancel: Cancel, job: impl FnOnce() -> T + Send + 'static) -> Self {
        let (sender, answer) = channel();
        spawn(Box::new(move || {
            // With no one left to hear it, the answer is dropped.
            let _ = sender.send(job());
        }));
        Self { cancel, answer }
    }
}

/// The answer of the work in `slot`, which is then empty; nothing while it
/// runs. Work that was lost, its thread having panicked, has none.
pub(crate) fn finished<T>(slot: &mut Option<Work<T>>) -> Option<(Cancel, T)> {
    let answer = match slot.as_ref()?.answer.try_recv() {
        Err(TryRecvError::Empty) => return None,
        answer => answer.ok(),
    };
    Some((slot.take()?.cancel, answer?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn work_answers_once_and_lost_work_leaves_its_slot_empty() {
        let (go, wait) = channel::<()>();
        let mut slot = Some(Work::start(thread, Cancel::new(), move || wait.recv().is_ok()));
        assert!(finished(&mut slot).is_none() && slot.is_some(), "still running");
        go.send(()).unwrap();
        let answer = loop {
            if let Some((_, answer)) = finished(&mut slot) {
                break answer;
            }
        };
        assert!(answer && slot.is_none());
        assert!(finished(&mut slot).is_none());

        let mut lost: Option<Work<()>> = Some(Work::start(drop, Cancel::new(), || ()));
        assert!(finished(&mut lost).is_none() && lost.is_none());
    }
}
