//! Jobs that run on another thread and are polled by the frame loop.

use std::sync::mpsc::{Receiver, TryRecvError, channel};

use rsfractal_mandelbrot::cancel::Cancel;

pub type Spawn = fn(Box<dyn FnOnce() + Send>);

pub fn thread(task: Box<dyn FnOnce() + Send>) {
    std::thread::spawn(task);
}

pub(crate) struct Work<T> {
    pub(crate) cancel: Cancel,
    answer: Receiver<T>,
}

impl<T: Send + 'static> Work<T> {
    /// `job` should return early once its flag is set.
    pub(crate) fn start(spawn: Spawn, job: impl FnOnce(&Cancel) -> T + Send + 'static) -> Self {
        let (sender, answer) = channel();
        let cancel = Cancel::new();
        let stop = cancel.clone();
        spawn(Box::new(move || {
            // The receiver may be gone.
            let _ = sender.send(job(&stop));
        }));
        Self { cancel, answer }
    }
}

/// The job still answers: [`finished`] returns it with its flag set.
pub(crate) fn stop<T>(slot: &Option<Work<T>>) {
    if let Some(work) = slot {
        work.cancel.cancel();
    }
}

/// `None` while the job runs. A panicked job empties the slot without an answer.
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
        let mut slot = Some(Work::start(thread, move |_| wait.recv().is_ok()));
        assert!(finished(&mut slot).is_none() && slot.is_some(), "still running");
        go.send(()).unwrap();
        let answer = loop {
            if let Some((_, answer)) = finished(&mut slot) {
                break answer;
            }
        };
        assert!(answer && slot.is_none());
        assert!(finished(&mut slot).is_none());

        let mut lost: Option<Work<()>> = Some(Work::start(drop, |_| ()));
        assert!(finished(&mut lost).is_none() && lost.is_none());
    }
}
