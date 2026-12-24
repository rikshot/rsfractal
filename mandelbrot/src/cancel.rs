//! Stops long work from another thread. The flag is polled only at coarse points,
//! never in the per-pixel loops.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// High-precision orbit steps between checks.
pub(crate) const CANCEL_STEPS: usize = 1 << 12;

/// Clones share the flag.
#[derive(Clone, Debug, Default)]
pub struct Cancel(Arc<AtomicBool>);

impl Cancel {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cancel(&self) {
        self.0.store(true, Ordering::Relaxed);
    }

    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cancelled;

#[inline]
pub(crate) fn check(cancel: Option<&Cancel>) -> Result<(), Cancelled> {
    match cancel {
        Some(cancel) if cancel.is_cancelled() => Err(Cancelled),
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cancel_is_seen_by_every_clone_and_stays() {
        let cancel = Cancel::new();
        let work = cancel.clone();
        assert_eq!(check(Some(&work)), Ok(()));
        assert_eq!(check(None), Ok(()));
        cancel.cancel();
        assert!(work.is_cancelled());
        assert_eq!(check(Some(&work)), Err(Cancelled));
        cancel.cancel();
        assert!(work.is_cancelled());
    }
}
