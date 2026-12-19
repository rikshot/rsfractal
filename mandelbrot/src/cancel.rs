//! Stopping long work part way, from another thread, once its answer is no
//! longer wanted: a reference search left behind by a reset, a render of a
//! view that has since changed.
//!
//! The work polls a shared flag at coarse points only — between batches of a
//! search's candidates, every `CANCEL_STEPS` steps of an orbit, before each
//! run of pixels or tile of a render — and never inside the per-pixel loops,
//! so work that nothing cancels costs what it did and draws what it did, to
//! the bit.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// High-precision orbit steps between two looks at the flag: under a
/// millisecond at a depth of 1e-300, where a step is the dearest, and one
/// load among thousands of multi-limb multiplies.
pub(crate) const CANCEL_STEPS: usize = 1 << 12;

/// A flag that asks work to stop. Clones share it: one stays with whoever
/// may want the work stopped, one goes with the work.
#[derive(Clone, Debug, Default)]
pub struct Cancel(Arc<AtomicBool>);

impl Cancel {
    pub fn new() -> Self {
        Self::default()
    }

    /// Asks the work to stop at its next look. Once set, the flag stays set.
    pub fn cancel(&self) {
        self.0.store(true, Ordering::Relaxed);
    }

    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }
}

/// Work that stopped because it was cancelled, with no answer to give.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cancelled;

/// `Err` once `cancel` is set; never without one.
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
