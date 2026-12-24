//! Non-blocking access to values cached between frames.

use std::sync::{Mutex, MutexGuard, TryLockError};

/// `None` if another thread holds the lock: the web page's main thread isn't allowed
/// to block, so callers then compute the value themselves. Don't hold the guard
/// while computing.
pub(crate) fn unless_taken<T>(kept: &Mutex<T>) -> Option<MutexGuard<'_, T>> {
    match kept.try_lock() {
        Ok(kept) => Some(kept),
        // Only complete values are stored, so a poisoned one is still good.
        Err(TryLockError::Poisoned(kept)) => Some(kept.into_inner()),
        Err(TryLockError::WouldBlock) => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_taken_value_is_not_waited_for() {
        let kept = Mutex::new(1);
        let held = unless_taken(&kept).unwrap();
        assert!(unless_taken(&kept).is_none());
        drop(held);
        assert_eq!(unless_taken(&kept).as_deref(), Some(&1));
        std::thread::scope(|scope| {
            let panicked = scope.spawn(|| {
                let _held = kept.lock().unwrap();
                panic!("on purpose");
            });
            assert!(panicked.join().is_err());
        });
        assert_eq!(unless_taken(&kept).as_deref(), Some(&1));
    }
}
