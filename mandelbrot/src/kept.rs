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

/// The last `N` values made, with their keys.
#[derive(Debug)]
pub(crate) struct Last<K, V, const N: usize = 1>(Mutex<Vec<(K, V)>>);

impl<K, V, const N: usize> Last<K, V, N> {
    pub(crate) const fn new() -> Self {
        Self(Mutex::new(Vec::new()))
    }
}

impl<K, V, const N: usize> Default for Last<K, V, N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: PartialEq, V: Clone, const N: usize> Last<K, V, N> {
    pub(crate) fn kept(&self, key: &K) -> Option<V> {
        let last = unless_taken(&self.0)?;
        last.iter().find(|(of, _)| of == key).map(|(_, value)| value.clone())
    }

    pub(crate) fn values(&self) -> Vec<V> {
        unless_taken(&self.0).map_or_else(Vec::new, |last| last.iter().map(|(_, value)| value.clone()).collect())
    }

    pub(crate) fn get_or_make(&self, key: K, make: impl FnOnce() -> V) -> V {
        self.kept(&key).unwrap_or_else(|| {
            let made = make();
            if let Some(mut last) = unless_taken(&self.0) {
                push(&mut last, (key, made.clone()), N);
            }
            made
        })
    }
}

/// Drops the oldest item if there are already `most`.
pub(crate) fn push<T>(kept: &mut Vec<T>, item: T, most: usize) {
    if kept.len() >= most {
        kept.remove(0);
    }
    kept.push(item);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_last_values_are_made_once() {
        let last = Last::<_, _, 2>::new();
        let made = std::cell::Cell::new(0);
        let get = |key: i32| {
            last.get_or_make(key, || {
                made.set(made.get() + 1);
                10 * key
            })
        };
        assert_eq!([1, 2, 1, 2].map(get), [10, 20, 10, 20]);
        assert_eq!((made.get(), last.values()), (2, vec![10, 20]));
        get(3);
        assert_eq!(
            (last.kept(&1), last.kept(&2), last.kept(&3)),
            (None, Some(20), Some(30))
        );
        let _held = last.0.lock().unwrap();
        assert_eq!((last.kept(&3), get(3), made.get()), (None, 30, 4));
    }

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
