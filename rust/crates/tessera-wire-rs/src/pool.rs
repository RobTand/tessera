//! The engines' own Rayon pool, never Rayon's global one.
//!
//! Its size is `RAYON_NUM_THREADS` when that parses to a positive count, else the CPUs the
//! process may run on (`available_parallelism`: the affinity mask and any cgroup quota), and
//! never more than those CPUs. It belongs to the process that built it: a forked child, whose
//! copy has no threads, builds its own. When no pool can be built, or another thread holds the
//! slot, the work runs sequentially on the calling thread, so nothing waits on a lock or on a
//! worker that may not exist.
#![forbid(unsafe_code)]

use rayon::prelude::*;
use std::sync::{Arc, Mutex, TryLockError};

/// The pool and the process ID that built it; `None` inside means "run sequentially".
type Slot = Option<(u32, Option<Arc<rayon::ThreadPool>>)>;
static POOL: Mutex<Slot> = Mutex::new(None);

/// Worker threads for `requested` (`RAYON_NUM_THREADS`) on `cpus` usable CPUs: the request
/// when it parses to a positive count, else `cpus`, and never more than `cpus` (at least 1).
pub fn threads(requested: Option<&str>, cpus: usize) -> usize {
    let cpus = cpus.max(1);
    requested
        .and_then(|value| value.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
        .map_or(cpus, |n| n.min(cpus))
}

/// The pool `pid` may use, given the slot's current owner. A pool built by another process
/// (a fork's parent) has no threads here: it is forgotten, never dropped (a drop would
/// signal them), and a new pool is built.
fn pool_for(slot: &mut Slot, pid: u32) -> Option<Arc<rayon::ThreadPool>> {
    if let Some((owner, pool)) = slot.as_ref() {
        if *owner == pid {
            return pool.clone();
        }
    }
    if let Some(stale) = slot.take() {
        std::mem::forget(stale);
    }
    let cpus = std::thread::available_parallelism().map_or(1, |n| n.get());
    let n = threads(std::env::var("RAYON_NUM_THREADS").ok().as_deref(), cpus);
    let built = (n > 1)
        .then(|| rayon::ThreadPoolBuilder::new().num_threads(n).build().ok())
        .flatten()
        .map(Arc::new);
    *slot = Some((pid, built.clone()));
    built
}

/// This process's pool, or `None` to run sequentially.
fn pool() -> Option<Arc<rayon::ThreadPool>> {
    let mut slot = match POOL.try_lock() {
        Ok(slot) => slot,
        Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
        Err(TryLockError::WouldBlock) => return None,
    };
    pool_for(&mut slot, std::process::id())
}

/// `f(index, chunk)` over `data` in chunks of `chunk` (at least 1) elements.
pub fn for_each_chunk<T: Send>(
    data: &mut [T],
    chunk: usize,
    f: impl Fn(usize, &mut [T]) + Sync + Send,
) {
    let chunk = chunk.max(1);
    match pool() {
        Some(pool) => pool.install(|| {
            data.par_chunks_mut(chunk)
                .enumerate()
                .for_each(|(i, c)| f(i, c))
        }),
        None => data
            .chunks_mut(chunk)
            .enumerate()
            .for_each(|(i, c)| f(i, c)),
    }
}

/// `f(0), ..., f(n - 1)`, in order.
pub fn map<R: Send>(n: usize, f: impl Fn(usize) -> R + Sync + Send) -> Vec<R> {
    match pool() {
        Some(pool) => pool.install(|| (0..n).into_par_iter().map(&f).collect()),
        None => (0..n).map(f).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn threads_are_bounded_by_the_usable_cpus() {
        assert_eq!(threads(None, 20), 20);
        assert_eq!(threads(Some("1"), 20), 1);
        assert_eq!(threads(Some(" 8 "), 20), 8);
        assert_eq!(threads(Some("65535"), 20), 20);
        assert_eq!(threads(Some("0"), 20), 20);
        assert_eq!(threads(Some("-3"), 20), 20);
        assert_eq!(threads(Some("lots"), 20), 20);
        assert_eq!(threads(None, 0), 1);
    }

    #[test]
    fn a_pool_built_by_another_process_is_replaced() {
        let mut slot: Slot = Some((u32::MAX, None));
        let pid = std::process::id();
        let _ = pool_for(&mut slot, pid);
        assert!(slot.as_ref().is_some_and(|(owner, _)| *owner == pid));
    }

    #[test]
    fn sequential_and_pooled_runs_agree() {
        let mut data: Vec<u32> = (0..1000).collect();
        for_each_chunk(&mut data, 7, |i, c| {
            c.iter_mut().for_each(|v| *v += i as u32)
        });
        let want: Vec<u32> = (0..1000u32).map(|v| v + v / 7).collect();
        assert_eq!(data, want);
        assert_eq!(map(5, |i| i * i), vec![0, 1, 4, 9, 16]);
        let mut slot: Slot = Some((std::process::id(), None));
        assert!(pool_for(&mut slot, std::process::id()).is_none());
    }
}
