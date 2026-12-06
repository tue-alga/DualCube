//! Shared rayon thread pools for orx-parallel (`.with_pool(pool())`), so threads are started once.
//!
//! The main pool has `ORX_NUM_THREADS` threads (default: all logical processors). [`on_side_pool`] runs latency-
//! sensitive work (e.g., the GUI view) on a half-size side pool; [`with_cpu_share`] limits work to a fraction.

use std::cell::Cell;
use std::sync::{LazyLock, OnceLock};

fn threads() -> usize {
    std::env::var("ORX_NUM_THREADS").ok().and_then(|n| n.parse::<usize>().ok()).filter(|&n| n > 0).unwrap_or_else(|| std::thread::available_parallelism().map_or(1, usize::from))
}

// A pool whose threads are named "parallel{kind} {i}" and run `start` first.
fn new_pool(threads: usize, kind: &'static str, start: impl Fn() + Send + Sync + 'static) -> rayon_core::ThreadPool {
    rayon_core::ThreadPoolBuilder::new().num_threads(threads).thread_name(move |i| format!("parallel{kind} {i}")).start_handler(move |_| start()).build().expect("a thread pool")
}

static POOL: LazyLock<rayon_core::ThreadPool> = LazyLock::new(|| new_pool(threads(), "", || {}));

static SIDE_POOL: OnceLock<rayon_core::ThreadPool> = OnceLock::new();

// Smaller pools for `with_cpu_share`, indexed by thread count; `SHARE` is the current thread's (0: none).
const MAX_SHARED_THREADS: usize = 256;
static SHARE_POOLS: [OnceLock<rayon_core::ThreadPool>; MAX_SHARED_THREADS + 1] = [const { OnceLock::new() }; MAX_SHARED_THREADS + 1];
thread_local! {
    static SHARE: Cell<usize> = const { Cell::new(0) };
}

/// The pool for parallel work on this thread: its CPU-share pool, the side pool, or the main pool.
#[must_use]
pub fn pool() -> &'static rayon_core::ThreadPool {
    let share = SHARE.with(Cell::get);
    if share > 0
        && let Some(pool) = SHARE_POOLS[share].get()
    {
        return pool;
    }
    match SIDE_POOL.get() {
        Some(side) if side.current_thread_index().is_some() => side,
        _ => &POOL,
    }
}

/// Runs `work` on the side pool. On first use the pool is started and `start` runs on each thread (e.g., priority).
pub fn on_side_pool<R: Send>(start: fn(), work: impl FnOnce() -> R + Send) -> R {
    SIDE_POOL.get_or_init(|| new_pool(threads().div_ceil(2), " (side)", start)).install(work)
}

/// Runs `work` with its parallel computations on a share (0 to 1, at least one thread) of the pool's threads,
/// e.g., to keep the computer usable during a benchmark. A share of 1 uses the main pool.
pub fn with_cpu_share<R>(share: f64, work: impl FnOnce() -> R) -> R {
    let all = threads();
    let n = ((all as f64 * share).round() as usize).clamp(1, all.min(MAX_SHARED_THREADS));
    if share >= 1. || n >= all {
        return work();
    }
    SHARE_POOLS[n].get_or_init(|| new_pool(n, " (share)", move || SHARE.with(|s| s.set(n))));
    let before = SHARE.with(|s| s.replace(n));
    let result = work();
    SHARE.with(|s| s.set(before));
    result
}

/// Drops the value on the pool, so the caller does not wait for freeing large structures.
pub fn drop_later<T: Send + 'static>(value: T) {
    pool().spawn(move || drop(value));
}
