//! Lock-free scoped parallel range execution using Rust `std::thread::scope`.
//!
//! Zero external dependencies, exact worker-count control (honoring
//! `EMFB_CPU_THREADS`), and dynamic atomic chunk claiming so uneven workloads
//! (like near-triangle Wilton extraction or coaxial PWS pairs) load-balance
//! cleanly across cores.

use std::sync::atomic::{AtomicUsize, Ordering};

/// Wrapper for sharing a raw `*mut f64` across threads writing disjoint slices
/// (or slices synchronized by per-row locks).
#[derive(Clone, Copy)]
pub struct SyncMutPtr(pub *mut f64);
unsafe impl Sync for SyncMutPtr {}
unsafe impl Send for SyncMutPtr {}

impl SyncMutPtr {
    #[inline(always)]
    pub fn as_ptr(&self) -> *mut f64 {
        self.0
    }
}

/// Execute `f(chunk_start, chunk_end)` across `[0, total)` in blocks of
/// `chunk_size` using up to `n_threads` OS threads.
pub fn parallel_for_chunks<F>(total: usize, chunk_size: usize, n_threads: usize, f: F)
where
    F: Fn(usize, usize) + Sync,
{
    if total == 0 {
        return;
    }
    let step = chunk_size.max(1);
    let workers = n_threads.max(1).min((total + step - 1) / step);
    if workers <= 1 {
        f(0, total);
        return;
    }

    let next = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| loop {
                let start = next.fetch_add(step, Ordering::Relaxed);
                if start >= total {
                    break;
                }
                let end = (start + step).min(total);
                f(start, end);
            });
        }
    });
}
