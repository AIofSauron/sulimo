// A small persistent pool of std::threads for the v2 path (SPEED.md, the parallelism pass).
//
// What it is for: a frame's candidates are independent after the cap (<= 4 of them), so
// their corner extraction + PnP run on the pool and are merged back IN CANDIDATE ORDER, so
// the output is bit-identical to the single-threaded path; and the per-row pixel passes of
// the segmenter (the fused hysteresis head, red_dominance_f32, the strong-count tally) are
// split into row bands. The segmenter's per-component loop and strong restore run one
// component per task and merge in contour order (segment_v2.cpp run_components), and its
// strong-mask trace runs beside the mask's own findContours. Connected components, each
// contour pass itself and the persistence filter stay serial. No OpenMP: the module must not link libgomp, and the thread count has to be a
// per-core decision (the classical detector and the ESKF run on the same board).
//
// Determinism: a task never touches shared mutable state except the profiling counters,
// which are thread_local (gate_v2_core.hpp) and merged into the caller's arrays after every
// run() -- integer counts, so the sum is exact in any order; the CPU times are timing only.
#pragma once
#include <functional>
#include <memory>

namespace gv2 {

class WorkPool {
public:
    // `threads` = the number of threads that may run tasks INCLUDING the caller: 1 (or 0)
    // means no worker thread at all and run() executes inline on the caller -- the exact
    // single-threaded path; n >= 2 starts n - 1 persistent workers.
    explicit WorkPool(int threads);
    ~WorkPool();                              // joins the workers
    WorkPool(const WorkPool&) = delete;
    WorkPool& operator=(const WorkPool&) = delete;
    int threads() const;                      // as constructed, >= 1

    // Run task(0) .. task(n - 1) to completion; the caller participates. Tasks must be
    // independent of one another (distinct output slots). An exception thrown by a task is
    // rethrown on the caller once every task has finished (the first one caught).
    // The profiling counters (prof[] / pcount[], thread_local) the workers accumulated during
    // this call are added to the CALLER's thread-local arrays before it returns.
    void run(int n, const std::function<void(int)>& task);

    // (2026-11-21) run() with the caller busy elsewhere first: task(0) .. task(n - 1) start on the workers while the caller
    // runs lead(join). Inside lead the caller may call join(m) ONCE: m more tasks, task(n) .. task(n + m - 1), join the batch,
    // and the caller then takes tasks too and waits for every one; join returns with the batch finished (and its profiling
    // merged). If lead does not call join, the caller joins with m = 0 when lead returns. lead may run() the pool itself (a
    // nested batch, below). With one thread (or no worker) everything runs inline: tasks 0 .. n - 1, then lead, whose join
    // runs its m tasks in order. The same tasks run either way; as with run(), they must be independent of one another.
    //
    // (2026-11-21) run() and run_with() NEST: a task (or a lead) may call run() on the same pool; its sub-tasks go to the
    // idle threads and to threads waiting for their own batches (threads_v2.cpp).
    void run_with(int n, const std::function<void(int)>& task, const std::function<void(const std::function<void(int)>&)>& lead);

    // Split [0, rows) into at most threads() contiguous bands of >= min_rows rows each and
    // run fn(y0, y1) on every band (y1 exclusive), the caller participating; one band =
    // inline. For per-row-independent pixel passes, whose result is then identical to the
    // serial pass.
    void rows(int rows, int min_rows, const std::function<void(int, int)>& fn);

    // The default: min(4, max(1, std::thread::hardware_concurrency() - 2)), so that on the
    // Orin NX (8 cores) the v2 path takes 4 and the classical detector, the ESKF and the
    // camera keep theirs; on this laptop (32) also 4.
    static int auto_threads();
    // requested < 0 -> auto_threads(); 0 -> 1; else requested.
    static int resolve(int requested);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace gv2
