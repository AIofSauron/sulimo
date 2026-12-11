// threads_v2.hpp: a persistent pool of std::threads with a caller-participating run(),
// and the merge of the thread_local profiling counters back into the caller.
//
// Why so small: a frame has <= 4 candidates after the cap and <= 4 row bands, the tasks are
// milliseconds long, and the pool exists to keep the wall time of one frame near the
// longest candidate rather than the sum. A condition variable per run() (not a lock-free
// queue) is plenty at this rate; the workers park between frames.
#include "threads_v2.hpp"

#include <algorithm>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

#include "gate_v2_core.hpp"

namespace gv2 {

// (2026-11-21) BATCHES NEST. Every run() is a batch of its own on a stack of open batches; a worker takes the next task of the
// newest batch that has one, and a thread waiting for its batch's last tasks helps the batches opened after it -- so a task may itself
// call run() (the corner refiner's corners, inside the candidate that is the frame's longest) and its sub-tasks go to
// whichever threads are idle. A thread only ever waits for tasks already running on other threads, and those never wait
// for it, so nothing deadlocks. Each batch merges its tasks' profiling into its own caller, so a nested batch's work
// reaches the outer caller through the task that ran it.
struct WorkPool::Impl {
    struct Batch {
        int n = 0;                          // tasks (run_with's join may add)
        int next = 0;                       // next task index to claim
        int busy = 0;                       // claimed and not yet finished
        const std::function<void(int)>* task = nullptr;
        std::exception_ptr first_error;
        double acc_prof[PV_N];              // every task's profiling delta (the caller's own too)
        double acc_pcount[PC_N];
        Batch() {
            for (int k = 0; k < PV_N; k++) acc_prof[k] = 0.0;
            for (int k = 0; k < PC_N; k++) acc_pcount[k] = 0.0;
        }
        bool has_work() const { return next < n; }
        bool finished() const { return next >= n && busy == 0; }
    };
    int n_threads = 1;                      // including the caller
    std::vector<std::thread> workers;
    std::mutex m;
    std::condition_variable cv_work, cv_done;
    bool quit = false;
    std::vector<Batch*> open;               // the open batches, oldest first

    Batch* newest_with_work() {
        for (size_t i = open.size(); i-- > 0;)
            if (open[i]->has_work()) return open[i];
        return nullptr;
    }
    // the newest batch with work that was opened AFTER `b` (a thread waiting for `b` helps only those: they are what b's
    // own tasks may be waiting on; an older batch's task -- a whole other candidate -- would hold this thread, and so b's
    // caller, long after b itself is done; the workers take those)
    Batch* newest_with_work_after(const Batch* b) {
        for (size_t i = open.size(); i-- > 0;) {
            if (open[i] == b) return nullptr;
            if (open[i]->has_work()) return open[i];
        }
        return nullptr;
    }

    // Claim the next task of b and run it with `lk` released; its profiling delta into b (and, `self_p` / `self_c`
    // non-null: b's caller running its own task, into those too).
    void run_one(std::unique_lock<std::mutex>& lk, Batch& b, double* self_p, double* self_c) {
        const int i = b.next++;
        b.busy++;
        lk.unlock();
        double p0[PV_N], c0[PC_N];
        const bool on = prof_on.load(std::memory_order_relaxed);
        if (on) {
            for (int k = 0; k < PV_N; k++) p0[k] = prof[k];
            for (int k = 0; k < PC_N; k++) c0[k] = pcount[k];
        }
        std::exception_ptr err;
        try {
            (*b.task)(i);
        } catch (...) {
            err = std::current_exception();
        }
        lk.lock();
        if (on) {
            for (int k = 0; k < PV_N; k++) {
                const double d = prof[k] - p0[k];
                b.acc_prof[k] += d;
                if (self_p) self_p[k] += d;
            }
            for (int k = 0; k < PC_N; k++) {
                const double d = pcount[k] - c0[k];
                b.acc_pcount[k] += d;
                if (self_c) self_c[k] += d;
            }
        }
        if (err && !b.first_error) b.first_error = err;
        b.busy--;
        if (b.finished()) cv_done.notify_all();
    }

    void worker_main() {
        std::unique_lock<std::mutex> lk(m);
        for (;;) {
            Batch* b = nullptr;
            cv_work.wait(lk, [&] { return quit || (b = newest_with_work()) != nullptr; });
            if (quit) return;
            run_one(lk, *b, nullptr, nullptr);
        }
    }

    // b's caller (lk held): its own tasks while there are any, then, until its last running one is done, any other open
    // batch's (the newest first: the sub-batches of the tasks it waits for); then b closed, the workers' profiling added to
    // the caller's (b's acc minus what the caller ran itself, already in its arrays), and the first error returned.
    std::exception_ptr finish(std::unique_lock<std::mutex>& lk, Batch& b) {
        double sp[PV_N], sc[PC_N];
        for (int k = 0; k < PV_N; k++) sp[k] = 0.0;
        for (int k = 0; k < PC_N; k++) sc[k] = 0.0;
        for (;;) {
            if (b.has_work()) {
                run_one(lk, b, sp, sc);
                continue;
            }
            if (b.finished()) break;
            Batch* o = newest_with_work_after(&b);
            if (o != nullptr) {
                run_one(lk, *o, nullptr, nullptr);   // another batch's task: its delta stays this thread's own work
                continue;
            }
            cv_done.wait(lk, [&] { return b.finished() || newest_with_work_after(&b) != nullptr; });
        }
        open.erase(std::find(open.begin(), open.end(), &b));
        if (prof_on.load(std::memory_order_relaxed)) {
            for (int k = 0; k < PV_N; k++) prof[k] += b.acc_prof[k] - sp[k];
            for (int k = 0; k < PC_N; k++) pcount[k] += b.acc_pcount[k] - sc[k];
        }
        std::exception_ptr err = b.first_error;
        b.first_error = nullptr;
        return err;
    }
};

WorkPool::WorkPool(int threads) : impl_(new Impl) {
    impl_->n_threads = std::max(1, threads);
    for (int i = 1; i < impl_->n_threads; i++)
        impl_->workers.emplace_back([this] { impl_->worker_main(); });
}

WorkPool::~WorkPool() {
    {
        std::lock_guard<std::mutex> lk(impl_->m);
        impl_->quit = true;
    }
    impl_->cv_work.notify_all();
    for (std::thread& t : impl_->workers) t.join();
}

int WorkPool::threads() const { return impl_->n_threads; }

void WorkPool::run(int n, const std::function<void(int)>& task) {
    if (n <= 0) return;
    if (impl_->n_threads == 1 || n == 1) {          // the exact serial path: inline, in order
        for (int i = 0; i < n; i++) task(i);
        return;
    }
    Impl& I = *impl_;
    Impl::Batch b;
    b.n = n;
    b.task = &task;
    std::unique_lock<std::mutex> lk(I.m);
    I.open.push_back(&b);
    I.cv_work.notify_all();
    I.cv_done.notify_all();   // a thread waiting in finish() helps a new batch too
    const std::exception_ptr err = I.finish(lk, b);
    lk.unlock();
    if (err) std::rethrow_exception(err);
}

void WorkPool::run_with(int n, const std::function<void(int)>& task,
                        const std::function<void(const std::function<void(int)>&)>& lead) {
    if (n < 0) n = 0;
    Impl& I = *impl_;
    if (I.n_threads == 1) {                         // inline: the tasks, then lead (its join runs its own in order)
        for (int i = 0; i < n; i++) task(i);
        bool joined = false;
        lead([&](int m) {
            if (joined) return;
            joined = true;
            for (int i = n; i < n + m; i++) task(i);
        });
        return;
    }
    Impl::Batch b;
    b.n = n;
    b.task = &task;
    {
        std::lock_guard<std::mutex> lk(I.m);
        I.open.push_back(&b);
    }
    I.cv_work.notify_all();
    I.cv_done.notify_all();   // a thread waiting in finish() helps a new batch too
    bool joined = false;
    std::exception_ptr err;
    // m more tasks, then this thread finishes the batch with the workers
    const auto join = [&](int m) {
        if (joined) return;
        joined = true;
        std::unique_lock<std::mutex> lk(I.m);
        if (m > 0) {
            b.n += m;
            I.cv_work.notify_all();
            I.cv_done.notify_all();   // a thread waiting in finish() helps a new batch too
        }
        err = I.finish(lk, b);
    };
    try {
        lead(join);
    } catch (...) {
        join(0);                                     // the workers may still be in the batch: finish it before unwinding
        throw;
    }
    join(0);
    if (err) std::rethrow_exception(err);
}

void WorkPool::rows(int rows, int min_rows, const std::function<void(int, int)>& fn) {
    if (rows <= 0) return;
    int bands = std::min(impl_->n_threads, std::max(1, rows / std::max(1, min_rows)));
    if (bands <= 1) {
        fn(0, rows);
        return;
    }
    const int per = (rows + bands - 1) / bands;
    bands = (rows + per - 1) / per;
    run(bands, [&](int b) {
        const int y0 = b * per;
        const int y1 = std::min(rows, y0 + per);
        if (y0 < y1) fn(y0, y1);
    });
}

int WorkPool::auto_threads() {
    const int hw = static_cast<int>(std::thread::hardware_concurrency());
    if (hw <= 0) return 1;
    return std::min(4, std::max(1, hw - 2));
}

int WorkPool::resolve(int requested) {
    if (requested < 0) return auto_threads();
    return std::max(1, requested);
}

}  // namespace gv2
