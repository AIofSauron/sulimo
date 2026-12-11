// gsc_par.hpp -- the GSC core's parallel loops: independent work items (IPPE draws, MSAC supports, refines from given starts, alias
// registrations) run on up to par_threads() threads; every item writes its own slot and the caller combines the slots in the serial
// order, so the result is the serial result exactly (no reduction is reordered). par_threads() = 1 (the default) runs them inline.
#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace gsc {

inline std::atomic<int>& par_threads_ref() {
    static std::atomic<int> n{1};
    return n;
}
inline int par_threads() { return par_threads_ref().load(std::memory_order_relaxed); }
inline void set_par_threads(int n) { par_threads_ref().store(std::max(1, n), std::memory_order_relaxed); }

// f(i) for i in [0, n), taken in turn by every thread that calls work(). Every item runs (an item that throws does not stop the
// others); the first exception is kept in err.
template <class F>
struct Items {
    Items(int n_, F& f_) : n(n_), f(f_) {}
    void work() {
        for (;;) {
            const int i = next.fetch_add(1);
            if (i >= n) return;
            try {
                f(i);
            } catch (...) {
                keep();
            }
        }
    }
    void keep() {
        std::lock_guard<std::mutex> lk(mu);
        if (!err) err = std::current_exception();
    }
    const int n;
    F& f;
    std::atomic<int> next{0};
    std::mutex mu;
    std::exception_ptr err;
};

// f(i) for i in [0, n): the calling thread and up to T - 1 helpers take items in turn. Every item runs (an item that throws does
// not stop the others) and every helper is joined before anything leaves this call -- an exception must never reach a joinable
// std::thread's destructor (std::terminate: the whole process) -- then the first exception is rethrown. A helper that cannot be
// started leaves its share to the threads that did start (its exception is rethrown at the end, after every item).
template <class F>
void par_for_n(int T, int n, F&& f) {
    T = std::min(T, n);
    if (T <= 1) {
        for (int i = 0; i < n; ++i) f(i);
        return;
    }
    Items<F> items(n, f);
    std::vector<std::thread> th;
    try {
        th.reserve(static_cast<size_t>(T - 1));
        for (int t = 0; t < T - 1; ++t) th.emplace_back([&items] { items.work(); });
    } catch (...) {
        items.keep();
    }
    items.work();
    for (auto& x : th) x.join();
    if (items.err) std::rethrow_exception(items.err);
}

// par_for_n(T, ...) on T - 1 helper threads that live as long as the pool: gsc::Chain runs five such loops a picture, and a helper's
// CUDA stream, events and buffers (gsc_fast.cu's tctx) are made once, not at every loop. The same rules: every item runs, no helper is
// inside an item when run() returns, then the first exception is rethrown. One run() at a time, and none from inside an item.
class Pool {
   public:
    explicit Pool(int T) {
        try {
            th_.reserve(static_cast<size_t>(std::max(0, T - 1)));
            for (int t = 0; t < T - 1; ++t) th_.emplace_back([this] { loop(); });
        } catch (...) {
            stop();
            throw;
        }
    }
    ~Pool() { stop(); }
    Pool(const Pool&) = delete;
    Pool& operator=(const Pool&) = delete;

    template <class F>
    void run(int n, F&& f) {
        const int helpers = std::min(static_cast<int>(th_.size()), n - 1);
        if (helpers <= 0) {
            for (int i = 0; i < n; ++i) f(i);
            return;
        }
        Items<F> items(n, f);
        {
            std::lock_guard<std::mutex> lk(m_);
            job_ = [&items] { items.work(); };
            wanted_ = helpers;
        }
        go_.notify_all();
        items.work();
        {
            std::unique_lock<std::mutex> lk(m_);
            wanted_ = 0;                           // a helper that has not woken yet: nothing is left for it
            done_.wait(lk, [this] { return busy_ == 0; });
        }
        if (items.err) std::rethrow_exception(items.err);
    }

   private:
    void loop() {
        std::unique_lock<std::mutex> lk(m_);
        for (;;) {
            go_.wait(lk, [this] { return stop_ || wanted_ > 0; });
            if (stop_) return;
            --wanted_;
            ++busy_;
            lk.unlock();
            job_();                                // run() changes it only while no helper is busy
            lk.lock();
            if (--busy_ == 0) done_.notify_one();
        }
    }
    void stop() {
        {
            std::lock_guard<std::mutex> lk(m_);
            stop_ = true;
        }
        go_.notify_all();
        for (auto& t : th_) t.join();
    }

    std::mutex m_;
    std::condition_variable go_, done_;
    std::function<void()> job_;
    int wanted_ = 0, busy_ = 0;
    bool stop_ = false;
    std::vector<std::thread> th_;
};

// the same with par_threads() threads (the GSC core's loops)
template <class F>
void parallel_for(int n, F&& f) {
    par_for_n(par_threads(), n, std::forward<F>(f));
}

// relaxed counter add (the work counters are shared by the items of one problem)
inline void cnt_add(long long& x, long long v) { __atomic_fetch_add(&x, v, __ATOMIC_RELAXED); }

}  // namespace gsc
