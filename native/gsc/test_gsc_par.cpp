// test_gsc_par.cpp -- gsc_par.hpp's two parallel loops: par_for_n, and the Pool gsc::Chain::publish runs its groups on
// (tools/test_gsc_par.py builds and runs it). Built with -DOLD_CHAIN_PAR_FOR it runs the copy gsc_chain.cpp had until 2026-11-12 instead, which must ABORT on the
// first case: an item that throws on the calling thread unwound past the joinable helper threads (std::terminate, "terminate called
// without an active exception": what took ml_gsc_node down in the drone smoke tests).
//
// Cases (each prints "ok <name>"; any failure exits 1):
//   caller_throws   an item throws on the calling thread: the call rethrows it, every helper joined, the process alive
//   helper_throws   an item throws on a helper thread: the same
//   all_throw       every item throws: one exception out, nothing else
//   every_item      no exception: every item ran exactly once, whatever the thread count (1, 2, 4, more threads than items, 0 items)
//   after_error     an item throws: every OTHER item still ran (no work silently skipped), then the first exception is rethrown
// and the same five on a Pool ("pool_<name>"), then
//   pool_reuse      10,000 loops on one pool: every item once, no thread but the pool's and the caller, a throwing loop leaves it usable
#include <atomic>
#include <chrono>
#include <cstdio>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef OLD_CHAIN_PAR_FOR
template <class F>
void par_for_n(int T, int n, F&& f) {          // gsc_chain.cpp's par_for before 2026-11-12, verbatim
    T = std::min(T, n);
    if (T <= 1) {
        for (int i = 0; i < n; ++i) f(i);
        return;
    }
    std::atomic<int> next{0};
    auto work = [&]() {
        for (;;) {
            const int i = next.fetch_add(1);
            if (i >= n) return;
            f(i);                                  // f catches its own exceptions (every item writes its own slot)
        }
    };
    std::vector<std::thread> th;
    for (int t = 0; t < T - 1; ++t) th.emplace_back(work);
    work();
    for (auto& x : th) x.join();
}
#else
#include "gsc_par.hpp"
using gsc::par_for_n;
#endif

namespace {
int fails = 0;
void check(bool c, const char* name, const std::string& why) {
    if (c) {
        std::printf("ok %s\n", name);
    } else {
        std::printf("FAIL %s: %s\n", name, why.c_str());
        ++fails;
    }
    std::fflush(stdout);
}

// throws on item 0 when it runs on the thread `want_main` says (the items sleep a little so every thread takes some)
template <class Loop>
std::string run_throwing(Loop&& loop, bool want_main) {
    const auto main_id = std::this_thread::get_id();
    std::atomic<bool> thrown{false};
    std::string got;
    try {
        loop(4, 64, [&](int) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            const bool on_main = std::this_thread::get_id() == main_id;
            if (on_main == want_main && !thrown.exchange(true)) throw std::runtime_error("item error");
        });
    } catch (const std::exception& e) {
        got = e.what();
    }
    return got;
}

template <class Loop>
void cases(Loop&& loop, const std::string& pre) {
    check(run_throwing(loop, true) == "item error", (pre + "caller_throws").c_str(), "the calling thread's exception was not rethrown");
    check(run_throwing(loop, false) == "item error", (pre + "helper_throws").c_str(), "a helper's exception was not rethrown");
    {
        int n_caught = 0;
        try {
            loop(4, 32, [&](int) -> void { throw std::runtime_error("all"); });
        } catch (const std::exception&) {
            ++n_caught;
        }
        check(n_caught == 1, (pre + "all_throw").c_str(), "expected one exception out");
    }
    {
        bool good = true;
        for (int T : {1, 2, 4, 64}) {
            for (int n : {0, 1, 3, 100}) {
                std::vector<std::atomic<int>> hit(static_cast<size_t>(n));
                for (auto& h : hit) h = 0;
                loop(T, n, [&](int i) { ++hit[static_cast<size_t>(i)]; });
                for (auto& h : hit) good = good && h.load() == 1;
            }
        }
        check(good, (pre + "every_item").c_str(), "an item ran other than exactly once");
    }
    {
        std::vector<std::atomic<int>> hit(64);
        for (auto& h : hit) h = 0;
        std::string got;
        try {
            loop(4, 64, [&](int i) {
                ++hit[static_cast<size_t>(i)];
                if (i == 5) throw std::runtime_error("five");
            });
        } catch (const std::exception& e) {
            got = e.what();
        }
        bool all = true;
        for (auto& h : hit) all = all && h.load() == 1;
        check(got == "five" && all, (pre + "after_error").c_str(), "every other item must still run once, then the exception");
    }
}
}  // namespace

int main() {
    cases([](int T, int n, auto&& f) { par_for_n(T, n, f); }, "");
#ifndef OLD_CHAIN_PAR_FOR
    cases([](int T, int n, auto&& f) { gsc::Pool(T).run(n, f); }, "pool_");
    {
        gsc::Pool pool(4);
        std::mutex mu;
        std::set<std::thread::id> ids;
        bool good = true;
        for (int k = 0; k < 10000 && good; ++k) {
            const int n = k % 9;                                   // fewer items than threads, as many, more, none
            std::vector<std::atomic<int>> hit(static_cast<size_t>(n));
            for (auto& h : hit) h = 0;
            bool threw = false;
            try {
                pool.run(n, [&](int i) {
                    ++hit[static_cast<size_t>(i)];
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        ids.insert(std::this_thread::get_id());
                    }
                    if (k % 100 == 8 && i == 3) throw std::runtime_error("three");
                });
            } catch (const std::exception&) {
                threw = true;
            }
            good = threw == (k % 100 == 8 && n > 3);
            for (auto& h : hit) good = good && h.load() == 1;
        }
        check(good && ids.size() <= 4, "pool_reuse", std::to_string(ids.size()) + " threads, or an item ran other than exactly once");
    }
#endif
    return fails ? 1 : 0;
}
