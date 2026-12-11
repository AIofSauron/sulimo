// Frame pipelining for the v2 path (gate_v2_core.hpp PipelineV2Async; SPEED.md, the
// acceleration pass item 2): the segmentation of frame k+1 runs on one thread while the
// corners + verdict of frame k run on another, so a detector that is fed frames back to back
// completes one every max(seg, corners) instead of every seg + corners. Exact: each stage
// calls the same functions in the same order on a frame as PipelineV2::detect_gates_v2 +
// judge_all do (pipeline_v2.cpp segment() / corners_of() are that call, split in two), so
// the per-frame output is identical -- what changes is only WHEN it comes back: one frame
// later (submit k, poll k-1).
//
// Why the segmenter gets a pool of its own here: a WorkPool has ONE batch in flight
// (threads_v2.cpp: generation / n_tasks / task are single slots), so two stage threads
// cannot both run() on it. Stage A's segmenter therefore runs on a pool this object owns
// while it lives, stage B keeps PipelineV2's; the thread count is the same and the output
// does not depend on it (SpeedConfig::threads), only the CPU cost of the extra workers.
//
// Why the dom is NOT PipelineV2::frame_dom here: that cache holds ONE frame, and two stage
// threads working on different frames would evict each other's (and the filter's) dom. Each
// frame gets its own red_dominance_f32 Mat, computed once and handed to both corners_of and
// judge_all -- the same float32s the synchronous path shares through the cache.
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>

#include "gate_v2_core.hpp"
#include "threads_v2.hpp"

namespace gv2 {

namespace {

double wall_s() {
    return std::chrono::duration<double>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Frames submitted and not yet polled. 3 = one in each stage and one finished waiting to be
// taken: enough to keep both stages busy, and a bound on the memory (one frame copy each)
// and on how far behind a slow consumer may fall. submit() blocks above it.
const int kMaxInFlight = 3;

}  // namespace

struct PipelineV2Async::Impl {
    // One frame's state as it walks the two stages. Only the stage that owns it at the time
    // touches it, so no field needs a lock of its own.
    struct Frame {
        long seq = -1;
        double t_cap = 0.0;
        cv::Mat img;                    // this object's own copy (submit)
        cv::Mat strong_in, strong;
        std::vector<GateCandidate> cands;
        std::vector<GateCorners> gcs;
        std::vector<Verdict> verdicts;
        double seg_ms = 0.0, cor_ms = 0.0;
        // What the stage threads' thread_local counters gained on this frame, merged into
        // the poll()ing thread's arrays when it takes the result (WorkPool::run's contract).
        double dprof[PV_N];
        double dcount[PC_N];
        std::exception_ptr err;
        bool has_up = false;                     // --gate-upright level: this frame's vertical
        aigp::Upright up;
        Frame() {
            for (int k = 0; k < PV_N; k++) dprof[k] = 0.0;
            for (int k = 0; k < PC_N; k++) dcount[k] = 0.0;
        }
    };
    using FramePtr = std::shared_ptr<Frame>;

    explicit Impl(PipelineV2& p) : pipe(p) {
        seg_pool = std::make_shared<WorkPool>(pipe.threads());
        pipe.segmenter().set_pool(seg_pool);     // see the file header
        if (pipe.segmenter_chroma()) pipe.segmenter_chroma()->set_pool(seg_pool);
        th_a = std::thread([this] { stage_a(); });
        th_b = std::thread([this] { stage_b(); });
    }
    ~Impl() { stop(); }

    // ---------------------------------------------------------------- the producer --
    long submit(const cv::Mat& img_bgr, double t_cap, const cv::Mat& strong_in, const aigp::Upright* up) {
        FramePtr f = std::make_shared<Frame>();
        f->t_cap = t_cap;
        f->has_up = up != nullptr;               // --gate-upright level: the frame's own vertical
        if (up) f->up = *up;
        img_bgr.copyTo(f->img);                  // outside the lock: the only memcpy here
        if (!strong_in.empty()) strong_in.copyTo(f->strong_in);
        std::unique_lock<std::mutex> lk(m);
        cv_room.wait(lk, [this] { return stopping || in_flight < kMaxInFlight; });
        if (stopping) throw std::runtime_error("PipelineV2Async::submit() after stop()");
        f->seq = next_seq++;
        if (!started) {
            started = true;
            t_first = wall_s();
        }
        in_flight++;
        q_seg.push_back(f);
        lk.unlock();
        cv_a.notify_one();
        return f->seq;
    }

    std::optional<AsyncResult> poll(bool wait) {
        FramePtr f;
        {
            std::unique_lock<std::mutex> lk(m);
            // in_flight == 0 means nothing can arrive: never block on an empty pipeline.
            if (wait)
                cv_done.wait(lk, [this] { return !q_done.empty() || stopping || in_flight == 0; });
            if (q_done.empty()) return std::optional<AsyncResult>();
            f = q_done.front();
            q_done.pop_front();
            in_flight--;
            n_polled++;
            lk.unlock();
            cv_room.notify_all();
        }
        // The stage threads' work, into the caller's thread_local arrays: the counts are
        // integers, so the sum is exact whichever thread did the work (gate_v2_core.hpp).
        if (prof_on.load(std::memory_order_relaxed)) {
            for (int k = 0; k < PV_N; k++) prof[k] += f->dprof[k];
            for (int k = 0; k < PC_N; k++) pcount[k] += f->dcount[k];
        }
        if (f->err) std::rethrow_exception(f->err);   // this frame's; the next one still comes
        AsyncResult r;
        r.seq = f->seq;
        r.t_cap = f->t_cap;
        r.img = f->img;
        r.strong = f->strong;
        r.gcs.swap(f->gcs);
        r.verdicts.swap(f->verdicts);
        r.seg_ms = f->seg_ms;
        r.cor_ms = f->cor_ms;
        return std::optional<AsyncResult>(std::move(r));
    }

    int pending() const {
        std::lock_guard<std::mutex> lk(m);
        return in_flight;
    }

    double throughput_hz() const {
        std::lock_guard<std::mutex> lk(m);
        const double dt = started ? wall_s() - t_first : 0.0;
        return dt > 0.0 ? static_cast<double>(n_polled) / dt : 0.0;
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lk(m);
            if (stopping) return;                // idempotent
            stopping = true;
        }
        cv_a.notify_all();
        cv_b.notify_all();
        cv_done.notify_all();
        cv_room.notify_all();
        if (th_a.joinable()) th_a.join();
        if (th_b.joinable()) th_b.join();
        restore_pool();
    }

    // ---------------------------------------------------------------- the stages --
    void stage_a() {                             // segmentation of the next frame
        for (;;) {
            FramePtr f;
            {
                std::unique_lock<std::mutex> lk(m);
                // Depth 2 between the stages: never segment a third frame while two wait
                // for the corner stage (which is the slower one).
                cv_a.wait(lk, [this] {
                    return stopping || (!q_seg.empty() && static_cast<int>(q_cor.size()) < 2);
                });
                if (stopping) return;
                f = q_seg.front();
                q_seg.pop_front();
            }
            run_seg(f);
            {
                std::lock_guard<std::mutex> lk(m);
                q_cor.push_back(f);
            }
            cv_b.notify_one();
        }
    }

    void stage_b() {                             // corners + verdict of the frame before it
        for (;;) {
            FramePtr f;
            {
                std::unique_lock<std::mutex> lk(m);
                cv_b.wait(lk, [this] { return stopping || !q_cor.empty(); });
                if (stopping) return;
                f = q_cor.front();
                q_cor.pop_front();
            }
            cv_a.notify_one();                   // room for the next segmentation
            run_cor(f);
            {
                std::lock_guard<std::mutex> lk(m);
                q_done.push_back(f);
            }
            cv_done.notify_all();
        }
    }

    // PipelineV2::detect_gates_v2's first half, on this thread.
    void run_seg(const FramePtr& f) {
        const double t0 = wall_s();
        Prof p(f);
        try {
            f->cands = pipe.segment(f->img, f->strong_in, &f->strong);
        } catch (...) {
            f->err = std::current_exception();
        }
        p.close();
        f->seg_ms = (wall_s() - t0) * 1e3;
    }

    // The second half, then judge_all -- the same two calls detect_and_observe_v2 makes.
    void run_cor(const FramePtr& f) {
        const double t0 = wall_s();
        Prof p(f);
        try {
            if (!f->err) {
                cv::Mat dom;
                if (!f->img.empty()) {
                    ProfTimer t(PV_VER_DOM);     // where PipelineV2::frame_dom counts it
                    red_dominance_f32(f->img, dom, &pipe.pool());
                }
                // The budget's clock (SpeedConfig::detect_budget_ms) is per thread, so on
                // this path it measures the corner stage alone -- the segmentation spent
                // its CPU on stage A's clock. 0 (the default) is unaffected.
                const double t_frame = prof_clock();
                const aigp::Upright* up = f->has_up ? &f->up : nullptr;
                f->gcs = pipe.corners_of(f->img, f->cands, dom, t_frame, 0, nullptr, up);
                // DET_V3_UNION_ARMS: on THIS thread, after the flown corners (its frame gate reads
                // them); the union segmenters keep pool_, which only this stage uses
                pipe.cref_stage(f->img, f->cands, f->gcs, dom, up);   // DET_V3_CREF_FALLBACK, then the union arms
                pipe.union_stage(f->img, f->strong, f->cands, f->gcs, dom, t_frame, up);
                f->verdicts = pipe.judge().judge_all(f->gcs, f->img, dom);
            }
        } catch (...) {
            f->err = std::current_exception();
        }
        p.close();
        f->cor_ms = (wall_s() - t0) * 1e3;
    }

    // This thread's profiling delta over one stage, accumulated onto the frame.
    struct Prof {
        FramePtr f;
        bool on;
        double p0[PV_N], c0[PC_N];
        explicit Prof(const FramePtr& fr) : f(fr), on(prof_on.load(std::memory_order_relaxed)) {
            if (!on) return;
            for (int k = 0; k < PV_N; k++) p0[k] = prof[k];
            for (int k = 0; k < PC_N; k++) c0[k] = pcount[k];
        }
        void close() {
            if (!on) return;
            for (int k = 0; k < PV_N; k++) f->dprof[k] += prof[k] - p0[k];
            for (int k = 0; k < PC_N; k++) f->dcount[k] += pcount[k] - c0[k];
            on = false;
        }
    };

    // Give the segmenter back a pool SHARED with the pipeline, as PipelineV2's constructor
    // left it (gate_v2_core.hpp: "Shared with the Segmenter"), using only the public API:
    // set_speed re-creates the pool and re-links the segmenter whenever the resolved thread
    // count changes, so a round trip through another count restores the invariant. Called
    // once, after the stage threads are joined (set_speed destroys the pool stage B used).
    void restore_pool() {
        const SpeedConfig sp = pipe.speed();
        SpeedConfig tmp = sp;
        tmp.threads = (WorkPool::resolve(sp.threads) == 1) ? 2 : 1;
        pipe.set_speed(tmp);
        pipe.set_speed(sp);
        seg_pool.reset();
    }

    PipelineV2& pipe;
    std::shared_ptr<WorkPool> seg_pool;
    mutable std::mutex m;
    std::condition_variable cv_a, cv_b, cv_done, cv_room;
    std::deque<FramePtr> q_seg, q_cor, q_done;
    bool stopping = false, started = false;
    long next_seq = 0, n_polled = 0;
    int in_flight = 0;
    double t_first = 0.0;
    std::thread th_a, th_b;
};

PipelineV2Async::PipelineV2Async(PipelineV2& pipe) : impl_(new Impl(pipe)) {}
PipelineV2Async::~PipelineV2Async() { impl_->stop(); }

long PipelineV2Async::submit(const cv::Mat& img_bgr, double t_cap, const cv::Mat& strong_in,
                             const aigp::Upright* up) {
    return impl_->submit(img_bgr, t_cap, strong_in, up);
}
std::optional<AsyncResult> PipelineV2Async::poll(bool wait) { return impl_->poll(wait); }
int PipelineV2Async::pending() const { return impl_->pending(); }
void PipelineV2Async::stop() { impl_->stop(); }
double PipelineV2Async::throughput_hz() const { return impl_->throughput_hz(); }

}  // namespace gv2
