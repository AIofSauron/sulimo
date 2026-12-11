// V3's segmentation per-component stage (native/detector_v2/segment_v2.cpp Segmenter::segment_from_mask) on the pool against
// the same stage serial, byte for byte: the component loop and the strong restore run per component on a WorkPool and merge
// in contour order; the strong mask's contours are traced beside the mask's own and, under a SegFrameScope, once per frame;
// the ring / band / halo tests count off one shared canvas. None of it may change a candidate (every field, the trace and
// the mask bytes), the order, the cids, or the debug rejections.
//
//   colcon test --packages-select aigp_core   (or build/aigp_core/test_seg_comps)
#include <gtest/gtest.h>

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include "detector_v2/corners_internal.hpp"
#include "detector_v2/gate_v2_core.hpp"
#include "detector_v2/threads_v2.hpp"

namespace {

gv2::MaskConfig mask_config() {
    gv2::MaskConfig m;
    gv2::HsvRange6 a{{0, 70, 120}, {10, 255, 255}}, b{{165, 70, 120}, {180, 255, 255}};
    m.bright_ranges = {a, b};
    m.c2bloom = true;
    m.k5 = cv::Mat::ones(5, 5, CV_8U);
    return m;
}

const double kK = 1.4986 / 2.69875;   // SegmentConfig::concentric_k: the opening / outer side

// A gate frame: a red square ring of outer side `s` (top-left x, y) with its square opening, optionally with one bar
// shaded dim (weak) so the hysteresis has something to grow, optionally rotated a little.
void gate(cv::Mat& img, double cx, double cy, double s, double deg, const cv::Scalar& red, bool open = true) {
    const cv::RotatedRect outer(cv::Point2f(static_cast<float>(cx), static_cast<float>(cy)),
                                cv::Size2f(static_cast<float>(s), static_cast<float>(s)), static_cast<float>(deg));
    cv::Point2f p[4];
    outer.points(p);
    std::vector<cv::Point> q(4);
    for (int i = 0; i < 4; i++) q[static_cast<size_t>(i)] = p[i];
    cv::fillConvexPoly(img, q, red);
    if (!open) return;
    const cv::RotatedRect inner(outer.center, cv::Size2f(static_cast<float>(s * kK), static_cast<float>(s * kK)),
                                static_cast<float>(deg));
    inner.points(p);
    for (int i = 0; i < 4; i++) q[static_cast<size_t>(i)] = p[i];
    cv::fillConvexPoly(img, q, cv::Scalar(70, 90, 60));
}

// A scene with what the stage's branches need: single gates, gates clipped by every border, a far gate seen through a near
// one's opening (touching its edge and not), a stacked pair on one stand, a gate with junk welded on, solid blobs,
// signage-like bars, a printed panel (red with small holes), two strong blobs the weak grow merges (the strong restore),
// and noise.
cv::Mat scene(int w, int h, unsigned seed) {
    std::mt19937 rng(seed);
    const auto U = [&rng](double lo, double hi) { return std::uniform_real_distribution<double>(lo, hi)(rng); };
    // a grey background (no red dominance, so the weak grow stays on the red it is given)
    cv::Mat g(h, w, CV_8U), img;
    cv::randu(g, cv::Scalar(30), cv::Scalar(110));
    cv::merge(std::vector<cv::Mat>{g, g, g}, img);
    const cv::Scalar R(30, 25, 225), Rd(78, 80, 112);   // strong red; a dim red only the weak test passes
    const double S = 0.2 * h;
    // single gates
    for (int k = 0; k < 3; k++) gate(img, U(0.15, 0.85) * w, U(0.2, 0.8) * h, U(0.3, 1.2) * S, U(-12, 12), R);
    // clipped by the borders
    gate(img, U(-0.1, 0.1) * S, U(0.3, 0.7) * h, S, U(-5, 5), R);
    gate(img, w - U(-0.1, 0.1) * S, U(0.3, 0.7) * h, 0.8 * S, U(-5, 5), R);
    gate(img, U(0.3, 0.7) * w, U(-0.1, 0.1) * S, 0.9 * S, 0, R);
    gate(img, U(0.3, 0.7) * w, h - U(-0.1, 0.1) * S, 1.1 * S, 0, R);
    // nested: a far gate inside a near one's opening, centred and off to one side (in contact)
    {
        const double cx = U(0.3, 0.7) * w, cy = U(0.35, 0.65) * h, s = 1.6 * S;
        gate(img, cx, cy, s, 0, R);
        const double f = U(0.25, 0.45) * s, off = (seed % 2) ? 0.0 : 0.5 * (kK * s - f);
        gate(img, cx + off, cy, f, U(-4, 4), R);
    }
    // a stacked pair: two frames on one stand, sharing their bars
    {
        const double cx = U(0.2, 0.8) * w, cy = U(0.4, 0.6) * h, s = 0.6 * S;
        gate(img, cx, cy - 0.5 * s, s, 0, R);
        gate(img, cx, cy + 0.5 * s, s, 0, R);
    }
    // junk welded on a gate
    {
        const double cx = U(0.25, 0.75) * w, cy = U(0.3, 0.7) * h, s = 0.8 * S;
        gate(img, cx, cy, s, 0, R);
        cv::rectangle(img, cv::Rect(static_cast<int>(cx + 0.45 * s), static_cast<int>(cy - 0.1 * s),
                                    static_cast<int>(0.7 * s), static_cast<int>(0.2 * s)),
                      R, cv::FILLED);
    }
    // solid blobs, long bars, a printed panel
    cv::circle(img, cv::Point(static_cast<int>(U(0.1, 0.9) * w), static_cast<int>(U(0.1, 0.9) * h)),
               static_cast<int>(0.15 * S), R, cv::FILLED);
    cv::rectangle(img, cv::Rect(static_cast<int>(U(0.1, 0.6) * w), static_cast<int>(U(0.1, 0.9) * h),
                                static_cast<int>(1.5 * S), static_cast<int>(0.12 * S)),
                  R, cv::FILLED);
    {
        const int px = static_cast<int>(U(0.1, 0.6) * w), py = static_cast<int>(U(0.1, 0.6) * h);
        cv::rectangle(img, cv::Rect(px, py, static_cast<int>(1.4 * S), static_cast<int>(1.0 * S)), R, cv::FILLED);
        for (int k = 0; k < 4; k++)
            cv::circle(img, cv::Point(px + static_cast<int>((0.25 + 0.3 * (k % 3)) * S), py + static_cast<int>(0.5 * S)),
                       static_cast<int>(0.07 * S), cv::Scalar(200, 200, 200), cv::FILLED);
    }
    // two strong rings bridged by dim red: the grow merges them into one component
    {
        const double cx = U(0.3, 0.7) * w, cy = U(0.3, 0.7) * h, s = 0.5 * S;
        gate(img, cx, cy, s, 0, R);
        gate(img, cx + 1.3 * s, cy + 0.2 * s, 0.7 * s, 0, R);
        cv::rectangle(img, cv::Rect(static_cast<int>(cx + 0.45 * s), static_cast<int>(cy - 0.05 * s),
                                    static_cast<int>(0.5 * s), static_cast<int>(0.15 * s)),
                      Rd, cv::FILLED);
        gate(img, cx - 1.2 * s, cy, 0.9 * s, 3, Rd);   // and a dim gate beside it
    }
    // speckle: many tiny strong blobs (the filled-area rejections)
    for (int k = 0; k < 150; k++)
        cv::circle(img, cv::Point(static_cast<int>(U(0, w)), static_cast<int>(U(0, h))), 1 + static_cast<int>(U(0, 3)), R,
                   cv::FILLED);
    cv::Mat n(h, w, CV_8UC3);
    cv::randn(n, cv::Scalar::all(0), cv::Scalar::all(4));
    cv::add(img, n, img);
    return img;
}

bool same_mat(const cv::Mat& a, const cv::Mat& b) {
    if (a.empty() || b.empty()) return a.empty() && b.empty();
    if (a.size() != b.size() || a.type() != b.type()) return false;
    const size_t rb = static_cast<size_t>(a.cols) * a.elemSize();
    for (int y = 0; y < a.rows; y++)
        if (std::memcmp(a.ptr(y), b.ptr(y), rb) != 0) return false;
    return true;
}

bool same_pts(const gv2::Pts2f& a, const gv2::Pts2f& b) {
    if (a.size() != b.size()) return false;
    return a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(a[0])) == 0;
}

// every field of every candidate, the order and the cids
std::string diff(const std::vector<gv2::GateCandidate>& a, const std::vector<gv2::GateCandidate>& b) {
    std::ostringstream o;
    if (a.size() != b.size()) {
        o << "count " << a.size() << " vs " << b.size();
        return o.str();
    }
    for (size_t i = 0; i < a.size(); i++) {
        const gv2::GateCandidate &x = a[i], &y = b[i];
        const bool ok =
            x.cid == y.cid && same_pts(x.outer_pts, y.outer_pts) && same_pts(x.outer_all_pts, y.outer_all_pts) &&
            x.hole_pts.has_value() == y.hole_pts.has_value() && (!x.hole_pts || same_pts(*x.hole_pts, *y.hole_pts)) &&
            std::memcmp(x.bbox, y.bbox, sizeof(x.bbox)) == 0 && std::memcmp(&x.area_px, &y.area_px, sizeof(double)) == 0 &&
            std::memcmp(&x.hole_area_px, &y.hole_area_px, sizeof(double)) == 0 && x.touches.left == y.touches.left &&
            x.touches.right == y.touches.right && x.touches.top == y.touches.top && x.touches.bottom == y.touches.bottom &&
            x.clipped == y.clipped && x.opening_ok == y.opening_ok &&
            std::memcmp(&x.est_outer_side_px, &y.est_outer_side_px, sizeof(double)) == 0 && x.split_from == y.split_from &&
            x.merged_junk == y.merged_junk && same_mat(x.mask, y.mask) && x.trace == y.trace && x.nested_in == y.nested_in &&
            x.occluded_sides == y.occluded_sides && x.carved == y.carved && x.stacked_half == y.stacked_half;
        if (!ok) {
            o << "candidate " << i << " differs";
            return o.str();
        }
    }
    return "";
}

struct SegRun {
    std::vector<gv2::GateCandidate> cands;
    std::vector<std::pair<std::array<int, 4>, std::string>> rejected;
};

SegRun segment(const gv2::Segmenter& seg, const cv::Mat& img, bool debug) {
    SegRun r;
    gv2::SegmentDebug d;
    r.cands = seg.segment_gates(img, debug ? &d : nullptr);
    r.rejected = d.rejected;
    return r;
}

const std::vector<cv::Size> kSizes = {{960, 540}, {641, 359}, {1280, 720}};

}  // namespace

// The counting rasters give the integers the per-polygon canvases did, on every kind of quad, and leave the canvas zero.
TEST(SegComps, CountingRastersAreTheCanvasPasses) { EXPECT_EQ(gv2::seg_raster_selfcheck(20000, 7u), 0); }

// On the pool (4 threads) the stage gives the serial stage's candidates, field for field, and the same debug rejections;
// the scenes exercise the nested carve, the stacked split, the band limit and its remainders, the strong restore and the
// filled-area rejections, which the work counters confirm.
TEST(SegComps, PoolIsTheSerialStage) {
    const gv2::MaskConfig mc = mask_config();
    for (bool chroma : {false, true}) {
        gv2::SegmentConfig sc;
        sc.chroma_shade = chroma;
        gv2::Segmenter serial(mc, sc), pooled(mc, sc);
        pooled.set_pool(std::make_shared<gv2::WorkPool>(4));
        double restored = 0.0, stacked = 0.0, comps = 0.0, cands = 0.0;
        for (const cv::Size& s : kSizes)
            for (unsigned seed = 1; seed <= 12; seed++) {
                const cv::Mat img = scene(s.width, s.height, seed);
                for (bool debug : {false, true}) {
                    const SegRun a = segment(serial, img, debug);
                    for (int k = 0; k < gv2::PC_N; k++) gv2::pcount[k] = 0.0;
                    gv2::prof_on = true;
                    const SegRun b = segment(pooled, img, debug);
                    gv2::prof_on = false;
                    restored += gv2::pcount[gv2::PC_SC_RESTORE];
                    stacked += gv2::pcount[gv2::PC_STACKSPLIT];
                    comps += gv2::pcount[gv2::PC_SC_COMPS];
                    cands += static_cast<double>(b.cands.size());
                    EXPECT_EQ(diff(a.cands, b.cands), "") << s << " seed " << seed << " debug " << debug << " chroma " << chroma;
                    EXPECT_TRUE(a.rejected == b.rejected) << s << " seed " << seed << " chroma " << chroma;
                    if (debug) EXPECT_GT(b.rejected.size(), 10u);   // the speckle, at least
                    else EXPECT_TRUE(b.rejected.empty());
                }
            }
        std::printf("chroma %d: %.0f candidates from %.0f components, %.0f strong restores, %.0f stacked splits\n",
                    chroma ? 1 : 0, cands, comps, restored, stacked);
        EXPECT_GT(comps, 200.0);
        EXPECT_GT(restored, 0.0);
        EXPECT_GT(stacked, 0.0);
    }
}

// Under a SegFrameScope the strong mask's contours are traced once and reused by every pass on the same mask: the same
// candidates as passes without one, a second scene's mask is traced anew, and nothing leaks past the scope.
TEST(SegComps, FrameScopeReusesTheStrongContours) {
    const gv2::MaskConfig mc = mask_config();
    gv2::SegmentConfig sc;
    const gv2::Segmenter seg(mc, sc);
    const gv2::RedMask rm(mc);
    const cv::Mat img1 = scene(960, 540, 21), img2 = scene(960, 540, 22);
    const cv::Mat strong1 = rm.compute(img1), strong2 = rm.compute(img2);
    const SegRun ref1 = segment(seg, img1, true), ref2 = segment(seg, img2, true);
    {
        const gv2::SegFrameScope scope;
        for (int k = 0; k < 2; k++) {
            gv2::SegmentDebug d;
            for (int q = 0; q < gv2::PV_N; q++) gv2::prof[q] = 0.0;
            gv2::prof_on = true;
            const std::vector<gv2::GateCandidate> c1 = seg.segment_gates(img1, &d, strong1);
            gv2::prof_on = false;
            EXPECT_EQ(diff(ref1.cands, c1), "") << "pass " << k;
            EXPECT_TRUE(ref1.rejected == d.rejected);
            if (k == 1) EXPECT_EQ(gv2::prof[gv2::PV_SC_RSTCONT], 0.0) << "the second pass traced the strong mask again";
        }
        gv2::SegmentDebug d2;
        EXPECT_EQ(diff(ref2.cands, seg.segment_gates(img2, &d2, strong2)), "");   // another mask in the same scope
        EXPECT_TRUE(ref2.rejected == d2.rejected);
        EXPECT_EQ(diff(ref1.cands, seg.segment_gates(img1, nullptr, strong1)), "");
    }
    EXPECT_EQ(diff(ref1.cands, seg.segment_gates(img1, nullptr, strong1)), "");
}

// (2026-11-21) Two segmentations of one frame with their per-component loops in ONE pool batch (the hook PipelineV2::segment
// gives the flown pass: the second pass runs inside it up to its own loop, its jobs join the batch the first pass's jobs
// started, WorkPool::run_with) give each pass's own candidates, field for field, and its debug rejections.
TEST(SegComps, JointBatchIsTwoPasses) {
    const gv2::MaskConfig mc = mask_config();
    gv2::SegmentConfig sa, sb;
    sb.chroma_shade = true;
    const auto pool = std::make_shared<gv2::WorkPool>(4);
    gv2::Segmenter a(mc, sa), b(mc, sb);
    a.set_pool(pool);
    b.set_pool(pool);
    const gv2::RedMask rm(mc);
    long joined = 0;
    for (const cv::Size& s : kSizes)
        for (unsigned seed = 1; seed <= 8; seed++) {
            const cv::Mat img = scene(s.width, s.height, seed);
            const cv::Mat strong = rm.compute(img);
            const cv::Mat ma = a.hysteresis_mask(strong, img), mb = b.hysteresis_mask(strong, img);
            gv2::SegmentDebug d0, d1;
            std::vector<gv2::GateCandidate> ra, rb;
            {
                const gv2::SegFrameScope fs;
                ra = a.segment_from_mask(img, nullptr, strong, ma);
                rb = b.segment_from_mask(img, &d0, strong, mb);
            }
            std::vector<gv2::GateCandidate> ja, jb;
            bool asked = false, inner_asked = false;
            {
                const gv2::SegFrameScope fs;
                const std::function<void(const gv2::Segmenter::CompJobs&)> outer = [&](const gv2::Segmenter::CompJobs& fj) {
                    asked = true;
                    const std::vector<int> fo = gv2::Segmenter::comp_jobs_order(fj);
                    const gv2::Segmenter::CompJobs* cjp = nullptr;
                    std::vector<int> co;
                    const std::function<void(int)> task = [&](int i) {
                        if (i < fj.n) fj.run(fo[static_cast<size_t>(i)]);
                        else cjp->run(co[static_cast<size_t>(i - fj.n)]);
                    };
                    pool->run_with(fj.n, task, [&](const std::function<void(int)>& join) {
                        const std::function<void(const gv2::Segmenter::CompJobs&)> inner = [&](const gv2::Segmenter::CompJobs& cj) {
                            inner_asked = true;
                            cjp = &cj;
                            co = gv2::Segmenter::comp_jobs_order(cj);
                            join(cj.n);
                        };
                        jb = b.segment_from_mask(img, &d1, strong, mb, &inner);
                    });
                };
                ja = a.segment_from_mask(img, nullptr, strong, ma, &outer);
            }
            EXPECT_TRUE(asked && inner_asked) << s << " seed " << seed;
            joined += asked && inner_asked;
            EXPECT_EQ(diff(ra, ja), "") << s << " seed " << seed << " (first pass)";
            EXPECT_EQ(diff(rb, jb), "") << s << " seed " << seed << " (second pass)";
            EXPECT_TRUE(d0.rejected == d1.rejected) << s << " seed " << seed;
        }
    EXPECT_GT(joined, 20);
}

// WorkPool::run_with: every task once, the lead's join adds its tasks to the batch and returns with all of them done, the
// lead may run the pool inside (a nested batch, before its join and after it), and with one thread everything is inline;
// and run() nests: tasks that run the pool themselves, two levels deep, each sub-task once.
TEST(SegComps, RunWithRunsEveryTaskOnce) {
    for (int threads : {1, 2, 4, 8})
        for (int n : {0, 1, 3, 17})
            for (int m : {-1, 0, 1, 9}) {
                gv2::WorkPool pool(threads);
                std::vector<std::atomic<int>> hit(static_cast<size_t>(n + std::max(m, 0)));
                for (auto& h : hit) h = 0;
                std::atomic<int> nested{0};
                pool.run_with(n, [&](int i) { hit[static_cast<size_t>(i)]++; }, [&](const std::function<void(int)>& join) {
                    pool.run(5, [&](int) { nested++; });   // a nested batch while the first one runs
                    if (m >= 0) {
                        join(m);
                        for (int i = 0; i < n + m; i++) EXPECT_EQ(hit[static_cast<size_t>(i)].load(), 1) << "after join";
                        pool.run(5, [&](int) { nested++; });   // the batch is done: the pool again
                    }
                });
                for (size_t i = 0; i < hit.size(); i++) EXPECT_EQ(hit[i].load(), 1) << threads << " " << n << " " << m << " " << i;
                EXPECT_EQ(nested.load(), m >= 0 ? 10 : 5);
            }
    for (int threads : {1, 2, 4, 8}) {
        gv2::WorkPool pool(threads);
        std::vector<std::atomic<int>> hit(7 * 5 * 3);
        for (auto& h : hit) h = 0;
        for (int rep = 0; rep < 20; rep++) {
            pool.run(7, [&](int a) {
                pool.run(5, [&](int b) {
                    pool.run(3, [&](int c) { hit[static_cast<size_t>((a * 5 + b) * 3 + c)]++; });
                });
            });
        }
        for (size_t i = 0; i < hit.size(); i++) EXPECT_EQ(hit[i].load(), 20) << threads << " " << i;
    }
}

// edge_crossings' sampler (corners_refine.cpp remap_points) gives cv::remap(INTER_LINEAR, BORDER_REPLICATE)'s floats, on one
// and three channels, inside the source, on its border rows / columns, and outside it.
TEST(SegComps, RemapPointsAreCvRemap) {
    std::mt19937 rng(5);
    long n = 0, bad = 0;
    for (int it = 0; it < 300; it++) {
        const int W = 2 + static_cast<int>(rng() % 120), H = 2 + static_cast<int>(rng() % 120), cn = (it % 2) ? 3 : 1;
        cv::Mat src(H, W, CV_32FC(cn));
        cv::randu(src, cv::Scalar::all(-50.0), cv::Scalar::all(300.0));
        cv::Mat mx(32, 33, CV_32F), my(32, 33, CV_32F);
        std::uniform_real_distribution<float> ux(-3.f, static_cast<float>(W) + 2.f), uy(-3.f, static_cast<float>(H) + 2.f);
        for (int r = 0; r < mx.rows; r++)
            for (int c = 0; c < mx.cols; c++) {
                float x = ux(rng), y = uy(rng);
                if ((r + c) % 7 == 0) x = std::round(x * 64.f) / 64.f;   // exact halves of the 1/32 grid (round to even)
                if ((r + c) % 5 == 0) y = std::round(y * 64.f) / 64.f;
                mx.at<float>(r, c) = x;
                my.at<float>(r, c) = y;
            }
        cv::Mat ref, got;
        cv::remap(src, ref, mx, my, cv::INTER_LINEAR, cv::BORDER_REPLICATE);
        gv2::cx::remap_points(src, mx, my, got);
        ASSERT_EQ(ref.size(), got.size());
        ASSERT_EQ(ref.type(), got.type());
        for (int r = 0; r < ref.rows; r++) {
            n += ref.cols;
            if (std::memcmp(ref.ptr(r), got.ptr(r), static_cast<size_t>(ref.cols) * ref.elemSize()) != 0) bad++;
        }
    }
    EXPECT_EQ(bad, 0) << "rows differing of " << n / 33;
}
