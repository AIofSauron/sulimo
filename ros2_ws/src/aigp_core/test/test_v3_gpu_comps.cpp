// V3's segmentation components on the GPU (v3_gpu_comps: cuda/mask_cuda.hpp hyst_seg + segment_v2.cpp contours_from_comps).
//   * the GPU's component records (area, box, hole count) against OpenCV's labelling and contours;
//   * the contours traced from its crops against cv::findContours(RETR_CCOMP, CHAIN_APPROX_NONE) of the whole mask: every entry of
//     the hierarchy, every traced contour point for point, only the too-small components untraced;
//   * the grow's mask (hysteresis_mask) and the segmenter's candidates (every field, the trace, the debug rejections) against the
//     v3_fast() CPU branch, on scenes with every kind of component the stage handles, at three frame sizes.
// Skipped without a GPU.
//
//   colcon test --packages-select aigp_core   (or build/aigp_core/test_v3_gpu_comps)
#include <gtest/gtest.h>

#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include "detector_v2/cuda/mask_cuda.hpp"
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

const double kK = 1.4986 / 2.69875;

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

// test_seg_comps.cpp's scene: single, clipped, nested, stacked, junk-welded and dim gates, blobs, bars, a printed panel, speckle
cv::Mat scene(int w, int h, unsigned seed) {
    std::mt19937 rng(seed);
    const auto U = [&rng](double lo, double hi) { return std::uniform_real_distribution<double>(lo, hi)(rng); };
    cv::Mat g(h, w, CV_8U), img;
    cv::randu(g, cv::Scalar(30), cv::Scalar(110));
    cv::merge(std::vector<cv::Mat>{g, g, g}, img);
    const cv::Scalar R(30, 25, 225), Rd(78, 80, 112);
    const double S = 0.2 * h;
    for (int k = 0; k < 3; k++) gate(img, U(0.15, 0.85) * w, U(0.2, 0.8) * h, U(0.3, 1.2) * S, U(-12, 12), R);
    gate(img, U(-0.1, 0.1) * S, U(0.3, 0.7) * h, S, U(-5, 5), R);
    gate(img, w - U(-0.1, 0.1) * S, U(0.3, 0.7) * h, 0.8 * S, U(-5, 5), R);
    gate(img, U(0.3, 0.7) * w, U(-0.1, 0.1) * S, 0.9 * S, 0, R);
    gate(img, U(0.3, 0.7) * w, h - U(-0.1, 0.1) * S, 1.1 * S, 0, R);
    {
        const double cx = U(0.3, 0.7) * w, cy = U(0.35, 0.65) * h, s = 1.6 * S;
        gate(img, cx, cy, s, 0, R);
        const double f = U(0.25, 0.45) * s, off = (seed % 2) ? 0.0 : 0.5 * (kK * s - f);
        gate(img, cx + off, cy, f, U(-4, 4), R);
    }
    {
        const double cx = U(0.2, 0.8) * w, cy = U(0.4, 0.6) * h, s = 0.6 * S;
        gate(img, cx, cy - 0.5 * s, s, 0, R);
        gate(img, cx, cy + 0.5 * s, s, 0, R);
    }
    {
        const double cx = U(0.25, 0.75) * w, cy = U(0.3, 0.7) * h, s = 0.8 * S;
        gate(img, cx, cy, s, 0, R);
        cv::rectangle(img, cv::Rect(static_cast<int>(cx + 0.45 * s), static_cast<int>(cy - 0.1 * s), static_cast<int>(0.7 * s),
                                    static_cast<int>(0.2 * s)),
                      R, cv::FILLED);
    }
    cv::circle(img, cv::Point(static_cast<int>(U(0.1, 0.9) * w), static_cast<int>(U(0.1, 0.9) * h)), static_cast<int>(0.15 * S), R,
               cv::FILLED);
    cv::rectangle(img, cv::Rect(static_cast<int>(U(0.1, 0.6) * w), static_cast<int>(U(0.1, 0.9) * h), static_cast<int>(1.5 * S),
                                static_cast<int>(0.12 * S)),
                  R, cv::FILLED);
    {
        const int px = static_cast<int>(U(0.1, 0.6) * w), py = static_cast<int>(U(0.1, 0.6) * h);
        cv::rectangle(img, cv::Rect(px, py, static_cast<int>(1.4 * S), static_cast<int>(1.0 * S)), R, cv::FILLED);
        for (int k = 0; k < 4; k++)
            cv::circle(img, cv::Point(px + static_cast<int>((0.25 + 0.3 * (k % 3)) * S), py + static_cast<int>(0.5 * S)),
                       static_cast<int>(0.07 * S), cv::Scalar(200, 200, 200), cv::FILLED);
    }
    {
        const double cx = U(0.3, 0.7) * w, cy = U(0.3, 0.7) * h, s = 0.5 * S;
        gate(img, cx, cy, s, 0, R);
        gate(img, cx + 1.3 * s, cy + 0.2 * s, 0.7 * s, 0, R);
        cv::rectangle(img, cv::Rect(static_cast<int>(cx + 0.45 * s), static_cast<int>(cy - 0.05 * s), static_cast<int>(0.5 * s),
                                    static_cast<int>(0.15 * s)),
                      Rd, cv::FILLED);
        gate(img, cx - 1.2 * s, cy, 0.9 * s, 3, Rd);
        // a thin dim ring around a strong blob: a low-fill component the grow closes
        cv::circle(img, cv::Point(static_cast<int>(U(0.2, 0.8) * w), static_cast<int>(U(0.2, 0.8) * h)), static_cast<int>(0.4 * S),
                   Rd, 2);
    }
    for (int k = 0; k < 150; k++)
        cv::circle(img, cv::Point(static_cast<int>(U(0, w)), static_cast<int>(U(0, h))), 1 + static_cast<int>(U(0, 3)), R, cv::FILLED);
    cv::Mat n(h, w, CV_8UC3);
    cv::randn(n, cv::Scalar::all(0), cv::Scalar::all(4));
    cv::add(img, n, img);
    return img;
}

// Masks with every contour situation: random noise at several densities (tangles, one-pixel holes and bridges, diagonal-only
// joins), rings with holes in holes, components in holes, one-pixel lines and dots, pixels on every border.
cv::Mat random_mask(int w, int h, unsigned seed) {
    std::mt19937 rng(seed);
    const auto U = [&rng](double lo, double hi) { return std::uniform_real_distribution<double>(lo, hi)(rng); };
    cv::Mat m = cv::Mat::zeros(h, w, CV_8U);
    const int kind = static_cast<int>(seed % 4);
    if (kind == 0 || kind == 3) {
        cv::Mat r(h, w, CV_8U);
        cv::randu(r, cv::Scalar(0), cv::Scalar(256));
        const double d = kind == 0 ? U(0.05, 0.65) : U(0.4, 0.6);
        cv::threshold(r, m, 255.0 * (1.0 - d), 255, cv::THRESH_BINARY);
    }
    for (int k = 0; k < 40; k++) {
        const cv::Point c(static_cast<int>(U(-5, w + 5)), static_cast<int>(U(-5, h + 5)));
        const int rr = static_cast<int>(U(2, 0.25 * std::min(w, h)));
        switch (k % 5) {
            case 0: cv::circle(m, c, rr, cv::Scalar(255), static_cast<int>(U(1, 6))); break;
            case 1: cv::circle(m, c, rr, cv::Scalar(255), cv::FILLED); cv::circle(m, c, rr / 2, cv::Scalar(0), cv::FILLED);
                    cv::circle(m, c, rr / 4, cv::Scalar(255), cv::FILLED); break;
            case 2: cv::line(m, c, c + cv::Point(static_cast<int>(U(-80, 80)), static_cast<int>(U(-80, 80))), cv::Scalar(255), 1); break;
            case 3: cv::rectangle(m, cv::Rect(c.x, c.y, rr, rr / 2 + 1), cv::Scalar(255), 1); break;
            default: m.at<uint8_t>(std::min(std::max(c.y, 0), h - 1), std::min(std::max(c.x, 0), w - 1)) = 255; break;
        }
    }
    if (kind == 3) {   // a checkerboard patch: diagonal-only connections everywhere
        for (int y = h / 3; y < h / 2; y++)
            for (int x = w / 3; x < w / 2; x++) m.at<uint8_t>(y, x) = ((x + y) & 1) ? 255 : 0;
    }
    m.row(0).setTo(0);
    for (int x = 0; x < w; x += 3) m.at<uint8_t>(0, x) = 255;
    for (int y = 0; y < h; y += 7) m.at<uint8_t>(y, w - 1) = 255;
    return m;
}

bool gpu_ready() { return gv2::gpu::available(); }

// the GPU's components of `m`, through hyst_seg's strong-mask pass (any mask works as the strong mask)
bool comps_of(const cv::Mat& m, double min_area, gv2::gpu::MaskComps& sc) {
    cv::Mat img(m.size(), CV_8UC3, cv::Scalar(10, 10, 10));
    gv2::gpu::HystSegParams p;
    p.dom_margin = 10;
    p.min_r = 80;
    p.num = 10;
    p.close_k = 9;
    p.min_area_px = min_area;
    p.low_fill = 0.6;
    cv::Mat mask;
    bool empty = false;
    gv2::gpu::MaskComps mc;
    if (!gv2::gpu::hyst_seg(m, img, p, nullptr, false, true, mask, empty, &mc, &sc)) return false;
    return sc.ok();
}

const std::vector<cv::Size> kSizes = {{960, 540}, {641, 359}, {1280, 720}};

}  // namespace

// The records: one per 8-connected component (OpenCV's labelling), its first raster pixel, area, box and hole count right.
TEST(V3GpuComps, RecordsAreTheComponents) {
    if (!gpu_ready()) GTEST_SKIP() << gv2::gpu::status();
    for (const cv::Size& s : kSizes)
        for (unsigned seed = 1; seed <= 12; seed++) {
            const cv::Mat m = random_mask(s.width, s.height, seed);
            gv2::gpu::MaskComps sc;
            ASSERT_TRUE(comps_of(m, 100.0, sc)) << s << " seed " << seed;
            cv::Mat lab, st, cen;
            const int n = cv::connectedComponentsWithStats(m, lab, st, cen, 8, CV_32S);
            ASSERT_EQ(sc.n, n - 1) << s << " seed " << seed;
            // OpenCV's contours per component: holes = children of its outer contour
            std::vector<std::vector<cv::Point>> cs;
            std::vector<cv::Vec4i> hi;
            cv::findContours(m, cs, hi, cv::RETR_CCOMP, cv::CHAIN_APPROX_NONE);
            std::map<int, int> holes_at;   // first raster pixel -> holes
            for (size_t i = 0; i < cs.size(); i++) {
                if (hi[i][3] != -1) continue;
                int nh = 0;
                for (int j = hi[i][2]; j != -1; j = hi[static_cast<size_t>(j)][0]) nh++;
                const int l = lab.at<int>(cs[i][0]);
                holes_at[l] = nh;
            }
            int bad = 0;
            for (int k = 0; k < sc.n; k++) {
                const gv2::gpu::CompRec& r = *sc.at(k);
                const int x = r.root % s.width, y = r.root / s.width;
                const int l = lab.at<int>(y, x);
                const bool first = [&] {   // no pixel of l before (x, y) in raster order
                    for (int yy = st.at<int>(l, cv::CC_STAT_TOP); yy <= y; yy++)
                        for (int xx = 0; xx < (yy == y ? x : s.width); xx++)
                            if (lab.at<int>(yy, xx) == l) return false;
                    return true;
                }();
                const bool ok = l > 0 && first && r.area == st.at<int>(l, cv::CC_STAT_AREA) && r.x == st.at<int>(l, cv::CC_STAT_LEFT) &&
                                r.y == st.at<int>(l, cv::CC_STAT_TOP) && r.w == st.at<int>(l, cv::CC_STAT_WIDTH) &&
                                r.h == st.at<int>(l, cv::CC_STAT_HEIGHT) && holes_at.count(l) && r.holes == holes_at[l];
                if (!ok && bad++ < 3) ADD_FAILURE() << s << " seed " << seed << " component at " << x << "," << y;
            }
            EXPECT_EQ(bad, 0);
        }
}

// The contours from the crops are cv::findContours' of the whole mask, index for index: the same hierarchy, every traced
// contour the same points in the same order, and only components below the trace bound left untraced.
TEST(V3GpuComps, ContoursAreFindContours) {
    if (!gpu_ready()) GTEST_SKIP() << gv2::gpu::status();
    const std::shared_ptr<gv2::WorkPool> pool = std::make_shared<gv2::WorkPool>(4);
    long traced = 0, untraced = 0;
    for (const cv::Size& s : kSizes)
        for (unsigned seed = 1; seed <= 16; seed++)
            for (double min_area : {100.0, 4.0}) {
                gv2::gpu::set_zero_copy(seed % 3 == 0 ? 1 : -1);   // the Jetson's mapped path too
                const cv::Mat m = random_mask(s.width, s.height, 100 + seed);
                gv2::gpu::MaskComps sc;
                ASSERT_TRUE(comps_of(m, min_area, sc));
                std::vector<std::vector<cv::Point>> ref, got;
                std::vector<cv::Vec4i> rh, gh;
                std::vector<cv::Rect> small;
                cv::findContours(m, ref, rh, cv::RETR_CCOMP, cv::CHAIN_APPROX_NONE);
                ASSERT_TRUE(gv2::contours_from_gpu_comps(sc, seed % 2 ? pool.get() : nullptr, got, gh, small))
                    << s << " seed " << seed;
                ASSERT_EQ(got.size(), ref.size()) << s << " seed " << seed;
                int bad = 0;
                for (size_t i = 0; i < ref.size(); i++) {
                    bool ok = gh[i] == rh[i];
                    if (got[i].empty()) {
                        untraced++;
                        // an untraced component: its box is below the bound, and its GPU box is the contour's
                        const size_t top = rh[i][3] < 0 ? i : static_cast<size_t>(rh[i][3]);
                        const cv::Rect b = cv::boundingRect(ref[top]);
                        ok = ok && got[top].empty() && small[top] == b &&
                             !(b.width >= 2 && b.height >= 2 && static_cast<double>(b.width - 1) * (b.height - 1) >= min_area);
                    } else {
                        traced++;
                        ok = ok && got[i] == ref[i];
                    }
                    if (!ok && bad++ < 3) ADD_FAILURE() << s << " seed " << seed << " min_area " << min_area << " contour " << i;
                }
                EXPECT_EQ(bad, 0);
            }
    gv2::gpu::set_zero_copy(-1);
    std::printf("%ld contours traced, %ld left untraced\n", traced, untraced);
    EXPECT_GT(traced, 1000);
    EXPECT_GT(untraced, 1000);
}

// The grow (hysteresis_mask) and the segmenter's candidates with v3_gpu_comps: the v3_fast() CPU branch's, byte for byte and field
// for field (the trace and the debug rejections included), with and without the chroma arm, under a frame scope and not.
TEST(V3GpuComps, SegmenterIsTheCpuBranch) {
    if (!gpu_ready()) GTEST_SKIP() << gv2::gpu::status();
    gv2::set_dense_gpu(true);
    gv2::set_v3_fast(true);
    const gv2::MaskConfig mc = mask_config();
    const gv2::RedMask rm(mc);
    long cands = 0, masks = 0, closed = 0;
    for (int zc : {-1, 1})   // the device's own mode, then the Jetson's zero-copy (mapped) path on whatever GPU this is
    for (bool chroma : {false, true}) {
        gv2::gpu::set_zero_copy(zc);
        gv2::SegmentConfig sc;
        sc.chroma_shade = chroma;
        gv2::Segmenter seg(mc, sc);
        seg.set_pool(std::make_shared<gv2::WorkPool>(4));
        gv2::SegmentConfig sc0 = sc;
        sc0.lowfill_close_px = 0;
        gv2::Segmenter seg0(mc, sc0);
        for (const cv::Size& s : kSizes)
            for (unsigned seed = 1; seed <= 10; seed++) {
                const cv::Mat img = scene(s.width, s.height, seed);
                const cv::Mat strong = rm.compute(img);
                for (int scope = 0; scope < 2; scope++)
                    for (bool debug : {false, true}) {
                        std::unique_ptr<gv2::SegFrameScope> fs;
                        if (scope) fs.reset(new gv2::SegFrameScope);
                        gv2::SegmentDebug da, db;
                        gv2::set_v3_gpu_comps(false);
                        cv::Mat ma;
                        const std::vector<gv2::GateCandidate> a = seg.segment_gates(img, debug ? &da : nullptr, strong, nullptr, &ma);
                        gv2::set_v3_gpu_comps(true);
                        ASSERT_TRUE(gv2::v3_gpu_comps());
                        cv::Mat mb;
                        for (int q = 0; q < gv2::PV_N; q++) gv2::prof[q] = 0.0;
                        gv2::prof_on = true;
                        const std::vector<gv2::GateCandidate> b = seg.segment_gates(img, debug ? &db : nullptr, strong, nullptr, &mb);
                        gv2::prof_on = false;
                        // the GPU made it: the CPU's grow (PV_HYST_CC) never ran
                        EXPECT_EQ(gv2::prof[gv2::PV_HYST_CC], 0.0) << s << " seed " << seed << ": the grow ran on the CPU";
                        if (scope == 0 && !debug) {   // the low-fill closes changed this mask (so the GPU's closes were checked)
                            gv2::set_v3_gpu_comps(false);
                            cv::Mat m0;
                            seg0.segment_gates(img, nullptr, strong, nullptr, &m0);
                            gv2::set_v3_gpu_comps(true);
                            closed += cv::countNonZero(m0 != ma) > 0;
                        }
                        ASSERT_EQ(ma.size(), mb.size());
                        EXPECT_EQ(cv::countNonZero(ma != mb), 0) << s << " seed " << seed << " chroma " << chroma;
                        masks++;
                        ASSERT_EQ(a.size(), b.size()) << s << " seed " << seed << " chroma " << chroma;
                        for (size_t i = 0; i < a.size(); i++) {
                            const gv2::GateCandidate &x = a[i], &y = b[i];
                            const bool same = x.cid == y.cid && x.outer_pts == y.outer_pts && x.outer_all_pts == y.outer_all_pts &&
                                              x.hole_pts == y.hole_pts && std::memcmp(x.bbox, y.bbox, sizeof(x.bbox)) == 0 &&
                                              x.area_px == y.area_px && x.hole_area_px == y.hole_area_px && x.clipped == y.clipped &&
                                              x.opening_ok == y.opening_ok && x.est_outer_side_px == y.est_outer_side_px &&
                                              x.split_from == y.split_from && x.merged_junk == y.merged_junk &&
                                              cv::countNonZero(x.mask != y.mask) == 0 && x.trace == y.trace &&
                                              x.nested_in == y.nested_in && x.occluded_sides == y.occluded_sides &&
                                              x.carved == y.carved && x.stacked_half == y.stacked_half;
                            EXPECT_TRUE(same) << s << " seed " << seed << " chroma " << chroma << " candidate " << i;
                            // its mask (a recycled canvas, segment_v2.cpp CanvasAllocator) is zero outside its bbox
                            cv::Mat outside = y.mask.clone();
                            outside(cv::Rect(y.bbox[0], y.bbox[1], y.bbox[2] - y.bbox[0], y.bbox[3] - y.bbox[1])).setTo(0);
                            EXPECT_EQ(cv::countNonZero(outside), 0) << s << " seed " << seed << " candidate " << i;
                        }
                        EXPECT_TRUE(da.rejected == db.rejected) << s << " seed " << seed;
                        cands += static_cast<long>(b.size());
                    }
            }
    }
    gv2::set_v3_gpu_comps(true);
    gv2::set_v3_fast(false);
    gv2::gpu::set_zero_copy(-1);
    std::printf("%ld masks (%ld changed by the low-fill closes), %ld candidates identical\n", masks, closed, cands);
    EXPECT_GT(cands, 1000);
    EXPECT_GT(closed, 10);
}
