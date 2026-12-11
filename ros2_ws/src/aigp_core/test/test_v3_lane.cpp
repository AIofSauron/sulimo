// The classical lane's speedups (FrameV1pV2::classical_part): the exact CPU ones against the code they replace, and
// its GPU stage (native/detector_v2/cuda/lane_cuda.hpp, v3_fast() only) against the CPU:
//   * partial_lines' run labelling (observe.cpp run_cc) reproduces cv::connectedComponentsWithStats (its own once-per-
//     process check passed);
//   * partial_dim's dim-red table (frame_v2.cpp partial_dim_pixels) is the per-pixel formula on all 2^24 colours;
//   * the red mask's chroma hysteresis by runs (detect.cpp hysteresis) is the original (hysteresis_reference);
//   * the GPU edge distance transform is the CPU's (gn::edge_dt, chamfer.cpp) bit for bit, on synthetic masks of several
//     sizes, with mapped (zero-copy) planes and with copies; the GPU blurs are cv::GaussianBlur's to FP32 rounding (and
//     the test says whether they are bit for bit);
//   * a timing line per kernel at 960x540 (this machine, all SMs) for the report.
// The GPU cases are skipped (GTEST_SKIP) where the build has no CUDA or no device came up.
//
//   colcon test --packages-select aigp_core   (or build/aigp_core/test_v3_lane)
#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include "detector/gate_core.hpp"
#include "detector_v2/cuda/lane_cuda.hpp"
#include "detector_v2/frame_v2.hpp"

namespace {

TEST(LaneExact, RunLabellingIsOpenCVs) { EXPECT_TRUE(gn::run_cc_active()); }

// the chroma hysteresis by runs (detect.cpp hysteresis) against the original (OpenCV's labels and a pixel flood):
// random seed / permissive masks with blobs, rings, lines, diagonal-only contacts, specks, border-touching shapes,
// big envelopes (the reference's connectedComponents branch) and empty / full masks; the output byte for byte
TEST(LaneExact, HysteresisByRunsIsTheReference) {
    const gn::Core core{gn::Config()};
    const cv::Size sizes[5] = {{960, 540}, {211, 97}, {37, 300}, {300, 240}, {1, 1}};
    cv::RNG rng(77031);
    int n = 0;
    for (const cv::Size& sz : sizes)
        for (int pass = 0; pass < 12; pass++) {
            cv::Mat seed(sz, CV_8U, cv::Scalar(0)), perm(sz, CV_8U, cv::Scalar(0));
            const int nshape = pass == 0 ? 0 : 6 + 4 * pass;
            for (int k = 0; k < nshape; k++) {
                cv::Mat& m = (k % 3 == 0) ? seed : perm;
                const cv::Point p(rng.uniform(-20, sz.width + 20), rng.uniform(-20, sz.height + 20));
                const int r = rng.uniform(1, std::max(2, std::max(sz.width, sz.height) / 3));
                switch (k % 5) {
                    case 0: cv::circle(m, p, r, cv::Scalar(255), rng.uniform(1, 9)); break;
                    case 1: cv::rectangle(m, cv::Rect(p.x, p.y, r, r / 3 + 1), cv::Scalar(255), -1); break;
                    case 2: cv::line(m, p, cv::Point(rng.uniform(0, sz.width), rng.uniform(0, sz.height)), cv::Scalar(255), 1); break;
                    case 3: cv::circle(m, p, r, cv::Scalar(255), -1); break;
                    default: cv::ellipse(m, p, cv::Size(r, r / 4 + 1), rng.uniform(0, 180), 0, 360, cv::Scalar(255), 2);
                }
            }
            for (int k = 0; k < 60 && sz.width > 2 && sz.height > 2; k++) {   // specks and diagonal-only contacts
                cv::Mat& m = (k & 1) ? seed : perm;
                const int x = rng.uniform(1, sz.width - 1), y = rng.uniform(1, sz.height - 1);
                m.at<uint8_t>(y, x) = 255;
                m.at<uint8_t>(y - 1, x - 1) = 255;
                m.at<uint8_t>(y - 1, x) = 0;
                m.at<uint8_t>(y, x - 1) = 0;
            }
            if (pass == 11) perm.setTo(255);
            if (pass % 4 == 1) cv::bitwise_or(perm, seed, perm);   // the real masks: perm contains the seed
            cv::Mat a = seed.clone(), b = seed.clone();
            core.hysteresis(a, perm);
            core.hysteresis_reference(b, perm);
            ASSERT_EQ(cv::countNonZero(a != b), 0) << sz << " pass " << pass;
            n++;
        }
    // the red mask's own stages on synthetic frames (red rings on noise)
    for (unsigned s = 1; s <= 6; s++) {
        cv::Mat img(540, 960, CV_8UC3);
        cv::randu(img, cv::Scalar(0, 0, 0), cv::Scalar(140, 140, 255));
        for (int k = 0; k < 5; k++)
            cv::circle(img, cv::Point(rng.uniform(0, 960), rng.uniform(0, 540)), rng.uniform(10, 250),
                       cv::Scalar(rng.uniform(0, 60), rng.uniform(0, 60), rng.uniform(120, 256)), rng.uniform(3, 30));
        cv::Mat seed, perm;
        core.red_gate_mask_stage(img, seed, perm);
        if (perm.empty()) continue;
        cv::Mat a = seed.clone(), b = seed.clone();
        core.hysteresis(a, perm);
        core.hysteresis_reference(b, perm);
        ASSERT_EQ(cv::countNonZero(a != b), 0) << "frame " << s;
        n++;
    }
    EXPECT_GE(n, 60);
}

// the formula partial_dim used per pixel before the table (frame_v2.cpp, 5ed72640)
TEST(LaneExact, PartialDimTableIsTheFormula) {
    gv2::FrameConfig fc;
    for (int variant = 0; variant < 3; variant++) {
        if (variant == 1) {
            fc.partial_dim_r_min = 20.5;
            fc.partial_dim_dom_min = 11.999;
            fc.partial_dim_frac = 0.3333333333333333;
        } else if (variant == 2) {
            fc.partial_dim_r_min = 0;
            fc.partial_dim_dom_min = -3;
            fc.partial_dim_frac = 0.0;
        }
        // every colour once: a 4096 x 4096 image, b = low byte, g = middle, r = high; the strong mask on a pattern
        cv::Mat img(4096, 4096, CV_8UC3), strong(4096, 4096, CV_8U), out;
        for (int y = 0; y < 4096; y++) {
            uint8_t* p = img.ptr<uint8_t>(y);
            uint8_t* s = strong.ptr<uint8_t>(y);
            for (int x = 0; x < 4096; x++) {
                const unsigned v = static_cast<unsigned>(y) * 4096u + static_cast<unsigned>(x);
                p[3 * x] = static_cast<uint8_t>(v & 255u);
                p[3 * x + 1] = static_cast<uint8_t>((v >> 8) & 255u);
                p[3 * x + 2] = static_cast<uint8_t>((v >> 16) & 255u);
                s[x] = ((x ^ y) % 7 == 0) ? 255 : 0;
            }
        }
        gv2::partial_dim_pixels(img, strong, fc, out);
        long bad = 0;
        for (int y = 0; y < 4096; y++) {
            const uint8_t* p = img.ptr<uint8_t>(y);
            const uint8_t* s = strong.ptr<uint8_t>(y);
            const uint8_t* o = out.ptr<uint8_t>(y);
            for (int x = 0; x < 4096; x++) {
                const int b = p[3 * x], g = p[3 * x + 1], r = p[3 * x + 2];
                const int dom = r - std::max(g, b);
                const bool dim = r >= fc.partial_dim_r_min && dom >= fc.partial_dim_dom_min &&
                                 static_cast<double>(dom) >= fc.partial_dim_frac * static_cast<double>(r);
                bad += o[x] != static_cast<uint8_t>(s[x] | (dim ? 255 : 0));
            }
        }
        EXPECT_EQ(bad, 0) << "variant " << variant;
    }
}

// gn::FrameCache::inner_frame_mask (2026-11-18): _inner_opening_corners read off the frame's own mask cropped, not a second red
// mask of the image crop. A gate ring alone in its padded box (rotated, of many sizes, specks of red elsewhere) gives the crop's
// own answer exactly: the two masks differ only next to the crop's edges, where nothing red is here.
TEST(LaneExact, InnerCornersFromTheFrameMask) {
    const gn::Core core{gn::Config()};
    int n = 0;
    std::mt19937 rng(4417);
    for (int k = 0; k < 24; k++) {
        cv::Mat img(540, 960, CV_8UC3, cv::Scalar(90, 100, 95));
        const float side = 60.0f + 13.0f * static_cast<float>(k);
        const cv::Point2f c(200.0f + 23.0f * static_cast<float>(k), 270.0f + static_cast<float>(k % 5) * 7.0f - 14.0f);
        const float ang = 4.0f * static_cast<float>(k % 7);
        cv::Point2f po[4], pi[4];
        cv::RotatedRect(c, cv::Size2f(side, side), ang).points(po);
        cv::RotatedRect(c, cv::Size2f(0.62f * side, 0.62f * side), ang).points(pi);
        std::vector<cv::Point> vo, vi;
        for (int t = 0; t < 4; t++) {
            vo.emplace_back(cvRound(po[t].x), cvRound(po[t].y));
            vi.emplace_back(cvRound(pi[t].x), cvRound(pi[t].y));
        }
        cv::fillConvexPoly(img, vo, cv::Scalar(35, 30, 205));
        cv::fillConvexPoly(img, vi, cv::Scalar(90, 100, 95));
        for (int q = 0; q < 12; q++) {                    // specks of red away from the ring's box
            const int x = static_cast<int>(rng() % 60u), y = static_cast<int>(rng() % 530u);
            cv::circle(img, {k % 2 ? x : 959 - x, y}, 2, cv::Scalar(30, 30, 210), -1);
        }
        const cv::Rect br = cv::boundingRect(vo);
        const cv::Mat fm = core.red_gate_mask(img);
        double a[8], b[8];
        const double x1 = br.x, y1 = br.y, x2 = br.x + br.width, y2 = br.y + br.height;
        const bool ga = core.inner_opening_corners(img, x1, y1, x2, y2, 0.15, 100.0, a);
        const bool gb = core.inner_opening_corners(img, x1, y1, x2, y2, 0.15, 100.0, b, &fm);
        ASSERT_EQ(ga, gb) << "ring " << k;
        if (!ga) continue;
        n++;
        for (int j = 0; j < 8; j++) EXPECT_EQ(a[j], b[j]) << "ring " << k << " value " << j;
    }
    EXPECT_GE(n, 20) << "the rings must give corners";
}

// masks with what the chamfer sees: clipped rings through the borders, nested rings, specks, lines, an empty and a
// full mask
cv::Mat ring_mask(int w, int h, unsigned seed, int kind) {
    cv::Mat m(h, w, CV_8U, cv::Scalar(0));
    if (kind == 1) return m;                          // no edge pixel anywhere: every value DMAX
    if (kind == 2) return cv::Mat(h, w, CV_8U, cv::Scalar(255));
    std::mt19937 rng(seed);
    for (int k = 0; k < 7; k++) {
        const int cx = static_cast<int>(rng() % static_cast<unsigned>(w + 100)) - 50;
        const int cy = static_cast<int>(rng() % static_cast<unsigned>(h + 100)) - 50;
        const int r = 5 + static_cast<int>(rng() % static_cast<unsigned>(std::max(6, std::min(w, h))));
        const int t = 2 + static_cast<int>(rng() % 40u);
        if (k % 3 == 2) cv::rectangle(m, cv::Rect(cx - r, cy - r / 2, r, r / 2 + 3), cv::Scalar(255), t);
        else cv::circle(m, {cx, cy}, r, cv::Scalar(255), t);
    }
    for (int k = 0; k < 30; k++)
        m.at<uint8_t>(static_cast<int>(rng() % static_cast<unsigned>(h)), static_cast<int>(rng() % static_cast<unsigned>(w))) = 255;
    cv::line(m, {0, h - 1}, {w - 1, 0}, cv::Scalar(255), 1);
    return m;
}

class LaneGpu : public ::testing::TestWithParam<int> {
protected:
    void SetUp() override {
        if (!gv2::gpu::lane_available()) GTEST_SKIP() << gv2::gpu::lane_status();
        gv2::gpu::lane_set_zero_copy(GetParam());
    }
    void TearDown() override { gv2::gpu::lane_set_zero_copy(-1); }
};

const std::vector<double> kSig = {6.0, 2.0, 0.0};   // gate_prior._BLUR_SCHEDULE
const std::vector<int> kKs = {37, 13, 0};          // chamfer.cpp LazyBlur: 2 * round(3 sigma) + 1

TEST_P(LaneGpu, DistanceTransformIsTheCpus) {
    const cv::Size sizes[5] = {{960, 540}, {211, 97}, {37, 300}, {1024, 1024}, {640, 360}};
    gv2::gpu::ChamferMaps maps;
    int n = 0;
    for (const cv::Size& sz : sizes)
        for (int kind = 0; kind < 3; kind++)
            for (unsigned seed = 1; seed <= (kind == 0 ? 4u : 1u); seed++) {
                const cv::Mat m = ring_mask(sz.width, sz.height, seed * 7919u + static_cast<unsigned>(sz.width), kind);
                cv::Mat ref, ref_cv;
                gn::edge_dt(m, ref, true);
                gn::edge_dt(m, ref_cv, false);
                ASSERT_EQ(std::memcmp(ref.data, ref_cv.data, ref.total() * 4), 0) << "the CPU's fast and OpenCV transforms";
                ASSERT_TRUE(maps.launch(m, cv::Rect(0, 0, m.cols, m.rows), kSig, kKs)) << gv2::gpu::lane_status();
                EXPECT_EQ(maps.pending(), static_cast<const void*>(m.data));
                cv::Mat dt;
                std::vector<cv::Mat> blur;
                ASSERT_TRUE(maps.fetch(dt, blur));
                ASSERT_EQ(dt.size(), m.size());
                ASSERT_EQ(dt.type(), CV_32F);
                long bad = 0;
                for (int y = 0; y < m.rows; y++) bad += std::memcmp(dt.ptr(y), ref.ptr(y), 4 * static_cast<size_t>(m.cols)) != 0;
                EXPECT_EQ(bad, 0) << sz << " kind " << kind << " seed " << seed << ": rows differing";
                ASSERT_EQ(blur.size(), kSig.size());
                EXPECT_TRUE(blur[2].empty());
                n++;
            }
    EXPECT_EQ(n, 5 * 6);
}

TEST_P(LaneGpu, BlursAreGaussianBlurs) {
    gv2::gpu::ChamferMaps maps;
    double worst_rel = 0.0;
    long px = 0, exact_px = 0;
    for (unsigned seed = 1; seed <= 4; seed++) {
        const cv::Mat m = ring_mask(960, 540, seed, 0);
        // the whole frame, then a rectangle through the top-left corner and one inside (the blur's values there are the
        // whole frame's)
        const cv::Rect rois[3] = {cv::Rect(0, 0, 960, 540), cv::Rect(-20, -30, 300, 200), cv::Rect(401, 133, 77, 251)};
        const cv::Rect roi = rois[seed % 3];
        ASSERT_TRUE(maps.launch(m, roi, kSig, kKs));
        cv::Mat dt;
        std::vector<cv::Mat> blur;
        cv::Rect valid;
        ASSERT_TRUE(maps.fetch(dt, blur, &valid));
        EXPECT_EQ(valid, roi & cv::Rect(0, 0, 960, 540));
        cv::Mat ref_dt;
        gn::edge_dt(m, ref_dt, true);
        for (int b = 0; b < 2; b++) {
            cv::Mat ref;
            cv::GaussianBlur(ref_dt, ref, cv::Size(kKs[b], kKs[b]), kSig[b]);
            for (int y = valid.y; y < valid.y + valid.height; y++) {
                const float* g = blur[b].ptr<float>(y);
                const float* r = ref.ptr<float>(y);
                for (int x = valid.x; x < valid.x + valid.width; x++) {
                    const double d = std::fabs(static_cast<double>(g[x]) - r[x]);
                    worst_rel = std::max(worst_rel, d / std::max(1.0, std::fabs(static_cast<double>(r[x]))));
                    exact_px += g[x] == r[x];
                    px++;
                }
            }
        }
    }
    std::printf("lane blur vs cv::GaussianBlur: %ld of %ld pixels bit-identical, worst relative difference %.3g\n", exact_px,
                px, worst_rel);
    EXPECT_LE(worst_rel, 1e-5);
}

// launch() in its halves (the classical lane's prefetch): the transform queued alone, the blurs later, the same maps;
// blurs with no transform queued, or a second set on one transform, decline; a transform never followed is dropped.
TEST_P(LaneGpu, SplitLaunchIsTheLaunch) {
    gv2::gpu::ChamferMaps one, two;
    const cv::Rect roi(150, 90, 400, 300);
    EXPECT_FALSE(two.launch_blurs(roi, kSig, kKs));
    for (unsigned seed = 1; seed <= 3; seed++) {
        const cv::Mat m = ring_mask(960, 540, seed, 0), other = ring_mask(960, 540, seed + 100, 1);
        ASSERT_TRUE(one.launch(m, roi, kSig, kKs));
        cv::Mat dt1, dt2;
        std::vector<cv::Mat> b1, b2;
        ASSERT_TRUE(one.fetch(dt1, b1));
        dt1 = dt1.clone();
        for (cv::Mat& b : b1) b = b.clone();
        ASSERT_TRUE(two.launch_transform(other));   // a prefetch never used: replaced by the next transform
        EXPECT_EQ(two.transform_pending(), static_cast<const void*>(other.data));
        ASSERT_TRUE(two.launch_transform(m));
        EXPECT_EQ(two.transform_pending(), static_cast<const void*>(m.data));
        EXPECT_EQ(two.pending(), nullptr);
        ASSERT_TRUE(two.launch_blurs(roi, kSig, kKs));
        EXPECT_EQ(two.transform_pending(), nullptr);
        EXPECT_EQ(two.pending(), static_cast<const void*>(m.data));
        EXPECT_FALSE(two.launch_blurs(roi, kSig, kKs));   // declines, and drops the pending launch
        ASSERT_FALSE(two.fetch(dt2, b2));
        ASSERT_TRUE(two.launch_transform(m));
        ASSERT_TRUE(two.launch_blurs(roi, kSig, kKs));
        ASSERT_TRUE(two.fetch(dt2, b2));
        long bad = 0;
        for (int y = 0; y < m.rows; y++) bad += std::memcmp(dt1.ptr(y), dt2.ptr(y), 4 * static_cast<size_t>(m.cols)) != 0;
        for (int b = 0; b < 2; b++)
            for (int y = roi.y; y < roi.y + roi.height; y++)
                bad += std::memcmp(b1[b].ptr<float>(y) + roi.x, b2[b].ptr<float>(y) + roi.x, 4 * static_cast<size_t>(roi.width)) != 0;
        EXPECT_EQ(bad, 0) << "seed " << seed;
    }
}

// ChamferMaps::launch_reblur (a frame's later refinement, 2026-11-18): the fetched transform's blurs again over a larger
// rectangle, into the same planes: the dt untouched, the blurs inside it those of a fresh launch over it, bit for bit; refused
// for another mask, with a launch pending, or after a new transform
TEST_P(LaneGpu, ReblurIsAFreshLaunch) {
    gv2::gpu::ChamferMaps one, two;
    const cv::Rect a(150, 90, 300, 200), big(60, 40, 820, 460);
    for (unsigned seed = 1; seed <= 3; seed++) {
        const cv::Mat m = ring_mask(960, 540, seed, 0), other = ring_mask(960, 540, seed + 100, 0);
        EXPECT_FALSE(one.launch_reblur(m, big, kSig, kKs)) << "nothing fetched yet";
        ASSERT_TRUE(one.launch(m, a, kSig, kKs));
        EXPECT_FALSE(one.launch_reblur(m, big, kSig, kKs)) << "a launch pending";
        cv::Mat dt1, dt1b, dt2;
        std::vector<cv::Mat> b1, b1b, b2;
        cv::Rect v1, v1b, v2;
        ASSERT_TRUE(one.fetch(dt1, b1, &v1));
        const cv::Mat dt_before = dt1.clone();
        EXPECT_FALSE(one.launch_reblur(other, big, kSig, kKs)) << "another mask";
        ASSERT_TRUE(one.launch_reblur(m, big, kSig, kKs));
        ASSERT_TRUE(one.fetch(dt1b, b1b, &v1b));
        EXPECT_EQ(v1b, big);
        EXPECT_EQ(b1b[0].data, b1[0].data) << "the same planes";
        ASSERT_TRUE(two.launch(m, big, kSig, kKs));
        ASSERT_TRUE(two.fetch(dt2, b2, &v2));
        long bad = 0;
        for (int y = 0; y < m.rows; y++) bad += std::memcmp(dt_before.ptr(y), dt1b.ptr(y), 4 * static_cast<size_t>(m.cols)) != 0;
        for (int b = 0; b < 2; b++)
            for (int y = big.y; y < big.y + big.height; y++)
                bad += std::memcmp(b1b[b].ptr<float>(y) + big.x, b2[b].ptr<float>(y) + big.x, 4 * static_cast<size_t>(big.width)) != 0;
        EXPECT_EQ(bad, 0) << "seed " << seed;
        ASSERT_TRUE(one.launch_transform(other));
        EXPECT_FALSE(one.launch_reblur(m, big, kSig, kKs)) << "a transform since";
        ASSERT_TRUE(one.launch_blurs(a, kSig, kKs));
        ASSERT_TRUE(one.fetch(dt1, b1));
    }
}

TEST_P(LaneGpu, Timings) {
    gv2::gpu::ChamferMaps maps;
    const cv::Mat m = ring_mask(960, 540, 3, 0);
    cv::Mat dt;
    std::vector<cv::Mat> blur;
    const cv::Rect full(0, 0, 960, 540);
    for (int i = 0; i < 5; i++) {                        // warm
        ASSERT_TRUE(maps.launch(m, full, kSig, kKs));
        ASSERT_TRUE(maps.fetch(dt, blur));
    }
    const char* names[] = {"edge+columns", "rows", "diagonal", "anti-diagonal+float", "blur6 rows", "blur6 cols",
                           "blur2 rows", "blur2 cols"};
    // in flight (repeat 1: the host's launch gaps included), then with each kernel 10 times back to back (the GPU's
    // own time), over the whole frame and over a 300 x 240 rectangle (a refinement's typical blur area)
    for (const int rep : {1, 10})
        for (const cv::Rect roi : {full, cv::Rect(330, 150, 300, 240)}) {
            double s0[gv2::gpu::kLaneStages], s1[gv2::gpu::kLaneStages];
            unsigned long long l0 = 0, l1 = 0, c0 = 0, c1 = 0;
            double k0 = 0, k1 = 0, w0 = 0, w1 = 0;
            gv2::gpu::lane_set_kernel_repeat(rep);
            gv2::gpu::lane_set_profile(true);
            gv2::gpu::lane_stage_ms(s0, &l0);
            gv2::gpu::lane_kernel_time(&k0, &c0, &w0);
            std::vector<double> wall;
            for (int i = 0; i < 30; i++) {
                const auto t0 = std::chrono::steady_clock::now();
                ASSERT_TRUE(maps.launch(m, roi, kSig, kKs));
                ASSERT_TRUE(maps.fetch(dt, blur));
                wall.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            }
            gv2::gpu::lane_set_profile(false);
            gv2::gpu::lane_set_kernel_repeat(1);
            gv2::gpu::lane_stage_ms(s1, &l1);
            gv2::gpu::lane_kernel_time(&k1, &c1, &w1);
            std::sort(wall.begin(), wall.end());
            const double nl = static_cast<double>(std::max(1ull, l1 - l0));
            std::printf("lane gpu timing 960x540 (%s, repeat %d, blur %dx%d): launch+fetch wall median %.3f ms, kernels %.3f ms\n",
                        GetParam() ? "zero-copy" : "copies", rep, roi.width, roi.height, wall[wall.size() / 2],
                        (k1 - k0) / static_cast<double>(c1 - c0));
            for (int i = 0; i < 8; i++) std::printf("    %-22s %.4f ms\n", names[i], (s1[i] - s0[i]) / nl);
        }
    SUCCEED();
}

INSTANTIATE_TEST_SUITE_P(Io, LaneGpu, ::testing::Values(0, 1), [](const ::testing::TestParamInfo<int>& i) {
    return i.param ? std::string("ZeroCopy") : std::string("Copies");
});

}  // namespace
