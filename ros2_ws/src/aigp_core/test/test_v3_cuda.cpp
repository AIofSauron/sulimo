// V3's GPU stages (native/detector_v2/cuda/mask_cuda.hpp, the v3_cuda switch) against the CPU, byte for byte: the strong
// mask (RedMask), the flown hysteresis mask, DET_V3_SEG_CHROMA's chroma test at full and half resolution and its
// hysteresis mask (given the chroma pixels, and computing them), and the red dominance. Then the frame binding: one image
// copy per bound frame however many stages read it, a nested bind of another image copied again, nothing reused outside a
// bind. The corner refiner's edge passes (refine_edges) against edge_crossings edge by edge, and a candidate's extraction with
// its GPU plan against the extraction alone. Prints each GPU entry point's wall time (this machine, all SMs) for docs/runbooks/fly-v3.md's table.
// Skipped (GTEST_SKIP) where the build has no CUDA or no device came up.
//
//   colcon test --packages-select aigp_core   (or build/aigp_core/test_v3_cuda)
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <memory>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include "detector_v2/corners_internal.hpp"
#include "detector_v2/cuda/mask_cuda.hpp"
#include "detector_v2/gate_v2_core.hpp"
#include "detector_v2/threads_v2.hpp"

namespace {

using gv2::MaskConfig;
using gv2::SegmentConfig;

MaskConfig mask_config(bool ones) {
    MaskConfig m;
    gv2::HsvRange6 a{{0, 70, 120}, {10, 255, 255}}, b{{165, 70, 120}, {180, 255, 255}};
    m.bright_ranges = {a, b};
    m.c2bloom = true;
    if (ones) {
        m.k5 = cv::Mat::ones(5, 5, CV_8U);
    } else {
        m.k5 = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5));   // the general (non-separable) kernel path
    }
    return m;
}

SegmentConfig seg_config(bool chroma) {
    SegmentConfig s;
    s.chroma_shade = chroma;
    return s;
}

// A frame with what the tests need on it: red rings (strong), dim and shaded red around them (weak, chroma), clipped
// yellow-orange and white (bright, blown), and noise everywhere so that every threshold is crossed somewhere.
cv::Mat frame(int w, int h, unsigned seed) {
    std::mt19937 rng(seed);
    cv::Mat img(h, w, CV_8UC3);
    cv::randu(img, cv::Scalar::all(0), cv::Scalar::all(110));
    for (int k = 0; k < 6; k++) {
        const int cx = static_cast<int>(rng() % static_cast<unsigned>(w)), cy = static_cast<int>(rng() % static_cast<unsigned>(h));
        const int r = 20 + static_cast<int>(rng() % 120u);
        const int R = 90 + static_cast<int>(rng() % 166u), G = static_cast<int>(rng() % 90u), B = static_cast<int>(rng() % 90u);
        cv::circle(img, {cx, cy}, r, cv::Scalar(B, G, R), 6 + static_cast<int>(rng() % 20u));
        cv::circle(img, {cx, cy}, r + 14, cv::Scalar(B / 2 + 20, G / 2 + 20, R / 2 + 30), 5);   // the shaded edge
    }
    cv::rectangle(img, {w / 10, h / 10, w / 8, h / 8}, cv::Scalar(90, 200, 255), cv::FILLED);   // clipped warm
    cv::rectangle(img, {w / 2, h / 2, w / 12, h / 12}, cv::Scalar(250, 250, 250), cv::FILLED);  // blown white
    cv::Mat n(h, w, CV_8UC3);
    cv::randn(n, cv::Scalar::all(0), cv::Scalar::all(12));
    cv::add(img, n, img);
    return img;
}

bool same(const cv::Mat& a, const cv::Mat& b) {
    if (a.size() != b.size() || a.type() != b.type()) return false;
    if (a.empty()) return true;
    const size_t rb = static_cast<size_t>(a.cols) * a.elemSize();
    for (int y = 0; y < a.rows; y++)
        if (std::memcmp(a.ptr(y), b.ptr(y), rb) != 0) return false;
    return true;
}

int nonzero(const cv::Mat& m) { return m.empty() ? 0 : cv::countNonZero(m.reshape(1)); }

// every test twice: 0 the copy path (device memory, pinned staging: a discrete GPU's), 1 the zero-copy path (outputs written in
// place in mapped host memory: the Jetson's), forced here so that a laptop exercises both
struct Gpu : ::testing::TestWithParam<int> {
    void SetUp() override {
        gv2::set_dense_gpu(true);
        if (!gv2::dense_gpu()) GTEST_SKIP() << "no GPU stage in this build: " << gv2::dense_gpu_status();
        gv2::gpu::set_zero_copy(GetParam());
        ASSERT_EQ(gv2::gpu::zero_copy(), GetParam() == 1);
    }
    void TearDown() override {
        gv2::set_dense_gpu(true);
        gv2::gpu::set_zero_copy(-1);
    }
};

// cpu() / gpu(): the same call with the switch off / on
template <class F>
auto cpu(F f) {
    gv2::set_dense_gpu(false);
    auto r = f();
    gv2::set_dense_gpu(true);
    return r;
}

const std::vector<cv::Size> kSizes = {{960, 540}, {641, 359}, {1920, 1080}};

TEST_P(Gpu, StrongMaskIsTheCpus) {
    for (bool ones : {true, false}) {
        const gv2::RedMask rm(mask_config(ones));
        for (const cv::Size& s : kSizes)
            for (unsigned seed = 1; seed <= 3; seed++) {
                const cv::Mat img = frame(s.width, s.height, seed);
                const cv::Mat c = cpu([&] { return rm.compute(img); });
                const cv::Mat g = rm.compute(img);
                ASSERT_GT(nonzero(c), 100);
                EXPECT_TRUE(same(c, g)) << s << " seed " << seed << " ones " << ones;
            }
    }
}

// A frame for the strong mask's hysteresis flood (red_gate_mask_hyst): seed-red blobs (R - max(G, B) >= 0.35 R) at the ends of
// perm-only paths (R - max(G, B) >= 30 but under the chroma bar) -- spirals and zigzags that need many sweeps, paths that leave
// and re-enter the seed's envelope, long thin seeds whose envelope is wide, and perm speckle -- on a dark ground.
cv::Mat flood_frame(int w, int h, unsigned seed) {
    std::mt19937 rng(seed);
    cv::Mat img(h, w, CV_8UC3, cv::Scalar(40, 40, 40));
    const cv::Scalar seed_c(40, 40, 210), perm_c(150, 150, 205);
    auto U = [&](int n) { return static_cast<int>(rng() % static_cast<unsigned>(std::max(n, 1))); };
    for (int k = 0; k < 4; k++) {                           // spirals from a seed blob
        const cv::Point c(U(w), U(h));
        std::vector<cv::Point> pts;
        for (double t = 0; t < 40.0; t += 0.05) {
            const double r = 4.0 + 3.0 * t;
            pts.emplace_back(c.x + static_cast<int>(r * std::cos(t)), c.y + static_cast<int>(r * std::sin(t)));
        }
        cv::polylines(img, pts, false, perm_c, 2);
        cv::circle(img, c, 5, seed_c, cv::FILLED);
    }
    for (int k = 0; k < 6; k++) {                           // zigzags (down and up: many sweeps)
        const int x0 = U(w), y0 = U(h);
        std::vector<cv::Point> pts;
        for (int i = 0; i < 12; i++) pts.emplace_back(x0 + 9 * i, (i % 2) ? y0 + 120 : y0);
        cv::polylines(img, pts, false, perm_c, 3);
        cv::circle(img, pts.back(), 4, seed_c, cv::FILLED);
    }
    for (int k = 0; k < 8; k++) {                           // thin seeds (wide envelopes) with perm loops leaving them
        const cv::Point a(U(w), U(h)), b(a.x + 30 + U(200), a.y + U(8));
        cv::line(img, a, b, seed_c, 3);
        cv::ellipse(img, {(a.x + b.x) / 2, a.y + 40}, {60 + U(100), 50}, 0, 0, 360, perm_c, 2);
        cv::line(img, a, {a.x, a.y + 40}, perm_c, 2);
    }
    for (int k = 0; k < 3000; k++) img.at<cv::Vec3b>(U(h), U(w)) = cv::Vec3b(150, 150, 205);   // perm speckle
    for (int k = 0; k < 300; k++) cv::circle(img, {U(w), U(h)}, 1, seed_c, cv::FILLED);           // tiny seeds
    return img;
}

// The strong mask's chroma hysteresis on the GPU (red_gate_mask_hyst, v3_gpu_mask_hyst) against the CPU's (gn::Core::hysteresis)
// byte for byte, in one GPU call: the test frames and the flood frames (spirals, zigzags, envelopes the perm leaves). A 1920 px
// frame whose envelopes pass the label arena is refused (the CPU path then, the same bytes).
TEST_P(Gpu, StrongHysteresisOnGpu) {
    gv2::set_v3_fast(true);
    gv2::set_v3_gpu_mask_hyst(true);
    ASSERT_TRUE(gv2::v3_gpu_mask_hyst());
    const gv2::RedMask rm(mask_config(true));
    int n_gpu = 0;
    for (const cv::Size& s : kSizes)
        for (unsigned seed = 61; seed <= 66; seed++) {
            const cv::Mat img = seed <= 63 ? frame(s.width, s.height, seed) : flood_frame(s.width, s.height, seed);
            const cv::Mat c = cpu([&] { return rm.compute(img); });
            ASSERT_GT(nonzero(c), 100);
            unsigned long long n0 = 0, n1 = 0;
            const unsigned long long d0 = gv2::gpu::mask_hyst_done();
            gv2::gpu::kernel_time(nullptr, &n0);
            const cv::Mat g = rm.compute(img);
            gv2::gpu::kernel_time(nullptr, &n1);
            const bool on_gpu = gv2::gpu::mask_hyst_done() == d0 + 1;
            if (on_gpu) EXPECT_EQ(n1 - n0, 1u) << "one GPU call";
            if (s.width <= 1024) EXPECT_TRUE(on_gpu) << s << " seed " << seed << ": the hysteresis on the GPU";
            EXPECT_TRUE(same(c, g)) << s << " seed " << seed << " cpu " << nonzero(c) << " gpu " << nonzero(g);
            n_gpu += on_gpu;
        }
    gv2::set_v3_fast(false);
    EXPECT_GE(n_gpu, 12);
}

TEST_P(Gpu, HysteresisAndChromaAreTheCpus) {
    const MaskConfig mc = mask_config(true);
    const gv2::Segmenter flown(mc, seg_config(false)), chroma(mc, seg_config(true));
    const gv2::RedMask rm(mc);
    for (const cv::Size& s : kSizes)
        for (unsigned seed = 1; seed <= 3; seed++) {
            const cv::Mat img = frame(s.width, s.height, seed);
            const cv::Mat strong = cpu([&] { return rm.compute(img); });
            // the flown hysteresis mask
            const cv::Mat hc = cpu([&] { return flown.hysteresis_mask(strong, img); });
            EXPECT_TRUE(same(hc, flown.hysteresis_mask(strong, img))) << s << " seed " << seed;
            // the chroma test, full and half resolution
            for (int step : {1, 2}) {
                const cv::Mat cc = cpu([&] { return gv2::v3_chroma_new(img, strong, chroma.cfg(), nullptr, step); });
                const cv::Mat cg = gv2::v3_chroma_new(img, strong, chroma.cfg(), nullptr, step);
                if (step == 1) ASSERT_GT(nonzero(cc), 50) << "the frame must exercise the chroma law";
                EXPECT_TRUE(same(cc, cg)) << s << " seed " << seed << " step " << step;
            }
            // the chroma hysteresis mask, given the chroma pixels and computing them itself
            const cv::Mat cn = cpu([&] { return gv2::v3_chroma_new(img, strong, chroma.cfg()); });
            const cv::Mat m1c = cpu([&] { return chroma.hysteresis_mask(strong, img, cn); });
            const cv::Mat m2c = cpu([&] { return chroma.hysteresis_mask(strong, img); });
            EXPECT_TRUE(same(m1c, m2c)) << "the CPU's own two forms";
            EXPECT_TRUE(same(m1c, chroma.hysteresis_mask(strong, img, cn))) << s << " seed " << seed;
            EXPECT_TRUE(same(m2c, chroma.hysteresis_mask(strong, img))) << s << " seed " << seed;
        }
}

// The pixel passes with their 5x5 closes fused into one kernel each (k_mask_fused, k_weak_fused: the default) against the
// separate passes they replaced (set_fused_kernels(false)) and the CPU: the strong mask, the flown and the chroma hysteresis.
TEST_P(Gpu, FusedKernelsAreTheSeparatePasses) {
    for (bool ones : {true, false}) {
        const MaskConfig mc = mask_config(ones);
        const gv2::Segmenter flown(mc, seg_config(false)), chroma(mc, seg_config(true));
        const gv2::RedMask rm(mc);
        for (const cv::Size& s : kSizes)
            for (unsigned seed = 41; seed <= 43; seed++) {
                const cv::Mat img = frame(s.width, s.height, seed);
                const cv::Mat sc = cpu([&] { return rm.compute(img); });
                const cv::Mat cn = cpu([&] { return gv2::v3_chroma_new(img, sc, chroma.cfg()); });
                std::vector<cv::Mat> got[2];
                for (int fused = 0; fused < 2; fused++) {
                    gv2::gpu::set_fused_kernels(fused == 1);
                    got[fused] = {rm.compute(img).clone(), flown.hysteresis_mask(sc, img).clone(),
                                  chroma.hysteresis_mask(sc, img, cn).clone()};
                }
                gv2::gpu::set_fused_kernels(true);
                const std::vector<cv::Mat> ref = {sc, cpu([&] { return flown.hysteresis_mask(sc, img); }),
                                                  cpu([&] { return chroma.hysteresis_mask(sc, img, cn); })};
                for (size_t i = 0; i < ref.size(); i++) {
                    EXPECT_TRUE(same(ref[i], got[0][i])) << s << " seed " << seed << " ones " << ones << " stage " << i << " separate";
                    EXPECT_TRUE(same(ref[i], got[1][i])) << s << " seed " << seed << " ones " << ones << " stage " << i << " fused";
                }
            }
    }
}

// The chroma arm's full pass in one GPU call (Segmenter::chroma_changed_gpu, mask_cuda.hpp chroma_seg) against PipelineV2::add_chroma_'s
// separate CPU steps: v3_chroma_new, the chroma hysteresis with it, `countNonZero(mask1) == countNonZero(mask0)`, and the
// components of mask1 holding a pixel mask0 lacks. The same verdict and, where it segments, the same mask byte for byte.
TEST_P(Gpu, ChromaArmInOneCall) {
    gv2::set_v3_fast(true);
    gv2::set_v3_gpu_comps(true);
    ASSERT_TRUE(gv2::v3_gpu_comps());
    const MaskConfig mc = mask_config(true);
    const gv2::Segmenter flown(mc, seg_config(false)), chroma(mc, seg_config(true));
    ASSERT_TRUE(chroma.cfg().chroma_changed_only);
    int n_same = 0, n_keep = 0;
    for (const cv::Size& s : kSizes)
        for (unsigned seed = 51; seed <= 56; seed++) {
            cv::Mat img = frame(s.width, s.height, seed);
            if (seed == 56) img.setTo(cv::Scalar(40, 40, 40));   // no red at all: the weak mask empty, mask1 the strong mask
            const cv::Mat strong = cpu([&] { return flown.red_mask().compute(img); });
            const cv::Mat mask0 = cpu([&] { return flown.hysteresis_mask(strong, img); });
            const cv::Mat cn = cpu([&] { return gv2::v3_chroma_new(img, strong, chroma.cfg()); });
            const cv::Mat mask1 = cpu([&] { return chroma.hysteresis_mask(strong, img, cn); });
            const bool same_ref = cv::countNonZero(mask1) == cv::countNonZero(mask0);
            cv::Mat keep_ref = cv::Mat::zeros(mask1.size(), CV_8U);
            {
                cv::Mat lab;
                const int n = cv::connectedComponents(mask1, lab, 8, CV_32S);
                std::vector<unsigned char> hit(static_cast<size_t>(n), 0);
                for (int y = 0; y < mask1.rows; y++)
                    for (int x = 0; x < mask1.cols; x++)
                        if (mask1.at<uint8_t>(y, x) && !mask0.at<uint8_t>(y, x)) hit[static_cast<size_t>(lab.at<int>(y, x))] = 1;
                for (int y = 0; y < mask1.rows; y++)
                    for (int x = 0; x < mask1.cols; x++)
                        if (lab.at<int>(y, x) > 0 && hit[static_cast<size_t>(lab.at<int>(y, x))]) keep_ref.at<uint8_t>(y, x) = 255;
            }
            unsigned long long n0 = 0, n1 = 0;
            gv2::gpu::kernel_time(nullptr, &n0);
            cv::Mat keep;
            bool same_gpu = false;
            const bool done = chroma.chroma_changed_gpu(strong, img, mask0, keep, same_gpu);
            gv2::gpu::kernel_time(nullptr, &n1);
            if (seed == 56 && !same_ref) {   // the strong mask's own filter is left to the separate calls
                EXPECT_FALSE(done);
                continue;
            }
            ASSERT_TRUE(done) << s << " seed " << seed;
            EXPECT_EQ(n1 - n0, 1u) << "one GPU call (a refusal after the launch would make two)";
            ASSERT_EQ(same_gpu, same_ref) << s << " seed " << seed;
            if (same_ref) {
                n_same++;
                continue;
            }
            n_keep++;
            EXPECT_TRUE(same(keep, keep_ref)) << s << " seed " << seed;
        }
    gv2::set_v3_fast(false);
    std::printf("chroma arm in one call: %d frames equal, %d segmented\n", n_same, n_keep);
    EXPECT_GE(n_keep, 6) << "the frames must exercise the filter";
    EXPECT_GE(n_same, 1) << "and the equal case";
}

TEST_P(Gpu, DominanceIsTheCpus) {
    for (const cv::Size& s : kSizes) {
        const cv::Mat img = frame(s.width, s.height, 7);
        cv::Mat c, g;
        gv2::red_dominance_f32(img, c);
        ASSERT_TRUE(gv2::gpu::red_dominance_f32(img, g));
        EXPECT_TRUE(same(c, g)) << s;
    }
}

TEST_P(Gpu, OneImageCopyPerBoundFrame) {
    const MaskConfig mc = mask_config(true);
    const gv2::Segmenter flown(mc, seg_config(false)), chroma(mc, seg_config(true));
    const cv::Mat a = frame(960, 540, 11), b = frame(960, 540, 12);
    const cv::Mat sa = flown.red_mask().compute(a);
    auto stages = [&](const cv::Mat& img, const cv::Mat& st) {
        cv::Mat d;
        std::vector<cv::Mat> r = {flown.red_mask().compute(img), flown.hysteresis_mask(st, img),
                                  gv2::v3_chroma_new(img, st, chroma.cfg(), nullptr, 2)};
        gv2::gpu::red_dominance_f32(img, d);
        r.push_back(d);
        return r;
    };
    const std::vector<cv::Mat> ref = stages(a, sa);
    unsigned long long u0 = gv2::gpu::image_uploads();
    stages(a, sa);
    EXPECT_EQ(gv2::gpu::image_uploads() - u0, 4u) << "unbound: every call copies";
    {
        const gv2::gpu::FrameBind bind(a);
        u0 = gv2::gpu::image_uploads();
        const std::vector<cv::Mat> got = stages(a, sa);
        EXPECT_EQ(gv2::gpu::image_uploads() - u0, 1u) << "bound: one copy for the frame";
        for (size_t i = 0; i < ref.size(); i++) EXPECT_TRUE(same(ref[i], got[i])) << "stage " << i;
        {
            const gv2::gpu::FrameBind inner(b);            // the warm fallback's frame inside the first
            u0 = gv2::gpu::image_uploads();
            const cv::Mat mb = flown.red_mask().compute(b);
            EXPECT_TRUE(same(mb, cpu([&] { return flown.red_mask().compute(b); })));
            EXPECT_EQ(gv2::gpu::image_uploads() - u0, 1u);
        }
        u0 = gv2::gpu::image_uploads();
        const std::vector<cv::Mat> again = stages(a, sa);  // the device holds b now: a is copied once more
        EXPECT_EQ(gv2::gpu::image_uploads() - u0, 1u);
        for (size_t i = 0; i < ref.size(); i++) EXPECT_TRUE(same(ref[i], again[i])) << "stage " << i;
        // an image the bind does not name (here: b, while a is bound) is never taken for the bound one
        u0 = gv2::gpu::image_uploads();
        EXPECT_TRUE(same(flown.red_mask().compute(b), cpu([&] { return flown.red_mask().compute(b); })));
        EXPECT_EQ(gv2::gpu::image_uploads() - u0, 1u);
    }
    u0 = gv2::gpu::image_uploads();
    stages(a, sa);
    EXPECT_EQ(gv2::gpu::image_uploads() - u0, 4u) << "after the bind: every call copies again";
}

// A bound frame's GPU work in two calls (two waits): the strong mask (with the dominance) and the flown hysteresis (with the
// chroma half gate, prefetched); the dominance and the half gate then come back with no call. The same bytes as the CPU.
TEST_P(Gpu, TwoCallsPerFrame) {
    const MaskConfig mc = mask_config(true);
    const gv2::Segmenter flown(mc, seg_config(false)), chroma(mc, seg_config(true));
    gv2::gpu::ChromaParams cp;
    gv2::v3_chroma_params(chroma.cfg(), cp);
    for (unsigned seed = 31; seed <= 33; seed++) {
        const cv::Mat img = frame(960, 540, seed);
        const cv::Mat s_c = cpu([&] { return flown.red_mask().compute(img); });
        const cv::Mat h_c = cpu([&] { return flown.hysteresis_mask(s_c, img); });
        const cv::Mat q_c = cpu([&] { return gv2::v3_chroma_new(img, s_c, chroma.cfg(), nullptr, 2); });
        cv::Mat d_c;
        gv2::red_dominance_f32(img, d_c);
        unsigned long long n0 = 0, n1 = 0;
        gv2::gpu::kernel_time(nullptr, &n0);
        const gv2::gpu::FrameBind bind(img);
        const cv::Mat s = flown.red_mask().compute(img);
        cv::Mat h;
        {
            const gv2::gpu::ChromaPrefetch pf(&cp);
            h = flown.hysteresis_mask(s, img);
        }
        const cv::Mat q = gv2::v3_chroma_new(img, s, chroma.cfg(), nullptr, 2);
        cv::Mat d;
        ASSERT_TRUE(gv2::gpu::red_dominance_f32(img, d));
        gv2::gpu::kernel_time(nullptr, &n1);
        EXPECT_EQ(n1 - n0, 2u) << "GPU calls (waits) for the frame";
        EXPECT_TRUE(same(s, s_c));
        EXPECT_TRUE(same(h, h_c));
        EXPECT_TRUE(same(q, q_c));
        EXPECT_TRUE(same(d, d_c));
        // another strong mask is not taken for the prefetched one
        cv::Mat s2 = s.clone();
        s2(cv::Rect(0, 0, 64, 64)).setTo(255);
        const cv::Mat q2c = cpu([&] { return gv2::v3_chroma_new(img, s2, chroma.cfg(), nullptr, 2); });
        EXPECT_TRUE(same(gv2::v3_chroma_new(img, s2, chroma.cfg(), nullptr, 2), q2c));
    }
}

// The chroma arm's call in two halves (Segmenter::chroma_changed_gpu_launch / _collect, as PipelineV2::segment makes it around the
// flown segmentation): the sync call's verdict and mask byte for byte, one GPU call, and the same with another GPU call between
// the two (that call waits for the launch first and keeps its results: mask_cuda.cu hs_settle).
TEST_P(Gpu, ChromaArmLaunchCollect) {
    gv2::set_v3_fast(true);
    gv2::set_v3_gpu_comps(true);
    ASSERT_TRUE(gv2::v3_gpu_comps());
    const MaskConfig mc = mask_config(true);
    const gv2::Segmenter flown(mc, seg_config(false)), chroma(mc, seg_config(true));
    int n_same = 0, n_keep = 0;
    for (const cv::Size& s : kSizes)
        for (unsigned seed = 51; seed <= 56; seed++)
            for (int between = 0; between < 2; between++) {
                cv::Mat img = frame(s.width, s.height, seed);
                if (seed == 56) img.setTo(cv::Scalar(40, 40, 40));   // no red: the equal case, or the sync call's refusal
                const cv::Mat strong = cpu([&] { return flown.red_mask().compute(img); });
                const cv::Mat mask0 = cpu([&] { return flown.hysteresis_mask(strong, img); });
                cv::Mat keep_ref;
                bool same_ref = false;
                if (!chroma.chroma_changed_gpu(strong, img, mask0, keep_ref, same_ref)) {
                    ASSERT_EQ(seed, 56u) << s;
                    cv::Mat k;
                    bool sm = false;
                    if (chroma.chroma_changed_gpu_launch(strong, img, mask0)) EXPECT_FALSE(chroma.chroma_changed_gpu_collect(strong, k, sm));
                    continue;
                }
                unsigned long long n0 = 0, n1 = 0;
                gv2::gpu::kernel_time(nullptr, &n0);
                ASSERT_TRUE(chroma.chroma_changed_gpu_launch(strong, img, mask0)) << s << " seed " << seed;
                cv::Mat d, d_c;
                if (between) {
                    ASSERT_TRUE(gv2::gpu::red_dominance_f32(img, d));
                    gv2::red_dominance_f32(img, d_c);
                }
                cv::Mat keep;
                bool same_gpu = !same_ref;
                ASSERT_TRUE(chroma.chroma_changed_gpu_collect(strong, keep, same_gpu)) << s << " seed " << seed;
                gv2::gpu::kernel_time(nullptr, &n1);
                EXPECT_EQ(n1 - n0, between ? 2u : 1u) << "GPU calls";
                ASSERT_EQ(same_gpu, same_ref) << s << " seed " << seed;
                if (between) EXPECT_TRUE(same(d, d_c)) << "the call between: its own result";
                cv::Mat k2;
                bool s2 = false;
                EXPECT_FALSE(chroma.chroma_changed_gpu_collect(strong, k2, s2)) << "nothing pending after the collect";
                if (same_ref) {
                    n_same++;
                    continue;
                }
                n_keep++;
                EXPECT_TRUE(same(keep, keep_ref)) << s << " seed " << seed << " between " << between;
            }
    gv2::set_v3_fast(false);
    std::printf("chroma arm launch/collect: %d equal, %d segmented\n", n_same, n_keep);
    EXPECT_GE(n_keep, 6);
    EXPECT_GE(n_same, 1);
}

// wall ms per call, median of 40, bound (one copy per frame) -- information, not a pass/fail
TEST_P(Gpu, Timings) {
    std::printf("v3_cuda timing -- %s path (%s)\n", GetParam() ? "zero-copy" : "copy", gv2::gpu::status());
    const MaskConfig mc = mask_config(true);
    const gv2::Segmenter flown(mc, seg_config(false)), chroma(mc, seg_config(true));
    const cv::Mat img = frame(960, 540, 21);
    const cv::Mat st = flown.red_mask().compute(img);
    auto med = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    auto time = [&](const char* name, auto f) {
        std::vector<double> g, c;
        for (int i = 0; i < 40; i++) {
            const gv2::gpu::FrameBind bind(img);
            f();                                           // the frame's first call copies the image
            const auto t0 = std::chrono::steady_clock::now();
            f();
            g.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            gv2::set_dense_gpu(false);
            const auto t1 = std::chrono::steady_clock::now();
            f();
            c.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count());
            gv2::set_dense_gpu(true);
        }
        std::printf("v3_cuda timing 960x540  %-22s gpu %6.3f ms   cpu (1 thread) %6.3f ms\n", name, med(g), med(c));
    };
    time("strong mask", [&] { return flown.red_mask().compute(img); });
    time("hysteresis (flown)", [&] { return flown.hysteresis_mask(st, img); });
    time("chroma step 2", [&] { return gv2::v3_chroma_new(img, st, chroma.cfg(), nullptr, 2); });
    time("chroma step 1", [&] { return gv2::v3_chroma_new(img, st, chroma.cfg(), nullptr, 1); });
    time("hysteresis (chroma)", [&] { return chroma.hysteresis_mask(st, img); });
    time("dominance", [&] {
        cv::Mat d;
        if (!gv2::dense_gpu() || !gv2::gpu::red_dominance_f32(img, d)) gv2::red_dominance_f32(img, d);
        return d;
    });
    {   // as in flight: the GPU idle for a frame period between frames (30 ms), the first call of the frame copying
        std::vector<double> u, v;
        cv::Mat d;
        for (int i = 0; i < 20; i++) {
            const auto ts = std::chrono::steady_clock::now();
            while (std::chrono::steady_clock::now() - ts < std::chrono::milliseconds(30)) {
            }
            const gv2::gpu::FrameBind bind(img);
            const auto t0 = std::chrono::steady_clock::now();
            gv2::gpu::red_dominance_f32(img, d);
            const auto t1 = std::chrono::steady_clock::now();
            gv2::v3_chroma_new(img, st, chroma.cfg(), nullptr, 2);
            const auto t2 = std::chrono::steady_clock::now();
            u.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            v.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count());
        }
        std::printf("v3_cuda timing 960x540  %-22s gpu %6.3f ms (copy + kernel + back), then chroma step 2 %6.3f ms\n",
                    "after 30 ms idle", med(u), med(v));
    }
    {   // the image copy alone
        std::vector<double> u;
        cv::Mat d;
        for (int i = 0; i < 40; i++) {
            const auto t0 = std::chrono::steady_clock::now();
            gv2::gpu::red_dominance_f32(img, d);           // unbound: copy + kernel + copy back
            u.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        std::printf("v3_cuda timing 960x540  %-22s gpu %6.3f ms\n", "dominance unbound", med(u));
    }
    SUCCEED();
}


// ---- the corner refiner's edge passes on the GPU (mask_cuda.hpp refine_edges, v3_gpu_refine) ----

// A frame of gate-like square rings (red ring, dark opening, noisy background), some rotated, some blurred (a 5-15 ms exposure's
// smear), so that edge_crossings finds its crossings on many edges and fails on others.
cv::Mat ring_frame(int w, int h, unsigned seed, std::vector<std::array<cv::Point2d, 4>>& outers) {
    std::mt19937 rng(seed);
    cv::Mat img(h, w, CV_8UC3);
    cv::randu(img, cv::Scalar::all(10), cv::Scalar::all(120));
    outers.clear();
    for (int k = 0; k < 7; k++) {
        const double s = 40.0 + static_cast<double>(rng() % 220u);
        const double cx = 30.0 + static_cast<double>(rng() % static_cast<unsigned>(w - 60));
        const double cy = 30.0 + static_cast<double>(rng() % static_cast<unsigned>(h - 60));
        const double a = (static_cast<double>(rng() % 1000u) / 1000.0 - 0.5) * 0.8;
        std::array<cv::Point2d, 4> q, qi;
        std::vector<cv::Point> po, pi;
        for (int i = 0; i < 4; i++) {
            const double ux = (i == 0 || i == 3) ? -0.5 : 0.5, uy = (i < 2) ? -0.5 : 0.5;
            const double ox = s * ux, oy = s * uy;
            q[i] = cv::Point2d(cx + std::cos(a) * ox - std::sin(a) * oy, cy + std::sin(a) * ox + std::cos(a) * oy);
            const double ix = 0.555 * ox, iy = 0.555 * oy;
            qi[i] = cv::Point2d(cx + std::cos(a) * ix - std::sin(a) * iy, cy + std::sin(a) * ix + std::cos(a) * iy);
            po.push_back(cv::Point(static_cast<int>(std::lround(q[i].x)), static_cast<int>(std::lround(q[i].y))));
            pi.push_back(cv::Point(static_cast<int>(std::lround(qi[i].x)), static_cast<int>(std::lround(qi[i].y))));
        }
        const int R = 140 + static_cast<int>(rng() % 116u), G = static_cast<int>(rng() % 60u), B = static_cast<int>(rng() % 60u);
        cv::fillConvexPoly(img, po, cv::Scalar(B, G, R), cv::LINE_AA);
        cv::fillConvexPoly(img, pi, cv::Scalar(30, 40, 35), cv::LINE_AA);
        outers.push_back(q);
    }
    if (seed % 2 == 0) cv::GaussianBlur(img, img, cv::Size(0, 0), 1.0 + (seed % 3));
    cv::Mat n(h, w, CV_8UC3);
    cv::randn(n, cv::Scalar::all(0), cv::Scalar::all(6));
    cv::add(img, n, img);
    return img;
}

// Edge by edge: edge_crossings on the CPU (the frame's dominance, a candidate-sized crop of it) against the GPU's passes on the
// same set-up (edge_geom, edge_job), finished by edge_points: the same verdict and the same crossing points, bit for bit.
// Corners on the rings' real corners give successful edges; jittered and random ones give the failures and the clipped crops.
TEST_P(Gpu, RefineEdgesOnGpu) {
    namespace cx = gv2::cx;
    const gv2::CornerConfig cfg;
    int n_edges = 0, n_ok = 0, n_same = 0;
    for (unsigned seed = 1; seed <= 6; seed++) {
        std::vector<std::array<cv::Point2d, 4>> outers;
        const cv::Mat img = ring_frame(960, 540, seed, outers);
        cv::Mat dom;
        gv2::red_dominance_f32(img, dom);
        std::mt19937 rng(seed * 7919u);
        auto U = [&](double lo, double hi) { return lo + (hi - lo) * (static_cast<double>(rng() % 100000u) / 100000.0); };
        struct E {
            cx::EdgeGeom g;
            cv::Rect crop;
            cv::Point2d corner, d, n_red;
            double arm;
            bool ok_cpu;
            gv2::Pts2d pts;
        };
        std::vector<E> es;
        std::vector<gv2::gpu::EdgeJob> jobs;
        for (const auto& q : outers)
            for (int i = 0; i < 4; i++)
                for (int v = 0; v < 6; v++) {
                    E e;
                    const cv::Point2d nx = q[(i + 1) % 4] - q[i];
                    const double L = std::hypot(nx.x, nx.y);
                    const double jit = v < 3 ? U(-1.5, 1.5) : U(-12.0, 12.0);
                    const double ang = v < 3 ? U(-0.03, 0.03) : U(-0.4, 0.4);
                    e.corner = q[i] + cv::Point2d(U(-1.5, 1.5) + jit, U(-1.5, 1.5));
                    e.d = cv::Point2d((nx.x * std::cos(ang) - nx.y * std::sin(ang)) / L, (nx.x * std::sin(ang) + nx.y * std::cos(ang)) / L);
                    e.n_red = cv::Point2d(-e.d.y, e.d.x);              // y-down: the ring is on the right of TL -> TR
                    if (v == 5) e.n_red = -e.n_red;                    // the wrong side: no contrast
                    e.arm = v == 4 ? U(5.0, 30.0) : L;
                    const double pad = 0.15 * L + 16.0;
                    const double bx = std::min({q[0].x, q[1].x, q[2].x, q[3].x}), by = std::min({q[0].y, q[1].y, q[2].y, q[3].y});
                    const double ex = std::max({q[0].x, q[1].x, q[2].x, q[3].x}), ey = std::max({q[0].y, q[1].y, q[2].y, q[3].y});
                    const int x0 = static_cast<int>(std::max(0.0, std::floor(bx - pad))), y0 = static_cast<int>(std::max(0.0, std::floor(by - pad)));
                    const int x1 = static_cast<int>(std::min(960.0, std::ceil(ex + pad))), y1 = static_cast<int>(std::min(540.0, std::ceil(ey + pad)));
                    if (x1 - x0 < 8 || y1 - y0 < 8) continue;
                    e.crop = cv::Rect(x0, y0, x1 - x0, y1 - y0);
                    const cv::Point2d lo(x0, y0), hi(x1 - 1.0, y1 - 1.0);
                    if (!cx::edge_geom(false, lo, hi, e.corner, e.d, e.n_red, e.arm, cfg, 0, e.g)) continue;
                    gv2::gpu::EdgeJob J;
                    ASSERT_TRUE(cx::edge_job(e.g, e.corner, e.crop, cfg, J));
                    e.ok_cpu = cx::edge_crossings(dom(e.crop), lo, lo, hi, e.corner, e.d, e.n_red, e.arm, cfg, e.pts);
                    jobs.push_back(J);
                    es.push_back(std::move(e));
                }
        std::vector<gv2::gpu::EdgeRes> res(jobs.size());
        const gv2::gpu::EdgeJob* jp = jobs.data();
        gv2::gpu::EdgeRes* rp = res.data();
        const int cnt = static_cast<int>(jobs.size());
        ASSERT_TRUE(gv2::gpu::refine_edges(img, cx::remap_bilin_table(), &jp, &cnt, &rp, 1));
        if (seed == 1) {   // the call's wall time and its kernel's GPU time for this many edges (this machine, all SMs)
            double k0 = 0, k1 = 0;
            unsigned long long c0 = 0, c1 = 0;
            std::vector<double> wall;
            gv2::gpu::kernel_time(&k0, &c0);
            for (int rep = 0; rep < 20; rep++) {
                const auto t0 = std::chrono::steady_clock::now();
                ASSERT_TRUE(gv2::gpu::refine_edges(img, cx::remap_bilin_table(), &jp, &cnt, &rp, 1));
                wall.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            }
            gv2::gpu::kernel_time(&k1, &c1);
            std::sort(wall.begin(), wall.end());
            std::printf("refine_edges timing: %d edges, wall p50 %.3f ms, kernel %.3f ms per call\n", cnt, wall[10],
                        (k1 - k0) / static_cast<double>(c1 - c0));
        }
        for (size_t k = 0; k < es.size(); k++) {
            const E& e = es[k];
            n_edges++;
            n_ok += e.ok_cpu ? 1 : 0;
            ASSERT_EQ(res[k].ok != 0, e.ok_cpu) << "seed " << seed << " edge " << k;
            if (!e.ok_cpu) {
                n_same++;
                continue;
            }
            char valid[gv2::gpu::kEdgeMaxProf];
            for (int t = 0; t < e.g.nt; t++) valid[t] = static_cast<char>((res[k].valid >> t) & 1u);
            gv2::Pts2d pg;
            cx::edge_points(e.g, res[k].shift, valid, pg);
            ASSERT_EQ(pg.size(), e.pts.size()) << "seed " << seed << " edge " << k;
            ASSERT_EQ(std::memcmp(pg.data(), e.pts.data(), pg.size() * sizeof(cv::Point2d)), 0) << "seed " << seed << " edge " << k;
            n_same++;
        }
    }
    std::printf("refine_edges: %d edges, %d with crossings (CPU), %d identical on the GPU\n", n_edges, n_ok, n_same);
    EXPECT_EQ(n_same, n_edges);
    EXPECT_GE(n_ok, n_edges / 4) << "the cases must exercise the crossings";
    EXPECT_GE(n_edges - n_ok, n_edges / 10) << "and the failures";
}

// Candidate by candidate: extract_corners with its plan measured on the GPU against extract_corners alone, on the segmenter's
// candidates of the ring frames, with and without the refiner's pool: the same corners, sources, reasons and pose.
TEST_P(Gpu, PlannedExtractionIsTheCpus) {
    const gv2::Cam cam(cv::Matx33d(800, 0, 480, 0, 800, 270, 0, 0, 1), cv::Mat(), 960, 540);
    const gv2::Segmenter seg(mask_config(true), seg_config(false));
    int n_cands = 0, n_planned = 0, n_items = 0;
    for (int threads : {1, 4}) {
        gv2::CornerExtractor ex(cam, gv2::CornerConfig());
        if (threads > 1) ex.set_pool(std::make_shared<gv2::WorkPool>(threads));
        for (unsigned seed = 1; seed <= 6; seed++) {
            std::vector<std::array<cv::Point2d, 4>> outers;
            const cv::Mat img = ring_frame(960, 540, seed, outers);
            cv::Mat dom;
            gv2::red_dominance_f32(img, dom);
            const std::vector<gv2::GateCandidate> cands = seg.segment_gates(img, nullptr);
            std::vector<gv2::RefinePlanPtr> plans;
            std::vector<gv2::cx::RefinePlan*> ps;
            for (const auto& c : cands) {
                plans.push_back(ex.plan_refine(img, c));
                ps.push_back(plans.back().get());
            }
            ASSERT_TRUE(gv2::CornerExtractor::measure_plans(img, ps));
            for (size_t i = 0; i < cands.size(); i++) {
                n_cands++;
                if (plans[i]) {
                    n_planned++;
                    n_items += static_cast<int>(plans[i]->items.size());
                }
                ex.reset_edge_bias();
                const gv2::GateCorners a = ex.extract_corners(img, cands[i], dom);
                ex.reset_edge_bias();
                const gv2::GateCorners b = ex.extract_corners(img, cands[i], dom, nullptr, plans[i].get());
                ASSERT_EQ(std::memcmp(a.uv8.data(), b.uv8.data(), sizeof(a.uv8)), 0) << seed << " cand " << i;
                ASSERT_EQ(a.vis8, b.vis8);
                ASSERT_EQ(a.src8, b.src8);
                ASSERT_EQ(a.reasons, b.reasons);
                ASSERT_EQ(a.pose.has_value(), b.pose.has_value());
                if (a.pose) {
                    EXPECT_EQ(std::memcmp(&a.pose->tvec, &b.pose->tvec, sizeof(a.pose->tvec)), 0);
                    EXPECT_EQ(std::memcmp(&a.pose->rvec, &b.pose->rvec, sizeof(a.pose->rvec)), 0);
                }
                EXPECT_EQ(a.pose_trusted, b.pose_trusted);
            }
        }
    }
    std::printf("planned extraction: %d candidates, %d planned, %d planned corners, all identical\n", n_cands, n_planned, n_items);
    EXPECT_GE(n_planned, 10) << "the frames must give candidates the plan covers";
}


INSTANTIATE_TEST_SUITE_P(Io, Gpu, ::testing::Values(0, 1), [](const ::testing::TestParamInfo<int>& i) {
    return i.param ? std::string("ZeroCopy") : std::string("Copies");
});

}  // namespace

// Neel 2026-11-17 ("Can it instead fail if it can't find the cuda?"): v3_cuda on with the CPU stub, or with no device, is a refusal
// with the reason (vision_node throws it at start), never a quiet CPU run; v3_cuda off always starts. The rule alone, then this build.
TEST(V3CudaStartup, StubOrNoDeviceRefusesV3Cuda) {
    EXPECT_EQ(gv2::v3_cuda_startup_error(false, false, false, "cuda: not built"), "");
    EXPECT_EQ(gv2::v3_cuda_startup_error(false, true, false, "x"), "");
    const std::string stub = gv2::v3_cuda_startup_error(true, false, false, "cuda: not built");
    EXPECT_NE(stub.find("-DAIGP_CORE_CUDA=OFF"), std::string::npos) << stub;
    const std::string nodev = gv2::v3_cuda_startup_error(true, true, false, "cuda: no device (no CUDA-capable device is detected)");
    EXPECT_NE(nodev.find("no CUDA device"), std::string::npos) << nodev;
    EXPECT_EQ(gv2::v3_cuda_startup_error(true, true, true, "cuda: ok"), "");
}

TEST(V3CudaStartup, ThisBuildHasTheGpuStages) {
    // aigp_core is configured with AIGP_CORE_CUDA ON (a missing nvcc fails the configure), so the test binary is the CUDA build
    EXPECT_TRUE(gv2::gpu::built());
    const std::string info = gv2::v3_gpu_info_json(true);
    EXPECT_NE(info.find("\"v3_gpu_built\": true"), std::string::npos) << info;
    if (gv2::gpu::available()) {
        EXPECT_EQ(gv2::v3_cuda_startup_error(true), "");
        EXPECT_NE(info.find("\"v3_cuda_active\": true"), std::string::npos) << info;
    } else {
        EXPECT_NE(gv2::v3_cuda_startup_error(true), "") << "no device: v3_cuda must be refused";
    }
}
