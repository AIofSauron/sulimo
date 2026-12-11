// test_v3_runs.cpp -- the V3 fast path's run-length components (native/detector_v2/runs_v2.hpp) against OpenCV's 8-connected
// labelling, and its fused exposure map (exposure_norm.cpp, v3_fast()) against the reference map.
#include <gtest/gtest.h>

#include <map>
#include <random>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include "detector_v2/exposure_norm.hpp"
#include "detector_v2/gate_v2_core.hpp"
#include "detector_v2/runs_v2.hpp"

namespace {

cv::Mat random_mask(std::mt19937& rng, int W, int H, int kind) {
    cv::Mat m = cv::Mat::zeros(H, W, CV_8U);
    std::uniform_int_distribution<int> X(0, W - 1), Y(0, H - 1), R(1, 40), V(1, 255);
    if (kind == 0) {                                    // salt: isolated pixels and diagonal-only contacts
        std::bernoulli_distribution on(0.15);
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++)
                if (on(rng)) m.at<uint8_t>(y, x) = static_cast<uint8_t>(V(rng));
    } else {                                            // blobs, rings and lines, some touching the border
        for (int i = 0; i < 40; i++) {
            const cv::Point c(X(rng), Y(rng));
            const int r = R(rng);
            switch (i % 4) {
                case 0: cv::circle(m, c, r, cv::Scalar(255), -1); break;
                case 1: cv::circle(m, c, r, cv::Scalar(200), 2); break;
                case 2: cv::line(m, c, cv::Point(X(rng), Y(rng)), cv::Scalar(255), 1, cv::LINE_8); break;
                default: cv::rectangle(m, cv::Rect(c.x, c.y, r, r / 2 + 1), cv::Scalar(255), 1); break;
            }
        }
    }
    return m;
}

}  // namespace

TEST(V3Runs, ComponentsAreOpenCvs) {
    std::mt19937 rng(11);
    for (int t = 0; t < 120; t++) {
        const int W = 17 + static_cast<int>(rng() % 300), H = 9 + static_cast<int>(rng() % 200);
        const cv::Mat m = random_mask(rng, W, H, t % 3 == 0 ? 0 : 1);
        cv::Mat lab, st, cen;
        const int n = cv::connectedComponentsWithStats(m, lab, st, cen, 8, CV_32S);
        gv2::MaskRuns r;
        gv2::mask_runs8(m, r);
        ASSERT_EQ(r.n, n - 1) << "trial " << t;
        std::map<int, int> to_cv, to_runs;                  // the partition must be the same (a bijection of labels)
        long px = 0;
        for (const auto& run : r.runs)
            for (int x = run.x0; x <= run.x1; x++) {
                const int l = lab.at<int>(run.y, x);
                ASSERT_GT(l, 0);
                auto a = to_cv.emplace(run.comp, l);
                ASSERT_EQ(a.first->second, l);
                auto b = to_runs.emplace(l, run.comp);
                ASSERT_EQ(b.first->second, run.comp);
                px++;
            }
        ASSERT_EQ(px, static_cast<long>(cv::countNonZero(m)));
        for (const auto& kv : to_cv) {
            const int c = kv.first, l = kv.second;
            EXPECT_EQ(r.area[c], st.at<int>(l, cv::CC_STAT_AREA));
            EXPECT_EQ(r.left[c], st.at<int>(l, cv::CC_STAT_LEFT));
            EXPECT_EQ(r.top[c], st.at<int>(l, cv::CC_STAT_TOP));
            EXPECT_EQ(r.right[c] - r.left[c] + 1, st.at<int>(l, cv::CC_STAT_WIDTH));
            EXPECT_EQ(r.bottom[c] - r.top[c] + 1, st.at<int>(l, cv::CC_STAT_HEIGHT));
        }
    }
    gv2::MaskRuns r;                                        // empty and full
    gv2::mask_runs8(cv::Mat::zeros(5, 7, CV_8U), r);
    EXPECT_EQ(r.n, 0);
    gv2::mask_runs8(cv::Mat(5, 7, CV_8U, cv::Scalar(1)), r);
    EXPECT_EQ(r.n, 1);
    EXPECT_EQ(r.area[0], 35);
}

TEST(V3Runs, FusedExposureMapAgrees) {
    std::mt19937 rng(5);
    gv2::ExposureNormConfig c;
    c.on = true;
    c.local = true;
    c.ref = 80.0;
    for (const cv::Size sz : {cv::Size(960, 540), cv::Size(640, 360), cv::Size(1920, 1080), cv::Size(333, 201)}) {
        cv::Mat img(sz, CV_8UC3);
        cv::randu(img, cv::Scalar::all(0), cv::Scalar::all(255));
        cv::GaussianBlur(img, img, cv::Size(0, 0), 9.0);
        cv::circle(img, cv::Point(sz.width / 3, sz.height / 2), sz.height / 4, cv::Scalar(250, 250, 250), -1);
        cv::Mat a, b;
        double pa = -1, pb = -1;
        gv2::set_v3_fast(false);
        const double ga = gv2::exposure_normalise(img, c, a, &pa);
        gv2::set_v3_fast(true);
        const double gb = gv2::exposure_normalise(img, c, b, &pb);
        gv2::set_v3_fast(false);
        EXPECT_NEAR(pb, pa, 1e-3 * pa) << sz;
        EXPECT_NEAR(gb, ga, 1e-4) << sz;
        cv::Mat d;
        cv::absdiff(a, b, d);
        double dmax = 0;
        cv::minMaxLoc(d.reshape(1), nullptr, &dmax);
        EXPECT_LE(dmax, 1.0) << sz;                         // at most one level, where a product lands on a .5
        EXPECT_LE(cv::countNonZero(d.reshape(1)), static_cast<int>(d.total() * 3 / 1000)) << sz;
    }
}
