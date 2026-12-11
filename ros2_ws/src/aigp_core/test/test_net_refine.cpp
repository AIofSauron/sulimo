// The main net's corner refiner (native/detector_v2/net_refine.hpp): on a drawn gate the net's corners, a few px off, come back onto
// the red edges; the half-pixel term is added to the refined ones only; a second gate stacked on the first (gate 9's 9t / 9b) makes the
// facing corners abstain and leaves the far ones refined; the GPU's corners are the CPU's bit for bit (skipped without CUDA); the
// weighted re-fit leans toward the heavier corners; NetStage records each corner's outcome on its sightings.
//
//   colcon test --packages-select aigp_core   (or build/aigp_core/test_net_refine)
#include <gtest/gtest.h>

#include <cmath>

#include <opencv2/imgproc.hpp>
#include <opencv2/calib3d.hpp>

#include "detector_v2/cuda/mask_cuda.hpp"
#include "detector_v2/net_refine.hpp"
#include "detector_v2/net_stage.hpp"

namespace {

const double kK = 1.4986 / 2.69875;

// a head-on concentric gate (outer half-side `ho` px at (cx, cy)): its 8 corners, slot order (inner TL TR BR BL, outer TL TR BR BL)
std::array<cv::Point2d, 8> gate8(double cx, double cy, double ho) {
    std::array<cv::Point2d, 8> q;
    const double sx[4] = {-1, 1, 1, -1}, sy[4] = {-1, -1, 1, 1};
    for (int i = 0; i < 4; i++) {
        q[static_cast<size_t>(i)] = cv::Point2d(cx + sx[i] * ho * kK, cy + sy[i] * ho * kK);
        q[static_cast<size_t>(4 + i)] = cv::Point2d(cx + sx[i] * ho, cy + sy[i] * ho);
    }
    return q;
}

// the ring drawn at 4x and box-averaged down (sub-pixel edges, pixel centres at integers: what the 960 tap's own content is)
void draw_ring(cv::Mat& img, const std::array<cv::Point2d, 8>& q) {
    cv::Mat big(img.rows * 4, img.cols * 4, CV_8UC3);
    cv::resize(img, big, big.size(), 0, 0, cv::INTER_NEAREST);
    auto poly = [&](int base) {
        std::vector<cv::Point> p;
        for (int i = 0; i < 4; i++) {
            const cv::Point2d& c = q[static_cast<size_t>(base + i)];
            p.emplace_back(static_cast<int>(std::lround((c.x + 0.5) * 4.0 * 16.0 - 0.5 * 16.0)),
                           static_cast<int>(std::lround((c.y + 0.5) * 4.0 * 16.0 - 0.5 * 16.0)));
        }
        return p;
    };
    const std::vector<std::vector<cv::Point>> outer = {poly(4)}, inner = {poly(0)};
    cv::Mat ring(big.size(), CV_8U, cv::Scalar(0));
    cv::fillPoly(ring, outer, cv::Scalar(255), cv::LINE_8, 4);
    cv::fillPoly(ring, inner, cv::Scalar(0), cv::LINE_8, 4);
    big.setTo(cv::Scalar(40, 40, 200), ring);
    cv::resize(big, img, img.size(), 0, 0, cv::INTER_AREA);
}

gv2::Cam cam960() { return gv2::Cam(cv::Matx33d(700, 0, 480, 0, 700, 270, 0, 0, 1), cv::Mat(), 960, 540); }

gv2::NetRefineConfig cfg_cpu(double offset = 0.0) {
    gv2::NetRefineConfig rc;
    rc.on = true;
    rc.gpu = false;
    rc.tap_offset_px = offset;
    return rc;
}

std::array<cv::Point2d, 8> jitter(const std::array<cv::Point2d, 8>& q) {
    std::array<cv::Point2d, 8> o = q;
    const double d[8][2] = {{2.5, -1.5}, {-2.0, 2.0}, {1.5, 2.5}, {-3.0, -1.0}, {3.0, 2.0}, {-2.5, -2.5}, {2.0, -3.0}, {-1.5, 3.0}};
    for (int s = 0; s < 8; s++) o[static_cast<size_t>(s)] += cv::Point2d(d[s][0], d[s][1]);
    return o;
}

}  // namespace

TEST(NetRefine, CornersComeBackOntoTheEdgesAndTheHalfPixelIsAdded) {
    cv::Mat img(540, 960, CV_8UC3, cv::Scalar(90, 100, 95));
    const std::array<cv::Point2d, 8> truth = gate8(480.3, 270.6, 150.0);
    draw_ring(img, truth);
    gv2::CornerConfig cc;
    for (double off : {0.0, 0.25}) {
        gv2::NetRefiner R(cam960(), cc, cfg_cpu(off));
        std::vector<gv2::NetRefineCorners> in(1);
        in[0].uv = jitter(truth);
        gv2::NetRefineStats st;
        R.frame(img, in, st);
        EXPECT_EQ(st.attempted, 8);
        EXPECT_EQ(st.refined, 8);
        for (int s = 0; s < 8; s++) {
            EXPECT_EQ(in[0].flag[static_cast<size_t>(s)], gv2::NetCorner::Refined) << s;
            const cv::Point2d e = in[0].uv[static_cast<size_t>(s)] - cv::Point2d(off, off) - truth[static_cast<size_t>(s)];
            EXPECT_LT(std::hypot(e.x, e.y), 0.6) << "slot " << s << " off " << off;
            EXPECT_EQ(in[0].raw[static_cast<size_t>(s)], jitter(truth)[static_cast<size_t>(s)]);
            EXPECT_LT(in[0].foreign[static_cast<size_t>(s)], 0.02f) << s;
        }
    }
}

TEST(NetRefine, AMissingNeighbourLeavesTheCornerRawAndAnAbsentOneAbsent) {
    cv::Mat img(540, 960, CV_8UC3, cv::Scalar(90, 100, 95));
    const std::array<cv::Point2d, 8> truth = gate8(480.0, 270.0, 150.0);
    draw_ring(img, truth);
    gv2::NetRefiner R(cam960(), gv2::CornerConfig(), cfg_cpu());
    std::vector<gv2::NetRefineCorners> in(1);
    in[0].uv = jitter(truth);
    in[0].uv[5] = cv::Point2d(NAN, NAN);           // outer TR absent: outer TL and BR lose a neighbour
    gv2::NetRefineStats st;
    R.frame(img, in, st);
    EXPECT_EQ(in[0].flag[5], gv2::NetCorner::Absent);
    EXPECT_EQ(in[0].flag[4], gv2::NetCorner::Raw);
    EXPECT_EQ(in[0].flag[6], gv2::NetCorner::Raw);
    EXPECT_EQ(in[0].flag[7], gv2::NetCorner::Refined);
    EXPECT_EQ(in[0].uv[4], in[0].raw[4]);
    for (int s = 0; s < 4; s++) EXPECT_EQ(in[0].flag[static_cast<size_t>(s)], gv2::NetCorner::Refined);
}

TEST(NetRefine, AGatePastTheRangeCapKeepsTheNetsCorners) {
    cv::Mat img(540, 960, CV_8UC3, cv::Scalar(90, 100, 95));
    const std::array<cv::Point2d, 8> truth = gate8(480.0, 270.0, 60.0);    // outer side 120 px at fx 700: 15.7 m apparent
    draw_ring(img, truth);
    for (double cap : {14.0, 0.0}) {
        gv2::NetRefineConfig rc = cfg_cpu();
        rc.max_range_m = cap;
        gv2::NetRefiner R(cam960(), gv2::CornerConfig(), rc);
        std::vector<gv2::NetRefineCorners> in(1);
        in[0].uv = jitter(truth);
        gv2::NetRefineStats st;
        R.frame(img, in, st);
        EXPECT_EQ(st.far, cap > 0.0 ? 1 : 0);
        for (int s = 0; s < 8; s++) {
            EXPECT_EQ(in[0].flag[static_cast<size_t>(s)], cap > 0.0 ? gv2::NetCorner::Far : gv2::NetCorner::Refined) << s << " cap " << cap;
            if (cap > 0.0) EXPECT_EQ(in[0].uv[static_cast<size_t>(s)], in[0].raw[static_cast<size_t>(s)]);
        }
    }
}

TEST(NetRefine, AStackedGateMakesTheFacingCornersAbstain) {
    cv::Mat img(540, 960, CV_8UC3, cv::Scalar(90, 100, 95));
    const std::array<cv::Point2d, 8> top = gate8(480.0, 150.0, 100.0), bottom = gate8(480.0, 350.0, 100.0);   // outer bar on outer bar
    draw_ring(img, top);
    draw_ring(img, bottom);
    gv2::NetRefiner R(cam960(), gv2::CornerConfig(), cfg_cpu());
    std::vector<gv2::NetRefineCorners> in(1);
    in[0].uv = jitter(top);
    gv2::NetRefineStats st;
    R.frame(img, in, st);
    // the top gate's outer BR / BL face the bottom gate; its outer TL / TR and the opening's corners do not
    EXPECT_GE(in[0].foreign[6], 0.10f);
    EXPECT_GE(in[0].foreign[7], 0.10f);
    EXPECT_EQ(in[0].flag[6], gv2::NetCorner::Foreign);
    EXPECT_EQ(in[0].flag[7], gv2::NetCorner::Foreign);
    EXPECT_EQ(in[0].uv[6], in[0].raw[6]);
    EXPECT_LT(in[0].foreign[4], 0.10f);
    EXPECT_LT(in[0].foreign[5], 0.10f);
    EXPECT_EQ(in[0].flag[4], gv2::NetCorner::Refined);
    EXPECT_EQ(in[0].flag[5], gv2::NetCorner::Refined);
    EXPECT_EQ(st.foreign, 2);
}

TEST(NetRefine, TheGpuMeasuresWhatTheCpuMeasures) {
    if (!(gv2::gpu::built() && gv2::gpu::available())) GTEST_SKIP() << "no CUDA: " << gv2::gpu::status();
    cv::Mat img(540, 960, CV_8UC3, cv::Scalar(90, 100, 95));
    const std::array<cv::Point2d, 8> a = gate8(300.4, 270.2, 120.0), b = gate8(700.7, 260.9, 80.0);
    draw_ring(img, a);
    draw_ring(img, b);
    cv::Mat noise(img.size(), CV_16SC3);
    cv::randn(noise, cv::Scalar(0, 0, 0), cv::Scalar(4, 4, 4));
    cv::Mat img16;
    img.convertTo(img16, CV_16SC3);
    img16 += noise;
    img16.convertTo(img, CV_8UC3);
    gv2::NetRefineConfig g = cfg_cpu(0.25);
    g.gpu = true;
    gv2::NetRefiner Rc(cam960(), gv2::CornerConfig(), cfg_cpu(0.25)), Rg(cam960(), gv2::CornerConfig(), g);
    std::vector<gv2::NetRefineCorners> c(2), d(2);
    c[0].uv = d[0].uv = jitter(a);
    c[1].uv = d[1].uv = jitter(b);
    gv2::NetRefineStats sc, sg;
    Rc.frame(img, c, sc);
    Rg.frame(img, d, sg);
    EXPECT_GT(sg.gpu_edges, 0);
    EXPECT_FALSE(sg.gpu_failed);
    for (size_t i = 0; i < 2; i++)
        for (size_t s = 0; s < 8; s++) {
            EXPECT_EQ(c[i].flag[s], d[i].flag[s]);
            EXPECT_EQ(c[i].uv[s].x, d[i].uv[s].x);   // bit for bit
            EXPECT_EQ(c[i].uv[s].y, d[i].uv[s].y);
        }
}

TEST(NetRefine, TheWeightedRefitLeansTowardTheHeavierCorners) {
    const gv2::Cam cam = cam960();
    const std::vector<cv::Point3d> obj = {{-0.7493, 0.7493, 0}, {0.7493, 0.7493, 0}, {0.7493, -0.7493, 0}, {-0.7493, -0.7493, 0},
                                          {-1.349375, 1.349375, 0}, {1.349375, 1.349375, 0}, {1.349375, -1.349375, 0}, {-1.349375, -1.349375, 0}};
    const cv::Vec3d rv(0.05, 0.3, 0.02), tv(0.2, -0.1, 6.0);
    std::vector<cv::Point2d> proj;
    cv::projectPoints(obj, rv, tv, cam.K, cam.dist, proj);
    std::array<cv::Point2f, 8> uv8;
    for (size_t s = 0; s < 8; s++) uv8[s] = cv::Point2f(static_cast<float>(proj[s].x), static_cast<float>(proj[s].y));
    uv8[5].x += 4.0f;                               // one corner 4 px off
    gv2::SubsetSolution sol;
    sol.rvec = rv, sol.tvec = tv;
    sol.used_mask.fill(true);
    std::array<double, 8> w_eq, w_down;
    w_eq.fill(1.0);
    w_down.fill(1.0);
    w_down[5] = 1.0 / 16.0;                         // that corner's sigma 4x the others'
    gv2::SubsetSolution a = sol, b = sol;
    ASSERT_TRUE(gv2::NetRefiner::weighted_refit(uv8, w_eq, 1.4986, 2.69875, cam, a));
    ASSERT_TRUE(gv2::NetRefiner::weighted_refit(uv8, w_down, 1.4986, 2.69875, cam, b));
    EXPECT_GT(b.residuals_px[5], a.residuals_px[5]);   // down-weighted: the fit follows the other seven
    double ra = 0, rb = 0;
    for (size_t s = 0; s < 8; s++)
        if (s != 5) ra += a.residuals_px[s], rb += b.residuals_px[s];
    EXPECT_LT(rb, ra);
    EXPECT_EQ(b.n_pts, 8);
}

TEST(NetRefine, NetStageRecordsTheCornerFlags) {
    cv::Mat img(540, 960, CV_8UC3, cv::Scalar(90, 100, 95));
    const std::array<cv::Point2d, 8> truth = gate8(480.0, 270.0, 150.0);
    draw_ring(img, truth);
    gv2::DriverConfig dc;
    dc.detect.K = cv::Matx33d(700, 0, 480, 0, 700, 270, 0, 0, 1);
    dc.judge = dc.detect;
    dc.filter = dc.detect;
    gv2::NetInstance n;
    n.score = 0.9f;
    const std::array<cv::Point2d, 8> j = jitter(truth);
    for (int s = 0; s < 8; s++) {
        n.kpts[2 * s] = j[static_cast<size_t>(s)].x, n.kpts[2 * s + 1] = j[static_cast<size_t>(s)].y;
        n.kconf[s] = 0.9;
    }
    n.box[0] = 330, n.box[1] = 120, n.box[2] = 630, n.box[3] = 420;
    gv2::NetStageConfig off, on;
    on.refine = cfg_cpu(0.25);
    gv2::NetStage s_off(dc, off), s_on(dc, on);
    const gv2::NetStageResult r0 = s_off.frame(img, {n}), r1 = s_on.frame(img, {n});
    ASSERT_EQ(r1.corners.size(), 1u);
    EXPECT_EQ(r1.refine.refined, 8);
    EXPECT_EQ(r0.refine.attempted, 0);
    for (const gv2::SightingOut& s : r0.sightings) EXPECT_EQ(s.corner_flags, "rrrrrrrr");
    for (const gv2::SightingOut& s : r1.sightings) EXPECT_EQ(s.corner_flags, "RRRRRRRR");
    ASSERT_EQ(r1.inst_of.size(), r1.sightings.size());
}
