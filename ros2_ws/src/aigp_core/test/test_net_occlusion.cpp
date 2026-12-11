// NetStage's occlusion-aware corner admission (CornerConfig::occlusion_fit, native/detector_v2/net_stage.cpp): a net corner on, or
// within the 0.3-bar edge band of, the ring of a NEARER instance is a nearer gate's post hiding it and is held out of the fit.
// A far gate seen through a near gate's opening with its left side behind the near gate's left post (frodo_0200 gate 7, 2026-11-10).
//
//   colcon test --packages-select aigp_core   (or build/aigp_core/test_net_occlusion)
#include <gtest/gtest.h>

#include <cmath>

#include "detector_v2/net_stage.hpp"

namespace {

using gv2::NetInstance;

// a concentric gate (outer 2.69875 m, opening 1.4986 m) of `range` m seen head on by a pinhole fx = 800 at (cx, cy)
NetInstance gate_at(double range, double cx, double cy) {
    const double fx = 800.0;
    const double ho = 0.5 * fx * 2.69875 / range, hi = 0.5 * fx * 1.4986 / range;
    NetInstance n;
    n.score = 0.9f;
    const double sx[4] = {-1, 1, 1, -1}, sy[4] = {-1, -1, 1, 1};     // TL TR BR BL, image y down
    for (int q = 0; q < 4; q++) {
        n.kpts[2 * q] = cx + sx[q] * hi, n.kpts[2 * q + 1] = cy + sy[q] * hi;
        n.kpts[2 * (4 + q)] = cx + sx[q] * ho, n.kpts[2 * (4 + q) + 1] = cy + sy[q] * ho;
    }
    for (int s = 0; s < 8; s++) n.kconf[s] = 0.9;
    n.box[0] = cx - ho, n.box[1] = cy - ho, n.box[2] = cx + ho, n.box[3] = cy + ho;
    return n;
}

gv2::DriverConfig config(bool occlusion_fit) {
    gv2::DriverConfig dc;
    dc.detect.K = cv::Matx33d(800, 0, 480, 0, 800, 270, 0, 0, 1);
    dc.detect.corners.occlusion_fit = occlusion_fit;
    dc.judge = dc.detect;
    dc.filter = dc.detect;
    return dc;
}

}  // namespace

TEST(NetOcclusion, FarCornersBehindNearPostAreHeldOut) {
    const cv::Mat img(540, 960, CV_8UC3, cv::Scalar(90, 90, 90));
    const NetInstance near_gate = gate_at(5.0, 480, 270);       // outer 264..696, opening 360..600 (left post 264..360)
    const NetInstance far_gate = gate_at(16.0, 420, 270);       // outer-left x 352 (on the post), inner-left x 382 (in the band)
    const std::vector<NetInstance> both = {near_gate, far_gate};
    gv2::NetStage off(config(false), gv2::NetStageConfig{});
    gv2::NetStage on(config(true), gv2::NetStageConfig{});
    EXPECT_EQ(off.frame(img, both).n_corners, 16u);
    const gv2::NetStageResult r = on.frame(img, both);
    EXPECT_EQ(r.n_corners, 16u - 4u);                           // outer TL/BL and inner TL/BL held out; the near gate keeps all 8
    EXPECT_EQ(on.frame(img, {far_gate}).n_corners, 8u);         // alone it is not behind anything
    EXPECT_EQ(on.frame(img, {near_gate}).n_corners, 8u);
}

TEST(NetOcclusion, GateInTheOpeningCentreIsUntouchedAndPeersAtOneRangeDoNotHideEachOther) {
    const cv::Mat img(540, 960, CV_8UC3, cv::Scalar(90, 90, 90));
    gv2::NetStage on(config(true), gv2::NetStageConfig{});
    // far gate wholly inside the near opening: no corner on the ring or in its band
    EXPECT_EQ(on.frame(img, {gate_at(5.0, 480, 270), gate_at(16.0, 480, 270)}).n_corners, 16u);
    // two gates at the same range overlapping (the 9t / 9b stack): neither is nearer by a gate width
    EXPECT_EQ(on.frame(img, {gate_at(8.0, 400, 270), gate_at(8.0, 440, 270)}).n_corners, 16u);
}
