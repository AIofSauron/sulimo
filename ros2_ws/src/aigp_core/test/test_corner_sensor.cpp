// The simulator's perfect-corner camera (native/sim/corner_sensor.hpp) on a plain pinhole: where a
// gate lands in the picture, what the stack's PnP makes of its corners, when it is out of the
// picture, past the far bound, or behind a nearer gate's frame.
//
//   colcon test --packages-select aigp_core   (or build/aigp_core/test_corner_sensor)
#include <gtest/gtest.h>

#include <cmath>
#include <random>

#include "sim/corner_sensor.hpp"

using aigp::sim::CornerSensor;
using aigp::sim::CornerSensorCfg;
using aigp::sim::Gate;
using aigp::sim::GateFrame;
using aigp::sim::GateView;
using aigp::sim::Vec3;

namespace {

constexpr double DEG = 3.14159265358979323846 / 180.0;

CornerSensorCfg pinhole(double tilt_deg = 0.0) {
    CornerSensorCfg c;
    c.cam.fx = c.cam.fy = 600.0;
    c.cam.cx = 480.0;
    c.cam.cy = 270.0;
    c.cam.width = 960;
    c.cam.height = 540;
    c.cam.tilt_deg = tilt_deg;
    c.noise_px = 0.0;
    return c;
}

// a gate `range` m north of the drone at the drone's height, flown northward (the drone looks through it)
Gate ahead(double range, double east = 0.0) { return Gate{"g", Vec3(range, east, 0.0), Vec3(1.0, 0.0, 0.0)}; }

const GateView* view_of(const aigp::sim::CornerFrame& f, int gate) {
    for (const auto& v : f.views)
        if (v.gate == gate) return &v;
    return nullptr;
}

}  // namespace

TEST(CornerSensor, GateDeadAheadLandsMidPictureAndRangesByThePnP) {
    const GateFrame fr;
    CornerSensor cs(pinhole(), {ahead(8.0)}, fr);
    std::mt19937 rng(1);
    const auto f = cs.measure(Vec3(0, 0, 0), Eigen::Quaterniond::Identity(), rng);
    const GateView* v = view_of(f, 0);
    ASSERT_NE(v, nullptr);
    EXPECT_NEAR(v->u, 480.0, 1e-6);
    EXPECT_NEAR(v->v, 270.0, 1e-6);
    // the face toward the camera is depth/2 = 0.05 m nearer: 600 x 2.69875 / 7.95 = 203.68 px
    EXPECT_NEAR(v->size_px, 600.0 * fr.outer / (8.0 - fr.depth / 2.0), 0.05);
    EXPECT_NEAR(v->roll_deg, 0.0, 1e-6);
    EXPECT_EQ(v->n_outer, 4);
    EXPECT_EQ(v->n_inner, 4);
    EXPECT_EQ(v->used, 1);          // the outer square's PnP
    EXPECT_EQ(v->published, 1);     // ranged
    ASSERT_EQ(f.sightings.size(), 1u);
    EXPECT_NEAR(f.sightings[0].pos_body.norm(), 8.0, 0.06) << "PnP range " << f.sightings[0].pos_body.norm();
    EXPECT_NEAR(f.sightings[0].pos_body.y(), 0.0, 0.01);
}

TEST(CornerSensor, BankedDroneRollsTheGateTheOtherWay) {
    CornerSensor cs(pinhole(), {ahead(8.0)}, GateFrame{});
    std::mt19937 rng(2);
    // 30 deg right wing down: the gate appears turned 30 deg anticlockwise (y down, + clockwise)
    const Eigen::Quaterniond q(Eigen::AngleAxisd(30.0 * DEG, Eigen::Vector3d::UnitX()));
    const GateView* v = view_of(cs.measure(Vec3(0, 0, 0), q, rng), 0);
    ASSERT_NE(v, nullptr);
    EXPECT_NEAR(v->roll_deg, -30.0, 0.01);
}

TEST(CornerSensor, CameraTwentyFiveUpCannotSeeAGateAtItsOwnHeightFromLevel) {
    // half the picture's height is atan(270 / 600) = 24.2 deg: a gate dead level is 25 deg below the boresight
    CornerSensor cs(pinhole(25.0), {ahead(8.0)}, GateFrame{});
    std::mt19937 rng(3);
    const auto f = cs.measure(Vec3(0, 0, 0), Eigen::Quaterniond::Identity(), rng);
    const GateView* v = view_of(f, 0);
    ASSERT_NE(v, nullptr);
    EXPECT_FALSE(v->centre_in_image);
    EXPECT_NEAR(v->el_deg, 25.0, 0.01);
    EXPECT_EQ(v->published, 0);
    EXPECT_TRUE(f.sightings.empty());
    // pitched 25 deg nose down, the same gate is back in the middle
    const Eigen::Quaterniond nose_down(Eigen::AngleAxisd(-25.0 * DEG, Eigen::Vector3d::UnitY()));
    const GateView* w = view_of(cs.measure(Vec3(0, 0, 0), nose_down, rng), 0);
    ASSERT_NE(w, nullptr);
    EXPECT_NEAR(w->v, 270.0, 0.5);
    EXPECT_EQ(w->published, 1);
}

TEST(CornerSensor, PastTheFarBoundIsBearingOnly) {
    CornerSensor cs(pinhole(), {ahead(25.0)}, GateFrame{});
    std::mt19937 rng(4);
    const GateView* v = view_of(cs.measure(Vec3(0, 0, 0), Eigen::Quaterniond::Identity(), rng), 0);
    ASSERT_NE(v, nullptr);
    EXPECT_EQ(v->used, 1);
    EXPECT_EQ(v->published, 2);
}

TEST(CornerSensor, ANearerGatesFrameHidesTheCornersBehindIt) {
    std::mt19937 rng(5);
    // directly behind at twice the range, the far gate's outer corners appear at +-0.675 m in the
    // near gate's plane, inside its 0.749 m half opening: nothing hidden
    CornerSensor straight(pinhole(), {ahead(6.0), ahead(12.0)}, GateFrame{});
    const GateView* a = view_of(straight.measure(Vec3(0, 0, 0), Eigen::Quaterniond::Identity(), rng), 1);
    ASSERT_NE(a, nullptr);
    EXPECT_EQ(a->n_hidden, 0);
    EXPECT_EQ(a->published, 1);
    // 0.5 m to the east, its two right outer corners fall at 0.925 m, on the near frame's band
    CornerSensor shifted(pinhole(), {ahead(6.0), ahead(12.0, 0.5)}, GateFrame{});
    const GateView* b = view_of(shifted.measure(Vec3(0, 0, 0), Eigen::Quaterniond::Identity(), rng), 1);
    ASSERT_NE(b, nullptr);
    EXPECT_EQ(b->n_hidden, 2);
    EXPECT_EQ(b->n_outer, 2);
    EXPECT_EQ(b->used, 2);          // the opening's four are still clear: the inner PnP
}
