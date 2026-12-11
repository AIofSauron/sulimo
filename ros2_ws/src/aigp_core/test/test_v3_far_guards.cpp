// The two V3 publish guards of 2026-11-20 (the long-gap work on 0135 / 0200):
//   gv2::subset_affine_cos (publish_v2.cpp, DET_V3_SUBSET_CENTRE_MAX_SHEAR): |cos| between the images of the gate's two
//     axes under the affine subset_centre fits -- ~0 for an upright square (also turned about its upright, also rolled),
//     large for three corners no square can show, NaN where subset_centre takes the similarity;
//   gv2::quad_opening_red (frame_v2.cpp, DET_V3_FAR_RED_HOLE_MAX): the mean red dominance over a corner quad's opening --
//     the inner square only, not the ring around it.
// and the two of 2026-11-21 (the wrong V3 rows on 0135 / 0200):
//   gv2::subset_affine_stretch (publish_v2.cpp, DET_V3_SUBSET_CENTRE_MAX_STRETCH): |x axis| / |y axis| of that affine --
//     <= 1 for an upright square turned about its upright, > 1.4 for an outer corner placed across the gate;
//   gv2::partial_level_tilt_deg (frame_v2.cpp, DET_V3_PARTIAL_LEVEL_MAX_TILT_DEG): a partial fit's normal (module camera
//     frame fwd, right, down) against the level attitude's horizontal -- 0 for an upright gate whatever the drone's roll and
//     pitch, the lean of the plane otherwise.
//
//   colcon test --packages-select aigp_core   (or build/aigp_core/test_v3_far_guards)
#include <gtest/gtest.h>

#include <cmath>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include "detector_v2/frame_v2.hpp"
#include "detector_v2/publish_v2.hpp"

namespace {

const double kInnerHalf = 1.4986 / 2.0, kOuterHalf = 2.69875 / 2.0;
const double kSq[4][2] = {{-1.0, -1.0}, {1.0, -1.0}, {1.0, 1.0}, {-1.0, 1.0}};

// the gate's eight corners (inner TL, TR, BR, BL, then the outer ones) under u = c + A (x, y)
void gate_uv8(const double A[4], double cu, double cv_, float uv8[16]) {
    for (int i = 0; i < 8; i++) {
        const double h = i < 4 ? kInnerHalf : kOuterHalf;
        const double x = kSq[i % 4][0] * h, y = kSq[i % 4][1] * h;
        uv8[2 * i] = static_cast<float>(cu + A[0] * x + A[1] * y);
        uv8[2 * i + 1] = static_cast<float>(cv_ + A[2] * x + A[3] * y);
    }
}

bool present_of(const char* bits, bool* p) {
    for (int i = 0; i < 8; i++) p[i] = bits[i] == '1';
    return true;
}

}  // namespace

TEST(SubsetAffineCos, UprightSquareTurnedOrRolledIsPerpendicular) {
    bool p[8];
    present_of("10010001", p);              // the clipped gate's set: inner TL, inner BL, outer BL
    float uv8[16];
    const double s = 120.0;
    for (double yaw_cos : {1.0, 0.7, 0.4}) {
        for (double roll_deg : {0.0, 20.0, -35.0}) {
            const double r = roll_deg * M_PI / 180.0, c = std::cos(r), sn = std::sin(r);
            const double A[4] = {s * yaw_cos * c, -s * sn, s * yaw_cos * sn, s * c};   // R(roll) diag(cos yaw, 1)
            gate_uv8(A, 480.0, 270.0, uv8);
            const double cs = gv2::subset_affine_cos(uv8, p, kInnerHalf, kOuterHalf);
            EXPECT_LT(cs, 1e-6) << "yaw cos " << yaw_cos << " roll " << roll_deg;
            double ctr[2];
            ASSERT_TRUE(gv2::subset_centre(uv8, p, kInnerHalf, kOuterHalf, ctr));
            EXPECT_NEAR(ctr[0], 480.0, 1e-3);
            EXPECT_NEAR(ctr[1], 270.0, 1e-3);
        }
    }
}

TEST(SubsetAffineCos, MisplacedOuterCornerIsSheared) {
    bool p[8];
    present_of("10010001", p);
    float uv8[16];
    const double A[4] = {100.0, 0.0, 0.0, 127.0};
    gate_uv8(A, 480.0, 270.0, uv8);
    // 0135 f1704: the outer BL found on the border's side, half the ring's height above its true place
    uv8[2 * 7 + 1] -= static_cast<float>(0.5 * 127.0 * (kOuterHalf - kInnerHalf));
    EXPECT_GT(gv2::subset_affine_cos(uv8, p, kInnerHalf, kOuterHalf), 0.4);
}

TEST(SubsetAffineCos, NothingToCheckWithTwoCornersOrOneLine) {
    bool p[8];
    float uv8[16];
    const double A[4] = {100.0, 0.0, 0.0, 100.0};
    gate_uv8(A, 480.0, 270.0, uv8);
    present_of("10010000", p);              // two corners: the similarity
    EXPECT_TRUE(std::isnan(gv2::subset_affine_cos(uv8, p, kInnerHalf, kOuterHalf)));
    present_of("10011000", p);              // inner TL, BL, outer TL: not on one line of the model -> affine
    EXPECT_FALSE(std::isnan(gv2::subset_affine_cos(uv8, p, kInnerHalf, kOuterHalf)));
}

TEST(SubsetAffineStretch, UprightSquareTurnedIsNotStretched) {
    bool p[8];
    present_of("10010001", p);
    float uv8[16];
    const double s = 120.0;
    for (double yaw_cos : {1.0, 0.7, 0.4}) {
        for (double roll_deg : {0.0, 20.0, -35.0}) {
            const double r = roll_deg * M_PI / 180.0, c = std::cos(r), sn = std::sin(r);
            const double A[4] = {s * yaw_cos * c, -s * sn, s * yaw_cos * sn, s * c};
            gate_uv8(A, 480.0, 270.0, uv8);
            EXPECT_NEAR(gv2::subset_affine_stretch(uv8, p, kInnerHalf, kOuterHalf), yaw_cos, 1e-5);
        }
    }
}

TEST(SubsetAffineStretch, OuterCornerAcrossTheGateIsStretched) {
    bool p[8];
    present_of("10010001", p);
    float uv8[16];
    const double A[4] = {90.0, 0.0, 0.0, 190.0};
    gate_uv8(A, 760.0, 210.0, uv8);
    // 0135 f1702: the outer BL found 190 px left of the border, with the opening's left edge (inner TL, BL) in place
    uv8[2 * 7] -= 190.0f;
    EXPECT_LT(gv2::subset_affine_cos(uv8, p, kInnerHalf, kOuterHalf), 0.4);   // the shear does not show it
    EXPECT_GT(gv2::subset_affine_stretch(uv8, p, kInnerHalf, kOuterHalf), 1.4);
    present_of("10010000", p);
    EXPECT_TRUE(std::isnan(gv2::subset_affine_stretch(uv8, p, kInnerHalf, kOuterHalf)));
}

TEST(QuadOpeningRed, MeasuresTheOpeningNotTheRing) {
    // a 200 px gate: red ring, grey opening; then the same ring with a red opening
    cv::Mat img(540, 960, CV_8UC3, cv::Scalar(90, 90, 90));
    const double q[8] = {380, 170, 580, 170, 580, 370, 380, 370};
    cv::rectangle(img, cv::Point(380, 170), cv::Point(580, 370), cv::Scalar(30, 30, 220), cv::FILLED);
    const double k = kInnerHalf / kOuterHalf;
    const int hi = static_cast<int>(std::lround(100 * k));
    cv::rectangle(img, cv::Point(480 - hi + 1, 270 - hi + 1), cv::Point(480 + hi - 1, 270 + hi - 1),
                  cv::Scalar(90, 90, 90), cv::FILLED);
    const double grey = gv2::quad_opening_red(img, q, k, 4);
    EXPECT_LT(grey, 15.0);                   // the opening is background (its rim pixels only are red)
    cv::rectangle(img, cv::Point(380, 170), cv::Point(580, 370), cv::Scalar(30, 30, 220), cv::FILLED);
    EXPECT_NEAR(gv2::quad_opening_red(img, q, k, 4), 190.0, 1e-9);   // solid red: R - max(G, B) = 220 - 30
    const double degenerate[8] = {10, 10, 10, 10, 10, 10, 10, 10};
    EXPECT_TRUE(std::isnan(gv2::quad_opening_red(img, degenerate, k, 4)));
}

// The level frame through aigp::upright_from_rp (the attitude the node and the bench hand over): a gate plane that stands
// upright in the world reads 0 deg whatever the drone's roll / pitch and the gate's yaw; one leaning by L reads L.
TEST(PartialLevelTilt, UprightGateReadsZeroUnderAnyAttitude) {
    const double D2R = 3.141592653589793 / 180.0;
    for (double roll : {-20.0, 0.0, 6.2}) {
        for (double pitch : {-12.0, -2.2, 0.0, 9.0}) {
            const aigp::Upright lv = aigp::upright_from_rp(roll * D2R, pitch * D2R, 0.0);
            for (double yaw : {0.0, 30.0, -60.0}) {
                for (double lean : {0.0, 5.0, 17.6}) {
                    // the gate's normal in the world (NED): horizontal at `yaw`, tipped down by `lean` towards +z
                    const double nw[3] = {std::cos(lean * D2R) * std::cos(yaw * D2R), std::cos(lean * D2R) * std::sin(yaw * D2R),
                                          std::sin(lean * D2R)};
                    // into the body (FRD): R^T with R = Rz(0) Ry(pitch) Rx(roll), the yaw left out (the level frame has none)
                    const double cr = std::cos(roll * D2R), sr = std::sin(roll * D2R), cp = std::cos(pitch * D2R), sp = std::sin(pitch * D2R);
                    const double R[3][3] = {{cp, sp * sr, sp * cr}, {0.0, cr, -sr}, {-sp, cp * sr, cp * cr}};
                    double nb[3];
                    for (int i = 0; i < 3; i++) nb[i] = R[0][i] * nw[0] + R[1][i] * nw[1] + R[2][i] * nw[2];
                    // the module camera frame is the body frame for a level-mounted camera (fwd, right, down)
                    EXPECT_NEAR(gv2::partial_level_tilt_deg(nb, lv), lean, 1e-9) << roll << " " << pitch << " " << yaw;
                }
            }
        }
    }
}

// The mount's tilt: a camera pitched up by t sees the world's down tipped towards its forward axis; a plane upright in the
// world still reads 0 in that camera's frame
TEST(PartialLevelTilt, CameraTiltIsTakenOut) {
    const double t = 20.0 * 3.141592653589793 / 180.0;
    const aigp::Upright lv = aigp::upright_from_rp(0.0, 0.0, t);
    // a horizontal world normal straight ahead, in the camera (fwd, right, down) of a camera pitched up by t
    const double nc[3] = {std::cos(t), 0.0, std::sin(t)};
    EXPECT_NEAR(gv2::partial_level_tilt_deg(nc, lv), 0.0, 1e-9);
    const double flat[3] = {1.0, 0.0, 0.0};   // the camera's own axis: tipped by t out of the world's horizontal
    EXPECT_NEAR(gv2::partial_level_tilt_deg(flat, lv), 20.0, 1e-9);
}
