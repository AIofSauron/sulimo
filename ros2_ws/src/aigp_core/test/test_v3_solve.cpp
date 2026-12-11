// The corner stage's v3_fast() solves (native/detector_v2/corners_pose_fast.hpp) against the OpenCV reference
// (corners_pose.cpp, the path with v3_fast() off): pose::solve_square on synthetic gate squares (the same solutions in
// the same order, each one's position, rotation and max residual within tolerance), pose::leave_one_out on synthetic
// eight-corner gates (the same demoted corners and pose), and Cam::undistort / redistort. Prints the two square solves'
// per-call time (this machine) for the record.
//
//   colcon test --packages-select aigp_core   (or build/aigp_core/test_v3_solve)
#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <array>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>

#include "detector_v2/corners_pose.hpp"
#include "detector_v2/corners_pose_fast.hpp"
#include "detector_v2/gate_v2_core.hpp"

namespace {

using gv2::Cam;
using gv2::Pts2d;
using gv2::SubsetSolution;

// frodo's calibration (calibration/frodo/camera_intrinsics.json) at the 960-wide tap
Cam frodo_cam(int ncoef) {
    cv::Matx33d K(1276.9084557881886 / 2, 0, 967.810711370412 / 2, 0, 1273.8304185660522 / 2, 508.04608197197643 / 2, 0, 0, 1);
    const double d5[5] = {0.07928068316462006, -0.3142087139753978, 0.0003065179183941016, -0.00192907110030887,
                          0.28905872567207097};
    cv::Mat dist;
    if (ncoef > 0) {
        dist = cv::Mat::zeros(1, ncoef, CV_64F);
        for (int i = 0; i < std::min(ncoef, 5); i++) dist.at<double>(0, i) = d5[i];
        if (ncoef >= 8) dist.at<double>(0, 5) = 0.01;   // a rational term, to exercise k4..k6
    }
    return Cam(K, dist, 960, 540);
}

struct Case {
    cv::Point2d uv[4];
    double size_m;
};

// a square of side size_m at range r, yawed / pitched / rolled, projected with OpenCV, then noised; `bite` moves one
// corner by that many pixels (a bitten / wrong corner: the twins then fit worse and the rescue is exercised). False when
// a corner is behind the camera or projects outside the frame by more than a quarter of it (no detector produces those,
// and the distortion polynomial is meaningless there).
bool make_case(std::mt19937& rng, const Cam& cam, double size_m, double r, double yaw, double pitch, double roll,
               double noise_px, double bite_px, Case& c) {
    std::uniform_real_distribution<double> U(-1, 1);
    const std::vector<cv::Point3d> obj = gv2::pose::obj_square(size_m);
    cv::Matx33d Ry(std::cos(yaw), 0, std::sin(yaw), 0, 1, 0, -std::sin(yaw), 0, std::cos(yaw));
    cv::Matx33d Rx(1, 0, 0, 0, std::cos(pitch), -std::sin(pitch), 0, std::sin(pitch), std::cos(pitch));
    cv::Matx33d Rz(std::cos(roll), -std::sin(roll), 0, std::sin(roll), std::cos(roll), 0, 0, 0, 1);
    // the object's +Y up and +Z toward the camera (OpenCV camera: +Y down, looking down +Z): pi about X
    cv::Matx33d flip(1, 0, 0, 0, -1, 0, 0, 0, -1);
    cv::Matx33d R = Rz * Rx * Ry * flip;
    cv::Vec3d rv;
    cv::Rodrigues(R, rv);
    cv::Vec3d tv(U(rng) * 0.3 * r, U(rng) * 0.15 * r, r);
    for (const cv::Point3d& X : obj)
        if ((R * cv::Vec3d(X.x, X.y, X.z) + tv)[2] < 0.3) return false;
    std::vector<cv::Point2d> pr;
    cv::projectPoints(obj, rv, tv, cam.K, cam.dist, pr);
    c.size_m = size_m;
    std::normal_distribution<double> N(0, 1);
    for (int i = 0; i < 4; i++) {
        c.uv[i] = cv::Point2d(pr[i].x + noise_px * N(rng), pr[i].y + noise_px * N(rng));
        if (!(c.uv[i].x > -0.25 * cam.w && c.uv[i].x < 1.25 * cam.w && c.uv[i].y > -0.25 * cam.h && c.uv[i].y < 1.25 * cam.h))
            return false;
    }
    if (bite_px > 0) {
        const int k = static_cast<int>(rng() % 4);
        const double a = U(rng) * 3.14159;
        c.uv[k] += cv::Point2d(bite_px * std::cos(a), bite_px * std::sin(a));
    }
    return true;
}

double rot_deg(const cv::Matx33d& A, const cv::Matx33d& B) {
    const cv::Matx33d D = A.t() * B;
    const double c = std::max(-1.0, std::min(1.0, (D(0, 0) + D(1, 1) + D(2, 2) - 1.0) * 0.5));
    return std::acos(c) * 180.0 / M_PI;
}

std::vector<SubsetSolution> solve(const Case& c, const Cam& cam, bool fast) {
    gv2::set_v3_fast(fast);
    std::vector<SubsetSolution> s = gv2::pose::solve_square(c.uv, c.size_m, cam);
    gv2::set_v3_fast(false);
    return s;
}

std::vector<Case> cases(const Cam& cam, int n, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> U(0, 1);
    std::vector<Case> out;
    while (static_cast<int>(out.size()) < n) {
        const int i = static_cast<int>(out.size());
        const double size = (i % 2) ? 2.7 : 1.5;
        const double r = 1.5 + 18.0 * U(rng) * U(rng);
        const double yaw = (U(rng) * 2 - 1) * 1.2, pitch = (U(rng) * 2 - 1) * 0.3, roll = (U(rng) * 2 - 1) * 0.2;
        const double noise = (i % 5 == 0) ? 0.0 : 0.6 * U(rng);
        const double bite = (i % 7 == 0) ? 4.0 + 10.0 * U(rng) : 0.0;
        Case c;
        if (make_case(rng, cam, size, r, yaw, pitch, roll, noise, bite, c)) out.push_back(c);
    }
    // fronto-parallel, noiseless: IPPE's singular case, which the DLT rescue exists for
    for (int i = 0; i < 20; i++) {
        Case c;
        if (make_case(rng, cam, 1.5, 2.0 + i, 0.0, 0.0, 0.0, 0.0, 0.0, c)) out.push_back(c);
    }
    return out;
}

struct Stats {
    std::vector<double> dpos_rel, drot, drep;
    int n = 0, mismatch_dup = 0, mismatch = 0, first_better = 0, first_worse = 0, other_worse = 0;
};

bool same_pose(const SubsetSolution& x, const SubsetSolution& y) {
    return rot_deg(x.R, y.R) < 0.01 && cv::norm(x.tvec - y.tvec) < 1e-4 * std::max(1.0, x.range_m);
}

// The FIRST solution is what every caller ranks by (the quad ranking's residual, pick_twin's fallback) and must be the
// same pose, or a better fit. A later one is a twin or the rescue: where the reference's own LM ends far from a minimum (an
// exactly fronto-parallel square's degenerate twin, a 4-14 px bitten corner's wrong twin) the two paths can stop at
// different iterates; those may differ, but the fast one may not be the WORSE fit by more than 1 % (other_worse). A list
// one longer than the other whose extra solution duplicates one already in it is the rescue's `< sols[0]` test decided by
// rounding (the rescue converged onto a twin): the same poses (mismatch_dup), not a different answer.
Stats compare(const Cam& cam, const std::vector<Case>& cs) {
    Stats st;
    for (const Case& c : cs) {
        const std::vector<SubsetSolution> a = solve(c, cam, false), b = solve(c, cam, true);
        st.n++;
        if (a.empty() && b.empty()) continue;
        if (a.size() != b.size()) {
            const std::vector<SubsetSolution>& lo = a.size() < b.size() ? a : b;
            const std::vector<SubsetSolution>& hi = a.size() < b.size() ? b : a;
            bool dup = hi.size() == lo.size() + 1;
            if (dup) {
                // every solution of the longer list is the same pose as one of the shorter's
                for (const SubsetSolution& x : hi) {
                    bool any = false;
                    for (const SubsetSolution& y : lo) any = any || same_pose(x, y);
                    dup = dup && any;
                }
            }
            if (dup) st.mismatch_dup++;
            else st.mismatch++;
        }
        if (a.empty() || b.empty()) continue;
        const size_t n = std::min(a.size(), b.size());
        for (size_t k = 0; k < n; k++) {
            const double dr = rot_deg(a[k].R, b[k].R);
            if (dr > 0.01) {
                const bool worse = b[k].reproj_max_px > 1.01 * a[k].reproj_max_px + 1e-6;
                if (k == 0) (worse ? st.first_worse : st.first_better)++;
                else if (worse && a.size() == b.size()) st.other_worse++;
                continue;
            }
            st.dpos_rel.push_back(cv::norm(a[k].tvec - b[k].tvec) / std::max(1e-9, a[k].range_m));
            st.drot.push_back(dr);
            st.drep.push_back(std::fabs(a[k].reproj_max_px - b[k].reproj_max_px));
        }
    }
    return st;
}

double pct(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[static_cast<size_t>(std::min<double>(v.size() - 1, std::floor(p / 100.0 * (v.size() - 1) + 0.5)))];
}

void expect_close(const Stats& st, const char* what) {
    std::printf("[%s] %d quads; list length differs %d (+%d where the extra one duplicates a pose already listed); first "
                "solution a different pose %d (a better fit: %d); later solution a worse fit %d; the same pose: |dt|/range "
                "p50 %.2e p90 %.2e max %.2e, drot p50 %.2e p90 %.2e max %.2e deg, dreproj p50 %.2e p90 %.2e max %.2e px\n",
                what, st.n, st.mismatch, st.mismatch_dup, st.first_worse + st.first_better, st.first_better,
                st.other_worse, pct(st.dpos_rel, 50), pct(st.dpos_rel, 90), pct(st.dpos_rel, 100), pct(st.drot, 50),
                pct(st.drot, 90), pct(st.drot, 100), pct(st.drep, 50), pct(st.drep, 90), pct(st.drep, 100));
    // a different answer downstream: at most 0.5 % of the quads
    EXPECT_LE(st.mismatch, st.n / 200) << what;
    EXPECT_LE(st.mismatch_dup, st.n / 200) << what;
    EXPECT_LE(st.first_worse, st.n / 200) << what;
    EXPECT_LE(st.other_worse, st.n / 200) << what;
    // the same minimum: p90 far below any physical tolerance (0.1 mm per 10 m, 0.001 deg, 0.001 px), the worst within
    // 1e-4 of range / 0.01 deg / 0.01 px
    EXPECT_LT(pct(st.dpos_rel, 90), 1e-5) << what;
    EXPECT_LT(pct(st.drot, 90), 1e-3) << what;
    EXPECT_LT(pct(st.drep, 90), 1e-3) << what;
    EXPECT_LT(pct(st.dpos_rel, 100), 1e-4) << what;
    EXPECT_LT(pct(st.drot, 100), 0.01) << what;
    EXPECT_LT(pct(st.drep, 100), 0.01) << what;
}

TEST(V3Solve, MatchesOpenCvFiveCoefficients) {
    const Cam cam = frodo_cam(5);
    expect_close(compare(cam, cases(cam, 2000, 1)), "k1 k2 p1 p2 k3");
}

TEST(V3Solve, MatchesOpenCvNoDistortion) {
    const Cam cam = frodo_cam(0);
    expect_close(compare(cam, cases(cam, 1000, 2)), "no distortion");
}

TEST(V3Solve, MatchesOpenCvRational) {
    const Cam cam = frodo_cam(8);
    expect_close(compare(cam, cases(cam, 1000, 3)), "rational k4..k6");
}

// a model the fast path does not evaluate (thin prism: 12 coefficients) takes the OpenCV path, bit for bit
TEST(V3Solve, UnsupportedModelIsTheReference) {
    const Cam cam = frodo_cam(12);
    gv2::pose::fastsq::CamModel m;
    EXPECT_FALSE(gv2::pose::fastsq::cam_model(cam, m));
    for (const Case& c : cases(cam, 100, 4)) {
        const std::vector<SubsetSolution> a = solve(c, cam, false), b = solve(c, cam, true);
        ASSERT_EQ(a.size(), b.size());
        for (size_t k = 0; k < a.size(); k++) {
            EXPECT_EQ(a[k].tvec, b[k].tvec);
            EXPECT_EQ(a[k].rvec, b[k].rvec);
            EXPECT_EQ(a[k].reproj_max_px, b[k].reproj_max_px);
        }
    }
}

// non-finite corners: both paths return no solution
TEST(V3Solve, NonFiniteCorners) {
    const Cam cam = frodo_cam(5);
    std::mt19937 rng(5);
    Case c;
    ASSERT_TRUE(make_case(rng, cam, 1.5, 5.0, 0.3, 0.0, 0.0, 0.0, 0.0, c));
    c.uv[2].x = std::numeric_limits<double>::quiet_NaN();
    EXPECT_TRUE(solve(c, cam, false).empty());
    EXPECT_TRUE(solve(c, cam, true).empty());
}

// rodrigues / rodrigues_inv against cv::Rodrigues, including near 0 and near pi
TEST(V3Solve, Rodrigues) {
    std::mt19937 rng(6);
    std::uniform_real_distribution<double> U(-1, 1);
    for (int i = 0; i < 500; i++) {
        double r[3] = {U(rng), U(rng), U(rng)};
        const double scale = (i % 3 == 0) ? 1e-7 : (i % 3 == 1) ? 1.0 : 3.14159 / std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]) * 0.99999;
        for (double& v : r) v *= scale;
        double R[9], r2[3];
        gv2::pose::fastsq::rodrigues(r, R);
        cv::Matx33d Rc;
        cv::Rodrigues(cv::Vec3d(r[0], r[1], r[2]), Rc);
        for (int k = 0; k < 9; k++) EXPECT_NEAR(R[k], Rc.val[k], 1e-12);
        gv2::pose::fastsq::rodrigues_inv(R, r2);
        for (int k = 0; k < 3; k++) EXPECT_NEAR(r2[k], r[k], 1e-6);
    }
}

// pose::leave_one_out on the eight-corner gate (some corners dropped, one sometimes moved off the gate): the same
// demoted slots and the same pose. The fast path keeps OpenCV's SQPNP and from-scratch ITERATIVE, so a different
// minimum is not expected at all; precision as solve_square's.
TEST(V3Solve, LeaveOneOut) {
    const Cam cam = frodo_cam(5);
    const gv2::CornerConfig cfg;
    const gv2::SpeedConfig speed;
    const std::vector<cv::Point3d> obj8 = gv2::pose::obj_gate8(cfg.inner_m, cfg.outer_m);
    std::mt19937 rng(9);
    std::uniform_real_distribution<double> U(0, 1);
    std::normal_distribution<double> N(0, 1);
    int n = 0, n_dem_diff = 0, n_pose_diff = 0, n_have_diff = 0;
    double max_dt = 0.0, max_dr = 0.0;
    while (n < 600) {
        Case sq;
        const double r = 2.0 + 18.0 * U(rng) * U(rng);
        if (!make_case(rng, cam, cfg.outer_m, r, (U(rng) * 2 - 1) * 1.0, (U(rng) * 2 - 1) * 0.2, (U(rng) * 2 - 1) * 0.1, 0.0, 0.0, sq))
            continue;
        // the outer square's own pose, then all eight corners through it
        gv2::set_v3_fast(false);
        const std::vector<SubsetSolution> s0 = gv2::pose::solve_square(sq.uv, cfg.outer_m, cam);
        if (s0.empty()) continue;
        std::vector<cv::Point2d> pr;
        cv::projectPoints(obj8, s0[0].rvec, s0[0].tvec, cam.K, cam.dist, pr);
        std::array<cv::Point2f, 8> uv8;
        std::array<bool, 8> mask8;
        for (int k = 0; k < 8; k++) {
            uv8[k] = cv::Point2f(static_cast<float>(pr[k].x + 0.4 * N(rng)), static_cast<float>(pr[k].y + 0.4 * N(rng)));
            mask8[k] = U(rng) > 0.15;
        }
        if (n % 3 == 0) {   // one corner off the gate: the check's job is to demote it
            const int k = static_cast<int>(rng() % 8);
            uv8[k].x += static_cast<float>(5.0 + 10.0 * U(rng));
        }
        n++;
        const SubsetSolution* init = (n % 2) ? &s0[0] : nullptr;
        const auto a = gv2::pose::leave_one_out(uv8, mask8, cfg, cam, speed, init);
        gv2::set_v3_fast(true);
        const auto b = gv2::pose::leave_one_out(uv8, mask8, cfg, cam, speed, init);
        gv2::set_v3_fast(false);
        if (a.second != b.second) n_dem_diff++;
        if (a.first.has_value() != b.first.has_value()) {
            n_have_diff++;
            continue;
        }
        if (!a.first) continue;
        const double dr = rot_deg(a.first->R, b.first->R), dt = cv::norm(a.first->tvec - b.first->tvec);
        if (dr > 0.01) {
            n_pose_diff++;
            continue;
        }
        max_dt = std::max(max_dt, dt);
        max_dr = std::max(max_dr, dr);
    }
    std::printf("[leave_one_out] %d fits: demoted set differs %d, pose present differs %d, a different pose %d; the same "
                "pose: max |dt| %.2e m, max drot %.2e deg\n", n, n_dem_diff, n_have_diff, n_pose_diff, max_dt, max_dr);
    EXPECT_LE(n_dem_diff, n / 200);
    EXPECT_EQ(n_have_diff, 0);
    EXPECT_LE(n_pose_diff, n / 200);
    EXPECT_LT(max_dt, 1e-5);
    EXPECT_LT(max_dr, 0.01);
}

// Cam::undistort / redistort under v3_fast_solve() (point by point) against OpenCV's undistortPoints / projectPoints:
// the same pixels to 1e-9 px, the same points left alone (outside [-w, 2w] x [-h, 2h], NaN)
TEST(V3Solve, CameraModel) {
    for (int ncoef : {5, 8}) {
        const Cam cam = frodo_cam(ncoef);
        std::mt19937 rng(8);
        std::uniform_real_distribution<double> U(-0.5, 1.5);
        Pts2d in;
        for (int i = 0; i < 2000; i++) in.push_back(cv::Point2d(U(rng) * cam.w, U(rng) * cam.h));
        in.push_back(cv::Point2d(-1.5 * cam.w, 10.0));
        in.push_back(cv::Point2d(std::numeric_limits<double>::quiet_NaN(), 10.0));
        Pts2d a, b, ra, rb;
        gv2::set_v3_fast(false);
        cam.undistort(in, a);
        cam.redistort(a, ra);
        gv2::set_v3_fast(true);
        cam.undistort(in, b);
        cam.redistort(a, rb);
        gv2::set_v3_fast(false);
        double du = 0.0, dr = 0.0;
        for (size_t i = 0; i < in.size(); i++) {
            if (std::isnan(in[i].x)) {
                EXPECT_TRUE(std::isnan(b[i].x));
                continue;
            }
            du = std::max(du, cv::norm(a[i] - b[i]));
            dr = std::max(dr, cv::norm(ra[i] - rb[i]));
        }
        EXPECT_EQ(b[in.size() - 2], in[in.size() - 2]);   // outside: unchanged
        std::printf("[camera %d coefficients] undistort max |d| %.2e px, redistort max |d| %.2e px\n", ncoef, du, dr);
        EXPECT_LT(du, 1e-9);
        EXPECT_LT(dr, 1e-9);
    }
}

// the per-call time of the two paths on the same quads (printed, not asserted: the machine is shared)
TEST(V3Solve, Timing) {
    const Cam cam = frodo_cam(5);
    const std::vector<Case> cs = cases(cam, 2000, 7);
    for (int fast = 0; fast < 2; fast++) {
        gv2::set_v3_fast(fast != 0);
        size_t n = 0;
        const auto t0 = std::chrono::steady_clock::now();
        for (int rep = 0; rep < 3; rep++)
            for (const Case& c : cs) n += gv2::pose::solve_square(c.uv, c.size_m, cam).size();
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        gv2::set_v3_fast(false);
        std::printf("[timing] %s solve_square: %.2f us per call (%zu solutions)\n", fast ? "v3_fast" : "OpenCV ",
                    us / (3.0 * cs.size()), n);
    }
}

}  // namespace
