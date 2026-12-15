// The corner stage's solves under v3_fast_solve() (gate_v2_core.hpp: v3_fast() AND set_v3_fast_solve, on by default) --
// the V3-on-GPU push's CPU answer for them (2026-11-16). They cannot be batched onto the GPU without serial waits: per
// candidate the quad ranking's solves need the refined quads, the derivation needs their IPPE pairs, the per-corner
// refinement needs the derivation, the leave-one-out needs the refinement and each of its rounds the round before, so a
// frame would pay 3-6 CPU waits on the GPU (~0.1 ms each on the Orin) for work this file does in ~11 us a solve on the CPU
// (OpenCV: ~220-370 us).
//
// Transcribed from OpenCV's ippe.cpp (BSD-3-Clause, Copyright 2017 Toby Collins) and CvLevMarq; see THIRD_PARTY_NOTICES.md.
//
// pose::solve_square: the IPPE_SQUARE twins, their polish and their _make_solution, and the DLT-seeded rescue, in
// fixed-size doubles with no cv::Mat and no heap allocation but the result vector. pose::leave_one_out / solve_points: the
// seeded ITERATIVE and every polish pass (SQPNP and the from-scratch ITERATIVE stay OpenCV's calls, corners_pose.cpp).
// Cam::undistort / redistort: the same model point by point. NOT bit-identical to the OpenCV path: the same algorithms
// on the same inputs,
//   - cv::undistortPoints' five fixed-point iterations, done once per quad;
//   - IPPE (Collins & Bartoli 2014) on the analytic square homography: OpenCV's IPPE::PoseSolver::solveSquare, both
//     twins, ordered by their normalised-image residual as solvePnPGeneric orders them;
//   - each polish pass is cv::solvePnP(SOLVEPNP_ITERATIVE, useExtrinsicGuess) re-done: CvLevMarq's own schedule
//     (lambda 1e-3, x10 / /10, 20 iterations, FLT_EPSILON relative step) on the same pixel residuals of the same
//     rvec/tvec parametrisation, the Jacobian analytic (the left Jacobian of SO(3) for d(Rx)/drvec) and the 6x6 normal
//     equations solved by Cholesky instead of SVD;
//   - the rescue's from-scratch ITERATIVE: cvFindExtrinsicCameraParams2's planar initialisation (the homography of the
//     square, decomposed; for four points it is the exact one IPPE used) and the same LM;
//   - the polish loop, the stable sort and the fallback rule are corners_pose.cpp's, unchanged.
// What differs is rounding and, where the LM is not converged after 20 iterations, the iterate: the per-solve
// differences are measured by v3_gsc_bench --sq-check and the unit test (ros2_ws/src/aigp_core/test/test_v3_solve.cpp).
// With v3_fast() off nothing in this file is entered.
#pragma once
#include <vector>

#include "gate_v2_core.hpp"

namespace gv2 {
namespace pose {
namespace fastsq {

// The pinhole + Brown-Conrady model cv::projectPoints evaluates: fx, fy, cx, cy (K's skew ignored, as OpenCV does)
// and k1 k2 p1 p2 k3 k4 k5 k6 (zeros past the camera's own count).
struct CamModel {
    double fx = 1, fy = 1, cx = 0, cy = 0;
    double k[8] = {0, 0, 0, 0, 0, 0, 0, 0};
};
// false: a distortion model this file does not evaluate (thin-prism / tilted: more than 8 coefficients), and the
// caller keeps the OpenCV path
bool cam_model(const Cam& cam, CamModel& m);

// cv::projectPoints of n points (n <= 8) under (rvec, tvec)
void project(const CamModel& m, const double (*obj)[3], int n, const double r[3], const double t[3], double (*out)[2]);

// One cv::solvePnP(SOLVEPNP_ITERATIVE, useExtrinsicGuess = true) from (r, t), in place. n in [4, 8]. False only when the
// normal equations are not positive definite at the first step (the pose is left untouched).
bool lm_refine(const CamModel& m, const double (*obj)[3], const double (*uv)[2], int n, double r[3], double t[3]);

// cv::undistortPoints(K, dist) of one pixel (five fixed-point iterations): distorted pixel -> normalised
void undistort_point(const CamModel& m, double u, double v, double& x, double& y);

// corners_pose.cpp polish_impl's loop over lm_refine. Returns the LM passes run.
int polish(const CamModel& m, const double (*obj)[3], const double (*uv)[2], int n, double r[3], double t[3],
           int max_passes);

// _make_solution(obj, uv, rvec, tvec, K, dist, mask8=None) on n points
SubsetSolution make_solution(const CamModel& m, const double (*obj)[3], const double (*uv)[2], int n, const double r[3],
                             const double t[3]);

// pose::solve_square. False: not handled here (cam_model refused), `out` untouched.
bool solve_square(const cv::Point2d uv4[4], double size_m, const Cam& cam, double fallback_px,
                  std::vector<SubsetSolution>& out);

// Rodrigues both ways (cv::Rodrigues' formulas; the matrix -> vector one without its SVD re-orthonormalisation)
void rodrigues(const double r[3], double R[9]);
void rodrigues_inv(const double R[9], double r[3]);

}  // namespace fastsq
}  // namespace pose
}  // namespace gv2
