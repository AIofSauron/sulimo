// gsc_reg.hpp -- the amodal registration term of GSC's published centre covariance (gsc_decide.cpp Ev; 2026-11-20). Header-only:
// tools/test_gsc_reg.py builds native/gsc/test_gsc_reg.cpp against it.
//
// WHY. GSC's centre covariance (Ev) is the cells' noise through the solver (c kappa s2 H^-1, c / kappa
// per range band): every cell's error independent once c has taken out its short-range correlation. A gate cut by the picture's edge
// has one more error that no cell count averages away: WHERE on the gate the visible cells are (the net's surface coordinates of the
// whole visible part shifted together). A common in-plane shift d of the coordinates moves the solved gate by R d, exactly, whatever
// the cells; it leaves no residual (s2 does not see it) and no spatial autocorrelation (c does not see it), and the bands' c / kappa
// were fitted on full views (the v2 labels skip cut gates). Measured on the held-out real logs (0127 / 0135 / 0200, 525 GSC rows
// against labels v2 + anchors + the 2026-11-20 gap-fill labels; never 0185): gates over 4.8 m cut by the frame edge are off by
// 2.4 px median / 5-6.5 px p90 at 640 px, along the cut (outward 2.4 px mean), against the claimed 1.1-1.3 px, and 9 of 150 such rows
// fell outside their own 99 % ellipse (full views 0 of 171, 0.3 px median); the same rows on the old v2 labels and on the anchors
// show the same outward error (+1.2-1.6 px), so it is GSC's, not the new labels'. So the published centre carries it:
//   Sigma_reg = s^2 (I - n n^T),  n the gate normal,  s = REG_K f_out r^2 / f   (m; f the 640 px focal length, r the range)
// f_out the fraction of the gate's outer outline (from the hypothesis' own pose) outside the picture: 0 for a full view (unchanged),
// s in pixels = REG_K f_out r (the cells cover more of the gate the farther it is). REG_K 0.5: the smallest of 0.25 / 0.5 / 0.75 / 1
// / 1.5 / 2 / 3 that holds >= 99 % of the cut far rows inside their 99 % ellipse (1 of 150; 0.25: 5 of 150); near cut gates (< 4.8 m)
// get 0.1-1.5 px, inside what their band already claims. Not a guard: it changes no estimate, only the covariance each one carries.
#pragma once

#include <cmath>

#include "gsc.hpp"

namespace gsc {
namespace reg {

constexpr double REG_K = 0.5;              // px of registration error per m of range for a fully cut outline (above)
constexpr int REG_N = 16;                  // outline samples per edge

// the fraction of the gate's outer outline (pose R, t: gate -> camera) outside the 640 x 360 picture; project(X, uv) is the camera's
// (Camera::project). A sample behind the camera (z < 0.1 m) or past the lens' normalized radius 1 (beyond the field of view, where the
// distortion polynomial folds back into the picture) counts as outside.
template <class Project>
double outline_out_fraction(const Project& project, const Mat3& R, const Vec3& t) {
    const double cx[4] = {-HO, HO, HO, -HO}, cy[4] = {-HO, -HO, HO, HO};
    int n = 0, out = 0;
    for (int e = 0; e < 4; ++e)
        for (int q = 0; q < REG_N; ++q, ++n) {
            const double s = static_cast<double>(q) / REG_N;
            const double gx = cx[e] + s * (cx[(e + 1) % 4] - cx[e]), gy = cy[e] + s * (cy[(e + 1) % 4] - cy[e]);
            double X[3];
            for (int i = 0; i < 3; ++i) X[i] = R(i, 0) * gx + R(i, 1) * gy + t[i];
            if (X[2] < 0.1 || (X[0] * X[0] + X[1] * X[1]) > X[2] * X[2]) {
                ++out;
                continue;
            }
            double uv[2];
            project(X, uv);
            if (!(uv[0] >= 0.0 && uv[0] < W && uv[1] >= 0.0 && uv[1] < H)) ++out;
        }
    return static_cast<double>(out) / n;
}

// the registration sigma (m): REG_K f_out r px at range r, through the 640 px focal length f
inline double sigma(double f_out, double r, double f) { return REG_K * f_out * r * r / f; }

// its covariance (camera frame): sigma^2 in the gate's plane, nothing along its normal (R's third column)
inline Mat3 cov(double sig, const Mat3& R) {
    const Vec3 n = R.col(2);
    return sig * sig * (Mat3::Identity() - n * n.transpose());
}

}  // namespace reg
}  // namespace gsc
