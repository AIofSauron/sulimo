// upright.hpp -- flight_client/gate_upright.py in C++: the frame the detector's "the gate stands
// upright" tests read a PnP normal in (--gate-upright, 2026-10-14).
//
// A frame's Upright is the world's down direction at its capture, in the body frame (fwd, right,
// down) and in the OpenCV camera frame (right, down, forward) through the mount's tilt. The caller
// computes it once a frame from the attitude it already has (the vision worker from the FC's roll
// and pitch at t_cap, gate_upright.Upright.from_rp; the ROS detector node from its level_rp; the
// simulator's corner camera from the true attitude) and passes a POINTER to every site; nullptr is
// the test that flew, exactly: |n_body.z| and |n_cv.y|.
//
// The dot products are written in the Python's order, left to right, and build.sh compiles with
// -ffp-contract=off, so the C++ and gate_upright.tilt_body / tilt_cv agree to the bit.
#pragma once

#include <cmath>

namespace aigp {

struct Upright {
    double down_body[3] = {0.0, 0.0, 1.0};
    double down_cv[3] = {0.0, 1.0, 0.0};
};

// gate_upright.Upright(down_body, camera_tilt_rad)
inline Upright upright_from_down(const double down_body[3], double camera_tilt_rad) {
    Upright u;
    for (int i = 0; i < 3; ++i) u.down_body[i] = down_body[i];
    const double ct = std::cos(camera_tilt_rad), st = std::sin(camera_tilt_rad);
    const double cx = ct * down_body[0] - st * down_body[2];
    const double cz = st * down_body[0] + ct * down_body[2];
    u.down_cv[0] = down_body[1];
    u.down_cv[1] = cz;
    u.down_cv[2] = cx;
    return u;
}

// gate_upright.Upright.from_rp(roll, pitch, camera_tilt_rad): the third row of Ry(pitch) Rx(roll)
inline Upright upright_from_rp(double roll, double pitch, double camera_tilt_rad) {
    const double cr = std::cos(roll), sr = std::sin(roll), cp = std::cos(pitch), sp = std::sin(pitch);
    const double d[3] = {-sp, sr * cp, cr * cp};
    return upright_from_down(d, camera_tilt_rad);
}

// gate_upright.Upright.as_tuple's six numbers (down_body x3, down_cv x3)
inline Upright upright_from6(const double v[6]) {
    Upright u;
    for (int i = 0; i < 3; ++i) {
        u.down_body[i] = v[i];
        u.down_cv[i] = v[3 + i];
    }
    return u;
}

// gate_upright.tilt_body: a body-frame unit normal's tilt statistic
inline double tilt_body(const double n[3], const Upright* up) {
    if (!up) return std::fabs(n[2]);
    const double* d = up->down_body;
    return std::fabs(n[0] * d[0] + n[1] * d[1] + n[2] * d[2]);
}

// gate_upright.tilt_cv: the same for an OpenCV-camera-frame normal (+y down)
inline double tilt_cv(const double n[3], const Upright* up) {
    if (!up) return std::fabs(n[1]);
    const double* d = up->down_cv;
    return std::fabs(n[0] * d[0] + n[1] * d[1] + n[2] * d[2]);
}

}  // namespace aigp
