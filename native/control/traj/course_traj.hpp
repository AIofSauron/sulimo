// course_traj.hpp -- the course as one timed min-snap trajectory: keyframes in, a flyable trajectory out.
//
//   fit                 the min-snap x, y, z (r = 4) and the yaw (r = 2) through the keyframes for given
//                       segment times (minsnap.hpp)
//   optimise_ratios     the segment-time RATIOS that minimise the snap at a fixed total time (Richter et
//                       al. sec. 3.4, 3.6: the ratios do not depend on the total, so they are found first,
//                       ignoring the limits)
//   scale_to_limits     then ONE factor on every segment time (Mellinger & Kumar sec. V-A1: a uniformly
//                       slower trajectory is the same path, and any limit is met slow enough), the fastest
//                       whose peaks stay inside the limits less a margin -- a DFBC tracks a feasible
//                       reference as well as an NMPC but degrades on an infeasible one (Sun et al. 2022)
//   clearance           the prop circle against every gate's four members and the floor; a segment that
//                       hits gets a midpoint keyframe and the whole is refitted (Richter sec. 3.5)
#pragma once

#include <string>
#include <vector>

#include <Eigen/Dense>

#include "control/traj/flatness.hpp"
#include "control/traj/minsnap.hpp"

namespace traj {

struct Keyframe {                 // NED
    Eigen::Vector3d p;
    double psi = 0.0;
    bool psi_fixed = false;       // the heading is a keyframe here (gates, the ends); free elsewhere
};

struct Gate {
    std::string label;
    Eigen::Vector3d centre, axis; // the opening's centre and its horizontal through-direction, NED
};

struct GateFrame {                // the PQ1 gates (gate_detector.py: 1.4986 m opening, 2.69875 m frame)
    double inner = 1.4986, outer = 2.69875, depth = 0.05;
};

struct Limits {
    double tilt_max = 0.0, c_min = 0.0, c_max = 0.0, rate_max = 0.0, v_max = 0.0;
    double margin = 0.0;          // the peaks must stay under (1 - margin) of each limit (c_min: over (1 + margin))
    Eigen::Vector3d D = Eigen::Vector3d::Zero();
    double drag_kq = 0.0;         // 1/m; isotropic quadratic fuselage drag (-drag_kq |v| v), 0 = linear-only
    bool allow_inverted = false;  // true: allow tilt > 90 deg (Split-S) using singularity-free parallel transport
};

struct Trajectory {
    Poly1D x, y, z, psi;
    double duration() const { return x.duration(); }
    FlatState at(double t) const;
};

struct Peaks {
    double tilt = 0.0, c_min = 1e300, c_max = 0.0, rate = 0.0, v = 0.0;
};

Trajectory fit(const std::vector<Keyframe>& kf, const std::vector<double>& T);
double snap_cost(const Trajectory& tr);           // x + y + z
std::vector<double> optimise_ratios(const std::vector<Keyframe>& kf, std::vector<double> T, int iters);
// per-segment time optimisation against lim (each segment scaled by its own peak utilisation with
// neighbour smoothing, then re-enforced globally by scale_to_limits) so straights run at full envelope
// instead of being held down by the single tightest corner
std::vector<double> optimise_per_segment(const std::vector<Keyframe>& kf, std::vector<double> T, const Limits& lim,
                                         int outer_iters = 60);
Peaks peaks(const Trajectory& tr, const Eigen::Vector3d& D, double dt, double drag_kq = 0.0, bool allow_inverted = false);
bool within(const Peaks& pk, const Limits& lim);
// Sample a trajectory into a full-attitude (has_att = true) RefTable-compatible vector of FlatStates using
// singularity-free S^2 parallel transport + upright yaw blending, with exact Lie-algebra body rates.
std::vector<FlatState> sample_full_attitude(const Trajectory& tr, const Eigen::Vector3d& D, double drag_kq, double dt,
                                            double c_min = 0.2 * 9.80665, double yaw_blend_rate = 6.0);
// Same full-attitude S^2 transport + upright yaw blending applied to pre-sampled rows (e.g. after yaw_se3.py).
std::vector<FlatState> build_full_attitude(std::vector<FlatState> rows, const Eigen::Vector3d& D, double drag_kq, double dt,
                                           double c_min = 0.2 * 9.80665, double yaw_blend_rate = 6.0);
// the fastest uniform scaling of T inside the limits (bisection to 0.1 %); throws if none up to 100x
Trajectory scale_to_limits(const std::vector<Keyframe>& kf, const std::vector<double>& T, const Limits& lim,
                           double* alpha_out);

struct Clearance {
    double margin_m = 1e300;      // least distance from the prop circle to a member (negative: a hit)
    double t = 0.0;
    std::string where;
};
Clearance clearance(const Trajectory& tr, const std::vector<Gate>& gates, const GateFrame& gf, double radius,
                    double floor_min_m, double dt);

}  // namespace traj
