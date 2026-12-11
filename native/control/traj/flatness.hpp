// flatness.hpp -- the reference attitude, thrust, body rates and their rates from a flat trajectory,
// with linear rotor drag: Faessler, Franchi & Scaramuzza, "Differential Flatness of Quadrotor Dynamics
// Subject to Rotor Drag for Accurate Tracking of High-Speed Trajectories", RA-L 3(2), 2018, sec. IV,
// eq. (7)-(30). With D = 0 the thrust and its direction are Mellinger & Kumar 2011's; the heading
// convention is Faessler's: x_B's horizontal projection points along psi.
//
// Frames are the stack's, NED world and FRD body; the paper's z-up world and body are reached by
// C = diag(1, -1, -1) on both (a rotation, and C D C = D), so the model it inverts is
//     v' = g e3 - c b3 - R D R^T v,     R' = R [w]x,     b3 = R e3 (body down, thrust along -b3).
#pragma once

#include <Eigen/Dense>

namespace traj {

struct FlatState {                 // NED; psi the heading, positive from north toward east
    Eigen::Vector3d p, v, a, j, s;
    double psi = 0.0, psi_d = 0.0, psi_dd = 0.0;
    // Optional full-attitude reference (28-column CSVs for inverted / Split-S trajectories; body FRD -> world NED).
    // When has_att is false (all 20-column tables), se3_tracker computes R, w, c from flat_ref() as before.
    bool has_att = false;
    Eigen::Quaterniond q{1.0, 0.0, 0.0, 0.0};
    Eigen::Vector3d w_ref = Eigen::Vector3d::Zero();
    double c_ref = 0.0;
};

struct FlatRef {
    Eigen::Matrix3d R;             // body FRD -> world NED
    double c = 0.0;                // mass-normalised collective thrust, m/s^2, along -b3
    double c_dot = 0.0;
    Eigen::Vector3d w, w_dot;      // body rates FRD, rad/s, rad/s^2
};

// D: the mass-normalised linear rotor-drag coefficients (dx, dy, dz), 1/s
// drag_kq: isotropic quadratic fuselage drag coefficient k_q (1/m; a_quad = -k_q |v| v). Default 0 = legacy exact.
FlatRef flat_ref(const FlatState& x, const Eigen::Vector3d& D, double g = 9.80665, double drag_kq = 0.0);

// Singularity-free Hopf-fibration / quaternion-continuous attitude & body-rate reference along an arbitrary
// (including inverted / Split-S) thrust curve, anchored to a previous body frame R_prev (body FRD -> world NED)
// so attitude evolves continuously across 90 deg and 180 deg with zero horizontal-yaw flip.
// For the first point, pass R_prev = upright frame facing x.psi (or Identity).
FlatRef flat_ref_continuous(const FlatState& x, const Eigen::Vector3d& D, const Eigen::Matrix3d& R_prev,
                            double g = 9.80665, double drag_kq = 0.0, double c_min = 0.2 * 9.80665);

}  // namespace traj
