// A rigid body carrying spinning rotors, NED world and FRD body (docs/architecture/simulator.md
// §3.1; Mahony, Kumar & Corke 2012, IEEE RAM):
//
//   p' = v,   m v' = R f + m g e_z,   q' = 1/2 q (x) (0, w),
//   J w' = tau - w x (J w + h_r)
//
// f and tau are every force but gravity and every torque about the centre of mass, in the body;
// h_r is the rotors' angular momentum in the body (their gyroscopic term). The rotors' own
// acceleration reacts on the body through the motors' torque, which is in tau.
#pragma once

#include <Eigen/Dense>
#include <Eigen/Geometry>

namespace aigp {
namespace sim {

constexpr double GRAVITY = 9.80665;

struct Body {
    double mass_kg = 1.745;
    Eigen::Matrix3d inertia = Eigen::Vector3d(0.007, 0.009, 0.013).asDiagonal();
};

struct BodyState {
    Eigen::Vector3d p = Eigen::Vector3d::Zero(), v = Eigen::Vector3d::Zero();
    Eigen::Quaterniond q = Eigen::Quaterniond::Identity();   // FRD to NED
    Eigen::Vector3d w = Eigen::Vector3d::Zero();              // body rates, FRD
};

struct BodyRate {
    Eigen::Vector3d p, v;
    Eigen::Vector4d q;                   // (w, x, y, z)
    Eigen::Vector3d w;
};

BodyRate body_rate(const Body& b, const BodyState& s, const Eigen::Vector3d& f_body, const Eigen::Vector3d& tau_body,
                   const Eigen::Vector3d& h_rotor);

}  // namespace sim
}  // namespace aigp
