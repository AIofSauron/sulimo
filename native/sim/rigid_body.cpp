// A rigid body carrying spinning rotors: see rigid_body.hpp.
#include "sim/rigid_body.hpp"

namespace aigp {
namespace sim {

BodyRate body_rate(const Body& b, const BodyState& s, const Eigen::Vector3d& f_body, const Eigen::Vector3d& tau_body,
                   const Eigen::Vector3d& h_rotor) {
    BodyRate r;
    r.p = s.v;
    r.v = s.q.toRotationMatrix() * f_body / b.mass_kg + Eigen::Vector3d(0.0, 0.0, GRAVITY);
    const Eigen::Quaterniond qd = s.q * Eigen::Quaterniond(0.0, s.w.x(), s.w.y(), s.w.z());
    r.q = 0.5 * Eigen::Vector4d(qd.w(), qd.x(), qd.y(), qd.z());
    r.w = b.inertia.ldlt().solve(tau_body - s.w.cross(b.inertia * s.w + h_rotor));
    return r;
}

}  // namespace sim
}  // namespace aigp
