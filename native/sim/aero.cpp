// The airframe's aerodynamics: see aero.hpp.
#include "sim/aero.hpp"

#include <algorithm>
#include <cmath>

namespace aigp {
namespace sim {

Eigen::Vector3d rotor_drag(const Aero& a, double mass_kg, double omega_ratio, const Eigen::Vector3d& v_rotor) {
    return -(mass_kg / 4.0) * omega_ratio * Eigen::Vector3d(a.d_x * v_rotor.x(), a.d_y * v_rotor.y(), a.d_z * v_rotor.z());
}

Eigen::Vector3d body_drag(const Aero& a, double rho, const Eigen::Vector3d& v_body) {
    return -0.5 * rho * a.body_cda_m2 * v_body.norm() * v_body;
}

double ground_effect(double r, double h, double d, double b, double kb) {
    h = std::max(h, 0.5 * r);
    const double r2 = r * r, h4 = 4.0 * h * h;
    const double cb = (r / (4.0 * h)) * (r / (4.0 * h));
    const double neighbour = r2 * h / std::pow(d * d + h4, 1.5) + 0.5 * r2 * h / std::pow(2.0 * d * d + h4, 1.5);
    const double body = 2.0 * r2 * h * kb / std::pow(b * b + h4, 1.5);
    return 1.0 / (1.0 - cb - neighbour - body);
}

}  // namespace sim
}  // namespace aigp
