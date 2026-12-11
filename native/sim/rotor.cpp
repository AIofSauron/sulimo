// A propeller's thrust and drag torque: see rotor.hpp.
#include "sim/rotor.hpp"

#include <algorithm>
#include <cmath>

namespace aigp {
namespace sim {

namespace {
constexpr double PI = 3.14159265358979323846;

// linear in x through the table, its end segments extrapolated
double interp(const std::vector<double>& xs, const std::vector<double>& ys, double x) {
    size_t k = 1;
    while (k + 1 < xs.size() && x > xs[k]) ++k;
    const double t = (x - xs[k - 1]) / (xs[k] - xs[k - 1]);
    return ys[k - 1] + t * (ys[k] - ys[k - 1]);
}
}  // namespace

PropCurve ma_gf_8x4_shape() {
    const double ct_static = 0.0916, cp_static = 0.0366;
    const std::vector<double> j = {0.0,   0.114, 0.142, 0.175, 0.204, 0.235, 0.268, 0.297, 0.330,
                                   0.354, 0.392, 0.418, 0.450, 0.478, 0.506, 0.536, 0.568, 0.603};
    const std::vector<double> ct = {0.0916, 0.0827, 0.0798, 0.0762, 0.0725, 0.0683, 0.0635, 0.0593, 0.0537,
                                    0.0495, 0.0432, 0.0385, 0.0324, 0.0271, 0.0218, 0.0161, 0.0094, 0.0023};
    const std::vector<double> cp = {0.0366, 0.0370, 0.0370, 0.0372, 0.0369, 0.0364, 0.0356, 0.0345, 0.0333,
                                    0.0320, 0.0300, 0.0281, 0.0255, 0.0235, 0.0210, 0.0183, 0.0154, 0.0118};
    PropCurve c;
    c.j = j;
    for (double x : ct) c.ct.push_back(x / ct_static);
    for (double x : cp) c.cp.push_back(x / cp_static);
    return c;
}

RotorForce rotor_force(const Prop& prop, double omega, double v_axial, double rho) {
    RotorForce f;
    if (omega <= 0.0) return f;
    const double n = omega / (2.0 * PI), d = prop.diameter_m;
    const double area = PI * d * d / 4.0;
    const double t_static = prop.ct0 * rho * n * n * d * d * d * d;
    const double v_h = std::sqrt(t_static / (2.0 * rho * area));
    if (v_axial < -0.5 * v_h) {
        f.vortex_ring = true;
        v_axial = -0.5 * v_h;
    }
    const double j = v_axial / (n * d);
    f.thrust_n = t_static * interp(prop.shape.j, prop.shape.ct, j);
    f.torque_nm = prop.cp0 * interp(prop.shape.j, prop.shape.cp, j) * rho * n * n * d * d * d * d * d / (2.0 * PI);
    return f;
}

double omega_for_thrust(const Prop& prop, double thrust_n, double rho) {
    const double d = prop.diameter_m;
    return 2.0 * PI * std::sqrt(std::max(thrust_n, 0.0) / (prop.ct0 * rho * d * d * d * d));
}

}  // namespace sim
}  // namespace aigp
