// A propeller's thrust and drag torque from its coefficients (docs/architecture/simulator.md §3.2):
//
//   T = C_T(J) rho n^2 D^4,  Q = C_P(J) rho n^2 D^5 / 2 pi,  n = omega / 2 pi,  J = V_a / (n D)
//
// V_a is the air's speed into the disc along the rotor axis, climb positive. C_T0 and C_P0 are the
// static values; the shape against J is a measured curve normalised to them. In descent (J < 0)
// the curve's first segment is extrapolated; past half the hover induced velocity (the vortex
// ring state, where momentum theory has no solution) J is held and the force says so.
#pragma once

#include <vector>

namespace aigp {
namespace sim {

// C_T / C_T0 and C_P / C_P0 against J >= 0, normalised to the static values
struct PropCurve {
    std::vector<double> j, ct, cp;
};

// The Master Airscrew G/F 8x4 (2-blade) in the UIUC wind tunnel at 6005 rpm
// (magf_8x4_2894rd_6005), normalised to its static values at 6023 rpm (magf_8x4_static_2891rd:
// C_T 0.0916, C_P 0.0366). Its P/D 0.50 is the 3MR 8x4.1's 0.51.
PropCurve ma_gf_8x4_shape();

struct Prop {
    double diameter_m = 0.2032;
    double ct0 = 0.13, cp0 = 0.050;      // static; §6: the nearest 3-blade 8" data
    PropCurve shape = ma_gf_8x4_shape();
};

struct RotorForce {
    double thrust_n = 0.0, torque_nm = 0.0;
    bool vortex_ring = false;            // descending faster than half the induced velocity
};

// omega rad/s (>= 0), v_axial m/s (climb positive), rho kg/m^3
RotorForce rotor_force(const Prop& prop, double omega, double v_axial, double rho);

// the rotor speed (rad/s) at which the static thrust is `thrust_n`
double omega_for_thrust(const Prop& prop, double thrust_n, double rho);

}  // namespace sim
}  // namespace aigp
