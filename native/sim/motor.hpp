// A brushless motor under an open-loop duty ESC, as a DC motor (docs/architecture/simulator.md §3.3):
//
//   d V_bus = R i + omega / K_v,   J_r omega' = k_t (i - i_0) - Q(omega),   k_t = 1 / K_v (SI)
//
// The ESC is assumed to switch complementarily (DShot ESCs brake actively), so i goes negative when
// the back-EMF passes the applied voltage. The winding's inductance is neglected (its time
// constant is microseconds). Spool lag, the voltage dependence and the ceiling come out of this.
#pragma once

namespace aigp {
namespace sim {

struct Motor {
    double kv_rpm_per_v = 1100.0;        // Bilbo 0007, props off (§6)
    double r_ohm = 0.065;                // phase to phase
    double i0_a = 1.0;                   // no-load current
    double j_rotor = 2.5e-5;             // prop + bell, about the axis, kg m^2
    double esc_eff = 0.95;

    double kv_rad() const;               // rad/s per V
    double kt() const;                   // N m per A
};

// the winding current (A) at duty `d` (0..1) of `v_bus`, turning at `omega` rad/s
double motor_current(const Motor& m, double d, double v_bus, double omega);
// the shaft torque (N m) of winding current `i`: k_t (i - i_0), the friction smoothed through 0
double motor_torque(const Motor& m, double i, double omega);

}  // namespace sim
}  // namespace aigp
