// A brushless motor as a DC motor: see motor.hpp.
#include "sim/motor.hpp"

#include <cmath>

namespace aigp {
namespace sim {

namespace {
constexpr double PI = 3.14159265358979323846;
constexpr double FRICTION_SMOOTH_RAD_S = 10.0;   // the no-load torque fades in over the first 10 rad/s
}  // namespace

double Motor::kv_rad() const { return kv_rpm_per_v * 2.0 * PI / 60.0; }
double Motor::kt() const { return 1.0 / kv_rad(); }

double motor_current(const Motor& m, double d, double v_bus, double omega) {
    return (d * v_bus - omega / m.kv_rad()) / m.r_ohm;
}

double motor_torque(const Motor& m, double i, double omega) {
    return m.kt() * (i - m.i0_a * std::tanh(omega / FRICTION_SMOOTH_RAD_S));
}

}  // namespace sim
}  // namespace aigp
