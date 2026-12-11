// rung0.hpp -- the tracker on the simplest plant that still has the effects it must survive: a rigid body
// whose body rates and collective thrust are each a first-order lag on the command (the FC's rate loop,
// the motors), rotor drag, a thrust map that may be off, state latency and a headwind window, and
// optionally Betaflight's ANGLE mode in front of the rate loop (what the stack flies). Truth
// state, no vision. It is a unit-level check of the control law, below the simulator's rungs (SIM_PLAN.md).
#pragma once

#include <cmath>

#include <Eigen/Dense>

#include "control/traj/se3_tracker.hpp"

namespace traj {

struct PlantCase {
    double latency_s = 0.0;           // the state the controller sees is this old
    double thrust_gain = 1.0;         // the true thrust per throttle against the map's (0.85: a 15 % weak map)
    Eigen::Vector3d D_plant{0.24, 0.24, 0.0};
    double drag_kq_plant = 0.0;       // 1/m; plant isotropic quadratic fuselage drag (-drag_kq_plant |v| v)
    double wind_t = -1.0, wind_s = 0.0, wind_k = 0.0;   // a headwind: -wind_k v over [wind_t, wind_t + wind_s]
    double tau_rate = 0.03, tau_thrust = 0.04;           // s, estimates (the measured ANGLE loop is 0.17 s)
    // ANGLE (Betaflight 4.4 pidLevel): the tracker's roll_des/pitch_des, capped at level_limit, become the
    // roll and pitch rate setpoints level_gain (angle_des - angle); yaw stays w_des.z. level_gain is
    // angle_level_strength / 10, Gollum's profile 2: strength 50, level_limit 55 (FC dump 2026-09-22_1_acclpf10).
    // A first-order attitude response of 1 / level_gain = 0.2 s on top of tau_rate. Off = RATE (w_des itself).
    // Fitted to the SITL (run 0008, stick to attitude, 1.1-1.6 deg rms): K 5.0, tau_rate 0.01-0.02, dead time 0.04 s.
    bool angle = false;
    double level_gain = 5.0, level_limit = 55.0 * M_PI / 180.0;
    double cmd_delay_s = 0.0;         // the commands reach the FC this late (MSP, RC smoothing)
    double ctl_dt = 0.01;             // s, the tracker's tick (the stack's control tick is 50 Hz: 0.02)
    double settle_s = 10.0;           // held at the end, to see the steady error
    double c_floor = 0.0;             // m/s^2; physical minimum thrust at floor stick (e.g. dyn_idle ~0.55-0.65 g), 0 = off
    double airmode_rate_gain = 0.0;   // (m/s^2)/(rad/s); extra collective floor under high roll/pitch rate demand at low stick, 0 = off
    Eigen::Vector3d start_off = Eigen::Vector3d::Zero();   // m NED, off the reference's first row at the start
};

struct FlightResult {
    double e_max = 0.0, e_end = 0.0, a_fb_max = 0.0, t_end = 0.0, tilt_max = 0.0;
    double e_rms = 0.0;
    double w_max = 0.0;               // rad/s, the largest body rate commanded on any axis
    bool completed = false;
};

// the tracker at 1 / ctl_dt on the plant at 1 kHz
FlightResult fly(const RefTable& ref, const Se3Gains& g, const PlantCase& pc);

}  // namespace traj
