// se3_tracker.hpp -- the geometric tracking controller on a timed min-snap reference.
//
// The cascade of Faessler, Franchi & Scaramuzza 2018 sec. V (a position loop sending a thrust and body
// rates to the FC's rate controller: Betaflight owns the torque loop, so Lee's moment law is not used):
//   a_fb   = -Kp e_x - Kv e_v - Ki sat_sigma(e_i),  e_i = int(e_v + c1 e_x)     (Goodarzi, Lee & Lee 2013 (18), (20))
//            with e_x and e_v limited to e_x_max and e_v_max, and e_i held at +-sigma
//   F      = g e3 - a_ref - a_fb - R_ref D R_ref^T v_ref                         (Faessler (31), NED: c b3 = F)
//   b3_des = F / |F| (its tilt capped, the vertical kept), heading as the reference's (Faessler (33)-(35))
//            When allow_inverted is true: b3_des uses within_ref_cone (axial floored at max(c_min_inv, c_dir_floor)
//            so low-thrust noise does not snap 45 deg into Airmode spikes) and c_cmd = max(Ft_raw . b3, c_min_inv).
//   c_cmd  = F . b3, b3 the CURRENT body down axis                               (Lee, Leok & McClamroch 2010 (15))
//   w_des  = R^T R_des w_ref - kR e_R,  e_R = vee(R_des^T R - R^T R_des) / 2      (Lee (10), (11); Faessler (37))
// The reference (R_ref, w_ref) is the drag-aware flatness of the table at the reference time (flatness.hpp).
//
// The reference time: the clock, but never more than `lead_s` ahead of where the drone is on the path
// (a windowed projection onto the table), and never backwards. A drone that falls behind is held to the
// planned speed at its actual place instead of chasing the clock -- maneuver regulation (Hauser & Hindman
// 1995) with a bounded lead, which lets the reference leave a standstill.
#pragma once

#include <cmath>
#include <optional>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include "control/traj/flatness.hpp"

namespace traj {

// gen_traj's table, linearly interpolated between its rows
struct RefTable {
    std::vector<double> t, s;
    std::vector<FlatState> x;
    static RefTable load_csv(const std::string& path);
    double duration() const { return t.empty() ? 0.0 : t.back(); }
    FlatState at(double tq) const;
    // Rows before the first one, from rest at (p0, psi0) into it: a quintic in position and heading that meets the first row's
    // p, v, a, psi, psi_d and psi_dd. The table's own times stay as they are (the bridge is at t < t.front()). The time it
    // takes grows with the offset so that it tilts ~11 deg at most (1.85 m/s^2) up to 2 m. Returns it, s; 0 and no rows
    // within 5 cm and 2 deg
    double bridge_from(const Eigen::Vector3d& p0, double psi0);
    // the time of the row nearest p (position only) within [t_hint - back, t_hint + fwd]
    double project(const Eigen::Vector3d& p, double t_hint, double back, double fwd) const;
};

struct Se3Gains {
    // 1/s^2, 1/s, 1/s^3. What the stack flies is the command line's (--course-se3-kp, -kv, -ki, -kr: 10/10/12, 6/6/7,
    // 0.5/0.5/1, 12 since the 2026-11-11 tuning); these are the first estimates, which rung 0 and the unit tests keep
    Eigen::Vector3d kp{4.0, 4.0, 6.0}, kv{3.0, 3.0, 4.0}, ki{0.5, 0.5, 1.0};
    // Goodarzi's integral: e_v + c1 e_x, saturated per axis at sigma. Their condition (29) is ki sigma > the
    // force uncertainty: 2.5 m/s^2 here covers a thrust map 25 % off (PQ1's was 7 %, Frodo 0143-0145)
    double c1 = 1.0, sigma = 2.5;
    double kR = 6.0, kR_yaw = 3.0;    // rad/s per rad of attitude error
    double tilt_max = 0.0;            // rad, the cap on the commanded tilt (the reference's own is planned below it)
    // What the feedback sees of an error, and the most it may ask of the FC: an estimate that jumps a metre must not become a
    // 600 deg/s command. kv e_v_max > kp e_x_max, so the velocity loop still brakes against a limited position error (flown gains:
    // 6 > 5, 7 > 6). Raised 200 -> 300 deg/s (2026-12-08) for the 25 s lap table (151 deg/s planned feedforward rate, leaving
    // ~150 deg/s feedback margin inside Betaflight's 440 deg/s full stick)
    double e_x_max = 0.5, e_v_max = 1.0, w_max = 300.0 * M_PI / 180.0;   // m, m/s (both on the vector's length), rad/s (per axis)
    double lead_s = 0.3, back_s = 0.5, fwd_s = 1.5;
    Eigen::Vector3d D = Eigen::Vector3d::Zero();
    double drag_kq = 0.0;             // 1/m; isotropic quadratic fuselage drag (-drag_kq |v| v), 0 = legacy linear-only
    double thrust_exp = 2.0, idle = 0.06, max_throttle = 0.8;
    // Full SO(3) / Split-S & tilt-prioritized attitude control (Brescianini & D'Andrea 2018).
    // Both false by default -> legacy upright Lee attitude law, bit-for-bit identical on all existing runs.
    bool tilt_prioritized = false;
    bool allow_inverted = false;
    double c_min_inv = 0.2 * 9.80665;           // m/s^2; minimum collective thrust magnitude when allow_inverted is true
    double c_dir_floor = 0.55 * 9.80665;        // m/s^2; axial denominator floor in within_ref_cone (matches measured idle thrust floor ~0.55 g so low-g crests do not snap 45 deg into Airmode rate spikes)
    double tilt_dev_max = 45.0 * M_PI / 180.0;  // rad; max feedback thrust-vector deviation from b3_ref when inverted
    // latency compensation (Faessler et al. 2018 sec. VII-A compensate their 32 ms): the measured state is
    // carried forward this far through the model on the commands sent since; 0 = off
    double predict_s = 0.0;
    // of predict_s, the part that is the COMMAND's delay (the tick, the RC link, Betaflight's smoothing and rate loop:
    // 28-31 ms on the SITL, docs/architecture/timing.md), not the measurement's age: the state is then ahead of the
    // clock by it, and the errors and the feedforward are taken against the reference that far ahead of t_ref. The
    // guidance node sets it to predict_s (the estimate is 0-6 ms old there); rung 0's plant delays the state, so 0
    double predict_act_s = 0.0;
    // ANGLE's lag (Betaflight's level loop, ~0.25 s: rung0.hpp): the feedforward -- the reference's
    // acceleration, drag, attitude, rates and heading -- is taken this far ahead of t_ref, so the attitude
    // arrives when the reference needs it. The errors stay at t_ref. 0 = off
    double ff_lead_s = 0.0;
    // the heading's own lead: Betaflight's yaw is a rate stick, not ANGLE, and follows sooner (0.15 s
    // late against roll and pitch's 0.25 on the SITL, run 0028)
    double ff_lead_yaw_s = 0.0;
    // the collective's own lead: the thrust follows its command 0.10 s late (the stick's delay and the
    // motors' spool-up, SITL runs 0030-0031), not ANGLE's 0.25; the thrust's direction keeps ff_lead_s
    double ff_lead_thrust_s = 0.0;
    // opt-in (--face-init-gate): keep the nose pointed at this world NE target (m) while >= 1.0 m away,
    // overriding the table's heading (practice cage hover so lateral drift keeps the gate centred in FOV)
    std::optional<Eigen::Vector2d> face_target_ne;
};

struct Se3Out {
    Eigen::Vector3d w_des;            // body rates FRD, rad/s (RATE)
    double c_cmd = 0.0, throttle = 0.0;
    double roll_des = 0.0, pitch_des = 0.0;   // ZYX, FRD (ANGLE); yaw goes as w_des.z
    double yaw_ref = 0.0;             // commanded world heading, rad (table's psi, or bearing to face_target_ne)
    double att_err_rad = 0.0;         // geodesic SO(3) attitude tracking error angle(R_meas, R_des), rad
    double t_ref = 0.0, t_proj = 0.0;
    Eigen::Vector3d e_x, e_v, a_fb, a_int;   // the TRUE errors (the corridor check reads |e_x|); a_int: the integral's share of a_fb, m/s^2 NED
    Eigen::Matrix3d R_des;
    bool done = false;
};

struct Se3Tracker {
    const RefTable* ref = nullptr;
    Se3Gains g;
    double t_ref = 0.0, t_proj = 0.0;
    Eigen::Vector3d e_i = Eigen::Vector3d::Zero();
    struct Cmd { double dt, c; Eigen::Vector3d w; };
    std::vector<Cmd> sent;            // the commands of the last predict_s, oldest first
    void reset() { t_ref = t_proj = ref->t.front(); e_i.setZero(); sent.clear(); }
    // p, v NED; R body FRD -> NED; u_hover the hover throttle at the pack's present voltage
    Se3Out step(double dt, const Eigen::Vector3d& p, const Eigen::Vector3d& v, const Eigen::Matrix3d& R, double u_hover);
};

// the thrust map: c / g = (u / u_hover)^n, the motor's thrust ~ command^2 (gollum.yaml thrust_exp, measured)
double throttle_for(double c, double u_hover, double n, double idle, double max_throttle);

}  // namespace traj
