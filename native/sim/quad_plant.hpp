// The simulator's quadcopter (2026-10-03, branch simulator): a rigid body in NED/FRD with four
// rotors in a QUADX, flown by an emulation of Betaflight 4.4's ANGLE mode, as the drone's FC
// flies it. It replaces sim_node's toy plant (attitude a first-order lag on the stick, thrust
// along body up) for a run that names a drone with a plant file (tools/ros2/plant/<drone>.yaml);
// the toy stays for the regression cases. Gazebo only renders it.
//
//   FC        Betaflight 4.4.3's ANGLE mode with the gains of the drone's FC dump: the angle
//             loop (rate setpoint = angle error x angle_level_strength / 10, the target the
//             stick x level_limit), the yaw rate through the FC's rate curve, the rate PID with
//             Betaflight's scalings (P 0.032029, I 0.244381, D 0.000529 on the gyro), the PID
//             sums limited, the QUADX mix scaled into range (AIRMODE off), the motor idle.
//             + Betaflight 4.4.3's throttle path and mixer (2026-10-14 evening, ours, branch
//             gollum-plant-nominal-from-fit-and-literature), each term its own switch in Betaflight below,
//             every one OFF by default (the plant above, bit for bit): the rate profile's throttle curve
//             (rc.c), thrust_linear (pid.c), TPA (pid.c pidUpdateTpaFactor), AIRMODE (mixer.c
//             applyMixerAdjustment, core.c's I-term rule) and dynamic idle (mixer.c, from the rotors'
//             speed). The bundle switches them on for --sim-plant nominal with the dump's numbers.
//   motors    one thrust each, first-order lag to (m g / 4) x (o (V / v_ref)^v_exp / o_hover)^exp: the
//             stack's own thrust map through the drone's measured hover throttle, the motor
//             output o as Betaflight makes it from the stick (min_check, idle), capped at
//             twr x m g / 4.
//   body      I w' = tau - w x I w - damping w; thrust along body -z, drag in the body
//             (quadratic in the horizontal plane, linear vertically), gravity.
//             + drag_kl: a linear horizontal term, the rotors' drag (Faessler 2018) as Gollum's PQ1
//             flights measure it (2026-10-14, ours, branch racing-line-timed-for-gollum); 0, off, by default.
//   battery   rest voltage less the internal resistance's drop; current from thrust^1.5
//             through the measured hover current; the motors' output follows V / v_ref.
//   contact   the pad (z = 0 NED): no sinking, level, still; a gate's frame (four members
//             round the opening): a sphere of the prop circle touching one is a strike, and a
//             struck drone's motors stop.
//
//   + Realism (2026-10-16, ours, branch sim-plant-realism): nine more terms, each its own switch in `Realism`,
//             every one OFF by default (the plant above, bit for bit; tools/sim_racing/test_plant_realism.py): rotor
//             drag and the rotor-plane moment, the rotors' inflow (axial climb or descent, translational lift, the
//             vortex ring), ground effect, the rotor-speed spool (asymmetric), the rotors' inertia, RC smoothing,
//             the FC's gyro and D-term filters, iterm_relax, throttle boost. Their equations, sources and sizes:
//             diagnostics/2026-10-16_plant_realism_and_pq1_robustness/README.md.
//
// Not modelled: anti-gravity, feedforward (not established to act in ANGLE), the D boost (d_min is the D), the 4 kHz
// PID loop (the plant steps at 1 kHz), the RPM and dynamic notch filters, vibration, wind, a hard landing. In the Betaflight terms: AIRMODE OFF is Alex's mixer, not 4.4.3's
// (whose authority halves toward zero throttle); TPA reads the step's own throttle (the FC: the loop before's); the
// dynamic idle reads the rotors' speed from the thrust and rpm_hover (the FC: the ESCs' telemetry), its I from 0 at
// the arm (the FC's winds to 5 % disarmed)
#pragma once

#include <array>
#include <string>
#include <vector>

#include <Eigen/Dense>
#include <Eigen/Geometry>

#include "control/control_core.hpp"
#include "sim/contact.hpp"

namespace aigp {
namespace sim {

using Vec3 = Eigen::Vector3d;

// The airframe. Which value is measured and which is an estimate is in the plant file. These defaults are
// its `legacy` set (the plant every run flew until 2026-10-14 evening); the bundle sends its `nominal`.
struct Airframe {
    double mass_kg = 1.8, arm_m = 0.18;               // arm: the centre to a motor
    double ixx = 0.025, iyy = 0.025, izz = 0.045;     // kg m^2
    double yaw_torque_m = 0.016;                      // a rotor's reaction torque per newton of thrust
    double rot_damping = 0.002;                       // N m s / rad
    double twr = 4.0;                                 // thrust to weight, all four at the ceiling
    double radius_m = 0.27;                           // the prop tips' circle: the body against a gate
    // the thrust map: the stack's (hover_throttle, thrust_map_exp, hover_v_ref, hover_v_exp). The
    // motors' output counts as o (V / v_ref)^v_exp, so the hover throttle follows the battery as
    // the stack's hover law says it does (hover_controller.hover_throttle_at)
    double hover_throttle = 0.215, thrust_exp = 2.0, v_ref = 0.0, v_exp = 1.0;   // v_ref 0: thrust ignores V
    double motor_tau_s = 0.05;
    // drag, as specific force: -(kl + kq |v_h|) v_h in the body's horizontal plane, -dz v_z. kl 0 is the plant
    // until 2026-10-14 (the V5 model's quadratic alone); Gollum's PQ1 flights measure a linear 0.24 /s at
    // <= 2.5 m/s (tools/ros2/plant/gollum.yaml, `drag`)
    double drag_kl = 0.0, drag_kq = 0.0493, drag_dz = 0.495;
    // the battery
    int cells = 6;
    double cell_v_rest = 4.123, cell_v_empty = 3.5;   // resting, full and empty
    double r_int = 0.0816, i_hover = 19.0, i_idle = 1.0, capacity_ah = 20.0;
    // a rotor's speed at the hover's thrust, rpm (rpm ~ sqrt(thrust)): only Betaflight's dynamic idle reads it
    double rpm_hover = 8000.0;
    // robustness hooks (2026-10-14, branch robustness-to-mismodelled-dynamics; ours, simulator only).
    // Both default to the plant before them, bit for bit (x 1.0 and - 0.0 are exact):
    // each motor's thrust (and its ceiling) scaled by its own gain -- a weak or strong motor, a bent prop;
    std::array<double, 4> motor_gain{1.0, 1.0, 1.0, 1.0};      // FR RR RL FL
    // the centre of mass off the motors' centre, body FRD (m): the motors' torque arms are measured from it
    double com_x = 0.0, com_y = 0.0;
    // the pack's slow branch, unmodelled by the stack: a second resistance behind a lag, V -= v_slow with
    // v_slow' = (I r_slow - v_slow) / tau_slow_s (tools/ros2/plant/gollum.yaml pack: 0.035 ohm, 8-20 s, measured on
    // Gollum's takeoffs; r_int above is the fast branch). r_slow 0 (the default): v_slow stays 0, the plant before it
    double r_slow = 0.0, tau_slow_s = 20.0;
};

// The FC (Betaflight 4.4 ANGLE mode). Gains roll, pitch, yaw in Betaflight's own units.
struct Betaflight {
    double level_limit_deg = 55.0, level_strength = 50.0;
    std::array<double, 3> p{40.0, 54.0, 80.0}, i{50.0, 68.0, 55.0}, d{43.0, 53.0, 0.0};
    double pidsum_limit = 500.0, pidsum_limit_yaw = 400.0, iterm_limit = 400.0;
    double min_check = 1050.0, idle = 0.055;          // the throttle's bottom (us), dshot_idle_value / 10000
    double yaw_rc_rate = 57.0, yaw_srate = 70.0, yaw_expo = 0.0;
    // the FC's level off the truth, deg (roll, pitch FRD): ANGLE flies its OWN attitude estimate, so a
    // bias here is a real tilt (sim_node fc_att_bias_deg, 2026-10-14; 0 = the estimate is the truth)
    std::array<double, 2> att_bias_deg{0.0, 0.0};
    // Betaflight 4.4.3's throttle path and mixer, each term off by default (2026-10-14 evening):
    bool throttle_curve = false;                       // rc.c initRcProcessing / rcLookupThrottle
    double thr_mid = 50.0, thr_expo = 0.0;             //   the rate profile's thr_mid, thr_expo (percent)
    double thrust_linear = 0.0;                        // percent, 0 off (pid.c pid{Compensate,Apply}ThrustLinearization)
    double tpa_rate = 0.0, tpa_breakpoint = 1350.0;    // percent (0 off), us (pid.c pidUpdateTpaFactor)
    bool tpa_pd = false;                               //   tpa_mode PD: P and D; D: D only
    bool airmode = false;                              // feature AIRMODE (mixer.c applyMixerAdjustment; core.c)
    double airmode_start_pct = 25.0;                   //   airmode_start_throttle_percent
    double dyn_idle_min_rpm = 0.0;                     // rpm (the dump's value x 100), 0 off (mixer.c dynamic idle)
    double dyn_idle_p = 50.0, dyn_idle_i = 50.0, dyn_idle_d = 50.0, dyn_idle_max_increase = 150.0;
};

// The effects a ~1.6 kg 8-inch quad shows at 0-12 m/s that the plant above does not, each its own switch and OFF by
// default (a default-constructed Realism is the plant before it, bit for bit: nothing below runs and nothing is
// added). Equations and sources: diagnostics/2026-10-16_plant_realism_and_pq1_robustness/README.md. Python twin:
// tools/sim_racing/plant.py REALISM_TERMS.
struct Realism {
    // rotor drag: the horizontal drag's linear part follows the rotors' mean speed, (omega / omega_hover)^exp
    // (Faessler 2018, Kai 2017), and acts at the rotor plane `rotor_height_m` above the CG: the flapping moment
    bool rotor_drag = false;
    double rotor_drag_exp = 1.0, rotor_height_m = 0.03;
    // inflow: the thrust at a fixed rotor speed against the air through the disc (momentum theory with blade-element
    // lift slope; Johnson's empirical descent branch; the vortex ring's dip), less its own linearisation in the climb rate at the hover (the measured drag_dz holds the slope)
    bool inflow = false;
    double prop_radius_m = 0.1016, air_density = 1.2, blade_solidity = 0.125, lift_slope = 5.5;
    double inflow_gain = 1.0, vortex_ring_depth = 0.15, inflow_min = 0.3, inflow_max = 1.6;
    // ground effect (Cheeseman-Bennett), per rotor, at the floor z = 0
    bool ground_effect = false;
    double ground_gain = 1.0;
    // the spool: the lag is on the rotor SPEED (thrust = speed^2), faster up than down by spool_down_ratio
    bool spool = false;
    double spool_down_ratio = 1.8;
    // the rotors' (and bells') inertia about their axes: the reaction torque of a speed change, and the gyroscopic torque
    bool rotor_inertia = false;
    double rotor_inertia_kgm2 = 4.5e-5;
    // Betaflight's RC smoothing (rc.c, PT3): the sticks and the throttle, the dump's rc_smoothing_*_cutoff
    bool rc_smoothing = false;
    double rc_setpoint_hz = 15.0, rc_throttle_hz = 10.0;
    // Betaflight's gyro low-pass 1 and 2 (PT1) and D-term low-pass 1 (dynamic, PT1) and 2 (PT1)
    bool fc_filters = false;
    double gyro_lpf1_hz = 200.0, gyro_lpf2_hz = 400.0, dterm_lpf1_min_hz = 30.0, dterm_lpf1_max_hz = 60.0;
    double dterm_lpf1_expo = 5.0, dterm_lpf2_hz = 60.0;
    // iterm_relax SETPOINT on roll and pitch (pid.c applyItermRelax): the I term does not wind while the setpoint moves
    bool iterm_relax = false;
    double iterm_relax_cutoff_hz = 3.0, iterm_relax_threshold_dps = 40.0;
    // throttle boost (mixer.c): the throttle plus boost x its high-pass at boost_cutoff_hz
    bool throttle_boost = false;
    double boost_gain = 0.5, boost_cutoff_hz = 15.0;

    bool any() const {
        return rotor_drag || inflow || ground_effect || spool || rotor_inertia || rc_smoothing || fc_filters ||
               iterm_relax || throttle_boost;
    }
};

// momentum theory's induced velocity at the disc (m/s): v0 the hover-equivalent induced velocity at this thrust, vc the
// speed along the thrust axis (+ climb), vh the speed in the disc's plane. Glauert's v_i sqrt(vh^2 + (vc + v_i)^2) = v0^2
// by Newton, Johnson's empirical polynomial in the descent branch near the vertical, blended out between vh / v0 0.25 and 0.6
double induced_velocity(double v0, double vc, double vh);

// The receiver's sticks: roll, pitch, yaw in [-1, 1] ((us - 1500) / 500), throttle in the
// stack's units ((us - 1000) / 1000)
struct Sticks {
    double roll = 0.0, pitch = 0.0, yaw = 0.0, throttle = 0.0;
    bool armed = false;
};

class QuadPlant {
   public:
    QuadPlant(const Airframe& af, const Betaflight& fc, std::vector<Gate> gates = {}, GateFrame frame = {},
              const Realism& rl = {});

    // at rest on the pad (z 0) or in the air, level, heading `yaw` (rad); `motors_at_hover`: the
    // motors already turning at the hover's thrust (a start in the air)
    void reset(const Vec3& p_ned, double yaw, bool motors_at_hover = false);
    // one step of `dt` s (the node steps 1 ms); the sticks held over it
    void step(double dt, const Sticks& s);
    // the same step with the FC outside: a real Betaflight's motor outputs (the SITL build's
    // servo_packet, 0 = stopped, idle..1 armed), motors FR RR RL FL, held over the step
    void step_motors(double dt, const std::array<double, 4>& out, bool armed);
    // one motor's commanded thrust (N, before its motor_gain) for a real Betaflight's output `o`: the
    // stack's throttle whose output that FC's own chain (set_sitl_chain) makes o, through the thrust
    // map as motor_output() anchors it
    double thrust_of_output(double o) const;
    // that FC's chain, from its dump: thr_mid, thr_expo, thrust_linear (percent). It is applied by the
    // real Betaflight whatever the model FC's terms above say; until set, a straight line and no thrust_linear
    void set_sitl_chain(double thr_mid, double thr_expo, double thrust_linear);

    const Vec3& p() const { return p_; }
    const Vec3& v() const { return v_; }
    const Vec3& w() const { return w_; }                       // body rates, FRD, rad/s
    const Vec3& a() const { return a_; }                       // the acceleration, NED, m/s^2
    Eigen::Quaterniond q() const { return q_; }                // FRD to NED
    Vec3 rpy() const;                                          // ZYX, rad
    Vec3 specific_force_body() const;                          // what an accelerometer reads, FRD
    double voltage() const { return volts_; }
    double current() const { return amps_; }
    double used_mah() const { return used_ah_ * 1000.0; }
    const std::array<double, 4>& thrust() const { return thrust_; }   // N, motors FR RR RL FL
    double motor_ceiling_n() const { return t_max_; }
    bool on_ground() const { return on_ground_; }
    bool struck() const { return !strike_.empty(); }
    const std::array<double, 3>& iterm() const { return iterm_; }   // the PID's I terms, roll pitch yaw
    const std::string& strike() const { return strike_; }     // "" until a gate is struck

    // a constant external specific force, NED m/s^2 (sim_node push_ned, 2026-10-14: a draught, the
    // 0.4-0.5 m/s^2 push measured on every Frodo run of 2026-09-20); 0 = none
    void set_push(const Vec3& a) { push_ = a; }
    // the FC's level off the truth, deg (Betaflight::att_bias_deg) changed in flight: a drifting level
    // (2026-10-14, robustness hooks; the construction's value until called)
    void set_att_bias(double roll_deg, double pitch_deg) { fc_.att_bias_deg = {roll_deg, pitch_deg}; }

    // the FC's level off the truth, deg (roll, pitch FRD), changed in flight: a drifting level (sim_node, sim/disturbance.hpp).
    // Never called, the plant keeps the constant the Betaflight struct was built with
    void set_att_bias_deg(double roll, double pitch) { fc_.att_bias_deg = {roll, pitch}; }

    // Betaflight's motor output for the stack's throttle with no correction mixed in (min_check, the
    // throttle curve, thrust_linear, then the idle): the collective, what the thrust map is anchored on
    double motor_output(double throttle) const;
    // the mixer's throttle (0..1) for the stack's: min_check, then the throttle curve when it is on
    double fc_throttle(double throttle) const;
    // the realism terms' last values (1 with them off): the inflow's thrust factor, the ground effect's mean, the rotors'
    // mean speed over the hover's
    double inflow_factor() const { return f_inflow_; }
    double ground_factor() const { return f_ground_; }
    double rotor_speed_ratio() const { return w_ratio_; }
    const Realism& realism() const { return rl_; }
    // TPA's factor on D (and on P in tpa_mode PD) at the mixer's throttle `thr` (fc_throttle's); 1 with TPA off
    double tpa_factor(double thr) const;

   private:
    std::array<double, 4> fc(double dt, const Sticks& s);
    void integrate(double dt, const std::array<double, 4>& cmd, bool armed);   // the motors, body, contact, battery
    double pt3(size_t ch, double x, double hz, double dt);
    double tl_compensate(double throttle) const;
    double tl_apply(double x) const;
    void contact_gates();

    Airframe af_;
    Betaflight fc_;
    Realism rl_;
    std::vector<Gate> gates_;
    GateFrame frame_;
    ctl::RateCurve yaw_curve_;
    Eigen::Matrix3d inertia_, inertia_inv_;
    std::array<Vec3, 4> arm_;                    // the motors' positions, body FRD
    std::array<double, 4> spin_;                 // +1: the reaction torque yaws right
    double weight_n_, t_max_, o_hover_;
    std::array<int, 12> thr_lut_{};              // rc.c lookupThrottleRC, us
    double sitl_tl_ = 0.0;                       // set_sitl_chain's thrust_linear, percent
    std::array<int, 12> sitl_lut_{};             // and its throttle curve
    // state
    Vec3 p_, v_, w_, a_;
    Eigen::Quaterniond q_;
    std::array<double, 4> thrust_{};
    std::array<double, 3> iterm_{}, gyro_prev_{};
    bool have_prev_ = false, on_ground_ = true;
    double volts_ = 0.0, amps_ = 0.0, used_ah_ = 0.0, v_slow_ = 0.0;
    bool airmode_active_ = false;                // core.c airmodeIsActivated
    double dyn_idle_i_ = 0.0, prev_min_rps_ = 0.0;
    std::string strike_;
    Vec3 push_ = Vec3::Zero();
    // Realism state
    std::array<double, 4> omega_prev_{};              // rotor speeds the step before, rad/s (rotor_inertia)
    bool rl_init_ = false;                            // the FC's filters hold a value
    std::array<std::array<double, 3>, 4> pt3_{};      // RC smoothing: roll, pitch, yaw, throttle
    double boost_lpf_ = 0.0;
    std::array<std::array<double, 2>, 3> gyro_f_{};   // gyro lpf1, lpf2 per axis
    std::array<std::array<double, 2>, 3> dterm_f_{};  // D-term lpf1, lpf2 per axis
    std::array<double, 3> relax_lpf_{};
    double f_inflow_ = 1.0, f_ground_ = 1.0, w_ratio_ = 1.0;
};

}  // namespace sim
}  // namespace aigp
