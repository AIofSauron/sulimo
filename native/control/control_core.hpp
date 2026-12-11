// control_core.hpp -- stage 3 of the C++ port (docs/architecture/cpp-port-and-ros2.md): the
// guidance and control laws, each a port of the Python that flew 0185, in its evaluation order.
//
//   3a  the shared arithmetic: aigp.control.kernels (tilt_from_accel, rate_shape), the plant
//       layer of onboard/hover_controller.py (RateCurve, RateSticks, thrust_to_throttle,
//       hover_throttle_at, alt_gains_from), aigp.traj.yaw.YawReference, the runtime of
//       yaw_plan.Plan, and start_sequence.FlightLaw (the level law)
//   3b  the course: course_path.CoursePath's per-tick lookups (at, project, kappa_max) over the
//       tables the Python builds once (scipy's splines stay where they are: a path is
//       configuration, resolved in Python like every other), course_progress.CourseProgress,
//       the yaw sources of aigp.traj.yaw and geo_tracker.GeometricTracker
//   3c  the hover law: hover_controller.HoverController and the references it flies
//       (CircleReference, CircleFollower, StepReference)
//   3d  the gate hold: gate_hold.GateHold's references (LineSlew, YawSlew, the approach, hold,
//       transit, turn and re-hover), the anchor's state taken as values
//
// No Python here: plain structs in, plain structs out (native/control/control_native.cpp binds
// them; onboard/seqlib/native_ctl.py gives them the flown classes' faces).
#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace ctl {

using V2 = std::array<double, 2>;
using V3 = std::array<double, 3>;

constexpr double G = 9.80665;
constexpr double RC_RATE_INCREMENTAL = 14.54;   // fc/rc.c applyBetaflightRates
constexpr double SETPOINT_RATE_LIMIT = 1998.0;

// ------------------------------------------------------ aigp.control.kernels --
// tilt_from_accel: horizontal accel demand -> (roll_des, pitch_des) in the heading frame
std::pair<double, double> tilt_from_accel(double a_n, double a_e, double yaw, double tilt_max);
// tilt_from_accel_vector: the whole demand, vertical included -> the attitude along the thrust (kernels.py)
std::pair<double, double> tilt_from_accel_vector(double a_n, double a_e, double a_d, double yaw, double tilt_max);

// rate_shape: clip to the rate limit, bound the change, low-pass; returns (w_cmd, w_raw clipped)
std::pair<V3, V3> rate_shape(const V3& w_cmd, const V3& w_raw, double dt, const V3& lim,
                             double ang_accel_max, double rate_tau);

// ------------------------------------------------ hover_controller plant layer --
struct RateCurve {
    double rc_rate = 55.0, srate = 75.0, expo = 0.0, rate_limit = SETPOINT_RATE_LIMIT;
    RateCurve() = default;
    RateCurve(double rc_rate_, double srate_, double expo_, double rate_limit_);
    double rate_dps(double x) const;
    double max_rate_dps() const { return rate_dps(1.0); }
    double stick_for_rate(double dps) const;
};

// hover_controller.decode_rc_tuning: the FC's MSP_RC_TUNING reply as its curves (roll, pitch, yaw). Returns "", or why there are
// none (no reply, a rate type other than BETAFLIGHT, a zero axis), leaving `curves` alone
std::string decode_rc_tuning(const std::vector<uint8_t>& t, std::array<RateCurve, 3>& curves);

struct RateSticks {
    std::array<RateCurve, 3> curves;
    V3 stick_signs{1.0, 1.0, 1.0};
    V3 sticks(const V3& w_frd) const;
};

// FlightLaw::sticks_level through the FC's own curves: the FC's roll and pitch (deg, Betaflight's pitch nose down +) turned back to
// level at kp (1/s) and at most rate_max_dps, no yaw rate. Inverted / near-vertical (b3.z <= 0.05) uses SO(3) upright recovery.
V3 level_sticks(const RateSticks& plant, double kp, double rate_max_dps, double roll_deg, double pitch_deg);
// Quaternion-native SO(3) upright recovery (q = [w, x, y, z], FRD->NED; gimbal-lock-free through +-90 deg pitch and inverted).
V3 level_sticks_quat(const RateSticks& plant, double kp, double rate_max_dps, const std::array<double, 4>& q);
// World-down component of body thrust axis +b3 (<= 0 means inverted).
double body_down_z_rp(double roll_deg, double pitch_deg);
double body_down_z_quat(const std::array<double, 4>& q);

double thrust_to_throttle(double thrust_mps2, double hover_throttle, double idle, double max_throttle, double exp = 1.0);

// Betaflight 4.4.3's throttle path, ONE copy (aigp.control.fc_throttle in Python, bit for bit): the sim plant
// (QuadPlant::fc_throttle / tl_compensate / tl_apply / motor_output) flies it forward, --course-law ohio's term
// throttle_curve (FcThrottlePath, 2026-10-14, NOT flown) inverts it. Moved here verbatim from quad_plant.cpp
// (f0c989f); the Betaflight source of each step is in the Python's docstring.
namespace bf {
// rc.c initRcProcessing: the throttle curve's table, us, in the FC's integer arithmetic
std::array<int, 12> throttle_lut(double thr_mid, double thr_expo);
// the mixer's throttle (0..1) for the stack's: min_check, then the throttle curve when it is on
double stick_to_mixer(double throttle, double min_check, bool throttle_curve, const std::array<int, 12>& lut);
// pid.c pidCompensateThrustLinearization / pidApplyThrustLinearization (thrust_linear in percent, 0 off)
double tl_compensate(double throttle, double thrust_linear);
double tl_apply(double x, double thrust_linear);
// the motor output with nothing mixed in (the collective): the dynamic idle's floor (dyn_idle_min_rpm > 0),
// thrust_linear, the motor range from idle (or DSHOT_MIN_THROTTLE with dynamic idle)
double motor_output(double throttle, double min_check, double idle, bool throttle_curve, double thrust_linear,
                    double dyn_idle_min_rpm, const std::array<int, 12>& lut);
}  // namespace bf

// aigp.control.fc_throttle.FcThrottlePath: bf::motor_output with the motor's thrust ~ output^n, inverted
// (the least stick in [lo, hi] reaching the thrust asked; bisection). Built once; nothing on it changes.
struct FcThrottlePath {
    double min_check = 1050.0, idle = 0.0;
    bool throttle_curve = false;
    double thr_mid = 50.0, thr_expo = 0.0, thrust_linear = 0.0, dyn_idle_min_rpm = 0.0, motor_exp = 2.0;
    double u_ref = 0.215, f_ref = 0.0;     // the measured hover's stick at v_ref, and its collective
    std::array<int, 12> table{};
    FcThrottlePath() = default;
    FcThrottlePath(double min_check, double idle, bool throttle_curve, double thr_mid, double thr_expo,
                   double thrust_linear, double dyn_idle_min_rpm, double motor_exp, double hover_throttle);
    double collective(double u) const;
    double thrust_ratio(double u, double u_hover) const;
    double throttle_for(double thrust_mps2, double u_hover, double lo, double hi) const;
};
// hover_throttle_at with None as nullopt
double hover_throttle_at(std::optional<double> v_bat, double u_ref, std::optional<double> v_ref,
                         double exp, double lo, double hi);
std::array<double, 3> alt_gains_from(double omega, double zeta, double hover_throttle, double thrust_map_exp);

// ------------------------------------------------------- aigp.traj.yaw ----------
struct YawReference {
    double psi = 0.0;          // unwrapped
    double d_yaw = 0.0;
    void reset(double p) { psi = p; d_yaw = 0.0; }
    double yaw_ref() const;    // wrapped
    // step: slew toward target (nullopt or hold -> stay); returns (psi, the step taken)
    std::pair<double, double> step(std::optional<double> target, double rate_max, double dt, bool hold);
};

// ---------------------------------------------------- yaw_plan.Plan (runtime) ----
struct YawPlan {
    double s_race0 = 0.0, v_ref_mps = 0.0, rate_dps = 0.0;
    std::string knots = "nominal";
    std::vector<double> s;     // station arc length minus s_race0
    std::vector<double> yaw;   // rad
    std::vector<std::optional<std::string>> primary;
    YawPlan() = default;
    YawPlan(double s_race0_, double v_ref_mps_, double rate_dps_, std::string knots_,
            const std::vector<double>& s_abs, const std::vector<double>& yaw_deg,
            std::vector<std::optional<std::string>> primary_);
    double operator()(double s_race) const;                          // __call__
    const std::optional<std::string>& primary_at(double s_race) const;   // primary()
};

// ------------------------------------------------ start_sequence.FlightLaw ------
struct FlightLawCfg {
    bool angle = true;                 // a.fc_mode == "angle"
    double att_kp = 4.0, max_rate_dps = 120.0;
    V3 stick_signs{1.0, 1.0, 1.0};
    double max_throttle = 0.6, hover_throttle = 0.38, thr_band = 0.1, idle_throttle = 0.06;
    double liftoff_m = 0.15, alt_kp = 0.0, alt_kd = 0.0, alt_i_band_m = 0.0, alt_ki_level = 0.03;
    double alt_i_max = 0.0, thr_slew = 0.0;
    double rc_rate = 0.55, srate = 0.75;    // fc_rates (R, s)
};

struct FlightLawOut {
    double sr, sp, throttle, u_min, u_max, alt_i;
    bool i_active, lifted;
};

struct FlightLaw {
    FlightLawCfg a;
    std::optional<double> thr_prev;
    double alt_i = 0.0;
    bool lifted = false, i_active = false;
    explicit FlightLaw(FlightLawCfg cfg) : a(std::move(cfg)) {}
    void reset(std::optional<double> thr_now);
    std::pair<double, double> sticks_level(double roll_deg, double pitch_deg) const;
    double stick_for_rate(double rate_dps) const;
    std::pair<double, double> limits() const;
    double throttle(double z_ref_up, double vz_ref_up, double z_up, double vz_up, double dt, bool integrate);
    FlightLawOut step(double dt, double roll_deg, double pitch_deg, double z_ref_up, double vz_ref_up,
                      double z_up, double vz_up, bool integrate);
};

// ============================================================== 3b: the course ==

// course_path.CoursePath's tables and the lookups the tracker makes on them every tick.
struct CoursePath {
    std::vector<V3> pts, T, dT;
    std::vector<double> s, kappa;
    double length = 0.0, s_end = 0.0, s_race0 = 0.0;
    size_t n() const { return s.size(); }
    size_t index_at(double s_) const;                          // at()'s row
    const V3& at_p(double s_) const { return pts[index_at(s_)]; }
    // project(p, hint, back, fwd): the windowed argmin (a hint is required, as the Python's)
    double project(const V3& p, double hint, double back, double fwd) const;
    double kappa_max(double s0, double s1) const;
};

// course_progress.CourseProgress: `s` and the crossing cursor `k`
struct ProgressRecord {
    double s_m;
    long crossing, kk;          // kk: min(k, n_cross - 1), the index of opening/lap/lap_gate/s_next
    long opening, lap;
    double s_next_gate_m, d_next_gate_m, overshoot_m;
    bool finished;
    std::optional<double> crossed_t, finish_t;
    double blind_s;
    std::string confidence;
};

struct CourseProgress {
    // the tables (from the Python object, which builds and checks them)
    std::vector<double> s_cross;
    std::vector<long> lap_of, opening_of;
    std::vector<std::string> label_of;     // str(lap_gate_of[k])
    std::vector<V3> pos_of_open, axis_of_open;
    long n_cross = 0, n_open = 0;
    // the state
    double s = 0.0;
    long k = 0;
    std::vector<std::optional<double>> t_sight, r_sight;
    std::optional<double> t_cross, t_finish;
    // --course-progress (course_progress.PROGRESS_RULES): false = `sequential` (the flown counter),
    // true = `resync`; pass_time_s its widened corroborating range; n_missed the crossings it settled
    bool resync = false;
    double pass_time_s = 0.0;
    long n_missed = 0;

    void init();                                               // sizes the sighting lists, s = 0, k = 0
    void note_sighting(long opening, double range_m, double t);
    void advance(const CoursePath& path, const V3& p_est, const V3& v_est, double dt, double t);
    void try_cross(const V3& p_est, double t);
    void try_cross_resync(const V3& p_est, double t, double v_along);
    ProgressRecord record(double t, bool flying) const;
    std::optional<long> opening_of_label(const std::string& label) const;
};

// aigp.traj.yaw's sources, one struct with the law's name (the registry is Python's)
enum class YawMode { TANGENT, NEXT_GATE, HANDOFF, PLAN, PLAN_OCCL, PLAN_LOCALIZE, PLAN_STACK, PLAN_STACK_BACK9T,
                     PLAN_STACK_BACK_ALL };
// the modes that read a stored plan (aigp/traj/yaw.py: the PlanYaw subclasses); each only names its file
inline bool is_plan(YawMode m) { return m == YawMode::PLAN || m == YawMode::PLAN_OCCL || m == YawMode::PLAN_LOCALIZE || m == YawMode::PLAN_STACK ||
                                    m == YawMode::PLAN_STACK_BACK9T || m == YawMode::PLAN_STACK_BACK_ALL; }

struct YawCtx {
    const CoursePath* path;
    double s, closest;
    V3 p;
    const CourseProgress* progress;       // nullptr: none
    const ProgressRecord* rec;            // nullptr: none
    double t;
    const std::vector<std::pair<std::string, double>>* fix_t;   // label -> time, insertion order
};

struct YawSource {
    YawMode mode = YawMode::TANGENT;
    double horizon_m = 3.0, release_m = 2.0, handoff_s = 0.5, within_m = 1.0;
    std::optional<double> rate_max;                  // None: the tracker's
    std::optional<std::string> yaw_target;           // plan: the opening label
    std::optional<long> yaw_gate;                    // handoff: the crossing index
    std::vector<std::pair<long, double>> handed_at;  // handoff: crossing -> time, insertion order
    const YawPlan* plan = nullptr;                   // plan, plan_occl, plan_localize
    void reset();
    std::optional<double> target(const YawCtx& ctx);
};

std::optional<double> tangent_target(const CoursePath& path, double s, double horizon_m);

// --course-law (geo_tracker.COURSE_LAWS; the names live in aigp.registry.COURSE_LAW_NAMES, "geometric" an
// alias of "pq1"): PQ1 the law Gollum flew for 0185 (geo_tracker.GeometricTracker), OHIO
// geo_tracker.OhioTracker (pq1 with the terms of OhioTerms switched on; NOT flown), TIMED_LINE
// geo_tracker.TimedLineTracker (the sim racing line; NOT flown)
enum class CourseLaw { PQ1, OHIO, TIMED_LINE };

// --course-ohio-terms (aigp.registry.OHIO_TERM_NAMES); throttle_curve is the guidance's throttle map, which the
// parse sets (--course-thrust-exp), so the law carries it only to report it
struct OhioTerms {
    bool thrust_vector = false, rotor_drag = false, throttle_curve = false, dead_time_lead = false;
    bool angle_lag_lead = false, body_yaw_rate = false;
    // timed_line's own pieces (ohio is a superset of it) and what the tilt cap acts on
    bool command_drag = false, vector_collective = false, no_yaw_damping = false, yaw_reference_first = false;
    bool clamp_feedback_only = false;
};

struct GeoGains {
    V3 kx{1.2, 1.2, 1.6}, kv{2.0, 2.0, 2.5}, ki{0.0, 0.0, 0.0}, a_int_max{0.6, 0.6, 1.5};
    double tilt_max = 0.17453292519943295, att_slew = 0.2617993877991494;
    double e_x_max = 1.0, e_v_max = INFINITY, a_z_lim = INFINITY;
    double catchup_v = 0.0;      // m/s, --course-catchup-v: 0 = off; the position term at most kv * this per axis (geo_tracker.GeoGains)
    double a_z_min = -2.5 * G, a_z_max = 1.0 * G;
    double cruise = 1.5, v_min = 0.3, speed_rate = 0.5, a_lat_max = 2.0, a_stop = 1.0;
    double curv_preview_m = 4.0, max_lead = 0.5, lead_ramp_s = 1.5, ff_acc_max = 10.0;
    double yaw_horizon_m = 3.0, kyaw = 1.0, yaw_rate_max = 1.5707963267948966;
    YawMode yaw_mode = YawMode::TANGENT;
    double k_yaw_ff = 0.0, yaw_gate_release_m = 2.0, yaw_handoff_s = 0.5;
    double yaw_handoff_rate = 0.7853981633974483, yaw_handoff_within_m = 1.0;
    double k_att = 4.0, k_ff = 0.6, ff_tau = 0.06, k_damp = 0.15;
    double rate_max = 1.5707963267948966, ang_accel_max = 5.235987755982989, rate_tau = 0.04;
    double cos_tilt_floor = 0.4, thrust_min = 0.3 * G, thrust_max = 1.8 * G, state_predict_s = 0.0;
    double tilt_vector = 0.0;           // --course-tilt-vector: 0 the per-axis decompose flown, 1 along the thrust
    // --course-law and what TIMED_LINE and OHIO read (geo_tracker.GeoGains; a term that is off ignores its numbers)
    CourseLaw law = CourseLaw::PQ1;
    OhioTerms ohio;
    double ff_lead_s = 0.0, ff_lead_thr_s = 0.0, att_lead_s = 0.0, drag_dx = 0.0, drag_dy = 0.0, drag_kq = 0.0;
    double drag_dz = 0.0, yaw_flat = 0.0, yaw_accel_max = NAN;
};

struct TrackerOut {
    V3 rates, rates_raw, x_d, v_d, a_d, a_cmd, a_int, e_x;
    double thrust, ref_yaw, ref_yaw_rate, s, closest, v_cmd, yaw_ref, cross_track, remaining;
    V2 att_des;
    bool done;
    double att_err_rad = 0.0;
    bool inverted = false;
    std::optional<long> yaw_gate;
    std::optional<std::string> yaw_target;
    bool has_rec;
    ProgressRecord rec;
};

struct GeometricTracker {
    CoursePath path;
    GeoGains g;
    bool has_progress = false;
    CourseProgress progress;
    YawPlan plan;
    bool has_plan = false;
    YawSource yaw_source;
    YawReference yaw_ref;
    // state (GeometricTracker.reset)
    double s = 0.0, s_prev = 0.0, v_cmd = 0.0, t = 0.0, yaw_hold = 0.0, lead_scale = 0.0;
    std::optional<V2> att_ref_prev;
    V2 att_des{0.0, 0.0}, ff{0.0, 0.0};
    V3 w_cmd{0.0, 0.0, 0.0}, a_int{0.0, 0.0, 0.0}, p_engage{0.0, 0.0, 0.0};
    std::array<bool, 3> sat{false, false, false};
    bool done = false;
    std::vector<std::pair<std::string, double>> fix_t;
    std::optional<long> yaw_gate;
    std::optional<std::string> yaw_target;

    std::vector<double> speed_s, speed_v;     // --course-speed-table on the path's s; empty = cruise
    void make_yaw_source();
    void set_plan(const YawPlan& p);
    void set_speed_table(const std::vector<double>& s_race, const std::vector<double>& v);
    void reset(const V3& p, double yaw, double s0);
    void seed_integral(const std::optional<V2>& a_ne, std::optional<double> a_z);
    void note_fix(const std::string& label);
    void note_sighting(const std::string& label, std::optional<double> range_m);
    TrackerOut step(double dt, const V3& p, const V3& v, double roll, double pitch, double yaw, const V3& w_body,
                    bool advance_progress);

    // the stages both laws share (geo_tracker: _govern, _integrate, _yaw_step, _rates)
    struct Governed {
        double closest, remaining, v_dot;
    };
    Governed govern(double dt, const V3& p, const V3& v, bool advance_progress, TrackerOut& out);
    void integrate(const V3& e_x, double e_n, const V3& T_c, double dt);
    double yaw_step(double closest, const V3& p, const TrackerOut& out, double dt);
    std::pair<V3, V3> rates(double dt, const V3& a_d, double roll, double pitch, double yaw, const V3& w, double roll_des,
                            double pitch_des, double d_yaw, bool body_yaw, bool yaw_damp);
    // TIMED_LINE (geo_tracker.TimedLineTracker), OHIO (geo_tracker.OhioTracker) and their class constants
    static constexpr double DT_LEAD = 0.05;                              // s between the lead's two attitudes
    static constexpr double LEAD_TILT_EXTRA = 5.0 * 0.017453292519943295;  // math.radians(5.0)
    static constexpr double YAW_COS_ROLL_FLOOR = 0.34;
    static constexpr double PI_2 = 3.141592653589793 / 2.0;             // math.pi / 2.0
    TrackerOut step_timed(double dt, const V3& p, const V3& v, double roll, double pitch, double yaw, const V3& w,
                          bool advance_progress);
    double tab(double x) const;
    std::pair<V3, V3> ff_at(double s0, double v_dot, double lead) const;
    V3 drag(const V3& v, const V3& f, double yaw) const;            // timed_line's (and command_drag's) drag
    V3 thrust_vector(const V3& a, const V3& v, double yaw) const;   // timed_line's a - g e3 - D
    void check_ohio() const;            // OhioTracker.__init__'s refusals (std::invalid_argument)
    TrackerOut step_ohio(double dt, const V3& p, const V3& v, double roll, double pitch, double yaw, const V3& w,
                         bool advance_progress);
    V3 rotor_drag(const V3& v, const V3& f, double yaw) const;      // rotor_drag's (Faessler et al. 2018)
    V3 drag_comp(const V3& a, const V3& v, double yaw) const;
    V3 vector_f(const V3& a, const V3& v, double yaw) const;
    std::pair<double, double> ref_att(double s0, double v_dot, double lead, double yaw_l) const;
    static std::pair<V2, double> feedback_room(const V2& ff, const V2& fb, double cap);
    bool cap_h(V3& a_cmd, double a_h_max, bool fbclamp, const V3& fb, const V3& ff) const;
};

// ============================================================ 3c: the hover law ==
// hover_controller.py: the cascade (HoverController) and the references it flies

struct HoverGains {
    double pos_kp = 0.6, pos_kd = 0.9, pos_ki = 0.05, pos_err_max = 1.0, pos_int_max = 0.5;
    double tilt_max = 0.13962634015954636, tilt_slew = 0.5235987755982988;
    double att_kp = 4.0, att_kd = 0.15, yaw_kp = 1.5;
    double rate_max = 1.5707963267948966, yaw_rate_max = 0.7853981633974483;
    double ang_accel_max = 5.235987755982989, rate_tau = 0.04;
    double hover_throttle = 0.38, idle_throttle = 0.06, max_throttle = 0.60;
    double alt_kp = 0.10, alt_kd = 0.08, alt_ki = 0.02, alt_int_max = 0.05;
    double thr_slew = 0.5, thr_floor_frac = 0.0, tilt_comp_max = 0.3490658503988659;
};

enum class Hold { POSITION, VELOCITY, LEVEL, OTHER };     // OTHER: a name the law ignores (no position term)

struct HoverOut {
    V3 sticks, w_cmd, w_raw, e_att;
    double throttle, alt_int, tilt;
    V2 att_ref, a_ne, pos_err, pos_int;
};

struct HoverController {
    HoverGains g;
    RateSticks plant;
    Hold hold = Hold::POSITION;
    V2 p_ref{0.0, 0.0};
    double yaw_ref = 0.0;
    V2 pos_int{0.0, 0.0};
    double alt_int = 0.0;
    V2 att_ref{0.0, 0.0};
    V3 w_cmd{0.0, 0.0, 0.0};
    double thr_prev = 0.0;
    void reset(double throttle_now);
    void set_reference(const V2& p_ne, double yaw) { p_ref = p_ne; yaw_ref = yaw; }
    HoverOut step(double dt, const V3& p, const V3& v, double roll, double pitch, double yaw, const V3& w_body,
                  double z_up, double vz_up, double z_ref_up, double vz_ref_up, const V2& v_ref_ne, const V2& a_ff_ne,
                  std::optional<Hold> hold_now, std::optional<double> hover_throttle,
                  const std::array<double, 4>* q_est = nullptr);
};

// circle_centre: `radius` from p0 along centre_bearing off the nose (nullopt: the side of the turn)
V2 circle_centre(const V2& p0, double yaw0, double radius, double direction, std::optional<double> centre_bearing);

enum class CircleYaw { FIXED, TANGENT, CENTRE };

struct CircleSample {                // CircleReference.at / CircleFollower.update
    V2 p_ref, v_ref, a_ff;
    double yaw_ref, theta, speed, progress, cross_track;
    bool done;
};

struct CircleReference {
    V2 p0, centre;
    double yaw0, R, dir, theta0, w_max, alpha, t_ramp, phi_ramp, phi_cruise, t_cruise, duration, total;
    CircleYaw yaw_mode;
    CircleReference(const V2& p0_, double yaw0_, double radius, double speed, double laps, double direction,
                    double ramp_s, CircleYaw mode, std::optional<double> centre_bearing);
    std::array<double, 3> profile(double t) const;
    CircleSample at(double t) const;
};

struct CircleFollower {
    V2 p0, centre;
    double yaw0, R, speed, dir, accel, total, speed_ki, speed_int_max, speed_int_band, theta0, duration;
    CircleYaw yaw_mode;
    // state
    double theta_prev = 0.0, phi_raw = 0.0, progress = 0.0, v_cmd = 0.0, i_speed = 0.0;
    bool done = false;
    CircleFollower(const V2& p0_, double yaw0_, double radius, double speed_, double laps, double direction,
                   double ramp_s, CircleYaw mode, std::optional<double> centre_bearing, double speed_ki_,
                   double speed_int_max_, double speed_int_band_);
    void reset();
    CircleSample update(double dt, const V2& p, const V2& v);
};

struct StepReference {
    V2 p0, p_out;
    double yaw0, step_m, hold_s, duration;
    long reps, n_segments;
    StepReference(const V2& p0_, double yaw0_, double step_m_, double bearing, double hold_s_, long reps_);
    // at(t): (p_ref, segment, out, done)
    std::tuple<V2, long, bool, bool> at(double t) const;
};

// ============================================================ 3d: the gate hold ==
// gate_hold.py's law: LineSlew, YawSlew and GateHold's reference logic. The anchor (the
// landmark and its fusion, estimator territory) and the hover law are the caller's: GateHold
// takes the anchor's state as values (AnchorView) and hands the caller the hover reference
// and hold, so the law holds no pointer into either (the ROS seam: the anchor's state is a
// message from the estimator node).

struct LineSlew {
    V3 p0, p1, u;
    double L, v_max, accel, s = 0.0, v = 0.0;
    bool done;
    LineSlew(const V3& p0_, const V3& p1_, double v_max_, double accel_);
    // update(dt) -> (p_ref, v_ref, a_ff, done)
    std::tuple<V3, V3, V3, bool> update(double dt);
    static double duration_of(double length, double v_max, double accel);
};

struct YawSlew {
    double yaw0, turn, rate, duration, s = 0.0;
    bool done;
    YawSlew(double yaw0_, double turn_, double rate_);
    std::pair<double, bool> update(double dt);
};

struct AnchorView {                 // what GateHold reads of gate_hold.GateAnchor
    bool latched = false;
    V3 p_L{0.0, 0.0, 0.0}, n_L{0.0, 0.0, 0.0};
    double hold_m = 0.0, above_m = 0.0;
    bool engaged = false;           // t_engaged is not None
};

struct TransitPlan {
    V3 p_exit, p_rehover;
    double yaw_transit, yaw_rehover, t_transit, t_turn, t_rehover, s_turn, blind_s;
};

enum class GHPhase { ACQUIRE, APPROACH, HOLD, TRANSIT, TURN, REHOVER };

struct GateHoldOut {                // the law's part of one step; the caller steps the hover law
    bool set_reference;             // phase != ACQUIRE: hover.set_reference(p_ref[:2], yaw_ref)
    V3 v_ref, a_ff;
    double err;                     // nan unless settling
};

struct GateHold {
    double approach_mps, approach_accel, arrive_m, settle_m, settle_mps, settle_cos, settle_s;
    double transit_m, transit_mps, transit_accel, turn, turn_rate, turn_start_m, rehover_behind_m;
    double rehover_right_m, blind_margin_s;
    GHPhase phase = GHPhase::ACQUIRE;
    std::optional<LineSlew> slew;
    std::optional<YawSlew> yaw_slew;
    std::optional<TransitPlan> plan;
    std::optional<double> s_turn, t_still;
    bool has_p_ref = false;
    V3 p_ref{0.0, 0.0, 0.0};
    double yaw_ref = 0.0, z_ref_up = 0.0;
    bool settled = false, arrived = false;

    // turn_start_m / rehover_behind_m: nullopt as the Python's None
    GateHold(double approach_mps, double approach_accel, double arrive_m, double settle_m, double settle_mps,
             double settle_deg, double settle_s, double transit_m, double transit_mps, double transit_accel,
             double turn_deg, double turn_dps, std::optional<double> turn_start_m,
             std::optional<double> rehover_behind_m, double rehover_right_m, double blind_margin_s);
    // engage's own state; returns whether the approach is to be planned now (keep_anchor and
    // latched) -- the caller does the hover reset/hold/reference and the anchor's engage
    void engage(const V3& p, double yaw, double z_up);
    void plan_approach(const V3& p_hold, double yaw_hold);           // from anchor.references()
    std::optional<TransitPlan> plan_transit(const AnchorView& an) const;
    std::optional<TransitPlan> begin_transit(const AnchorView& an);  // the caller tells the anchor blind_s
    double settle(double t_now, const V3& p, size_t p_len, const V3& v, double yaw);
    GateHoldOut step(double dt, double t_now, const V3& p, size_t p_len, const V3& v, double yaw);
};

}  // namespace ctl
