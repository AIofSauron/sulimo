// sequencer_core.hpp -- the sequencer in C++: stage 6 of the C++ port
// (docs/architecture/cpp-port-and-ros2.md, module 6). onboard/start_sequence.py's StartSequence
// was the god object (hard spot 4): about 60 fields that the phases, the laws, the fusion and the
// watchdogs all read and wrote. This is the part of it that IS the sequencer, with its own state:
//
//   the control tick       StartSequence.control's loop body: the inputs, the keyboard, the session
//                          and the pilot, the watchdogs, the phase logic, the output and `cmd`
//   the phase machine      set_phase, kill, request_land, cut, warn_once, banner
//   the references         hover_ref (the altitude profile), vz_ref, the hover throttle at the
//                          battery's voltage, the speed cap, the dry run's fence report
//   PREFLIGHT              the ready verdict's checks, their text and what is reported (preflight.cpp)
//   the flight             flight (PREFLIGHT until ready, then the control loop), manual, control
//                          (the loop and its timing around the tick)
//
// Everything else the tick touches belongs to another module and is reached through Host: the FC
// link's records, the estimator's pose, the vision fusion (the gate source, the map, the pad's
// pitch and start pose), the laws (command, the entries into COURSE / GATE_HOLD / CIRCLE /
// SYSID), the run's files. In the Python process the host is start_sequence itself
// (onboard/seqlib/native_seq.py, --native-seq on); in ROS it is the sequencer node, which answers
// the same questions from the other nodes' topics.
//
// The text of every event is written here, character for character as the Python wrote it: the
// regression baseline compares the event topic's details. Where the Python interpolated an
// option without a format (f"{a.max_tilt_deg}"), its text depends on the option's Python type,
// so the caller hands that text over (Config::text).
#pragma once

#include <array>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "../logging/topic_log.hpp"

namespace seq {

using V3 = std::array<double, 3>;

struct Config {
    // session
    bool dry_run = false, bench = false, no_override_check = false, no_start_pose_check = false, fake = false;
    std::string law = "level";            // level | hover | course
    std::string fc_mode = "angle";        // angle | acro
    std::string gate_source = "none";     // none | fake | camera
    std::string course_lost = "fly_on";   // fly_on | hold
    std::string circle_mode = "follow";
    bool gate_map_init_gate = false;      // bool(a.gate_map_init_gate)
    bool sysid_arm = false;               // bool(a.sysid_arm)
    double watch = 0.0;
    double loop_hz = 50.0, preflight_every_s = 1.0;
    // PREFLIGHT
    std::string mask_check = "dump";      // dump | cli | skip
    std::string camera = "off";           // off | on | test
    std::string native = "off";           // off | eskf | detector | both
    std::string native_cuda = "allow";    // allow | require
    long pid_profile = 0, cells_pinned = 0;       // --cells: 0 = inferred from the pad voltage
    double min_free_gb = 0.0, min_imu_hz = 0.0;
    bool hover_throttle_is_guess = false;
    bool pad_camera_height_check = false, pad_camera_height_ok = false;
    double fence_margin_m = 0.0, fence_back_m = 0.0, fence_up_margin_m = 0.0;
    // throttles and the ramp
    double idle_throttle = 0.0, liftoff_throttle = 0.0, hover_throttle = 0.0, ramp_s = 0.0, settle_rate = 0.0;
    double hover_v_ref = 0.0, hover_v_tau_s = 1.0, hover_v_exp = 1.0;
    // the pad and the engage
    double moved_dps = 0.0, moved_mps2 = 0.0, level_tol_deg = 0.0, engage_hold_s = 0.0, pad_tol_m = 0.0;
    double gate_acquire_s = 0.0;
    long pad_pitch_frames = 0, gate_latch_k = 0;
    // takeoff, hover, land
    double liftoff_m = 0.0, liftoff_mps = 0.0, hover_alt = 0.0, climb_mps = 0.0, descent_mps = 0.0;
    double takeoff_timeout_s = 0.0, touchdown_m = 0.0, hover_s = 0.0, hover_timeout_s = 0.0, land_timeout_s = 0.0;
    std::vector<double> hover_alt_steps;
    double hover_step_s = 0.0;
    double stop_delay_s = 0.0;
    // the phases after the hover
    double gate_hold_m = 0.0, gate_hold_s = 0.0, gate_transit_m = 0.0, gate_transit_mps = 0.0, gate_turn_deg = 0.0;
    double gate_rehover_s = 0.0, gate_settle_timeout_s = 0.0, gate_timeout_s = 0.0;
    double circle_radius = 0.0, circle_timeout_x = 0.0;
    double course_lost_after_s = 0.0, course_lost_max_s = 0.0, course_lost_land_s = 0.0, course_timeout_s = 0.0;
    long course_lost_resume_k = 0;
    // watchdogs
    double max_tilt_deg = 0.0, stall_s = 0.0, max_flight_s = 0.0, min_cell_v = 0.0;
    double max_tilt_persist_s = 0.0;                     // 0: one sample over max_tilt_deg kills (flown)
    // Opt-in inverted COURSE flip guard (when course_se3_allow_inverted is true): normal max_tilt_deg stays active
    // outside COURSE (TAKEOFF/HOVER/LAND); during COURSE, SO(3) attitude tracking error and sustained inversion kill.
    bool course_allow_inverted = false;
    double course_max_att_err_deg = 75.0;
    double course_att_err_persist_s = 0.25;
    double course_max_inv_s = 1.5;
    double land_inv_recover_s = 0.6;
    double fence_up = 0.0, fence_xy = 0.0, ceiling_margin_m = 0.0, sigma_p_max = 0.0, course_corridor_m = 0.0;
    std::optional<std::array<double, 5>> fence_box;      // n0, n1, e0, e1, up
    double v_cap = 0.0, v_cap_factor = 0.0, course_cruise = 0.0, v_cap_s = 0.0;
    // str(a.<option>) of the options the Python interpolates without a format
    std::map<std::string, std::string> text;
    const std::string& txt(const char* key) const;
};

// What the tick reads of the other modules, as one struct each (the ROS messages' shape).
struct Pose {
    V3 p{}, v{}, eul{};
    double sig_p = 0.0;
};
struct Battery {
    double t = 0.0, voltage_v = 0.0;
};
struct FusionState {                      // the vision fusion on the pad: the map, or the single gate's anchor
    bool has_map = false, has_anchor = false;
    bool pitch_pending = false;           // --camera-pitch pad: not measured yet (self._pitch is None)
    double pitch_t0 = 0.0;
    long n_pitch_frames = 0;
    std::string pitch_gate;               // what it is measured on, for the console
    std::string start_refused;            // the start-pose / pitch check's violations; empty: none
    // the map
    bool map_init_set = false;
    double map_t0 = 0.0, map_lost_s = 0.0;
    long map_n_accepted = 0, map_n_offered = 0;
    // the anchor
    bool anchor_latched = false;
    std::string anchor_hold_mode;         // GateAnchor.hold_mode(now)
    long anchor_n_offered = 0;
    V3 anchor_p_L{};                      // the latched gate's opening centre, world NED
};
struct CourseState {                      // the tracker's last tick (self.course_state)
    bool done = false;
    double s = 0.0, cross_track = 0.0, ref_z_up = 0.0;
    std::string crossing, confidence;     // as the Python prints them
    double att_err_deg = 0.0;
    bool inverted = false;
};
struct HoldState {                        // --course-lost hold (self._hold)
    double t0 = 0.0, s = 0.0;
    std::vector<double> fix_t;
};
struct GateHoldState {                    // gate_hold.GateHold.step's output (self.gate_state)
    std::string phase;
    bool arrived = false, settled = false;
    double hold_err = 0.0, age = 0.0;
};
struct TransitPlan {                      // GateHold.begin_transit
    std::array<double, 2> p_exit{}, p_rehover{};
    double t_transit = 0.0, t_turn = 0.0, t_rehover = 0.0, yaw_rehover = 0.0, blind_s = 0.0;
};
struct CircleStep {
    bool done = false;
    double duration = 0.0;
};
struct SysidStep {
    long segment = 0, n_segments = 0;
    bool done = false, out = false;
    std::array<double, 2> p_ref{};
    double duration = 0.0;
};

// ---- PREFLIGHT's facts ---------------------------------------------------------------------
struct StatusRec {                        // the newest MSP_STATUS
    bool armed = false, baro = false;
    long pid_profile = 0;
    std::vector<std::string> arming_disable_reasons;
};
struct LinkStats {
    bool has_error = false;
    std::string error_text;               // str(poller.error): "None" without one
    long ticks = 0, timeouts = 0;
    std::optional<double> status_age;
};
struct RestStats {                        // Estimator.rest_window
    long n = 0;
    double a_norm = 0.0, a_std = 0.0;
    V3 w_mean{};
};
struct SeedResult {
    double resid = 0.0;
    std::optional<double> g_seed;
};
struct Verdict {                          // one check of the ready verdict
    std::string name;
    bool hard = false, ok = false;
    std::string detail;
    bool ok_numpy = false;                // the Python's value was a numpy bool (json writes it as text)
};
// A host call that failed inside a check: "a check that crashes is a failed check", with the
// Python's text for it (the exception's class and message).
struct HostError : std::runtime_error {
    HostError(std::string type, const std::string& what) : std::runtime_error(what), type_name(std::move(type)) {}
    std::string type_name;
};

class SequencerCore;

class Host {
   public:
    virtual ~Host() = default;
    // ---- the session ------------------------------------------------------------------------
    virtual double mono() = 0;
    virtual void event(const std::string& kind, const std::string& detail) = 0;
    virtual void publish(const std::string& topic, const std::vector<std::string>& fields,
                         std::vector<aigplog::Value> values, double t) = 0;
    virtual bool stop_requested() = 0;
    virtual std::optional<std::string> key() = 0;                 // the console's key this tick
    virtual void phase_changed(const std::string& phase) = 0;     // the stall guard's state, the state file
    virtual void open_run(const std::string& name) = 0;
    virtual void close_run() = 0;
    virtual void camera_poll_bus() = 0;
    virtual void sleep(double seconds) = 0;
    virtual void begin_flight() = 0;                              // the flight's estimator, laws and plan
    virtual void control_begin() = 0;                             // the console's keys, for the loop
    virtual void control_end() = 0;
    virtual void beat(double now) = 0;                            // the loop's tick, for the stall guard
    // ---- PREFLIGHT (the calls made inside a check may throw HostError) --------------------------
    virtual std::optional<StatusRec> status() = 0;
    virtual LinkStats link_stats() = 0;
    virtual bool angle_with_override() = 0;
    virtual long n_boxes() = 0;
    virtual std::optional<std::pair<bool, std::string>> override_cfg() = 0;
    // the FC's MSP_RC_TUNING and MSP_RX_MAP: usable, and what they say; a host that reads neither leaves the checks out
    virtual std::optional<std::pair<bool, std::string>> rate_curves() { return std::nullopt; }
    virtual std::optional<std::pair<bool, std::string>> receiver_map() { return std::nullopt; }
    // GSC in a process of its own: its engine loaded and its graphs captured; no such process leaves the check out
    virtual std::optional<std::pair<bool, std::string>> gsc_status() { return std::nullopt; }
    virtual std::optional<double> last_pub_age() = 0;             // s since the log's last record
    virtual double disk_free_gb() = 0;
    virtual std::string log_base_dir() = 0;
    virtual bool camera_running() = 0;
    virtual long camera_frames() = 0;
    virtual double camera_fps() = 0;
    virtual void check_sleep(double seconds) = 0;                 // a sleep inside a check
    virtual void new_estimator() = 0;
    virtual RestStats rest_window(double seconds) = 0;
    virtual double imu_hz() = 0;
    virtual SeedResult seed() = 0;
    virtual std::pair<bool, std::string> native_status() = 0;
    virtual std::pair<bool, std::string> cuda_status() = 0;
    // ---- the FC link --------------------------------------------------------------------------
    virtual std::optional<bool> armed() = 0;
    virtual std::optional<bool> override_on() = 0;
    virtual std::optional<std::vector<std::string>> modes_active() = 0;
    virtual std::optional<std::pair<double, double>> attitude() = 0;      // roll_deg, pitch_deg
    virtual std::optional<double> att_age(double now) = 0;
    // seconds since the last IMU sample reached the estimator (nullopt: none seen); a host without one leaves it
    virtual std::optional<double> imu_age(double now) { (void)now; return std::nullopt; }
    virtual std::optional<Battery> battery() = 0;
    virtual std::optional<double> fc_throttle() = 0;
    virtual std::optional<std::string> poller_error() = 0;                // repr(poller.error)
    virtual std::pair<bool, std::string> rc_echo() = 0;
    virtual double alt_now() = 0;
    virtual void baro_reset() = 0;
    virtual bool tx_present() = 0;
    // the RC setpoint; the text of the exception it raised (repr), or nothing
    virtual std::optional<std::string> set_control(double roll, double pitch, double yaw, double throttle) = 0;
    virtual void start_stall_guard() = 0;
    // ---- the estimator --------------------------------------------------------------------------
    virtual Pose pose() = 0;
    virtual std::pair<double, double> z_up() = 0;                         // (z_up, vz_up)
    virtual std::optional<std::pair<double, double>> motion(double window_s) = 0;
    virtual void set_on_pad(bool on) = 0;
    virtual void set_throttle_cmd(double thr) = 0;
    virtual bool est_armed() = 0;
    virtual void est_set_armed() = 0;
    // ---- the vision fusion ------------------------------------------------------------------------
    virtual void poll_gate(double now) = 0;
    virtual void start_gate(double now) = 0;
    virtual FusionState fusion(double now) = 0;
    virtual void pitch_from_file() = 0;                                   // self._pitch = 0.0
    virtual void map_start_lost() = 0;
    // ---- the laws -----------------------------------------------------------------------------------
    virtual std::array<double, 3> command(double now, double dt, double roll_deg, double pitch_deg, double z_up,
                                          double vz_up) = 0;
    virtual double level_throttle(double z_ref_up, double vz_ref_up, double z_up, double vz_up, double dt) = 0;
    virtual bool has_hover() = 0;
    virtual bool has_tracker() = 0;
    virtual void hover_here(const V3& p, const V3& eul) = 0;             // reset, the reference at p, ff zero
    virtual void ff_zero() = 0;
    virtual void enter_takeoff(double now, double z_up) = 0;
    virtual void enter_course() = 0;
    virtual void enter_gate_hold(double now) = 0;
    virtual void enter_circle() = 0;
    virtual void enter_sysid() = 0;
    virtual std::optional<CourseState> course_state() = 0;
    virtual std::optional<HoldState> hold_state() = 0;
    virtual void enter_hold(double now, const V3& p, double z_up, const V3& eul, double lost) = 0;
    virtual void leave_hold(double now, const V3& p, const V3& eul, long n_fixes) = 0;
    virtual std::optional<GateHoldState> gate_state() = 0;
    virtual std::optional<TransitPlan> gate_begin_transit(double now) = 0;
    virtual CircleStep circle_step(double dt, const V3& p, const V3& v, double in_phase) = 0;
    virtual SysidStep sysid_step(double in_phase) = 0;
};

class SequencerCore {
   public:
    SequencerCore(Config cfg, Host* host);

    // ---- the state of one flight (StartSequence._reset_flight) -------------------------------------
    void reset_flight();
    std::string phase = "SETUP";
    double t_phase = 0.0;
    bool killed = false, engaged = false, handback = false;
    std::optional<std::string> land_reason, end_reason;
    double thr = 0.0;
    std::set<std::string> warned;
    // rate-limited ERRORs (owner 2026-11-18: nothing in the air stops the flight; it reports): key -> (last report, swallowed since)
    std::map<std::string, std::pair<double, long>> error_t;
    long set_control_errors = 0;
    // owner 2026-11-18: stale FC telemetry (attitude or IMU older than stall_s) in the air is a level hold at the hover
    // throttle with a loud ERROR, never a land or a kill; the course resumes when it is fresh again
    bool telemetry_stale = false;
    long telemetry_stalls = 0, telemetry_stale_ticks = 0;
    double telemetry_stale_t0 = 0.0;
    static constexpr double ERROR_PERIOD_S = 2.0;
    long cells = 0;
    bool have_baro = false;
    std::optional<double> alt0;
    double ramp_hold = 0.0;
    std::optional<double> v_over_since;
    std::optional<double> tilt_over_since;               // max_tilt_persist_s: when the tilt went over the bar
    std::optional<double> att_err_over_since;            // course_allow_inverted: SO(3) attitude error flip guard
    std::optional<double> inverted_since;                // course_allow_inverted: continuous inversion watchdog
    bool land_inv_recovering = false;                    // true only while recovering upright after mid-Split-S abort into LAND
    double u_hover = 0.0;
    std::optional<double> v_bat_f, v_bat_t, loaded_t;
    double z_ref_up = 0.0;
    long step_i = -1;
    std::optional<double> step_t;
    double hover_vz = 0.0;
    std::optional<double> t_flying, t_armed, t_disarmed, touch_t, lowthr_t, still_t, engage_t;
    bool override_seen_off = false;
    long loop_n = 0;
    bool circle_done = false, sysid_done = false, gate_done = false;
    long sysid_seg = -1;
    std::optional<double> t_gate_hold, t_gate_rehover;
    std::optional<std::string> fence_dry_out;
    bool has_fence_dry = false;

    // ---- the phase machine ---------------------------------------------------------------------------
    void set_phase(const std::string& phase, const std::string& reason = "");
    void warn_once(const std::string& key, const std::string& msg);
    void error_rate(const std::string& key, const std::string& msg, double now, double period_s);
    void kill(const std::string& reason);
    void request_land(const std::string& reason);
    void cut(const std::string& reason);
    void banner(const std::string& kind, const std::vector<std::string>& lines);

    // ---- the references ----------------------------------------------------------------------------------
    double hover_throttle_now(double now);
    double vz_ref() const;
    double hover_ref(double now, double dt);
    double v_cap() const;
    struct Over {
        double speed, cap, held;
    };
    std::optional<Over> v_cap_exceeded(double speed, double now);
    std::optional<Over> tilt_exceeded(const std::optional<double>& tilt, double now, bool stale = false);   // speed = the tilt, cap = the bar

    // ---- the control loop ----------------------------------------------------------------------------------
    // The tick's result: go on, or leave the loop (back to PREFLIGHT, or the flight is over).
    enum class Tick { CONTINUE, PREFLIGHT };
    // One pass of StartSequence.control's loop body at `now`, `dt` since the last one.
    Tick tick(double now, double dt);
    // StartSequence.control: from WAIT_ARM to the closed run, the loop at --loop-hz around tick().
    // True: back to PREFLIGHT (the drone moved or a re-check failed before the arm).
    bool control();
    // StartSequence.flight: PREFLIGHT until ready, then the pilot's arm and engage, until the
    // run is closed. False when the session should end.
    bool flight();
    void manual();

    // ---- PREFLIGHT (preflight.cpp) ---------------------------------------------------------------------
    std::vector<Verdict> verdict;
    std::map<std::string, bool> verdict_ok;
    std::optional<bool> last_ready;
    long armed_waits = 0;
    bool preflight_pass(bool armed);

    Config cfg;

   private:
    void fence_dry(const V3& p, double z_up, double now);
    template <typename F>
    bool check(const std::string& name, bool hard, F fn);
    bool finish_verdict();
    void report_verdict(bool ok);
    Host* h_;
};

bool in_set(const std::string& phase, const char* const* set);
extern const char* const ENGAGED[];
extern const char* const AIRBORNE[];
extern const char* const STREAMING[];

}  // namespace seq
