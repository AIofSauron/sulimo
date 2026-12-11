// guidance.hpp -- the laws' glue in C++: what onboard/start_sequence.py's StartSequence did
// around the control laws each tick, as one class a guidance node can own without Python
// (docs/architecture/cpp-port-and-ros2.md, module 5 and stage R1).
//
// Stage 3 ported the laws (control_core.hpp). Around them the sequence kept:
//
//   command            which law flies this tick -- the course law, the lost-track hold, the hover
//                      cascade, the level law -- its throttle, its sticks for the FC's mode
//                      (cascade_sticks), and its record (`alt`, `hover`, `course`)
//   command_course     the tracker's step into a throttle (the thrust map, the slew) and sticks,
//                      the `yaw_gate` events
//   the hold           --course-lost hold: the entry (the hover law takes over with the course's
//                      trim), the yaw sweep, the resume
//   the entries        enter_takeoff's law part, hover_here (land from where the estimate is),
//                      enter_course's reset and integral seed, the circle and the sysid steps
//   attitude           roll/pitch from the FC under --att-source fc, yaw always the ESKF's
//
// Guidance owns the laws and that state. The sequencer's own state (phase, thr, z_ref_up, the
// hover throttle at the battery's voltage) comes in with every call, as a ROS message from the
// sequencer node will carry it. The gate hold's law (GateHold) is not wired here: its anchor is
// Python (gate_hold.GateAnchor), so GATE_HOLD stays with the Python host.
//
// Held to the Python by onboard/test_guidance_native.py: a second set of laws flown in this
// class beside the flying sequence's own, every tick's sticks, throttle, records and events
// compared bit for bit (the twin method of test_detector_frame_native.py).
#pragma once

#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "../logging/topic_log.hpp"
#include "control/traj/se3_tracker.hpp"
#include "control_core.hpp"

namespace ctl {

struct GuidanceCfg {
    bool angle = true;                  // --fc-mode angle
    bool att_source_fc = true;          // --att-source fc
    double level_limit_deg = 55.0;
    V3 stick_signs{1.0, 1.0, 1.0};
    double idle_throttle = 0.0, max_throttle = 1.0, thr_slew = 0.0;
    double course_se3_thr_slew = 0.0;  // throttle/s during SE(3) COURSE only; 0 = inherit thr_slew
    double fake_course_raise_s = 0.0;   // --fake-course-raise-s: the scripted failure
    double course_lost_yaw_span_deg = 0.0, course_lost_yaw_dps = 0.0, course_lost_max_s = 0.0;
    long course_lost_resume_k = 0;
    double course_ki_xy = 0.0, course_ki_z = 0.0;
    double course_thrust_exp = 1.0;     // --course-thrust-exp: 1 the linear map flown, 2 thrust ~ throttle^2
    // --course-law ohio's term throttle_curve: the FC's own throttle path inverted (from the dump); unset = the map above
    std::optional<FcThrottlePath> fc_throttle;
    // opt-in (--face-init-gate): keep the nose pointed at this world NE target (m) while >= 1.0 m away
    std::optional<V2> face_target_ne;
};

struct FcAtt {                          // the newest MSP_ATTITUDE
    double roll_deg = 0.0, pitch_deg = 0.0, yaw_deg = 0.0;
};

struct Record {                         // one log record: the topic and its values in the declared order
    std::string topic;
    std::vector<aigplog::Value> values;
};
using Event = std::pair<std::string, std::string>;      // kind, detail

struct TickIn {                         // what one tick reads of the sequencer and the estimator
    std::string phase;
    double now = 0.0, dt = 0.0, t_phase = 0.0;
    double roll_deg = 0.0, pitch_deg = 0.0;             // the FC's attitude as control() read it (0 without one)
    double z_up = 0.0, vz_up = 0.0, z_ref_up = 0.0, vz_ref = 0.0;
    double u_hover = 0.0, thr = 0.0;
    V3 p{}, v{}, eul{}, w_body{};
    std::optional<std::array<double, 4>> q_est;         // ESKF attitude [w,x,y,z] FRD->NED; avoids Euler gimbal lock at |pitch|=90 deg
    std::optional<FcAtt> fc_att;
    std::optional<double> baro_alt_m;                   // the raw MSP_ALTITUDE, for the `alt` record
    std::optional<double> alt0;
};

struct TickOut {
    V3 sticks{};
    double thr = 0.0;
    std::vector<Record> records;
    std::vector<Event> events;
};

struct HoldState {                      // --course-lost hold (StartSequence._hold)
    double t0 = 0.0, s = 0.0, yaw0 = 0.0, dir = 1.0;
    std::vector<double> fix_t;
    TrackerOut out;                     // the tick the track was lost on
};

class Guidance {
   public:
    Guidance(GuidanceCfg cfg, FlightLawCfg law_cfg);

    // ---- the laws ---------------------------------------------------------------------------
    GuidanceCfg cfg;
    FlightLawCfg law_cfg;
    FlightLaw law;
    std::unique_ptr<HoverController> hover;             // --law hover / course
    std::unique_ptr<GeometricTracker> tracker;          // COURSE, --course-law pq1
    std::unique_ptr<traj::RefTable> se3_ref;            // COURSE, --course-law se3: the table and its tracker
    std::unique_ptr<traj::Se3Tracker> se3;
    std::unique_ptr<CircleFollower> circle_follow;      // CIRCLE, --circle-mode follow
    std::unique_ptr<CircleReference> circle_track;      // CIRCLE, --circle-mode track
    std::unique_ptr<StepReference> sysid;               // SYSID

    // ---- the state the sequence kept around them -----------------------------------------------
    V2 ff_v{0.0, 0.0}, ff_a{0.0, 0.0};                  // the reference's v and a, NED horizontal
    std::optional<TrackerOut> course_state;
    std::optional<HoldState> hold;
    std::optional<long> yaw_gate;
    std::optional<std::string> yaw_target;
    std::optional<CircleSample> circle_state;

    // StartSequence.flight's law set-up: a fresh level law; the hover law is kept across flights
    void begin_flight();
    void set_hover(const HoverGains& g, const RateSticks& plant, Hold hold_mode);
    // (roll, pitch, yaw) rad in FRD/NED from --att-source; `eul` is the ESKF's
    V3 attitude(const V3& eul, const std::optional<FcAtt>& fc) const;
    // enter_takeoff's law part
    void enter_takeoff(double thr, const V3& p, const V3& eul, const std::optional<FcAtt>& fc);
    // hover.reset(thr); the reference where the estimate is; ff zero
    void hover_here(double thr, const V3& p, const V3& eul, const std::optional<FcAtt>& fc);
    void ff_zero();
    // HANDBACK's frame: the level law's throttle for a gentle descent from here, not integrating
    double level_throttle(double z_ref_up, double vz_ref_up, double z_up, double vz_up, double dt) {
        return law.throttle(z_ref_up, vz_ref_up, z_up, vz_up, dt, false);
    }

    // One control tick while airborne (StartSequence.command). Throws what the course law throws:
    // the caller lands on the hover law (drop_tracker, then command again).
    TickOut command(const TickIn& in);
    void drop_tracker() { tracker.reset(); se3.reset(); se3_ref.reset(); }
    V3 cascade_sticks(const V3& sticks, const V2& att_ref, const V3& w_cmd) const;

    // enter_course: the tracker built by the caller (its path and progress tables), reset at the
    // estimate and seeded with the hover law's trim; (seeded, a_z)
    std::pair<bool, double> enter_course(std::unique_ptr<GeometricTracker> trk, const V3& p, const V3& eul,
                                         const std::optional<FcAtt>& fc, double u_hover);
    // --course-law se3: the table and the gains. The reference starts where the drone hovers (p, its heading), at rest, and a
    // quintic takes it to the table's start (RefTable::bridge_from); the vertical integral starts at the hover law's trim.
    // Returns the bridge's time, s (0: none) and the integral's first share, m/s^2 NED down
    std::pair<double, double> enter_course_se3(std::unique_ptr<traj::RefTable> ref, const traj::Se3Gains& g, const V3& p, double yaw,
                                               double u_hover);
    // the hold: z_ref_up becomes z_up (the caller's field); returns the `course_hold` event
    Event enter_hold(double now, const V3& p, double z_up, const V3& eul, const std::optional<FcAtt>& fc, double lost,
                     double sig_h, double thr, double u_hover);
    double hold_yaw(double now) const;
    Event leave_hold(double now, const V3& p, const V3& eul, const std::optional<FcAtt>& fc, long n_fixes);
    void note_fix(const std::string& label, std::optional<double> range_m, double now);

    // CIRCLE and SYSID: the reference for this tick into the hover law; (done, the nominal duration)
    std::pair<bool, double> circle_step(double dt, const V3& p, const V3& v, double in_phase);
    struct SysidOut {
        long segment, n_segments;
        bool done, out;
        V2 p_ref;
        double duration;
    };
    SysidOut sysid_step(double in_phase);

   private:
    TickOut command_course(const TickIn& in);
    TickOut command_se3(const TickIn& in);
    Record course_record(const TrackerOut& o, int hold_flag, const V3& rpy) const;
};

}  // namespace ctl
