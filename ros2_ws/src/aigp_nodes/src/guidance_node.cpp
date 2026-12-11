// guidance_node -- the control laws and their glue as one node (module 5 of the design): state
// in, StickCommand out. It wraps ctl::Guidance (native/control/guidance.hpp), the class held to
// StartSequence's law-side methods by the twin flights, over the stage-3 laws.
//
//   in    /seq/status      the control tick: the phase, the references (z_ref_up, vz_ref), the
//                          sequencer's own throttle where no law flies, the hover throttle at
//                          the battery's voltage. One StickCommand goes out per tick.
//         /seq/guidance_cmd  the entries: takeoff, hover here, the course, the lost-track hold,
//                          the circle, the sysid steps
//         /est/state       the pose, velocity, attitude and body rates
//         /fc/attitude, /fc/altitude, /fc/link   roll/pitch under --att-source fc, the raw
//                          barometer for the `alt` record, the FC's rate profile
//         /est/mapgate     an accepted ranged fix: the yaw handoff, the hold's count, the crossings
//   out   /cmd/sticks      the RC setpoint (fc_link clamps and neutralises)
//         /guidance/status what the sequencer reads back: the law's throttle, the course's
//                          progress, the hold, the circle's and the sysid's steps
//         /seq/cmd         the tick's `cmd` record
//         /log/records     `alt`, `hover`, `course` in the log's declared schema
//         /seq/events      the laws' events
//
// At COURSE entry the path is built here (ctl::build_course: the approach from the hover point
// onto the race path the bundle carries).
#include "aigp_msgs/msg/cmd.hpp"
#include "aigp_msgs/msg/estimator_state.hpp"
#include "aigp_msgs/msg/fc_altitude.hpp"
#include "aigp_msgs/msg/fc_attitude.hpp"
#include "aigp_msgs/msg/fc_link.hpp"
#include "aigp_msgs/msg/guidance_command.hpp"
#include "aigp_msgs/msg/guidance_status.hpp"
#include "aigp_msgs/msg/map_gate_result.hpp"
#include "aigp_msgs/msg/sequencer_status.hpp"
#include "aigp_msgs/msg/stick_command.hpp"
#include "aigp_nodes/common.hpp"
#include "control/course_build.hpp"
#include "aigp_nodes/rate_level.hpp"
#include "control/guidance.hpp"
#include "pyfmt.hpp"

using namespace aigp;
using std::placeholders::_1;

namespace {

// --course-law (aigp.registry.COURSE_LAW_NAMES, "geometric" an alias of "pq1"): an unknown name ends the node
// at the course's entry (the bundle builder refuses it before that)
ctl::CourseLaw course_law_of(const std::string& n) {
    if (n == "pq1" || n == "geometric") return ctl::CourseLaw::PQ1;
    if (n == "ohio") return ctl::CourseLaw::OHIO;
    if (n == "timed_line") return ctl::CourseLaw::TIMED_LINE;
    throw std::runtime_error("guidance: unknown course law '" + n + "' (ohio, pq1, timed_line; geometric = pq1)");
}

// --course-ohio-terms (aigp.registry.OHIO_TERM_NAMES): an unknown name ends the node
ctl::OhioTerms ohio_terms_of(const YAML::Node& seq) {
    ctl::OhioTerms t;
    for (const auto& x : seq) {
        const std::string n = x.as<std::string>();
        if (n == "thrust_vector") t.thrust_vector = true;
        else if (n == "rotor_drag") t.rotor_drag = true;
        else if (n == "throttle_curve") t.throttle_curve = true;
        else if (n == "dead_time_lead") t.dead_time_lead = true;
        else if (n == "angle_lag_lead") t.angle_lag_lead = true;
        else if (n == "body_yaw_rate") t.body_yaw_rate = true;
        else if (n == "command_drag") t.command_drag = true;
        else if (n == "vector_collective") t.vector_collective = true;
        else if (n == "no_yaw_damping") t.no_yaw_damping = true;
        else if (n == "yaw_reference_first") t.yaw_reference_first = true;
        else if (n == "clamp_feedback_only") t.clamp_feedback_only = true;
        else throw std::runtime_error("guidance: unknown ohio term '" + n + "'");
    }
    return t;
}

ctl::YawMode yaw_mode_of(const std::string& n) {
    if (n == "tangent") return ctl::YawMode::TANGENT;
    if (n == "next_gate") return ctl::YawMode::NEXT_GATE;
    if (n == "handoff") return ctl::YawMode::HANDOFF;
    if (n == "plan") return ctl::YawMode::PLAN;
    if (n == "plan_occl") return ctl::YawMode::PLAN_OCCL;
    if (n == "plan_localize") return ctl::YawMode::PLAN_LOCALIZE;
    if (n == "plan_stack") return ctl::YawMode::PLAN_STACK;
    if (n == "plan_stack_back9t") return ctl::YawMode::PLAN_STACK_BACK9T;
    if (n == "plan_stack_back_all") return ctl::YawMode::PLAN_STACK_BACK_ALL;
    throw std::runtime_error("unknown yaw source " + n);
}

ctl::Hold hold_of(const std::string& n) {
    if (n == "position") return ctl::Hold::POSITION;
    if (n == "velocity") return ctl::Hold::VELOCITY;
    if (n == "level") return ctl::Hold::LEVEL;
    return ctl::Hold::OTHER;
}

ctl::CircleYaw circle_yaw_of(const std::string& n) {
    if (n == "tangent") return ctl::CircleYaw::TANGENT;
    if (n == "centre") return ctl::CircleYaw::CENTRE;
    return ctl::CircleYaw::FIXED;
}

ctl::V3 v3(const YAML::Node& n) { return {n[0].as<double>(), n[1].as<double>(), n[2].as<double>()}; }

}  // namespace

class GuidanceNode : public rclcpp::Node {
   public:
    GuidanceNode() : Node("guidance"), clock_(*this), events_(*this, clock_) {
        b_ = load_bundle(*this)["guidance"];
        ctl::GuidanceCfg c;
        const YAML::Node k = b_["cfg"];
        c.angle = k["angle"].as<bool>();
        c.att_source_fc = k["att_source_fc"].as<bool>();
        c.level_limit_deg = k["level_limit_deg"].as<double>();
        c.stick_signs = v3(k["stick_signs"]);
        c.idle_throttle = k["idle_throttle"].as<double>();
        c.max_throttle = k["max_throttle"].as<double>();
        c.thr_slew = k["thr_slew"].as<double>();
        if (k["course_se3_thr_slew"]) c.course_se3_thr_slew = k["course_se3_thr_slew"].as<double>();
        c.fake_course_raise_s = k["fake_course_raise_s"].as<double>();
        c.course_lost_yaw_span_deg = k["course_lost_yaw_span_deg"].as<double>();
        c.course_lost_yaw_dps = k["course_lost_yaw_dps"].as<double>();
        c.course_lost_max_s = k["course_lost_max_s"].as<double>();
        c.course_lost_resume_k = k["course_lost_resume_k"].as<long>();
        c.course_ki_xy = k["course_ki_xy"].as<double>();
        c.course_ki_z = k["course_ki_z"].as<double>();
        if (k["course_thrust_exp"]) c.course_thrust_exp = k["course_thrust_exp"].as<double>();
        if (k["fc_throttle"] && !k["fc_throttle"].IsNull()) {      // --course-law ohio's throttle_curve term
            const YAML::Node f = k["fc_throttle"];
            c.fc_throttle = ctl::FcThrottlePath(f["min_check"].as<double>(), f["idle"].as<double>(), f["throttle_curve"].as<bool>(),
                                                f["thr_mid"].as<double>(), f["thr_expo"].as<double>(), f["thrust_linear"].as<double>(),
                                                f["dyn_idle_min_rpm"].as<double>(), f["motor_exp"].as<double>(),
                                                f["hover_throttle"].as<double>());
        }
        if (k["face_target_ne"] && !k["face_target_ne"].IsNull()) {   // --face-init-gate: keep nose pointed at this gate NE (m)
            const YAML::Node t = k["face_target_ne"];
            c.face_target_ne = ctl::V2{t[0].as<double>(), t[1].as<double>()};
        }
        const YAML::Node l = b_["law"];
        law_.angle = l["angle"].as<bool>();
        law_.att_kp = l["att_kp"].as<double>();
        law_.max_rate_dps = l["max_rate_dps"].as<double>();
        law_.stick_signs = v3(l["stick_signs"]);
        law_.max_throttle = l["max_throttle"].as<double>();
        law_.hover_throttle = l["hover_throttle"].as<double>();
        law_.thr_band = l["thr_band"].as<double>();
        law_.idle_throttle = l["idle_throttle"].as<double>();
        law_.liftoff_m = l["liftoff_m"].as<double>();
        law_.alt_kp = l["alt_kp"].as<double>();
        law_.alt_kd = l["alt_kd"].as<double>();
        law_.alt_i_band_m = l["alt_i_band_m"].as<double>();
        law_.alt_ki_level = l["alt_ki_level"].as<double>();
        law_.alt_i_max = l["alt_i_max"].as<double>();
        law_.thr_slew = l["thr_slew"].as<double>();
        cfg_ = c;
        descent_mps_ = load_bundle_seq("descent_mps");
        // past the telemetry watchdog's kill (4 x --stall-s): when the FC link itself goes silent the
        // estimator has no samples either, and that case is the sequencer's to judge, as in the Python
        est_stale_s_ = 4.5 * load_bundle_seq("stall_s");
        level_ = std::make_unique<RateLevel>(l);
        level_after_s_ = b_["rate_stall_s"].as<double>();
        g_ = std::make_unique<ctl::Guidance>(c, law_);

        sticks_pub_ = create_publisher<aigp_msgs::msg::StickCommand>("/cmd/sticks", qos_latest());
        status_pub_ = create_publisher<aigp_msgs::msg::GuidanceStatus>("/guidance/status", qos_command());
        cmd_pub_ = create_publisher<aigp_msgs::msg::Cmd>("/seq/cmd", qos_log());
        log_pub_ = create_publisher<aigp_msgs::msg::LogRecord>("/log/records", qos_log());
        est_sub_ = create_subscription<aigp_msgs::msg::EstimatorState>(
            "/est/state", qos_latest(), [this](aigp_msgs::msg::EstimatorState::SharedPtr m) {
                est_ = *m;
                if (!cfg_.att_source_fc) {
                    const double qn = std::hypot(std::hypot(m->q[0], m->q[1]), std::hypot(m->q[2], m->q[3]));
                    if (qn > 1e-6) level_->set_quaternion(time_of(m->header.stamp), {m->q[0], m->q[1], m->q[2], m->q[3]});
                }
            });
        att_sub_ = create_subscription<aigp_msgs::msg::FcAttitude>(
            "/fc/attitude", qos_sensor(), [this](aigp_msgs::msg::FcAttitude::SharedPtr m) {
                att_ = *m;
                level_->set_attitude(time_of(m->header.stamp), m->roll_deg, m->pitch_deg);
            });
        alt_sub_ = create_subscription<aigp_msgs::msg::FcAltitude>(
            "/fc/altitude", qos_latest(), [this](aigp_msgs::msg::FcAltitude::SharedPtr m) { alt_ = *m; });
        link_sub_ = create_subscription<aigp_msgs::msg::FcLink>("/fc/link", qos_latest(),
                                                                 std::bind(&GuidanceNode::on_link, this, _1));
        fix_sub_ = create_subscription<aigp_msgs::msg::MapGateResult>("/est/mapgate", qos_log(), [this](aigp_msgs::msg::MapGateResult::SharedPtr m) {
            if (m->accepted && !m->bearing) g_->note_fix(m->gate, m->range_m, time_of(m->header.stamp));
        });
        gcmd_sub_ = create_subscription<aigp_msgs::msg::GuidanceCommand>("/seq/guidance_cmd", qos_command(),
                                                                         std::bind(&GuidanceNode::on_cmd, this, _1));
        seq_sub_ = create_subscription<aigp_msgs::msg::SequencerStatus>("/seq/status", qos_command(),
                                                                        std::bind(&GuidanceNode::on_tick, this, _1));
        RCLCPP_INFO(get_logger(), "guidance: law %s, FC mode %s", b_["law_name"].as<std::string>().c_str(), c.angle ? "angle" : "acro");
    }

   private:
    double load_bundle_seq(const char* key) {
        std::string path;
        get_parameter("bundle", path);
        return YAML::LoadFile(path)["seq"][key].as<double>();
    }

    std::optional<ctl::FcAtt> fc() const {
        if (!att_) return std::nullopt;
        return ctl::FcAtt{att_->roll_deg, att_->pitch_deg, att_->yaw_deg};
    }
    ctl::V3 p() const { return est_ ? ctl::V3{est_->p[0], est_->p[1], est_->p[2]} : ctl::V3{0.0, 0.0, 0.0}; }
    ctl::V3 eul() const { return est_ ? ctl::V3{est_->rpy[0], est_->rpy[1], est_->rpy[2]} : ctl::V3{0.0, 0.0, 0.0}; }

    // In RATE, no rate curves on this node's /fc/link yet: the hover law cannot be built from the FC's profile now. At BEGIN_FLIGHT
    // that is a wait, not a refusal. The session starts when the sequencer's own /fc/link is complete, and on Gimli (2026-12-08)
    // guidance's copy had no curves 0.4-0.5 s after the link opened while the sequencer's had had them for 0.25 s: a refusal there,
    // in WAIT_ARM where request_land does nothing, used up the sequencer's landing on every later guidance error of the flight.
    bool curves_missing() const {
        return b_["has_hover"].as<bool>() && !g_->hover && !cfg_.angle && (!link_ || link_->rc_tuning.empty());
    }

    void on_link(aigp_msgs::msg::FcLink::SharedPtr m) {
        link_ = *m;
        level_->set_tuning(m->rc_tuning);
        if (hover_wait_ && !m->rc_tuning.empty()) {      // BEGIN_FLIGHT waited for these: the law now
            hover_wait_ = false;
            try {
                make_hover();
            } catch (const std::exception& ex) {          // a profile the sticks are not made for: PREFLIGHT's `rate curves` FAILs it,
                events_("FAIL", std::string("guidance: ") + ex.what());     // and ENTER_TAKEOFF refuses it again (the sequencer lands)
            }
        }
    }

    // the FC's rate profile; in ANGLE the defaults when it has none, in RATE a refusal (the sequencer lands)
    void make_hover() {
        if (!b_["has_hover"].as<bool>() || g_->hover) return;
        ctl::RateSticks plant;
        std::string src = "FC";
        const std::string why = ctl::decode_rc_tuning(link_ ? link_->rc_tuning : std::vector<uint8_t>{}, plant.curves);
        if (!why.empty()) {
            // in RATE every stick is a rate through these curves; in ANGLE only yaw is
            if (!cfg_.angle) throw std::runtime_error("no RATE flight on default rate curves: " + why);
            src = "defaults (" + why + ")";
            const YAML::Node d = b_["default_curves"];
            for (size_t i = 0; i < 3; ++i)
                plant.curves[i] = ctl::RateCurve(d[i][0].as<double>(), d[i][1].as<double>(), d[i][2].as<double>(), ctl::SETPOINT_RATE_LIMIT);
        }
        plant.stick_signs = cfg_.stick_signs;
        ctl::HoverGains hg;
        const YAML::Node h = b_["hover_gains"];
#define F(f) hg.f = h[#f].as<double>()
        F(pos_kp); F(pos_kd); F(pos_ki); F(pos_err_max); F(pos_int_max); F(tilt_max); F(tilt_slew); F(att_kp); F(att_kd);
        F(yaw_kp); F(rate_max); F(yaw_rate_max); F(ang_accel_max); F(rate_tau); F(hover_throttle); F(idle_throttle);
        F(max_throttle); F(alt_kp); F(alt_kd); F(alt_ki); F(alt_int_max); F(thr_slew); F(thr_floor_frac); F(tilt_comp_max);
#undef F
        g_->set_hover(hg, plant, hold_of(b_["hold"].as<std::string>()));
        std::string curves;
        for (size_t i = 0; i < 3; ++i) {
            const ctl::RateCurve& c = plant.curves[i];
            curves += std::string(i ? ", " : "") + "rc " + pyfmt::g(c.rc_rate) + " srate " + pyfmt::g(c.srate) + " expo " +
                      pyfmt::g(c.expo) + " -> " + pyfmt::fixed(c.max_rate_dps(), 0) + " deg/s";
        }
        events_("info", "hover law: rate curves from " + src + ": " + curves + "; hold=" + b_["hold"].as<std::string>() +
                            " att_source=" + (cfg_.att_source_fc ? "fc" : "eskf"));
    }

    // the entries that start from the hover law's reference: refused (the sequencer lands) without one
    void need_hover(const char* what) const {
        if (!g_->hover) throw std::runtime_error(std::string(what) + " starts from the hover law, and there is none (--law " +
                                                 b_["law_name"].as<std::string>() + ")");
    }

    void enter_course(double now, double u_hover) {
        const YAML::Node c = b_["course"];
        if (c["law"] && c["law"].as<std::string>() == "se3") {
            // --course-law se3: the geometric controller on gen_traj's table (traj/se3_tracker.hpp)
            const YAML::Node s = c["se3"];
            auto ref = std::make_unique<traj::RefTable>(traj::RefTable::load_csv(s["table"].as<std::string>()));
            traj::Se3Gains sg;
            sg.tilt_max = s["tilt_max"].as<double>();
            if (s["w_max_dps"]) sg.w_max = s["w_max_dps"].as<double>() * M_PI / 180.0;
            if (s["drag_kq"]) sg.drag_kq = s["drag_kq"].as<double>();
            if (s["e_x_max"]) sg.e_x_max = s["e_x_max"].as<double>();
            if (s["e_v_max"]) sg.e_v_max = s["e_v_max"].as<double>();
            if (s["sigma"]) sg.sigma = s["sigma"].as<double>();
            if (s["tilt_prioritized"]) sg.tilt_prioritized = s["tilt_prioritized"].as<bool>();
            if (s["allow_inverted"]) sg.allow_inverted = s["allow_inverted"].as<bool>();
            if (s["tilt_dev_max_deg"]) sg.tilt_dev_max = s["tilt_dev_max_deg"].as<double>() * M_PI / 180.0;
            // Defense-in-depth table/flag pairing checks (mirrors onboard/seqlib/args.py)
            const bool ref_has_att = !ref->x.empty() && ref->x.front().has_att;
            if (sg.allow_inverted) {
                if (!ref_has_att)
                    throw std::runtime_error("se3: allow_inverted requires a 28-column full-attitude table (qw..c_ref)");
                if (cfg_.att_source_fc)
                    throw std::runtime_error("se3: allow_inverted cannot fly with att_source=fc (use eskf)");
                if (s["heading"] && s["heading"].as<std::string>() != "table")
                    throw std::runtime_error("se3: allow_inverted requires heading=table");
            } else if (ref_has_att) {
                throw std::runtime_error("se3: 28-column full-attitude (Split-S) table requires allow_inverted=true");
            }
            sg.predict_s = s["predict_s"].as<double>();
            sg.predict_act_s = sg.predict_s;      // the delay compensated is the command's: the estimate is 0-6 ms old
            sg.kR_yaw = s["k_yaw"].as<double>();
            sg.kp = Eigen::Vector3d(s["kp"][0].as<double>(), s["kp"][1].as<double>(), s["kp"][2].as<double>());
            sg.kv = Eigen::Vector3d(s["kv"][0].as<double>(), s["kv"][1].as<double>(), s["kv"][2].as<double>());
            sg.ki = Eigen::Vector3d(s["ki"][0].as<double>(), s["ki"][1].as<double>(), s["ki"][2].as<double>());
            sg.kR = s["kr"].as<double>();
            sg.ff_lead_s = s["ff_lead_s"].as<double>();
            sg.ff_lead_yaw_s = s["ff_lead_yaw_s"].as<double>();
            sg.ff_lead_thrust_s = s["ff_lead_thrust_s"].as<double>();
            sg.D = Eigen::Vector3d(s["drag"][0].as<double>(), s["drag"][1].as<double>(), s["drag"][2].as<double>());
            sg.idle = g_->cfg.idle_throttle;
            sg.max_throttle = g_->cfg.max_throttle;
            const double dur = ref->duration(), len = ref->s.back();
            const traj::FlatState x0 = ref->at(0.0);
            const ctl::V3 p0 = p();
            const auto [bridge_s, a_z] = g_->enter_course_se3(std::move(ref), sg, p0, eul()[2], u_hover);
            events_.at(now, "info", "course: se3 on " + s["table"].as<std::string>() + ": " + pyfmt::fixed(dur, 2) + " s, " +
                                        pyfmt::fixed(len, 1) + " m from N " + pyfmt::fixed(x0.p[0], 2) + " E " + pyfmt::fixed(x0.p[1], 2) +
                                        " z_up " + pyfmt::fixed(-x0.p[2], 2) + "; state prediction " + pyfmt::fixed(sg.predict_s * 1000, 0) +
                                        " ms; drag " + pyfmt::fixed(sg.D[0], 3) + "; kp " + pyfmt::fixed(sg.kp[0], 1) + " kv " + pyfmt::fixed(sg.kv[0], 1) +
                                        " kR " + pyfmt::fixed(sg.kR, 1) + " w_max " + pyfmt::fixed(sg.w_max * 180.0 / M_PI, 0) +
                                        " deg/s; throttle " + (g_->cfg.fc_throttle ? "the FC's path" : "square") +
                                        " (slew " + pyfmt::fixed(g_->cfg.course_se3_thr_slew > 0.0 ? g_->cfg.course_se3_thr_slew : g_->cfg.thr_slew, 2) + "/s)" +
                                        "; " + (bridge_s > 0.0 ? "a " + pyfmt::fixed(bridge_s, 2) + " s bridge from the hover at N " : std::string("no bridge, the hover is at N ")) +
                                        pyfmt::fixed(p0[0], 2) + " E " + pyfmt::fixed(p0[1], 2) + " z_up " + pyfmt::fixed(-p0[2], 2) +
                                        "; the hover law's trim " + pyfmt::fixed(a_z, 2) + " m/s^2; NOT flown");
            return;
        }
        ctl::RaceTables rt;
        const YAML::Node r = c["race"];
        rt.pts = rows3(r["pts"]);
        rt.T = rows3(r["T"]);
        rt.dT = rows3(r["dT"]);
        rt.s = vecd(r["s"]);
        rt.s_knot = vecd(r["s_knot"]);
        rt.length = r["length"].as<double>();
        for (const auto& kn : r["knots"]) rt.knots.push_back(ctl::RaceKnot{kn["name"].as<std::string>(), kn["gate_id"].as<long>(), v3(kn["pos_ned"])});
        std::vector<ctl::MapCrossing> gates;
        for (const auto& x : c["gates"])
            gates.push_back(ctl::MapCrossing{x["gate_id"].as<long>(), x["lap"].as<long>(), x["lap_gate"].as<std::string>(),
                                             v3(x["opening_centre_ned"]), v3(x["through_axis_ned"])});
        const ctl::V3 hover_ned{g_->hover->p_ref[0], g_->hover->p_ref[1], -b_["hover_alt"].as<double>()};
        ctl::BuiltCourse bc = ctl::build_course(rt, hover_ned, c["stop_past_m"].as<double>(), c["stop_after_gate"].as<std::string>());
        auto trk = std::make_unique<ctl::GeometricTracker>();
        trk->path = bc.path;
        if (c["speed_table"]) trk->set_speed_table(vecd(c["speed_table"]["s"]), vecd(c["speed_table"]["v"]));
        ctl::GeoGains& gg = trk->g;
        const YAML::Node n = c["gains"];
        gg.kx = v3(n["kx"]);
        gg.kv = v3(n["kv"]);
        gg.ki = v3(n["ki"]);
        gg.a_int_max = v3(n["a_int_max"]);
#define F(f) gg.f = n[#f].as<double>()
        F(tilt_max); F(att_slew); F(e_x_max); F(e_v_max); F(a_z_lim); F(a_z_min); F(a_z_max); F(cruise); F(v_min);
        F(speed_rate); F(a_lat_max); F(a_stop); F(curv_preview_m); F(max_lead); F(lead_ramp_s); F(ff_acc_max);
        F(yaw_horizon_m); F(kyaw); F(yaw_rate_max); F(k_yaw_ff); F(yaw_gate_release_m); F(yaw_handoff_s);
        F(yaw_handoff_rate); F(yaw_handoff_within_m); F(k_att); F(k_ff); F(ff_tau); F(k_damp); F(rate_max);
        F(ang_accel_max); F(rate_tau); F(cos_tilt_floor); F(thrust_min); F(thrust_max); F(state_predict_s);
        if (n["tilt_vector"]) gg.tilt_vector = n["tilt_vector"].as<double>();
        // --course-law and timed_line's and ohio's numbers (2026-10-14): absent in an older bundle = pq1, the flown law
#define O(f) if (n[#f]) gg.f = n[#f].as<double>()
        O(catchup_v); O(ff_lead_s); O(ff_lead_thr_s); O(att_lead_s); O(drag_dx); O(drag_dy); O(drag_kq); O(drag_dz);
        O(yaw_flat); O(yaw_accel_max);
#undef O
        if (n["law"]) gg.law = course_law_of(n["law"].as<std::string>());
        if (c["ohio_terms"]) gg.ohio = ohio_terms_of(c["ohio_terms"]);
        if (gg.law == ctl::CourseLaw::OHIO) trk->check_ohio();
#undef F
        gg.yaw_mode = yaw_mode_of(c["yaw_mode"].as<std::string>());
        trk->has_progress = true;
        trk->progress = ctl::build_progress(bc, gates);
        // --course-progress (flight_client/course_progress.py PROGRESS_RULES): an unknown rule refuses the node
        if (c["progress_rule"]) {
            const std::string rule = c["progress_rule"].as<std::string>();
            if (rule != "sequential" && rule != "resync")
                throw std::runtime_error("guidance: unknown --course-progress '" + rule + "' (sequential, resync)");
            trk->progress.resync = rule == "resync";
        }
        if (c["progress_pass_time_s"]) trk->progress.pass_time_s = c["progress_pass_time_s"].as<double>();
        if (c["yaw_plan"]) {                  // a plan yaw law's tables (tools/ros2/bundle.py), set before the source is built
            const YAML::Node yp = c["yaw_plan"];
            ctl::YawPlan pl;
            pl.s_race0 = yp["s_race0"].as<double>();
            pl.v_ref_mps = yp["v_ref_mps"].as<double>();
            pl.rate_dps = yp["rate_dps"].as<double>();
            pl.knots = yp["knots"].as<std::string>();
            pl.s = vecd(yp["s"]);
            pl.yaw = vecd(yp["yaw"]);
            for (const auto& x : yp["primary"])
                pl.primary.push_back(x.IsNull() ? std::optional<std::string>{} : std::optional<std::string>{x.as<std::string>()});
            if (pl.s.empty() || pl.s.size() != pl.yaw.size() || pl.s.size() != pl.primary.size())
                throw std::runtime_error("guidance: the bundle's yaw plan: s, yaw and primary must be non-empty and of one length");
            trk->plan = pl;
            trk->has_plan = true;
        }
        trk->make_yaw_source();
        trk->reset(trk->path.at_p(0.0), 0.0, 0.0);
        const double s_end = bc.path.s_end, approach = bc.approach_length, kmax = *std::max_element(bc.path.kappa.begin(), bc.path.kappa.end());
        auto seeded = g_->enter_course(std::move(trk), p(), eul(), fc(), u_hover);
        events_.at(now, "info", "course: approach " + pyfmt::fixed(approach, 2) + " m from N " + pyfmt::fixed(hover_ned[0], 2) + " E " +
                                    pyfmt::fixed(hover_ned[1], 2) + " z_up " + pyfmt::fixed(-hover_ned[2], 2) + " to the first knot, race " +
                                    pyfmt::fixed(rt.length, 1) + " m, stop at s " + pyfmt::fixed(s_end, 1) + " m; tightest radius " +
                                    pyfmt::fixed(1.0 / std::max(kmax, 1e-9), 2) + " m; cruise " + pyfmt::fixed(gg.cruise, 2) +
                                    " m/s; yaw " + c["yaw_mode"].as<std::string>() +
                                    (seeded.first ? "; integral seeded from the hover law" : ""));
    }

    void on_cmd(aigp_msgs::msg::GuidanceCommand::SharedPtr m) {
        using C = aigp_msgs::msg::GuidanceCommand;
        refused_.clear();
        try {
            switch (m->kind) {
                case C::BEGIN_FLIGHT:
                    g_->begin_flight();
                    hover_wait_ = curves_missing();
                    if (hover_wait_)
                        events_.at(m->now, "info", "hover law: waiting for the FC's rate curves (MSP_RC_TUNING) on /fc/link");
                    else
                        make_hover();
                    error_.clear();
                    step_valid_ = false;
                    break;
                case C::ENTER_TAKEOFF:
                    hover_wait_ = false;
                    make_hover();              // a BEGIN_FLIGHT that never arrived (or whose curves never came) must not leave the flight without its law
                    g_->enter_takeoff(m->thr, p(), eul(), fc());
                    if (g_->hover)
                        events_.at(m->now, "info", "hover point N " + pyfmt::fixed(g_->hover->p_ref[0], 2) + " E " + pyfmt::fixed(g_->hover->p_ref[1], 2) +
                                                       " m, yaw " + pyfmt::fixed(g_->hover->yaw_ref * 180.0 / 3.141592653589793, 1) +
                                                       " deg; rates commanded, roll/pitch from " + (cfg_.att_source_fc ? "fc" : "eskf") +
                                                       ", yaw from the ESKF");
                    break;
                case C::HOVER_HERE:
                    if (g_->hover) g_->hover_here(m->thr, p(), eul(), fc());
                    break;
                case C::FF_ZERO:
                    g_->ff_zero();
                    break;
                case C::ENTER_COURSE:
                    need_hover("the course");
                    enter_course(m->now, u_hover_);
                    break;
                case C::ENTER_HOLD: {
                    ctl::Event ev = g_->enter_hold(m->now, p(), m->z_up, eul(), fc(), m->lost, est_ ? est_->sigma_h : 0.0, thr_, u_hover_);
                    events_.at(m->now, ev.first, ev.second);
                    break;
                }
                case C::LEAVE_HOLD: {
                    ctl::Event ev = g_->leave_hold(m->now, p(), eul(), fc(), m->n_fixes);
                    events_.at(m->now, ev.first, ev.second);
                    break;
                }
                case C::ENTER_CIRCLE: {
                    need_hover("the circle");
                    const YAML::Node c = b_["circle"];
                    std::optional<double> cb;
                    if (c["centre_bearing"] && !c["centre_bearing"].IsNull()) cb = c["centre_bearing"].as<double>();
                    const ctl::V2 p0 = g_->hover->p_ref;
                    const double yaw0 = g_->hover->yaw_ref;
                    g_->circle_follow.reset();
                    g_->circle_track.reset();
                    if (c["mode"].as<std::string>() == "follow")
                        g_->circle_follow = std::make_unique<ctl::CircleFollower>(
                            p0, yaw0, c["radius"].as<double>(), c["speed"].as<double>(), c["laps"].as<double>(), c["direction"].as<double>(),
                            c["ramp_s"].as<double>(), circle_yaw_of(c["yaw"].as<std::string>()), cb, 2.0, 0.3, 0.25);
                    else
                        g_->circle_track = std::make_unique<ctl::CircleReference>(
                            p0, yaw0, c["radius"].as<double>(), c["speed"].as<double>(), c["laps"].as<double>(), c["direction"].as<double>(),
                            c["ramp_s"].as<double>(), circle_yaw_of(c["yaw"].as<std::string>()), cb);
                    step_valid_ = false;
                    break;
                }
                case C::ENTER_SYSID: {
                    need_hover("the sysid steps");
                    const YAML::Node s = b_["sysid"];
                    g_->sysid = std::make_unique<ctl::StepReference>(g_->hover->p_ref, g_->hover->yaw_ref, s["step_m"].as<double>(),
                                                                     s["bearing"].as<double>(), s["hold_s"].as<double>(), s["reps"].as<long>());
                    step_valid_ = false;
                    break;
                }
            }
        } catch (const std::exception& ex) {
            refused_ = ex.what();
            events_.at(m->now, "FAIL", std::string("guidance: ") + ex.what());
        }
    }

    // One control tick: the sequencer's status in, the frame out
    void on_tick(aigp_msgs::msg::SequencerStatus::SharedPtr m) {
        const double now = time_of(m->header.stamp);
        u_hover_ = m->u_hover;
        ctl::V3 sticks{0.0, 0.0, 0.0};
        double thr = m->thr;
        bool step_done = false;
        double step_duration = 0.0;
        ctl::Guidance::SysidOut sys{};
        const ctl::V3 pv = p(), vv = est_ ? ctl::V3{est_->v[0], est_->v[1], est_->v[2]} : ctl::V3{0.0, 0.0, 0.0};
        // A law cannot fly on a state the estimator stopped renewing. No frame goes out: the
        // transmitter's stall guard takes over (level, descending), and the sequencer lands on the error.
        const double est_age = est_ ? now - time_of(est_->header.stamp) : 0.0;
        if (m->controlled && !m->killed && est_ && est_age > est_stale_s_) {
            if (error_.empty()) {
                error_ = "the estimator's state is " + pyfmt::fixed(est_age, 1) + " s old";
                events_.at(now, "FAIL", "guidance: " + error_ + ": no frame from the laws; the transmitter's stall guard flies (level, descending)");
            }
            aigp_msgs::msg::GuidanceStatus s;
            s.header = header(now);
            s.loop_n = m->loop_n;
            s.thr = thr_;
            s.error = error_;
            status_pub_->publish(s);
            return;
        }
        // RATE: the last rates of a law whose estimate stopped, and the centred sticks of a tick no law flies (the sequencer's stale
        // telemetry), both leave the drone banked. The FC's own attitude levels it until the law is back.
        const bool est_old = m->controlled && est_ && est_age > level_after_s_;
        const bool level = !cfg_.angle && m->airborne && !m->killed && (est_old || !m->controlled);
        if (level && est_old && !est_old_)
            events_.at(now, "warn", "the estimator's state is " + pyfmt::fixed(est_age, 2) + " s old: levelling on the FC's attitude at the hover throttle");
        est_old_ = level && est_old;
        try {
            if (m->phase == "CIRCLE" && (g_->circle_follow || g_->circle_track)) {
                auto r = g_->circle_step(m->dt, pv, vv, now - m->t_phase);
                step_done = r.first;
                step_duration = r.second;
                step_valid_ = true;
            } else if (m->phase == "SYSID" && g_->sysid) {
                sys = g_->sysid_step(now - m->t_phase);
                step_done = sys.done;
                step_duration = sys.duration;
                step_valid_ = true;
            }
            if (level) {
                const std::array<double, 4> s = (*level_)(now);
                sticks = {s[0], s[1], s[2]};
                // Inverted: always floor to idle_throttle (never hold hover thrust downward, even on tele_stale);
                // landing: keep current descent throttle
                if (level_->inverted(now)) thr = cfg_.idle_throttle;
                else if (m->controlled) thr = (m->phase == "LAND" ? thr_ : m->u_hover);
            } else if (m->controlled && !m->killed && est_) {
                ctl::TickIn in;
                in.phase = m->phase;
                in.now = now;
                in.dt = m->dt;
                in.t_phase = m->t_phase;
                in.roll_deg = m->roll_deg;
                in.pitch_deg = m->pitch_deg;
                in.z_up = m->z_up;
                in.vz_up = m->vz_up;
                in.z_ref_up = m->z_ref_up;
                in.vz_ref = m->vz_ref;
                in.u_hover = m->u_hover;
                in.thr = thr_;
                in.p = pv;
                in.v = vv;
                in.eul = eul();
                const double qn = std::hypot(std::hypot(est_->q[0], est_->q[1]), std::hypot(est_->q[2], est_->q[3]));
                if (qn > 1e-6) in.q_est = std::array<double, 4>{est_->q[0], est_->q[1], est_->q[2], est_->q[3]};
                in.w_body = {est_->w_body[0], est_->w_body[1], est_->w_body[2]};
                in.fc_att = fc();
                if (alt_) in.baro_alt_m = alt_->alt_m;
                if (m->has_alt0) in.alt0 = m->alt0;
                ctl::TickOut out;
                try {
                    out = g_->command(in);
                } catch (const std::exception& ex) {
                    // the course law raised: land on the hover law (the sequencer asks for the
                    // landing when it reads the error), and fly this tick on it
                    error_ = std::string("course law raised ") + ex.what();
                    events_.at(now, "FAIL", error_ + ": landing on the hover law");
                    g_->drop_tracker();
                    if (g_->hover) g_->hover_here(thr_, pv, eul(), fc());
                    out = g_->command(in);
                }
                sticks = out.sticks;
                thr = out.thr;
                for (const ctl::Record& r : out.records) log_pub_->publish(log_record(r.topic, r.values, now));
                for (const ctl::Event& ev : out.events) events_.at(now, ev.first, ev.second);
            } else if (m->phase == "HANDBACK" && m->flying) {
                // bumpless: a gentle descent from the pilot's height, should override come back on
                thr = g_->level_throttle(m->z_up, -descent_mps_, m->z_up, m->vz_up, m->dt);
            }
        } catch (const std::exception& ex) {
            error_ = ex.what();
            events_.at(now, "FAIL", std::string("guidance: ") + ex.what());
        }
        if (m->dry_run) thr = std::min(thr, cfg_.idle_throttle);          // props off: never above idle
        thr_ = thr;
        const double thr_send = (m->killed || !m->streaming) ? 0.0 : thr;

        aigp_msgs::msg::StickCommand sc;
        sc.header = header(now);
        sc.roll = sticks[0];
        sc.pitch = sticks[1];
        sc.yaw = sticks[2];
        sc.throttle = thr_send;
        sticks_pub_->publish(sc);

        aigp_msgs::msg::Cmd c;
        c.header = header(now);
        c.phase = m->phase;
        c.stick_r = sticks[0];
        c.stick_p = sticks[1];
        c.stick_y = sticks[2];
        c.throttle = thr_send;
        c.streaming = 1;
        c.override = m->override;
        c.z_ref_up = m->z_ref_up;
        c.z_up = m->z_up;
        c.vz_up = m->vz_up;
        c.px = pv[0];
        c.py = pv[1];
        c.pz = pv[2];
        c.sig_p = est_ ? est_->sigma_p : 0.0;
        c.tilt_deg = m->tilt_deg;
        c.armed = m->armed;
        c.u_hover = m->u_hover;
        c.v_bat = m->v_bat;
        cmd_pub_->publish(c);
        log_pub_->publish(log_record("cmd", {aigplog::Value(c.phase), aigplog::Value(c.stick_r), aigplog::Value(c.stick_p), aigplog::Value(c.stick_y),
                                             aigplog::Value(c.throttle), aigplog::Value(int64_t{1}), aigplog::Value(static_cast<int64_t>(c.override)),
                                             aigplog::Value(c.z_ref_up), aigplog::Value(c.z_up), aigplog::Value(c.vz_up), aigplog::Value(c.px),
                                             aigplog::Value(c.py), aigplog::Value(c.pz), aigplog::Value(c.sig_p), aigplog::Value(c.tilt_deg),
                                             aigplog::Value(static_cast<int64_t>(c.armed)), aigplog::Value(c.u_hover), aigplog::Value(c.v_bat)},
                                     now));

        aigp_msgs::msg::GuidanceStatus s;
        s.header = header(now);
        s.loop_n = m->loop_n;
        s.controlled = m->controlled && !m->killed;
        s.thr = thr_;
        s.has_hover = static_cast<bool>(g_->hover);
        s.has_tracker = static_cast<bool>(g_->tracker) || static_cast<bool>(g_->se3);
        if (g_->course_state) {
            const ctl::TrackerOut& o = *g_->course_state;
            s.has_course = true;
            s.course_done = o.done;
            s.course_s = o.s;
            s.course_cross_track = o.cross_track;
            s.course_ref_z_up = -o.x_d[2];
            s.course_crossing = std::to_string(o.has_rec ? o.rec.crossing : -1);
            s.course_confidence = o.has_rec ? o.rec.confidence : "none";
            s.course_att_err_deg = o.att_err_rad * 180.0 / M_PI;
            s.course_inverted = o.inverted;
        }
        if (g_->hold) {
            s.holding = true;
            s.hold_t0 = g_->hold->t0;
            s.hold_s = g_->hold->s;
            s.hold_fix_t = g_->hold->fix_t;
        }
        s.step_valid = step_valid_ && (m->phase == "CIRCLE" || m->phase == "SYSID");
        s.step_done = step_done;
        s.step_duration = step_duration;
        s.sysid_segment = static_cast<int32_t>(sys.segment);
        s.sysid_n_segments = static_cast<int32_t>(sys.n_segments);
        s.sysid_out = sys.out;
        s.sysid_p_ref = {sys.p_ref[0], sys.p_ref[1]};
        s.refused = refused_;
        s.error = error_;
        status_pub_->publish(s);
    }

    SessionClock clock_;
    EventPub events_;
    YAML::Node b_;
    ctl::GuidanceCfg cfg_;
    ctl::FlightLawCfg law_;
    std::unique_ptr<ctl::Guidance> g_;
    double descent_mps_ = 0.0, u_hover_ = 0.0, thr_ = 0.0, est_stale_s_ = 2.0, level_after_s_ = 0.0;
    std::unique_ptr<RateLevel> level_;
    bool est_old_ = false;
    bool step_valid_ = false;
    bool hover_wait_ = false;                  // BEGIN_FLIGHT in RATE before this node's /fc/link had the rate curves: on_link builds the law
    std::string refused_, error_;
    std::optional<aigp_msgs::msg::EstimatorState> est_;
    std::optional<aigp_msgs::msg::FcAttitude> att_;
    std::optional<aigp_msgs::msg::FcAltitude> alt_;
    std::optional<aigp_msgs::msg::FcLink> link_;

    rclcpp::Publisher<aigp_msgs::msg::StickCommand>::SharedPtr sticks_pub_;
    rclcpp::Publisher<aigp_msgs::msg::GuidanceStatus>::SharedPtr status_pub_;
    rclcpp::Publisher<aigp_msgs::msg::Cmd>::SharedPtr cmd_pub_;
    rclcpp::Publisher<aigp_msgs::msg::LogRecord>::SharedPtr log_pub_;
    rclcpp::Subscription<aigp_msgs::msg::EstimatorState>::SharedPtr est_sub_;
    rclcpp::Subscription<aigp_msgs::msg::FcAttitude>::SharedPtr att_sub_;
    rclcpp::Subscription<aigp_msgs::msg::FcAltitude>::SharedPtr alt_sub_;
    rclcpp::Subscription<aigp_msgs::msg::FcLink>::SharedPtr link_sub_;
    rclcpp::Subscription<aigp_msgs::msg::MapGateResult>::SharedPtr fix_sub_;
    rclcpp::Subscription<aigp_msgs::msg::GuidanceCommand>::SharedPtr gcmd_sub_;
    rclcpp::Subscription<aigp_msgs::msg::SequencerStatus>::SharedPtr seq_sub_;
};

int main(int argc, char** argv) {
    aigp::init(argc, argv);
    rclcpp::spin(std::make_shared<GuidanceNode>());
    rclcpp::shutdown();
    return 0;
}
