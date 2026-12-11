// sequencer_node -- the sequencer as a node (module 6 of the design). It runs seq::SequencerCore
// (native/sequencer: PREFLIGHT's verdict, the phase machine, the watchdogs, the references) on a
// thread of its own, exactly as the Python process runs it under --native-seq; what differs is
// the Host. There the host is start_sequence itself; here it answers the same questions from the
// other nodes' topics and sends their orders as one-shot commands:
//
//   in    /fc/status, /fc/attitude, /fc/altitude, /fc/rc, /fc/battery, /fc/link   the FC link's records
//         /est/state, /est/fusion        the pose; the fusion on the pad and in flight
//         /guidance/status               the law's throttle, the course, the hold, the steps
//         /log/status                    PREFLIGHT's `logging` check
//         /camera/frames                 PREFLIGHT's `camera` check (the image source's frames)
//         /seq/key, /seq/stop            the operator: a key (k kill, l land), stop the session
//                                        (an engaged flight lands first)
//         /seq/end                       the session ends NOW, as the process's end does: the
//                                        stream to zero, the open run closed (a replay's inputs
//                                        have run out)
//   out   /seq/status                    every control tick: guidance flies on it, the estimator
//                                        fuses on it, the FC link's stall guard watches it
//         /seq/phase, /seq/events        phase changes; every event's text is the core's
//         /seq/guidance_cmd, /seq/est_cmd, /seq/run   the entries and the run's open and close
//         /cmd/sticks                    only the kill's zero frame (guidance owns the stream)
//   srv   estimator/rest_window, estimator/seed   PREFLIGHT's rest window and seed (clients)
//
// One tick of latency is the price of the seams: the law's throttle the core reads is the last
// tick's (guidance answers /seq/status), as is the fusion's state. The events, the phases and the
// watchdogs are the core's own, unchanged.
#include <atomic>
#include <mutex>

#include <std_msgs/msg/empty.hpp>
#include <std_msgs/msg/float64.hpp>
#include <std_msgs/msg/string.hpp>

#include "aigp_msgs/msg/camera_frame.hpp"
#include "aigp_msgs/msg/estimator_command.hpp"
#include "aigp_msgs/msg/estimator_state.hpp"
#include "aigp_msgs/msg/fc_altitude.hpp"
#include "aigp_msgs/msg/fc_attitude.hpp"
#include "aigp_msgs/msg/fc_battery.hpp"
#include "aigp_msgs/msg/fc_link.hpp"
#include "aigp_msgs/msg/fc_rc.hpp"
#include "aigp_msgs/msg/fc_status.hpp"
#include "aigp_msgs/msg/fusion_status.hpp"
#include "aigp_msgs/msg/guidance_command.hpp"
#include "aigp_msgs/msg/guidance_status.hpp"
#include "aigp_msgs/msg/logger_status.hpp"
#include "aigp_msgs/msg/phase_event.hpp"
#include "aigp_msgs/msg/run_command.hpp"
#include "aigp_msgs/msg/sequencer_status.hpp"
#include "aigp_msgs/msg/stick_command.hpp"
#include "aigp_msgs/srv/rest_window.hpp"
#include "aigp_msgs/srv/seed.hpp"
#include "aigp_nodes/common.hpp"
#include "control/control_core.hpp"
#include "pyfmt.hpp"
#include "sequencer/sequencer_core.hpp"

using namespace aigp;
namespace msg = aigp_msgs::msg;

namespace {

const int SENSOR_BARO = 2;
const int FN_ROLL = 0, FN_PITCH = 1, FN_YAW = 2, FN_THROTTLE = 3;
const int FN_TO_RAW[4] = {0, 1, 3, 2};          // receiver order AETR

double num(const YAML::Node& n, double dflt = 0.0) { return (n && !n.IsNull()) ? n.as<double>() : dflt; }

seq::Config config_from(const YAML::Node& d) {
    seq::Config c;
#define B(name) c.name = d[#name].as<bool>()
#define D(name) c.name = num(d[#name])
#define L(name) c.name = static_cast<long>(num(d[#name]))
#define S(name) c.name = d[#name].as<std::string>()
    B(dry_run); B(bench); B(no_override_check); B(no_start_pose_check); B(fake);
    S(law); S(fc_mode); S(gate_source); S(course_lost); S(circle_mode);
    B(gate_map_init_gate); B(sysid_arm);
    D(watch); D(loop_hz); D(preflight_every_s);
    S(mask_check); S(camera); S(native); S(native_cuda);
    L(pid_profile); L(cells_pinned);
    D(min_free_gb); D(min_imu_hz);
    B(hover_throttle_is_guess); B(pad_camera_height_check); B(pad_camera_height_ok);
    D(fence_margin_m); D(fence_back_m); D(fence_up_margin_m);
    D(idle_throttle); D(liftoff_throttle); D(hover_throttle); D(ramp_s); D(settle_rate);
    D(hover_v_ref); D(hover_v_tau_s); D(hover_v_exp);
    D(moved_dps); D(moved_mps2); D(level_tol_deg); D(engage_hold_s); D(pad_tol_m); D(gate_acquire_s);
    L(pad_pitch_frames); L(gate_latch_k);
    D(liftoff_m); D(liftoff_mps); D(hover_alt); D(climb_mps); D(descent_mps);
    D(takeoff_timeout_s); D(touchdown_m); D(hover_s); D(hover_timeout_s); D(land_timeout_s);
    c.hover_alt_steps = vecd(d["hover_alt_steps"]);
    D(hover_step_s); D(stop_delay_s);
    D(gate_hold_m); D(gate_hold_s); D(gate_transit_m); D(gate_transit_mps); D(gate_turn_deg);
    D(gate_rehover_s); D(gate_settle_timeout_s); D(gate_timeout_s);
    D(circle_radius); D(circle_timeout_x);
    D(course_lost_after_s); D(course_lost_max_s); D(course_lost_land_s); D(course_timeout_s);
    L(course_lost_resume_k);
    D(max_tilt_deg); D(max_tilt_persist_s); D(stall_s); D(max_flight_s); D(min_cell_v);
    if (d["course_allow_inverted"]) c.course_allow_inverted = d["course_allow_inverted"].as<bool>();
    if (d["course_max_att_err_deg"]) c.course_max_att_err_deg = d["course_max_att_err_deg"].as<double>();
    if (d["course_att_err_persist_s"]) c.course_att_err_persist_s = d["course_att_err_persist_s"].as<double>();
    if (d["course_max_inv_s"]) c.course_max_inv_s = d["course_max_inv_s"].as<double>();
    D(fence_up); D(fence_xy); D(ceiling_margin_m); D(sigma_p_max); D(course_corridor_m);
    D(v_cap); D(v_cap_factor); D(course_cruise); D(v_cap_s);
#undef B
#undef D
#undef L
#undef S
    if (d["fence_box"] && !d["fence_box"].IsNull()) {
        const std::vector<double> v = vecd(d["fence_box"]);
        if (v.size() != 5) throw std::runtime_error("fence_box: five numbers (n0, n1, e0, e1, up)");
        c.fence_box = std::array<double, 5>{v[0], v[1], v[2], v[3], v[4]};
    }
    for (const auto& kv : d["text"]) c.text[kv.first.as<std::string>()] = kv.second.as<std::string>();
    return c;
}

// start_sequence.BaroFilter: the alpha-beta filter on the FC's barometer
struct BaroFilter {
    double alpha = 0.0, beta = 0.0, z = 0.0, vz = 0.0;
    std::optional<double> t;
    void reset(double z0, std::optional<double> t0 = std::nullopt) {
        z = z0;
        vz = 0.0;
        t = t0;
    }
    std::pair<double, double> update(double z_meas, double tm) {
        if (!t) {
            reset(z_meas, tm);
            return {z, vz};
        }
        double dt = tm - *t;
        if (dt <= 0) return {z, vz};
        dt = std::min(dt, 0.5);
        const double pred = z + vz * dt, r = z_meas - pred;
        z = pred + alpha * r;
        vz = vz + beta * r / dt;
        t = tm;
        return {z, vz};
    }
};

struct SessionEnd {};            // /seq/end: thrown out of the core's loop, caught by the session

std::string json_opt(const std::optional<std::string>& s) { return s ? pyfmt::json_str(*s) : std::string("null"); }

}  // namespace

class SequencerNode : public rclcpp::Node, public seq::Host {
   public:
    SequencerNode() : Node("sequencer"), clock_(*this), events_(*this, clock_) {
        b_ = load_bundle(*this);
        const YAML::Node s = b_["seq"];
        core_ = std::make_unique<seq::SequencerCore>(config_from(s), this);
        baro_.alpha = num(s["baro_alpha"]);
        baro_.beta = num(s["baro_beta"]);
        alt_source_eskf_ = s["alt_source"].as<std::string>() == "eskf";
        has_hover_ = b_["guidance"]["has_hover"].as<bool>();
        gate_map_ = b_["est"]["gate_map"].as<bool>() && b_["est"]["gate_source"].as<std::string>() != "none";
        const YAML::Node h = b_["est"]["host"];
        init_gate_ = h["init_gate"].as<std::string>();
        pitch_pad_ = h["camera_pitch_pad"].as<bool>() && !init_gate_.empty();
        service_ = s["service"].as<bool>();
        max_flights_ = s["max_flights"].as<long>();
        max_session_s_ = num(s["max_session_s"]);
        t_session_ = clock_.now();
        // the wall seconds of one second on the graph's clock (gazebo.launch.py: 1 / sim.real_time_factor when the graph is
        // paced): the service waits below are wall timeouts around a span of the graph's time
        wall_per_s_ = declare_parameter<double>("wall_per_sim_s", 1.0);
        exit_when_done_ = declare_parameter<bool>("exit_when_done", true);

        status_pub_ = create_publisher<msg::SequencerStatus>("/seq/status", qos_command());
        phase_pub_ = create_publisher<msg::PhaseEvent>("/seq/phase", qos_events());
        gcmd_pub_ = create_publisher<msg::GuidanceCommand>("/seq/guidance_cmd", qos_command());
        ecmd_pub_ = create_publisher<msg::EstimatorCommand>("/seq/est_cmd", qos_command());
        run_pub_ = create_publisher<msg::RunCommand>("/seq/run", qos_command());
        sticks_pub_ = create_publisher<msg::StickCommand>("/cmd/sticks", qos_latest());
        log_pub_ = create_publisher<msg::LogRecord>("/log/records", qos_log());

#define LATEST(T, topic, qos, field) \
    subs_.push_back(create_subscription<msg::T>(topic, qos, [this](msg::T::SharedPtr m) { \
        std::lock_guard<std::mutex> lk(mu_); \
        field = *m; \
    }))
        LATEST(FcStatus, "/fc/status", qos_latest(), fc_status_);
        LATEST(FcAttitude, "/fc/attitude", qos_sensor(), fc_att_);
        LATEST(FcAltitude, "/fc/altitude", qos_latest(), fc_alt_);
        LATEST(FcRc, "/fc/rc", qos_latest(), fc_rc_);
        LATEST(FcBattery, "/fc/battery", qos_latest(), fc_bat_);
        LATEST(FcLink, "/fc/link", qos_latest(), fc_link_);
        LATEST(EstimatorState, "/est/state", qos_latest(), est_);
        LATEST(FusionStatus, "/est/fusion", qos_command(), fusion_);
        LATEST(GuidanceStatus, "/guidance/status", qos_command(), guidance_);
        LATEST(LoggerStatus, "/log/status", qos_latest(), logger_);
#undef LATEST
        // the detector node's one-shot, latched answer: does it run on the GPU (gate_detector_node.cpp publish_cuda_status)
        subs_.push_back(create_subscription<std_msgs::msg::String>("/vision/cuda_status", qos_status_latched(), [this](std_msgs::msg::String::SharedPtr m) {
            std::lock_guard<std::mutex> lk(mu_);
            cuda_status_ = m->data;
        }));
        // gsc_node's, latched once its engine is loaded and its graphs are captured; asked for only when it is a process of its own
        gsc_process_ = s["gsc_process"] && s["gsc_process"].as<bool>();
        if (gsc_process_)
            subs_.push_back(create_subscription<std_msgs::msg::String>("/vision/gsc_status", qos_status_latched(), [this](std_msgs::msg::String::SharedPtr m) {
                std::lock_guard<std::mutex> lk(mu_);
                gsc_status_ = m->data;
            }));
        subs_.push_back(create_subscription<msg::CameraFrame>("/camera/frames", qos_log(), [this](msg::CameraFrame::SharedPtr m) {
            ++camera_frames_;
            camera_t_ = time_of(m->header.stamp);
        }));
        camera_fps_ = b_["vision"] ? num(b_["vision"]["camera"]["fps"]) : 0.0;
        subs_.push_back(create_subscription<std_msgs::msg::String>("/seq/key", qos_command(), [this](std_msgs::msg::String::SharedPtr m) {
            std::lock_guard<std::mutex> lk(mu_);
            key_ = m->data;
        }));
        subs_.push_back(create_subscription<std_msgs::msg::Empty>("/seq/stop", qos_command(),
                                                                  [this](std_msgs::msg::Empty::SharedPtr) { stop_ = true; }));
        subs_.push_back(create_subscription<std_msgs::msg::Empty>("/seq/end", qos_command(),
                                                                  [this](std_msgs::msg::Empty::SharedPtr) { end_ = true; }));
        // the regression cases' stall fault: the control loop blocks (test_hooks:=true only)
        if (declare_parameter<bool>("test_hooks", false))
            subs_.push_back(create_subscription<std_msgs::msg::Float64>("/seq/test/stall", qos_command(), [this](std_msgs::msg::Float64::SharedPtr m) {
                stall_s_ = m->data;
            }));
        rest_cli_ = create_client<aigp_msgs::srv::RestWindow>("estimator/rest_window");
        seed_cli_ = create_client<aigp_msgs::srv::Seed>("estimator/seed");
        thread_ = std::thread([this] { session(); });
    }

    ~SequencerNode() override {
        stop_ = true;
        if (thread_.joinable()) thread_.join();
    }

   private:
    template <typename T>
    std::optional<T> get(const std::optional<T>& field) {
        std::lock_guard<std::mutex> lk(mu_);
        return field;
    }

    bool has_subscriber(const char* topic, const char* node_name) {
        for (const auto& info : get_subscriptions_info_by_topic(topic))
            if (info.node_name() == node_name) return true;
        return false;
    }

    // StartSequence.main's loop: flights until the session ends
    void session() {
        // The other nodes first. Every stream has reported once (the battery is the slowest), and
        // every node this one commands is LISTENING: an order is sent once, and one sent before its
        // subscriber is matched is lost (the flight's first, BEGIN_FLIGHT, was: 2026-10-02).
        // Match by exact node name (not raw subscription count) so rosbag2 / logger_node cannot
        // satisfy the guidance/estimator readiness gate early.
        const double t0 = clock_.now();
        for (;;) {
            if (!rclcpp::ok() || stop_) return;
            std::string missing;
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (!fc_status_ || !fc_link_ || !fc_att_ || !fc_bat_ || !fc_rc_) missing = "the FC link is not publishing";
                else if (!est_) missing = "the estimator is not publishing";
                else if (!logger_) missing = "the logger is not publishing";
            }
            if (missing.empty() && !has_subscriber("/seq/guidance_cmd", "guidance")) missing = "guidance is not listening (/seq/guidance_cmd)";
            if (missing.empty() && !has_subscriber("/seq/est_cmd", "estimator")) missing = "the estimator is not listening (/seq/est_cmd)";
            if (missing.empty() && !has_subscriber("/seq/run", "logger")) missing = "the logger is not listening (/seq/run)";
            if (missing.empty() && (!has_subscriber("/seq/status", "guidance") || !has_subscriber("/seq/status", "estimator")))
                missing = "guidance and the estimator are not both on /seq/status";
            if (missing.empty()) break;
            if (clock_.now() - t0 > 30.0) {
                events_("FAIL", "session: after 30 s " + missing + ": not starting");
                RCLCPP_ERROR(get_logger(), "session: %s", missing.c_str());
                if (exit_when_done_ && rclcpp::ok()) rclcpp::shutdown();
                return;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        events_("session", "sequencer node: law " + core_->cfg.law + ", gate source " + core_->cfg.gate_source +
                               (core_->cfg.dry_run ? ", DRY RUN" : ""));
        long flights = 0;
        bool killed = false;
        try {
            while (!stop_requested()) {
                const bool more = core_->flight();
                ++flights;
                killed = killed || core_->killed;
                if (!more || !service_) break;
                if (max_flights_ && flights >= max_flights_) break;
            }
        } catch (const SessionEnd&) {
            ++flights;
            // StartSequence.close_session: the stream to zero, then the run
            msg::StickCommand zero;
            zero.header = header(clock_.now());
            sticks_pub_->publish(zero);
        } catch (const std::exception& ex) {
            core_->kill(std::string("sequencer: ") + ex.what());
            RCLCPP_ERROR(get_logger(), "sequencer: %s", ex.what());
        }
        if (run_open_) {
            // StartSequence.close_session: the session ended with the run open
            if (!core_->end_reason || core_->end_reason->empty()) core_->end_reason = "session ended with the run open";
            close_run();
        }
        events_("session", "session over after " + std::to_string(flights) + " flight(s)" + (killed ? ", KILLED" : ""));
        if (exit_when_done_ && rclcpp::ok()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(500));       // the last events to the logger
            rclcpp::shutdown();
        }
    }

    void gcmd(uint8_t kind, double now, double thr = 0.0, double z_up = 0.0, double lost = 0.0, long n_fixes = 0) {
        msg::GuidanceCommand m;
        m.header = header(now);
        m.kind = kind;
        m.now = now;
        m.thr = thr;
        m.z_up = z_up;
        m.lost = lost;
        m.n_fixes = static_cast<int32_t>(n_fixes);
        gcmd_pub_->publish(m);
    }
    void ecmd(uint8_t kind, double now) {
        msg::EstimatorCommand m;
        m.header = header(now);
        m.kind = kind;
        m.now = now;
        ecmd_pub_->publish(m);
    }

    // ---- the session ------------------------------------------------------------------------
    double mono() override { return clock_.now(); }
    void event(const std::string& kind, const std::string& detail) override { events_(kind, detail); }
    void publish(const std::string& topic, const std::vector<std::string>&, std::vector<aigplog::Value> v, double t) override {
        if (topic != "cmd") {
            log_pub_->publish(log_record(topic, v, t));
            return;
        }
        // the tick's record is the tick's status: guidance flies on it and writes `cmd` with its sticks
        const seq::SequencerCore& c = *core_;
        msg::SequencerStatus m;
        m.header = header(t);
        m.loop_n = c.loop_n;
        m.dt = dt_;
        m.phase = c.phase;
        m.t_phase = c.t_phase;
        m.engaged = c.engaged;
        m.killed = c.killed;
        m.handback = c.handback;
        m.flying = c.t_flying.has_value();
        m.dry_run = c.cfg.dry_run;
        m.override = static_cast<int8_t>(std::get<int64_t>(v[6]));
        m.armed = static_cast<int8_t>(std::get<int64_t>(v[15]));
        m.verdict_ready = c.last_ready.value_or(false);
        m.controlled = controlled_;
        m.streaming = seq::in_set(c.phase, seq::STREAMING);
        m.airborne = seq::in_set(c.phase, seq::AIRBORNE);
        m.on_pad = on_pad_;
        m.thr = c.thr;
        m.z_ref_up = c.z_ref_up;
        m.vz_ref = c.vz_ref();
        m.z_up = std::get<double>(v[8]);
        m.vz_up = std::get<double>(v[9]);
        m.u_hover = c.u_hover;
        m.v_bat = std::get<double>(v[17]);
        m.roll_deg = roll_deg_;
        m.pitch_deg = pitch_deg_;
        m.tilt_deg = std::get<double>(v[14]);
        m.has_alt0 = c.alt0.has_value();
        m.alt0 = c.alt0.value_or(0.0);
        status_pub_->publish(m);
    }
    bool stop_requested() override {
        // --max-session-s: the session ends by itself (an engaged flight lands first)
        if (max_session_s_ > 0 && clock_.now() - t_session_ > max_session_s_) stop_ = true;
        return stop_ || !rclcpp::ok();
    }
    std::optional<std::string> key() override {
        std::lock_guard<std::mutex> lk(mu_);
        std::optional<std::string> k = key_;
        key_.reset();
        return k;
    }
    void phase_changed(const std::string& phase) override {
        msg::PhaseEvent m;
        m.header = header(clock_.now());
        m.phase = phase;
        m.previous = prev_phase_;
        prev_phase_ = phase;
        phase_pub_->publish(m);
    }
    void open_run(const std::string& name) override {
        msg::RunCommand m;
        const double now = clock_.now();
        m.header = header(now);
        m.kind = msg::RunCommand::OPEN;
        m.name = name;
        m.t_from = core_->t_armed.value_or(now) - num(b_["seq"]["preroll_s"]);
        run_pub_->publish(m);
        run_open_ = true;
        for (const seq::Verdict& v : core_->verdict)
            events_("verdict_at_arm", std::string(v.ok ? "PASS" : (v.hard ? "FAIL" : "WARN")) + " " + v.name + ": " + v.detail);
    }
    void close_run() override {
        const seq::SequencerCore& c = *core_;
        const double now = clock_.now();
        run_open_ = false;
        events_("logging_stopped", c.end_reason.value_or(""));
        std::string verdict = "[";
        for (size_t i = 0; i < c.verdict.size(); ++i) {
            const seq::Verdict& v = c.verdict[i];
            verdict += std::string(i ? ", " : "") + "[" + pyfmt::json_str(v.name) + ", " + (v.hard ? "true" : "false") + ", " +
                       (v.ok ? "true" : "false") + ", " + pyfmt::json_str(v.detail) + "]";
        }
        verdict += "]";
        std::string boxes = "[", pitch = "null", link = "null";
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (fc_link_) {
                for (size_t i = 0; i < fc_link_->boxes.size(); ++i) boxes += std::string(i ? ", " : "") + pyfmt::json_str(fc_link_->boxes[i]);
                link = "{\"ticks\": " + std::to_string(fc_link_->ticks) + ", \"timeouts\": " + std::to_string(fc_link_->timeouts) + "}";
            }
            if (fusion_ && !fusion_->pad_pitch_json.empty()) pitch = fusion_->pad_pitch_json;
        }
        boxes += "]";
        std::string armed_s = "null";
        if (c.t_armed) armed_s = pyfmt::repr(c.t_disarmed.value_or(now) - *c.t_armed);
        msg::RunCommand m;
        m.header = header(now);
        m.kind = msg::RunCommand::CLOSE;
        m.meta_json = "\"verdict\": " + verdict + ", \"engaged\": " + (c.engaged ? "true" : "false") + ", \"handback\": " +
                      (c.handback ? "true" : "false") + ", \"killed\": " + (c.killed ? "true" : "false") + ", \"land_reason\": " +
                      json_opt(c.land_reason) + ", \"end_reason\": " + json_opt(c.end_reason) + ", \"armed_s\": " + armed_s +
                      ", \"boxes\": " + boxes + ", \"have_baro\": " + (c.have_baro ? "true" : "false") + ", \"camera_pitch\": " + pitch +
                      ", \"poller\": " + link;
        run_pub_->publish(m);
        // the next flight's PREFLIGHT starts on a closed log
        const double t_end = now + 3.0;
        while (clock_.now() < t_end && rclcpp::ok()) {
            std::optional<msg::LoggerStatus> ls = get(logger_);
            if (ls && !ls->open && time_of(ls->header.stamp) > now) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
    }
    void camera_poll_bus() override {}
    void sleep(double seconds) override {
        if (end_) throw SessionEnd{};
        clock_.sleep(seconds);
    }
    void begin_flight() override {
        {
            std::lock_guard<std::mutex> lk(mu_);       // --service: the last flight's reports are not this one's
            fusion_.reset();
            guidance_.reset();
        }
        core_->reset_flight();
        baro_.reset(0.0);
        has_tracker_ = est_armed_sent_ = false;
        map_sent_.reset();
        fresh_estimator_ = true;
        handled_error_n_ = handled_land_n_ = applied_n_ = -1;
        silent_handled_ = est_silent_handled_ = false;
        controlled_ = on_pad_ = pitch_file_ = gsc_gone_ = false;
        hold_sent_ = 0;
        gcmd(msg::GuidanceCommand::BEGIN_FLIGHT, clock_.now());
    }
    void control_begin() override {}
    void control_end() override {}
    // the loop's tick begins: the law's throttle of the last tick, and what guidance reported
    void beat(double now) override {
        if (end_) throw SessionEnd{};
        const double stall = stall_s_.exchange(0.0);
        if (stall > 0) clock_.sleep(stall);        // the test hook: the loop blocks, the guard takes over
        dt_ = std::max(1e-3, std::min(now - t_beat_, 0.1));
        t_beat_ = now;
        std::optional<msg::GuidanceStatus> g = get(guidance_);
        seq::SequencerCore& c = *core_;
        if (g && g->loop_n > applied_n_ && g->loop_n < c.loop_n) {
            applied_n_ = g->loop_n;
            thr_law_ = g->thr;
            if (g->controlled && controlled_) c.thr = g->thr;
        }
        // A law should be flying and guidance has stopped answering: nobody computes the sticks. The
        // transmitter's stall guard takes the frame (level, descending); the flight ends here.
        const long lag = c.loop_n - 1 - (g ? g->loop_n : -1);
        const long silent_ticks = std::max(5L, static_cast<long>(4.0 * c.cfg.stall_s * c.cfg.loop_hz));
        if (controlled_ && !silent_handled_ && lag > silent_ticks) {
            silent_handled_ = true;
            events_.at(now, "FAIL", "guidance has not answered for " + std::to_string(lag) + " ticks: the transmitter's stall guard is flying (level, descending)");
            c.request_land("guidance silent");
        }
        // Estimator died or stalled while engaged: /est/fusion echoes every /seq/status loop_n.
        // In RAMP cut to SETTLE on the pad; once airborne request_land instead of flying a frozen pose.
        std::optional<msg::FusionStatus> fs = get(fusion_);
        const long est_lag = c.loop_n - 1 - (fs && fs->loop_n < c.loop_n ? fs->loop_n : -1);
        if (seq::in_set(c.phase, seq::ENGAGED) && c.phase != "LAND" && c.phase != "SETTLE" &&
            !est_silent_handled_ && est_lag > silent_ticks) {
            est_silent_handled_ = true;
            events_.at(now, "FAIL",
                       "estimator has not answered for " + std::to_string(est_lag) + " ticks in " + c.phase);
            if (seq::in_set(c.phase, seq::AIRBORNE)) {
                c.request_land("estimator silent");
            } else {
                c.cut("estimator silent");
            }
        }
        if (g && g->loop_n > handled_error_n_ && (!g->error.empty() || !g->refused.empty())) {
            if (seq::in_set(c.phase, seq::ENGAGED) && c.phase != "LAND" && c.phase != "SETTLE") {
                handled_error_n_ = std::numeric_limits<long>::max();
                has_tracker_ = false;
                c.request_land(!g->error.empty() ? "guidance: " + g->error : "guidance refused: " + g->refused);
            } else {
                // Pre-arm / post-flight guidance refusal: advance past this loop_n without
                // permanently disabling in-flight error landing for the rest of the flight.
                handled_error_n_ = g->loop_n;
            }
        }
        controlled_ = false;
        if (gsc_process_ && c.t_armed && !gsc_gone_ && now - t_gsc_ > 1.0) {
            t_gsc_ = now;
            if (gsc_ended()) {
                gsc_gone_ = true;
                events_.at(now, "ERROR", "gsc_node has ended: no more GSC rows; the flight goes on with the primary detector");
            }
        }
    }
    // ROS drops a publisher 0.1 s after a clean exit and 20 s after a crash (measured 2026-12-08, Fast DDS)
    bool gsc_ended() { return count_publishers("/vision/gsc_status") == 0; }

    // ---- PREFLIGHT -----------------------------------------------------------------------------
    std::optional<seq::StatusRec> status() override {
        std::optional<msg::FcStatus> s = get(fc_status_);
        if (!s) return std::nullopt;
        seq::StatusRec r;
        r.armed = s->armed;
        r.baro = (s->sensor_flags & SENSOR_BARO) != 0;
        r.pid_profile = s->pid_profile;
        r.arming_disable_reasons = s->arming_disable_reasons;
        return r;
    }
    seq::LinkStats link_stats() override {
        std::lock_guard<std::mutex> lk(mu_);
        seq::LinkStats r;
        r.error_text = "None";
        if (fc_link_) {
            r.has_error = !fc_link_->error.empty();
            const size_t k = fc_link_->error.find(": ");
            if (r.has_error) r.error_text = k == std::string::npos ? fc_link_->error : fc_link_->error.substr(k + 2);
            if (!r.has_error && !fc_link_->open) r.has_error = true, r.error_text = "no RC stream (fc_link starts it once the FC is disarmed)";
            r.ticks = fc_link_->ticks;
            r.timeouts = fc_link_->timeouts;
        }
        if (fc_status_) r.status_age = clock_.now() - time_of(fc_status_->header.stamp);
        return r;
    }
    bool angle_with_override() override { return b_["seq"]["angle_with_override"].as<bool>(); }
    long n_boxes() override {
        std::optional<msg::FcLink> l = get(fc_link_);
        return l ? static_cast<long>(l->boxes.size()) : 0;
    }
    std::optional<std::pair<bool, std::string>> rate_curves() override {
        std::optional<msg::FcLink> l = get(fc_link_);
        std::array<ctl::RateCurve, 3> c;
        const std::string why = ctl::decode_rc_tuning(l ? l->rc_tuning : std::vector<uint8_t>{}, c);
        if (!why.empty()) return std::make_pair(false, why);
        std::string s = "BETAFLIGHT, full stick";
        for (const ctl::RateCurve& x : c) s += " " + pyfmt::fixed(x.max_rate_dps(), 0);
        return std::make_pair(true, s + " deg/s (roll pitch yaw)");
    }
    // the sticks go out as AETR1234; another map would hand, say, the throttle's value to the yaw
    std::optional<std::pair<bool, std::string>> receiver_map() override {
        std::optional<msg::FcLink> l = get(fc_link_);
        if (!l || l->rx_map.empty()) return std::make_pair(false, std::string("no MSP_RX_MAP reply"));
        if (l->rx_map == std::vector<uint8_t>{0, 1, 3, 2, 4, 5, 6, 7}) return std::make_pair(true, std::string("AETR1234"));
        std::string s;
        for (uint8_t v : l->rx_map) s += " " + std::to_string(v);
        return std::make_pair(false, "not AETR1234 (0 1 3 2 4 5 6 7) but" + s + ": CLI `map AETR1234` then `save`");
    }
    std::optional<std::pair<bool, std::string>> override_cfg() override {
        const YAML::Node n = b_["seq"]["override_cfg"];
        if (!n || n.IsNull()) return std::nullopt;
        return std::make_pair(n[0].as<bool>(), n[1].as<std::string>());
    }
    msg::LoggerStatus logger_or_throw() {
        std::optional<msg::LoggerStatus> l = get(logger_);
        if (!l || clock_.now() - time_of(l->header.stamp) > 2.0) throw seq::HostError("RuntimeError", "the logger node is not publishing /log/status");
        return *l;
    }
    std::optional<double> last_pub_age() override {
        const msg::LoggerStatus l = logger_or_throw();
        if (l.last_record_age_s < 0) return std::nullopt;
        return l.last_record_age_s;
    }
    double disk_free_gb() override { return logger_or_throw().free_gb; }
    std::string log_base_dir() override { return logger_or_throw().base_dir; }
    // the camera is the image source node: running while its frames arrive
    bool camera_running() override { return camera_frames_ > 0 && clock_.now() - camera_t_.load() < 1.0; }
    long camera_frames() override { return camera_frames_; }
    double camera_fps() override { return camera_fps_; }
    void check_sleep(double seconds) override { clock_.sleep(seconds); }
    void new_estimator() override { fresh_estimator_ = true; }
    seq::RestStats rest_window(double seconds) override {
        if (!rest_cli_->wait_for_service(std::chrono::seconds(2))) throw seq::HostError("RuntimeError", "the estimator's rest_window service is not up");
        auto req = std::make_shared<aigp_msgs::srv::RestWindow::Request>();
        req->reset = fresh_estimator_;
        req->seconds = seconds;
        auto fut = rest_cli_->async_send_request(req);
        if (fut.wait_for(std::chrono::duration<double>((seconds + 5.0) * wall_per_s_)) != std::future_status::ready)
            throw seq::HostError("TimeoutError", "the estimator's rest window did not return");
        fresh_estimator_ = false;
        est_armed_sent_ = false;
        const auto res = fut.get();
        seq::RestStats r;
        r.n = res->n;
        r.a_norm = res->a_norm;
        r.a_std = res->a_std;
        r.w_mean = {res->w_mean[0], res->w_mean[1], res->w_mean[2]};
        return r;
    }
    double imu_hz() override {
        std::optional<msg::FcLink> l = get(fc_link_);
        return l ? l->imu_hz : 0.0;
    }
    seq::SeedResult seed() override {
        auto req = std::make_shared<aigp_msgs::srv::Seed::Request>();
        req->spawn_yaw_rad = num(b_["seq"]["spawn_yaw_deg"]) * 3.141592653589793 / 180.0;
        auto fut = seed_cli_->async_send_request(req);
        if (fut.wait_for(std::chrono::duration<double>(5.0 * wall_per_s_)) != std::future_status::ready)
            throw seq::HostError("TimeoutError", "the estimator's seed did not return");
        const auto res = fut.get();
        if (!res->ok) throw seq::HostError("RuntimeError", "the estimator has no rest window to seed from");
        seq::SeedResult r;
        r.resid = res->resid;
        if (res->has_g_seed) r.g_seed = res->g_seed;
        return r;
    }
    std::pair<bool, std::string> native_status() override { return {true, "the ROS 2 nodes: every module C++ (aigp_core)"}; }
    // --native-cuda require: what the running detector node (vision_node / ml_vision_node / ml_gsc_node) reports on /vision/cuda_status
    // ("ok: cuda: ..." or "fail: cuda: ..."); none yet (the node is not up, or this graph has no such detector) is a fail that names that
    std::pair<bool, std::string> cuda_status() override {
        std::optional<std::string> s = get(cuda_status_);
        if (!s) return {false, "no /vision/cuda_status from a detector node (not up yet, or this graph's detector does not report one) -- CPU-only is refused on this drone (--native-cuda require)"};
        const bool ok = s->rfind("ok: ", 0) == 0;
        const size_t i = s->find(": ");
        std::string detail = i == std::string::npos ? *s : s->substr(i + 2);
        if (!ok) detail += " -- CPU-only is refused on this drone (--native-cuda require): rebuild with CUDA / fix the device, or --native-cuda allow";
        return {ok, detail};
    }
    std::optional<std::pair<bool, std::string>> gsc_status() override {
        if (!gsc_process_) return std::nullopt;
        std::optional<std::string> s = get(gsc_status_);
        if (!s) return std::make_pair(false, std::string("no /vision/gsc_status from gsc_node: it is still loading its engine, or it did not start"));
        if (gsc_ended()) return std::make_pair(false, std::string("gsc_node reported ready and has ended since: launch again"));
        return std::make_pair(true, *s);
    }

    // ---- the FC link ---------------------------------------------------------------------------
    std::optional<bool> armed() override {
        std::optional<msg::FcStatus> s = get(fc_status_);
        if (!s) return std::nullopt;
        return s->armed;
    }
    std::optional<std::vector<std::string>> modes_active() override {
        std::lock_guard<std::mutex> lk(mu_);
        if (!fc_status_ || !fc_link_ || fc_link_->boxes.empty()) return std::nullopt;
        return fc_status_->modes_active;
    }
    std::optional<bool> override_on() override {
        std::optional<std::vector<std::string>> modes = modes_active();
        if (!modes) return std::nullopt;
        for (std::string m : *modes) {
            for (char& ch : m) ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
            if (m.find("OVERRIDE") != std::string::npos) return true;
        }
        return false;
    }
    std::optional<std::pair<double, double>> attitude() override {
        std::optional<msg::FcAttitude> a = get(fc_att_);
        roll_deg_ = pitch_deg_ = 0.0;
        if (!a) return std::nullopt;
        roll_deg_ = a->roll_deg;
        pitch_deg_ = a->pitch_deg;
        return std::make_pair(a->roll_deg, a->pitch_deg);
    }
    std::optional<double> att_age(double now) override {
        std::optional<msg::FcAttitude> a = get(fc_att_);
        if (!a) return std::nullopt;
        return now - time_of(a->header.stamp);
    }
    // the estimator publishes /est/state after every IMU sample, so its stamp is the last IMU's (less the lag)
    std::optional<double> imu_age(double now) override {
        std::optional<msg::EstimatorState> e = get(est_);
        if (!e) return std::nullopt;
        return now - time_of(e->header.stamp);
    }
    std::optional<seq::Battery> battery() override {
        std::optional<msg::FcBattery> bt = get(fc_bat_);
        if (!bt) return std::nullopt;
        return seq::Battery{time_of(bt->header.stamp), bt->voltage_v};
    }
    std::optional<msg::FcRc> fresh_rc() {
        std::optional<msg::FcRc> r = get(fc_rc_);
        if (!r || clock_.now() - time_of(r->header.stamp) > 0.5) return std::nullopt;
        return r;
    }
    std::optional<double> fc_throttle() override {
        std::optional<msg::FcRc> r = fresh_rc();
        if (!r || r->channels.size() <= static_cast<size_t>(FN_THROTTLE)) return std::nullopt;
        return (static_cast<double>(r->channels[FN_THROTTLE]) - 1000.0) / 1000.0;
    }
    std::optional<std::string> poller_error() override {
        std::optional<msg::FcLink> l = get(fc_link_);
        if (!l || l->error.empty()) return std::nullopt;
        // repr(poller.error): "OSError: text" as OSError('text')
        const size_t k = l->error.find(": ");
        if (k == std::string::npos) return l->error;
        return l->error.substr(0, k) + "(" + pyfmt::repr_str(l->error.substr(k + 2)) + ")";
    }
    std::pair<bool, std::string> rc_echo() override {
        std::optional<msg::FcRc> r = fresh_rc();
        std::optional<msg::FcLink> l = get(fc_link_);
        if (!r || !l || l->rc_sent.size() < 4) return {false, "no fresh MSP_RC readback"};
        const int mask = b_["seq"]["override_mask"].as<int>();
        static const char* const NAMES[4] = {"roll", "pitch", "yaw", "throttle"};
        std::string names, off;
        for (int fn : {FN_ROLL, FN_PITCH, FN_YAW, FN_THROTTLE}) {
            const int raw = FN_TO_RAW[fn];
            if (!(mask & (1 << raw))) continue;
            names += std::string(names.empty() ? "" : "+") + NAMES[fn];
            const int want = l->rc_sent[static_cast<size_t>(raw)];
            const bool have = static_cast<size_t>(fn) < r->channels.size();
            if (!have || std::abs(static_cast<int>(r->channels[static_cast<size_t>(fn)]) - want) > 5)
                off += std::string(off.empty() ? "" : ", ") + "'" + NAMES[fn] + "': (" +
                       (have ? std::to_string(r->channels[static_cast<size_t>(fn)]) : std::string("None")) + ", " + std::to_string(want) + ")";
        }
        if (off.empty()) return {true, "FC echoes the MSP " + names};
        return {false, "FC value vs sent: {" + off + "}"};
    }
    double alt_now() override {
        std::optional<msg::FcAltitude> a = get(fc_alt_);
        return a ? a->alt_m : 0.0;
    }
    void baro_reset() override { baro_.reset(0.0); }
    bool tx_present() override {
        std::optional<msg::FcLink> l = get(fc_link_);
        return l && l->open;
    }
    // Guidance owns the stream (it answers this tick's status); the kill's zero frame goes out at once
    std::optional<std::string> set_control(double, double, double, double) override {
        if (core_->killed) {
            msg::StickCommand m;
            m.header = header(clock_.now());
            sticks_pub_->publish(m);
        }
        return std::nullopt;
    }
    void start_stall_guard() override {}          // the FC link node's guard watches /seq/status

    // ---- the estimator -------------------------------------------------------------------------
    seq::Pose pose() override {
        std::optional<msg::EstimatorState> e = get(est_);
        seq::Pose p;
        if (e) {
            p.p = e->p;
            p.v = e->v;
            p.eul = e->rpy;
            p.sig_p = e->sigma_p;
        }
        return p;
    }
    std::pair<double, double> z_up() override {
        const seq::SequencerCore& c = *core_;
        if (c.have_baro && !alt_source_eskf_ && c.cfg.law == "level" && c.cfg.gate_source == "none") {
            std::optional<msg::FcAltitude> a = get(fc_alt_);
            if (a && c.alt0) return baro_.update(a->alt_m - *c.alt0, time_of(a->header.stamp));
        }
        const seq::Pose p = pose();
        return {-p.p[2], -p.v[2]};
    }
    std::optional<std::pair<double, double>> motion(double) override {
        std::optional<msg::EstimatorState> e = get(est_);
        if (!e || !e->has_motion) return std::nullopt;
        return std::make_pair(e->motion_w_dps, e->motion_a_mps2);
    }
    void set_on_pad(bool on) override { on_pad_ = on; }
    void set_throttle_cmd(double) override {}
    bool est_armed() override {
        std::optional<msg::EstimatorState> e = get(est_);
        return est_armed_sent_ || (e && e->armed);
    }
    void est_set_armed() override {
        est_armed_sent_ = true;
        ecmd(msg::EstimatorCommand::SET_ARMED, clock_.now());
    }

    // ---- the vision fusion ---------------------------------------------------------------------
    // The estimator node polls on /seq/status; what it asks for (the lost-fix landing) is acted on here
    void poll_gate(double) override {
        std::optional<msg::FusionStatus> f = get(fusion_);
        if (f && !f->land.empty() && f->loop_n > handled_land_n_) {
            handled_land_n_ = f->loop_n;
            core_->request_land(f->land);
        }
    }
    void start_gate(double now) override {
        if (!gate_map_) return;
        map_sent_ = now;
        ecmd(msg::EstimatorCommand::START_MAP, now);
    }
    seq::FusionState fusion(double) override {
        seq::FusionState s;
        if (!map_sent_) return s;
        std::optional<msg::FusionStatus> f = get(fusion_);
        s.has_map = true;
        if (!f || !f->has_map || f->map_t0 != *map_sent_) {
            // the order is on its way: the fusion as FusionHost::start leaves it
            s.pitch_pending = pitch_pad_ && !pitch_file_;
            s.pitch_t0 = s.map_t0 = *map_sent_;
            s.pitch_gate = "gate " + init_gate_;
            return s;
        }
        s.pitch_pending = f->pitch_pending && !pitch_file_;
        s.pitch_t0 = f->pitch_t0;
        s.n_pitch_frames = f->n_pitch_frames;
        s.pitch_gate = f->pitch_gate;
        s.start_refused = f->start_refused;
        s.map_init_set = f->map_init_set;
        s.map_t0 = f->map_t0;
        s.map_lost_s = f->map_lost_s;
        s.map_n_accepted = f->map_n_accepted;
        s.map_n_offered = f->map_n_offered;
        return s;
    }
    void pitch_from_file() override {
        pitch_file_ = true;
        ecmd(msg::EstimatorCommand::PITCH_FROM_FILE, clock_.now());
    }
    void map_start_lost() override {
        if (map_sent_) ecmd(msg::EstimatorCommand::START_LOST, clock_.now());
    }

    // ---- the laws ------------------------------------------------------------------------------
    std::array<double, 3> command(double, double, double, double, double, double) override {
        controlled_ = true;                        // guidance flies this tick, on its status
        return {0.0, 0.0, 0.0};
    }
    double level_throttle(double, double, double, double, double) override { return thr_law_; }
    bool has_hover() override { return has_hover_; }
    bool has_tracker() override { return has_tracker_; }
    void hover_here(const seq::V3&, const seq::V3&) override { gcmd(msg::GuidanceCommand::HOVER_HERE, clock_.now(), core_->thr); }
    void ff_zero() override { gcmd(msg::GuidanceCommand::FF_ZERO, clock_.now()); }
    void enter_takeoff(double now, double z) override {
        seq::SequencerCore& c = *core_;
        c.t_flying = now;
        c.z_ref_up = std::max(0.0, z);
        std::optional<msg::EstimatorState> e = get(est_);
        std::string pad_zupt;
        if (e && e->n_pad_zupt) {
            on_pad_ = false;
            pad_zupt = "; pad ZUPT off after " + std::to_string(e->n_pad_zupt) + " updates, |v| " +
                       pyfmt::fixed(std::sqrt(e->v[0] * e->v[0] + e->v[1] * e->v[1] + e->v[2] * e->v[2]), 2) + " m/s";
        }
        const bool baro = c.have_baro && !alt_source_eskf_ && c.cfg.law == "level" && c.cfg.gate_source == "none";
        events_.at(now, "info", "controller engaged at z_up " + pyfmt::fixed(z, 2) + " m, throttle " + pyfmt::fixed(c.thr, 2) +
                                    "; altitude source " + (baro ? "FC baro" : "ESKF") +
                                    (c.cfg.gate_source != "none" ? " corrected by the gate" : "") +
                                    "; ESKF flight mode latches at liftoff" + pad_zupt);
        gcmd(msg::GuidanceCommand::ENTER_TAKEOFF, now, c.thr, z);
        c.set_phase("TAKEOFF");
    }
    void enter_course() override {
        has_tracker_ = true;
        gcmd(msg::GuidanceCommand::ENTER_COURSE, clock_.now(), core_->thr);
        core_->set_phase("COURSE");
    }
    void enter_gate_hold(double) override {
        core_->gate_done = true;
        core_->request_land("GATE_HOLD is not in the ROS graph (the single-gate anchor is Python)");
    }
    void enter_circle() override {
        gcmd(msg::GuidanceCommand::ENTER_CIRCLE, clock_.now());
        core_->set_phase("CIRCLE");
    }
    void enter_sysid() override {
        core_->sysid_seg = -1;
        gcmd(msg::GuidanceCommand::ENTER_SYSID, clock_.now());
        core_->set_phase("SYSID");
    }
    std::optional<seq::CourseState> course_state() override {
        std::optional<msg::GuidanceStatus> g = get(guidance_);
        if (!g || !g->has_course || !has_tracker_) return std::nullopt;
        seq::CourseState s;
        s.done = g->course_done;
        s.s = g->course_s;
        s.cross_track = g->course_cross_track;
        s.ref_z_up = g->course_ref_z_up;
        s.crossing = g->course_crossing;
        s.confidence = g->course_confidence;
        s.att_err_deg = g->course_att_err_deg;
        s.inverted = g->course_inverted;
        return s;
    }
    std::optional<seq::HoldState> hold_state() override {
        std::optional<msg::GuidanceStatus> g = get(guidance_);
        if (hold_sent_ == 1) {                     // ordered, not yet reported
            if (g && g->holding) hold_sent_ = 0;
            else return seq::HoldState{hold_t0_, 0.0, {}};
        } else if (hold_sent_ == -1) {             // left, not yet reported
            if (g && !g->holding) hold_sent_ = 0;
            else return std::nullopt;
        }
        if (!g || !g->holding) return std::nullopt;
        return seq::HoldState{g->hold_t0, g->hold_s, g->hold_fix_t};
    }
    void enter_hold(double now, const seq::V3&, double z, const seq::V3&, double lost) override {
        core_->z_ref_up = z;                       // the hold's height is where it is
        hold_sent_ = 1;
        hold_t0_ = now;
        gcmd(msg::GuidanceCommand::ENTER_HOLD, now, core_->thr, z, lost);
    }
    void leave_hold(double now, const seq::V3&, const seq::V3&, long n_fixes) override {
        hold_sent_ = -1;
        gcmd(msg::GuidanceCommand::LEAVE_HOLD, now, 0.0, 0.0, 0.0, n_fixes);
    }
    std::optional<seq::GateHoldState> gate_state() override { return std::nullopt; }
    std::optional<seq::TransitPlan> gate_begin_transit(double) override { return std::nullopt; }
    seq::CircleStep circle_step(double, const seq::V3&, const seq::V3&, double) override {
        controlled_step_ = true;
        std::optional<msg::GuidanceStatus> g = get(guidance_);
        seq::CircleStep r;
        if (g && g->step_valid) {
            r.done = g->step_done;
            r.duration = g->step_duration;
        } else {
            r.duration = 1e9;                      // not reported yet: no timeout from a zero
        }
        return r;
    }
    seq::SysidStep sysid_step(double) override {
        std::optional<msg::GuidanceStatus> g = get(guidance_);
        seq::SysidStep r;
        if (g && g->step_valid) {
            r.segment = g->sysid_segment;
            r.n_segments = g->sysid_n_segments;
            r.done = g->step_done;
            r.out = g->sysid_out;
            r.p_ref = {g->sysid_p_ref[0], g->sysid_p_ref[1]};
            r.duration = g->step_duration;
        } else {
            r.segment = core_->sysid_seg;          // not reported yet: no step event
            r.n_segments = 1;
            r.duration = 1e9;
        }
        return r;
    }

    SessionClock clock_;
    EventPub events_;
    YAML::Node b_;
    std::unique_ptr<seq::SequencerCore> core_;
    BaroFilter baro_;
    bool alt_source_eskf_ = false, has_hover_ = false, gate_map_ = false, pitch_pad_ = false, service_ = false;
    bool exit_when_done_ = true;
    long max_flights_ = 0;
    double max_session_s_ = 0.0, t_session_ = 0.0;
    std::string init_gate_, prev_phase_ = "SETUP";
    std::atomic<bool> stop_{false}, end_{false};
    std::atomic<double> stall_s_{0.0}, camera_t_{0.0};
    std::atomic<long> camera_frames_{0};
    double camera_fps_ = 0.0;
    std::thread thread_;

    // the sequencer thread's own
    bool controlled_ = false, controlled_step_ = false, on_pad_ = false, has_tracker_ = false, est_armed_sent_ = false;
    bool fresh_estimator_ = true, pitch_file_ = false, run_open_ = false, silent_handled_ = false, est_silent_handled_ = false, gsc_gone_ = false;
    int hold_sent_ = 0;
    double hold_t0_ = 0.0, dt_ = 0.02, t_beat_ = 0.0, t_gsc_ = 0.0, thr_law_ = 0.0, roll_deg_ = 0.0, pitch_deg_ = 0.0;
    long handled_error_n_ = -1, handled_land_n_ = -1, applied_n_ = -1;
    std::optional<double> map_sent_;

    // the other nodes' newest messages
    std::mutex mu_;
    std::optional<msg::FcStatus> fc_status_;
    std::optional<msg::FcAttitude> fc_att_;
    std::optional<msg::FcAltitude> fc_alt_;
    std::optional<msg::FcRc> fc_rc_;
    std::optional<msg::FcBattery> fc_bat_;
    std::optional<msg::FcLink> fc_link_;
    std::optional<msg::EstimatorState> est_;
    std::optional<msg::FusionStatus> fusion_;
    std::optional<msg::GuidanceStatus> guidance_;
    std::optional<msg::LoggerStatus> logger_;
    std::optional<std::string> cuda_status_;   // /vision/cuda_status (latched)
    bool gsc_process_ = false;                 // the bundle's seq.gsc_process: GSC runs as gsc_node, not inside ml_gsc_node
    std::optional<std::string> gsc_status_;    // /vision/gsc_status (latched)
    std::optional<std::string> key_;

    std::vector<rclcpp::SubscriptionBase::SharedPtr> subs_;
    rclcpp::Publisher<msg::SequencerStatus>::SharedPtr status_pub_;
    rclcpp::Publisher<msg::PhaseEvent>::SharedPtr phase_pub_;
    rclcpp::Publisher<msg::GuidanceCommand>::SharedPtr gcmd_pub_;
    rclcpp::Publisher<msg::EstimatorCommand>::SharedPtr ecmd_pub_;
    rclcpp::Publisher<msg::RunCommand>::SharedPtr run_pub_;
    rclcpp::Publisher<msg::StickCommand>::SharedPtr sticks_pub_;
    rclcpp::Publisher<msg::LogRecord>::SharedPtr log_pub_;
    rclcpp::Client<aigp_msgs::srv::RestWindow>::SharedPtr rest_cli_;
    rclcpp::Client<aigp_msgs::srv::Seed>::SharedPtr seed_cli_;
    double wall_per_s_ = 1.0;
};

int main(int argc, char** argv) {
    aigp::init(argc, argv);
    auto node = std::make_shared<SequencerNode>();
    rclcpp::executors::MultiThreadedExecutor ex(rclcpp::ExecutorOptions(), 2);
    ex.add_node(node);
    ex.spin();
    rclcpp::shutdown();
    return 0;
}
