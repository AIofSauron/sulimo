// look_node -- the no-flight LOOK at the course (2026-11-23; look.launch.py, docs/runbooks/deploy-and-fly.md "Outside the cage,
// before any flight"). The drone is held or set down outside the cage netting, pointed in at the course: nothing flies, the drone is
// not on the start pad and its pose against the course map is unknown. This node stands in for the sequencer in that graph, and does
// only what a look needs:
//
//   1. waits for the logger (/seq/run) and, with the FC link read-only, for the FC's samples and the estimator's services;
//   2. opens the run `look` (the logger's NNNN_look/: flight.aigplog, events.txt, meta.json; the camera node, record_video:=true, writes
//      camera.mkv into it);
//   3. seeds the estimator from a rest window (rest_s, the drone set down still for those seconds; `spawn_yaw_rad` is a FIXED stand-in,
//      the course heading being unknown here -- it moves nothing GSC or the detectors read: their gravity is roll / pitch alone), so
//      /est/state carries the FC's attitude for GSC and the detectors' level frame. With fc:=none (or a replay of a look recorded so: no
//      FC records) there is no IMU: nothing is seeded and the estimator, which publishes /est/state on an IMU sample, publishes none --
//      GSC has no attitude (every group abstains) and the detectors have no level frame (the run says so);
//   4. records every /vision/sightings array (the live detector's output, primary and GSC) as one JSON line in <run>/look_rows.jsonl,
//      with the camera frame it came from (/camera/frames) and when it arrived, and says every 5 s what was seen;
//   5. closes the run after look_s (0: no limit), when the camera has stopped for idle_end_s (a replay's recording ended), on Ctrl-C,
//      or AT ONCE when the FC reports ARMED (abort_on_armed, true live): this node cannot disarm it -- the pilot must.
//
// It publishes NO stick command and NO RC frame: there is no /cmd/sticks publisher here, the graph has no guidance node and no
// sequencer, and the FC link runs read_only (no transmitter at all). Nothing in this graph can arm or command the FC.
// The estimator's map fusion is never started (no START_MAP: there is no course pose), so no row is fused and nothing is "used".
//
// fuse_map:=true (look.launch.py piloted:=true, a REPLAY only; 2026-11-25): a PILOTED flight recorded by onboard/sysid_logger.py
// (read-only to the FC; the pilot flew it from the radio) replayed with the course fusion on, for its velocity
// (tools/sysid/piloted_velocity.py, docs/runbooks/piloted-plant-flight.md). This node then stands in for the three things the
// sequencer would have told the estimator, each by the sequencer's own rule (native/sequencer/sequencer_core.cpp), and nothing else:
//   - START_MAP right after the seed, the drone still on the pad: the fusion starts as a flight's does at engage (the start box is the
//     map's origin, the spawn yaw the run file's; the pad's camera pitch and the start pose come from the init gate's sightings);
//   - the control tick on /seq/status at the sequencer's loop_hz: `on_pad` (the pad ZUPT) while the recording's FC is armed, not yet
//     lifted, its throttle under liftoff_throttle + 0.02, as the sequencer sets it in ARMED_IDLE / RAMP; phase PILOTED_WAIT /
//     PILOTED_PAD / PILOTED (none is a phase the fusion's lost-fix landing rule acts in);
//   - at liftoff (armed, and z_up more than liftoff_m above the pad or vz_up above liftoff_mps, the sequencer's TAKEOFF test):
//     SET_ARMED (levelling closed), PITCH_FROM_FILE when the pad pitch is still unmeasured, START_LOST when the pad gave no start pose.
// It publishes no stick command and no RC frame; a replay opens no serial port. A start pose the flight would have refused is said.
#include <atomic>
#include <cmath>
#include <deque>
#include <fstream>
#include <mutex>
#include <thread>

#include "aigp_msgs/msg/camera_frame.hpp"
#include "aigp_msgs/msg/estimator_command.hpp"
#include "aigp_msgs/msg/estimator_state.hpp"
#include "aigp_msgs/msg/fc_rc.hpp"
#include "aigp_msgs/msg/fc_status.hpp"
#include "aigp_msgs/msg/fusion_status.hpp"
#include "aigp_msgs/msg/sequencer_status.hpp"
#include "aigp_msgs/msg/imu_sample.hpp"
#include "aigp_msgs/msg/logger_status.hpp"
#include "aigp_msgs/msg/run_command.hpp"
#include "aigp_msgs/msg/sighting_array.hpp"
#include "aigp_msgs/srv/rest_window.hpp"
#include "aigp_msgs/srv/seed.hpp"
#include "aigp_nodes/common.hpp"
#include "pyfmt.hpp"

using namespace aigp;
namespace msg = aigp_msgs::msg;

namespace {
std::string num(double x) { return std::isfinite(x) ? pyfmt::repr(x) : std::string("null"); }
}  // namespace

class LookNode : public rclcpp::Node {
   public:
    LookNode() : Node("look"), clock_(*this), events_(*this, clock_) {
        const YAML::Node b = load_bundle(*this);
        cam_dt_s_ = b["vision"] && b["vision"]["cam_dt_s"] ? b["vision"]["cam_dt_s"].as<double>() : 0.0;
        look_s_ = declare_parameter<double>("look_s", 120.0);
        rest_s_ = declare_parameter<double>("rest_s", 2.0);
        spawn_yaw_rad_ = declare_parameter<double>("spawn_yaw_rad", 0.0);
        fc_ = declare_parameter<bool>("fc", true);
        abort_on_armed_ = declare_parameter<bool>("abort_on_armed", true);
        idle_end_s_ = declare_parameter<double>("idle_end_s", 5.0);
        name_ = declare_parameter<std::string>("run_name", "look");
        source_ = declare_parameter<std::string>("source", "live");      // live | replay (look.launch.py replay:=): recorded in meta.json
        fuse_map_ = declare_parameter<bool>("fuse_map", false);           // a piloted flight's replay: the course fusion on (above)
        if (fuse_map_) {
            if (source_ != "replay" || abort_on_armed_ || !fc_)
                throw std::runtime_error("look: fuse_map:=true is a replay of a recording with FC records only (look.launch.py piloted:=true)");
            const YAML::Node s = b["seq"];             // the sequencer's own values, from the same bundle
            liftoff_m_ = s["liftoff_m"].as<double>();
            liftoff_mps_ = s["liftoff_mps"].as<double>();
            liftoff_thr_ = s["liftoff_throttle"].as<double>();
            loop_hz_ = s["loop_hz"].as<double>();
            if (!(loop_hz_ > 0.0)) throw std::runtime_error("look: the bundle's seq.loop_hz is not above 0");
        }
        events_("node_params", "{\"node\": \"look\", \"params\": {\"look_s\": " + num(look_s_) + ", \"rest_s\": " + num(rest_s_) +
                                   ", \"spawn_yaw_rad\": " + num(spawn_yaw_rad_) + ", \"fc\": " + (fc_ ? "true" : "false") +
                                   ", \"abort_on_armed\": " + (abort_on_armed_ ? "true" : "false") + ", \"idle_end_s\": " + num(idle_end_s_) +
                                   ", \"run_name\": " + pyfmt::json_str(name_) + ", \"source\": " + pyfmt::json_str(source_) +
                                   ", \"fuse_map\": " + (fuse_map_ ? "true" : "false") +
                                   (fuse_map_ ? ", \"liftoff_m\": " + num(liftoff_m_) + ", \"liftoff_mps\": " + num(liftoff_mps_) +
                                                    ", \"liftoff_throttle\": " + num(liftoff_thr_) + ", \"loop_hz\": " + num(loop_hz_)
                                              : std::string()) + "}}");
        if (fuse_map_) {
            status_pub_ = create_publisher<msg::SequencerStatus>("/seq/status", qos_command());
            ecmd_pub_ = create_publisher<msg::EstimatorCommand>("/seq/est_cmd", qos_command());
            subs_.push_back(create_subscription<msg::EstimatorState>("/est/state", qos_latest(), [this](msg::EstimatorState::SharedPtr m) {
                std::lock_guard<std::mutex> lk(st_mu_);
                have_est_ = true;
                z_up_ = -m->p[2];
                vz_up_ = -m->v[2];
            }));
            subs_.push_back(create_subscription<msg::FusionStatus>("/est/fusion", qos_command(), [this](msg::FusionStatus::SharedPtr m) {
                std::lock_guard<std::mutex> lk(st_mu_);
                have_fus_ = m->has_map;
                pitch_pending_ = m->pitch_pending;
                map_init_set_ = m->map_init_set;
                start_refused_ = m->start_refused;
            }));
            subs_.push_back(create_subscription<msg::FcRc>("/fc/rc", qos_latest(), [this](msg::FcRc::SharedPtr m) {
                if (m->channels.size() > 3) fc_thr_ = (static_cast<double>(m->channels[3]) - 1000.0) / 1000.0;   // function order: T is 3
            }));
        }

        run_pub_ = create_publisher<msg::RunCommand>("/seq/run", qos_command());
        rest_cli_ = create_client<aigp_msgs::srv::RestWindow>("estimator/rest_window");
        seed_cli_ = create_client<aigp_msgs::srv::Seed>("estimator/seed");
        subs_.push_back(create_subscription<msg::LoggerStatus>("/log/status", qos_latest(), [this](msg::LoggerStatus::SharedPtr m) {
            std::lock_guard<std::mutex> lk(mu_);
            log_open_ = m->open;
            if (m->open && !m->run_dir.empty() && m->run_dir != run_dir_) {
                run_dir_ = m->run_dir;
                rows_.close();
                rows_.open(run_dir_ + "/look_rows.jsonl");
                rows_ << "{\"meta\": {\"cam_dt_s\": " << num(cam_dt_s_) << ", \"run_name\": " << pyfmt::json_str(name_)
                      << ", \"source\": \"look_node: every /vision/sightings array, the camera frame it came from, when it arrived\"}}\n";
            }
        }));
        subs_.push_back(create_subscription<msg::CameraFrame>("/camera/frames", qos_log(), [this](msg::CameraFrame::SharedPtr m) {
            std::lock_guard<std::mutex> lk(mu_);
            cams_.emplace_back(time_of(m->header.stamp), static_cast<long>(m->frame));
            while (cams_.size() > 600) cams_.pop_front();
            ++n_cam_;
            t_last_cam_ = clock_.now();
        }));
        subs_.push_back(create_subscription<msg::FcStatus>("/fc/status", qos_latest(), [this](msg::FcStatus::SharedPtr m) {
            fc_armed_ = m->armed;
            if (m->armed && !armed_seen_.exchange(true)) {
                if (abort_on_armed_) {
                    events_("FAIL", "look: the FC reports ARMED. This graph sends nothing to the FC and cannot disarm it: PILOT, DISARM NOW. "
                                    "The look ends here.");
                    RCLCPP_ERROR(get_logger(), "look: the FC reports ARMED -- PILOT, DISARM NOW (nothing here commands the FC). Ending the look.");
                    end_reason_set("the FC reported ARMED");
                } else {
                    events_("info", "look (replay): the recording's FC was armed here; no live FC is connected (abort_on_armed:=false)");
                }
            }
        }));
        subs_.push_back(create_subscription<msg::ImuSample>("/fc/imu", qos_sensor(), [this](msg::ImuSample::SharedPtr) { ++n_imu_; }));
        subs_.push_back(create_subscription<msg::SightingArray>("/vision/sightings", qos_sightings(),
                                                               [this](msg::SightingArray::SharedPtr m) { on_sightings(*m); }));
        worker_ = std::thread([this] { run(); });
    }

    ~LookNode() override {
        stop_ = true;
        if (worker_.joinable()) worker_.join();
        if (tick_.joinable()) tick_.join();
        std::lock_guard<std::mutex> lk(mu_);
        rows_.close();
    }

    int exit_code() const { return exit_code_; }

   private:
    void end_reason_set(const std::string& why) {
        std::lock_guard<std::mutex> lk(end_mu_);
        if (end_reason_.empty()) end_reason_ = why;
    }
    std::string end_reason() {
        std::lock_guard<std::mutex> lk(end_mu_);
        return end_reason_;
    }

    void on_sightings(const msg::SightingArray& m) {
        const double rx = clock_.now();
        const double t_cap = time_of(m.header.stamp);
        bool gsc = false;
        int n_rt = 0;
        for (const auto& s : m.sightings) {
            if (s.part_k > 0 || s.method.find("gsc") != std::string::npos) gsc = true;
            if (s.range_trusted) ++n_rt;
        }
        std::lock_guard<std::mutex> lk(mu_);
        // the camera frame of this array: its picture's stamp is t_cap less the exposure-to-stamp offset (gate_detector_node)
        long frame = -1;
        double best = 0.004;
        for (auto it = cams_.rbegin(); it != cams_.rend(); ++it) {
            const double d = std::fabs(it->first - (t_cap - cam_dt_s_));
            if (d < best) best = d, frame = it->second;
        }
        if (gsc) {
            ++n_gsc_arrays_;
            n_gsc_rows_ += static_cast<long>(m.sightings.size());
        } else {
            ++n_det_;
            if (!m.sightings.empty()) ++n_seen_;
            n_ranged_ += n_rt;
        }
        if (!rows_.is_open()) return;              // before the run is open: not recorded (the first second or so)
        rows_ << "{\"cam_frame\": " << frame << ", \"t_cap\": " << num(t_cap) << ", \"rx\": " << num(rx) << ", \"lat_ms\": "
              << num((rx - (t_cap - cam_dt_s_)) * 1e3) << ", \"det_ms\": " << num(m.det_ms) << ", \"det_frame\": " << m.frame
              << ", \"gsc\": " << (gsc ? "true" : "false") << ", \"s\": [";
        for (size_t i = 0; i < m.sightings.size(); ++i) {
            const auto& s = m.sightings[i];
            const double r = std::sqrt(s.pos_body[0] * s.pos_body[0] + s.pos_body[1] * s.pos_body[1] + s.pos_body[2] * s.pos_body[2]);
            rows_ << (i ? ", " : "") << "{\"method\": " << pyfmt::json_str(s.method) << ", \"range\": " << num(r) << ", \"rt\": "
                  << (s.range_trusted ? "true" : "false") << ", \"pos\": [" << num(s.pos_body[0]) << ", " << num(s.pos_body[1]) << ", "
                  << num(s.pos_body[2]) << "], \"normal\": ";
            if (s.has_normal)
                rows_ << "[" << num(s.normal_body[0]) << ", " << num(s.normal_body[1]) << ", " << num(s.normal_body[2]) << "]";
            else
                rows_ << "null";
            rows_ << ", \"k\": " << s.part_k << ", \"member\": " << pyfmt::json_str(s.part_member) << ", \"area_px\": " << num(s.area_px)
                  << ", \"opening_center\": " << (s.opening_center ? "true" : "false") << "}";
        }
        rows_ << "]}\n";
    }

    bool wait_for(const std::function<bool()>& ok, double seconds) {
        const double t_end = clock_.now() + seconds;
        while (!stop_ && rclcpp::ok() && clock_.now() < t_end) {
            if (ok()) return true;
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        return ok();
    }

    void say(const std::string& kind, const std::string& text) {
        events_(kind, text);
        RCLCPP_INFO(get_logger(), "%s", text.c_str());
    }

    void run() {
        // 1. the logger; the FC's samples and the estimator's services (read-only FC); a replay's recording starts lead_s in
        if (!wait_for([this] { return run_pub_->get_subscription_count() > 0; }, 30.0)) {
            say("FAIL", "look: the logger is not listening on /seq/run after 30 s: no run is recorded");
            return finish(1);
        }
        // 2. the run, at once: everything from here on is recorded
        open_run();
        if (!wait_for([this] { std::lock_guard<std::mutex> lk(mu_); return log_open_ && !run_dir_.empty(); }, 10.0)) {
            say("FAIL", "look: the logger did not open the run within 10 s");
            return finish(1);
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            say("info", "look: recording " + run_dir_ + " (camera.mkv, flight.aigplog, look_rows.jsonl); nothing here commands the FC");
        }
        // 3. the estimator's seed: the FC's attitude in /est/state for GSC and the level frame (fc:=none: no IMU, no seed)
        if (fc_) seed_estimator();
        else
            say("warn", std::string("look: ") + (source_ == "replay" ? "the recording has no FC records (recorded with fc:=none)" : "fc:=none") +
                            " -- no IMU, the estimator is NOT seeded and publishes NO /est/state (it runs on the IMU): GSC has no attitude, so "
                            "every group abstains, and the detectors have no level frame (V3's upright prior off)");
        // 3b. a piloted flight's replay: the course fusion from the pad, and the sequencer's tick and liftoff rule (fuse_map)
        if (fuse_map_) {
            if (!seeded_) {
                say("FAIL", "piloted replay: the estimator was not seeded, so the fusion is NOT started: no velocity track from this replay");
            } else {
                msg::EstimatorCommand c;
                const double now = clock_.now();
                c.header = header(now);
                c.kind = msg::EstimatorCommand::START_MAP;
                c.now = now;
                ecmd_pub_->publish(c);
                fusion_started_ = true;
                say("info", std::string("piloted replay: the course fusion started on the pad (START_MAP), the recording's FC ") +
                                (fc_armed_.load() ? "ALREADY ARMED (the pad's still time before the arm was shorter than this replay's seed: the "
                                                    "pad ZUPT and the pad pitch may be cut short)" : "not yet armed"));
                tick_ = std::thread([this] { tick_loop(); });
            }
        }
        // 4. the look itself
        const double t0 = clock_.now();
        double t_said = t0;
        long c0 = n_cam_, d0 = n_det_, s0 = n_seen_, r0 = n_ranged_, g0 = n_gsc_rows_;
        while (!stop_ && rclcpp::ok()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            const double now = clock_.now();
            if (!end_reason().empty()) break;
            if (look_s_ > 0.0 && now - t0 >= look_s_) {
                end_reason_set("look_s " + pyfmt::fixed(look_s_, 0) + " s elapsed");
                break;
            }
            const double t_cam = t_last_cam_.load();
            if (n_cam_ > 0 && now - t_cam > idle_end_s_) {
                end_reason_set("no camera frame for " + pyfmt::fixed(idle_end_s_, 0) + " s (the camera stopped, or the recording ended)");
                break;
            }
            if (n_cam_ == 0 && now - t0 > 30.0) {
                end_reason_set("no camera frame in 30 s");
                break;
            }
            if (now - t_said >= 5.0) {
                say("look", "look: " + pyfmt::fixed(now - t0, 0) + " s: " + std::to_string(n_cam_ - c0) + " camera frames, " +
                                std::to_string(n_det_ - d0) + " detector frames, " + std::to_string(n_seen_ - s0) + " with a sighting (" +
                                std::to_string(n_ranged_ - r0) + " ranged sightings), " + std::to_string(n_gsc_rows_ - g0) + " GSC rows");
                t_said = now, c0 = n_cam_, d0 = n_det_, s0 = n_seen_, r0 = n_ranged_, g0 = n_gsc_rows_;
            }
        }
        if (end_reason().empty()) end_reason_set("stopped (Ctrl-C)");
        const bool armed = armed_seen_.load() && abort_on_armed_;
        try {
            close_run();                           // after a Ctrl-C the context is gone: the logger closes its run itself
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "look: the run's close was not sent (%s); the logger closes the run on its own exit\n", ex.what());
        }
        finish(armed ? 2 : 0);
    }

    void ecmd(uint8_t kind, double now) {
        msg::EstimatorCommand c;
        c.header = header(now);
        c.kind = kind;
        c.now = now;
        ecmd_pub_->publish(c);
    }

    // fuse_map: the sequencer's control tick and its liftoff rule, for a piloted flight's replay (the top of this file)
    void tick_loop() {
        const double dt = 1.0 / loop_hz_;
        double next = clock_.now(), z_pad = 0.0, prev = next;
        bool refused_said = false;
        while (!stop_ && rclcpp::ok() && !done_) {
            next += dt;
            const double wait = next - clock_.now();
            if (wait > 0) std::this_thread::sleep_for(std::chrono::duration<double>(wait));
            const double now = clock_.now();
            bool have_est, pitch_pending, init_set;
            double z_up, vz_up;
            std::string refused;
            {
                std::lock_guard<std::mutex> lk(st_mu_);
                have_est = have_est_, pitch_pending = have_fus_ && pitch_pending_, init_set = map_init_set_;
                z_up = z_up_, vz_up = vz_up_, refused = start_refused_;
            }
            const bool armed = fc_armed_.load();
            const double thr = fc_thr_.load();
            // the sequencer's pad ZUPT rule (ARMED_IDLE / RAMP): armed, on the pad, the FC's throttle under the liftoff value
            const bool on_pad = armed && !lifted_ && std::isfinite(thr) && thr < liftoff_thr_ + 0.02;
            if (!lifted_ && (!armed || on_pad)) z_pad = z_up;     // the pad's height (the start pose may move it before the climb)
            if (armed && !lifted_ && have_est && (z_up - z_pad > liftoff_m_ || vz_up > liftoff_mps_)) {
                lifted_ = true;
                t_liftoff_ = now;
                ecmd(msg::EstimatorCommand::SET_ARMED, now);          // levelling closed: from here the specific force is thrust
                if (pitch_pending) ecmd(msg::EstimatorCommand::PITCH_FROM_FILE, now);
                ecmd(msg::EstimatorCommand::START_LOST, now);         // a no-op when the pad gave the start pose
                say("liftoff", "piloted replay: liftoff, z_up " + pyfmt::fixed(z_up - z_pad, 2) + " m above the pad, vz " + pyfmt::fixed(vz_up, 2) +
                                   " m/s, throttle " + (std::isfinite(thr) ? pyfmt::fixed(thr, 2) : std::string("-")) + "; start pose " +
                                   (init_set ? "from the pad" : "NONE from the pad (started LOST: the relocaliser places it)") +
                                   (pitch_pending ? "; the pad pitch was not measured: the file's tilt" : ""));
            }
            if (!refused.empty() && !refused_said) {
                refused_said = true;
                say("warn", "piloted replay: the flight would have REFUSED this takeoff (start pose check: " + refused +
                                "); the replay goes on, the start pose as the fusion found it");
            }
            msg::SequencerStatus s;
            s.header = header(now);
            s.loop_n = ++loop_n_;
            s.dt = now - prev;
            prev = now;
            s.phase = lifted_ ? "PILOTED" : armed ? "PILOTED_PAD" : "PILOTED_WAIT";
            s.flying = lifted_;
            s.override = -1;
            s.armed = armed ? 1 : 0;
            s.verdict_ready = true;
            s.on_pad = on_pad;
            s.thr = std::isfinite(thr) ? thr : 0.0;
            s.z_up = z_up;
            s.vz_up = vz_up;
            s.v_bat = std::nan("");
            s.tilt_deg = -1.0;
            status_pub_->publish(s);
        }
    }

    void seed_estimator() {
        if (!wait_for([this] { return n_imu_.load() >= 50; }, 20.0)) {
            say("warn", "look: no FC samples on /fc/imu after 20 s: the estimator is NOT seeded (GSC: no attitude, every group abstains)");
            return;
        }
        if (!rest_cli_->wait_for_service(std::chrono::seconds(10))) {
            say("warn", "look: the estimator's rest_window service is not up: NOT seeded");
            return;
        }
        say("info", "look: hold the drone STILL for " + pyfmt::fixed(rest_s_, 1) + " s (the estimator's rest window: gravity, the gyro bias)");
        auto req = std::make_shared<aigp_msgs::srv::RestWindow::Request>();
        req->reset = true;
        req->seconds = rest_s_;
        auto fut = rest_cli_->async_send_request(req);
        if (fut.wait_for(std::chrono::duration<double>(rest_s_ + 10.0)) != std::future_status::ready) {
            say("warn", "look: the rest window did not return: NOT seeded");
            return;
        }
        const auto rw = fut.get();
        auto sreq = std::make_shared<aigp_msgs::srv::Seed::Request>();
        sreq->spawn_yaw_rad = spawn_yaw_rad_;
        auto sfut = seed_cli_->async_send_request(sreq);
        if (sfut.wait_for(std::chrono::seconds(10)) != std::future_status::ready) {
            say("warn", "look: the estimator's seed did not return: NOT seeded");
            return;
        }
        const auto sr = sfut.get();                // once: a future's value is taken one time
        if (!sr->ok) {
            say("warn", "look: the estimator could not be seeded (" + std::to_string(rw->n) + " samples in the rest window)");
            return;
        }
        seeded_ = true;
        seed_json_ = "{\"n\": " + std::to_string(rw->n) + ", \"a_norm\": " + num(rw->a_norm) + ", \"a_std\": " + num(rw->a_std) +
                     ", \"resid\": " + num(sr->resid) + ", \"spawn_yaw_rad\": " + num(spawn_yaw_rad_) + "}";
        say("look_seed", "look: estimator seeded from " + std::to_string(rw->n) + " samples (accel std " + pyfmt::fixed(rw->a_std, 3) +
                             " m/s2, gravity residual " + pyfmt::fixed(sr->resid, 3) + " m/s2; yaw a fixed stand-in " + pyfmt::fixed(spawn_yaw_rad_, 1) +
                             " rad: the course heading is unknown here and nothing the detectors or GSC read depends on it)" +
                             (rw->a_std > 0.5 ? " -- the drone MOVED during the rest window: the attitude may start off by a few degrees" : ""));
    }

    void open_run() {
        msg::RunCommand m;
        const double now = clock_.now();
        m.header = header(now);
        m.kind = msg::RunCommand::OPEN;
        m.name = name_;
        m.t_from = now - 1.0;
        run_pub_->publish(m);
    }

    void close_run() {
        const double now = clock_.now();
        std::string dir;
        {
            std::lock_guard<std::mutex> lk(mu_);
            dir = run_dir_;
            rows_.flush();
        }
        say("look", "look: ending (" + end_reason() + "): " + std::to_string(n_cam_) + " camera frames, " + std::to_string(n_det_) +
                        " detector frames, " + std::to_string(n_seen_) + " with a sighting, " + std::to_string(n_ranged_) + " ranged sightings, " +
                        std::to_string(n_gsc_rows_) + " GSC rows" + (dir.empty() ? "" : "; " + dir));
        msg::RunCommand m;
        m.header = header(now);
        m.kind = msg::RunCommand::CLOSE;
        m.meta_json = "\"look\": {\"end_reason\": " + pyfmt::json_str(end_reason()) + ", \"camera_frames\": " + std::to_string(n_cam_) +
                      ", \"detector_frames\": " + std::to_string(n_det_) + ", \"frames_with_sighting\": " + std::to_string(n_seen_) +
                      ", \"ranged_sightings\": " + std::to_string(n_ranged_) + ", \"gsc_rows\": " + std::to_string(n_gsc_rows_) +
                      ", \"seeded\": " + (seeded_ ? "true" : "false") + ", \"seed\": " + (seed_json_.empty() ? std::string("null") : seed_json_) +
                      ", \"source\": " + pyfmt::json_str(source_) + ", \"fc\": " + (source_ == "replay" ? (fc_ ? "\"the recording's FC records (log_replay_node)\"" : "\"none (the recording has no FC records)\"")
                                                    : fc_ ? "\"read-only\"" : "\"none\"") + ", \"armed_seen\": " + (armed_seen_.load() ? "true" : "false") +
                      ", \"fusion\": " +
                      (fusion_started_ ? std::string("\"started on the pad (START_MAP, fuse_map: a piloted flight's replay)\", \"liftoff_t\": ") +
                                             (lifted_ ? num(t_liftoff_) : std::string("null"))
                                       : fuse_map_ ? std::string("\"NOT started: the estimator was not seeded\"")
                                                   : std::string("\"not started: no course pose (no START_MAP)\"")) + "}";
        run_pub_->publish(m);
        wait_for([this] { std::lock_guard<std::mutex> lk(mu_); return !log_open_; }, 5.0);
        std::lock_guard<std::mutex> lk(mu_);
        rows_.close();
    }

    void finish(int code) {
        exit_code_ = code;
        done_ = true;
        rclcpp::shutdown();
    }

    SessionClock clock_;
    EventPub events_;
    double cam_dt_s_ = 0.0, look_s_ = 0.0, rest_s_ = 0.0, spawn_yaw_rad_ = 0.0, idle_end_s_ = 5.0;
    bool fc_ = true, abort_on_armed_ = true, seeded_ = false;
    std::string name_, seed_json_, source_;
    std::mutex mu_, end_mu_;
    bool log_open_ = false;
    std::string run_dir_, end_reason_;
    std::ofstream rows_;
    std::deque<std::pair<double, long>> cams_;
    std::atomic<long> n_cam_{0}, n_imu_{0};
    std::atomic<double> t_last_cam_{0.0};
    long n_det_ = 0, n_seen_ = 0, n_ranged_ = 0, n_gsc_arrays_ = 0, n_gsc_rows_ = 0;
    std::atomic<bool> armed_seen_{false}, stop_{false}, done_{false}, fc_armed_{false};
    // fuse_map (a piloted flight's replay)
    bool fuse_map_ = false, fusion_started_ = false;
    std::atomic<bool> lifted_{false};
    double liftoff_m_ = 0.0, liftoff_mps_ = 0.0, liftoff_thr_ = 0.0, loop_hz_ = 50.0, t_liftoff_ = 0.0;
    std::atomic<double> fc_thr_{std::nan("")};
    std::mutex st_mu_;
    bool have_est_ = false, have_fus_ = false, pitch_pending_ = false, map_init_set_ = false;
    double z_up_ = 0.0, vz_up_ = 0.0;
    std::string start_refused_;
    long loop_n_ = 0;
    std::thread tick_;
    rclcpp::Publisher<msg::SequencerStatus>::SharedPtr status_pub_;
    rclcpp::Publisher<msg::EstimatorCommand>::SharedPtr ecmd_pub_;
    int exit_code_ = 0;
    std::thread worker_;
    std::vector<rclcpp::SubscriptionBase::SharedPtr> subs_;
    rclcpp::Publisher<msg::RunCommand>::SharedPtr run_pub_;
    rclcpp::Client<aigp_msgs::srv::RestWindow>::SharedPtr rest_cli_;
    rclcpp::Client<aigp_msgs::srv::Seed>::SharedPtr seed_cli_;
};

int main(int argc, char** argv) {
    aigp::init(argc, argv);
    auto node = std::make_shared<LookNode>();
    rclcpp::executors::MultiThreadedExecutor ex(rclcpp::ExecutorOptions(), 2);
    ex.add_node(node);
    ex.spin();
    const int code = node->exit_code();
    node.reset();
    rclcpp::shutdown();
    return code;
}
