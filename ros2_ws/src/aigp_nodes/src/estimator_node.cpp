// estimator_node -- the estimator and the map fusion as one node (module 4 of the design: kept
// together, because fusion rewinds the filter to a sighting's capture time). It wraps the same
// C++ the Python process flies under --native-est: eskf::Core (the filter and its orchestration),
// est::EstimatorCore (the raw counts to SI, the predict, the pad updates), mf::MapFusion, and
// mf::FusionHost (the fusion's glue: the pad's camera pitch, the start pose and its check, the
// offer, the lost-fix rule).
//
//   in    /fc/imu, /fc/attitude          the FC's samples
//         /vision/sightings              one detector frame's sightings, fused at their capture time
//         /seq/status                    the control tick: the pad ZUPT's flag, and the fusion's
//                                        tick (the frames since the last one are offered now)
//         /seq/est_cmd                   START_MAP, START_LOST, PITCH_FROM_FILE, SET_ARMED
//   out   /est/state                     after every IMU sample
//         /est/fusion                    after every control tick (what RAMP and COURSE read)
//         /est/mapgate, /est/assoc       the fusion's verdicts and counters
//         /est/camera_tilt (latched)     the file's tilt plus the pad's correction, for the detectors
//         /log/records                   `est`, `mapgate`, `assoc` in the log's declared schema
//         /seq/events                    map_init, start_pose, camera_pitch, reloc, map_fixes
//   srv   ~/rest_window, ~/seed          PREFLIGHT: a fresh filter, the rest statistics, the seed
//
// Hard spots 1 and 2 of the design: the node owns the filter's lock, and nothing but this node
// predicts -- the FC link only publishes the sample.
//
// `state_source:=truth` (SIMULATOR ONLY, 2026-10-14; rung 1 of the sim racing-line ladder): /est/state
// carries the simulator's /sim/truth pose, velocity, attitude and body rates in place of the
// filter's, everything else (the sigmas, the rest flags, the fusion) the filter's own, so the course
// law and the sequencer's guards fly on the true state while the filter runs beside them. Refused
// unless the bundle is a --fake one.
#include <deque>
#include <mutex>

#include <std_msgs/msg/float64.hpp>

#include "aigp_msgs/msg/assoc_status.hpp"
#include "aigp_msgs/msg/estimator_command.hpp"
#include "aigp_msgs/msg/estimator_state.hpp"
#include "aigp_msgs/msg/fc_attitude.hpp"
#include "aigp_msgs/msg/fusion_status.hpp"
#include "aigp_msgs/msg/imu_sample.hpp"
#include "aigp_msgs/msg/map_gate_result.hpp"
#include "aigp_msgs/msg/sequencer_status.hpp"
#include "aigp_msgs/msg/sighting_array.hpp"
#include "aigp_msgs/srv/rest_window.hpp"
#include "aigp_msgs/srv/seed.hpp"
#include "aigp_nodes/common.hpp"
#include "eskf/estimator.hpp"
#include "eskf/fusion_host.hpp"
#include "frame_deadline.hpp"
#include "pyfmt.hpp"

using namespace aigp;
using std::placeholders::_1;
using std::placeholders::_2;
namespace mf = eskf::mf;

class EstimatorNode : public rclcpp::Node {
   public:
    std::unique_ptr<aigp::BundleParams> bp_;
    EstimatorNode() : Node("estimator"), clock_(*this), events_(*this, clock_) {
        b_ = load_bundle(*this);
        const YAML::Node c = b_["est"];
        const std::vector<double> ax = YamlAcc(c).vec("axes");
        for (int i = 0; i < 9; ++i) axes_(i / 3, i % 3) = ax[static_cast<size_t>(i)];
        consts_.g = c["consts"]["G"].as<double>();
        consts_.acc_1g = c["consts"]["ACC_1G"].as<double>();
        consts_.gyro_per_dps = c["consts"]["GYRO_PER_DPS"].as<double>();
        consts_.pad_update_min_dt = c["consts"]["PAD_UPDATE_MIN_DT"].as<double>();
        gate_map_ = c["gate_map"].as<bool>() && c["gate_source"].as<std::string>() != "none";
        const YAML::Node lag = b_["params"]["ESKF15_IMU_LAG_S"];
        imu_lag_s_ = lag && lag["value"] && !lag["value"].IsNull() ? lag["value"].as<double>() : 0.0;
        consts_.imu_lag_s = imu_lag_s_;            // EstimatorCore::on_imu predicts at the sample time
        const YAML::Node acc_lag = b_["params"]["ESKF15_ACC_LAG_S"];
        consts_.acc_lag_s = acc_lag && acc_lag["value"] && !acc_lag["value"].IsNull() ? acc_lag["value"].as<double>() : 0.0;
        new_filter();
        bp_ = std::make_unique<aigp::BundleParams>(*this, b_);
        state_source_ = bp_->get<std::string>("state_source", "filter");
        // fuse_on_arrival (launch fuse_on_arrival:=): each sighting frame is fused when it arrives (on this callback group, so one
        // at a time with the IMU), not at the next 50 Hz control tick; either way at its capture time (the rewind). The tick keeps
        // the lost-fix rule and the assoc record
        fuse_on_arrival_ = bp_->get<bool>("fuse_on_arrival", true);
        window_check(bp_->get<double>("frame_deadline_ms", 0.0));
        events_("node_params", bp_->json());
        if (state_source_ != "filter" && state_source_ != "truth")
            throw std::runtime_error("estimator: state_source:=filter|truth, not '" + state_source_ + "'");
        if (state_source_ == "truth" && !b_["seq"]["fake"].as<bool>(false))
            throw std::runtime_error("estimator: state_source:=truth is for the simulator only (a --fake bundle)");

        state_pub_ = create_publisher<aigp_msgs::msg::EstimatorState>("/est/state", qos_latest());
        filter_pub_ = create_publisher<aigp_msgs::msg::EstimatorState>("/est/filter_state", qos_latest());
        fusion_pub_ = create_publisher<aigp_msgs::msg::FusionStatus>("/est/fusion", qos_command());
        mapgate_pub_ = create_publisher<aigp_msgs::msg::MapGateResult>("/est/mapgate", qos_log());
        assoc_pub_ = create_publisher<aigp_msgs::msg::AssocStatus>("/est/assoc", qos_latest());
        log_pub_ = create_publisher<aigp_msgs::msg::LogRecord>("/log/records", qos_log());
        tilt_pub_ = create_publisher<std_msgs::msg::Float64>("/est/camera_tilt", qos_status_latched());

        // the samples and the tick in one group (they share the filter: one at a time); the
        // services in another, so a rest window's two seconds do not stop the samples
        data_group_ = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
        srv_group_ = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
        rclcpp::SubscriptionOptions so;
        so.callback_group = data_group_;
        imu_sub_ = create_subscription<aigp_msgs::msg::ImuSample>("/fc/imu", qos_sensor(), std::bind(&EstimatorNode::on_imu, this, _1), so);
        att_sub_ = create_subscription<aigp_msgs::msg::FcAttitude>("/fc/attitude", qos_sensor(), std::bind(&EstimatorNode::on_att, this, _1), so);
        sight_sub_ = create_subscription<aigp_msgs::msg::SightingArray>("/vision/sightings", qos_sightings(),
                                                                       std::bind(&EstimatorNode::on_sightings, this, _1), so);
        seq_sub_ = create_subscription<aigp_msgs::msg::SequencerStatus>("/seq/status", qos_command(),
                                                                        std::bind(&EstimatorNode::on_tick, this, _1), so);
        cmd_sub_ = create_subscription<aigp_msgs::msg::EstimatorCommand>("/seq/est_cmd", qos_command(),
                                                                         std::bind(&EstimatorNode::on_cmd, this, _1), so);
        if (state_source_ == "truth")
            truth_sub_ = create_subscription<aigp_msgs::msg::EstimatorState>(
                "/sim/truth", qos_latest(), [this](aigp_msgs::msg::EstimatorState::SharedPtr m) {
                    std::lock_guard<std::mutex> lk(mu_);
                    truth_ = *m;
                }, so);
        rest_srv_ = create_service<aigp_msgs::srv::RestWindow>("~/rest_window", std::bind(&EstimatorNode::rest_window, this, _1, _2),
                                                               rmw_qos_profile_services_default, srv_group_);
        seed_srv_ = create_service<aigp_msgs::srv::Seed>("~/seed", std::bind(&EstimatorNode::seed, this, _1, _2),
                                                         rmw_qos_profile_services_default, srv_group_);
        RCLCPP_INFO(get_logger(), "estimator: %zu map openings, fusion %s, /est/state from %s", b_["est"]["gates"].size(),
                    gate_map_ ? "on" : "off", state_source_ == "truth" ? "THE SIMULATOR'S TRUTH" : "the filter");
    }

    ~EstimatorNode() override {
        std::lock_guard<std::mutex> lk(mu_);
        const std::string s = latency_summary();
        if (!s.empty()) {
            RCLCPP_INFO(get_logger(), "estimator: %s", s.c_str());
            events_("info", "estimator: " + s);
        }
    }

   private:
    // frame_deadline_ms at start-up: a GSC row's capture -> fusion path is at most the 22 ms exposure-to-stamp (cam_dt), its net
    // and chain stages (each within the deadline of its own pick-up), the wait for the control tick (none with fuse_on_arrival)
    // and 10 ms of transport and fusion; that must fit the estimator's out-of-sequence window (gpn: 0.15 s) and half the rewind
    // buffer (1.2 s), or the rows would be refused late or stale. Refused here, loudly: a misconfiguration, not a flight condition.
    void window_check(double deadline_ms) {
        if (!(deadline_ms >= 0.0) || !std::isfinite(deadline_ms))
            throw std::runtime_error("estimator: frame_deadline_ms must be 0 (off) or a positive number of ms");
        deadline_ms_ = deadline_ms;
        if (deadline_ms <= 0.0) return;
        const YAML::Node st = b_["est"]["settings"];
        oosm_s_ = st && st["oosm_s"] && !st["oosm_s"].IsNull() ? st["oosm_s"].as<double>() : 0.0;
        const double rewind_s = b_["est"]["eskf"]["cfg"]["REWIND_BUF_S"].as<double>();
        const double cam_dt = b_["vision"] && b_["vision"]["cam_dt_s"] ? std::fabs(b_["vision"]["cam_dt_s"].as<double>()) : 0.0;
        const YAML::Node hz = b_["seq"]["loop_hz"];
        const double tick_ms = fuse_on_arrival_ || !hz || hz.IsNull() || hz.as<double>() <= 0 ? 0.0 : 1e3 / hz.as<double>();
        need_ms_ = cam_dt * 1e3 + 2.0 * deadline_ms + tick_ms + 10.0;
        char why[512];
        if (oosm_s_ > 0.0 && need_ms_ > oosm_s_ * 1e3) {
            std::snprintf(why, sizeof why, "estimator: frame_deadline_ms %.1f: a row's capture -> fusion path (cam_dt %.0f + 2 x %.1f + tick %.0f + 10 "
                          "= %.0f ms) does not fit the out-of-sequence window (%.0f ms): give a smaller frame_deadline_ms%s", deadline_ms, cam_dt * 1e3,
                          deadline_ms, tick_ms, need_ms_, oosm_s_ * 1e3, fuse_on_arrival_ ? "" : " or fuse_on_arrival:=true");
            throw std::runtime_error(why);
        }
        if (need_ms_ > 0.5 * rewind_s * 1e3) {
            std::snprintf(why, sizeof why, "estimator: frame_deadline_ms %.1f: a row's capture -> fusion path (%.0f ms) is over half the rewind "
                          "buffer (REWIND_BUF_S %.2f s)", deadline_ms, need_ms_, rewind_s);
            throw std::runtime_error(why);
        }
        RCLCPP_INFO(get_logger(), "estimator: frame deadline %.1f ms: a row's capture -> fusion path at most about %.0f ms, inside the "
                    "out-of-sequence window (%.0f ms) and the rewind buffer (%.0f ms); fusion %s", deadline_ms, need_ms_, oosm_s_ * 1e3,
                    rewind_s * 1e3, fuse_on_arrival_ ? "on arrival" : "at the control tick");
    }

    // capture -> fused (ms), each fused row, per source (GSC's amodal rows, the primary's): p50/p90/p99/max and the counts
    std::string latency_summary() const {
        if (lat_main_.empty() && lat_gsc_.empty() && frames_dropped_ == 0) return "";
        auto one = [](const char* name, const std::vector<double>& v) {
            char s[160];
            std::snprintf(s, sizeof s, "%s %zu rows p50/p90/p99/max %.1f/%.1f/%.1f/%.1f ms", name, v.size(), aigp::dl::pct(v, 50),
                          aigp::dl::pct(v, 90), aigp::dl::pct(v, 99), v.empty() ? NAN : *std::max_element(v.begin(), v.end()));
            return std::string(s);
        };
        char tail[200];
        std::snprintf(tail, sizeof tail, "; %ld frames dropped unfused (more than 30 waiting), %ld rows past %.0f ms (0.8 x the window)",
                      frames_dropped_, n_near_window_, 0.8 * oosm_s_ * 1e3);
        return "capture -> fused: " + one("primary", lat_main_) + "; " + one("GSC", lat_gsc_) + tail;
    }

    // the frames that came since the last call, fused (each at its capture time, in capture order), their records published
    std::optional<std::string> fuse_pending(double now, const std::string& phase, long loop_n) {
        std::vector<mf::Frame> frames(frames_.begin(), frames_.end());
        frames_.clear();
        mf::sort_by_capture(frames);           // capture order (fusion_host.hpp): the primary's and GSC's frames arrive interleaved
        mf::PollOut out;
        try {
            out = host_->poll(frames, now, phase, loop_n, det_frames_, det_ms_last_);
        } catch (const std::exception& ex) {
            events_.at(now, "warn", std::string("map fusion: ") + ex.what());
        }
        publish_tilt(now);
        for (const mf::LogRecord& r : out.records) {
            log_pub_->publish(log_record(r.topic, r.values, now));
            if (r.topic == "mapgate") {
                mapgate_pub_->publish(mapgate_msg(r.values, now));
                note_latency(r, now);
            } else if (r.topic == "assoc") {
                assoc_pub_->publish(assoc_msg(r.values, now));
            }
        }
        for (const mf::Event& ev : out.events) events_.at(now, ev.first, ev.second);
        return out.land;
    }

    // The camera's tilt in force (rad, up positive): the file's plus the pad's correction once it is measured. The detectors use it
    // for their attitude vertical (sources.py sync_tilt); the sightings they publish stay at the file's tilt, the host re-tilts them
    void publish_tilt(double now) {
        const double tilt = host_->cfg.camera_tilt_rad + host_->pitch.value_or(0.0);
        if (tilt == tilt_sent_) return;
        tilt_sent_ = tilt;
        std_msgs::msg::Float64 m;
        m.data = tilt;
        tilt_pub_->publish(m);
        char s[120];
        std::snprintf(s, sizeof s, "camera tilt for the detectors' attitude vertical: %+.2f deg (the file's %+.2f)", tilt * 180.0 / M_PI,
                      host_->cfg.camera_tilt_rad * 180.0 / M_PI);
        events_.at(now, "info", s);
    }

    void note_latency(const mf::LogRecord& r, double now) {
        if (r.values.size() < 6 || !std::holds_alternative<double>(r.values[0]) || !std::holds_alternative<std::string>(r.values[1])) return;
        const std::string& status = std::get<std::string>(r.values[1]);
        if (status.rfind("redo:", 0) == 0) return;                 // the row's first record is its fusion
        const double ms = (now - std::get<double>(r.values[0])) * 1e3;
        const bool gsc = std::holds_alternative<std::string>(r.values[5]) && std::get<std::string>(r.values[5]).find("gsc") != std::string::npos;
        std::vector<double>& v = gsc ? lat_gsc_ : lat_main_;
        if (v.size() < 200000) v.push_back(ms);
        if (oosm_s_ > 0.0 && ms > 0.8 * oosm_s_ * 1e3 && ++n_near_window_ == 1)
            events_.at(now, "warn", "estimator: a row reached the fusion " + std::to_string(static_cast<int>(ms)) + " ms after its capture, past 0.8 x "
                                    "the out-of-sequence window");
    }

    // A fresh filter, as eskf15_native's __init__ and reset() configure one, and the estimator on it
    void new_filter() {
        const YAML::Node k = b_["est"]["eskf"];
        e_ = std::make_unique<eskf::Core>();
        eskf::Core& e = *e_;
        const YAML::Node cfg = k["cfg"], o = k["orch"];
        e.cfg.dt_max = cfg["DT_MAX"].as<double>();
        e.cfg.ab_sanity = cfg["AB_SANITY"].as<double>();
        e.cfg.rest_w = cfg["REST_W"].as<double>();
        e.cfg.rest_a = cfg["REST_A"].as<double>();
        e.cfg.rest_hold_s = cfg["REST_HOLD_S"].as<double>();
        e.cfg.rewind_buf_s = cfg["REWIND_BUF_S"].as<double>();
        e.cfg.sigma_zupt = cfg["SIGMA_ZUPT"].as<double>();
        e.cfg.sigma_lvl = cfg["SIGMA_LVL"].as<double>();
        e.cfg.sigma_gb = cfg["SIGMA_GB"].as<double>();
        e.cfg.sigma_ab0 = cfg["SIGMA_AB0"].as<double>();
        e.cfg.chi2_95.clear();
        e.cfg.chi2_999.clear();
        for (const auto& kv : cfg["CHI2_95"]) e.cfg.chi2_95[kv.first.as<long>()] = kv.second.as<double>();
        for (const auto& kv : cfg["CHI2_999"]) e.cfg.chi2_999[kv.first.as<long>()] = kv.second.as<double>();
        e.ocfg.capts_batch = o["CAPTS_BATCH"].as<bool>();
        e.ocfg.g_from_seed = o["G_FROM_SEED"].as<bool>();
        e.ocfg.g_seed_tol = o["G_SEED_TOL"].as<double>();
        e.ocfg.level_fc_min_dt = o["LEVEL_FC_MIN_DT"].as<double>();
        e.ocfg.level_fc_sigma_deg = o["LEVEL_FC_SIGMA_DEG"].as<double>();
        e.ocfg.level_fc_in_flight = !o["LEVEL_FC_IN_FLIGHT"] || o["LEVEL_FC_IN_FLIGHT"].as<bool>();
        e.ocfg.lm_att_couple = o["LM_ATT_COUPLE"].as<double>();
        e.ocfg.r5_honest = o["R5_HONEST_ALONG_GATE"].as<bool>();
        e.ocfg.r5_chi2 = o["R5_ALONG_GATE_CHI2"].as<double>();
        const auto gn = vec3(o["G_NED"]);
        e.ocfg.g_ned0 = eskf::V3(gn[0], gn[1], gn[2]);
        // the one path that read a parameter at call time: from the bundle's snapshot
        const YAML::Node params = b_["params"];
        e.envf = [params](const std::string& name, double dflt) {
            const YAML::Node p = params[name];
            if (p && p["value"] && !p["value"].IsNull()) return p["value"].as<double>();
            return dflt;
        };
        e.print = [this](const std::string& s) { RCLCPP_INFO(get_logger(), "%s", s.c_str()); };
        e.euler_integration = false;               // integration='midpoint'
        e.second_order = true;
        e.spawn_yaw = k["spawn_yaw"].as<double>();
        const auto gs = vec3(k["gyro_scale"]);
        e.set3(e.gyro_scale, eskf::V3(gs[0], gs[1], gs[2]));
        // reset(): spawn on the pad -- p = 0, v = 0, level, yaw = spawn_yaw
        const std::vector<double> sg = vecd(k["P0_sigma"]);
        eskf::M15 P0 = eskf::M15::Zero();
        for (int i = 0; i < 15; ++i) P0(i, i) = sg[static_cast<size_t>(i)] * sg[static_cast<size_t>(i)];
        e.reset_core(eskf::V3::Zero(), eskf::V3::Zero(), eskf::euler_to_quat(0.0, 0.0, e.spawn_yaw), P0);
        e.sigma_a = k["sigma_a"].as<double>();
        e.sigma_w = k["sigma_w"].as<double>();
        e.sigma_aw = k["sigma_aw"].as<double>();
        e.sigma_ww = k["sigma_ww"].as<double>();
        e.sigma_prw = k["sigma_prw"].as<double>();
        e.sigma_prw_z_scale = k["sigma_prw_z_scale"].as<double>();
        e.sigma_aw_z_scale = k["sigma_aw_z_scale"].as<double>();
        e.sigma_ab0_z_scale = k["sigma_ab0_z_scale"].as<double>();
        const auto as = vec3(k["accel_scale"]);
        e.set3(e.accel_scale, eskf::V3(as[0], as[1], as[2]));
        e.dsa_valid = false;
        e.set3(e.g_ned, e.ocfg.g_ned0);
        e.scope = eskf::Core::Scope();
        e.t_reset_us = eskf::TUs::none();
        e.n_stale = 0;
        e.has_g_seed = false;
        est_ = std::make_unique<eskf::est::EstimatorCore>(e, axes_, consts_);
        host_.reset();
        fusion_.reset();
        frames_.clear();
    }

    void start_map(double now) {
        const YAML::Node c = b_["est"];
        std::vector<mf::Gate> gates;
        for (const auto& g : c["gates"]) {
            mf::Gate x;
            x.gate_id = g["gate_id"].as<int>();
            x.label = g["label"].as<std::string>();
            const auto p = vec3(g["p"]), a = vec3(g["axis"]);
            x.p = eskf::V3(p[0], p[1], p[2]);
            x.axis = eskf::V3(a[0], a[1], a[2]);
            gates.push_back(x);
        }
        mf::NoiseCfg nz;
        const YAML::Node n = c["noise"];
        nz.k_r = n["k_r"].as<double>();
        nz.r_floor = n["r_floor"].as<double>();
        nz.k_t = n["k_t"].as<double>();
        nz.t_floor = n["t_floor"].as<double>();
        nz.map_sigma = n["map_sigma"].as<double>();
        nz.bearing_sigma_r = n["bearing_sigma_r"].as<double>();
        nz.bearing_t_scale = n["bearing_t_scale"].as<double>();
        nz.normal_sigma_deg = n["normal_sigma_deg"].as<double>();
        nz.fit_sigma = n["fit_sigma"].as<bool>();
        nz.px_safety = n["px_safety"].as<double>();
        if (n["pose_cov"]) {                       // --gate-map-pose-cov (flight_client/pose_uncertainty.py)
            nz.pose_cov = n["pose_cov"].as<bool>();
            nz.cov_scale = n["cov_scale"].as<double>();
            nz.cov_floor_m = n["cov_floor_m"].as<double>();
            nz.cov_map_sigma = n["cov_map_sigma"].as<double>();
            nz.cov_normal_floor_deg = n["cov_normal_floor_deg"].as<double>();
        }
        // GPN's noise terms (tools/ros2/bundle.py _noise_extra; each key only when on, absent: off as flown)
        if (n["map_hv"] && !n["map_hv"].IsNull()) {   // --gate-map-main-sigma-hv (map_fusion.py Noise.map_hv)
            nz.has_map_hv = true;
            nz.map_h = n["map_hv"][0].as<double>();
            nz.map_v = n["map_hv"][1].as<double>();
        }
        if (n["bearing_t_floor"]) nz.bearing_t_floor = n["bearing_t_floor"].as<double>();
        if (n["floors_by_method"])                  // --gate-map-floors method
            for (const auto& kv : n["floors_by_method"])
                nz.floors_by_method[kv.first.as<std::string>()] = {kv.second[0].as<double>(), kv.second[1].as<double>()};
        if (n["floors_by_prefix"])                  // --gate-map-v3-floors measured: [prefix, [r, t]], longest first
            for (const auto& e : n["floors_by_prefix"])
                nz.floors_by_prefix.push_back({e[0].as<std::string>(), {e[1][0].as<double>(), e[1][1].as<double>()}});
        if (n["row_cov"]) nz.row_cov = n["row_cov"].as<bool>();
        mf::RelocCfg rl;
        const YAML::Node r = c["reloc"];
        rl.tol_m = r["tol_m"].as<double>();
        rl.heading = r["heading"].as<double>();
        rl.window_s = r["window_s"].as<double>();
        rl.drift_mps = r["drift_mps"].as<double>();
        rl.n_snap = r["n_snap"].as<long>();
        rl.prior_k = r["prior_k"].as<double>();
        rl.yaw_from_filter = r["yaw_from_filter"].as<bool>();
        mf::Settings st;
        const YAML::Node s = c["settings"];
        st.att_couple = s["att_couple"].as<double>();
        st.tau_c = s["tau_c"].as<double>();
        st.view_corr = s["view_corr"] && s["view_corr"].as<bool>();
        if (s["view_rho_peak"]) st.view_rho_peak = s["view_rho_peak"].as<double>();
        if (s["view_rho_deg"]) st.view_rho_deg = s["view_rho_deg"].as<double>();
        if (s["view_rho_lnr"]) st.view_rho_lnr = s["view_rho_lnr"].as<double>();
        if (s["view_rho_floor"]) st.view_rho_floor = s["view_rho_floor"].as<double>();
        if (s["view_rho_cross"]) st.view_rho_cross = s["view_rho_cross"].as<double>();
        if (s["view_rho_pp"]) st.view_rho_pp = s["view_rho_pp"].as<double>();
        if (s["view_rho_partial"]) st.view_rho_partial = s["view_rho_partial"].as<double>();
        st.assoc_conf = s["assoc_conf"].as<double>();
        st.assoc_margin = s["assoc_margin"].as<double>();
        st.assoc_normal_deg = s["assoc_normal_deg"].as<double>();
        st.bearing_margin = s["bearing_margin"].as<double>();
        st.normal_tilt_max_deg = s["normal_tilt_max_deg"].as<double>();
        st.lost_sigma_m = s["lost_sigma_m"].as<double>();
        st.joint = s["joint"].as<bool>();
        st.bearing_only = s["bearing_only"].as<bool>();
        st.snap = s["snap"].as<bool>();
        st.sigma_p0 = s["sigma_p0"].as<double>();
        st.sigma_v0 = s["sigma_v0"].as<double>();
        st.max_cands = s["max_cands"].as<long>();
        st.max_joint = s["max_joint"].as<long>();
        st.normal_max_range_m = s["normal_max_range_m"].as<double>();
        st.sigma_y0 = s["sigma_y0"].as<double>();
        if (s["bearing_range_ratio"]) st.bearing_range_ratio = s["bearing_range_ratio"].as<double>();
        // GPN's switches (bundle.py _settings_extra = seqlib.map_noise.map_kwargs; each key only when on, absent: off)
        if (s["near_field_m"]) st.near_field_m = s["near_field_m"].as<double>();
        if (s["point"]) {                           // --gate-map-point (map_fusion.py POINTS)
            const std::string p = s["point"].as<std::string>();
            if (p != "as_is" && p != "mid") throw std::runtime_error("estimator: settings.point '" + p + "': as_is or mid");
            st.point_mid = p == "mid";
        }
        if (s["map_states"]) st.map_states = s["map_states"].as<bool>();
        if (s["capture_epochs"]) st.capture_epochs = s["capture_epochs"].as<bool>();
        if (s["oosm_s"]) st.oosm_s = s["oosm_s"].as<double>();       // --gate-map-oosm-s (out-of-sequence fusion)
        if (st.oosm_s > 0.0 && !st.capture_epochs) throw std::runtime_error("estimator: settings.oosm_s needs capture_epochs");
        if (s["partial"]) st.partial = s["partial"].as<bool>();
        if (s["partial_floor_m"]) st.partial_floor_m = s["partial_floor_m"].as<double>();
        if (s["partial_map_sigma"]) st.partial_map_sigma = s["partial_map_sigma"].as<double>();
        if (s["stack_margin"]) st.stack_margin = s["stack_margin"].as<double>();
        if (s["alias_consider"]) st.alias_consider = s["alias_consider"].as<bool>();
        if (s["stack_kind_assoc"]) st.stack_kind_assoc = s["stack_kind_assoc"].as<bool>();
        if (s["partial_tau_s"]) st.partial_tau_s = s["partial_tau_s"].as<double>();
        if (s["partial_corr_tau_s"]) st.partial_corr_tau_s = s["partial_corr_tau_s"].as<double>();
        if (s["partial_corr_eta"]) st.partial_corr_eta = s["partial_corr_eta"].as<double>();
        if (s["partial_corr_consider"]) st.partial_corr_consider = s["partial_corr_consider"].as<bool>();
        if (s["map_sigma_hv"] && !s["map_sigma_hv"].IsNull()) {
            st.has_map_sigma_hv = true;
            st.map_sigma_h = s["map_sigma_hv"][0].as<double>();
            st.map_sigma_v = s["map_sigma_hv"][1].as<double>();
        }
        // the lost exit (bundle.py _settings_extra: --gate-map-lost-exit-frames / -margin; absent: off, the latch)
        if (s["lost_exit_frames"]) st.lost_exit_frames = s["lost_exit_frames"].as<long>();
        if (s["lost_exit_margin"]) st.lost_exit_margin = s["lost_exit_margin"].as<double>();
        if (st.lost_exit_frames < 0 || !(st.lost_exit_margin > 0.0))
            throw std::runtime_error("estimator: settings.lost_exit_frames >= 0 and lost_exit_margin > 0");
        if (s["partial_corr_map"]) {
            const std::string cm = s["partial_corr_map"].as<std::string>();
            if (cm == "iso") st.partial_corr_map = 0;
            else if (cm == "white") st.partial_corr_map = 1;
            else if (cm == "bias") st.partial_corr_map = 2;
            else throw std::runtime_error("estimator: settings.partial_corr_map '" + cm + "': iso, white or bias");
        }
        const auto co = vec3(c["cam_offset"]);
        fusion_ = std::make_unique<mf::MapFusion>(gates, nz, rl, st, eskf::V3(co[0], co[1], co[2]));
        mf::HostCfg hc;
        const YAML::Node h = c["host"];
        hc.init_gate = h["init_gate"].as<std::string>();
        hc.camera_pitch_pad = h["camera_pitch_pad"].as<bool>();
        hc.no_start_pose_check = h["no_start_pose_check"].as<bool>();
        hc.reloc_snap = h["reloc_snap"].as<bool>();
        hc.pad_pitch_frames = h["pad_pitch_frames"].as<long>();
        hc.gate_latch_k = h["gate_latch_k"].as<long>();
        hc.pad_pitch_max_deg = h["pad_pitch_max_deg"].as<double>();
        hc.pad_pitch_iqr_deg = h["pad_pitch_iqr_deg"].as<double>();
        if (h["pad_pitch_mount_deg"]) hc.pad_pitch_mount_deg = h["pad_pitch_mount_deg"].as<double>();
        if (h["pad_tilt_planned_deg"]) {
            hc.has_planned_tilt = true;
            hc.pad_tilt_planned_deg = h["pad_tilt_planned_deg"].as<double>();
            hc.pad_tilt_tol_deg = h["pad_tilt_tol_deg"].as<double>();
            hc.pad_tilt_step_deg = h["pad_tilt_step_deg"].as<double>();
            hc.pad_tilt_lo_deg = h["pad_tilt_lo_deg"].as<double>();
            hc.pad_tilt_hi_deg = h["pad_tilt_hi_deg"].as<double>();
            hc.pad_tilt_pattern = h["pad_tilt_pattern"].as<std::string>();
        }
        hc.pad_camera_height = h["pad_camera_height"].as<double>();
        hc.camera_tilt_rad = h["camera_tilt_rad"].as<double>();
        hc.start_max_back_m = h["start_max_back_m"].as<double>();
        hc.start_max_ne_m = h["start_max_ne_m"].as<double>();
        hc.start_max_d_m = h["start_max_d_m"].as<double>();
        hc.start_max_heading_deg = h["start_max_heading_deg"].as<double>();
        hc.gate_lost_s = h["gate_lost_s"].as<double>();
        if (h["pad_max_range_m"]) hc.pad_max_range_m = h["pad_max_range_m"].as<double>();
        if (h["pad_max_reproj_px"]) hc.pad_max_reproj_px = h["pad_max_reproj_px"].as<double>();
        host_ = std::make_unique<mf::FusionHost>(hc, fusion_.get(), e_.get());
        host_->clock = [this] { return clock_.now(); };
        host_->start(now);
        publish_tilt(now);
        frames_.clear();
        events_.at(now, "info", "map fusion: " + std::to_string(gates.size()) + " openings, from the pad; no takeoff before " +
                                    std::to_string(hc.gate_latch_k) + " fixes");
    }

    void on_imu(aigp_msgs::msg::ImuSample::SharedPtr m) {
        std::lock_guard<std::mutex> lk(mu_);
        const double t_reply = time_of(m->header.stamp);
        const double t = t_reply - imu_lag_s_;    // ESKF15_IMU_LAG_S: when the FC sampled it (the core applies it too)
        bool predicted = false;
        std::optional<eskf::est::EstRecord> rec = est_->on_imu(
            t_reply, {static_cast<double>(m->acc_counts[0]), static_cast<double>(m->acc_counts[1]), static_cast<double>(m->acc_counts[2])},
            {static_cast<double>(m->gyro_counts[0]), static_cast<double>(m->gyro_counts[1]), static_cast<double>(m->gyro_counts[2])},
            predicted);
        publish_state(t);
        if (rec) {
            std::vector<aigplog::Value> v;
            for (int i = 0; i < 19; ++i) {
                if (i == 10 || i == 11) v.emplace_back(static_cast<int64_t>(rec->v[i]));
                else v.emplace_back(rec->v[i]);
            }
            log_pub_->publish(log_record("est", v, t));
        }
    }

    void on_att(aigp_msgs::msg::FcAttitude::SharedPtr m) {
        std::lock_guard<std::mutex> lk(mu_);
        est_->on_attitude(time_of(m->header.stamp), m->roll_deg, m->pitch_deg);
    }

    void on_sightings(aigp_msgs::msg::SightingArray::SharedPtr m) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!host_) return;                        // no gate source before the engage: frames from before it are not fused
        mf::Frame f;
        f.t_cap = time_of(m->header.stamp);
        f.det_ms = m->det_ms;
        if (m->has_level_rp) f.level_rp = std::array<double, 2>{m->level_rp[0], m->level_rp[1]};
        for (const auto& s : m->sightings) {
            // a rank-k partial row (Sighting.part_k > 0, GSC): never fused as a full fix. Without settings.partial
            // (--gate-map-partial) the fusion takes none, so it is dropped and counted; with it, it is the sighting's
            // map_fusion.Partial (MapFusion's partial update)
            if (s.part_k != 0 && !(fusion_ && fusion_->st.partial)) {
                if (++partials_dropped_ == 1)
                    RCLCPP_WARN(get_logger(), "estimator: a partial row (part_k %d, %s) dropped: no --gate-map-partial",
                                s.part_k, s.method.c_str());
                continue;
            }
            if (s.part_k < 0 || s.part_k > 3) {
                if (++partials_dropped_ == 1)
                    RCLCPP_WARN(get_logger(), "estimator: a row with part_k %d (%s) dropped: 0..3", s.part_k, s.method.c_str());
                continue;
            }
            mf::Sighting x;
            if (s.part_k > 0) {                    // U 3 x k column-major (column j at 3j..3j+2), R k x k row-major
                const int k = s.part_k;
                x.has_partial = true;
                x.part_U = eskf::MatX(3, k);
                x.part_R = eskf::MatX(k, k);
                for (int j = 0; j < k; ++j)
                    for (int i = 0; i < 3; ++i) x.part_U(i, j) = s.part_u[3 * j + i];
                for (int i = 0; i < k; ++i)
                    for (int j = 0; j < k; ++j) x.part_R(i, j) = s.part_r[k * i + j];
                if (!x.part_U.allFinite() || !x.part_R.allFinite()) {      // of a rank-3 row the fusion's eigh throws, and the rest of this poll is lost
                    if (++partials_dropped_ == 1)
                        RCLCPP_WARN(get_logger(), "estimator: a partial row (%s) with a number that is not finite dropped", s.method.c_str());
                    continue;
                }
                x.part_alias = s.part_alias;
                x.part_member = s.part_alias ? std::string() : s.part_member;
            }
            x.t_cap = s.t_cap;
            x.frame = s.frame;
            x.det = s.det;
            x.pos_body = eskf::V3(s.pos_body[0], s.pos_body[1], s.pos_body[2]);
            x.has_normal = s.has_normal;
            if (s.has_normal) x.normal_body = eskf::V3(s.normal_body[0], s.normal_body[1], s.normal_body[2]);
            x.range_trusted = s.range_trusted;
            x.has_range_sigma = std::isfinite(s.range_sigma_m);
            x.range_sigma_m = x.has_range_sigma ? s.range_sigma_m : 0.0;
            x.reproj_px = s.reproj_px;
            x.area_px = s.area_px;
            x.method = s.method;
            x.opening_center = s.opening_center;
            x.has_cov = s.has_cov;                 // the measured covariance, when the detector made one
            if (s.has_cov)
                for (int i = 0; i < 9; ++i) x.cov[i] = s.pos_cov[i];
            x.has_normal_sigma = s.has_cov && std::isfinite(s.normal_sigma);
            x.normal_sigma = x.has_normal_sigma ? s.normal_sigma : 0.0;
            // the point the fix measures (map_fusion.point_of): read only by --gate-map-point mid's to_mid_plane
            x.mid = mf::solves_mid_plane(x.method, x.has_partial);
            f.ss.push_back(std::move(x));
        }
        ++det_frames_;
        det_ms_last_ = m->det_ms;
        frames_.push_back(std::move(f));
        while (frames_.size() > 30) {
            frames_.pop_front();
            if (++frames_dropped_ == 1) RCLCPP_WARN(get_logger(), "estimator: a sighting frame dropped unfused (more than 30 waiting for the tick)");
        }
        if (fuse_on_arrival_) fuse_pending(clock_.now(), "", -1);   // no phase, no loop: the tick keeps the lost-fix rule and the assoc record
    }

    // The control tick: the pad ZUPT's flag, then the fusion of the frames that came since
    void on_tick(aigp_msgs::msg::SequencerStatus::SharedPtr m) {
        std::lock_guard<std::mutex> lk(mu_);
        const double now = time_of(m->header.stamp);
        est_->on_pad = m->on_pad;
        aigp_msgs::msg::FusionStatus fs;
        fs.header = header(now);
        fs.loop_n = m->loop_n;
        if (host_) {
            const std::optional<std::string> land = fuse_pending(now, m->phase, m->loop_n);
            fs.has_map = true;
            fs.pitch_pending = !host_->pitch.has_value();
            fs.pitch_t0 = host_->pitch_t0;
            fs.n_pitch_frames = static_cast<int32_t>(host_->pitch_ds.size());
            fs.pitch_gate = host_->pitch_gate;
            fs.start_refused = host_->start_refused;
            fs.map_init_set = host_->map_init_set;
            fs.map_t0 = host_->map_t0;
            fs.map_lost_s = fusion_->lost_s(now);
            fs.map_n_accepted = fusion_->n_accepted;
            fs.map_n_offered = fusion_->n_offered;
            if (land) fs.land = *land;
            if (host_->pad_pitch_rec) {
                const mf::PadPitch& p = *host_->pad_pitch_rec;
                fs.pad_pitch_json = "{\"delta_deg\": " + pyfmt::repr(p.delta_deg) + ", \"tilt_deg\": " + pyfmt::repr(p.tilt_deg) +
                                    ", \"file_deg\": " + pyfmt::repr(p.file_deg) + ", \"iqr_deg\": " + pyfmt::repr(p.iqr_deg) +
                                    ", \"n\": " + std::to_string(p.n) + ", \"range_m\": " + pyfmt::repr(p.range_m) +
                                    ", \"gate\": " + pyfmt::json_str(p.gate) + ", \"ok\": " + (p.ok ? "true" : "false") + "}";
            }
        }
        fusion_pub_->publish(fs);
    }

    void on_cmd(aigp_msgs::msg::EstimatorCommand::SharedPtr m) {
        std::lock_guard<std::mutex> lk(mu_);
        using C = aigp_msgs::msg::EstimatorCommand;
        if (m->kind == C::START_MAP) {
            if (gate_map_) start_map(m->now);
        } else if (m->kind == C::START_LOST) {
            if (host_) {
                auto ev = host_->start_lost();
                if (ev) events_.at(m->now, ev->first, ev->second);
            }
        } else if (m->kind == C::PITCH_FROM_FILE) {
            if (host_) host_->pitch_from_file();
        } else if (m->kind == C::SET_ARMED) {
            est_->set_armed();
        }
    }

    void rest_window(const std::shared_ptr<aigp_msgs::srv::RestWindow::Request> req,
                     std::shared_ptr<aigp_msgs::srv::RestWindow::Response> res) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (req->reset) new_filter();
            est_->rest_begin();
        }
        clock_.sleep(req->seconds);
        std::lock_guard<std::mutex> lk(mu_);
        rest_ = est_->rest_end();
        res->n = rest_.n;
        if (rest_.n > 0) {
            res->a_norm = rest_.a_norm;
            res->a_std = rest_.a_std;
            res->w_mean = {rest_.w_mean(0), rest_.w_mean(1), rest_.w_mean(2)};
        }
    }

    void seed(const std::shared_ptr<aigp_msgs::srv::Seed::Request> req, std::shared_ptr<aigp_msgs::srv::Seed::Response> res) {
        std::lock_guard<std::mutex> lk(mu_);
        if (rest_.n <= 0) {
            res->ok = false;
            return;
        }
        res->resid = est_->seed(rest_.a_mean, &rest_.w_samples, req->spawn_yaw_rad);
        res->has_g_seed = e_->has_g_seed;
        res->g_seed = e_->g_seed;
        res->ok = true;
    }

    void publish_state(double t) {
        aigp_msgs::msg::EstimatorState s;
        s.header = header(t, FRAME_WORLD);
        auto [p, v, eul, sig_p] = est_->pose();
        const eskf::Core& e = *e_;
        const eskf::V4 q = e.getq();
        const eskf::V3 w = e.get3(e.w_body), ab = e.get3(e.ab), wb = e.get3(e.wb);
        const auto P = e.Pm();
        s.p = {p(0), p(1), p(2)};
        s.v = {v(0), v(1), v(2)};
        s.q = {q(0), q(1), q(2), q(3)};
        s.rpy = {eul(0), eul(1), eul(2)};
        s.w_body = {w(0), w(1), w(2)};
        s.acc_bias = {ab(0), ab(1), ab(2)};
        s.gyro_bias = {wb(0), wb(1), wb(2)};
        s.sigma_p = sig_p;
        if (truth_) {                          // state_source:=truth: the simulator's state, the filter's sigmas
            filter_pub_->publish(s);           // the filter's own, before the override (rung:=shadow measures it)
            s.p = truth_->p;
            s.v = truth_->v;
            s.q = truth_->q;
            s.rpy = truth_->rpy;
            s.w_body = truth_->w_body;
        }
        s.sigma_v = std::sqrt(std::max(P(3, 3) + P(4, 4) + P(5, 5), 0.0));
        s.sigma_h = eskf::py_hypot(std::sqrt(P(0, 0)), std::sqrt(P(1, 1)));
        s.at_rest = e.at_rest;
        s.armed = e.armed;
        s.predict_enabled = est_->predict_enabled;
        s.n_pad_zupt = est_->n_pad_zupt;
        auto mot = est_->motion(t, 0.5);
        s.has_motion = mot.has_value();
        if (mot) {
            s.motion_w_dps = mot->first;
            s.motion_a_mps2 = mot->second;
        }
        state_pub_->publish(s);
    }

    static aigp_msgs::msg::MapGateResult mapgate_msg(const std::vector<aigplog::Value>& v, double now) {
        aigp_msgs::msg::MapGateResult m;
        m.header = header(now);
        auto d = [&v](size_t i) { return std::get<double>(v[i]); };
        auto n = [&v](size_t i) { return std::get<int64_t>(v[i]); };
        auto s = [&v](size_t i) { return std::get<std::string>(v[i]); };
        m.t_cap = d(0);
        m.status = s(1);
        m.gate = s(2);
        m.accepted = n(3) != 0;
        m.bearing = n(4) != 0;
        m.method = s(5);
        m.range_m = d(6);
        m.az_deg = d(7);
        m.el_deg = d(8);
        m.reproj_px = d(9);
        m.nis = d(10);
        m.nis_f = d(11);
        m.deweight = d(12);
        m.sig_h = d(13);
        m.n_hyp = static_cast<int32_t>(n(14));
        m.reloc = n(15) != 0;
        m.det_ms = d(16);
        m.offer_ms = d(17);
        m.n = {d(18), d(19), d(20)};
        return m;
    }

    static aigp_msgs::msg::AssocStatus assoc_msg(const std::vector<aigplog::Value>& v, double now) {
        aigp_msgs::msg::AssocStatus m;
        m.header = header(now);
        auto d = [&v](size_t i) { return std::get<double>(v[i]); };
        auto n = [&v](size_t i) { return std::get<int64_t>(v[i]); };
        m.n_offered = n(0);
        m.n_accepted = n(1);
        m.n_bearing = n(2);
        m.n_reloc = n(3);
        m.lost_s = d(4);
        m.sig_h = d(5);
        m.n_hyp = static_cast<int32_t>(n(6));
        m.det_frames = n(7);
        m.det_ms = d(8);
        return m;
    }

    SessionClock clock_;
    EventPub events_;
    YAML::Node b_;
    eskf::M3 axes_;
    eskf::est::Consts consts_;
    bool gate_map_ = false;
    double imu_lag_s_ = 0.0;
    double tilt_sent_ = NAN;
    std::mutex mu_;
    std::unique_ptr<eskf::Core> e_;
    std::unique_ptr<eskf::est::EstimatorCore> est_;
    std::unique_ptr<mf::MapFusion> fusion_;
    std::unique_ptr<mf::FusionHost> host_;
    std::deque<mf::Frame> frames_;
    bool fuse_on_arrival_ = false;
    double deadline_ms_ = 0.0, oosm_s_ = 0.0, need_ms_ = 0.0;
    long frames_dropped_ = 0, n_near_window_ = 0;
    std::vector<double> lat_main_, lat_gsc_;      // capture -> fused, ms, a row
    long det_frames_ = 0;
    long partials_dropped_ = 0;              // Sighting.part_k > 0 rows refused (no --gate-map-partial, a bad k, a number not finite)
    double det_ms_last_ = 0.0;
    eskf::est::RestStats rest_;

    rclcpp::CallbackGroup::SharedPtr data_group_, srv_group_;
    rclcpp::Publisher<aigp_msgs::msg::EstimatorState>::SharedPtr state_pub_, filter_pub_;
    rclcpp::Publisher<aigp_msgs::msg::FusionStatus>::SharedPtr fusion_pub_;
    rclcpp::Publisher<aigp_msgs::msg::MapGateResult>::SharedPtr mapgate_pub_;
    rclcpp::Publisher<aigp_msgs::msg::AssocStatus>::SharedPtr assoc_pub_;
    rclcpp::Publisher<aigp_msgs::msg::LogRecord>::SharedPtr log_pub_;
    rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr tilt_pub_;
    rclcpp::Subscription<aigp_msgs::msg::ImuSample>::SharedPtr imu_sub_;
    rclcpp::Subscription<aigp_msgs::msg::FcAttitude>::SharedPtr att_sub_;
    rclcpp::Subscription<aigp_msgs::msg::SightingArray>::SharedPtr sight_sub_;
    rclcpp::Subscription<aigp_msgs::msg::SequencerStatus>::SharedPtr seq_sub_;
    rclcpp::Subscription<aigp_msgs::msg::EstimatorCommand>::SharedPtr cmd_sub_;
    rclcpp::Subscription<aigp_msgs::msg::EstimatorState>::SharedPtr truth_sub_;
    std::string state_source_ = "filter";
    std::optional<aigp_msgs::msg::EstimatorState> truth_;
    rclcpp::Service<aigp_msgs::srv::RestWindow>::SharedPtr rest_srv_;
    rclcpp::Service<aigp_msgs::srv::Seed>::SharedPtr seed_srv_;
};

int main(int argc, char** argv) {
    aigp::init(argc, argv);
    auto node = std::make_shared<EstimatorNode>();
    rclcpp::executors::MultiThreadedExecutor ex(rclcpp::ExecutorOptions(), 3);
    ex.add_node(node);
    ex.spin();
    rclcpp::shutdown();
    return 0;
}
