// gate_detector_node -- the gate detector as a node (module 3 of the design): an image in, the
// frame's sightings out. It wraps gv2::FrameDriver (native/detector_v2/frame_driver.hpp): the
// flown detector's whole frame in C++ -- v2's segmentation, corners and verdict, the classical
// stage on the same red mask, the publish gate (DET_VERIFIED_ONLY), the localize filter, the
// merge and the far bound -- and map_fusion's sighting of each published observation. It is
// what onboard/vision_proc.py's worker process did in map mode, without the process, the pipe
// or Python.
//
//   in    /camera/image       bgr8, header.stamp = the capture time. Best effort, the newest only:
//                             while a frame is measured the ones behind it are dropped.
//         /fc/attitude        the FC's roll and pitch, interpolated to the capture time: what
//                             levels the sighting's normal in the fusion (start_sequence.attitude_at)
//         /est/state          the ESKF's roll and pitch at the capture time, where --att-source is not fc:
//                             for the upright test only, never sent on (the fusion levels with its own rewound
//                             attitude, level_rp unset); with DET_RS_CORRECT, the frame's motion hint (below)
//   out   /vision/sightings   aigp_msgs/SightingArray, header.stamp = the capture time plus the
//                             bundle's cam_dt_s; one per measured frame, empty ones included
//         /seq/events         the camera model it loaded, what screens its output, its errors
//
// `hold_s` (the simulator's, default 0: off): each frame's sightings held until capture + hold_s on the graph's
// clock, published at once if later. Under the lockstep simulator the detector's wall time shrinks with the pace,
// so the latency is set instead: gazebo.launch.py lockstep:=true holds 0.10 s, the board's capture to fused
// (0185: 113 ms median) less the fusion tick's wait (docs/architecture/timing.md).
//
// DET_RS_CORRECT (2026-10-14): the frame's gv2::MotionHint, as onboard/seqlib/motion_hint.py
// makes it on the board -- the bias-corrected body rate averaged over the readout window
// [t_cap - R/2, t_cap + R/2] at five instants, and the CG's velocity in the body at t_cap -- from the
// ESKF's own record (/est/state w_body, v, q; a ring of the last 2 s, interpolated linearly). The
// board takes the FC's gyro less the ESKF's bias, which is what w_body is; a window past the newest
// record by more than 50 ms, or before the ring, gets no hint (the frame published uncorrected).
//
// Hard spot 2 of the design: the estimator fuses each frame at its own capture time (the rewind),
// so this node only stamps and publishes; it never touches the filter.
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <functional>
#include <deque>
#include <mutex>
#include <optional>

#include <sensor_msgs/msg/image.hpp>
#include <std_msgs/msg/float64.hpp>
#include <std_msgs/msg/string.hpp>

#include "aigp_msgs/msg/estimator_state.hpp"
#include "aigp_msgs/msg/fc_attitude.hpp"
#include "aigp_msgs/msg/sighting_array.hpp"
#include "aigp_nodes/common.hpp"
#include "detector_v2/cuda/mask_cuda.hpp"
#include "detector_v2/frame_driver_load.hpp"
#include "detector_v2/gate_v2_core.hpp"
#include "detector_v2/threads_v2.hpp"
#include <fstream>
#include <thread>
#ifdef AIGP_WITH_ML
#include <algorithm>
#include <fstream>

#include <ament_index_cpp/get_package_share_directory.hpp>

#include "detector_v2/net_stage.hpp"
#include "gate_net/learned_driver.hpp"
#include "aigp_nodes/ml_setup.hpp"
#endif

using namespace aigp;

class GateDetectorNode : public rclcpp::Node {
   public:
    explicit GateDetectorNode(const rclcpp::NodeOptions& options = rclcpp::NodeOptions()) : Node("gate_detector", options), clock_(*this), events_(*this, clock_) {
        const YAML::Node b = load_bundle(*this);
        bp_ = std::make_unique<aigp::BundleParams>(*this, b);
        const YAML::Node v = b["vision"];
        if (!v) throw std::runtime_error("gate_detector: the bundle has no `vision` section (--gate-source camera)");
        if (!v["map_mode"].as<bool>())
            throw std::runtime_error("gate_detector: the single gate's anchor (no --gate-map) is not in the ROS graph");
        cam_dt_s_ = v["cam_dt_s"].as<double>();
        att_fc_ = v["att_source_fc"].as<bool>();
        const YAML::Node d = v["detector"];
        gv2::DriverConfig dc = gv2_load::driver_config_from(YamlAcc(d));
        // V3's speed switches (launch v3_cuda:= / v3_classical_thread:=, recorded in the bundle's launch_settings): the fast path
        // (gv2::v3_fast(): the GPU stages, the fixed-size solves, run-length components; judged on the works bar, docs/runbooks/fly-v3.md
        // "V3 on the GPU") and the classical stage on its own thread (byte-identical); false/false is the exact CPU-only serial path.
        dc.v3_cuda = bp_->get<bool>("v3_cuda", true);   // default true since 2026-11-17 (the fast path)
        dc.classical_thread = bp_->get<bool>("v3_classical_thread", true);
        // v3_cuda:=true runs V3's GPU stages or nothing (Neel 2026-11-17): a stub build, no device, or the bundle's own GPU switch
        // off refuses the node here, loudly, instead of running V3 on the CPU
        if (dc.v3_cuda && d["mode"].as<std::string>() != "learned") {
            if (!dc.gpu)
                throw std::runtime_error("gate_detector: v3_cuda:=true but the bundle's vision.detector.gpu is false (DET_V2_GPU=0); "
                                         "launch with v3_cuda:=false or make the bundle with the GPU allowed");
            const std::string gerr = gv2::v3_cuda_startup_error(true);
            if (!gerr.empty()) {
                RCLCPP_FATAL(get_logger(), "gate detector: %s", gerr.c_str());
                throw std::runtime_error("gate_detector: " + gerr);
            }
        }
        RCLCPP_INFO(get_logger(), "gate detector: V3 GPU built: %s; v3_cuda active: %s; V3 pool threads %d (%s, %u hardware threads)",
                    gv2::gpu::built() ? "yes" : "no", dc.v3_cuda ? "yes" : "no", gv2::WorkPool::resolve(dc.detect.speed.threads),
                    dc.detect.speed.threads < 0 ? "auto: min(4, hardware - 2)" : "the bundle's", std::thread::hardware_concurrency());
        rs_correct_ = dc.rs_correct;
        rs_readout_s_ = dc.rs_readout_s;
        if (d["mode"].as<std::string>() == "learned") {
#ifdef AIGP_WITH_ML
            setup_ml(d, dc);
            rs_correct_ = false;                   // the learned frame has no rolling-shutter move (DET_RS_CORRECT is the V1pV2 driver's)
#else
            throw std::runtime_error("gate_detector: --gate-detector learned runs in ml_detector_node (the TensorRT build of this node); "
                                     "gazebo.launch.py / replay.launch.py detector:=learned start it");
#endif
        } else {
            driver_ = std::make_unique<gv2::FrameDriver>(dc);
            partial_level_ = dc.frame.partial_level_max_tilt_deg > 0.0;
            RCLCPP_INFO(get_logger(), "gate detector: %s; classical stage on %s", gv2::v3_cuda_status().c_str(),
                        dc.classical_thread ? "its own thread (v3_classical_thread)" : "the frame's thread");
        }
        publish_cuda_status(dc, d["mode"].as<std::string>() == "learned");
        for (const auto& line : d["info"]) info_.push_back(line.as<std::string>());
        // --gate-upright (flight_client/gate_upright.py): `body` (the flown tests, no Upright) or `level`
        // (each frame's vertical from its level_rp); an unknown name refuses the node here
        upright_ = d["upright"] ? d["upright"].as<std::string>() : std::string("body");
        if (upright_ != "body" && upright_ != "level")
            throw std::runtime_error("gate_detector: unknown --gate-upright '" + upright_ + "' (body, level)");
        camera_tilt_rad_ = d["camera_tilt_rad"] ? d["camera_tilt_rad"].as<double>() : 0.0;

        pub_ = create_publisher<aigp_msgs::msg::SightingArray>("/vision/sightings", qos_sightings());
        hold_s_ = bp_->get<double>("hold_s", 0.0);
        // frame_deadline_ms (launch frame_deadline_ms:=, default 33.3; 0 off; native/common/frame_deadline.hpp): the frame is done
        // within this of its pick-up here. It caps V3's / the net stage's observe budgets (the largest candidate always goes out);
        // an overrun (an uncuttable part, or the first candidate alone) is counted, never an error
        deadline_ms_ = bp_->get<double>("frame_deadline_ms", 33.3);
        if (!std::isfinite(deadline_ms_) || deadline_ms_ < 0.0)
            throw std::runtime_error("gate_detector: frame_deadline_ms must be 0 (off) or a positive number of ms");
        det_stats_path_ = declare_parameter<std::string>("det_stats", "");
        events_("node_params", bp_->json());
        // the frames in one group, the attitude in another: the attitude keeps arriving while
        // a frame is measured
        image_group_ = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
        att_group_ = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
        rclcpp::SubscriptionOptions io, ao;
        io.callback_group = image_group_;
        io.use_intra_process_comm = rclcpp::IntraProcessSetting::Enable;      // vision_node: the source is in this process
        ao.callback_group = att_group_;
        image_sub_ = create_subscription<sensor_msgs::msg::Image>(
            "/camera/image", qos_image(), [this](sensor_msgs::msg::Image::ConstSharedPtr m) { on_image(*m); }, io);
        att_sub_ = create_subscription<aigp_msgs::msg::FcAttitude>(
            "/fc/attitude", qos_sensor(), [this](aigp_msgs::msg::FcAttitude::SharedPtr m) {
                std::lock_guard<std::mutex> lk(mu_);
                att_.push_back({time_of(m->header.stamp), m->roll_deg, m->pitch_deg});
                while (att_.size() > 64) att_.pop_front();
            }, ao);
        tilt_sub_ = create_subscription<std_msgs::msg::Float64>(
            "/est/camera_tilt", qos_status_latched(), [this](std_msgs::msg::Float64::SharedPtr m) { camera_tilt_rad_ = m->data; }, ao);
        if (hold_s_ > 0.0)
            hold_timer_ = create_wall_timer(std::chrono::milliseconds(1), [this] { release(clock_.now()); }, att_group_);
        est_sub_ = create_subscription<aigp_msgs::msg::EstimatorState>(
            "/est/state", qos_latest(), [this](aigp_msgs::msg::EstimatorState::SharedPtr m) {
                std::lock_guard<std::mutex> lk(mu_);
                const double te = time_of(m->header.stamp);      // the ESKF's quaternion ring (singularity-free across 90/180 deg)
                if (est_att_.empty() || te > est_att_.back().t)
                    est_att_.push_back({te, {m->q[0], m->q[1], m->q[2], m->q[3]}});
                while (est_att_.size() > 512) est_att_.pop_front();
                if (rs_correct_) {
                    Est e{time_of(m->header.stamp), {m->w_body[0], m->w_body[1], m->w_body[2]}, {m->v[0], m->v[1], m->v[2]},
                          {m->q[0], m->q[1], m->q[2], m->q[3]}};
                    if (est_.empty() || e.t > est_.back().t) est_.push_back(e);
                    while (!est_.empty() && est_.back().t - est_.front().t > 2.0) est_.pop_front();
                }
            }, ao);
        RCLCPP_INFO(get_logger(), "gate detector: mode %s, cam_dt %.1f ms, attitude from %s, %s", d["mode"].as<std::string>().c_str(),
                    cam_dt_s_ * 1e3, att_fc_ ? "the FC" : "the ESKF",
                    rs_correct_ ? ("DET_RS_CORRECT on (readout " + std::to_string(rs_readout_s_ * 1e3) + " ms, the hint from /est/state)").c_str()
                                : "DET_RS_CORRECT off");
    }

    // ml_gsc_node (one process with GSC): called with each frame's sightings right after they are published, on the detector's thread
    // (GSC's cascade rule reads them in process instead of from /vision/sightings). Unset elsewhere.
    std::function<void(const aigp_msgs::msg::SightingArray&)> on_publish;

    // the counts and timings at exit (ml_stats:= FILE): frames the node measured, rows it published, per-stage ms (mean / p50 / p95 / max)
    ~GateDetectorNode() override {
        RCLCPP_INFO(get_logger(), "gate detector: %ld frames measured, %ld sightings, %ld errors, v3_gpu_errors %ld%s%s", n_frames_, n_sightings_,
                    n_errors_, v3_gpu_errors_, v3_gpu_last_error_.empty() ? "" : ", last_error: ", v3_gpu_last_error_.c_str());
        RCLCPP_INFO(get_logger(), "gate detector: %s", deadline_summary().c_str());
        if (!det_stats_path_.empty()) {
            std::ofstream f(det_stats_path_);
            f << "{\"frames\": " << n_frames_ << ", \"sightings\": " << n_sightings_ << ", \"errors\": " << n_errors_ << ", \"deadline\": "
              << deadline_json() << "}\n";
        }
#ifdef AIGP_WITH_ML
        if (ml_ && !ml_->stats_path.empty()) {
            auto q = [](std::vector<double> v, double p) {
                if (v.empty()) return 0.0;
                std::sort(v.begin(), v.end());
                return v[static_cast<size_t>(p * static_cast<double>(v.size() - 1) + 0.5)];
            };
            auto mean = [](const std::vector<double>& v) {
                double s = 0;
                for (double x : v) s += x;
                return v.empty() ? 0.0 : s / static_cast<double>(v.size());
            };
            std::ofstream f(ml_->stats_path);
            f << "{\"frames\": " << n_frames_ << ", \"sightings\": " << n_sightings_ << ", \"errors\": " << n_errors_ << ", \"engine\": \"" << ml_->engine << "\""
              << ", \"net_rows\": " << ml_->net->rows() << ", \"topk_saturated\": " << ml_->n_topk_saturated
              << ", \"cuda_graph\": " << (ml_->net->runner().cuda_graph() ? 1 : 0) << ", \"cuda_graph_active\": " << (ml_->net->runner().graph_active() ? 1 : 0)
              << ", \"cuda_graph_runs\": " << ml_->net->runner().graph_runs() << ", \"cuda_plain_runs\": " << ml_->net->runner().plain_runs()
              << ", \"deadline\": " << deadline_json() << ", \"refine\": {\"attempted\": " << ml_->n_attempted << ", \"refined\": " << ml_->n_refined
              << ", \"foreign\": " << ml_->n_foreign << ", \"past_range_cap\": " << ml_->n_far << ", \"gpu_failed_frames\": " << ml_->n_refine_gpu_fail << "}";
            const std::pair<const char*, const std::vector<double>*> st[] = {{"letterbox", &ml_->pre}, {"tensorrt", &ml_->infer}, {"pose_publish", &ml_->t_stage}, {"refine", &ml_->t_refine}, {"total", &ml_->total}};
            for (const auto& s : st)
                f << ", \"" << s.first << "_ms\": {\"mean\": " << mean(*s.second) << ", \"p50\": " << q(*s.second, 0.5) << ", \"p95\": " << q(*s.second, 0.95) << ", \"max\": " << q(*s.second, 1.0) << "}";
            f << "}\n";
        }
#endif
    }

   private:
    struct Att {
        double t, roll_deg, pitch_deg;
    };
    std::string upright_ = "body";
    std::atomic<double> camera_tilt_rad_{0.0};       // the file's, then /est/camera_tilt (the pad's correction in it)
    struct Est {
        double t, w[3], v[3], q[4];
    };

    // the ESKF's record at t, linearly between the two around it (q normalised); false outside the ring
    bool est_at(double t, Est& out) const {
        if (est_.empty() || t < est_.front().t || t > est_.back().t) return false;
        for (size_t i = 1; i < est_.size(); ++i) {
            if (t > est_[i].t) continue;
            const Est& a = est_[i - 1];
            const Est& b = est_[i];
            const double f = b.t > a.t ? (t - a.t) / (b.t - a.t) : 1.0;
            out.t = t;
            for (int k = 0; k < 3; ++k) out.w[k] = a.w[k] + f * (b.w[k] - a.w[k]), out.v[k] = a.v[k] + f * (b.v[k] - a.v[k]);
            const double sg = a.q[0] * b.q[0] + a.q[1] * b.q[1] + a.q[2] * b.q[2] + a.q[3] * b.q[3] < 0 ? -1.0 : 1.0;
            double n = 0;
            for (int k = 0; k < 4; ++k) out.q[k] = a.q[k] + f * (sg * b.q[k] - a.q[k]), n += out.q[k] * out.q[k];
            n = std::sqrt(n);
            for (int k = 0; k < 4; ++k) out.q[k] /= n;
            return true;
        }
        out = est_.back();
        return std::fabs(t - out.t) < 1e-9;
    }

    // motion_hint.MotionHintSource.hint from the ESKF's record: false when there is none
    bool motion_hint(double t_cap, gv2::MotionHint& h) {
        std::lock_guard<std::mutex> lk(mu_);
        if (est_.empty()) return false;
        const double R = rs_readout_s_;
        if (t_cap + R / 2 > est_.back().t + 0.05) return false;
        double w[3] = {0, 0, 0};
        for (int i = 0; i < 5; ++i) {
            const double t = std::min(t_cap - R / 2 + R * i / 4.0, est_.back().t);
            Est e{};
            if (!est_at(t, e)) return false;
            for (int k = 0; k < 3; ++k) w[k] += e.w[k] / 5.0;
        }
        Est e{};
        if (!est_at(std::min(t_cap, est_.back().t), e)) return false;
        // v_body = R(q)^T v, q FRD to NED (w first)
        const double qw = e.q[0], qx = e.q[1], qy = e.q[2], qz = e.q[3];
        const double Rm[3][3] = {{1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)},
                                 {2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)},
                                 {2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)}};
        for (int k = 0; k < 3; ++k) {
            h.omega_body[k] = w[k];
            h.v_body[k] = Rm[0][k] * e.v[0] + Rm[1][k] * e.v[1] + Rm[2][k] * e.v[2];
        }
        return true;
    }

    // start_sequence.attitude_at: the FC's roll and pitch interpolated between the replies around
    // t (the newest when t is past them), FRD; none where --att-source is not fc or the FC has not answered
    bool fc_level_rp(double t, std::array<double, 2>& rp) {
        const double D2R = 3.141592653589793 / 180.0;
        std::lock_guard<std::mutex> lk(mu_);
        if (!att_fc_ || att_.empty()) return false;
        if (att_.size() < 2 || t >= att_.back().t) {
            rp = {att_.back().roll_deg * D2R, -(att_.back().pitch_deg * D2R)};
            return true;
        }
        double roll = att_.front().roll_deg, pitch = att_.front().pitch_deg;      // np.interp: clamped below
        for (size_t i = 1; i < att_.size() && t > att_.front().t; ++i) {
            if (t <= att_[i].t) {
                const Att& a = att_[i - 1];
                const Att& c = att_[i];
                // numpy's form: slope * (x - x0) + y0
                const double dt = c.t - a.t;
                roll = dt > 0 ? (c.roll_deg - a.roll_deg) / dt * (t - a.t) + a.roll_deg : c.roll_deg;
                pitch = dt > 0 ? (c.pitch_deg - a.pitch_deg) / dt * (t - a.t) + a.pitch_deg : c.pitch_deg;
                break;
            }
        }
        rp = {roll * D2R, -(pitch * D2R)};
        return true;
    }

    // The ESKF's gravity vector in body FRD (third row of R(q), body FRD -> world NED) at t via shortest-arc
    // quaternion interpolation: exact at all upright attitudes and free of Euler wrap / gimbal lock during Split-S.
    bool est_down_body(double t, double d[3]) {
        std::lock_guard<std::mutex> lk(mu_);
        if (est_att_.empty()) return false;
        const double max_gap = 0.25;
        double q[4] = {1.0, 0.0, 0.0, 0.0};
        if (t <= est_att_.front().t) {
            if (est_att_.front().t - t > max_gap) return false;
            for (int k = 0; k < 4; ++k) q[k] = est_att_.front().q[k];
        } else if (t >= est_att_.back().t) {
            if (t - est_att_.back().t > max_gap) return false;
            for (int k = 0; k < 4; ++k) q[k] = est_att_.back().q[k];
        } else {
            for (size_t i = 1; i < est_att_.size(); ++i) {
                if (t <= est_att_[i].t) {
                    const EstAtt& a = est_att_[i - 1];
                    const EstAtt& c = est_att_[i];
                    const double w = c.t > a.t ? (t - a.t) / (c.t - a.t) : 1.0;
                    const double dot = a.q[0] * c.q[0] + a.q[1] * c.q[1] + a.q[2] * c.q[2] + a.q[3] * c.q[3];
                    const double sg = dot < 0.0 ? -1.0 : 1.0;
                    double n = 0.0;
                    for (int k = 0; k < 4; ++k) {
                        q[k] = a.q[k] + w * (sg * c.q[k] - a.q[k]);
                        n += q[k] * q[k];
                    }
                    n = std::sqrt(n);
                    if (n > 1e-12) for (int k = 0; k < 4; ++k) q[k] /= n;
                    break;
                }
            }
        }
        const double qw = q[0], qx = q[1], qy = q[2], qz = q[3];
        d[0] = 2.0 * (qx * qz - qy * qw);
        d[1] = 2.0 * (qy * qz + qx * qw);
        d[2] = 1.0 - 2.0 * (qx * qx + qy * qy);
        return true;
    }

    void on_image(const sensor_msgs::msg::Image& m) {
        if (m.encoding != "bgr8") {
            RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "gate detector: /camera/image is %s, not bgr8", m.encoding.c_str());
            return;
        }
        if (!announced_) {
            for (const std::string& line : info_) events_("info", line);
            announced_ = true;
        }
        // the capture time as the message's stamp carries it (whole ns): the frame's and each
        // sighting's are then the same number at the estimator
        const double t_cap = time_of(stamp_of(time_of(m.header.stamp) + cam_dt_s_));
        const auto t_pick = aigp::dl::clk::now();  // frame_deadline_ms counts from here (this stage's pick-up)
        gaps_.add(time_of(m.header.stamp));       // camera frames this detector never saw (the image topic is keep-last 1)
        const aigp::dl::Deadline dl = aigp::dl::Deadline::after(t_pick, deadline_ms_ > 0.0 ? deadline_ms_ - reserve_.ms() : 0.0);
        std::array<double, 2> rp{0.0, 0.0};
        double est_d[3] = {0.0, 0.0, 1.0};
        const bool from_fc = fc_level_rp(t_cap, rp);
        const bool has_est = est_down_body(t_cap, est_d);
        const cv::Mat img(static_cast<int>(m.height), static_cast<int>(m.width), CV_8UC3, const_cast<uint8_t*>(m.data.data()), m.step);
        const auto t0 = std::chrono::steady_clock::now();
        gv2::DriverFrame r;
        try {
            // a row-padded image is copied; the driver's stages take continuous rows
            std::optional<Upright> up;
            if (upright_ == "level") {
                if (from_fc) up = upright_from_rp(rp[0], rp[1], camera_tilt_rad_);
                else if (has_est) up = upright_from_down(est_d, camera_tilt_rad_);
            }
            std::optional<Upright> up_lv;           // the level frame for CornerConfig::occlusion_fit / DET_V3_PARTIAL_LEVEL_MAX_TILT_DEG, whatever --gate-upright is
            if (occ_fit_ || partial_level_) {
                if (has_est) up_lv = upright_from_down(est_d, camera_tilt_rad_);
                else if (from_fc) up_lv = upright_from_rp(rp[0], rp[1], camera_tilt_rad_);
            }
            gv2::MotionHint hint;
            const bool has_hint = rs_correct_ && motion_hint(t_cap, hint);
            if (rs_correct_) ++(has_hint ? n_hints_ : n_no_hint_);
#ifdef AIGP_WITH_ML
            if (ml_) {
                ml_->stage->set_deadline(dl);
                ml_frame(img.isContinuous() ? img : img.clone(), up ? &*up : nullptr, r, up_lv ? &*up_lv : nullptr);
            } else
#endif
            {
                driver_->set_deadline(dl);
                r = driver_->frame(img.isContinuous() ? img : img.clone(), has_hint ? &hint : nullptr, up ? &*up : nullptr,
                                   up_lv ? &*up_lv : nullptr);
            }
        } catch (const std::exception& ex) {       // the detector must not take the flight down
            ++n_errors_;
            if (n_errors_ == 1 || n_errors_ == 10 || n_errors_ == 100) events_("warn", std::string("gate detector: ") + ex.what());
            return;
        }
        if (r.gpu_error) {                         // v3_cuda on, the GPU module retired mid-run: this frame ran on the CPU (frame_driver.cpp)
            v3_gpu_errors_ = r.gpu_errors;
            v3_gpu_last_error_ = r.gpu_error_msg;
            RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 2000, "gate detector: V3 GPU error, frame on the CPU (%ld so far, %ld in a row): %s",
                                  r.gpu_errors, r.gpu_run, r.gpu_error_msg.c_str());
            if (r.gpu_run >= kGpuRunWarn)
                RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "gate detector: V3 running on CPU (v3_cuda is on; %ld frames in a row "
                                      "without the GPU). No mode switch: the launch's mode runs on", r.gpu_run);
        }
        aigp_msgs::msg::SightingArray out;
        out.header = header(t_cap, FRAME_BODY);
        out.frame = static_cast<int32_t>(n_frames_);
        out.has_level_rp = from_fc;                // the ESKF's own: the fusion has it at the capture time (the rewind)
        if (from_fc) out.level_rp = rp;
        int det = 0;
        for (const gv2::SightingOut& s : r.sightings) {
            aigp_msgs::msg::Sighting x;
            x.t_cap = t_cap;
            x.frame = static_cast<int32_t>(n_frames_);
            x.det = det++;
            x.pos_body = {s.pos[0], s.pos[1], s.pos[2]};
            x.has_normal = s.has_normal;
            if (s.has_normal) x.normal_body = {s.normal[0], s.normal[1], s.normal[2]};
            x.range_trusted = s.range_trusted;
            x.range_sigma_m = s.has_sigma ? s.range_sigma : std::numeric_limits<double>::quiet_NaN();
            x.reproj_px = s.reproj_px;
            x.area_px = s.area_px;
            x.method = s.method;
            x.opening_center = s.opening_center;
            x.frees_frame = s.frees_frame;
            x.corner_flags = s.corner_flags;       // the main net's per-corner refinement outcomes (net_refine.hpp); "" elsewhere
            x.has_cov = s.has_cov;                 // --gate-map-pose-cov: the C++ annotator's covariance (pose_cov.cpp)
            if (s.has_cov)
                for (int i = 0; i < 9; ++i) x.pos_cov[static_cast<size_t>(i)] = s.cov[i];
            x.normal_sigma = s.has_cov ? s.normal_sigma : std::numeric_limits<double>::quiet_NaN();
            out.sightings.push_back(std::move(x));
        }
        out.det_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (hold_s_ > 0.0) {
            std::lock_guard<std::mutex> g(hold_mu_);
            held_.push_back(std::move(out));
        } else {
            pub_->publish(out);
            if (on_publish) on_publish(out);
        }
        if (deadline_ms_ > 0.0) {                  // the stage's time, pick-up to published; a cut frame steers the reserve
            const double ms = aigp::dl::ms_between(t_pick, aigp::dl::clk::now());
            const bool cut = r.result.vis_truncated_at >= 0 || r.result.v2.truncated_at >= 0;
            if (cut) reserve_.update(ms - deadline_ms_);
            if (cut || ms > deadline_ms_) {            // the frame's wall-clock decision, into the run log (recording only)
                char d[320];
                std::snprintf(d, sizeof d,
                              "{\"stamp_ns\": %lld, \"stage\": \"detector\", \"decision\": \"%s\", \"reason\": \"frame_deadline_ms %.1f: stage took %.1f ms, vis cut at %d, v2 cut at %d\"}",
                              static_cast<long long>(std::llround(t_cap * 1e9)), cut ? "cut" : "overrun", deadline_ms_, ms,
                              static_cast<int>(r.result.vis_truncated_at), static_cast<int>(r.result.v2.truncated_at));
                events_("frame_decision", d);
            }
            st_.add(ms, cut, ms > deadline_ms_);
            if ((cut || ms > deadline_ms_) && cut_frames_.size() < 20000) cut_frames_.push_back({t_cap, ms, cut ? 1.0 : 0.0});
        }
        ++n_frames_;
        n_sightings_ += static_cast<long>(r.sightings.size());
        if (n_frames_ % 300 == 0)
            RCLCPP_INFO(get_logger(), "gate detector: %ld frames, %ld sightings, last %.1f ms (%d threads), %ld errors, v3_gpu_errors %ld%s; %s", n_frames_, n_sightings_,
                        out.det_ms, driver_ ? driver_->threads() : 0, n_errors_, v3_gpu_errors_,
                        rs_correct_ ? (", RS hints " + std::to_string(n_hints_) + " (" + std::to_string(n_no_hint_) + " frames without)").c_str() : "",
                        deadline_summary().c_str());
    }

#ifdef AIGP_WITH_ML
    // ---- the learned detector (ml_detector_node): the main net on TensorRT, then gv2::NetStage (native/detector_v2/net_stage.hpp)
    struct Ml {
        std::unique_ptr<gnet::LearnedFrameDriver> net;
        std::unique_ptr<gv2::NetStage> stage;
        std::string engine;
        double shift_canvas = 0.0;                 // the engine's label_pixel_convention
        int in_w = 640, in_h = 384;
        double sum_pre = 0, sum_infer = 0, sum_decode = 0, sum_stage = 0, max_total = 0;
        std::vector<double> pre, infer, t_stage, total;         // per frame, ms (the stats file)
        std::string stats_path;                                // ml_stats:= (a JSON file of the counts and timings, at exit)
        long n = 0;
        long n_topk_saturated = 0;                              // top-K frames with all K rows above tau (LearnedFrameDriver)
        long n_refine_gpu_fail = 0, n_refined = 0, n_attempted = 0, n_foreign = 0, n_far = 0;   // net_refine's counts
        std::vector<double> t_refine;                           // net_refine's ms per frame (inside pose_publish)
    };
    std::unique_ptr<Ml> ml_;

    void setup_ml(const YAML::Node& d, const gv2::DriverConfig& dc) {
        const YAML::Node n = d["net"];
        if (!n)
            throw std::runtime_error("ml_detector: the bundle's detector has no `net` section (tools/ros2/vision_cfg.py writes it for "
                                     "--gate-detector learned): make the bundle again with tools/ros2/bundle.py");
        std::string repo = declare_parameter<std::string>("repo", "");
        if (repo.empty()) {
            std::ifstream f(ament_index_cpp::get_package_share_directory("aigp_nodes") + "/repo_path.txt");
            std::getline(f, repo);
        }
        const std::string eng = ml::engine_path(n, bp_->get<std::string>("net_engine", ""), repo,
                                                static_cast<int>(bp_->get<int64_t>("net_topk", ml::kDefaultTopK)));
        std::string clamp_warn;
        // net_dcc_threads (run_file.NODE_PARAMS, so the bundle records it): a stage-D engine's DCC (decode rtmo_dcc_cpu, selected by the
        // engine: ml_setup.hpp driver_config) runs on the frame's thread plus net_dcc_threads - 1 pool threads, the survivors split between
        // them; the corners are the same whatever the count (dcc_cpu.hpp): timing only. Unused by any other engine
        const int dcc_threads = static_cast<int>(bp_->get<int64_t>("net_dcc_threads", ml::kDefaultDccThreads));
        gnet::DriverConfig nc = ml::driver_config(n, eng, &clamp_warn, dcc_threads);
        // cuda_graph:= (default true): the net's H2D / enqueueV3 / D2H replayed as a CUDA graph captured in the driver's constructor
        // (trt_runner.hpp; set-up, never mid-run); false: one launch per kernel. The same kernels on the same buffers: bit-identical rows.
        nc.cuda_graph = bp_->get<bool>("cuda_graph", true);
        if (!clamp_warn.empty()) events_("warn", clamp_warn);
        gv2::NetStageConfig sc = ml::stage_config(n);
        // net_refine (run_file.NODE_PARAMS): the net's corners onto the image's red edges, on the GPU (net_refine.hpp)
        ml::set_refine(sc, n, bp_->get<bool>("net_refine", false), bp_->get<double>("net_refine_foreign_bar", 0.10),
                       bp_->get<double>("net_refine_max_range_m", ml::kRefineMaxRangeM),
                       bp_->get<double>("net_refine_sigma_raw_px", ml::kRefineSigmaRawPx), bp_->get<double>("net_refine_sigma_refined_px", ml::kRefineSigmaRefinedPx));
        ml_ = std::make_unique<Ml>();
        ml_->engine = eng;
        ml_->stats_path = declare_parameter<std::string>("ml_stats", "");
        ml_->shift_canvas = ml::label_shift_canvas(eng);
        ml_->in_w = nc.input_w, ml_->in_h = nc.input_h;
        ml_->net = std::make_unique<gnet::LearnedFrameDriver>(nc);
        ml_->stage = std::make_unique<gv2::NetStage>(dc, sc);
        occ_fit_ = dc.detect.corners.occlusion_fit;
        events_("info", "learned detector: the net on trt " + eng + " (" + ml_->net->runner().device_name() + ", TensorRT " + gnet::trt_version() +
                            "), " + (ml_->net->topk() ? "top-" + std::to_string(ml_->net->rows()) + " anchors" : std::string("every anchor")) +
                            ", decode " + nc.decode.name + (ml_->net->dcc() ? " (the DCC on " + std::to_string(ml_->net->dcc()->threads()) + " CPU threads)" : std::string()) +
                            ", score_min " + std::to_string(nc.decode.score_min) + ", corner_conf " +
                            std::to_string(sc.corner_conf) + ", border " + std::to_string(sc.border_px) + " px, fallback " + sc.fallback + ", pose covariance " + (dc.pose_cov ? "ON" : "off") +
                            ", corner refiner " + (sc.refine.on ? "ON (GPU; foreign bar " + std::to_string(sc.refine.foreign_bar) + ", range cap " +
                                                   std::to_string(sc.refine.max_range_m) + " m, half pixel " +
                                                   std::to_string(sc.refine.tap_offset_px) + " px)" : std::string("off")));
    }

    void ml_frame(const cv::Mat& img, const Upright* up, gv2::DriverFrame& r, const Upright* up_level = nullptr) {
#ifdef AIGP_CUDA_THREAD_BIND
        AIGP_CUDA_THREAD_BIND();                   // ml_gsc_node: this executor thread into the process's CUDA context (gsc_green_sms:=)
#endif
        const gnet::NetResult nr = ml_->net->infer(img);
        const double s = std::min(ml_->in_w / static_cast<double>(img.cols), ml_->in_h / static_cast<double>(img.rows));
        const std::vector<gv2::NetInstance> inst = ml::instances(nr, ml_->shift_canvas / s);
        gv2::NetStageResult sr = ml_->stage->frame(img, inst, up, up_level);
        if (sr.refine.gpu_failed) {                // net_refine: the GPU call failed, this frame's corners were measured on the CPU
            ++ml_->n_refine_gpu_fail;
            RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 2000, "learned detector: the corner refiner's GPU call failed (%ld frames so far); "
                                  "this frame's corners measured on the CPU", ml_->n_refine_gpu_fail);
        }
        ml_->n_refined += sr.refine.refined, ml_->n_attempted += sr.refine.attempted, ml_->n_foreign += sr.refine.foreign, ml_->n_far += sr.refine.far;
        ml_->t_refine.push_back(sr.refine.ms_total);
        r.sightings = std::move(sr.sightings);
        r.n_candidates = sr.n_candidates;
        r.result.v2.truncated_at = sr.publish.truncated_at;   // the observe budget / frame_deadline_ms stopped the emission there
        Ml& m = *ml_;
        ++m.n;
        m.n_topk_saturated += nr.topk_saturated ? 1 : 0;
        m.sum_pre += nr.ms_pre, m.sum_infer += nr.ms_infer, m.sum_decode += nr.ms_decode, m.sum_stage += sr.total_ms;
        m.max_total = std::max(m.max_total, nr.ms_total + sr.total_ms);
        m.pre.push_back(nr.ms_pre), m.infer.push_back(nr.ms_infer), m.t_stage.push_back(sr.total_ms), m.total.push_back(nr.ms_total + sr.total_ms);
        if (m.n % 300 == 0) {
            RCLCPP_INFO(get_logger(), "learned detector: mean ms over %ld frames: letterbox %.2f, TensorRT %.2f, decode %.2f, pose+publish %.2f "
                        "(max total %.1f)", m.n, m.sum_pre / m.n, m.sum_infer / m.n, m.sum_decode / m.n, m.sum_stage / m.n, m.max_total);
        }
    }
#endif

    // /vision/cuda_status (latched String "ok: ..." / "fail: ..."): whether THIS detector runs on the GPU, from the facts launch_settings records
    // (v3_cuda_active; the engine loaded on a device). The sequencer's `cuda dense stage` check (--native-cuda require) reads it; it is read
    // once, here, after set-up, so a node that came up is a node whose answer is final (a mid-run GPU loss is the node's own ERROR, not this)
    void publish_cuda_status(const gv2::DriverConfig& dc, bool learned) {
        bool ok = false;
        std::string detail;
#ifdef AIGP_WITH_ML
        if (learned && ml_) {
            const std::string dev = ml_->net->runner().device_name();
            ok = dev.find("(sm_") != std::string::npos;
            detail = std::string("the main net on TensorRT ") + gnet::trt_version() + ", " + dev + ", engine " + ml_->engine;
            if (!ok) detail = "the main net's engine reports no CUDA device: " + detail;
        }
#endif
        if (!learned) {
            const std::string err = gv2::v3_cuda_startup_error(dc.v3_cuda);
            const std::string st = gv2::v3_cuda_status();
            ok = dc.v3_cuda && err.empty() && st.find("(sm_") != std::string::npos;
            detail = !dc.v3_cuda ? "V3 runs with v3_cuda:=false, on the CPU (" + st + ")" : (err.empty() ? st : err);
        }
        cuda_pub_ = create_publisher<std_msgs::msg::String>("/vision/cuda_status", qos_status_latched());
        std_msgs::msg::String m;
        m.data = std::string(ok ? "ok: " : "fail: ") + "cuda: " + detail;
        cuda_pub_->publish(m);
        events_(ok ? "info" : "warn", "gate detector: " + m.data);
        {   // which dense stage ran (CUDA or CPU) and, for the learned detector, the engine actually loaded with its sha256
            std::string f = std::string("{\"node\": \"gate_detector\", \"dense_stage\": \"") + (ok ? "cuda" : "cpu") + "\"";
#ifdef AIGP_WITH_ML
            if (learned && ml_) f += ", \"engine\": \"" + ml_->engine + "\", \"engine_sha256\": \"" + aigp::sha256_file(ml_->engine) + "\"";
#endif
            events_("engine_loaded", f + "}");
        }
    }
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr cuda_pub_;

    // frame_deadline_ms's record: the console line and the stats files' "deadline" object
    std::string deadline_summary() const {
        if (deadline_ms_ <= 0.0) return "frame deadline off";
        char s[512];
        std::snprintf(s, sizeof s, "frame deadline %.1f ms: %ld camera frames never seen, stage p50/p90/p99/max %.1f/%.1f/%.1f/%.1f ms, "
                      "%ld of %ld frames cut, %ld over (reserve %.1f ms)", deadline_ms_, gaps_.skipped(), aigp::dl::pct(st_.ms, 50),
                      aigp::dl::pct(st_.ms, 90), aigp::dl::pct(st_.ms, 99), st_.ms.empty() ? NAN : *std::max_element(st_.ms.begin(), st_.ms.end()),
                      st_.cut, st_.frames, st_.overrun, reserve_.ms());
        return s;
    }
    std::string deadline_json() const {
        auto num = [](double x) { return std::isfinite(x) ? std::to_string(x) : std::string("null"); };
        return "{\"frame_deadline_ms\": " + num(deadline_ms_) + ", \"camera_frames_not_seen\": " + std::to_string(gaps_.skipped()) +
               ", \"frames\": " + std::to_string(st_.frames) + ", \"cut\": " + std::to_string(st_.cut) + ", \"overrun\": " +
               std::to_string(st_.overrun) + ", \"reserve_ms\": " + num(reserve_.ms()) + ", \"p50\": " + num(aigp::dl::pct(st_.ms, 50)) +
               ", \"p90\": " + num(aigp::dl::pct(st_.ms, 90)) + ", \"p99\": " + num(aigp::dl::pct(st_.ms, 99)) + ", \"max\": " +
               num(st_.ms.empty() ? NAN : *std::max_element(st_.ms.begin(), st_.ms.end())) + ", \"cut_frames\": " + cut_frames_json() + "}";
    }
    // the frames cut or over, [capture time s, stage ms, cut 1/0] (to find them in the log)
    std::string cut_frames_json() const {
        std::string o = "[";
        char b[96];
        for (size_t i = 0; i < cut_frames_.size(); ++i) {
            std::snprintf(b, sizeof b, "%s[%.6f, %.2f, %d]", i ? ", " : "", cut_frames_[i][0], cut_frames_[i][1], static_cast<int>(cut_frames_[i][2]));
            o += b;
        }
        return o + "]";
    }

    void release(double now) {
        std::lock_guard<std::mutex> g(hold_mu_);
        while (!held_.empty() && time_of(held_.front().header.stamp) + hold_s_ <= now) {
            pub_->publish(held_.front());
            if (on_publish) on_publish(held_.front());
            held_.pop_front();
        }
    }

    SessionClock clock_;
    EventPub events_;
    double hold_s_ = 0.0;
    double deadline_ms_ = 33.3;                 // frame_deadline_ms (0 off)
    std::string det_stats_path_;                // det_stats:= (a JSON file at exit: frames and the deadline's record)
    aigp::dl::Reserve reserve_;                 // the tail after the last cut point (the merge, post, publish), learnt on cut frames
    aigp::dl::StampGaps gaps_;
    aigp::dl::StageStats st_;
    std::vector<std::array<double, 3>> cut_frames_;   // frame_deadline_ms: the frames cut or over (det_stats' cut_frames)
    std::mutex hold_mu_;
    std::deque<aigp_msgs::msg::SightingArray> held_;
    rclcpp::TimerBase::SharedPtr hold_timer_;
    std::unique_ptr<aigp::BundleParams> bp_;
    std::unique_ptr<gv2::FrameDriver> driver_;
    std::vector<std::string> info_;
    double cam_dt_s_ = 0.0;
    bool att_fc_ = true, announced_ = false, rs_correct_ = false;
    double rs_readout_s_ = 9.8e-3;
    long n_hints_ = 0, n_no_hint_ = 0;
    std::deque<Est> est_;
    struct EstAtt {
        double t, q[4];
    };
    std::deque<EstAtt> est_att_;
    bool occ_fit_ = false;                      // CornerConfig::occlusion_fit (the learned stage; set in setup_ml)
    bool partial_level_ = false;                // DET_V3_PARTIAL_LEVEL_MAX_TILT_DEG (V3's FrameDriver): the partial fit's level test
    long n_frames_ = 0, n_sightings_ = 0, n_errors_ = 0;
    long v3_gpu_errors_ = 0;                    // frames V3 ran on the CPU because its GPU module failed mid-run (v3_cuda on)
    std::string v3_gpu_last_error_;
    static constexpr long kGpuRunWarn = 30;     // that many in a row (1 s at 30 fps): "V3 running on CPU"
    std::mutex mu_;
    std::deque<Att> att_;

    rclcpp::CallbackGroup::SharedPtr image_group_, att_group_;
    rclcpp::Publisher<aigp_msgs::msg::SightingArray>::SharedPtr pub_;
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr image_sub_;
    rclcpp::Subscription<aigp_msgs::msg::FcAttitude>::SharedPtr att_sub_;
    rclcpp::Subscription<std_msgs::msg::Float64>::SharedPtr tilt_sub_;
    rclcpp::Subscription<aigp_msgs::msg::EstimatorState>::SharedPtr est_sub_;
};

#ifndef AIGP_COMPOSED
int main(int argc, char** argv) {
    aigp::init(argc, argv);
    auto node = std::make_shared<GateDetectorNode>();
    rclcpp::executors::MultiThreadedExecutor ex(rclcpp::ExecutorOptions(), 2);
    ex.add_node(node);
    ex.spin();
    rclcpp::shutdown();
    return 0;
}
#endif
