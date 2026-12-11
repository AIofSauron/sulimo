// gsc_node -- GSC, the out-of-frame net, in the ROS graph, entirely in C++ and CUDA (2026-11-09; replaces gsc_node.py + gsc_worker.py,
// docs/architecture/gsc-realtime.md). E2 L's cells and the A3 flight-form chain on the newest camera frame; its rows go out on
// /vision/sightings as rank-k partial sightings (Sighting.part_*), beside the primary detector's (learned_detector_node / vision_node).
//
//     in    /camera/image       bgr8 (any size: the tap's 960 x 540 or the full 1920 x 1080), header.stamp + the bundle's cam_dt_s =
//                               the capture time
//           /est/state          the estimator's pose: the camera's attitude and position at the capture (att_est.py's record)
//           /vision/sightings   the primary detector's frames: the near-owner rule (below)
//     out   /vision/sightings   aigp_msgs/SightingArray, header.stamp the capture time; only frames with a GSC row are published
//           /vision/gsc_status  std_msgs/String, latched, once: the engine is loaded and the CUDA graphs are captured (PREFLIGHT's
//                               `GSC ready` check waits for it when this is a process of its own)
//
// The per-frame path (no Python anywhere):
//   net     native/gsc/net (gsc_net.hpp): the picture to the GPU, INTER_AREA to 640 x 360, the 640 x 384 canvas, the TensorRT engine
//           (FP16 by default), the decode (softmaxes, p >= 0.3, the cells compacted) on the GPU; one sync
//   chain   native/gsc (gsc_chain.hpp) with the real-time solver on (gsc_fastpath.hpp, set_fast: FP32 GPU IPPE / support / LM refines /
//           print registrations, batched per stage, one sync a call); the decision layer in C++
//   rules   the near-owner rule, the row-age check and the sighting fields, here
//
// Its own rate (gsc_max_hz): a worker thread takes the NEWEST frame (one pending slot; an unstarted frame is replaced by a newer one)
// through the net; a chainer thread solves the newest netted frame while the worker runs the net on the next one (the two overlap on
// the GPU: the solver's few-block kernels leave most SMs free for the net's low-priority stream); a publisher thread takes the solved frames in capture order, applies the near-owner rule (which waits for the
// primary's frame) and publishes the rows with the frame's capture time. The wait is off the solver's path: in the live graph the
// primary's row comes 50-100 ms after the capture, and a solver blocked on it skipped one frame in five (measured on 0200).
// The fusion takes the rows only with its partial update on (the GPN switches).
//
// THE ROW-AGE CHECK (as gsc_node.py had it). With --gate-map-capture-epochs the fusion refuses a row older than a fix it has already
// fused, so a frame's rows are published only when FRESH: at most gsc_max_age_ms after the capture, or at most gsc_frame_slack_ms after
// the primary detector's row of the same picture arrived. With the estimator's out-of-sequence fusion on (est.settings.oosm_s) that
// window replaces both. gsc_oosm_ms: -1 (default) the estimator's own window; 0 off; > 0 that many ms (never above the estimator's).
//
// THE FUSION-INPUT POLICY (gsc_policy, Neel 2026-11-09). frame (the default): GSC runs on every frame, and its rows go to the fusion
// only on frames where the primary detector published no range-trusted sighting (bd_arms.py's per-frame rule): a GSC row on a frame
// the primary already ranged does nothing for the any-gate gap and can only add a wrong row. owner: the near-owner rule below.
//
// THE NEAR-OWNER RULE (bd_arms.py --near-owner; gsc_policy owner): when the primary detector published ranged sightings for the same frame, a GSC
// instance of the same gate is dropped, and one not nearer than the frame's nearest ranged sighting is dropped. The worker waits for
// the primary's frame of the same capture, at most until it has published a newer frame or gsc_owner_wait_s after the capture.
//
// Parameters: bundle (required), repo ("" = the workspace's repo_path.txt), gsc_onnx (the E2 L ONNX, or a TensorRT engine file),
// gsc_engine ("" = beside the ONNX: <name>.int8.engine for the default qb INT8, else .fp16.engine / .fp32.engine; built here from the ONNX when missing and the ONNX parser is
// installed, as on the board), gsc_fp16 (true), gsc_threads (the chain's groups in parallel, 4), gsc_max_hz (30), gsc_jpeg_q (0: the
// GPU picture as it is; > 0: round-tripped through JPEG of that quality and the net run on that, as the batch's pictures were),
// gsc_policy (frame | owner), gsc_near_owner, gsc_owner_wait_s, gsc_max_age_ms, gsc_frame_slack_ms, gsc_oosm_ms, gsc_e2g_bg_max (0.50: the
// share of a hypothesis' face ring the net may call background before E2g's ring-bg abstains; 0.25 flew 0185), gsc_cam ("" = the detector's calibration file; or
// a drone's name: its calibration/<name>/camera_intrinsics.json; or gollum_old; or a calibration file), gsc_stats (a JSON file of counts and per-frame timings, every 100
// frames and at exit), gsc_dump (diagnostics: a JSON-lines file of every primary frame it received and every solved frame's instances, kept rows and
// verdict; the combined process's equality check, tools/ros2/ml_gsc_combined_check.py), and the solver's switches (native/gsc/gsc_options.hpp,
// defaults as flown): gsc_fast_preempt ("8,64"), gsc_fast_print_pre ("4,16"), gsc_fast_ref_sub ("1,2"), gsc_fast_preempt_check /
// gsc_fast_print_check (false: diagnostics), gsc_green_sms (0: off; > 0: the process in one CUDA green context of that many SMs,
// occupancy studies; gsc_fast.hpp set_green_sms / green_bind). No environment variable is read.
//
// ONE PROCESS (ml_gsc_node, 2026-11-11): this class with the camera and the main net in one process (src/ml_gsc_node.cpp,
// ml_gsc_combined:=true). The picture comes intra-process; the primary's frames come from the detector in the same process (primary_frame(),
// called right after the detector publishes them) instead of from /vision/sightings: the same frames, the same rule.
// gsc_green_sms:=N: every CUDA thread here runs in its one green context of N SMs (green_bind: nothing unless the process asked for one).
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <ament_index_cpp/get_package_share_directory.hpp>
#include <opencv2/imgcodecs.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <std_msgs/msg/float64.hpp>
#include <std_msgs/msg/string.hpp>
#include <yaml-cpp/yaml.h>

#include "aigp_msgs/msg/estimator_state.hpp"
#include "aigp_msgs/msg/sighting.hpp"
#include "aigp_msgs/msg/sighting_array.hpp"
#include "aigp_nodes/common.hpp"
#include "gsc/cuda/gsc_fast.hpp"
#include "gsc/gsc_chain.hpp"
#include "gsc/gsc_decide.hpp"
#include "gsc/gsc_fastpath.hpp"
#include "gsc/gsc_options.hpp"
#include "gsc/net/gsc_net.hpp"
#include "logging/topic_log.hpp"

using namespace aigp;

namespace gsc_node_detail {

bool file_exists(const std::string& p) { return std::ifstream(p).good(); }
bool ends_with(const std::string& s, const std::string& e) { return s.size() >= e.size() && s.compare(s.size() - e.size(), e.size(), e) == 0; }

double mono() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<double>(ts.tv_sec) + 1e-9 * static_cast<double>(ts.tv_nsec);
}

// the estimator's states; pose_at(t) = att_est.py's interpolation (position and roll / pitch / unwrapped yaw, linear, clamped at the
// ends as np.interp), None more than max_gap_s outside the history
class EstHistory {
public:
    void add(double t, const double p[3], const double rpy[3]) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!buf_.empty() && t <= buf_.back().t) return;
        buf_.push_back({t, {p[0], p[1], p[2]}, {rpy[0], rpy[1], rpy[2]}, {1.0, 0.0, 0.0, 0.0}, false});
        while (buf_.size() > cap_) buf_.pop_front();
    }
    void add_q(double t, const double p[3], const double rpy[3], const double q[4]) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!buf_.empty() && t <= buf_.back().t) return;
        buf_.push_back({t, {p[0], p[1], p[2]}, {rpy[0], rpy[1], rpy[2]}, {q[0], q[1], q[2], q[3]}, true});
        while (buf_.size() > cap_) buf_.pop_front();
    }
    void set_cap(size_t n) { cap_ = n; }
    bool pose_at(double t, double p[3], double rpy[3], double max_gap_s = 0.25) const {
        std::vector<S> b;
        {
            std::lock_guard<std::mutex> lk(mu_);
            b.assign(buf_.begin(), buf_.end());
        }
        if (b.empty() || t < b.front().t - max_gap_s || t > b.back().t + max_gap_s) return false;
        for (size_t k = 1; k < b.size(); ++k) {          // np.unwrap of roll and yaw
            for (int ax : {0, 2}) {
                double d = b[k].a[ax] - b[k - 1].a[ax];
                while (d > M_PI) { b[k].a[ax] -= 2 * M_PI; d -= 2 * M_PI; }
                while (d < -M_PI) { b[k].a[ax] += 2 * M_PI; d += 2 * M_PI; }
            }
        }
        size_t hi = 0;
        while (hi < b.size() && b[hi].t < t) ++hi;
        if (hi == 0 || hi == b.size()) {
            const S& s = hi == 0 ? b.front() : b.back();
            for (int i = 0; i < 3; ++i) p[i] = s.p[i], rpy[i] = s.a[i];
            return true;
        }
        const S &a = b[hi - 1], &c = b[hi];
        const double w = (t - a.t) / (c.t - a.t);
        for (int i = 0; i < 3; ++i) {
            p[i] = a.p[i] + w * (c.p[i] - a.p[i]);
            rpy[i] = a.a[i] + w * (c.a[i] - a.a[i]);
        }
        return true;
    }
    // Singularity-free R_nb (body FRD -> world NED) at t: uses quaternion interpolation when available (live /est/state),
    // else falls back to unwrapped Euler R_nb_from_rpy (gsc_att_log replay).
    bool R_at(double t, double p[3], gsc::Mat3& R_nb, double max_gap_s = 0.25) const {
        std::vector<S> b;
        {
            std::lock_guard<std::mutex> lk(mu_);
            b.assign(buf_.begin(), buf_.end());
        }
        if (b.empty() || t < b.front().t - max_gap_s || t > b.back().t + max_gap_s) return false;
        size_t hi = 0;
        while (hi < b.size() && b[hi].t < t) ++hi;
        auto R_from_q = [](const double q[4]) {
            const double qw = q[0], qx = q[1], qy = q[2], qz = q[3];
            gsc::Mat3 R;
            R << 1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw),
                 2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw),
                 2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy);
            return R;
        };
        if (hi == 0 || hi == b.size()) {
            const S& s = hi == 0 ? b.front() : b.back();
            for (int i = 0; i < 3; ++i) p[i] = s.p[i];
            R_nb = s.has_q ? R_from_q(s.q) : gsc::R_nb_from_rpy(s.a[0], s.a[1], s.a[2]);
            return true;
        }
        const S &a = b[hi - 1], &c = b[hi];
        const double w = (t - a.t) / (c.t - a.t);
        for (int i = 0; i < 3; ++i) p[i] = a.p[i] + w * (c.p[i] - a.p[i]);
        if (a.has_q && c.has_q) {
            const double dot = a.q[0] * c.q[0] + a.q[1] * c.q[1] + a.q[2] * c.q[2] + a.q[3] * c.q[3];
            const double sg = dot < 0.0 ? -1.0 : 1.0;
            double q[4], n = 0.0;
            for (int k = 0; k < 4; ++k) q[k] = a.q[k] + w * (sg * c.q[k] - a.q[k]), n += q[k] * q[k];
            n = std::sqrt(n);
            if (n > 1e-12) for (int k = 0; k < 4; ++k) q[k] /= n;
            R_nb = R_from_q(q);
            return true;
        }
        double rpy[3];
        if (!pose_at(t, p, rpy, max_gap_s)) return false;
        R_nb = gsc::R_nb_from_rpy(rpy[0], rpy[1], rpy[2]);
        return true;
    }

private:
    struct S {
        double t;
        double p[3], a[3], q[4];
        bool has_q = false;
    };
    mutable std::mutex mu_;
    std::deque<S> buf_;
    size_t cap_ = 400;
};

double pct(std::vector<double> v, double q) {
    if (v.empty()) return NAN;
    std::sort(v.begin(), v.end());
    const double r = q / 100.0 * static_cast<double>(v.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(r)), hi = std::min(lo + 1, v.size() - 1);
    return v[lo] + (r - static_cast<double>(lo)) * (v[hi] - v[lo]);
}

// worker_params: [[name, value, source], ...] (params.apply_export's list); the value as text, "" absent
std::string wp_get(const YAML::Node& wp, const std::string& name) {
    if (!wp || !wp.IsSequence()) return "";
    for (const auto& e : wp)
        if (e.IsSequence() && e.size() >= 2 && e[0].as<std::string>() == name) return e[1].IsNull() ? "" : e[1].as<std::string>();
    return "";
}

}  // namespace gsc_node_detail

class GscNode : public rclcpp::Node {
    // the helpers above, by name (a namespace of their own: ml_gsc_node.cpp compiles this file with the other nodes' in one unit)
    using EstHistory = gsc_node_detail::EstHistory;
    static double mono() { return gsc_node_detail::mono(); }
    static bool file_exists(const std::string& p) { return gsc_node_detail::file_exists(p); }
    static bool ends_with(const std::string& s, const std::string& e) { return gsc_node_detail::ends_with(s, e); }
    static double pct(std::vector<double> v, double q) { return gsc_node_detail::pct(std::move(v), q); }
    static std::string wp_get(const YAML::Node& wp, const std::string& name) { return gsc_node_detail::wp_get(wp, name); }
    static constexpr const char* GSC_METHOD = "amodal+gsc";
    static constexpr int64_t STAMP_TOL_NS = 1000000;   // one capture: the primary's stamp within 1 ms (frames are 33 ms apart)

public:
    // primary_in_process: the primary detector is in this process and hands its frames to primary_frame() (ml_gsc_node); false: they
    // come from /vision/sightings (gsc_node alone)
    explicit GscNode(bool primary_in_process = false) : Node("gsc"), clock_(*this), events_(*this, clock_), primary_in_process_(primary_in_process) {
        gsc::fast::green_bind();       // ml_gsc_node gsc_green_sms:=: the net's stream and buffers in its green context (else nothing)
        const YAML::Node b = load_bundle(*this);
        bp_ = std::make_unique<aigp::BundleParams>(*this, b);
        const YAML::Node v = b["vision"];
        if (!v || !v["map_mode"] || !v["map_mode"].as<bool>())
            throw std::runtime_error("gsc: the bundle needs a `vision` section in map mode (--gate-source camera --gate-map)");
        std::string repo = declare_parameter<std::string>("repo", "");
        if (repo.empty()) {
            std::ifstream f(ament_index_cpp::get_package_share_directory("aigp_nodes") + "/repo_path.txt");
            std::getline(f, repo);
        }
        auto in_repo = [&](const std::string& p) { return (p.empty() || p[0] == '/') ? p : repo + "/" + p; };
        const std::string onnx = in_repo(bp_->get<std::string>("gsc_onnx", "models/learned/gsc_e2l_640x384.qb_int8.onnx"));
        std::string engine = in_repo(bp_->get<std::string>("gsc_engine", ""));
        const bool fp16 = bp_->get<bool>("gsc_fp16", true);
        const int threads = static_cast<int>(bp_->get<int64_t>("gsc_threads", 4));
        max_hz_ = bp_->get<double>("gsc_max_hz", 30.0);
        // frame_deadline_ms (launch frame_deadline_ms:=, default 33.3; 0 off; native/common/frame_deadline.hpp): each of GSC's three
        // stages (the net, the chain, the publisher) finishes a frame within this of picking it up; the chain cuts its far groups
        // to make it (the nearest always runs), the publisher's wait for the primary's frame ends with it
        deadline_ms_ = bp_->get<double>("frame_deadline_ms", 33.3);
        if (!std::isfinite(deadline_ms_) || deadline_ms_ < 0.0)
            throw std::runtime_error("gsc: frame_deadline_ms must be 0 (off) or a positive number of ms");
        jpeg_q_ = static_cast<int>(bp_->get<int64_t>("gsc_jpeg_q", 0));
        near_owner_ = bp_->get<bool>("gsc_near_owner", true);
        const std::string policy = bp_->get<std::string>("gsc_policy", "frame");
        if (policy != "frame" && policy != "owner") throw std::runtime_error("gsc: gsc_policy " + policy + ": frame | owner");
        frame_policy_ = policy == "frame";
        owner_wait_s_ = bp_->get<double>("gsc_owner_wait_s", 0.5);
        max_age_s_ = bp_->get<double>("gsc_max_age_ms", 40.0) * 1e-3;
        slack_s_ = bp_->get<double>("gsc_frame_slack_ms", 1e3 / 30.0) * 1e-3;
        const double oosm_ms = bp_->get<double>("gsc_oosm_ms", -1.0);
        stats_path_ = declare_parameter<std::string>("gsc_stats", "");
        // gsc_att_log (diagnostics, 2026-11-11; replay.launch.py gsc_att:=log): the attitude from the recording's own estimator records
        // (flight.aigplog `est`: px py pz, roll / pitch / yaw deg, as tools/ros2/probe_clip.py reads them), moved onto this session's clock
        // by gsc_att_rec_t0 / gsc_att_t_start as the replay moves the pictures, instead of /est/state: GSC's input then no longer depends on
        // the live estimator (whose state depends on which rows it fused and when), so two replays give GSC the same attitude; and the
        // RANSAC draws are keyed on the recording's capture time, not this session's (which differs from launch to launch)
        const std::string att_log = declare_parameter<std::string>("gsc_att_log", "");
        if (!att_log.empty()) {
            const double rec_t0 = declare_parameter<double>("gsc_att_rec_t0", 0.0), t_start = declare_parameter<double>("gsc_att_t_start", 0.0);
            est_.set_cap(static_cast<size_t>(1) << 30);
            aigplog::LogReader rd(att_log, true);
            aigplog::Record r;
            auto num = [](const aigplog::Value& x) {
                if (std::holds_alternative<double>(x)) return std::get<double>(x);
                if (std::holds_alternative<int64_t>(x)) return static_cast<double>(std::get<int64_t>(x));
                return static_cast<double>(NAN);
            };
            while (rd.next(r)) {
                if (r.type != aigplog::Record::DATA || r.topic != "est") continue;
                std::map<std::string, double> f;
                for (size_t i = 0; i < r.fields.size() && i < r.values.size(); ++i) f[r.fields[i]] = num(r.values[i]);
                const double p[3] = {f["px"], f["py"], f["pz"]};
                const double rpy[3] = {f["roll_deg"] * M_PI / 180.0, f["pitch_deg"] * M_PI / 180.0, f["yaw_deg"] * M_PI / 180.0};
                if (!std::isfinite(p[0]) || !std::isfinite(rpy[0])) continue;
                est_.add(t_start + (static_cast<double>(r.timestamp_ns) * 1e-9 - rec_t0), p, rpy);
                key_shift_s_ = rec_t0 - t_start;
                ++n_att_log_;
            }
            if (n_att_log_ == 0) throw std::runtime_error("gsc: gsc_att_log " + att_log + " has no est records");
        }
        const std::string dump = declare_parameter<std::string>("gsc_dump", "");
        if (!dump.empty()) {
            dump_.open(dump);
            if (!dump_) throw std::runtime_error("gsc: cannot write gsc_dump " + dump);
        }
        std::string cam = bp_->get<std::string>("gsc_cam", "");
        // the solver's run-time switches (native/gsc/gsc_options.hpp; environment variables GSC_FAST_* / GSC_GREEN_SMS until
        // 2026-11-11), before the first kernel. The defaults are the flown values
        {
            gsc::Options o = gsc::options();
            // "stride,top", or a bare stride: `-p NAME:=0` reaches the node as an integer, so the type is dynamic
            auto stride_top = [this](const char* name, const char* dflt, gsc::StrideTop cur) {
                rcl_interfaces::msg::ParameterDescriptor d;
                d.dynamic_typing = true;
                (void)d;
                return gsc::parse_stride_top(bp_->get<std::string>(name, dflt), cur);
            };
            o.fast_preempt = stride_top("gsc_fast_preempt", "8,64", o.fast_preempt);
            o.fast_print_pre = stride_top("gsc_fast_print_pre", "4,16", o.fast_print_pre);
            o.fast_ref_sub = stride_top("gsc_fast_ref_sub", "1,2", o.fast_ref_sub);
            o.fast_preempt_check = bp_->get<bool>("gsc_fast_preempt_check", false);
            o.fast_print_check = bp_->get<bool>("gsc_fast_print_check", false);
            o.green_sms = static_cast<int>(bp_->get<int64_t>("gsc_green_sms", 0));
            gsc::set_options(o);
        }
        gsc::fast::green_bind();       // gsc_green_sms:= (gsc_node alone): the net's engine loads into the green context (else nothing)
        const YAML::Node est = b["est"];
        double est_oosm_s = 0.0;
        if (est["settings"] && est["settings"]["oosm_s"] && !est["settings"]["oosm_s"].IsNull()) est_oosm_s = est["settings"]["oosm_s"].as<double>();
        oosm_s_ = oosm_ms < 0 ? est_oosm_s : oosm_ms * 1e-3;
        if (oosm_s_ > est_oosm_s + 1e-9)
            throw std::runtime_error("gsc: gsc_oosm_ms is above the estimator's out-of-sequence window: its rows would be refused late");
        cam_dt_s_ = v["cam_dt_s"].as<double>();

        // the camera: the detector's calibration file (camera_model.py's resolution from the detector's params), a name, or a file
        const YAML::Node wp = v["detector"]["worker_params"];
        const std::string cal = repo + "/calibration/";
        std::string cam_path;
        if (cam.empty()) {
            if (wp_get(wp, "DET_CALIB") == "0" || wp_get(wp, "DET_CALIB") == "false")
                throw std::runtime_error("gsc: the detector runs the sim pinhole (DET_CALIB=0): give gsc_cam:=NAME|FILE");
            cam_path = in_repo(wp_get(wp, "DET_CALIB_JSON"));
            if (cam_path.empty()) {
                std::string drone = wp_get(wp, "AIGP_DRONE");
                if (drone.empty()) {                     // the board's ~/.drone_name (the home directory from the account, not $HOME)
                    std::ifstream f(home_dir() + "/.drone_name");
                    std::getline(f, drone);
                    while (!drone.empty() && (drone.back() == '\r' || drone.back() == ' ' || drone.back() == '\t')) drone.pop_back();
                }
                if (drone.empty())                       // no default drone: neither source names one
                    throw std::runtime_error("gsc: no drone is named: neither the AIGP_DRONE parameter (the bundle's detector worker_params) "
                                             "nor " + home_dir() + "/.drone_name says which drone's calibration to use (or give gsc_cam:=NAME|FILE)");
                cam_path = cal + drone + "/camera_intrinsics.json";
            }
            cam = "detector";
        } else {
            const std::string named = cal + cam + "/camera_intrinsics.json";
            cam_path = cam == "gollum_old" ? cal + "gollum/archive/2026-09-21_before_recal/camera_intrinsics.json" : file_exists(named) ? named : in_repo(cam);
        }
        if (!file_exists(cam_path)) throw std::runtime_error("gsc: no calibration file " + cam_path + " (gsc_cam:=NAME|FILE)");
        cam_ = std::make_unique<gsc::Camera>(gsc::load_camera(cam_path));
        // the mount in force (bundle.py writes camera_model's): est.host.camera_tilt_rad, est.cam_offset
        tilt_deg_ = est["host"]["camera_tilt_rad"].as<double>() * 180.0 / M_PI;
        const auto lv = vec3(est["cam_offset"]);
        lever_ = gsc::Vec3(lv[0], lv[1], lv[2]);
        B_ = gsc::cv_to_body(tilt_deg_);
        for (const auto& g : est["gates"]) {
            const auto p = vec3(g["p"]);
            gates_.push_back({g["label"].as<std::string>(), gsc::Vec3(p[0], p[1], p[2])});
        }

        // the net: an engine file, or the ONNX and its engine beside it (built here when missing, with the parser)
        std::string build_from;
        if (ends_with(onnx, ".engine") || ends_with(onnx, ".plan")) {
            if (engine.empty()) engine = onnx;
        } else {
            if (engine.empty()) engine = onnx.substr(0, onnx.size() - (ends_with(onnx, ".onnx") ? 5 : 0)) + (ends_with(onnx, ".qb_int8.onnx") ? ".int8.engine" : fp16 ? ".fp16.engine" : ".fp32.engine");
            build_from = onnx;
        }
        {   // E2 L FP16 is OBSOLETE (Neel 2026-11-17): selectable for comparison, loudly
            const std::string b = (engine.empty() ? onnx : engine).substr((engine.empty() ? onnx : engine).find_last_of('/') + 1);
            if (b.rfind("gsc_e2l_640x384.", 0) == 0 && b.find("qb_int8") == std::string::npos)
                RCLCPP_ERROR(get_logger(), "OBSOLETE GSC model: gsc_e2l_640x384 FP16, superseded by qb INT8 (Neel 2026-11-17)");
        }
        if (!file_exists(engine) && (build_from.empty() || !file_exists(build_from)))
            throw std::runtime_error("gsc: no E2 L engine at " + engine + " and no ONNX to build it from (gsc_onnx:=PATH)");
        const double t0 = mono();
        const bool built_here = !file_exists(engine);          // the engine is built from the ONNX now (a build leaves a sidecar with its sha256)
        net_ = std::make_unique<gsc::GscNetGpu>(engine, build_from, fp16, 0.3f, true);
        const std::string stale = (built_here || build_from.empty()) ? std::string() : aigp::stale_engine_warning(engine, build_from);
        if (!stale.empty()) RCLCPP_ERROR(get_logger(), "gsc: %s", stale.c_str());
        {   // the engine actually loaded: its sha256 (and, when built here, the sidecar a build must leave), into the run log
            const std::string esha = aigp::sha256_file(engine);
            if (built_here) {
                const std::string osha = build_from.empty() ? std::string() : aigp::sha256_file(build_from);
                std::ofstream sc(engine + ".json");
                sc << "{\n \"sha256\": \"" << esha << "\",\n \"onnx\": \"" << json_esc(build_from) << "\",\n \"onnx_sha256\": \"" << osha
                   << "\",\n \"precision\": \"" << (ends_with(onnx, ".qb_int8.onnx") ? "int8" : (fp16 ? "fp16" : "fp32"))
                   << "\",\n \"builder\": \"gsc_node (native/gsc/net/gsc_net.cpp build_engine)\"\n}\n";
            }
            events_("engine_loaded", "{\"node\": \"gsc\", \"engine\": \"" + json_esc(engine) + "\", \"sha256\": \"" + esha + "\", \"built_here\": " +
                                         (built_here ? "true" : "false") + ", \"gsc_threads\": " + std::to_string(threads) + ", \"fp16\": " + (fp16 ? "true" : "false") +
                                         ", \"dense_stage\": \"cuda (TensorRT engine, GSC net)\"}");
        }
        // cuda_graph:= (default true): the net's GPU part replayed as a CUDA graph captured at set-up (gsc_net.hpp prepare_graphs, below,
        // before any worker starts; never mid-run); false: one launch per kernel. Bit-identical cells either way.
        net_->set_cuda_graph(bp_->get<bool>("cuda_graph", true));
        if (!gsc::set_fast(true))
            throw std::runtime_error("gsc: the real-time solver is not available (no CUDA device, or built without gsc_fast.cu)");
        // the solver's two opt-in switches (lever 3; native/gsc/gsc_fastpath.hpp): defaults off = the bit-identical default path
        fast_solve1_ = bp_->get<bool>("gsc_fast_solve1", false);
        fast_ncand_ = static_cast<int>(bp_->get<int64_t>("gsc_fast_ncand", 0));
        if (fast_ncand_ < 0) throw std::runtime_error("gsc: gsc_fast_ncand must be 0 (off) or a candidate cap >= 1");
        gsc::set_fast_solve1(fast_solve1_);
        gsc::set_fast_ncand(fast_ncand_);
        // E2g ring-bg's bar (gsc_decide G_BG_MAX): 0.50 since 2026-12-08 (0.25 flew 0185); docs/history/decisions.md
        const double e2g_bg_max = bp_->get<double>("gsc_e2g_bg_max", 0.50);
        if (!(e2g_bg_max > 0.0 && e2g_bg_max <= 1.0)) throw std::runtime_error("gsc: gsc_e2g_bg_max must be in (0, 1]");
        gsc::dec::set_e2g_bg_max(e2g_bg_max);
        events_("node_params", bp_->json());
        gsc::ChainConfig cc;
        cc.calib_json = repo + "/native/gsc/calib/gsc_e2l_calib.json";
        cc.print_png = repo + "/tools/ros2/venue/gate_face.png";
        cc.threads = threads;
        cc.inner = 1;
        cc.real = true;
        cc.set_name = "ros";
        chain_ = std::make_unique<gsc::Chain>(cc);
        {   // every lazy cost before the first frame
            std::vector<uint8_t> pic(640 * 360 * 3, 0);
            gsc::NetCells cells;
            std::vector<uint8_t> pic640;
            net_->run(pic.data(), 640, 360, 640 * 3, cells, pic640);
            chain_->publish(*cam_, cells.view(), pic640.data(), nullptr, 0);
        }
        {   // the CUDA graphs, captured here while nothing else in the process runs CUDA work: the camera's tap (the bundle's
            // vision.tap_width, the sensor's aspect; the full sensor picture when there is no tap) and 640 x 360 (the JPEG path)
            const YAML::Node vc = b["vision"]["camera"];
            const int sw = vc && vc["width"] ? vc["width"].as<int>() : 1920, sh = vc && vc["height"] ? vc["height"].as<int>() : 1080;
            const int tw = b["vision"]["tap_width"] ? b["vision"]["tap_width"].as<int>() : 0;
            const int w = tw > 0 ? tw : sw, h = static_cast<int>(std::lround(static_cast<double>(sh) * w / sw));
            net_->prepare_graphs({{w, h, w * 3}, {640, 360, 640 * 3}});
        }
        t_warm_ = mono() - t0;

        pub_ = create_publisher<aigp_msgs::msg::SightingArray>("/vision/sightings", qos_sightings());
        g_img_ = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
        g_aux_ = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
        rclcpp::SubscriptionOptions io, ao;
        io.callback_group = g_img_;
        io.use_intra_process_comm = rclcpp::IntraProcessSetting::Enable;     // ml_gsc_node: the camera is in this process
        ao.callback_group = g_aux_;
        img_sub_ = create_subscription<sensor_msgs::msg::Image>(
            "/camera/image", qos_image(), [this](sensor_msgs::msg::Image::ConstSharedPtr m) { on_image(std::move(m)); }, io);
        if (n_att_log_ == 0)
            est_sub_ = create_subscription<aigp_msgs::msg::EstimatorState>(
                "/est/state", rclcpp::QoS(rclcpp::KeepLast(50)).reliable(),
                [this](aigp_msgs::msg::EstimatorState::SharedPtr m) {
                    est_.add_q(time_of(m->header.stamp), m->p.data(), m->rpy.data(), m->q.data());
                }, ao);
        if (!primary_in_process_)
            sig_sub_ = create_subscription<aigp_msgs::msg::SightingArray>(
                "/vision/sightings", rclcpp::QoS(rclcpp::KeepLast(50)).reliable(),
                [this](aigp_msgs::msg::SightingArray::SharedPtr m) { on_sightings(*m); }, ao);
        tilt_sub_ = create_subscription<std_msgs::msg::Float64>(
            "/est/camera_tilt", qos_status_latched(), [this](std_msgs::msg::Float64::SharedPtr m) { tilt_deg_ = m->data * 180.0 / M_PI; }, ao);
        worker_ = std::thread([this] {
            gsc::fast::green_bind();
            run();
        });
        chainer_ = std::thread([this] {
            gsc::fast::green_bind();
            chainer();
        });
        publisher_ = std::thread([this] { publisher(); });
        status_pub_ = create_publisher<std_msgs::msg::String>("/vision/gsc_status", qos_status_latched());
        std_msgs::msg::String ready;
        ready.data = "engine " + engine + " loaded, its CUDA graphs captured";
        status_pub_->publish(ready);
        RCLCPP_INFO(get_logger(),
                    "gsc: E2 L %s (%s) on the GPU, chain C++ / CUDA (%d group threads), camera %s (%s, tilt %.2f deg, lever %.3f %.3f %.3f), "
                    "at most %.1f Hz, JPEG q %d, %s, %s, the primary's frames %s%s%s; warm-up %.2f s",
                    engine.c_str(), net_->info().c_str(), threads, cam.c_str(), cam_path.c_str(), tilt_deg_.load(), lever_[0], lever_[1], lever_[2],
                    max_hz_, jpeg_q_, frame_policy_ ? "rows only on frames the primary did not range (gsc_policy frame)" : (near_owner_ ? "near-owner" : "all rows"),
                    oosm_s_ > 0 ? ("rows fresh within " + std::to_string(static_cast<int>(oosm_s_ * 1e3)) + " ms of the capture (the estimator's "
                                   "out-of-sequence window)").c_str()
                                : ("rows fresh within " + std::to_string(static_cast<int>(max_age_s_ * 1e3)) + " ms of the capture or " +
                                   std::to_string(slack_s_ * 1e3) + " ms of the primary's row").c_str(),
                    primary_in_process_ ? "in process (ml_gsc_node)" : "from /vision/sightings",
                    n_att_log_ > 0 ? (", the attitude from the recording's est records (" + std::to_string(n_att_log_) + ", gsc_att_log)").c_str() : "",
                    gsc::fast::green_sm_count() > 0 ? (", green context " + std::to_string(gsc::fast::green_sm_count()) + " SMs").c_str() : "",
                    t_warm_);
    }

    ~GscNode() override {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        if (worker_.joinable()) worker_.join();
        if (chainer_.joinable()) chainer_.join();
        if (publisher_.joinable()) publisher_.join();
        write_stats();
        RCLCPP_INFO(get_logger(), "%s", summary().c_str());
    }

    // the primary detector's frame, from the same process (ml_gsc_node: the detector calls it right after it publishes the frame)
    void primary_frame(const aigp_msgs::msg::SightingArray& m) { on_sightings(m); }

private:
    struct Job {
        int64_t stamp_ns = 0;
        double t_cap = 0, t_arr = 0;
        int w = 0, h = 0;
        size_t step = 0;
        sensor_msgs::msg::Image::ConstSharedPtr img;
    };
    struct Main {
        std::vector<gsc::Vec3> pos;
        std::vector<gsc::Vec3> freed;      // gsc_policy frame: ranged rows the judge freed (frees_frame): they do not own the frame, only their own gate is dropped
        double t_arr = 0;
    };
    struct Netted {                    // a frame through the net, for the chain stage
        int64_t stamp_ns = 0;
        double t_cap = 0, t_arr = 0, t0 = 0;
        gsc::NetCells cells;
        std::vector<uint8_t> pic640;
        gsc::NetTiming nt;
    };
    struct Done {                      // a solved frame for the publisher
        int64_t stamp_ns = 0;
        double t_cap = 0, t_arr = 0, t0 = 0, t_comp = 0;
        std::vector<gsc::Inst> insts;
        std::array<double, 8> stage{};
    };

    double now() const { return clock_.now(); }

    void on_sightings(const aigp_msgs::msg::SightingArray& m) {
        for (const auto& s : m.sightings)
            if (s.method.rfind(GSC_METHOD, 0) == 0) return;          // our own frames
        Main x;
        x.t_arr = now();
        for (const auto& s : m.sightings)
            if (s.range_trusted && s.method.find("amodal") == std::string::npos)
                (frame_policy_ && s.frees_frame ? x.freed : x.pos).emplace_back(s.pos_body[0], s.pos_body[1], s.pos_body[2]);
        const int64_t stamp = ns_of(m.header.stamp);
        if (dump_.is_open()) dump_primary(stamp, m);
        {
            std::lock_guard<std::mutex> lk(mu_);
            main_[stamp] = std::move(x);
            main_newest_ = std::max(main_newest_, stamp);
            while (main_.size() > 120) main_.erase(main_.begin());
        }
        cv_.notify_all();
    }

    // One wall-clock frame decision into the run log (an event of kind frame_decision: the frame's capture stamp, the stage, what was
    // decided, why). Recording only: nothing here changes a decision. Thread-safe (the publisher is).
    void log_decision(int64_t stamp_ns, const char* stage, const char* decision, const std::string& reason) {
        char b[160];
        std::snprintf(b, sizeof b, "{\"stamp_ns\": %lld, \"stage\": \"%s\", \"decision\": \"%s\", \"reason\": \"", static_cast<long long>(stamp_ns), stage, decision);
        events_("frame_decision", std::string(b) + json_esc(reason) + "\"}");
    }

    void on_image(sensor_msgs::msg::Image::ConstSharedPtr m) {
        if (m->encoding != "bgr8") {
            RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "gsc: /camera/image is %s, not bgr8", m->encoding.c_str());
            return;
        }
        Job j;
        j.t_arr = now();
        j.stamp_ns = ns_of(m->header.stamp) + std::llround(cam_dt_s_ * 1e9);
        {   // the capture time as a message stamp carries it (sec + nanosec, as the detector's rows and every frame's header read
            // back): the same double as the primary's row of this image, so both fall in one capture epoch (test_capture_stamp)
            builtin_interfaces::msg::Time ts;
            ts.sec = static_cast<int32_t>(j.stamp_ns / 1000000000LL);
            ts.nanosec = static_cast<uint32_t>(j.stamp_ns % 1000000000LL);
            j.t_cap = time_of(ts);
        }
        j.w = static_cast<int>(m->width);
        j.h = static_cast<int>(m->height);
        j.step = m->step;
        j.img = std::move(m);
        int64_t replaced_ns = -1;
        {
            std::lock_guard<std::mutex> lk(mu_);
            ++n_in_;
            gaps_.add(j.t_cap);            // camera frames that never reached this node (the image topic is keep-last 1)
            if (pending_) {
                ++n_replaced_;
                replaced_ns = pending_->stamp_ns;
            }
            pending_ = std::make_unique<Job>(std::move(j));
        }
        if (replaced_ns >= 0) log_decision(replaced_ns, "net_input", "skipped", "a newer frame arrived before the net took it (newest wins)");
        cv_.notify_all();
    }

    void run() {
        int64_t last_ns = -1;
        while (true) {
            std::unique_ptr<Job> job;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this] { return stop_ || pending_ != nullptr; });
                if (stop_) return;
                job = std::move(pending_);
            }
            // gsc_max_hz, newest-frame (2026-11-17): a frame captured less than 0.75 / max_hz after the last one taken is skipped and
            // counted; the newest frame is never held back. The old form slept 1 / max_hz from the last pick-up with the frame in
            // hand: at 30 Hz against a 30.05 Hz camera each frame waited longer than the one before (a 28 -> 62 ms sawtooth)
            if (max_hz_ > 0 && last_ns >= 0 && job->stamp_ns - last_ns < std::llround(0.75e9 / max_hz_)) {
                ++n_throttled_;
                log_decision(job->stamp_ns, "net_input", "skipped", "gsc_max_hz throttle: captured less than 0.75 / gsc_max_hz after the last frame taken");
                continue;
            }
            last_ns = job->stamp_ns;
            try {
                process(*job);
                consec_[0] = 0;
            } catch (const std::exception& e) {    // GSC must not take the flight down
                note_error(0, e.what());
            }
        }
    }

    // the primary's frame of this capture: its stamp within STAMP_TOL_NS; caller holds mu_
    const Main* main_key(int64_t stamp_ns) const {
        for (auto it = main_.rbegin(); it != main_.rend(); ++it) {
            if (std::llabs(it->first - stamp_ns) <= STAMP_TOL_NS) return &it->second;
            if (it->first < stamp_ns - STAMP_TOL_NS) return nullptr;
        }
        return nullptr;
    }

    // the longest wait after the capture for the primary's verdict: gsc_owner_wait_s, and never past the point where this frame's rows
    // could still be fused (the out-of-sequence window less 20 ms for the transport and the fusion). NOT the publisher's
    // frame_deadline_ms: at the Orin's speed the primary itself runs past 33 ms, and a deadline-bounded wait abstained on frames the
    // fusion would still have taken (the 2026-11-17 emulation: 76 of 886 frames on 0127 v3_gsc)
    double owner_wait_bound_s() const { return oosm_s_ > 0.0 ? std::min(owner_wait_s_, std::max(0.0, oosm_s_ - 0.02)) : owner_wait_s_; }

    // the primary's frame (copied) or false when it skipped it (published a newer frame first) or had not published it in time;
    // timed_out: the wait ended without the primary's verdict
    bool main_for(int64_t stamp_ns, double t_cap, Main& out, bool* timed_out = nullptr) {
        std::unique_lock<std::mutex> lk(mu_);
        const double until = t_cap + owner_wait_bound_s();
        while (main_key(stamp_ns) == nullptr && main_newest_ <= stamp_ns + STAMP_TOL_NS && now() < until && !stop_)
            cv_.wait_for(lk, std::chrono::milliseconds(1));
        const Main* k = main_key(stamp_ns);
        if (k) {
            out = *k;
            return true;
        }
        if (main_newest_ > stamp_ns + STAMP_TOL_NS) ++n_main_skipped_;
        else if (timed_out) *timed_out = true;
        return false;
    }

    bool fresh(double t_cap, bool has_main, double t_main) const {
        const double t = now();
        if (oosm_s_ > 0.0) return t - t_cap <= oosm_s_;
        return (t - t_cap <= max_age_s_) || (has_main && t - t_main <= slack_s_);
    }

    // the net stage (the worker thread): the picture's GPU path; its result goes to the chain stage's one slot (newest wins)
    void process(const Job& j) {
        const auto t_pick = aigp::dl::clk::now();
        auto n = std::make_unique<Netted>();
        n->stamp_ns = j.stamp_ns;
        n->t_cap = j.t_cap;
        n->t_arr = j.t_arr;
        n->t0 = mono();
        net_->run(j.img->data.data(), j.w, j.h, j.step, n->cells, n->pic640, &n->nt);
        if (jpeg_q_ > 0) {             // the batch's pictures: JPEG q round trip, the net on that
            std::vector<uint8_t> buf;
            const cv::Mat m(360, 640, CV_8UC3, n->pic640.data());
            cv::imencode(".jpg", m, buf, {cv::IMWRITE_JPEG_QUALITY, jpeg_q_});
            const cv::Mat d = cv::imdecode(buf, cv::IMREAD_COLOR);
            gsc::NetTiming nt2;
            net_->run(d.data, 640, 360, d.step, n->cells, n->pic640, &nt2);
            n->nt.total += nt2.total;
        }
        if (deadline_ms_ > 0.0) {          // the net cannot be cut: only measured and counted
            const double ms = aigp::dl::ms_between(t_pick, aigp::dl::clk::now());
            std::lock_guard<std::mutex> lk(st_mu_);
            st_net_.add(ms, false, ms > deadline_ms_);
        }
        int64_t replaced_ns = -1;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (netted_) {
                ++n_replaced_;
                replaced_ns = netted_->stamp_ns;
            }
            netted_ = std::move(n);
        }
        if (replaced_ns >= 0) log_decision(replaced_ns, "solver_input", "skipped", "a newer netted frame arrived before the solver took it (newest wins)");
        cv_.notify_all();
    }

    // the chain stage (the chainer thread): the solver on the newest netted frame, while the worker runs the net on the next one
    void chainer() {
        while (true) {
            std::unique_ptr<Netted> n;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this] { return stop_ || netted_ != nullptr; });
                if (stop_) return;
                n = std::move(netted_);
            }
            try {
                solve(*n);
                consec_[1] = 0;
            } catch (const std::exception& e) {
                note_error(1, e.what());
            }
        }
    }

    void solve(const Netted& j) {
        const double t0 = j.t0;
        const auto t_pick = aigp::dl::clk::now();
        if (deadline_ms_ > 0.0 && oosm_s_ > 0.0 && now() - j.t_cap > oosm_s_) {
            ++n_stale_early_;              // already past the estimator's out-of-sequence window: its rows could only be dropped
            log_decision(j.stamp_ns, "solver_input", "dropped", "already past the out-of-sequence window at pick-up (frame_deadline_ms)");
            return;
        }
        // the attitude record at the capture
        gsc::Att att;
        bool has_att = false;
        double p[3];
        gsc::Mat3 R_nb;
        if (est_.R_at(j.t_cap, p, R_nb)) {
            att = gsc::att_record(R_nb, gsc::Vec3(p[0], p[1], p[2]), tilt_deg_, lever_, gates_);
            has_att = true;
        } else {
            ++n_noatt_;
        }
        const gsc::NetTiming& nt = j.nt;
        // the draws' key: the capture time in ms (with gsc_att_log the recording's capture time, so two replays draw the same samples)
        const long long key = n_att_log_ > 0 ? std::llround((static_cast<double>(j.stamp_ns) * 1e-9 + key_shift_s_) * 1e3) : j.stamp_ns / 1000000;
        gsc::ChainTiming ct;
        if (deadline_ms_ > 0.0) chain_->set_deadline(aigp::dl::Deadline::after(t_pick, deadline_ms_ - reserve_.ms()));
        std::vector<gsc::Inst> insts = chain_->publish(*cam_, j.cells.view(), j.pic640.data(), has_att ? &att : nullptr, key, &ct);
        if (deadline_ms_ > 0.0) {
            const double ms = aigp::dl::ms_between(t_pick, aigp::dl::clk::now());
            const bool cut = ct.n_cut_admit + ct.n_cut_late > 0;
            if (cut) {
                reserve_.update(ms - deadline_ms_);
                log_decision(j.stamp_ns, "solver", "cut", "frame_deadline_ms: " + std::to_string(ct.n_cut_admit) + " group(s) not admitted, " + std::to_string(ct.n_cut_late) +
                             " cut late of " + std::to_string(ct.n_groups) + "; took " + std::to_string(ms) + " ms");
            }
            std::lock_guard<std::mutex> lk(st_mu_);
            st_chain_.add(ms, cut, ms > deadline_ms_);
            if ((cut || ms > deadline_ms_) && cut_frames_.size() < 20000)
                cut_frames_.push_back({j.t_cap, ms, static_cast<double>(ct.n_groups), static_cast<double>(ct.n_cut_admit), static_cast<double>(ct.n_cut_late)});
            if (cut_groups_.size() < 20000) cut_groups_.push_back({j.t_cap, ct.cut_groups});
            n_groups_ += ct.n_groups;
            n_cut_admit_ += ct.n_cut_admit;
            n_cut_late_ += ct.n_cut_late;
        }
        Done d;
        d.stamp_ns = j.stamp_ns;
        d.t_cap = j.t_cap;
        d.t_arr = j.t_arr;
        d.t0 = t0;
        d.t_comp = mono() - t0;
        d.insts = std::move(insts);
        d.stage = {nt.total, ct.prep, ct.s1, ct.e2f_e2g, ct.r0p, ct.e2h, ct.decide, ct.total};
        ++n_done_;
        {   // the near-owner wait (the primary's frame of this capture) runs on the publisher thread: the next frame is solved meanwhile
            std::lock_guard<std::mutex> lk(mu_);
            // a backstop only (each stage meets frame_deadline_ms, so this never fills): the oldest solved frame goes first
            while (deadline_ms_ > 0.0 && done_.size() >= 4) {
                log_decision(done_.front().stamp_ns, "publisher_input", "dropped", "backstop: the publisher is 4 frames behind");
                done_.pop_front();
                ++n_done_dropped_;
            }
            done_.push_back(std::move(d));
        }
        cv_.notify_all();
    }

    std::string last_error_copy() {
        std::lock_guard<std::mutex> lk(err_mu_);
        return last_error_;
    }
    static std::string json_esc(const std::string& x) {
        std::string o;
        for (const char ch : x) {
            if (ch == '"' || ch == '\\') o += '\\', o += ch;
            else if (static_cast<unsigned char>(ch) < 0x20) o += ' ';
            else o += ch;
        }
        return o;
    }

    // A frame's error in one of the three stages (0 the net, 1 the solver, 2 the publisher). GSC never takes the process down, but
    // it must not die quietly behind a live main net either: every error is counted (n_errors, per stage in a row, the last text in
    // gsc_stats); the first is logged at ERROR, then at most one ERROR line every 5 s; a stage failing 30 frames in a row (a sticky
    // CUDA error, say) is logged at ERROR as GSC producing nothing. Warn only: the mode stays what the launch set (no switch).
    void note_error(int stage, const char* what) {
        static const char* names[3] = {"net", "solver", "publisher"};
        const long n = ++n_errors_;
        const long c = ++consec_[stage];
        double now = mono();
        bool log = false;
        {
            std::lock_guard<std::mutex> lk(err_mu_);
            last_error_ = std::string(names[stage]) + ": " + what;
            if (n == 1 || now - t_err_log_ >= 5.0 || c == 30) {
                log = true;
                t_err_log_ = now;
            }
        }
        if (!log) return;
        if (c >= 30)
            RCLCPP_ERROR(get_logger(), "gsc: the %s has failed %ld frames in a row (%ld errors in all; last: %s): GSC is producing no rows; "
                         "the main net is unaffected and the mode is unchanged", names[stage], c, n, what);
        else
            RCLCPP_ERROR(get_logger(), "gsc: %s error (%ld in all, %ld in a row): %s", names[stage], n, c, what);
    }

    // the publisher: each solved frame in capture order -- the near-owner rule, the row-age check, the sightings
    void publisher() {
        while (true) {
            Done d;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this] { return stop_ || !done_.empty(); });
                if (done_.empty()) return;            // stop_ and nothing left
                d = std::move(done_.front());
                done_.pop_front();
            }
            try {
                finish(d);
                consec_[2] = 0;
            } catch (const std::exception& e) {
                note_error(2, e.what());
            }
        }
    }

    void finish(const Done& j) {
        const double t0 = j.t0, t_comp = j.t_comp;
        const std::vector<gsc::Inst>& insts = j.insts;
        const auto t_pick = aigp::dl::clk::now();
        Main got;
        bool timed_out = false;
        const bool waits = (near_owner_ || frame_policy_) && !insts.empty();
        const double t_wait0 = now();
        const bool has_main = waits ? main_for(j.stamp_ns, j.t_cap, got, &timed_out) : false;
        if (waits) {
            const double waited_ms = (now() - t_wait0) * 1e3;
            char r[160];
            std::snprintf(r, sizeof r, "waited %.1f ms for the primary's verdict (bound %.0f ms after the capture)", waited_ms, owner_wait_bound_s() * 1e3);
            log_decision(j.stamp_ns, "owner_wait", timed_out ? "timeout_abstain" : (has_main ? "primary_found" : "primary_skipped_frame"), r);
        }
        if (deadline_ms_ > 0.0) {
            const double ms = aigp::dl::ms_between(t_pick, aigp::dl::clk::now());
            std::lock_guard<std::mutex> lk(st_mu_);
            st_pub_.add(ms, timed_out, ms > deadline_ms_);
        }
        std::vector<gsc::Inst> kept;
        if (timed_out) {
            // the primary's verdict on this capture did not come while the rows could still be fused: GSC abstains (the rows would be
            // stale, as they were when the 0.5 s wait ran out before), never fills a frame the primary may have ranged
            ++n_owner_timeout_;
        } else if (frame_policy_ && has_main && !got.pos.empty())
            n_dropped_mainfix_ += static_cast<long>(insts.size());   // the primary has a ranged fix on this frame: GSC abstains
        else if (frame_policy_ && has_main && !got.freed.empty())
            kept = gsc::owned(insts, B_, lever_, got.freed, false);   // bd_arms --policy frame: only the freed gate's own instances go
        else
            kept = gsc::owned(insts, B_, lever_, near_owner_ && !frame_policy_ && has_main ? got.pos : std::vector<gsc::Vec3>{});
        if (!frame_policy_) n_dropped_owner_ += static_cast<long>(insts.size() - kept.size());
        const bool is_fresh = fresh(j.t_cap, has_main, got.t_arr);
        if (dump_.is_open()) dump_solved(j, has_main, got, kept, is_fresh);
        {
            std::lock_guard<std::mutex> lk(st_mu_);
            lat_.push_back({(now() - j.t_cap) * 1e3, t_comp * 1e3, (j.t_arr - j.t_cap) * 1e3});
            stages_.push_back(j.stage);
            if (lat_.size() > 20000) lat_.pop_front(), stages_.pop_front();
        }
        if (n_done_ % 100 == 0) write_stats();
        if (kept.empty()) return;
        if (!is_fresh) {               // the row-age check: it would reach the fusion after a newer fix
            ++n_stale_;
            n_stale_rows_ += static_cast<long>(kept.size());
            log_decision(j.stamp_ns, "publish", "rows_dropped_stale", std::to_string(kept.size()) + " row(s) older than the freshness bound (" + std::to_string((now() - j.t_cap) * 1e3) + " ms after the capture)");
            if (n_stale_ == 1 || n_stale_ == 10 || n_stale_ == 100 || n_stale_ % 1000 == 0)
                RCLCPP_WARN(get_logger(), "gsc: %ld frame(s) with rows dropped as stale (last %.0f ms after the capture, computed in %.0f ms)",
                            n_stale_, (now() - j.t_cap) * 1e3, t_comp * 1e3);
            return;
        }
        aigp_msgs::msg::SightingArray out;
        out.header.stamp.sec = static_cast<int32_t>(j.stamp_ns / 1000000000LL);
        out.header.stamp.nanosec = static_cast<uint32_t>(j.stamp_ns % 1000000000LL);
        out.header.frame_id = FRAME_BODY;
        out.frame = -1;
        out.has_level_rp = false;
        for (size_t i = 0; i < kept.size(); ++i) {
            const gsc::SightingFields f = gsc::sighting_fields(kept[i], B_, lever_);
            aigp_msgs::msg::Sighting x;
            x.t_cap = j.t_cap;
            x.frame = -1;
            x.det = static_cast<int32_t>(i);
            for (int c = 0; c < 3; ++c) x.pos_body[c] = f.pos_body[c];
            x.has_normal = false;
            x.range_trusted = true;
            x.range_sigma_m = f.range_sigma_m;
            x.reproj_px = NAN;
            x.area_px = f.area_px;
            x.method = f.method;
            x.opening_center = true;
            x.has_cov = false;
            x.normal_sigma = NAN;
            x.part_k = f.part_k;
            x.part_alias = f.part_alias;
            for (int c = 0; c < 9; ++c) x.part_u[c] = f.part_u[c], x.part_r[c] = f.part_r[c];
            x.part_member = f.part_member;
            out.sightings.push_back(std::move(x));
        }
        out.det_ms = (mono() - t0) * 1e3;
        pub_->publish(out);
        ++n_pub_;
        n_rows_ += static_cast<long>(kept.size());
        if (n_pub_ % 50 == 1) RCLCPP_INFO(get_logger(), "%s", summary().c_str());
    }

    // gsc_dump: one JSON line per primary frame received ("k": "main") and per solved frame ("k": "gsc": every instance's row fields
    // before the policy, the kept ones, has_main, fresh); %.17g so the check sees the numbers as computed
    static void jvec(std::ostream& o, const double* v, int n) {
        o << "[";
        for (int i = 0; i < n; ++i) {
            char b[40];
            std::snprintf(b, sizeof b, "%.17g", v[i]);
            o << (i ? ", " : "") << (std::isfinite(v[i]) ? b : "null");
        }
        o << "]";
    }
    void dump_primary(int64_t stamp, const aigp_msgs::msg::SightingArray& m) {
        std::ostringstream o;
        o << "{\"k\": \"main\", \"stamp_ns\": " << stamp << ", \"frame\": " << m.frame << ", \"s\": [";
        for (size_t i = 0; i < m.sightings.size(); ++i) {
            const auto& s = m.sightings[i];
            o << (i ? ", " : "") << "{\"method\": \"" << s.method << "\", \"rt\": " << (s.range_trusted ? 1 : 0) << ", \"ff\": " << (s.frees_frame ? 1 : 0)
              << ", \"pos\": ";
            jvec(o, s.pos_body.data(), 3);
            o << ", \"nrm\": ";
            if (s.has_normal) jvec(o, s.normal_body.data(), 3);
            else o << "null";
            const double sc[3] = {s.range_sigma_m, s.reproj_px, s.area_px};
            o << ", \"sra\": ";
            jvec(o, sc, 3);
            o << "}";
        }
        o << "]}\n";
        std::lock_guard<std::mutex> lk(dump_mu_);
        dump_ << o.str();
        dump_.flush();
    }
    void dump_solved(const Done& j, bool has_main, const Main& got, const std::vector<gsc::Inst>& kept, bool is_fresh) {
        std::ostringstream o;
        auto rows = [&](const std::vector<gsc::Inst>& v) {
            o << "[";
            for (size_t i = 0; i < v.size(); ++i) {
                const gsc::SightingFields f = gsc::sighting_fields(v[i], B_, lever_);
                o << (i ? ", " : "") << "{\"method\": \"" << f.method << "\", \"member\": \"" << f.part_member << "\", \"k\": " << f.part_k
                  << ", \"alias\": " << (f.part_alias ? 1 : 0) << ", \"pos\": ";
                const double p[3] = {f.pos_body[0], f.pos_body[1], f.pos_body[2]};
                jvec(o, p, 3);
                const double sc[3] = {f.range_m, f.range_sigma_m, f.area_px};
                o << ", \"rsa\": ";
                jvec(o, sc, 3);
                o << ", \"u\": ";
                jvec(o, f.part_u.data(), 9);
                o << ", \"r\": ";
                jvec(o, f.part_r.data(), 9);
                o << "}";
            }
            o << "]";
        };
        o << "{\"k\": \"gsc\", \"stamp_ns\": " << j.stamp_ns << ", \"has_main\": " << (has_main ? 1 : 0) << ", \"main_ranged\": "
          << got.pos.size() << ", \"main_freed\": " << got.freed.size() << ", \"fresh\": " << (is_fresh ? 1 : 0) << ", \"insts\": ";
        rows(j.insts);
        o << ", \"kept\": ";
        rows(kept);
        o << "}\n";
        std::lock_guard<std::mutex> lk(dump_mu_);
        dump_ << o.str();
        dump_.flush();
    }

    std::string summary() {
        std::vector<double> L;
        {
            std::lock_guard<std::mutex> lk(st_mu_);
            for (const auto& x : lat_) L.push_back(x[0]);
        }
        char s[1024];
        std::snprintf(s, sizeof s,
                      "gsc: %ld frames in, %ld solved (%ld replaced by a newer one), %ld published with %ld rows, %ld stale (%ld rows dropped by "
                      "the row-age check), %ld dropped on frames the primary ranged, %ld dropped by the near-owner rule (%ld frames the main net skipped), %ld without an estimator pose, "
                      "%ld errors; capture -> rows p50/p95/max %.1f/%.1f/%.1f ms",
                      n_in_, n_done_.load(), n_replaced_, n_pub_, n_rows_, n_stale_, n_stale_rows_, n_dropped_mainfix_, n_dropped_owner_, n_main_skipped_, n_noatt_,
                      n_errors_.load(), pct(L, 50), pct(L, 95), L.empty() ? NAN : *std::max_element(L.begin(), L.end()));
        std::string out = s;
        if (deadline_ms_ > 0.0) {
            std::lock_guard<std::mutex> lk(st_mu_);
            char d[768];
            std::snprintf(d, sizeof d,
                          "; frame deadline %.1f ms: %ld camera frames never seen, %ld skipped by gsc_max_hz; chain p50/p99/max %.1f/%.1f/%.1f ms, "
                          "%ld of %ld frames cut (%ld of %ld groups: %ld not admitted, %ld late), %ld over; net over %ld, publisher over %ld; "
                          "%ld frames without the primary's verdict in time (abstained), %ld past the out-of-sequence window before solving, "
                          "%ld dropped from the solved queue",
                          deadline_ms_, gaps_.skipped(), n_throttled_.load(), aigp::dl::pct(st_chain_.ms, 50), aigp::dl::pct(st_chain_.ms, 99),
                          st_chain_.ms.empty() ? NAN : *std::max_element(st_chain_.ms.begin(), st_chain_.ms.end()), st_chain_.cut, st_chain_.frames,
                          n_cut_admit_ + n_cut_late_, n_groups_, n_cut_admit_, n_cut_late_, st_chain_.overrun, st_net_.overrun, st_pub_.overrun,
                          n_owner_timeout_.load(), n_stale_early_.load(), n_done_dropped_);
            out += d;
        }
        return out;
    }

    void write_stats() {
        if (stats_path_.empty()) return;
        std::ostringstream o;
        o.precision(6);
        o << "{\"n_in\": " << n_in_ << ", \"n_done\": " << n_done_ << ", \"n_replaced\": " << n_replaced_ << ", \"n_pub\": " << n_pub_
          << ", \"n_rows\": " << n_rows_ << ", \"n_stale\": " << n_stale_ << ", \"n_stale_rows\": " << n_stale_rows_
          << ", \"n_dropped_owner\": " << n_dropped_owner_ << ", \"n_dropped_mainfix\": " << n_dropped_mainfix_ << ", \"n_main_skipped\": " << n_main_skipped_ << ", \"n_noatt\": " << n_noatt_
          << ", \"n_errors\": " << n_errors_.load() << ", \"errors_in_a_row\": [" << consec_[0].load() << ", " << consec_[1].load()
          << ", " << consec_[2].load() << "], \"last_error\": \"" << json_esc(last_error_copy()) << "\", \"warm_up_s\": " << t_warm_ << ", \"max_age_ms\": " << max_age_s_ * 1e3
          << ", \"oosm_ms\": " << oosm_s_ * 1e3 << ", \"slack_ms\": " << slack_s_ * 1e3 << ", \"fast_solve1\": " << (fast_solve1_ ? 1 : 0)
          << ", \"fast_ncand\": " << fast_ncand_ << ", \"cuda_graph\": " << (net_->cuda_graph() ? 1 : 0) << ", \"cuda_graph_active\": "
          << (net_->graph_active() ? 1 : 0) << ", \"cuda_graph_captures\": " << net_->graph_captures() << ", \"cuda_graph_runs\": " << net_->graph_runs()
          << ", \"cuda_plain_runs\": " << net_->plain_runs() << ", \"runtime\": \"cpp\"";
        {   // frame_deadline_ms: the stages' times from pick-up (ms) and what the deadline cut
            std::lock_guard<std::mutex> lk(st_mu_);
            auto num = [](double x) { return std::isfinite(x) ? std::to_string(x) : std::string("null"); };   // JSON has no nan
            auto stage = [&](const char* name, const aigp::dl::StageStats& x) {
                o << ", \"" << name << "\": {\"frames\": " << x.frames << ", \"cut\": " << x.cut << ", \"overrun\": " << x.overrun
                  << ", \"p50\": " << num(aigp::dl::pct(x.ms, 50)) << ", \"p90\": " << num(aigp::dl::pct(x.ms, 90)) << ", \"p99\": "
                  << num(aigp::dl::pct(x.ms, 99)) << ", \"max\": " << num(x.ms.empty() ? NAN : *std::max_element(x.ms.begin(), x.ms.end())) << "}";
            };
            o << ", \"deadline\": {\"frame_deadline_ms\": " << deadline_ms_ << ", \"camera_frames_not_seen\": " << gaps_.skipped()
              << ", \"throttled\": " << n_throttled_.load() << ", \"groups\": " << n_groups_ << ", \"groups_not_admitted\": " << n_cut_admit_
              << ", \"groups_late\": " << n_cut_late_ << ", \"owner_timeout\": " << n_owner_timeout_.load() << ", \"stale_before_solve\": "
              << n_stale_early_.load() << ", \"solved_queue_dropped\": " << n_done_dropped_ << ", \"reserve_ms\": " << reserve_.ms();
            stage("net", st_net_);
            stage("chain", st_chain_);
            stage("publisher", st_pub_);
            o << ", \"cut_frames\": [";             // the chain's frames cut or over: [capture time s, chain ms, groups, not admitted, cut late]
            char b[128];
            for (size_t i = 0; i < cut_frames_.size(); ++i) {
                const auto& c = cut_frames_[i];
                std::snprintf(b, sizeof b, "%s[%.6f, %.2f, %d, %d, %d]", i ? ", " : "", c[0], c[1], static_cast<int>(c[2]), static_cast<int>(c[3]),
                              static_cast<int>(c[4]));
                o << b;
            }
            o << "], \"frame_groups\": [";            // per frame: [capture time s, [[rank, range m (extent), extent px, cells, depth vote m, 0 ran / 1 not admitted / 2 late / 3 ran protected / 4 ran after a drop, published range m (-1 none), stage-1 ms], ...]]
            for (size_t i = 0; i < cut_groups_.size(); ++i) {
                std::snprintf(b, sizeof b, "%s[%.6f, [", i ? ", " : "", cut_groups_[i].first);
                o << b;
                for (size_t k = 0; k < cut_groups_[i].second.size(); ++k) {
                    const auto& c = cut_groups_[i].second[k];
                    std::snprintf(b, sizeof b, "%s[%d, %.2f, %d, %d, %.2f, %d, %.2f, %.2f]", k ? ", " : "", static_cast<int>(c[0]), c[1], static_cast<int>(c[2]),
                                  static_cast<int>(c[3]), c[4], static_cast<int>(c[5]), c[6], c[7]);
                    o << b;
                }
                o << "]]";
            }
            o << "]}";
        }
        o << ", \"frames\": [";
        {
            std::lock_guard<std::mutex> lk(st_mu_);
            bool first = true;
            for (const auto& x : lat_) {
                o << (first ? "" : ", ") << "[" << x[0] << ", " << x[1] << ", " << x[2] << "]";
                first = false;
            }
            o << "], \"stages\": [";
            first = true;
            for (const auto& x : stages_) {
                o << (first ? "" : ", ") << "{\"net\": " << x[0] << ", \"prep\": " << x[1] << ", \"s1\": " << x[2] << ", \"e2f_e2g\": " << x[3]
                  << ", \"r0p\": " << x[4] << ", \"e2h\": " << x[5] << ", \"decide\": " << x[6] << ", \"chain\": " << x[7] << "}";
                first = false;
            }
        }
        o << "]}";
        const std::string tmp = stats_path_ + ".tmp";
        {
            std::ofstream f(tmp);
            if (!f) return;
            f << o.str();
        }
        std::rename(tmp.c_str(), stats_path_.c_str());
    }

    SessionClock clock_;
    EventPub events_;
    std::unique_ptr<aigp::BundleParams> bp_;
    std::unique_ptr<gsc::Camera> cam_;
    std::unique_ptr<gsc::GscNetGpu> net_;
    std::unique_ptr<gsc::Chain> chain_;
    std::vector<std::pair<std::string, gsc::Vec3>> gates_;
    gsc::Mat3 B_;
    gsc::Vec3 lever_;
    // the camera's tilt for the attitude record only: the file's, then /est/camera_tilt. B_ stays at the file's: the estimator's host
    // re-tilts every sighting, so one published at the corrected tilt would be turned twice
    std::atomic<double> tilt_deg_{0.0};
    double cam_dt_s_ = 0, max_hz_ = 30, owner_wait_s_ = 0.5, max_age_s_ = 0.04, slack_s_ = 1.0 / 30, oosm_s_ = 0, t_warm_ = 0;
    int jpeg_q_ = 0, fast_ncand_ = 0;
    bool fast_solve1_ = false;
    bool near_owner_ = true, frame_policy_ = true, primary_in_process_ = false;
    std::string stats_path_;
    std::mutex dump_mu_;
    std::ofstream dump_;
    long n_att_log_ = 0;
    double key_shift_s_ = 0.0;           // gsc_att_log: the recording's clock minus this session's
    EstHistory est_;

    std::mutex mu_;
    std::condition_variable cv_;
    bool stop_ = false;
    std::unique_ptr<Job> pending_;
    std::map<int64_t, Main> main_;
    int64_t main_newest_ = -1;
    std::thread worker_, chainer_, publisher_;
    std::unique_ptr<Netted> netted_;     // the newest frame through the net, not yet solved
    std::deque<Done> done_;              // solved frames waiting for the publisher (capture order)

    std::mutex st_mu_;
    std::deque<std::array<double, 3>> lat_;
    std::deque<std::array<double, 8>> stages_;
    long n_in_ = 0, n_replaced_ = 0, n_pub_ = 0, n_rows_ = 0, n_dropped_owner_ = 0, n_noatt_ = 0, n_stale_ = 0,
         n_stale_rows_ = 0, n_main_skipped_ = 0, n_dropped_mainfix_ = 0;
    std::atomic<long> n_errors_{0};
    std::atomic<long> consec_[3] = {{0}, {0}, {0}};    // each stage's errors in a row (note_error)
    std::mutex err_mu_;
    std::string last_error_;
    double t_err_log_ = -1e9;
    std::atomic<long> n_done_{0};
    // frame_deadline_ms
    double deadline_ms_ = 33.3;
    aigp::dl::Reserve reserve_;          // the chain's tail after its last cut point (chainer thread only)
    aigp::dl::StampGaps gaps_;           // camera frames that never reached this node (mu_)
    aigp::dl::StageStats st_net_, st_chain_, st_pub_;   // st_mu_
    long n_groups_ = 0, n_cut_admit_ = 0, n_cut_late_ = 0, n_done_dropped_ = 0;
    std::vector<std::array<double, 5>> cut_frames_;
    std::vector<std::pair<double, std::vector<std::array<float, 8>>>> cut_groups_;   // every frame's groups (frame_groups)   // frame_deadline_ms: the chain's frames cut or over (gsc_stats' deadline.cut_frames)
    std::atomic<long> n_throttled_{0}, n_owner_timeout_{0}, n_stale_early_{0};

    rclcpp::Publisher<aigp_msgs::msg::SightingArray>::SharedPtr pub_;
    rclcpp::CallbackGroup::SharedPtr g_img_, g_aux_;
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr img_sub_;
    rclcpp::Subscription<aigp_msgs::msg::EstimatorState>::SharedPtr est_sub_;
    rclcpp::Subscription<aigp_msgs::msg::SightingArray>::SharedPtr sig_sub_;
    rclcpp::Subscription<std_msgs::msg::Float64>::SharedPtr tilt_sub_;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr status_pub_;
};

#ifndef AIGP_COMPOSED
int main(int argc, char** argv) {
    aigp::init(argc, argv);
    int rc = 0;
    try {
        auto node = std::make_shared<GscNode>();
        rclcpp::executors::MultiThreadedExecutor ex(rclcpp::ExecutorOptions(), 3);
        ex.add_node(node);
        ex.spin();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "gsc: %s\n", e.what());
        rc = 1;
    }
    rclcpp::shutdown();
    return rc;
}
#endif
