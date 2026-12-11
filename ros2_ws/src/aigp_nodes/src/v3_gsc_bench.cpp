// v3_gsc_bench -- V3's per-frame cost by stage, and v3_gsc's frame (V3 + GSC on one GPU), on a recorded run (2026-11-14;
// docs/runbooks/fly-v3.md "V3 on the GPU"). The same classes and construction as vision_node (gv2::FrameDriver from the bundle's
// vision.detector) and gsc_node (gsc::GscNetGpu + gsc::Chain with the real-time solver, the attitude from the recording's est
// records as gsc_node's gsc_att_log does). Offline tool: no ROS in the measurement (rclcpp is linked for aigp_core's helpers only).
//
//   v3_gsc_bench --bundle V3_GSC_BUNDLE.json --repo REPO --run LOGDIR [--video LOGDIR/camera.mkv] [--start 0] [--n 0 (all)]
//                [--modes v3,gsc,serial,combined] [--rounds 1] [--v3-cuda 0|1] [--v3-threads -1] [--prof 1|0] [--budgets 1|0] [--v3-classical-thread 1|0] [--v3-lane-gpu 1|0]
//                [--v3-gpu-repeat 1] [--v3-gpu-fused 1] [--v3-zero-copy -1|0|1]
//                [--gsc-engine E] [--gsc-cam FILE] [--gsc-threads 4] [--gsc-green-sms 0] [--rows FILE.jsonl] [--stages FILE.csv] [--sq-check FILE.csv] [--v3-fast-solve 1|0] [--v3-gpu-comps 1|0] [--v3-gpu-mask-hyst 1|0] [--v3-gpu-refine 1|0]
//                [--timeline FILE.csv]
//                [--out FILE.json]
//
// The frames are LOGDIR's camera.mkv decoded in order (never seeked), each resized to the bundle's tap (960 x 540, INTER_LINEAR) as
// image_source_node does; [start, start + n) of them are timed (the decode and the resize are outside every timer). Each mode is
// one pass over those frames with a FRESH detector (the localize filter's tracks and the chroma gate's history are per pass, as in a
// run), the modes in turn, `rounds` times.
//   v3        FrameDriver::frame alone. Per frame, wall ms of each stage (DriverFrame / FrameResult's t_* fields) and, with
//             --prof 1, the detector's own per-stage CPU time (gate_v2_core.hpp ProfStage; summed over the pool's threads), and the
//                 classical lane's own breakdown (gn::ProfStage, native/detector/gate_core.hpp: wall ms on the lane, then counts),
//                 the columns cl_<name>
//   gsc       GSC's frame alone (net + chain), the attitude from the log
//   serial    V3's frame then GSC's, one thread: the CPU + GPU work of one frame back to back
//   combined  V3 on this thread and GSC on a second, released together on the same frame (one process, two streams: GSC's at the
//             lowest priority, as gsc_node's); the frame ends when both are done; V3's own latency is reported beside it
// --v3-cuda 0|1 (default 0, as vision_node's v3_cuda parameter): V3's GPU stages (detector_v2/cuda/mask_cuda.hpp); 0 is the
// CPU path. The CUDA path is used only where the module was built with it (gv2::v3_cuda_status()).
// --gsc-green-sms N: the whole process in ONE CUDA green context of N SMs (gsc_fast.hpp green_bind; the Orin NX has 8): every thread
// binds it before its first CUDA call. --rows FILE: V3's published sightings of every frame of the FIRST v3 pass, one JSON line a
// frame, every number at 17 significant digits (tools/replay/v3_rows_compare.py compares two such files).
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <cuda_runtime_api.h>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#include <yaml-cpp/yaml.h>

#include "aigp_nodes/common.hpp"
#include "detector_v2/cuda/lane_cuda.hpp"
#include "detector_v2/cuda/mask_cuda.hpp"
#include "detector_v2/corners_pose.hpp"
#include "detector_v2/frame_driver_load.hpp"
#include "detector_v2/gate_v2_core.hpp"
#include "gsc/cuda/gsc_fast.hpp"
#include "gsc/gsc_chain.hpp"
#include "gsc/gsc_fastpath.hpp"
#include "gsc/net/gsc_net.hpp"
#include "logging/topic_log.hpp"

using namespace aigp;

namespace {

using Clock = std::chrono::steady_clock;
double ms_between(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }

double pct(std::vector<double> v, double q) {
    if (v.empty()) return NAN;
    std::sort(v.begin(), v.end());
    const double r = q / 100.0 * static_cast<double>(v.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(r)), hi = std::min(lo + 1, v.size() - 1);
    return v[lo] + (r - static_cast<double>(lo)) * (v[hi] - v[lo]);
}
double mean(const std::vector<double>& v) {
    double s = 0;
    for (double x : v) s += x;
    return v.empty() ? NAN : s / static_cast<double>(v.size());
}

using Args = std::map<std::string, std::string>;
std::string arg(const Args& a, const std::string& k, const std::string& def = "") {
    const auto it = a.find(k);
    return it == a.end() ? def : it->second;
}

void bind_thread() {
    thread_local const bool b = (gsc::fast::green_bind(), true);
    (void)b;
}

// the recording's pose at each camera.mkv frame (tools/ros2/probe_clip.py's law: the est record interpolated at the frame's
// camera_frame record time; position and roll / pitch / unwrapped yaw linearly)
struct LogPose {
    std::vector<double> t_file;                           // file index -> log time (NaN: no camera_frame record)
    std::vector<double> te;                               // est times
    std::vector<std::array<double, 6>> ev;                // n e d roll pitch yaw(unwrapped), rad
    bool at(size_t k, std::array<double, 6>& p) const {
        if (k >= t_file.size() || te.empty()) return false;
        const double t = t_file[k];
        if (!std::isfinite(t) || t < te.front() || t > te.back()) return false;
        const size_t i = static_cast<size_t>(std::lower_bound(te.begin(), te.end(), t) - te.begin());
        if (i == 0) {
            p = ev[0];
            return true;
        }
        const double w = (t - te[i - 1]) / (te[i] - te[i - 1]);
        for (int j = 0; j < 6; ++j) p[static_cast<size_t>(j)] = ev[i - 1][static_cast<size_t>(j)] + w * (ev[i][static_cast<size_t>(j)] - ev[i - 1][static_cast<size_t>(j)]);
        return true;
    }
};

LogPose load_log_pose(const std::string& run, size_t n_file) {
    LogPose lp;
    int first_frame = 0;
    try {
        const YAML::Node m = YAML::LoadFile(run + "/meta.json");
        if (m["video"] && m["video"]["first_frame"] && !m["video"]["first_frame"].IsNull()) first_frame = m["video"]["first_frame"].as<int>();
    } catch (const std::exception&) {
    }
    std::map<long, double> cams;
    aigplog::LogReader rd(run + "/flight.aigplog", true);
    aigplog::Record r;
    auto num = [](const aigplog::Value& x) {
        if (std::holds_alternative<double>(x)) return std::get<double>(x);
        if (std::holds_alternative<int64_t>(x)) return static_cast<double>(std::get<int64_t>(x));
        return static_cast<double>(NAN);
    };
    double yaw_prev = NAN;
    while (rd.next(r)) {
        if (r.type != aigplog::Record::DATA) continue;
        std::map<std::string, double> f;
        if (r.topic != "est" && r.topic != "camera_frame") continue;
        for (size_t i = 0; i < r.fields.size() && i < r.values.size(); ++i) f[r.fields[i]] = num(r.values[i]);
        const double t = static_cast<double>(r.timestamp_ns) * 1e-9;
        if (r.topic == "camera_frame") {
            if (std::isfinite(f["frame"])) cams[static_cast<long>(f["frame"])] = t;
            continue;
        }
        double y = f["yaw_deg"] * M_PI / 180.0;
        if (!std::isfinite(y) || !std::isfinite(f["px"])) continue;
        if (std::isfinite(yaw_prev)) {
            while (y - yaw_prev > M_PI) y -= 2 * M_PI;
            while (y - yaw_prev < -M_PI) y += 2 * M_PI;
        }
        yaw_prev = y;
        if (!lp.te.empty() && t <= lp.te.back()) continue;
        lp.te.push_back(t);
        lp.ev.push_back({f["px"], f["py"], f["pz"], f["roll_deg"] * M_PI / 180.0, f["pitch_deg"] * M_PI / 180.0, y});
    }
    lp.t_file.assign(n_file, NAN);
    for (size_t i = 0; i < n_file; ++i) {
        const auto it = cams.find(first_frame + static_cast<long>(i));
        if (it != cams.end()) lp.t_file[i] = it->second;
    }
    return lp;
}

// one sighting as text, every number at 17 significant digits (NaN as null)
void put_num(std::ostream& o, double x) {
    if (!std::isfinite(x)) {
        o << "null";
        return;
    }
    char b[40];
    std::snprintf(b, sizeof b, "%.17g", x);
    o << b;
}
void put_sighting(std::ostream& o, const gv2::SightingOut& s) {
    o << "{\"pos\": [";
    for (int i = 0; i < 3; ++i) put_num(o << (i ? ", " : ""), s.pos[i]);
    o << "], \"has_normal\": " << (s.has_normal ? 1 : 0) << ", \"normal\": [";
    for (int i = 0; i < 3; ++i) put_num(o << (i ? ", " : ""), s.normal[i]);
    o << "], \"range_trusted\": " << (s.range_trusted ? 1 : 0) << ", \"range_sigma\": ";
    put_num(o, s.has_sigma ? s.range_sigma : NAN);
    o << ", \"reproj_px\": ";
    put_num(o, s.reproj_px);
    o << ", \"area_px\": ";
    put_num(o, s.area_px);
    o << ", \"method\": \"" << s.method << "\", \"opening_center\": " << (s.opening_center ? 1 : 0) << ", \"frees_frame\": " << (s.frees_frame ? 1 : 0)
      << ", \"has_cov\": " << (s.has_cov ? 1 : 0) << ", \"cov\": [";
    for (int i = 0; i < 9; ++i) put_num(o << (i ? ", " : ""), s.has_cov ? s.cov[i] : NAN);
    o << "], \"normal_sigma\": ";
    put_num(o, s.normal_sigma);
    o << "}";
}

// a one-slot hand-off to the GSC thread: spin (with yields) so the release costs no futex wake-up on either side
struct Gate {
    std::atomic<int> go{-1}, done{-1};
    std::atomic<bool> quit{false};
    std::atomic<long long> end_ns{0};   // the GSC thread's finish of its last frame (steady clock)
};

// the per-frame V3 stage names, in the order of the table (wall ms) and the ProfStage CPU columns read with --prof 1
const char* const kWall[] = {"total", "expo_norm", "detect_v2", "judge", "frame", "f_classical_detect", "f_classical_observe",
                             "f_partial", "f_v2_publish", "f_merge", "post", "warm", "classical_wait",
                             "gpu_kernels", "gpu_wait", "gpu_calls", "lane_gpu_kernels", "lane_gpu_wait", "lane_gpu_calls"};   // v3_cuda (mask_cuda.hpp kernel_time): the frame's GPU kernel time (cudaEvent, no
                             // copies), the wall time V3 waited for the GPU, the GPU calls
constexpr int NW = sizeof(kWall) / sizeof(kWall[0]);
const int kProfCols[] = {gv2::PV_MASK, gv2::PV_MASK_HYST, gv2::PV_SEGMENT, gv2::PV_SEG_HYST, gv2::PV_HYST_PIX, gv2::PV_HYST_CC,
                         gv2::PV_CHR_GATE, gv2::PV_CHR_NEW, gv2::PV_CHR_CC, gv2::PV_SEG_CONTOURS, gv2::PV_SEG_COMPS, gv2::PV_SEG_OPENINGS,
                         gv2::PV_CORNERS, gv2::PV_COR_REFALL, gv2::PV_COR_LINES, gv2::PV_COR_SOLVESQ, gv2::PV_VERDICT, gv2::PV_VER_DOM,
                         gv2::PV_VER_FEAT, gv2::PV_FILTER, gv2::PV_FIL_DOM, gv2::PV_FIL_STATIC, gv2::PV_FIL_HOLE,
                         // (2026-11-16) the rest of the corner stage, and pose::solve_square's own split
                         gv2::PV_COR_SUBSET, gv2::PV_COR_REFQ, gv2::PV_COR_RANK, gv2::PV_COR_CTX, gv2::PV_COR_DERIVE,
                         gv2::PV_SQ_IPPE, gv2::PV_SQ_POLISH, gv2::PV_SQ_MKSOL, gv2::PV_SQ_FALLBACK,
                         gv2::PV_COR_CORNER, gv2::PV_REF_REMAP, gv2::PV_REF_FIT, gv2::PV_REF_XING,
                         gv2::PV_SC_TOTAL, gv2::PV_SC_OWN, gv2::PV_SC_NEST, gv2::PV_SC_STACK, gv2::PV_SC_KILL, gv2::PV_SC_SPLIT,
                         gv2::PV_SC_JUNK, gv2::PV_SC_MAKE, gv2::PV_SC_MKCONT, gv2::PV_SC_MKMASK, gv2::PV_SC_MKSEAM, gv2::PV_SC_RESTORE,
                         gv2::PV_SC_RSTCONT, gv2::PV_SC_POST, gv2::PV_SC_WALL, gv2::PV_HYST_WAIT,
                         gv2::PV_W_MASK, gv2::PV_W_HYST, gv2::PV_W_CHROMA, gv2::PV_W_CORNERS, gv2::PV_W_CREF, gv2::PV_W_UNION,
                         gv2::PV_W_SCTRACE, gv2::PV_W_SCCOMPS, gv2::PV_W_SCMAXC, gv2::PV_W_SCREST, gv2::PV_W_CORMAX,
                         gv2::PV_W_OVLWAIT, gv2::PV_COR_PLAN, gv2::PV_W_CORGPU, gv2::PV_COR_QUADS};
constexpr int NP = sizeof(kProfCols) / sizeof(kProfCols[0]);
// the per-frame work counters written to --stages (gate_v2_core.hpp ProfCount), after the CPU columns
const int kCountCols[] = {gv2::PC_CANDS, gv2::PC_EXTRACTED, gv2::PC_SOLVEPNP, gv2::PC_IPPE, gv2::PC_SOLVESQ, gv2::PC_SQ_POLISHPASS,
                          gv2::PC_SQ_FALLBACK, gv2::PC_SQ_RANK, gv2::PC_SQ_LATE, gv2::PC_SQ_COMPLETE, gv2::PC_SQ_LINE,
                          gv2::PC_REFCORNER, gv2::PC_REFMEMO,
                          gv2::PC_SC_CALLS, gv2::PC_SC_CONTOURS, gv2::PC_SC_COMPS, gv2::PC_SC_MAKE, gv2::PC_SC_RESTORE,
                          gv2::PC_GPU_EDGES, gv2::PC_GPU_USED};
constexpr int NC = sizeof(kCountCols) / sizeof(kCountCols[0]);

}  // namespace

int main(int argc, char** argv) {
    Args a;
    for (int i = 1; i + 1 < argc; i += 2) a[argv[i]] = argv[i + 1];
    try {
        gsc::fast::set_green_sms(std::atoi(arg(a, "--gsc-green-sms", "0").c_str()));
        bind_thread();
        gv2::gpu::lane_set_thread_init(&bind_thread);   // the classical lane's thread in the same green context
        const std::string bundle = arg(a, "--bundle"), repo = arg(a, "--repo"), run = arg(a, "--run");
        if (bundle.empty() || repo.empty() || run.empty()) throw std::runtime_error("usage: --bundle B --repo R --run LOGDIR (see the source)");
        const std::string video = arg(a, "--video", run + "/camera.mkv");
        const YAML::Node b = YAML::LoadFile(bundle);
        const YAML::Node v = b["vision"];
        const YAML::Node d = v["detector"];
        if (d["mode"].as<std::string>() == "learned") throw std::runtime_error("the bundle's detector is learned, not V3 (make a v3_gsc bundle)");
        const size_t start = static_cast<size_t>(std::atol(arg(a, "--start", "0").c_str()));
        const size_t nwant = static_cast<size_t>(std::atol(arg(a, "--n", "0").c_str()));
        const int rounds = std::atoi(arg(a, "--rounds", "1").c_str());
        const bool prof = arg(a, "--prof", "1") != "0";
        std::vector<std::string> modes;
        {
            std::stringstream ss(arg(a, "--modes", "v3"));
            std::string m;
            while (std::getline(ss, m, ',')) modes.push_back(m);
        }
        bool want_gsc = false;
        for (const auto& m : modes) want_gsc = want_gsc || m != "v3";
        // ---- V3, as vision_node builds it
        gv2::DriverConfig dc = gv2_load::driver_config_from(YamlAcc(d));
        if (a.count("--v3-cuda")) dc.v3_cuda = arg(a, "--v3-cuda") != "0";
        if (a.count("--v3-classical-thread")) dc.classical_thread = arg(a, "--v3-classical-thread") != "0";
        if (a.count("--v3-lane-gpu")) dc.frame.lane_gpu = arg(a, "--v3-lane-gpu") != "0";   // the lane's chamfer maps on the GPU (v3_cuda 1 only)
        const int gpu_repeat = std::max(1, std::atoi(arg(a, "--v3-gpu-repeat", "1").c_str()));   // diagnostics: mask_cuda.hpp set_kernel_repeat
        gv2::gpu::set_kernel_repeat(gpu_repeat);
        gv2::gpu::set_fused_kernels(arg(a, "--v3-gpu-fused", "1") != "0");   // A/B: mask_cuda.hpp set_fused_kernels
        gv2::gpu::lane_set_kernel_repeat(gpu_repeat);   // and the classical lane's (lane_cuda.hpp)
        // diagnostics: -1 by the device (the default: zero-copy on an integrated GPU), 1 / 0 force V3's zero-copy path on / off
        const int zero_copy = std::atoi(arg(a, "--v3-zero-copy", "-1").c_str());
        gv2::gpu::set_zero_copy(zero_copy);
        const int v3_threads = std::atoi(arg(a, "--v3-threads", "-1").c_str());
        if (v3_threads >= 0) dc.detect.speed.threads = dc.judge.speed.threads = dc.filter.speed.threads = v3_threads;
        // --budgets 0: the three wall-clock budgets off (tools/replay/run.py BUDGETS_OFF), so the output does not depend on this
        // machine's speed (the rows of two runs can be compared) and every frame does its whole work
        const bool budgets = arg(a, "--budgets", "1") != "0";
        if (!budgets) {
            dc.detect.speed.detect_budget_ms = dc.judge.speed.detect_budget_ms = dc.filter.speed.detect_budget_ms = 0.0;
            dc.v2_observe_budget_ms = 0.0;
            dc.frame.vis_budget_ms = 0.0;
        }
        gv2::prof_on = prof;
        // --sq-check FILE: every v3_fast() pose::solve_square also runs the OpenCV reference; one CSV line per solve
        const std::string sq_check = arg(a, "--sq-check");
        gv2::pose::set_square_check(!sq_check.empty());
        // --v3-fast-solve 0: with --v3-cuda 1, the corner stage's OpenCV solves instead of the fixed-size ones (an A/B on one binary)
        gv2::set_v3_fast_solve(arg(a, "--v3-fast-solve", "1") != "0");
        // --v3-gpu-comps 0: with --v3-cuda 1, the segmentation's components and contours on the CPU (two whole-mask findContours)
        // instead of the GPU's (gate_v2_core.hpp set_v3_gpu_comps): an A/B on one binary
        gv2::set_v3_gpu_comps(arg(a, "--v3-gpu-comps", "1") != "0");
        // --v3-gpu-mask-hyst 0: the strong mask's chroma hysteresis on the CPU (gate_v2_core.hpp set_v3_gpu_mask_hyst): an A/B
        gv2::set_v3_gpu_mask_hyst(arg(a, "--v3-gpu-mask-hyst", "1") != "0");
        // --v3-gpu-refine 0: the corner stage's edge refiner measures every corner on the CPU (gate_v2_core.hpp set_v3_gpu_refine)
        gv2::set_v3_gpu_refine(arg(a, "--v3-gpu-refine", "1") != "0");
        const bool comps_prof = arg(a, "--v3-gpu-comps-prof", "0") != "0";   // diagnostics: hyst_seg's launch in parts (printed at the end)
        gv2::gpu::set_comps_profile(comps_prof);
        gv2::gpu::lane_set_profile(prof);   // the classical lane's GPU stage, kernel by kernel (printed at the end)
        // ---- GSC, as gsc_node builds it (E2 L FP16 beside the ONNX unless --gsc-engine)
        const YAML::Node est = b["est"];
        std::unique_ptr<gsc::GscNetGpu> gnet;
        std::unique_ptr<gsc::Chain> chain;
        std::unique_ptr<gsc::Camera> gcam;
        double tilt_deg = 0;
        gsc::Vec3 lever(0, 0, 0);
        std::vector<std::pair<std::string, gsc::Vec3>> gates;
        std::string gsc_engine;
        int gsc_threads = std::atoi(arg(a, "--gsc-threads", "4").c_str());
        if (want_gsc) {
            tilt_deg = est["host"]["camera_tilt_rad"].as<double>() * 180.0 / M_PI;
            const auto lv = vec3(est["cam_offset"]);
            lever = gsc::Vec3(lv[0], lv[1], lv[2]);
            for (const auto& g : est["gates"]) {
                const auto p = vec3(g["p"]);
                gates.push_back({g["label"].as<std::string>(), gsc::Vec3(p[0], p[1], p[2])});
            }
            gsc_engine = arg(a, "--gsc-engine", repo + "/models/learned/gsc_e2l_640x384.qb_int8.int8.engine");
            std::string cam_path = arg(a, "--gsc-cam");
            if (cam_path.empty())
                for (const auto& e : d["worker_params"])
                    if (e.IsSequence() && e.size() >= 2 && e[0].as<std::string>() == "DET_CALIB_JSON" && !e[1].IsNull()) cam_path = e[1].as<std::string>();
            if (cam_path.empty()) throw std::runtime_error("--gsc-cam FILE (the bundle names no DET_CALIB_JSON)");
            gcam = std::make_unique<gsc::Camera>(gsc::load_camera(cam_path));
            gnet = std::make_unique<gsc::GscNetGpu>(gsc_engine, "", true, 0.3f, true);
            gnet->set_cuda_graph(true);
            if (!gsc::set_fast(true)) throw std::runtime_error("the real-time solver is not available");
            gsc::ChainConfig cc;
            cc.calib_json = repo + "/native/gsc/calib/gsc_e2l_calib.json";
            cc.print_png = repo + "/tools/ros2/venue/gate_face.png";
            cc.threads = gsc_threads;
            cc.inner = 1;
            cc.real = true;
            cc.set_name = "ros";
            chain = std::make_unique<gsc::Chain>(cc);
        }
        int tap_w = 960;
        if (v["tap_width"] && v["tap_width"].as<int>() > 0) tap_w = v["tap_width"].as<int>();
        const int tap_h = tap_w * 9 / 16;
        // the frames: decoded once, in order, the timed window kept in memory (the decode is never timed)
        std::vector<cv::Mat> frames;
        size_t n_file = 0;
        {
            cv::VideoCapture cap(video);
            if (!cap.isOpened()) throw std::runtime_error("cannot open " + video);
            cv::Mat img, tap;
            while (cap.read(img)) {
                if (n_file >= start && (nwant == 0 || frames.size() < nwant)) {
                    if (img.cols != tap_w || img.rows != tap_h) cv::resize(img, tap, cv::Size(tap_w, tap_h), 0, 0, cv::INTER_LINEAR);
                    else tap = img;
                    frames.push_back(tap.clone());
                }
                ++n_file;
            }
        }
        if (frames.empty()) throw std::runtime_error("no frames in the window");
        const size_t NF = frames.size();
        LogPose lp;
        if (want_gsc) {
            lp = load_log_pose(run, n_file);
            gnet->prepare_graphs({{frames[0].cols, frames[0].rows, static_cast<int>(frames[0].step)}});
        }
        // DET_V3_PARTIAL_LEVEL_MAX_TILT_DEG: V3's level frame as gate_detector_node hands it over (the ESKF's roll / pitch at capture: the
        // recording's est records, as GSC's attitude above), through the mount's tilt (vision.detector.camera_tilt_rad)
        std::vector<std::optional<aigp::Upright>> v3_level;
        if (dc.frame.partial_level_max_tilt_deg > 0.0) {
            if (!want_gsc) lp = load_log_pose(run, n_file);
            const double cam_tilt = d["camera_tilt_rad"] ? d["camera_tilt_rad"].as<double>() : 0.0;
            v3_level.resize(NF);
            for (size_t k = 0; k < NF; ++k) {
                std::array<double, 6> p{};
                if (lp.at(start + k, p)) v3_level[k] = aigp::upright_from_rp(p[3], p[4], cam_tilt);
            }
        }
        auto lvl = [&](size_t k) -> const aigp::Upright* { return k < v3_level.size() && v3_level[k] ? &*v3_level[k] : nullptr; };

        size_t n_att = 0;
        gsc::NetCells cells;
        std::vector<uint8_t> pic640;
        size_t n_inst_gsc = 0;
        auto do_gsc = [&](size_t k) {
            const cv::Mat& img = frames[k];
            gnet->run(img.data, img.cols, img.rows, img.step, cells, pic640);
            std::array<double, 6> p{};
            const bool has = lp.at(start + k, p);
            gsc::Att att;
            if (has) att = gsc::att_record(gsc::R_nb_from_rpy(p[3], p[4], p[5]), gsc::Vec3(p[0], p[1], p[2]), tilt_deg, lever, gates);
            n_att += has ? 1 : 0;
            n_inst_gsc += chain->publish(*gcam, cells.view(), pic640.data(), has ? &att : nullptr, static_cast<long long>(start + k)).size();
        };
        if (want_gsc) do_gsc(0);              // every lazy cost

        // V3 per pass: a fresh driver; per frame, the stage table
        struct V3Rec {
            std::vector<std::array<double, NW>> wall;
            std::vector<std::array<double, NP>> cpu;
            std::vector<std::array<double, NC>> cnt;
            std::vector<std::array<double, gn::P_N>> cls;   // --prof 1: the classical core's per-frame deltas
            std::vector<double> lat;                         // combined: V3's own latency
            std::vector<double> frame;                       // the mode's frame time
            std::vector<double> t;                           // each frame's start, steady clock s (--timeline: overlap across processes)
            std::vector<double> glat;                        // combined: GSC's own latency (its thread's finish - the release)
            size_t sightings = 0, ranged = 0;
        };
        std::map<std::string, V3Rec> res;
        std::ofstream rows;
        if (!arg(a, "--rows").empty()) rows.open(arg(a, "--rows"));
        bool rows_done = false;

        Gate gate;
        std::thread gth;
        if (want_gsc)
            gth = std::thread([&] {
                bind_thread();
                int last = -1;
                while (!gate.quit.load(std::memory_order_acquire)) {
                    const int k = gate.go.load(std::memory_order_acquire);
                    if (k == last || k < 0) {
                        std::this_thread::yield();
                        continue;
                    }
                    last = k;
                    do_gsc(static_cast<size_t>(k % static_cast<int>(NF)));
                    gate.end_ns.store(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count(),
                                      std::memory_order_relaxed);
                    gate.done.store(k, std::memory_order_release);
                }
            });
        int seq = 0;
        std::string v3_cuda_line;
        const unsigned long long up0 = gv2::gpu::image_uploads();   // v3_cuda: frame images copied to the GPU
        for (int r = 0; r < rounds; ++r) {
            for (const std::string& m : modes) {
                std::unique_ptr<gv2::FrameDriver> drv;
                if (m != "gsc") drv = std::make_unique<gv2::FrameDriver>(dc);
                if (drv && prof) drv->set_classical_prof(true);
                V3Rec& R = res[m];
                for (size_t k = 0; k < NF; ++k) {
                    for (int i = 0; i < gv2::PV_N; ++i) gv2::prof[i] = 0.0;
                    std::array<double, NC> cnt0{};
                    for (int i = 0; i < NC; ++i) cnt0[static_cast<size_t>(i)] = gv2::pcount[kCountCols[i]];
                    double km0 = 0.0, km1 = 0.0, kw0 = 0.0, kw1 = 0.0;
                    unsigned long long kc0 = 0, kc1 = 0;
                    gv2::gpu::kernel_time(&km0, &kc0, &kw0);
                    double lm0 = 0.0, lm1 = 0.0, lw0 = 0.0, lw1 = 0.0;   // the classical lane's GPU stage (cuda/lane_cuda.hpp)
                    unsigned long long lc0 = 0, lc1 = 0;
                    gv2::gpu::lane_kernel_time(&lm0, &lc0, &lw0);
                    std::array<double, gn::P_N> cl0{};
                    if (drv && prof && drv->classical_prof())
                        for (int i = 0; i < gn::P_N; ++i) cl0[static_cast<size_t>(i)] = drv->classical_prof()[i];
                    gv2::DriverFrame df;
                    const auto t0 = Clock::now();
                    double lat = NAN;
                    if (m == "v3") {
                        df = drv->frame(frames[k], nullptr, nullptr, lvl(k));
                    } else if (m == "gsc") {
                        do_gsc(k);
                    } else if (m == "serial") {
                        df = drv->frame(frames[k], nullptr, nullptr, lvl(k));
                        lat = ms_between(t0, Clock::now());
                        do_gsc(k);
                    } else if (m == "combined") {
                        const int s = static_cast<int>(k) + static_cast<int>(NF) * (++seq % 1000);
                        gate.go.store(s, std::memory_order_release);
                        df = drv->frame(frames[k], nullptr, nullptr, lvl(k));
                        lat = ms_between(t0, Clock::now());
                        while (gate.done.load(std::memory_order_acquire) != s) std::this_thread::yield();
                        R.glat.push_back((gate.end_ns.load(std::memory_order_relaxed) -
                                          std::chrono::duration_cast<std::chrono::nanoseconds>(t0.time_since_epoch()).count()) * 1e-6);
                    } else {
                        throw std::runtime_error("unknown mode " + m + " (v3, gsc, serial, combined)");
                    }
                    R.frame.push_back(ms_between(t0, Clock::now()));
                    R.t.push_back(std::chrono::duration<double>(t0.time_since_epoch()).count());
                    gv2::gpu::kernel_time(&km1, &kc1, &kw1);
                    gv2::gpu::lane_kernel_time(&lm1, &lc1, &lw1);
                    if (std::isfinite(lat)) R.lat.push_back(lat);
                    if (m == "gsc") continue;
                    const gv2::FrameResult& fr = df.result;
                    R.wall.push_back({df.expo_ms + df.total_ms, df.expo_ms, df.detect_ms, df.judge_ms, df.frame_ms, fr.t_cdetect_ms, fr.t_observe_ms,
                                      fr.t_partial_ms, fr.t_publish_ms, fr.t_merge_ms, df.post_ms, df.warm_ms, df.classical_wait_ms,
                                      km1 - km0, kw1 - kw0, static_cast<double>(kc1 - kc0), lm1 - lm0, lw1 - lw0,
                                      static_cast<double>(lc1 - lc0)});
                    std::array<double, NP> c{};
                    for (int i = 0; i < NP; ++i) c[static_cast<size_t>(i)] = gv2::prof[kProfCols[i]] * 1e3;
                    R.cpu.push_back(c);
                    std::array<double, NC> cn{};
                    for (int i = 0; i < NC; ++i) cn[static_cast<size_t>(i)] = gv2::pcount[kCountCols[i]] - cnt0[static_cast<size_t>(i)];
                    R.cnt.push_back(cn);
                    if (prof && drv->classical_prof()) {
                        std::array<double, gn::P_N> d{};
                        for (int i = 0; i < gn::P_N; ++i)
                            d[static_cast<size_t>(i)] = (drv->classical_prof()[i] - cl0[static_cast<size_t>(i)]) * (i >= gn::P_FIRST_COUNT ? 1.0 : 1e3);
                        R.cls.push_back(d);
                    }
                    R.sightings += df.sightings.size();
                    for (const auto& s : df.sightings) R.ranged += s.range_trusted ? 1 : 0;
                    if (rows.is_open() && !rows_done && m == modes[0]) {
                        rows << "{\"k\": " << start + k << ", \"n\": " << df.sightings.size() << ", \"cands\": " << df.n_candidates << ", \"s\": [";
                        for (size_t j = 0; j < df.sightings.size(); ++j) put_sighting(rows << (j ? ", " : ""), df.sightings[j]);
                        rows << "]}\n";
                    }
                }
                if (m != "gsc") rows_done = rows_done || m == modes[0];
                if (drv && v3_cuda_line.empty()) v3_cuda_line = gv2::v3_cuda_status();
            }
        }
        const unsigned long long n_up = gv2::gpu::image_uploads() - up0;
        if (prof) {
            double st_ms[gv2::gpu::kLaneStages];
            unsigned long long nl = 0;
            gv2::gpu::lane_stage_ms(st_ms, &nl);
            if (nl > 0) {
                std::printf("lane GPU kernels, ms a launch over %llu launches:", nl);
                for (int i = 0; i < gv2::gpu::kLaneStages; i++) std::printf(" %.4f", st_ms[i] / static_cast<double>(nl));
                std::printf("\n");
            }
        }
        gate.quit.store(true);
        if (gth.joinable()) gth.join();

        cudaDeviceProp prop{};
        int dev = 0;
        cudaGetDevice(&dev);
        cudaGetDeviceProperties(&prop, dev);
        const int sms = gsc::fast::green_sm_count();
        std::printf("v3_gsc_bench: %s, %s; %s; %zu frames from %zu (of %zu), %d round(s); V3 threads %d, %s; GPU image copies %llu\n", prop.name,
                    sms > 0 ? ("green context " + std::to_string(sms) + " SMs").c_str() : ("all " + std::to_string(prop.multiProcessorCount) + " SMs").c_str(),
                    video.c_str(), NF, start, n_file, rounds, dc.detect.speed.threads, v3_cuda_line.c_str(), n_up);
        std::ostringstream o;
        o.precision(6);
        o << "{\"device\": \"" << prop.name << "\", \"device_sms\": " << prop.multiProcessorCount << ", \"gsc_green_sms\": " << sms << ", \"video\": \""
          << video << "\", \"start\": " << start << ", \"frames\": " << NF << ", \"rounds\": " << rounds << ", \"v3_cuda\": " << (dc.v3_cuda ? 1 : 0)
          << ", \"v3_cuda_status\": \"" << v3_cuda_line << "\", \"v3_gpu_image_uploads\": " << n_up << ", \"v3_threads\": " << dc.detect.speed.threads << ", \"prof\": " << (prof ? 1 : 0)
          << ", \"budgets\": " << (budgets ? 1 : 0) << ", \"v3_classical_thread\": " << (dc.classical_thread ? 1 : 0) << ", \"v3_gpu_repeat\": " << gpu_repeat << ", \"v3_zero_copy\": " << (gv2::gpu::zero_copy() ? 1 : 0)
          << ", \"gsc_engine\": \"" << gsc_engine << "\", \"gsc_threads\": " << gsc_threads << ", \"gsc_frames_with_att\": " << n_att
          << ", \"modes\": {";
        std::ofstream st;
        if (!arg(a, "--stages").empty()) {
            st.open(arg(a, "--stages"));
            st << "mode,k,frame_ms,v3_done_ms";
            for (int i = 0; i < NW; ++i) st << "," << kWall[i];
            for (int i = 0; i < NP; ++i) st << ",cpu_" << gv2::kProfNames[kProfCols[i]];
            for (int i = 0; i < NC; ++i) st << ",cnt_" << gv2::kCountNames[kCountCols[i]];
            if (prof)
                for (int i = 0; i < gn::P_N; ++i) st << ",cl_" << gn::kProfNames[i];
            st << "\n";
        }
        bool first = true;
        for (const std::string& m : modes) {
            const V3Rec& R = res[m];
            o << (first ? "" : ", ") << "\"" << m << "\": {\"frame_ms\": {\"mean\": " << mean(R.frame) << ", \"p50\": " << pct(R.frame, 50)
              << ", \"p90\": " << pct(R.frame, 90) << ", \"p99\": " << pct(R.frame, 99) << "}";
            std::printf("  %-9s frame mean %7.3f  p50 %7.3f  p90 %7.3f  p99 %7.3f ms", m.c_str(), mean(R.frame), pct(R.frame, 50), pct(R.frame, 90),
                        pct(R.frame, 99));
            if (!R.lat.empty()) {
                o << ", \"v3_done_ms\": {\"p50\": " << pct(R.lat, 50) << ", \"p90\": " << pct(R.lat, 90) << ", \"p99\": " << pct(R.lat, 99) << "}";
                std::printf("   | V3 done p50 %7.3f  p90 %7.3f", pct(R.lat, 50), pct(R.lat, 90));
            }
            if (!R.glat.empty()) {
                o << ", \"gsc_done_ms\": {\"p50\": " << pct(R.glat, 50) << ", \"p90\": " << pct(R.glat, 90) << ", \"p99\": " << pct(R.glat, 99) << "}";
                std::printf("   | GSC done p50 %7.3f  p90 %7.3f", pct(R.glat, 50), pct(R.glat, 90));
            }
            std::printf("\n");
            first = false;
            if (!R.wall.empty()) {
                o << ", \"sightings\": " << R.sightings << ", \"ranged\": " << R.ranged << ", \"stages\": {";
                for (int i = 0; i < NW; ++i) {
                    std::vector<double> col;
                    for (const auto& w : R.wall) col.push_back(w[static_cast<size_t>(i)]);
                    o << (i ? ", " : "") << "\"" << kWall[i] << "\": [" << mean(col) << ", " << pct(col, 50) << ", " << pct(col, 90) << "]";
                    std::printf("    %-22s mean %7.3f  p50 %7.3f  p90 %7.3f\n", kWall[i], mean(col), pct(col, 50), pct(col, 90));
                }
                o << "}";
                if (prof) {
                    o << ", \"cpu\": {";
                    for (int i = 0; i < NP; ++i) {
                        std::vector<double> col;
                        for (const auto& w : R.cpu) col.push_back(w[static_cast<size_t>(i)]);
                        o << (i ? ", " : "") << "\"" << gv2::kProfNames[kProfCols[i]] << "\": [" << mean(col) << ", " << pct(col, 50) << ", " << pct(col, 90) << "]";
                        std::printf("    cpu %-18s mean %7.3f  p50 %7.3f  p90 %7.3f\n", gv2::kProfNames[kProfCols[i]], mean(col), pct(col, 50), pct(col, 90));
                    }
                    o << "}";
                    if (!R.cls.empty()) {
                        o << ", \"classical\": {";
                        for (int i = 0; i < gn::P_N; ++i) {
                            std::vector<double> col;
                            for (const auto& w : R.cls) col.push_back(w[static_cast<size_t>(i)]);
                            o << (i ? ", " : "") << "\"" << gn::kProfNames[i] << "\": [" << mean(col) << ", " << pct(col, 50) << ", " << pct(col, 90) << "]";
                            std::printf("    cl_%-19s mean %7.3f  p50 %7.3f  p90 %7.3f\n", gn::kProfNames[i], mean(col), pct(col, 50), pct(col, 90));
                        }
                        o << "}";
                    }
                }
                if (st.is_open())
                    for (size_t k = 0; k < R.wall.size(); ++k) {
                        st << m << "," << k % NF + start;
                        st << "," << (k < R.frame.size() ? R.frame[k] : NAN) << "," << (k < R.lat.size() ? R.lat[k] : NAN);
                        for (int i = 0; i < NW; ++i) st << "," << R.wall[k][static_cast<size_t>(i)];
                        for (int i = 0; i < NP; ++i) st << "," << (k < R.cpu.size() ? R.cpu[k][static_cast<size_t>(i)] : NAN);
                        for (int i = 0; i < NC; ++i) st << "," << (k < R.cnt.size() ? R.cnt[k][static_cast<size_t>(i)] : NAN);
                        if (prof)
                            for (int i = 0; i < gn::P_N; ++i) st << "," << (k < R.cls.size() ? R.cls[k][static_cast<size_t>(i)] : NAN);
                        st << "\n";
                    }
            }
            o << "}";
        }
        o << "}}";
        // --timeline FILE: every frame of every mode, its start on the steady clock (CLOCK_MONOTONIC, one clock for every process of
        // the machine) and its times: two bench processes' frames are then matched by overlap (GSC alone vs GSC beside V3)
        if (!arg(a, "--timeline").empty()) {
            std::ofstream tl(arg(a, "--timeline"));
            tl.precision(12);
            tl << "mode,t_s,frame_ms,v3_done_ms,gsc_done_ms\n";
            for (const std::string& m : modes) {
                const V3Rec& R = res[m];
                for (size_t k = 0; k < R.t.size(); ++k)
                    tl << m << "," << R.t[k] << "," << (k < R.frame.size() ? R.frame[k] : NAN) << "," << (k < R.lat.size() ? R.lat[k] : NAN)
                       << "," << (k < R.glat.size() ? R.glat[k] : NAN) << "\n";
            }
        }
        if (!arg(a, "--out").empty()) {
            std::ofstream f(arg(a, "--out"));
            f << o.str() << "\n";
        }
        if (!sq_check.empty()) {
            std::ofstream f(sq_check);
            f.precision(10);
            // one line per solution: the solve's index, its kind (0 square, 1 leave-one-out), the list (0 the OpenCV
            // reference, 1 the v3_fast path), the solution's place in it (-1: the list is empty), the pose, its max residual and
            // n_pts, and for kind 1 the demoted slots as a bit mask
            f << "i,kind,list,k,r0,r1,r2,t0,t1,t2,reproj,n_pts,demoted\n";
            const std::vector<gv2::pose::SolveCheck> cks = gv2::pose::take_square_checks();
            for (size_t i = 0; i < cks.size(); ++i) {
                const auto& c = cks[i];
                for (int l = 0; l < 2; ++l) {
                    const auto& L = l ? c.fast : c.ref;
                    int dm = 0;
                    for (int s : (l ? c.dem_fast : c.dem_ref)) dm |= 1 << s;
                    if (L.empty()) f << i << "," << c.kind << "," << l << ",-1,,,,,,,,," << dm << "\n";
                    for (size_t k = 0; k < L.size(); ++k)
                        f << i << "," << c.kind << "," << l << "," << k << "," << L[k].rvec[0] << "," << L[k].rvec[1] << "," << L[k].rvec[2] << ","
                          << L[k].tvec[0] << "," << L[k].tvec[1] << "," << L[k].tvec[2] << "," << L[k].reproj_max_px << "," << L[k].n_pts << "," << dm << "\n";
                }
            }
        }
        if (comps_prof) {
            double ms[32];
            const char* lab[32];
            unsigned long long calls = 0;
            const int np = gv2::gpu::comps_profile(ms, lab, 32, &calls);
            std::printf("v3 gpu comps (hyst_seg, %llu calls), GPU ms per call:", calls);
            for (int i = 0; i < np; i++) std::printf(" | %s %.4f", lab[i], calls ? ms[i] / static_cast<double>(calls) : 0.0);
            std::printf("\n");
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "v3_gsc_bench: %s\n", e.what());
        return 1;
    }
}
