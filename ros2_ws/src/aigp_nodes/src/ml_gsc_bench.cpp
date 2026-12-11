// ml_gsc_bench -- ml_gsc's per-frame GPU work, timed in one process (2026-11-11; docs/architecture/gsc-realtime.md "Sixth pass"): the
// main net (gnet::LearnedFrameDriver: letterbox, TensorRT, decode; then gv2::NetStage) and GSC (gsc::GscNetGpu: the picture to the GPU,
// resize, TensorRT, decode; then gsc::Chain with the real-time solver), the same classes and construction as ml_vision_node / gsc_node /
// ml_gsc_node, on a canned clip with its pose (tools/ros2/probe_clip.py: GSC needs the attitude, or every group abstains).
//
//   ml_gsc_bench --bundle ML_GSC_BUNDLE.json --repo REPO --clip CLIP.mkv [--pose CLIP.mkv.pose.csv] [--net-engine E] [--net-topk 64]
//                [--gsc-engine E2L.qb_int8.int8.engine] [--gsc-cam FILE] [--gsc-threads 4] [--n 300] [--warmup 30] [--rounds 2]
//                [--net-refine 0|1] [--net-refine-foreign-bar 0.1] [--net-refine-max-range-m 14]  (the main net's corner refiner, the node's net_refine)
//                [--modes main,gsc,serial,combined] [--gsc-green-sms 0] [--gsc-fast-solve1 0|1] [--gsc-fast-ncand 0] [--cuda-graph 1|0] [--out FILE.json]
//
// The modes, each frame k of the clip in turn (looped), N timed frames after W warm-up ones, the modes interleaved round by round so a
// clock drift lands on all of them:
//   main      the main net's frame alone (net + decode + pose stage)
//   gsc       GSC's frame alone (net + chain)
//   serial    the main net's frame, then GSC's, one after the other on one thread: the GPU work the two-process graph does a frame
//             (two processes time-slice the GPU; their kernels never overlap)
//   combined  ml_gsc_node's form: the main net on this thread and GSC on a second, released together on the same frame, the main net's
//             TensorRT stream at the device's highest priority and GSC's net and solver streams at the lowest; the frame ends when both
//             are done; the main net's own latency (frame start -> its result) is reported beside it
// Times are wall (steady_clock) ms a frame: the host's submit-to-result, what the nodes see.
// --gsc-green-sms N (default 0: off): the whole process in ONE CUDA green context of N SMs (gsc_fast.hpp green_bind; the Orin NX has 8). Every thread
// binds it before its first CUDA call (this one before the engines load, the GSC thread, the solver's own threads).
// Offline tool: no ROS in the measurement (rclcpp is linked for aigp_core's helpers only).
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
#include "aigp_nodes/ml_setup.hpp"
#include "detector_v2/frame_driver_load.hpp"
#include "gsc/cuda/gsc_fast.hpp"
#include "gsc/gsc_chain.hpp"
#include "gsc/gsc_fastpath.hpp"
#include "gsc/net/gsc_net.hpp"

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

using Args = std::map<std::string, std::string>;
std::string arg(const Args& a, const std::string& k, const std::string& def = "") {
    const auto it = a.find(k);
    return it == a.end() ? def : it->second;
}

std::vector<std::array<double, 6>> load_pose(const std::string& path) {      // probe_clip.py's k,t_s,n,e,d,roll,pitch,yaw
    std::vector<std::array<double, 6>> out;
    std::ifstream f(path);
    if (!f) throw std::runtime_error("no pose file " + path + " (tools/ros2/probe_clip.py writes it beside the clip)");
    std::string ln;
    while (std::getline(f, ln)) {
        if (ln.empty() || ln[0] == '#' || ln[0] == 'k') continue;
        int k;
        double t, v[6];
        if (std::sscanf(ln.c_str(), "%d,%lf,%lf,%lf,%lf,%lf,%lf,%lf", &k, &t, &v[0], &v[1], &v[2], &v[3], &v[4], &v[5]) != 8 || k < 0) continue;
        if (static_cast<size_t>(k) >= out.size()) out.resize(static_cast<size_t>(k) + 1, {NAN, NAN, NAN, NAN, NAN, NAN});
        for (int i = 0; i < 6; ++i) out[static_cast<size_t>(k)][static_cast<size_t>(i)] = v[i];
    }
    if (out.empty()) throw std::runtime_error("pose file " + path + " has no rows");
    return out;
}

void bind_thread() {
    thread_local const bool b = (gsc::fast::green_bind(), true);
    (void)b;
}

// a one-slot hand-off to the GSC thread: spin (with yields) so the release costs no futex wake-up on either side
struct Gate {
    std::atomic<int> go{-1}, done{-1};
    std::atomic<bool> quit{false};
};

}  // namespace

int main(int argc, char** argv) {
    Args a;
    for (int i = 1; i + 1 < argc; i += 2) a[argv[i]] = argv[i + 1];
    try {
        gsc::fast::set_green_sms(std::atoi(arg(a, "--gsc-green-sms", "0").c_str()));
        bind_thread();
        const std::string bundle = arg(a, "--bundle"), repo = arg(a, "--repo"), clip = arg(a, "--clip");
        if (bundle.empty() || repo.empty() || clip.empty()) throw std::runtime_error("usage: --bundle B --repo R --clip CLIP.mkv (see the source)");
        const YAML::Node b = YAML::LoadFile(bundle);
        const YAML::Node v = b["vision"];
        const YAML::Node d = v["detector"];
        if (d["mode"].as<std::string>() != "learned") throw std::runtime_error("the bundle's detector is not learned (an ml_gsc bundle)");
        const int N = std::atoi(arg(a, "--n", "300").c_str()), W = std::atoi(arg(a, "--warmup", "30").c_str());
        const int rounds = std::atoi(arg(a, "--rounds", "2").c_str());
        std::vector<std::string> modes;
        {
            std::stringstream ss(arg(a, "--modes", "main,gsc,serial,combined"));
            std::string m;
            while (std::getline(ss, m, ',')) modes.push_back(m);
        }
        // ---- the main net, as ml_vision_node builds it
        const gv2::DriverConfig dc = gv2_load::driver_config_from(YamlAcc(d));
        const YAML::Node n = d["net"];
        const std::string eng = ml::engine_path(n, arg(a, "--net-engine"), repo, std::atoi(arg(a, "--net-topk", std::to_string(ml::kDefaultTopK)).c_str()));
        gnet::DriverConfig nc = ml::driver_config(n, eng, nullptr, std::atoi(arg(a, "--dcc-threads", std::to_string(ml::kDefaultDccThreads)).c_str()));   // --dcc-threads: the node's net_dcc_threads
        nc.cuda_graph = arg(a, "--cuda-graph", "1") != "0";     // both nets' launches as one captured CUDA graph (the nodes' cuda_graph)
        gnet::LearnedFrameDriver net(nc);
        gv2::NetStageConfig sc = ml::stage_config(n);   // --net-refine 0|1 (the node's net_refine), --net-refine-foreign-bar
        ml::set_refine(sc, n, arg(a, "--net-refine", "0") != "0", std::atof(arg(a, "--net-refine-foreign-bar", "0.1").c_str()),
                       std::atof(arg(a, "--net-refine-max-range-m", "14").c_str()), ml::kRefineSigmaRawPx,
                       ml::kRefineSigmaRefinedPx);
        gv2::NetStage stage(dc, sc);
        const double shift_canvas = ml::label_shift_canvas(eng);
        const std::string upright = d["upright"] ? d["upright"].as<std::string>() : std::string("body");
        const double cam_tilt = d["camera_tilt_rad"] ? d["camera_tilt_rad"].as<double>() : 0.0;
        // ---- GSC, as gsc_node builds it
        const YAML::Node est = b["est"];
        const double tilt_deg = est["host"]["camera_tilt_rad"].as<double>() * 180.0 / M_PI;
        const auto lv = vec3(est["cam_offset"]);
        const gsc::Vec3 lever(lv[0], lv[1], lv[2]);
        std::vector<std::pair<std::string, gsc::Vec3>> gates;
        for (const auto& g : est["gates"]) {
            const auto p = vec3(g["p"]);
            gates.push_back({g["label"].as<std::string>(), gsc::Vec3(p[0], p[1], p[2])});
        }
        const std::string gsc_engine = arg(a, "--gsc-engine", repo + "/models/learned/gsc_e2l_640x384.qb_int8.int8.engine");
        std::string cam_path = arg(a, "--gsc-cam");
        if (cam_path.empty()) {
            for (const auto& e : d["worker_params"])
                if (e.IsSequence() && e.size() >= 2 && e[0].as<std::string>() == "DET_CALIB_JSON" && !e[1].IsNull()) cam_path = e[1].as<std::string>();
            if (cam_path.empty()) throw std::runtime_error("--gsc-cam FILE (the bundle names no DET_CALIB_JSON)");
        }
        const gsc::Camera cam = gsc::load_camera(cam_path);
        gsc::GscNetGpu gnet_(gsc_engine, "", true, 0.3f, true);
        gnet_.set_cuda_graph(nc.cuda_graph);
        if (!gsc::set_fast(true)) throw std::runtime_error("the real-time solver is not available");
        gsc::set_fast_solve1(arg(a, "--gsc-fast-solve1", "0") != "0");             // GSC solver opt-ins (default off)
        gsc::set_fast_ncand(std::atoi(arg(a, "--gsc-fast-ncand", "0").c_str()));
        gsc::ChainConfig cc;
        cc.calib_json = repo + "/native/gsc/calib/gsc_e2l_calib.json";
        cc.print_png = repo + "/tools/ros2/venue/gate_face.png";
        cc.threads = std::atoi(arg(a, "--gsc-threads", "4").c_str());
        cc.inner = 1;
        cc.real = true;
        cc.set_name = "ros";
        gsc::Chain chain(cc);
        // ---- the clip (the bundle's tap size) and its pose
        const std::vector<std::array<double, 6>> pose = load_pose(arg(a, "--pose", clip + ".pose.csv"));
        int tap_w = 960;
        if (v["tap_width"] && v["tap_width"].as<int>() > 0) tap_w = v["tap_width"].as<int>();
        const int tap_h = tap_w * 9 / 16;
        std::vector<cv::Mat> frames;
        {
            cv::VideoCapture cap(clip);
            if (!cap.isOpened()) throw std::runtime_error("cannot open " + clip);
            cv::Mat img, tap;
            while (cap.read(img)) {
                if (img.cols != tap_w || img.rows != tap_h) cv::resize(img, tap, cv::Size(tap_w, tap_h), 0, 0, cv::INTER_LINEAR);
                else tap = img;
                frames.push_back(tap.isContinuous() ? tap.clone() : tap.clone());
            }
        }
        if (frames.size() < 10) throw std::runtime_error("the clip has fewer than 10 frames");
        const size_t NF = frames.size();
        gnet_.prepare_graphs({{frames[0].cols, frames[0].rows, static_cast<int>(frames[0].step)}});   // set-up: before any thread

        size_t n_inst_main = 0, n_inst_gsc = 0, n_att = 0;
        auto do_main = [&](size_t k) {
            const cv::Mat& img = frames[k % NF];
            std::optional<Upright> up;
            if (upright == "level") {
                const auto& p = pose[k % NF % pose.size()];
                if (std::isfinite(p[3])) up = upright_from_rp(p[3], p[4], cam_tilt);
            }
            const gnet::NetResult nr = net.infer(img);
            const double sc = std::min(nc.input_w / static_cast<double>(img.cols), nc.input_h / static_cast<double>(img.rows));
            const gv2::NetStageResult sr = stage.frame(img, ml::instances(nr, shift_canvas / sc), up ? &*up : nullptr);
            n_inst_main += sr.sightings.size();
        };
        gsc::NetCells cells;
        std::vector<uint8_t> pic640;
        auto do_gsc = [&](size_t k) {
            const cv::Mat& img = frames[k % NF];
            gnet_.run(img.data, img.cols, img.rows, img.step, cells, pic640);
            const auto& p = pose[k % NF % pose.size()];
            gsc::Att att;
            const bool has = std::isfinite(p[0]) && std::isfinite(p[3]);
            if (has) att = gsc::att_record(gsc::R_nb_from_rpy(p[3], p[4], p[5]), gsc::Vec3(p[0], p[1], p[2]), tilt_deg, lever, gates);
            n_att += has ? 1 : 0;
            n_inst_gsc += chain.publish(cam, cells.view(), pic640.data(), has ? &att : nullptr, static_cast<long long>(k % NF)).size();   // the draws' key: the clip frame (the same work in every mode)
        };
        // warm: every lazy cost
        do_main(0);
        do_gsc(0);

        // the GSC thread of the combined mode
        Gate gate;
        std::thread gth([&] {
            bind_thread();
            int last = -1;
            while (!gate.quit.load(std::memory_order_acquire)) {
                const int k = gate.go.load(std::memory_order_acquire);
                if (k == last) {
                    std::this_thread::yield();
                    continue;
                }
                last = k;
                do_gsc(static_cast<size_t>(k));
                gate.done.store(k, std::memory_order_release);
            }
        });

        struct Res {
            std::vector<double> frame, main_lat, gsc_lat;
        };
        std::map<std::string, Res> res;
        int seq = 0;                           // the combined hand-off's sequence (distinct each frame)
        size_t k = 1;
        for (int r = 0; r < rounds; ++r) {
            for (const std::string& m : modes) {
                for (int i = -W; i < N; ++i, ++k) {
                    const auto t0 = Clock::now();
                    double t_main = NAN, t_gsc = NAN;
                    if (m == "main") {
                        do_main(k);
                    } else if (m == "gsc") {
                        do_gsc(k);
                    } else if (m == "serial") {
                        do_main(k);
                        t_main = ms_between(t0, Clock::now());
                        do_gsc(k);
                    } else if (m == "combined") {
                        // seq is unique; the GSC thread reads the frame index from it (k % NF is all it needs)
                        const int s = static_cast<int>(k % NF) + static_cast<int>(NF) * (++seq % 1000);
                        gate.go.store(s, std::memory_order_release);
                        do_main(k);
                        t_main = ms_between(t0, Clock::now());
                        while (gate.done.load(std::memory_order_acquire) != s) std::this_thread::yield();
                        t_gsc = NAN;
                    } else {
                        throw std::runtime_error("unknown mode " + m + " (main, gsc, serial, combined)");
                    }
                    const double t = ms_between(t0, Clock::now());
                    if (i < 0) continue;
                    Res& R = res[m];
                    R.frame.push_back(t);
                    if (std::isfinite(t_main)) R.main_lat.push_back(t_main);
                    (void)t_gsc;
                }
            }
        }
        gate.quit.store(true);
        gth.join();

        int lo = 0, hi = 0;
        cudaDeviceGetStreamPriorityRange(&lo, &hi);
        cudaDeviceProp prop{};
        int dev = 0;
        cudaGetDevice(&dev);
        cudaGetDeviceProperties(&prop, dev);
        const int sms = gsc::fast::green_sm_count();
        std::ostringstream o;
        o.precision(5);
        o << "{\"device\": \"" << prop.name << "\", \"device_sms\": " << prop.multiProcessorCount << ", \"gsc_green_sms\": " << sms
          << ", \"gsc_fast_solve1\": " << (gsc::fast_solve1() ? 1 : 0) << ", \"gsc_fast_ncand\": " << gsc::fast_ncand()
          << ", \"cuda_graph\": " << (arg(a, "--cuda-graph", "1") != "0" ? 1 : 0)
          << ", \"stream_priority\": {\"main\": " << hi << ", \"gsc\": " << lo << "}, \"main_engine\": \"" << eng << "\", \"gsc_engine\": \""
          << gsc_engine << "\", \"clip\": \"" << clip << "\", \"frames_in_clip\": " << NF << ", \"n\": " << N << ", \"warmup\": " << W
          << ", \"rounds\": " << rounds << ", \"gsc_threads\": " << cc.threads << ", \"modes\": {";
        bool first = true;
        std::printf("ml_gsc_bench: %s, %s; main %s; gsc %s; %zu clip frames; %d x %d frames a mode\n", prop.name,
                    sms > 0 ? ("green context " + std::to_string(sms) + " SMs").c_str() : ("all " + std::to_string(prop.multiProcessorCount) + " SMs").c_str(),
                    eng.c_str(), gsc_engine.c_str(), NF, rounds, N);
        for (const std::string& m : modes) {
            const Res& R = res[m];
            o << (first ? "" : ", ") << "\"" << m << "\": {\"frame_ms\": {\"p50\": " << pct(R.frame, 50) << ", \"p90\": " << pct(R.frame, 90)
              << ", \"p99\": " << pct(R.frame, 99) << ", \"min\": " << pct(R.frame, 0) << "}";
            if (!R.main_lat.empty())
                o << ", \"main_done_ms\": {\"p50\": " << pct(R.main_lat, 50) << ", \"p90\": " << pct(R.main_lat, 90) << ", \"p99\": " << pct(R.main_lat, 99) << "}";
            o << "}";
            first = false;
            std::printf("  %-9s frame p50 %7.3f  p90 %7.3f  p99 %7.3f  min %7.3f ms", m.c_str(), pct(R.frame, 50), pct(R.frame, 90), pct(R.frame, 99),
                        pct(R.frame, 0));
            if (!R.main_lat.empty()) std::printf("   | main net done p50 %7.3f  p90 %7.3f ms", pct(R.main_lat, 50), pct(R.main_lat, 90));
            std::printf("\n");
        }
        o << "}, \"sightings_main\": " << n_inst_main << ", \"insts_gsc\": " << n_inst_gsc << ", \"gsc_frames_with_att\": " << n_att << "}";
        if (res.count("serial") && res.count("combined"))
            std::printf("  combined / serial (p50) = %.3f\n", pct(res["combined"].frame, 50) / pct(res["serial"].frame, 50));
        if (!arg(a, "--out").empty()) {
            std::ofstream f(arg(a, "--out"));
            f << o.str() << "\n";
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ml_gsc_bench: %s\n", e.what());
        return 1;
    }
}
