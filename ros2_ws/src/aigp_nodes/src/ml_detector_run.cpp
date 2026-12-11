// ml_detector_run -- the learned detector's frame offline, no ROS: a recorded run's camera.mkv through the same code ml_detector_node
// runs (gnet::LearnedFrameDriver, then gv2::NetStage). The video is decoded in order and each frame scaled to the 960 x 540 tap with
// INTER_LINEAR, as tools/replay/v1pv2_frames.py does; one JSON line per frame (file frame k from 0, the sightings with every field the
// node publishes), read by tools/replay/ml_cpp_rows.py to make the detector parquet the fusion replay takes.
//
//   ml_detector_run --bundle B.json --repo REPO --video camera.mkv --out rows.jsonl [--net-engine E | --net-topk K] [--lo N --hi N]
//                   [--tap-w 960] [--upright-rp rp.csv] [--level-rp rp.csv] [--cuda-graph 1|0]
//
// --net-refine 0|1 (the node's net_refine; default 0): the net's corners refined on the tap's red edges (native/detector_v2/net_refine.hpp);
// --net-refine-gpu 0|1 (default 1): the refiner's edges on the GPU (0: the CPU, the same corners; offline A/B only); --net-refine-foreign-bar,
// --net-refine-max-range-m, --net-refine-sigma-raw-px, --net-refine-sigma-refined-px: the node's net_refine_* parameters (defaults as run_file.NODE_PARAMS).
// --corners-out FILE: one JSON line per frame, every net instance's admitted corners as given and as refined (tap px), their outcome flags,
// foreign shares and shifts (the audit and the noise measurement read it).
//
// --cuda-graph: the net's launches as one captured CUDA graph (ml_detector_node's cuda_graph; default 1; bit-identical rows).
//
// --net-topk: the engine beside the bundle's ONNX, as ml_detector_node's net_topk (ml_setup.hpp engine_path; default ml::kDefaultTopK = 64). The recommended
// ONNX (2026-11-23) is itself a top-64 graph: its engine is X.engine and any other K is refused. A full-graph ONNX: 64 X.top64.engine; 128: X.top128.engine; 0: X.engine.
//
// --dcc-threads N: a stage-D engine's DCC on N CPU threads (ml_detector_node's net_dcc_threads, default 3; the same rows for any N); ms_dcc
// in each row is its time (0 for any other engine).
//
// --upright-rp: only with --gate-upright level bundles (k,roll_rad,pitch_rad per line); `body` bundles need none.
// --level-rp: the same csv, the LEVEL attitude for CornerConfig::occlusion_fit (corners.occlusion_fit in the bundle) on a `body`
// bundle -- the node's /est/state at the capture time; made offline from the log's estimator attitude (att_est.py).
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#include <string>

#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#include <yaml-cpp/yaml.h>

#include "aigp_nodes/common.hpp"
#include "aigp_nodes/ml_setup.hpp"
#include "detector_v2/cuda/mask_cuda.hpp"
#include "detector_v2/frame_driver_load.hpp"

using namespace aigp;

namespace {

void num(std::FILE* f, double v) {
    if (std::isfinite(v)) std::fprintf(f, "%.17g", v);
    else std::fputs("null", f);
}

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

}  // namespace

int main(int argc, char** argv) {
    std::map<std::string, std::string> a;
    for (int i = 1; i + 1 < argc; i += 2) a[argv[i]] = argv[i + 1];
    for (const char* k : {"--bundle", "--repo", "--video", "--out"})
        if (!a.count(k)) {
            std::fprintf(stderr, "usage: ml_detector_run --bundle B.json --repo REPO --video camera.mkv --out rows.jsonl [--net-engine E] [--lo N --hi N]\n");
            return 2;
        }
    try {
        const YAML::Node b = YAML::LoadFile(a["--bundle"]);
        const YAML::Node d = b["vision"]["detector"];
        if (d["mode"].as<std::string>() != "learned") throw std::runtime_error("the bundle's detector is not learned");
        const gv2::DriverConfig dc = gv2_load::driver_config_from(YamlAcc(d));
        const YAML::Node n = d["net"];
        const std::string eng = ml::engine_path(n, a.count("--net-engine") ? a["--net-engine"] : "", a["--repo"],
                                                a.count("--net-topk") ? std::atoi(a["--net-topk"].c_str()) : ml::kDefaultTopK);
        const int dcc_threads = a.count("--dcc-threads") ? std::atoi(a["--dcc-threads"].c_str()) : ml::kDefaultDccThreads;   // ml_detector_node's net_dcc_threads
        gnet::LearnedFrameDriver net(ml::driver_config(n, eng, nullptr, dcc_threads));
        net.runner().set_cuda_graph(!a.count("--cuda-graph") || a["--cuda-graph"] != "0");
        auto argd = [&](const char* k, double d) { return a.count(k) ? std::atof(a[k].c_str()) : d; };
        gv2::NetStageConfig sc = ml::stage_config(n);
        ml::set_refine(sc, n, a.count("--net-refine") && a["--net-refine"] != "0", argd("--net-refine-foreign-bar", 0.10),
                       argd("--net-refine-max-range-m", ml::kRefineMaxRangeM),
                       argd("--net-refine-sigma-raw-px", ml::kRefineSigmaRawPx), argd("--net-refine-sigma-refined-px", ml::kRefineSigmaRefinedPx),
                       !a.count("--net-refine-gpu") || a["--net-refine-gpu"] != "0");
        gv2::NetStage stage(dc, sc);
        std::FILE* cout_f = a.count("--corners-out") ? std::fopen(a["--corners-out"].c_str(), "w") : nullptr;
        if (a.count("--corners-out") && !cout_f) throw std::runtime_error("cannot write " + a["--corners-out"]);
        const double shift_canvas = ml::label_shift_canvas(eng);
        std::string clamp_seen;   // the first driver_config call above already printed the score_min clamp, if any
        const gnet::DriverConfig ndc = ml::driver_config(n, eng, &clamp_seen, dcc_threads);
        const std::string upright = d["upright"] ? d["upright"].as<std::string>() : std::string("body");
        const double tilt = d["camera_tilt_rad"] ? d["camera_tilt_rad"].as<double>() : 0.0;
        std::map<int, std::pair<double, double>> rp;
        if (upright == "level") {
            if (!a.count("--upright-rp")) throw std::runtime_error("the bundle is --gate-upright level: --upright-rp rp.csv (k,roll_rad,pitch_rad)");
            std::ifstream f(a["--upright-rp"]);
            int k;
            double r, p;
            char c1, c2;
            while (f >> k >> c1 >> r >> c2 >> p) rp[k] = {r, p};
        }
        std::map<int, std::pair<double, double>> lrp;
        if (a.count("--level-rp")) {
            std::ifstream f(a["--level-rp"]);
            int k;
            double r, p;
            char c1, c2;
            while (f >> k >> c1 >> r >> c2 >> p) lrp[k] = {r, p};
        }
        const int lo = a.count("--lo") ? std::atoi(a["--lo"].c_str()) : 0;
        const int hi = a.count("--hi") ? std::atoi(a["--hi"].c_str()) : (1 << 30);
        const int tap_w = a.count("--tap-w") ? std::atoi(a["--tap-w"].c_str()) : 960;
        const int tap_h = tap_w * 9 / 16;
        cv::VideoCapture cap(a["--video"]);
        if (!cap.isOpened()) throw std::runtime_error("cannot open " + a["--video"]);
        std::FILE* out = std::fopen(a["--out"].c_str(), "w");
        if (!out) throw std::runtime_error("cannot write " + a["--out"]);
        std::fprintf(out, "{\"engine\":\"%s\",\"net\":\"%s\",\"net_rows\":%d,\"topk\":%d}\n", eng.c_str(), net.runner().device_name().c_str(),
                     net.rows(), net.topk() ? 1 : 0);
        cv::Mat img;
        long n_frames = 0, n_sat = 0;
        double sum_pre = 0, sum_inf = 0, sum_dec = 0, sum_stage = 0, sum_ref = 0;
        long n_ref = 0, n_att = 0, n_for = 0, n_far = 0, n_gpufail = 0, n_refit = 0;
        for (int k = 0;; ++k) {
            if (k >= hi) break;
            if (k < lo) {
                if (!cap.grab()) break;
                continue;
            }
            if (!cap.read(img)) break;
            if (img.cols != tap_w) cv::resize(img, img, cv::Size(tap_w, tap_h), 0, 0, cv::INTER_LINEAR);
            img = img.clone();
            std::optional<Upright> up;
            if (upright == "level" && rp.count(k)) up = upright_from_rp(rp[k].first, rp[k].second, tilt);
            std::optional<Upright> up_lv;
            if (lrp.count(k)) up_lv = upright_from_rp(lrp[k].first, lrp[k].second, tilt);
            else if (upright == "level" && rp.count(k)) up_lv = up;
            const double t0 = now_ms();
            const gnet::NetResult nr = net.infer(img);
            const double t1 = now_ms();
            const gv2::NetStageResult sr = stage.frame(img, ml::instances(nr, shift_canvas / std::min(ndc.input_w / static_cast<double>(img.cols), ndc.input_h / static_cast<double>(img.rows))), up ? &*up : nullptr, up_lv ? &*up_lv : nullptr);
            const double t2 = now_ms();
            sum_pre += nr.ms_pre, sum_inf += nr.ms_infer, sum_dec += nr.ms_decode, sum_stage += sr.total_ms, sum_ref += sr.refine.ms_total;
            n_ref += sr.refine.refined, n_att += sr.refine.attempted, n_for += sr.refine.foreign, n_far += sr.refine.far, n_gpufail += sr.refine.gpu_failed ? 1 : 0;
            n_refit += static_cast<long>(sr.n_refit);
            if (cout_f) {
                std::fprintf(cout_f, "{\"k\":%d,\"ms_refine\":%.4f,\"ms_foreign\":%.4f,\"ms_gpu\":%.4f,\"gpu_edges\":%d,\"inst\":[", k, sr.refine.ms_total,
                             sr.refine.ms_foreign, sr.refine.ms_gpu, sr.refine.gpu_edges);
                for (size_t i = 0; i < sr.corners.size(); ++i) {
                    const gv2::NetRefineCorners& c = sr.corners[i];
                    std::fprintf(cout_f, "%s{\"score\":", i ? "," : "");
                    num(cout_f, i < nr.inst.size() ? nr.inst[i].score : NAN);
                    std::fputs(",\"raw\":[", cout_f);
                    for (int s = 0; s < 8; ++s) {
                        std::fputs(s ? ",[" : "[", cout_f); num(cout_f, c.raw[s].x); std::fputc(',', cout_f); num(cout_f, c.raw[s].y); std::fputc(']', cout_f);
                    }
                    std::fputs("],\"uv\":[", cout_f);
                    for (int s = 0; s < 8; ++s) {
                        std::fputs(s ? ",[" : "[", cout_f); num(cout_f, c.uv[s].x); std::fputc(',', cout_f); num(cout_f, c.uv[s].y); std::fputc(']', cout_f);
                    }
                    std::string fl(8, '-');
                    for (int s = 0; s < 8; ++s) fl[static_cast<size_t>(s)] = static_cast<char>(c.flag[s]);
                    std::fprintf(cout_f, "],\"flags\":\"%s\",\"foreign\":[", fl.c_str());
                    for (int s = 0; s < 8; ++s) { if (s) std::fputc(',', cout_f); num(cout_f, c.foreign[s]); }
                    std::fputs("],\"shift\":[", cout_f);
                    for (int s = 0; s < 8; ++s) { if (s) std::fputc(',', cout_f); num(cout_f, c.shift[s]); }
                    std::fputs("]}", cout_f);
                }
                std::fputs("]}\n", cout_f);
            }
            ++n_frames;
            std::fprintf(out, "{\"k\":%d,\"n_inst\":%zu,\"n_cand\":%zu,\"ms_pre\":%.3f,\"ms_infer\":%.3f,\"ms_dec\":%.3f,\"ms_dcc\":%.4f,\"ms_stage\":%.3f,\"ms_total\":%.3f,\"n_raw\":%d,\"topk_sat\":%d,\"rows\":[", k,
                         sr.n_inst, sr.n_candidates, nr.ms_pre, nr.ms_infer, nr.ms_decode, nr.ms_dcc, sr.total_ms, t2 - t0, nr.n_raw, nr.topk_saturated ? 1 : 0);
            n_sat += nr.topk_saturated ? 1 : 0;
            (void)t1;
            for (size_t i = 0; i < sr.sightings.size(); ++i) {
                const gv2::SightingOut& s = sr.sightings[i];
                std::fprintf(out, "%s{\"method\":\"%s\",\"pos\":[", i ? "," : "", s.method.c_str());
                for (int c = 0; c < 3; ++c) {
                    if (c) std::fputc(',', out);
                    num(out, s.pos[c]);
                }
                std::fprintf(out, "],\"has_normal\":%d,\"normal\":[", s.has_normal ? 1 : 0);
                for (int c = 0; c < 3; ++c) {
                    if (c) std::fputc(',', out);
                    num(out, s.normal[c]);
                }
                std::fprintf(out, "],\"range_trusted\":%d,\"range_sigma\":", s.range_trusted ? 1 : 0);
                num(out, s.has_sigma ? s.range_sigma : NAN);
                std::fputs(",\"reproj_px\":", out);
                num(out, s.reproj_px);
                std::fputs(",\"area_px\":", out);
                num(out, s.area_px);
                std::fprintf(out, ",\"opening_center\":%d,\"score\":", s.opening_center ? 1 : 0);
                num(out, i < sr.scores.size() ? sr.scores[i] : NAN);
                std::fputs(",\"bbox\":[", out);
                for (int c = 0; c < 4; ++c) {
                    if (c) std::fputc(',', out);
                    num(out, s.bbox[c]);
                }
                std::fprintf(out, "],\"has_cov\":%d,\"cov\":[", s.has_cov ? 1 : 0);
                for (int c = 0; c < 9; ++c) {
                    if (c) std::fputc(',', out);
                    num(out, s.has_cov ? s.cov[c] : NAN);
                }
                std::fputs("],\"normal_sigma\":", out);
                num(out, s.has_cov ? s.normal_sigma : NAN);
                std::fprintf(out, ",\"verdict\":\"%s\",\"verdict_reason\":\"%s\",\"pose_trusted\":%d", s.verdict.c_str(), s.verdict_reason.c_str(), s.pose_trusted ? 1 : 0);
                std::fprintf(out, ",\"corner_flags\":\"%s\",\"inst\":%d", s.corner_flags.c_str(), i < sr.inst_of.size() ? sr.inst_of[i] : -1);
                std::fputc('}', out);
            }
            std::fputs("]}\n", out);
        }
        std::fclose(out);
        if (cout_f) std::fclose(cout_f);
        if (n_frames && sc.refine.on)
            std::fprintf(stderr, "ml_detector_run: net_refine on (%s): %ld corners attempted, %ld refined, %ld foreign-abstained, %ld instances past the range cap, %ld weighted re-fits, "
                         "%ld GPU failures; mean refine ms %.3f\n", sc.refine.gpu ? "GPU" : "CPU", n_att, n_ref, n_for, n_far, n_refit, n_gpufail, sum_ref / n_frames);
        if (n_frames) {   // V3 GPU module calls (the refiner, the stage's masks): the GPU's own time (cudaEvent, no copies), the wall wait
            double kms = 0.0, wait = 0.0;
            unsigned long long calls = 0;
            gv2::gpu::kernel_time(&kms, &calls, &wait);
            if (calls)
                std::fprintf(stderr, "ml_detector_run: GPU calls %llu, kernels %.4f ms a call, wall wait %.4f ms a call, image uploads %llu\n", calls,
                             kms / static_cast<double>(calls), wait / static_cast<double>(calls), gv2::gpu::image_uploads());
        }
        if (n_frames)
            std::fprintf(stderr, "ml_detector_run: %ld frames (%s, %d rows; top-K saturated frames %ld); mean ms letterbox %.2f, TensorRT %.2f, "
                         "decode %.2f, pose+publish %.2f\n", n_frames, eng.c_str(), net.rows(), n_sat, sum_pre / n_frames, sum_inf / n_frames,
                         sum_dec / n_frames, sum_stage / n_frames);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ml_detector_run: %s\n", e.what());
        return 1;
    }
}
