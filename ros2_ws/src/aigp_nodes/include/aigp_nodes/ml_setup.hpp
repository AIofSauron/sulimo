// ml_setup.hpp -- the learned detector's configuration from the bundle's detector section (tools/ros2/vision_cfg.py `net`), shared by
// ml_detector_node (gate_detector_node.cpp built with AIGP_WITH_ML) and ml_detector_run (the same frame offline).
#pragma once

#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>

#include <yaml-cpp/yaml.h>

#include "aigp_nodes/sha256.hpp"
#include "detector_v2/net_stage.hpp"
#include "gate_net/learned_driver.hpp"

namespace aigp {
namespace ml {

inline bool file_ok(const std::string& p) { return std::ifstream(p).good(); }

// The engine the net runs from, as learned_detector_node.py's _runtime chose it: `given` (net_engine:=) when set, else DET_NET_ENGINE when the
// bundle's backend is trt, else the ONNX's install-time engine beside it: X.onnx -> X.top<K>.engine with topk K > 0 (net_topk, default
// kDefaultTopK: the pose head on the K best anchors, tools/learned/export/topk_head.py; the same instances as the full graph, a third of its GPU
// time: docs/architecture/gsc-realtime.md), X.engine with topk 0 (the full graph). Relative paths are from `repo`. Missing (or its .json
// sidecar missing): the caller refuses to start, as the Python node did. Whichever engine it is, LearnedFrameDriver reads K from its outputs.
// K 64 since 2026-11-10: its bar change (valid GSC 304 -> 301) is inside the FP16 rebuild noise of K 128 itself (three fresh builds of the
// same top128 ONNX: 304 / 297 / 303, cheap_variants/RESULTS.md); it runs with score_min >= 0.5 (driver_config). net_topk:=128 / 0 need the full graph, OBSOLETE since 2026-11-23 (below).
constexpr int kDefaultTopK = 64;
// The DCC's CPU threads of a stage-D engine (decode rtmo_dcc_cpu): the node's net_dcc_threads (run_file.NODE_PARAMS), ml_detector_run's
// --dcc-threads, mode_probe's --net-dcc-threads. Timing only: the corners are bit-identical for any count (dcc_cpu.hpp).
constexpr int kDefaultDccThreads = 3;

// The ONNX's own sidecar (X.onnx.json) `topk`: K > 0 when the ONNX is itself a top-K graph (topk_head.py, export_head_size.py --topk),
// 0 when it is a full graph (or names none), -1 when there is no readable sidecar.
inline int onnx_topk(const std::string& onnx) {
    try {
        const YAML::Node sc = YAML::LoadFile(onnx + ".json");
        return sc["topk"] ? sc["topk"].as<int>() : 0;
    } catch (const std::exception&) {
        return -1;
    }
}

// The ONNX's sidecar `decoder` (export_head_size.py --dcc-cpu writes rtmo_dcc_cpu), "" when it names none: the build command's --decode.
inline std::string onnx_decoder(const std::string& onnx) {
    try {
        const YAML::Node sc = YAML::LoadFile(onnx + ".json");
        return sc["decoder"] ? sc["decoder"].as<std::string>() : std::string();
    } catch (const std::exception&) {
        return std::string();
    }
}

// Since 2026-11-23 the bundle's ONNX (runs/detector/ml_main_net.yaml DET_NET_ENGINE) is the recommended main net, itself a
// top-64 graph (sim90_exposure_wide_epoch_1_head_only.l0.top64.dcccpu.onnx): its install-time engine is X.engine (onboard/net_engine.py
// build's default --out), and net_topk must be its K (64, the default) -- a different K asked for another graph cut from the full graph
// sim90_exposure_wide_epoch_1_head_only.onnx, which is OBSOLETE (models/learned/obsolete/; Neel 2026-11-23: only the recommended model at
// models/learned/), so it is refused, never silently replaced. A full-graph ONNX (an old bundle, an offline tool) keeps the rule below.
inline std::string engine_path(const YAML::Node& net, const std::string& given, const std::string& repo, int topk = kDefaultTopK) {
    auto in_repo = [&](const std::string& p) { return (p.empty() || p[0] == '/') ? p : repo + "/" + p; };
    const std::string backend = net["backend"].as<std::string>();
    const std::string path = net["engine"].IsNull() ? std::string() : net["engine"].as<std::string>();
    if (path.empty() && given.empty()) throw std::runtime_error("ml_detector: DET_NET_ENGINE is not set (--param DET_NET_ENGINE=PATH, or net_engine:=PATH)");
    std::string eng;
    const int own_k = (given.empty() && backend != "trt") ? onnx_topk(in_repo(path)) : 0;
    if (!given.empty()) {
        eng = in_repo(given);
    } else if (backend == "trt") {
        eng = in_repo(path);
    } else if (own_k > 0) {
        const size_t dot = path.rfind('.');
        const std::string stem = dot == std::string::npos ? path : path.substr(0, dot);
        if (topk != own_k)
            throw std::runtime_error("ml_detector: net_topk " + std::to_string(topk) + " asks for another graph than the bundle's ONNX " + path +
                                     ", which is a top-" + std::to_string(own_k) + " graph (its engine " + stem + ".engine). net_topk 0 / 128 "
                                     "ran graphs cut from the full graph sim90_exposure_wide_epoch_1_head_only.onnx, OBSOLETE since 2026-11-23 "
                                     "(models/learned/obsolete/). Give net_topk " + std::to_string(own_k) + " (the default), or net_engine:=PATH "
                                     "for another engine");
        eng = in_repo(stem + ".engine");
        if (!file_ok(eng) || !file_ok(eng + ".json"))
            throw std::runtime_error("ml_detector: the main net's engine " + eng + " (with its .json) is not there. Build it on this machine "
                                     "(an engine belongs to one TensorRT version and GPU): python3 onboard/net_engine.py build " + path +
                                     (onnx_decoder(in_repo(path)).empty() ? std::string() : " --decode " + onnx_decoder(in_repo(path))) +
                                     " (--trt-root DIR --builder python on a laptop), or give net_engine:=PATH");
        const std::string stale = stale_engine_warning(eng, in_repo(path));   // warn only: the engine runs anyway (sha256.hpp)
        if (!stale.empty()) std::fprintf(stderr, "ml_detector: %s\n", stale.c_str());
    } else {
        const size_t dot = path.rfind('.');
        const std::string stem = dot == std::string::npos ? path : path.substr(0, dot);
        eng = in_repo(stem + (topk > 0 ? ".top" + std::to_string(topk) : std::string()) + ".engine");
        if (topk > 0 && (!file_ok(eng) || !file_ok(eng + ".json")))
            throw std::runtime_error("ml_detector: the top-" + std::to_string(topk) + " engine " + eng + " (with its .json) is not there. Make it "
                                     "from the ONNX where it runs: python3 tools/learned/export/topk_head.py " + path + " " + stem + ".top" +
                                     std::to_string(topk) + ".onnx --k " + std::to_string(topk) + " (an onnx-capable python), then python3 "
                                     "onboard/net_engine.py build " + stem + ".top" + std::to_string(topk) + ".onnx (--builder python on a "
                                     "laptop); or net_topk:=0 for the full graph's " + stem + ".engine, or net_engine:=PATH");
    }
    if (!file_ok(eng) || !file_ok(eng + ".json"))
        throw std::runtime_error("ml_detector: the main net runs on TensorRT in the live graph, and its engine " + eng + " (with " +
                                 eng.substr(eng.rfind('/') + 1) + ".json) is not there. Build it from the ONNX where it runs: python3 "
                                 "onboard/net_engine.py build " + (path.size() > 5 && path.substr(path.size() - 5) == ".onnx" ? path : std::string("X.onnx")) +
                                 " --out " + eng + " (--builder python on a laptop), or give net_engine:=PATH");
    return eng;
}

// A top-K engine with K <= kSmallTopK gives the full graph's instances only while no frame has more than K anchors above score_min: the
// most on any bar-log frame is 47 at 0.5 but 67 at 0.4 (tools/learned/export/cheap_variants/RESULTS.md). So such an engine runs with
// score_min >= kSmallTopKScoreMin: a lower bundle value is raised to it, with a warning (raised, not refused: the node must start
// unattended at the venue). K is the engine sidecar's `topk` (topk_head.py writes it, net_engine.py carries it); none: the full graph.
constexpr int kSmallTopK = 64;
constexpr float kSmallTopKScoreMin = 0.5f;
inline int sidecar_topk(const std::string& engine) {
    try {
        const YAML::Node sc = YAML::LoadFile(engine + ".json");
        return sc["topk"] ? sc["topk"].as<int>() : 0;
    } catch (const std::exception&) {
        return 0;   // engine_path / label_shift_canvas refuse a missing or unreadable sidecar
    }
}

// Stage D (docs/architecture/light-mainnet-design.md): an engine built from a --dcc-cpu graph (tools/learned/export/export_head_size.py) ends
// at the head's convs and needs the decode rtmo_dcc_cpu (the DCC on the CPU for the NMS survivors, native/gate_net/dcc_cpu.hpp). The ENGINE
// selects it: its sidecar's `decoder` (export_head_size.py writes it into the ONNX's sidecar, net_engine.py carries it) replaces the
// bundle's rtmo_head, the DCC's weights are the engine's .dcc (net_engine.py build copies it there) and must name the engine's ONNX
// (onnx_sha256). Any other engine: the bundle's decoder, as before. dcc_threads: DriverConfig::dcc_threads (the node's net_dcc_threads).
inline YAML::Node engine_sidecar(const std::string& engine) {
    try {
        return YAML::LoadFile(engine + ".json");
    } catch (const std::exception&) {
        return YAML::Node();   // engine_path / label_shift_canvas refuse a missing or unreadable sidecar
    }
}

// `warn` (optional) gets the score_min clamp's message; without it the message goes to stderr
inline gnet::DriverConfig driver_config(const YAML::Node& n, const std::string& engine, std::string* warn = nullptr, int dcc_threads = 1) {
    gnet::DriverConfig nc;
    nc.engine = engine;
    nc.decode.name = n["decode"].as<std::string>();
    const YAML::Node esc = engine_sidecar(engine);
    if (esc.IsMap() && esc["decoder"] && esc["decoder"].as<std::string>() == "rtmo_dcc_cpu") {
        if (nc.decode.name != "rtmo_head" && nc.decode.name != "rtmo_dcc_cpu")
            throw std::runtime_error("ml_detector: the engine " + engine + " is a stage-D RTMO engine (decoder rtmo_dcc_cpu), the bundle's decode is " +
                                     nc.decode.name);
        nc.decode.name = "rtmo_dcc_cpu";
        nc.dcc_weights = engine + ".dcc";
        nc.dcc_threads = dcc_threads;
        if (!esc["onnx_sha256"] || esc["onnx_sha256"].IsNull())
            throw std::runtime_error("ml_detector: the stage-D engine's sidecar " + engine + ".json names no onnx_sha256 (rebuild it with onboard/net_engine.py build)");
        nc.dcc_onnx_sha256 = esc["onnx_sha256"].as<std::string>();
    } else if (nc.decode.name == "rtmo_dcc_cpu") {
        throw std::runtime_error("ml_detector: the bundle's decode is rtmo_dcc_cpu (a stage-D graph), but the engine " + engine + " is not one (its "
                                 "sidecar names no decoder rtmo_dcc_cpu): build the engine from the recommended "
                                 "sim90_exposure_wide_epoch_1_head_only.l0.top64.dcccpu.onnx with --decode rtmo_dcc_cpu, or run an in-graph-DCC "
                                 "engine with --param DET_NET_DECODE=rtmo_head");
    }
    nc.decode.score_min = static_cast<float>(n["score_min"].as<double>());
    const int k = sidecar_topk(engine);
    if (k > 0 && k <= kSmallTopK && nc.decode.score_min < kSmallTopKScoreMin) {
        const std::string msg = "ml_detector: the top-" + std::to_string(k) + " engine needs score_min >= " + std::to_string(kSmallTopKScoreMin) +
                                " (the bundle's " + std::to_string(nc.decode.score_min) + " could pass more than K anchors on a frame); raised to " +
                                std::to_string(kSmallTopKScoreMin);
        nc.decode.score_min = kSmallTopKScoreMin;
        if (warn) *warn = msg;
        else std::fprintf(stderr, "WARNING %s\n", msg.c_str());
    }
    nc.decode.nms_iou = n["nms_iou"].as<double>();
    nc.decode.max_inst = n["max_inst"].as<int>();
    nc.input_w = n["input_w"].as<int>();
    nc.input_h = n["input_h"].as<int>();
    return nc;
}

inline gv2::NetStageConfig stage_config(const YAML::Node& n) {
    gv2::NetStageConfig sc;
    sc.corner_conf = n["corner_conf"].as<double>();
    // DET_NET_BORDER_PX (a bundle made before it has none: 0, as flown)
    if (n["border_px"]) sc.border_px = n["border_px"].as<double>();
    if (!(sc.border_px >= 0.0) || !std::isfinite(sc.border_px))
        throw std::runtime_error("ml_detector: the bundle's net border_px (DET_NET_BORDER_PX) must be finite and >= 0");
    sc.trust_side_frac = n["trust_side_frac"].as<double>();
    sc.require_gate = n["require_gate"].as<bool>();
    sc.bearing_min_score = n["bearing_min_score"].as<double>();
    sc.fallback = n["fallback"].as<std::string>();
    sc.stacked_rigid = n["stacked_rigid"].as<bool>();
    sc.aux_onboard = n["aux_onboard"].as<bool>();
    sc.gap_fill_v2 = n["gap_fill_v2"].as<bool>();
    const std::string why = gv2::NetStage::unsupported(sc);
    if (!why.empty()) throw std::runtime_error("ml_detector: " + why);
    return sc;
}

// (2026-11-21) the net's corner refiner (native/detector_v2/net_refine.hpp) from the node's parameters (net_refine, net_refine_foreign_bar,
// net_refine_max_range_m,
// net_refine_sigma_raw_px, net_refine_sigma_refined_px: run_file.NODE_PARAMS) and the bundle's net section (frame_scale: the tap's
// half-pixel term). On with a bundle that has no frame_scale is refused (make the bundle again with tools/ros2/bundle.py).
// the per-corner noise (native px) the node's net_refine_sigma_* default to: see run_file.NODE_PARAMS for where they were measured
constexpr double kRefineSigmaRawPx = 2.3;
constexpr double kRefineSigmaRefinedPx = 0.9;
constexpr double kRefineMaxRangeM = 14.0;   // net_refine_max_range_m: the apparent range past which the net's corners stay
inline void set_refine(gv2::NetStageConfig& sc, const YAML::Node& n, bool on, double foreign_bar, double max_range_m, double sigma_raw_px,
                       double sigma_refined_px, bool gpu = true) {
    sc.refine = gv2::NetRefineConfig();
    sc.refine.on = on;
    sc.refine.gpu = gpu;
    sc.refine.foreign_bar = foreign_bar;
    sc.refine.max_range_m = max_range_m;
    sc.refine.sigma_raw_px = sigma_raw_px;
    sc.refine.sigma_refined_px = sigma_refined_px;
    if (!on) return;
    if (!n["frame_scale"])
        throw std::runtime_error("ml_detector: net_refine is on but the bundle's net section has no frame_scale (an older bundle): make it again "
                                 "with tools/ros2/bundle.py, or net_refine:=false");
    const double fs = n["frame_scale"].as<double>();
    if (!(fs > 0.0 && fs <= 1.0)) throw std::runtime_error("ml_detector: the bundle's net frame_scale " + std::to_string(fs) + " is not in (0, 1]");
    sc.refine.tap_offset_px = 0.5 * (1.0 - fs);   // tap pixel u's content is at (u + 0.5) / fs - 0.5 native, the model reads u / fs
}

// gate_net.label_shift_canvas: the canvas-pixel shift subtracted from every decoded keypoint, from the engine's sidecar
// label_pixel_convention (corner-aligned-v1: 0.5 - 0.5 / 3; pixel-centre: 0). A missing sidecar or an unknown convention is refused.
inline double label_shift_canvas(const std::string& engine) {
    YAML::Node sc;
    try {
        sc = YAML::LoadFile(engine + ".json");
    } catch (const std::exception& e) {
        throw std::runtime_error("ml_detector: " + engine + ".json: " + e.what());
    }
    const std::string conv = sc["label_pixel_convention"] ? sc["label_pixel_convention"].as<std::string>() : std::string();
    if (conv == "pixel-centre") return 0.0;
    if (conv == "corner-aligned-v1") return 0.5 - 0.5 * (1.0 / 3.0);
    throw std::runtime_error("ml_detector: " + engine + ".json: label_pixel_convention '" + conv + "' is " + (conv.empty() ? "missing" : "unknown") +
                             "; one of corner-aligned-v1, pixel-centre");
}

// the net's instances as the stage takes them; `shift_tap`: label_shift_canvas / the letterbox scale (tap px), subtracted from the keypoints
inline std::vector<gv2::NetInstance> instances(const gnet::NetResult& nr, double shift_tap) {
    std::vector<gv2::NetInstance> inst(nr.inst.size());
    for (size_t i = 0; i < nr.inst.size(); ++i) {
        inst[i].score = nr.inst[i].score;
        for (int k = 0; k < 4; ++k) inst[i].box[k] = nr.box_src[i][static_cast<size_t>(k)];
        for (int k = 0; k < 16; ++k) inst[i].kpts[k] = nr.kpts_src[i][static_cast<size_t>(k)] - shift_tap;
        for (int k = 0; k < 8; ++k) inst[i].kconf[k] = static_cast<double>(nr.inst[i].kconf[static_cast<size_t>(k)]);
    }
    return inst;
}

}  // namespace ml
}  // namespace aigp
