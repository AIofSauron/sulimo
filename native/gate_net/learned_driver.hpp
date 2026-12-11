// learned_driver.hpp -- gnet::LearnedFrameDriver: the 960x540 tap to the net's instances in TAP
// pixels, the board's half of flight_client/gate_net.py's TrtCornerNet. The budget it is held to
// (DET_NET_LAT_P99_MS, 10 ms on the Orin) is exactly this call: tap buffer -> corners.
//
//   letterbox   cv::warpAffine, INTER_LINEAR, border 114, the 2x3 matrix in float32 -- the
//               Python's own call (gate_net.letterbox), so the canvases agree byte for byte when
//               the OpenCV is the same one
//   to tensor   HWC uint8 BGR -> CHW float32 0..255 (mean 0, std 1) in the pinned input buffer
//   inference   TrtRunner::run (H2D, enqueueV3, D2H, one stream)
//   decode      net_decode.cpp (gate_net's decoders) on the engine's rows: every prior, or the K of a top-K engine (outputs
//               (1, K[, ...]) plus anchor_idx (1, K), rows in ascending anchor order, so the stable sort ties as on the full graph);
//               rtmo_dcc_cpu: the same selection, then the DCC on the CPU for the survivors (dcc_cpu.hpp, on this thread or a pool)
//   back        x = (x - pad_x) / s, y = (y - pad_y) / s in double (gate_net.canvas_to_src)
//
// What this is NOT yet (docs/learned/RUNTIME.md "Not done"): the letterbox on the GPU (a fused
// kernel from the tap buffer) and a CUDA graph around enqueueV3. The pose, verdict and publish
// stay the v2 module's (gate_net.gate_corners -> NativeV2.pose_stage -> _v2_published), reached
// from Python as on every other v2 frame.
#pragma once

#include <array>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "dcc_cpu.hpp"
#include "net_decode.hpp"
#include "trt_runner.hpp"

namespace gnet {

struct DriverConfig {
    std::string engine;
    DecodeConfig decode;
    int input_w = 640, input_h = 384;
    int n_priors = 0;                           // what the Python decoder expects (0: computed here)
    bool cuda_graph = false;                    // TrtRunner::set_cuda_graph (the nodes' `cuda_graph` param)
    // decode rtmo_dcc_cpu (stage D, dcc_cpu.hpp): the DCC's weights (empty: the engine's path + ".dcc", where net_engine.py build puts
    // them) and its threads (1: the survivors one after another on the frame's thread; t > 1: a fixed pool, one instance per thread)
    std::string dcc_weights;
    int dcc_threads = 1;
    std::string dcc_onnx_sha256;                // when set: the weights must name this graph (the engine sidecar's onnx_sha256)
};

struct NetResult {
    std::vector<Instance> inst;                 // canvas px
    std::vector<std::array<double, 4>> box_src;  // source (tap) px
    std::vector<std::array<double, 16>> kpts_src;
    int n_raw = 0;
    // a top-K engine (tools/learned/export/topk_head.py: the pose head on the K best anchors, an anchor_idx output): the frame
    // MAY have lost an anchor above tau when every one of its K rows is above tau (never seen at K 128 on the held-out logs:
    // docs/architecture/gsc-realtime.md); a full engine never sets it
    bool topk_saturated = false;
    double ms_pre = 0, ms_infer = 0, ms_decode = 0, ms_total = 0;
    double ms_dcc = 0;                          // rtmo_dcc_cpu: the DCC on the survivors (inside ms_decode)
};

class LearnedFrameDriver {
public:
    explicit LearnedFrameDriver(DriverConfig cfg);
    NetResult infer(const cv::Mat& tap_bgr);    // CV_8UC3, any size (the tap is 960x540)
    const DriverConfig& config() const { return cfg_; }
    TrtRunner& runner() { return *trt_; }
    const TrtRunner& runner() const { return *trt_; }
    int rows() const { return rows_; }          // the decoded rows: n_priors, or K for a top-K engine
    bool topk() const { return topk_; }
    const DccCpu* dcc() const { return dcc_.get(); }   // rtmo_dcc_cpu only

private:
    DriverConfig cfg_;
    std::unique_ptr<TrtRunner> trt_;
    std::unique_ptr<DccCpu> dcc_;
    std::string in_name_;
    int rows_ = 0;
    bool topk_ = false;
    cv::Mat canvas_;
};

}  // namespace gnet
