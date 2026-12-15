// net_decode.hpp -- the corner net's outputs to instances: flight_client/gate_net.py's decoders
// (rtmo_head, yolo_head), line for line, so the board's C++ and the laptop's Python agree on every
// kept instance given the same raw outputs (flight_client/test_gate_net_native.py holds them to it).
//
// rtmo_head decode: follows MMPose's RTMOHead (Apache-2.0; THIRD_PARTY_NOTICES.md).
//
//   keep    score > tau, compared in float32 (numpy compares a float32 array to the float32 of tau)
//   order   descending score, stable (ties keep prior order: np.argsort(-s, kind="stable"))
//   NMS     greedy, IoU on xyxy in double with no +1, inter / max(A + B - inter, 1e-12), suppress IoU > thr
//   cap     the first max_inst survivors
#pragma once

#include <array>
#include <string>
#include <vector>

namespace gnet {

struct Instance {
    float score = 0.0f;
    std::array<float, 4> box{};                 // xyxy, canvas px (as the graph gives them)
    std::array<float, 16> kpts{};               // 8 x (x, y), canvas px
    std::array<float, 8> kconf{};
};

struct DecodeConfig {
    std::string name;                           // rtmo_head | yolo_head | rtmo_dcc_cpu
    float score_min = 0.4f;
    double nms_iou = 0.65;
    int max_inst = 6;
};

// The decoders the C++ runs (the trt backend): the head-only graphs. rtmo_ort's in-graph NMS has no
// TensorRT plugin on JetPack 6.2 and is the ort backend's only.
bool known_decoder(const std::string& name);
// priors / anchors a head-only graph has at this input (strides 16/32 for RTMO, 8/16/32 for YOLOv8)
int n_priors(const std::string& name, int input_w, int input_h);

// scores (N), bboxes (N x 4), kpts (N x 8 x 2), kpt_scores (N x 8), all float32, row-major.
// Returns the instances, highest score first; n_raw = the priors above tau before NMS.
std::vector<Instance> decode_head(const DecodeConfig& cfg, int N, const float* scores, const float* bboxes,
                                  const float* kpts, const float* kpt_scores, int& n_raw);

// decode_head's selection alone (score > tau, the stable sort, the greedy NMS, the cap): the kept rows, highest score first.
// decode_head is this, then the copy of each kept row.
std::vector<int> select_rows(const DecodeConfig& cfg, int N, const float* scores, const float* bboxes, int& n_raw);

// rtmo_dcc_cpu (stage D, dcc_cpu.hpp): a graph that ends at the head's convs -- scores (N), bboxes (N x 4), kpt_scores (N x 8) and
// the pose vectors (N x P) -- with `anchor` (N: the prior of each row; nullptr: row i is prior i). The same selection as
// decode_head (so the same instances, scores, boxes and visibilities), then the DCC for the kept rows only.
class DccCpu;
std::vector<Instance> decode_dcc_cpu(const DecodeConfig& cfg, int N, const float* scores, const float* bboxes, const float* kpt_scores,
                                     const float* pose, const float* anchor, DccCpu& dcc, int& n_raw, double* ms_dcc = nullptr);

}  // namespace gnet
