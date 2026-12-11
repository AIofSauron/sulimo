// net_decode.cpp -- see net_decode.hpp. The NMS is gate_net.nms (flight_client/gate_net.py).
#include "net_decode.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>
#include <stdexcept>

#include "dcc_cpu.hpp"

namespace gnet {

bool known_decoder(const std::string& name) { return name == "rtmo_head" || name == "yolo_head" || name == "rtmo_dcc_cpu"; }

int n_priors(const std::string& name, int w, int h) {
    std::vector<int> strides;
    if (name == "rtmo_head" || name == "rtmo_dcc_cpu") strides = {16, 32};
    else if (name == "yolo_head") strides = {8, 16, 32};
    else throw std::invalid_argument("decoder " + name + ": the C++ runs rtmo_head, yolo_head and rtmo_dcc_cpu");
    int n = 0;
    for (int s : strides) n += (w / s) * (h / s);
    return n;
}

std::vector<int> select_rows(const DecodeConfig& cfg, int N, const float* scores, const float* bboxes, int& n_raw) {
    // 1. score > tau, in float32
    std::vector<int> idx;
    idx.reserve(64);
    for (int i = 0; i < N; ++i)
        if (scores[i] > cfg.score_min) idx.push_back(i);
    n_raw = static_cast<int>(idx.size());
    // 2. descending score, stable over the filtered order (= prior order)
    std::vector<int> order(idx.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        return static_cast<double>(scores[idx[a]]) > static_cast<double>(scores[idx[b]]);
    });
    // 3. greedy NMS in double, exactly gate_net.nms
    auto box = [&](int k, int c) { return static_cast<double>(bboxes[4 * idx[k] + c]); };
    auto area = [&](int k) {
        return std::max(0.0, box(k, 2) - box(k, 0)) * std::max(0.0, box(k, 3) - box(k, 1));
    };
    std::vector<int> keep;
    while (!order.empty()) {
        const int i = order[0];
        keep.push_back(i);
        std::vector<int> rest;
        rest.reserve(order.size());
        const double ai = area(i);
        for (size_t r = 1; r < order.size(); ++r) {
            const int j = order[r];
            const double ix = std::max(0.0, std::min(box(i, 2), box(j, 2)) - std::max(box(i, 0), box(j, 0)));
            const double iy = std::max(0.0, std::min(box(i, 3), box(j, 3)) - std::max(box(i, 1), box(j, 1)));
            const double inter = ix * iy;
            const double iou = inter / std::max(ai + area(j) - inter, 1e-12);
            if (iou <= cfg.nms_iou) rest.push_back(j);
        }
        order.swap(rest);
    }
    // 4. the cap
    if (static_cast<int>(keep.size()) > cfg.max_inst) keep.resize(std::max(0, cfg.max_inst));
    std::vector<int> rows;
    rows.reserve(keep.size());
    for (int k : keep) rows.push_back(idx[k]);
    return rows;
}

std::vector<Instance> decode_head(const DecodeConfig& cfg, int N, const float* scores, const float* bboxes,
                                  const float* kpts, const float* kpt_scores, int& n_raw) {
    const std::vector<int> rows = select_rows(cfg, N, scores, bboxes, n_raw);
    std::vector<Instance> out;
    out.reserve(rows.size());
    for (int p : rows) {
        Instance in;
        in.score = scores[p];
        for (int c = 0; c < 4; ++c) in.box[c] = bboxes[4 * p + c];
        for (int c = 0; c < 16; ++c) in.kpts[c] = kpts[16 * p + c];
        for (int c = 0; c < 8; ++c) in.kconf[c] = kpt_scores[8 * p + c];
        out.push_back(in);
    }
    return out;
}

std::vector<Instance> decode_dcc_cpu(const DecodeConfig& cfg, int N, const float* scores, const float* bboxes, const float* kpt_scores,
                                     const float* pose, const float* anchor, DccCpu& dcc, int& n_raw, double* ms_dcc) {
    const std::vector<int> rows = select_rows(cfg, N, scores, bboxes, n_raw);
    const int n = static_cast<int>(rows.size()), P = dcc.pose_dim(), K = dcc.n_kpt();
    if (K != 8) throw std::invalid_argument("rtmo_dcc_cpu: the DCC has " + std::to_string(K) + " keypoints, the decode 8");
    std::vector<float> pv(static_cast<size_t>(n) * P), bx(4 * static_cast<size_t>(n)), kp(16 * static_cast<size_t>(n));
    std::vector<int> an(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        const int p = rows[static_cast<size_t>(i)];
        std::copy(pose + static_cast<size_t>(p) * P, pose + static_cast<size_t>(p + 1) * P, pv.begin() + static_cast<size_t>(i) * P);
        std::copy(bboxes + 4 * static_cast<size_t>(p), bboxes + 4 * static_cast<size_t>(p) + 4, bx.begin() + 4 * static_cast<size_t>(i));
        // anchor_idx is float32 in the engine (exact below 2^24): the nearest integer
        an[static_cast<size_t>(i)] = anchor ? static_cast<int>(std::lround(anchor[p])) : p;
    }
    const auto t0 = std::chrono::steady_clock::now();
    dcc.run(n, pv.data(), bx.data(), an.data(), kp.data());
    if (ms_dcc) *ms_dcc = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::vector<Instance> out;
    out.reserve(rows.size());
    for (int i = 0; i < n; ++i) {
        const int p = rows[static_cast<size_t>(i)];
        Instance in;
        in.score = scores[p];
        for (int c = 0; c < 4; ++c) in.box[c] = bboxes[4 * p + c];
        for (int c = 0; c < 16; ++c) in.kpts[c] = kp[16 * static_cast<size_t>(i) + c];
        for (int c = 0; c < 8; ++c) in.kconf[c] = kpt_scores[8 * p + c];
        out.push_back(in);
    }
    return out;
}

}  // namespace gnet
