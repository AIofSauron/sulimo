// dcc_cpu.hpp -- gnet::DccCpu: the RTMO head's dynamic coordinate classifier (mmpose DCC, its switch_to_deploy form) in FP32 on the
// CPU, for the NMS survivors only ("stage D", docs/architecture/light-mainnet-design.md). The engine of a stage-D graph
// (tools/learned/export/export_head_size.py --dcc-cpu) ends at the head's convs: per anchor the score, the decoded box, the keypoint
// visibilities and the 192-d pose vector; net_decode.cpp's rtmo_dcc_cpu decoder keeps the instances exactly as rtmo_head does
// (score cut, stable sort, greedy NMS on the boxes, the cap), then this turns each survivor's pose vector into its 8 corners.
//
// Adapted from MMPose's rtmo_head.py (Apache-2.0, OpenMMLab; THIRD_PARTY_NOTICES.md). RTMO: arXiv:2312.07526.
//
// Per instance, the deploy-switched DCC.forward_test of mmpose's rtmo_head.py, same weights:
//   kpt     pose_to_kpts (Linear P -> K*C with the BN folded in), reshaped K x C (K 8 keypoints, C 128)
//   GAU     x / max(|x| * ln_scale, eps) * g; uv = act(x Wuv^T); u, v, base = split(e, e, s); q = base * gamma_q + beta_q,
//           k = base * gamma_k + beta_k (beta with the keypoint position encoding folded in); kernel = relu(q k^T / sqrt s)^2;
//           out = (u * kernel v) Wo^T; x' = res_scale * x + out
//   bins    the box's centre c and scale (w, h) * padding; bin j at bx_j * scale + (c - prior) (the prior: the anchor's grid point)
//   encode  spe_j = [cos(bin_j / dim_t), sin(bin_j / dim_t)]; enc_j = fc(spe_j) (x_fc / y_fc)
//   heat    x'_k . enc_j, clamp +-5e4, softmax over j (+ eps 1e-8 in the denominator), coordinate = sum_j p_j bin_j + prior
//
// Two rewrites, exact in real arithmetic (only the FP32 rounding differs from torch's):
//   x'_k . (W spe_j + b) = (x'_k W) . spe_j + x'_k . b     the bin encodings' 448 x 128 x 128 Linear becomes 2 x 8 x 128 x 128
//   cos / sin of bin_j / dim_t in double from an angle-addition recurrence over j (a sincos a channel for the start and one for the
//   step, 2 x 64 a bin axis instead of 448 x 64) plus a short Taylor rotation by bin_j's tiny offset from the straight line (the
//   graph's float32 linspace bins are not exactly linear)
//
// The weights file (X.dcc, written at export: tools/learned/export/dcc_cpu.py write_dcc): little-endian,
//   "AIGPDCC1"  uint32 version (1)  uint32 n_records, then per record: uint32 kind (0 float32 tensor, 1 utf-8 string), uint32 name
//   length, name; a tensor: uint32 ndim, uint32 dims[ndim], float32 data; a string: uint32 length, bytes.
// Tensors: p2k_w (K*C, P) p2k_b, ln_g ln_scale ln_eps, uv_w (2e+s, C) [uv_b], gamma_q gamma_k (s), beta_q beta_k (K, s), o_w (C, e)
// [o_b], [res_scale (C)], x_fc_w x_fc_b y_fc_w y_fc_b (C, Cs), dim_t (Cs/2), x_bins (Jx) y_bins (Jy), priors (N, 2), sqrt_s,
// softmax_eps, bbox_padding, hm_clamp. Strings: act (SiLU | ReLU), onnx_sha256 (the graph it goes with), source.
#pragma once

#include <condition_variable>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace gnet {

class DccCpu {
public:
    explicit DccCpu(const std::string& path);
    ~DccCpu();
    DccCpu(const DccCpu&) = delete;
    DccCpu& operator=(const DccCpu&) = delete;

    int pose_dim() const { return P_; }
    int n_kpt() const { return K_; }
    int n_priors() const { return N_; }
    std::string meta(const std::string& key) const;     // a string record ("" when absent)
    const std::string& path() const { return path_; }

    // n instances: pose (n x P), box xyxy canvas px (n x 4), anchor (n, the prior index) -> kpts (n x K x 2) canvas px. Not
    // reentrant (one caller at a time: the frame's thread)
    void run(int n, const float* pose, const float* box, const int* anchor, float* kpts);
    // threads 1 (default): every instance on the calling thread, in batches (the shared-weight products over all of them at once).
    // t > 1: t - 1 helper threads started here (a fixed pool, never per frame); the instances split into t contiguous chunks
    // (6 on 3 threads: 2 each, 6 on 6: 1 each), the caller taking chunks as the helpers do. The result is the same either way,
    // bit for bit (every instance's arithmetic is the same whatever its batch)
    void set_threads(int t);
    int threads() const { return 1 + static_cast<int>(helpers_.size()); }

private:
    static constexpr int kBatch = 8;           // instances a batch() call takes (the scratch is sized for it)
    struct Scratch;
    void batch(int n, const float* pose, const float* box, const int* anchor, float* kpts, Scratch& s) const;
    void chunk(int t, Scratch& s);
    void helper(int slot);

    std::string path_;
    std::map<std::string, std::string> meta_;
    int P_ = 0, K_ = 0, C_ = 0, E_ = 0, S_ = 0, CS_ = 0, JX_ = 0, JY_ = 0, N_ = 0;
    bool silu_ = true, res_ = false;
    float ln_g_ = 1, ln_scale_ = 1, ln_eps_ = 1e-5f, sqrt_s_ = 1, sm_eps_ = 1e-8f, pad_ = 1.25f, clamp_ = 5e4f;
    // transposed (in x out) so every product's inner loop runs over contiguous outputs
    std::vector<float> p2kT_, p2k_b_, uvT_, uv_b_, oT_, o_b_, res_scale_, gq_, gk_, bq_, bk_, xw_, xb_, yw_, yb_, dim_t_, xbins_, ybins_,
        priors_;
    std::vector<double> inv_dim_t_;
    std::vector<float> inv_dim_t_f_;
    std::vector<std::unique_ptr<Scratch>> scratch_;

    // the fixed pool
    std::vector<std::thread> helpers_;
    std::mutex mu_;
    std::condition_variable go_, done_;
    unsigned long gen_ = 0;
    int busy_ = 0, n_ = 0, per_ = 0, tasks_ = 0, next_ = 0;
    bool stop_ = false;
    const float *pose_ = nullptr, *box_ = nullptr;
    const int* anchor_ = nullptr;
    float* out_ = nullptr;
};

}  // namespace gnet
