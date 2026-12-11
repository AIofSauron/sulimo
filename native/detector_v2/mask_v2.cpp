// The v2 path's strong mask and red-dominance image.
//
//   RedMask            -> gate_detector._red_gate_mask, by REUSING the classical port
//                         (native/detector/detect.cpp, gn::Core::red_gate_mask_into).
//                         NOTHING of that mask is re-derived here: the two paths must not
//                         drift, so this file is only the adapter that turns a MaskConfig
//                         into the gn::Config those functions read.
//   red_dominance_f32  -> gate_corners_v2.py:1034 (== gate_verdict_v2.py:239), R - max(G, B)
//                         as float32. It lives here because the corner, verdict and filter
//                         modules all want it.
//
// Conventions as native/detector/*: g++ only, C++17, OpenCV 4.5-4.8, no Python, single
// threaded, deterministic. A "py:" comment quotes the line being reproduced.
#include <opencv2/core.hpp>

#include <atomic>
#include <string>
#include <thread>

#include "../detector/gate_core.hpp"
#include "cuda/lane_cuda.hpp"
#include "cuda/mask_cuda.hpp"
#include "gate_v2_core.hpp"
#include "threads_v2.hpp"

namespace gv2 {

namespace {

// The gn::Config fields gn::Core::red_gate_mask_into actually reads (detect.cpp:134-266):
// bright_ranges, c2seg, c2hyst, c2bloom, red_dom_margin, red_dom_min_r, chroma_min,
// blown_min and k5 -- and, through hysteresis(), nothing further. Everything else keeps its
// gn::Config default, which that code never looks at.
gn::Config config_from(const MaskConfig& c) {
    gn::Config g;
    g.red_dom_margin = c.red_dom_margin;      // py _RED_DOM_MARGIN
    g.red_dom_min_r = c.red_dom_min_r;        // py _RED_DOM_MIN_R
    g.bright_ranges.reserve(c.bright_ranges.size());
    for (size_t i = 0; i < c.bright_ranges.size(); i++) {   // py _BRIGHT_RED_RANGES
        gn::HsvRange r;
        for (int k = 0; k < 3; k++) {
            r.lo[k] = c.bright_ranges[i].lo[k];
            r.hi[k] = c.bright_ranges[i].hi[k];
        }
        g.bright_ranges.push_back(r);
    }
    g.c2seg = c.c2seg;                        // py DET_C2SEG
    g.c2hyst = c.c2hyst;                      // py DET_C2HYST
    g.c2bloom = c.c2bloom;                    // py DET_C2BLOOM
    g.chroma_min = c.chroma_min;              // py _RED_CHROMA_MIN
    g.blown_min = c.blown_min;                // py _BLOWN_MIN
    g.k5 = c.k5;                              // py _K5 (shared header; cv::Mat is refcounted)
    return g;
}

// gpu::MaskParams from the same MaskConfig; `ok` false when the GPU port cannot take this
// configuration (more than 8 HSV ranges, a k5 that is not 5x5), in which case the CPU runs.
gpu::MaskParams gpu_params_from(const MaskConfig& c, bool& ok) {
    gpu::MaskParams p;
    p.red_dom_margin = c.red_dom_margin;
    p.red_dom_min_r = c.red_dom_min_r;
    p.c2seg = c.c2seg;
    p.c2hyst = c.c2hyst;
    p.c2bloom = c.c2bloom;
    p.chroma_min = c.chroma_min;
    p.blown_min = c.blown_min;
    ok = c.bright_ranges.size() <= 8 && c.k5.rows == 5 && c.k5.cols == 5 && c.k5.type() == CV_8U;
    p.n_ranges = ok ? static_cast<int>(c.bright_ranges.size()) : 0;
    for (int k = 0; k < p.n_ranges; k++)
        for (int i = 0; i < 3; i++) {
            p.lo[k][i] = c.bright_ranges[static_cast<size_t>(k)].lo[i];
            p.hi[k][i] = c.bright_ranges[static_cast<size_t>(k)].hi[i];
        }
    if (ok)
        for (int r = 0; r < 5; r++)
            for (int q = 0; q < 5; q++) p.k5[5 * r + q] = c.k5.at<unsigned char>(r, q);
    return p;
}

std::atomic<bool> g_dense_gpu{true};
std::atomic<bool> g_v3_fast{false};
std::atomic<bool> g_v3_gpu_comps{true};
std::atomic<bool> g_v3_gpu_mask_hyst{true};
std::atomic<bool> g_v3_gpu_refine{true};

}  // namespace

void set_dense_gpu(bool on) { g_dense_gpu.store(on, std::memory_order_relaxed); }
bool dense_gpu() { return g_dense_gpu.load(std::memory_order_relaxed) && gpu::available(); }
const char* dense_gpu_status() { return gpu::status(); }
void set_v3_fast(bool on) { g_v3_fast.store(on, std::memory_order_relaxed); }
bool v3_fast() { return g_v3_fast.load(std::memory_order_relaxed); }
void set_v3_gpu_comps(bool on) { g_v3_gpu_comps.store(on, std::memory_order_relaxed); }
bool v3_gpu_comps() { return v3_fast() && g_v3_gpu_comps.load(std::memory_order_relaxed) && dense_gpu(); }
void set_v3_gpu_refine(bool on) { g_v3_gpu_refine.store(on, std::memory_order_relaxed); }
bool v3_gpu_refine() { return v3_fast() && g_v3_gpu_refine.load(std::memory_order_relaxed) && dense_gpu(); }
void set_v3_gpu_mask_hyst(bool on) { g_v3_gpu_mask_hyst.store(on, std::memory_order_relaxed); }
bool v3_gpu_mask_hyst() { return v3_fast() && g_v3_gpu_mask_hyst.load(std::memory_order_relaxed) && dense_gpu(); }
std::string v3_cuda_status() {
    if (!g_dense_gpu.load(std::memory_order_relaxed)) return std::string("v3_cuda off (CPU); ") + gpu::status();
    if (!gpu::available()) return std::string("v3_cuda on but unavailable, CPU: ") + gpu::status();
    return std::string("v3_cuda on: strong mask, hysteresis, chroma and dominance passes on ") + gpu::status();
}

std::string v3_cuda_startup_error(bool v3_cuda, bool built, bool available, const std::string& status) {
    if (!v3_cuda) return "";
    if (!built)
        return "v3_cuda:=true but this build has no V3 GPU stages (aigp_core configured with -DAIGP_CORE_CUDA=OFF: the CPU stub). "
               "Rebuild with CUDA (the default; nvcc in /usr/local/cuda/bin or on PATH), or launch with v3_cuda:=false. (" + status + ")";
    if (!available)
        return "v3_cuda:=true but no CUDA device came up for V3's GPU stages: " + status +
               ". Fix the device / driver, or launch with v3_cuda:=false.";
    return "";
}

namespace {
std::string v3_gpu_status_line() {
    std::string s = gpu::status();
    if (gpu::built()) s += std::string("; ") + gpu::lane_status();
    return s;
}
std::string json_str(const std::string& s) {
    std::string o = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\') o += '\\';
        if (static_cast<unsigned char>(c) >= 0x20) o += c;
    }
    return o + "\"";
}
}  // namespace

std::string v3_cuda_startup_error(bool v3_cuda) {
    if (!v3_cuda) return "";
    const bool b = gpu::built();
    const bool a = b && gpu::available() && gpu::lane_available();
    return v3_cuda_startup_error(v3_cuda, b, a, v3_gpu_status_line());
}

std::string v3_gpu_info_json(bool v3_cuda) {
    const bool b = gpu::built();
    const bool a = b && gpu::available() && gpu::lane_available();
    const std::string err = v3_cuda_startup_error(v3_cuda, b, a, v3_gpu_status_line());
    return std::string("{\"v3_gpu_built\": ") + (b ? "true" : "false") + ", \"cuda_device\": " + (a ? "true" : "false") +
           ", \"v3_cuda\": " + (v3_cuda ? "true" : "false") + ", \"v3_cuda_active\": " + (v3_cuda && err.empty() ? "true" : "false") +
           ", \"status\": " + json_str(v3_gpu_status_line()) + ", \"error\": " + json_str(err) +
           ", \"v3_threads_auto\": " + std::to_string(WorkPool::auto_threads()) +
           ", \"hardware_concurrency\": " + std::to_string(static_cast<int>(std::thread::hardware_concurrency())) + "}";
}

struct RedMask::Impl {
    gn::Core core;
    gpu::MaskParams gp;
    bool gp_ok = false;
    Impl(const gn::Config& c, const MaskConfig& mc) : core(c) { gp = gpu_params_from(mc, gp_ok); }
};

RedMask::RedMask(const MaskConfig& c) : impl_(new Impl(config_from(c), c)) {}

RedMask::~RedMask() = default;

void RedMask::compute(const cv::Mat& img_bgr, cv::Mat& out) const {
    ProfTimer t(PV_MASK);
    const ProfWall tw(PV_W_MASK);
    pc_add(PC_MASKPX, static_cast<double>(img_bgr.total()));
    // The GPU stage when built, present and allowed: the pixel pass and the two closes on
    // the device (integer-exact), then the CPU's own chroma hysteresis on its outputs --
    // gn::Core::red_gate_mask_into is exactly stage + hysteresis (detect.cpp). Any refusal
    // (no device, an error, an unsupported config) falls through to the CPU, same result.
    if (impl_->gp_ok && dense_gpu()) {
        // v3_gpu_mask_hyst(): the hysteresis too, in the same launch (red_gate_mask_hyst); its refusal (another configuration, a
        // pass that did not fit) falls through to the stage + the CPU's hysteresis below
        if (v3_gpu_mask_hyst() && impl_->core.mask_hysteresis_on() && gpu::red_gate_mask_hyst(img_bgr, impl_->gp, out)) return;
        cv::Mat permc;
        if (gpu::red_gate_mask_stage(img_bgr, impl_->gp, out, permc)) {
            ProfTimer th(PV_MASK_HYST);
            if (!permc.empty()) impl_->core.hysteresis(out, permc);
            return;
        }
    }
    // gn::Core::red_gate_mask_into, its two halves timed apart (the same calls)
    cv::Mat permc;
    impl_->core.red_gate_mask_stage(img_bgr, out, permc);
    ProfTimer th(PV_MASK_HYST);
    if (!permc.empty()) impl_->core.hysteresis(out, permc);
}

cv::Mat RedMask::compute(const cv::Mat& img_bgr) const {
    cv::Mat out;
    compute(img_bgr, out);
    return out;
}

// py gate_corners_v2:1034
//   return cv2.subtract(img_bgr[:, :, 2], cv2.max(img_bgr[:, :, 0], img_bgr[:, :, 1]),
//                       dtype=cv2.CV_32F)
// gate_verdict_v2:239 is the same function written the other way round (split, then
// subtract two float32 planes); both are float32(R) - float32(max(G, B)), unsaturated,
// so the one port serves both.
//
// ONE pass, into a caller-owned destination, instead of split + max + subtract(CV_32F) --
// four full-frame passes and three temporaries (ch[0..2], mx). The value is unchanged BIT
// FOR BIT: B, G, R are uint8, max(B, G) is one of them, R - max(B, G) is an integer in
// [-255, 255], and every such integer is exactly representable in float32 (24 mantissa
// bits), so the fused `float(int(R) - int(mx))` and the old CV_32F subtract (which converts
// each uint8 operand to float32 and subtracts, unsaturated) produce the identical float32,
// with no rounding anywhere. Channel order is BGR: byte 0 is B, 1 is G, 2 is R (py
// img_bgr[:, :, 2] is R).
void red_dominance_f32(const cv::Mat& img_bgr, cv::Mat& out, WorkPool* pool) {
    CV_Assert(img_bgr.type() == CV_8UC3);
    pc_add(PC_DOMPX, static_cast<double>(img_bgr.total()));
    out.create(img_bgr.rows, img_bgr.cols, CV_32F);   // no-op when the buffer already fits
    const int rows = img_bgr.rows, cols = img_bgr.cols;
    auto band = [&](int y0, int y1) {
        for (int y = y0; y < y1; y++) {
            const unsigned char* src = img_bgr.ptr<unsigned char>(y);
            float* dst = out.ptr<float>(y);
            for (int x = 0; x < cols; x++) {
                const unsigned char b = src[3 * x], g = src[3 * x + 1], r = src[3 * x + 2];
                const unsigned char mx = b > g ? b : g;
                dst[x] = static_cast<float>(static_cast<int>(r) - static_cast<int>(mx));
            }
        }
    };
    // Row bands on the pool (threads_v2.hpp): every pixel depends on its own three bytes
    // only, so the bands' union is the serial result byte for byte.
    if (pool && pool->threads() > 1) pool->rows(rows, 64, band);
    else band(0, rows);
}

void red_dominance_f32(const cv::Mat& img_bgr, cv::Mat& out) {
    red_dominance_f32(img_bgr, out, nullptr);
}

cv::Mat red_dominance_f32(const cv::Mat& img_bgr) {
    cv::Mat out;
    red_dominance_f32(img_bgr, out);
    return out;
}

}  // namespace gv2
