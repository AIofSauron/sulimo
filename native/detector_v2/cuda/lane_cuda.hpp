// The classical lane's dense stage on the GPU (v3_fast() only): the chamfer refinement's maps --
// gate_prior.mask_edge_distance_transform(mask) and its GaussianBlur copies (native/detector/chamfer.cpp
// refine_detection_pose: edge_dt_fast and LazyBlur) -- the transform for the whole frame, the blurs over the seed
// pose's rectangle, in at most two queued sequences and ONE wait a refining frame.
//
// Why these: on frodo_0200 the classical lane (FrameV1pV2::classical_part, its own thread) spends ~1.3-2.4 ms
// laptop a chamfer frame in the edge distance transform and ~0.2-1 ms in the blurs (v3_gsc_bench --prof 1,
// cl_chamfer.dt / cl_chamfer.blur), the largest dense work left on that thread. The LM itself (~30 residual
// evaluations of 192 points a frame, ~10 us each) stays on the CPU, reading these maps: one chamfer
// refinement a frame (cl_n.chamfer <= 1) leaves nothing to batch, and an LM on the GPU would be ~60 dependent
// steps of one block plus a second wait.
//
//   * the distance transform is INTEGER-EXACT. OpenCV's 3x3 L2 distanceTransform is the 2-pass chamfer with
//     integer weights a = round(0.955 * 2^16) (an axis step) and b = round(1.3693 * 2^16) (a diagonal step): each
//     pixel's value is the least cost of a lattice path from an edge pixel (b < 2a, so a least path is monotone:
//     at most one axis direction and one diagonal direction, and it stays inside the box of its two ends, hence
//     inside the image). Such a path is a run of axis steps followed by a run of diagonal steps (in any order), so
//     the same minimum is the min-plus composition of four 1-D linear transforms -- along the columns and the rows
//     (weight a) and the two diagonals (weight b) -- each one independent per line: a GPU pass per direction. The
//     int32 path costs are the CPU's (edge_dt_fast) and the float conversion is the same IEEE operation, so the
//     transform is bit for bit the CPU's (test_v3_lane checks it on synthetic masks; the bench rows on real logs).
//   * the blurs are cv::GaussianBlur's (the same cv::getGaussianKernel taps, BORDER_REFLECT_101, row then column,
//     the column pass symmetric) in FP32 with each tap a fused multiply-add in OpenCV's order (its SIMD row and
//     column filters on AVX2 and on aarch64 NEON). Not guaranteed bit-exact (OpenCV's dispatch may change), and
//     it does not need to be: v3_fast() is the non-exact switch.
//
// Same contract as mask_cuda.hpp: optional, nothing throws, false means "not done -- the CPU computes it", any
// CUDA failure retires the module for the process (lane_status() says why). Its own context state, mutex and
// highest-priority non-blocking stream (it runs on the classical lane's thread, beside mask_cuda's calls on the
// v2 thread, so it shares none of mask_cuda's thread_local binding or lock); mapped (zero-copy) memory on an
// integrated GPU (the Orin), pinned staging and device planes on a discrete one. Compiles without CUDA headers.
#pragma once
#include <memory>
#include <vector>

#include <opencv2/core.hpp>

namespace gv2 {
namespace gpu {

bool lane_available();          // built with CUDA and a device came up (initialises on the first call)
const char* lane_status();
// the GPU time (cudaEvent, ms) of the lane's kernels so far, the waits, and the wall ms spent waiting (as kernel_time)
void lane_kernel_time(double* ms, unsigned long long* calls, double* wait_ms);
// tests: -1 by the device (default), 1 / 0 force the zero-copy (mapped) planes on / off
void lane_set_zero_copy(int mode);
// diagnostics (test_v3_lane's timing table): with profiling on, every launch also times each kernel (cudaEvents
// between them) and lane_stage_ms accumulates them in order -- the edge pixels, the columns, the rows, the two
// diagonals (the last one writing the floats), then each blur's row and column pass -- kLaneStages entries
constexpr int kLaneStages = 13;
void lane_set_profile(bool on);
// diagnostics (v3_gsc_bench --gsc-green-sms): called once on each thread before its first CUDA call here, so a bench can
// put the classical lane's thread in its green context too (the GPU time then is that of the context's SMs). nullptr: none.
void lane_set_thread_init(void (*fn)());
// diagnostics (as mask_cuda.hpp set_kernel_repeat): each kernel launched n times back to back (they are idempotent),
// the kernel times divided by n: the GPU's own time with the queue full, free of the host's launch gaps. 1: in flight.
void lane_set_kernel_repeat(int n);
void lane_stage_ms(double out[kLaneStages], unsigned long long* launches);

// One owner's maps (one per FrameV1pV2: the warm fallback's second driver has its own). Not thread-safe by itself:
// one thread (the classical lane) at a time.
class ChamferMaps {
public:
    ChamferMaps();
    ~ChamferMaps();
    ChamferMaps(const ChamferMaps&) = delete;
    ChamferMaps& operator=(const ChamferMaps&) = delete;
    // Starts the edge distance transform of `mask` (CV_8UC1; nonzero = red), whole, and GaussianBlur(dt, (ks[i], ks[i]),
    // sigmas[i]) for every sigmas[i] > 0 inside `roi` (clipped to the image; the blur's values there are the whole
    // frame's), and returns without waiting. The mask's pixels are copied before it returns. false: not started (no
    // device, a CUDA error, an input it does not take).
    bool launch(const cv::Mat& mask, const cv::Rect& roi, const std::vector<double>& sigmas, const std::vector<int>& ks);
    // launch() in its two halves, so the transform can start before the blurs' rectangle is known (the classical
    // lane queues it right after the frame's detect, beside the CPU's observe up to the refinement):
    // launch_transform(mask) queues the transform alone (no wait; it first waits for any earlier launch's work, which
    // in the steady state ended long ago), launch_blurs(roi, ...) the blurs on the transform last queued (false: none
    // queued, or that transform already has its blurs -- the pending launch is then dropped).
    bool launch_transform(const cv::Mat& mask);
    bool launch_blurs(const cv::Rect& roi, const std::vector<double>& sigmas, const std::vector<int>& ks);
    // More blurs of the transform last fetched (2026-11-18): GaussianBlur(dt, ...) inside `roi` (clipped), for a second refinement
    // of the same frame whose samples leave the first one's rectangle, then fetch() as after launch(). `mask` must be that
    // transform's (its data pointer). The blur planes are the same: `roi` should hold the rectangle fetched before (its values
    // are recomputed, the same up to the CPU's re-blurs there), and fetch's blur_valid is `roi`. false: no such transform (a
    // transform was launched since, or none fetched), a launch pending, or an error.
    bool launch_reblur(const cv::Mat& mask, const cv::Rect& roi, const std::vector<double>& sigmas, const std::vector<int>& ks);
    // launch_transform's mask (its data pointer) while not yet followed by launch_blurs, else nullptr
    const void* transform_pending() const;
    // The pending launch's mask (its data pointer, nullptr: none): the caller's test that a launch is for its mask.
    const void* pending() const;
    // Waits for the pending launch (one blocking wait) and returns its maps: CV_32F Mats of the image's size over
    // this object's host-visible buffers, valid until the next launch or launch_transform (blur[i] empty for sigmas[i] <= 0), the blurs
    // valid inside *blur_valid only (the clipped roi). false: nothing pending, or it failed (the CPU computes them).
    bool fetch(cv::Mat& dt, std::vector<cv::Mat>& blur, cv::Rect* blur_valid = nullptr);

    struct Impl;   // lane_cuda.cu (public only so that its file-local helpers can name it)

private:
    std::unique_ptr<Impl> p_;
};

}  // namespace gpu
}  // namespace gv2
