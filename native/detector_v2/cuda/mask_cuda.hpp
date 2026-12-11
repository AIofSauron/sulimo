// The v2 detector's dense (per-frame-floor) stage on the GPU -- SPEED.md "the per-frame
// floor": the strong red mask (gn::Core::red_gate_mask_stage, native/detector/detect.cpp:139)
// and the hysteresis head (hyst_weak3_fused, native/detector_v2/segment_v2.cpp:986, plus its
// 5x5 close), and red_dominance_f32 (native/detector_v2/mask_v2.cpp:87).
//
// Everything here is OPTIONAL and INTEGER-EXACT. The CPU path stays the default and the
// fallback: every entry point returns false and touches none of its outputs when the build
// has no CUDA, no device came up, or the input is not the type it expects, and the caller
// then runs the CPU stage. Nothing throws, and nothing prints in the hot path.
// native/detector_v2/cuda/selftest_mask_cuda.cpp proves pixel identity against the CPU on
// real frames and on random noise.
//
// This header compiles WITHOUT any CUDA header (only <opencv2/core.hpp>), so the ordinary
// g++ translation units of native/detector_v2 can include it whether the module was built
// with GATE_V2_CUDA=1 (mask_cuda.cu) or without it (mask_cuda_stub.cpp).
//
// ASSUMPTION, checked at run time: the GPU port of the "bright HSV" test uses OpenCV's
// integer BGR->HSV arithmetic directly (detect.cpp's hsv8/bright8 with the same sdiv /
// hdiv180 tables), exactly as the CPU fast path does. The CPU only takes that path when
// gn::hsv_formula_active() (detect.cpp:81 hsv8_matches_opencv) says the formula reproduces
// cv::cvtColor on this OpenCV build; it does on 4.5.4 and 4.8.0. red_gate_mask_stage()
// below asks the same question and returns false if the answer is no, so the CPU's
// cv::cvtColor fallback is never silently diverged from.
//
// TOOLKITS. The kernels and the host code are plain CUDA-runtime C++ (no API newer than
// CUDA 11): __constant__, <<<>>>, cudaMalloc / cudaHostAlloc(Mapped) / cudaMemcpy2DAsync /
// cudaMemcpyToSymbolAsync / cudaStreamSynchronize, and nothing else. Built and self-tested
// (selftest_mask_cuda, every stage identical on every frame) with CUDA 13.0 on an RTX 4090
// Laptop GPU, sm_89, under WSL Ubuntu-22.04. The deployment target -- Jetson Orin NX,
// JetPack 6.2 = CUDA 12.6, sm_87, integrated memory -- is what native/build.sh's default
// gencode list compiles for, but NOTHING here has been compiled or run on the board yet:
// build it there with GATE_V2_CUDA=1 and run the self-test before believing any of it.
// status() reports the runtime and driver CUDA versions so the board's report carries them.
//
// Conventions as native/detector_v2/*: C++17, no Python, deterministic, a "py:" or a
// file:line comment quotes the law being reproduced.
#pragma once
#include <opencv2/core.hpp>

namespace gv2 {
namespace gpu {

// The gn::Config fields red_gate_mask_stage reads (detect.cpp:139-270), flattened so that
// the GPU side needs neither gn::Config nor a std::vector. The caller builds one of these.
struct MaskParams {
    int red_dom_margin = 30;          // gn::Config::red_dom_margin (py _RED_DOM_MARGIN)
    int red_dom_min_r = 45;           // gn::Config::red_dom_min_r  (py _RED_DOM_MIN_R)
    bool c2seg = true;                // py DET_C2SEG
    bool c2hyst = true;               // py DET_C2HYST
    bool c2bloom = false;             // py DET_C2BLOOM
    double chroma_min = 0.35;         // py _RED_CHROMA_MIN
    int blown_min = 200;              // py _BLOWN_MIN
    int n_ranges = 0;                 // gn::Config::bright_ranges.size(), <= 8
    int lo[8][3];                     // ..[k] = bright_ranges[k].lo (h, s, v), inclusive
    int hi[8][3];                     // ..[k] = bright_ranges[k].hi
    unsigned char k5[25];             // gn::Config::k5, row-major 5x5, nonzero = on
};

// true iff this object was built with GATE_V2_CUDA and a device initialised without error.
// Cached after the first call; never throws. Once any CUDA call has failed anywhere in this
// module the answer is false for the rest of the process and status() says why.
bool available();
// One line for a report: "cuda: NVIDIA GeForce RTX 4090 Laptop GPU (sm_89), runtime 13.0
// driver 13.0", or "cuda: not built" / "cuda: no device (<cudaGetErrorString>)".
const char* status();
// true iff this object is the CUDA build (mask_cuda.cu), false for mask_cuda_stub.cpp (-DAIGP_CORE_CUDA=OFF / native/build.sh
// --cuda 0). Touches no device. vision_node refuses to start with v3_cuda:=true on a stub build (v3_cuda_startup_error).
bool built();

// gn::Core::red_gate_mask_stage(img, seed_closed, perm_closed) (detect.cpp:139) on the GPU:
// the fused pixel pass (seed / perm) followed by close(., k5). `perm_closed` is
// close(perm, k5) when (c2seg && c2hyst) || c2bloom -- gn::Core::mask_hysteresis_on(),
// detect.cpp:272 -- and released otherwise, exactly as the CPU does.
// The chroma hysteresis itself (gn::Core::hysteresis, the flood fill) stays on the CPU and
// runs unchanged on these outputs.
// Returns false, having touched nothing, when unavailable, when img is not CV_8UC3, when
// k5 is not a usable 5x5, or when the HSV formula assumption above does not hold.
bool red_gate_mask_stage(const cv::Mat& img_bgr, const MaskParams& p, cv::Mat& seed_closed,
                         cv::Mat& perm_closed);

// gn::Core::red_gate_mask_into(img, mask) (detect.cpp) WHOLE on the GPU: red_gate_mask_stage's pixel pass and closes, then the
// chroma hysteresis (gn::Core::hysteresis, the envelope flood) on the device -- the same set, so the same bytes -- in one launch
// with one wait; on the bound frame the red dominance is made in the same launch (red_dominance_f32 then returns it). Only the
// live configuration: the hysteresis on, k5 the all-ones 5x5 with the fused kernels. Same false-means-fall-back contract
// (red_gate_mask_stage + gn::Core::hysteresis then), also when the pass did not fit (the envelopes past its label arena).
bool red_gate_mask_hyst(const cv::Mat& img_bgr, const MaskParams& p, cv::Mat& mask);
// red_gate_mask_hyst calls that returned true so far (tests, the bench)
unsigned long long mask_hyst_done();

// segment_v2.cpp:986 hyst_weak3_fused(strong, img_bgr, dom_margin, min_r, num, weak3)
// followed by segment_v2.cpp's cv::morphologyEx(weak3, weakc, MORPH_CLOSE, ones(5,5)).
// `strong` must be CV_8UC1 0/255 of img_bgr's size (segment_v2.cpp:975 hyst_fusable).
// Same false-means-fall-back-to-the-CPU contract.
bool hyst_weakc(const cv::Mat& strong, const cv::Mat& img_bgr, int dom_margin, int min_r,
                int num, cv::Mat& weakc);

// mask_v2.cpp:87 red_dominance_f32: CV_32F float(int(R) - int(max(B, G))) per pixel.
// Same false-means-fall-back-to-the-CPU contract.
bool red_dominance_f32(const cv::Mat& img_bgr, cv::Mat& out);

// One frame's worth of the three above in ONE launch sequence (one upload of the image, one
// stream synchronise): every non-null output is filled, every null one is skipped. This is
// the entry point a caller that holds the image should use; the three single-purpose
// functions above are thin wrappers on it.
// `perm_closed`, when non-null, is released rather than filled if the hysteresis is off.
bool dense_stage(const cv::Mat& img_bgr, const MaskParams& p, cv::Mat* seed_closed,
                 cv::Mat* perm_closed, cv::Mat* dom_f32);

// ---- V3 (DET_V3_SEG_CHROMA) and the one-upload frame binding (v3_cuda, frame_driver.cpp) ----

// DET_V3_SEG_CHROMA's pixel test (segment_v2.cpp ChromaLaw) and the flown weak test it is the
// complement of (v3_chroma_new), flattened: the floats are the CPU's own (built by ChromaLaw's
// constructor), and the device evaluates the law with the same IEEE single operations in the same
// order, each rounded on its own (__fmul_rn / __fadd_rn: no fused multiply-add), so the verdict
// is the CPU's bit for bit. `lut` is tone_lut_v3()'s 256 floats.
struct ChromaParams {
    int dom_margin = 0, min_r = 0, num = 0;   // SegmentConfig hyst_dom_margin, hyst_min_r, the int num
    float rmin = 0, tanh_hue = 0, k2 = 0, a = 0, b2 = 0, s3 = 0;
    const float* lut = nullptr;
};

// segment_v2.cpp v3_chroma_new(img_bgr, strong, cfg, pool, step) for step 1 or 2: 255 where the
// pixel passes the chroma law and is NEW (not strong, not the flown weak test), else 0; a
// ((rows + step - 1) / step) x ((cols + step - 1) / step) CV_8UC1. Same false-means-the-CPU contract.
bool chroma_new(const cv::Mat& img_bgr, const cv::Mat& strong, const ChromaParams& p, int step,
                cv::Mat& out);

// hyst_weakc with a plane OR-ed into the weak mask before the close: segment_v2.cpp
// hysteresis_mask's DET_V3_SEG_CHROMA branch, cv::bitwise_or(weak3, extra, weak3) then the 5x5
// close. `extra` CV_8UC1 of img_bgr's size. Same contract.
bool hyst_weakc_or(const cv::Mat& strong, const cv::Mat& img_bgr, int dom_margin, int min_r,
                   int num, const cv::Mat& extra, cv::Mat& weakc);

// The frame binding. Every entry point above copies its image to the device; between
// bind_frame(img) and the matching restore_frame, on the calling thread, an entry point given
// THAT image (the same data pointer, size and row step) reuses the copy the first one made,
// so a frame's image crosses to the device once however many GPU stages read it. The caller
// promises the image's pixels do not change while it is bound (FrameDriver::frame: the frame
// is const for the whole call). Nested binds are allowed (DET_V3_WARM_FALLBACK's second driver
// binds its recoloured frame inside the first's): each gets its own identity, and an image the
// device no longer holds is copied again. Outside any bind nothing changes: every call copies.
struct FrameKey {
    const void* data = nullptr;
    int rows = 0, cols = 0;
    size_t step = 0;
    unsigned long long id = 0;
};
FrameKey bind_frame(const cv::Mat& img_bgr);      // binds; returns the binding it replaces
void restore_frame(const FrameKey& prev);         // puts that binding back
// the identity of `img` if it is the frame bound on this thread (the same data pointer, size and row step), else 0. A frame is
// bound for one FrameDriver::frame call and its pixels do not change while it is (bind_frame's promise), and every binding has
// its own id, so a per-frame cache keyed on it (PipelineV2::frame_dom) needs no copy of the picture to know it is the same one.
// 0 on a stub build (nothing is ever bound there).
unsigned long long bound_id(const cv::Mat& img);
unsigned long long image_uploads();               // images copied to the device so far (tests, the bench)
// the GPU time (cudaEvent, ms) of every call's kernels so far, without its copies, and the calls: what the GPU itself
// spends (v3_gsc_bench's per-frame GPU work, to scale to the Orin from a green context of its SM count); `wait_ms`: the wall
// time the calling threads spent waiting for the GPU (copies, kernels and the driver's latency), so far
void kernel_time(double* ms, unsigned long long* calls, double* wait_ms = nullptr);
// Diagnostics (v3_gsc_bench --v3-gpu-repeat): every call launches its kernels n times back to back between the events (they
// are pure functions of their inputs: the outputs are the same), and kernel_time counts the mean, so the GPU work is timed
// with the queue full: what the GPU spends, free of the host's launch and wait latency. 1 (the default) in flight.
void set_kernel_repeat(int n);
// The pixel pass and its 5x5 close as one kernel each (k_mask_fused, k_weak_fused; the default, true), or the separate passes
// they replace (false: the reference the tests compare them with, and v3_gsc_bench --v3-gpu-fused 0). The same masks either way.
void set_fused_kernels(bool on);

// DET_V3_SEG_CHROMA's half-resolution gate (chroma_new at step 2) reads the strong mask the flown hysteresis reads. While
// this thread has asked (prefetch_chroma_half(&p), PipelineV2::segment around the flown segmentation), hyst_weakc on the BOUND
// frame makes that half mask for p in its own launch, and chroma_new(img, strong, p, 2, out) on the same frame and strong mask
// then returns it with no GPU call of its own. nullptr: no request. Same bytes either way.
void prefetch_chroma_half(const ChromaParams* p);
class ChromaPrefetch {                            // RAII form
public:
    explicit ChromaPrefetch(const ChromaParams* p) { prefetch_chroma_half(p); }
    ~ChromaPrefetch() { prefetch_chroma_half(nullptr); }
    ChromaPrefetch(const ChromaPrefetch&) = delete;
    ChromaPrefetch& operator=(const ChromaPrefetch&) = delete;
};

// THE SYNCS. One wait per call that reaches the GPU (kernel_time counts them). A V3 frame makes two: the strong mask
// (red_gate_mask_stage, which on the bound frame also makes the red dominance that red_dominance_f32 then returns with no
// call) and the flown hysteresis (hyst_weakc, with the chroma half gate prefetched); the CPU's strong-mask hysteresis (the flood
// fill, gn::Core::hysteresis) runs between them, so they cannot be one. A frame whose chroma gate passes adds two
// (chroma_new at step 1, hyst_weakc_or).
//
// ZERO-COPY. On an integrated GPU (cudaDevAttrIntegrated: the Jetson) every output is a cv::Mat in cudaHostAllocMapped memory
// (a pool, reused frame to frame) that the kernels write in place, and an input that is such a Mat (a mask this module
// returned) is read in place: no cudaMemcpy at all, and the only copy is the frame itself (and a CPU-made mask), staged once
// into a mapped buffer. A discrete GPU copies to device memory and back (pinned staging). set_zero_copy: -1 by the device
// (the default), 1 / 0 force it on / off (tests: the zero-copy path exercised on a discrete GPU); zero_copy(): in force.
void set_zero_copy(int mode);
bool zero_copy();

// ---- V3's segmentation components on the GPU (v3_gpu_comps, under v3_fast(); 2026-11-17) ----
//
// segment_v2.cpp Segmenter::hysteresis_mask's v3_fast() branch whole -- the weak mask (hyst_weakc / hyst_weakc_or), its 8-connected
// components, the keep / drop and the low-fill closes -- and then the 8-connected components of the mask it makes and (asked) of
// the strong mask, in ONE launch with ONE wait (the wait hyst_weakc had alone). The mask's bytes are the CPU branch's (integer
// set questions, test_v3_gpu_comps); the components come back as records plus, for each component the per-component loop could
// keep, its bbox crop, from which segment_v2.cpp traces exactly the contours cv::findContours(RETR_CCOMP) gives the whole mask.
// The records and crops end in mapped host memory: on the Jetson the kernels write them there and the CPU reads them where they
// are; on a discrete GPU the kernels write device memory and one copy kernel after the timed launch moves only the bytes used
// across the bus. The mask is an Out like every other output here.
struct CompRec {
    int root;      // its first pixel in raster order, y * W + x
    int area;      // pixels
    int x, y, w, h;
    int holes;     // hole contours cv::findContours(RETR_CCOMP) gives it (1 - its Euler number)
    int crop;      // byte offset of its w x h crop (0 / 1, rows of crop_step(w) = w rounded up to 16 bytes) in
                   // MaskComps::crops; -1: too small to need one
};
inline int crop_step(int w) { return (w + 15) & ~15; }
struct MaskComps {
    cv::Mat key;           // the mask they describe (a header: identifies it, and keeps its buffer from being reused)
    cv::Mat rec;           // n x 8 CV_32S: CompRec rows, in no particular order
    cv::Mat crops;         // the crops (CV_8U)
    int n = -1;            // components; -1: none made (or the GPU's lists overflowed: trace on the CPU)
    bool ok() const { return n >= 0; }
    const CompRec* at(int i) const { return reinterpret_cast<const CompRec*>(rec.ptr<int>(i)); }
};
struct HystSegParams {
    int dom_margin = 0, min_r = 0, num = 0;   // hyst_weakc's
    int close_k = 0;                          // SegmentConfig::lowfill_close_px (no close below 3)
    double min_area_px = 0.0, low_fill = 0.0; // SegmentConfig::min_area_px, hyst_low_fill
};
// false: nothing touched (unavailable, a type or size it does not take, close_k > 33, or the weak mask had more components than
// the GPU's list holds, 65536): the caller runs the CPU path. true: `mask` made; `mask_comps` / `strong_comps` filled when asked
// (each !ok() if its own lists overflowed). `mask_empty`: the weak mask had no component -- the CPU then returns `strong` itself,
// and so does the caller. Same chroma prefetch as hyst_weakc (prefetch_chroma_half).
bool hyst_seg(const cv::Mat& strong, const cv::Mat& img_bgr, const HystSegParams& p, const cv::Mat* extra, bool want_mask_comps,
              bool want_strong_comps, cv::Mat& mask, bool& mask_empty, MaskComps* mask_comps, MaskComps* strong_comps);

// The chroma arm's full pass (PipelineV2::add_chroma_ with SegmentConfig::chroma_changed_only) in ONE launch with ONE wait, the
// three calls it was (chroma_new at step 1, hyst_seg with it as `extra`, then add_chroma_'s changed-only filter on the CPU): the
// chroma pixels made on the device and OR-ed into the weak mask, the grow as hyst_seg's, then against `base` (the flown
// hysteresis' mask) the counts add_chroma_ compares -- the grown mask's (the strong mask's when the weak mask has no component:
// hysteresis_mask returns `strong` then) and base's -- and the grown mask's components holding a pixel base lacks, kept whole:
// `keep`, and asked (`keep_comps` non-null) its components (records + crops, as hyst_seg's mask_comps) for segment_from_mask. V3
// does not ask: keep is small, its findContours costs the CPU what tracing the crops does, and the components pass costs the GPU
// ~0.2 ms (measured on gollum 0127/0135, frodo 0200). The same set questions as the CPU's runs, so the same bytes (test_v3_cuda).
// `same`: the counts are equal (add_chroma_ adds nothing; `keep` untouched).
// false: nothing made -- hyst_seg's reasons, or the weak mask had no component and the counts differ, or the filter's component
// list overflowed -- and the caller makes the separate calls. Not under prefetch_chroma_half (it makes no half mask).
bool chroma_seg(const cv::Mat& strong, const cv::Mat& img_bgr, const HystSegParams& p, const ChromaParams& cp, const cv::Mat& base,
                bool want_strong_comps, cv::Mat& keep, bool& same, MaskComps* keep_comps, MaskComps* strong_comps);

// chroma_seg in two halves (2026-11-18): the launch queued and returned at once, so the GPU's work runs beside the CPU's (the flown
// segmentation, PipelineV2::segment), and the wait and the rest at the collect. `keep_comps` is asked at the launch (want_keep_comps).
// The results are chroma_seg's own. Any other call of this module between the two first waits for the launch and keeps its
// results (they share the scratch). chroma_seg_launch false: nothing queued (chroma_seg's reasons before its launch) -- make
// chroma_seg's separate calls; chroma_seg_collect false: no launch pending, or chroma_seg's false after it (likewise).
bool chroma_seg_launch(const cv::Mat& strong, const cv::Mat& img_bgr, const HystSegParams& p, const ChromaParams& cp,
                       const cv::Mat& base, bool want_strong_comps, bool want_keep_comps);
bool chroma_seg_collect(cv::Mat& keep, bool& same, MaskComps* keep_comps, MaskComps* strong_comps);

// Diagnostics (v3_gsc_bench --v3-gpu-comps-prof 1): hyst_seg's launch timed in parts by events after its kernels (GPU ms summed over
// calls; the parts as the last call laid them out). Returns the parts filled (<= max).
void set_comps_profile(bool on);
int comps_profile(double* ms, const char** labels, int max, unsigned long long* calls);

// ---- V3's corner refiner on the GPU (v3_gpu_refine, under v3_fast(); 2026-11-21) ----
//
// corners_refine.cpp edge_crossings' two passes for many edges at once: each edge's profiles sampled on the red dominance of
// the frame (made from the image's own bytes on the device: float(R - max(B, G)), red_dominance_f32's value) in its candidate's
// crop exactly as remap_point samples the CPU's crop (cv::remap's INTER_LINEAR / BORDER_REPLICATE floats, the same bilinear
// table), the plateaus' medians, the crossing nearest the centre, its sub-sample shift, then the second pass re-centred. Every
// float and double operation is the CPU's in the CPU's order, each rounded on its own (no fused multiply-add), so the shifts are
// the CPU's bit for bit (test_v3_cuda RefineEdgesOnGpu). The set-up before the passes (edge_geom) and everything after them
// (the points, the line fits) stay on the CPU. One warp per edge, a lane per profile.
constexpr int kEdgeMaxProf = 32;   // profiles per edge (CornerConfig::ref_samples, 32)
constexpr int kEdgeMaxOffs = 48;   // samples per profile (edge_crossings makes 33)
constexpr int kEdgeMaxIn = 16;     // samples per plateau (8)
struct EdgeJob {
    double base[2 * kEdgeMaxProf];          // edge_crossings' `base`: the profiles' centres, x y
    double offs[kEdgeMaxOffs];              // its `offs`
    double nx = 0, ny = 0;                  // n_out
    double ox = 0, oy = 0;                  // the crop's origin (RefineCtx origin_)
    double lox = 0, loy = 0, hix = 0, hiy = 0;   // the inside bounds (RefineCtx lo_, hi_)
    double cx = 0, cy = 0;                  // the corner: an invalid profile is sampled there
    double min_contrast = 0;                // CornerConfig::ref_min_contrast
    float fstep = 0;                        // float(CornerConfig::ref_step_px)
    int nt = 0, no = 0, n_in = 0, min_pts = 0;
    int x0 = 0, y0 = 0, cw = 0, ch = 0;     // the crop in the image
};
struct EdgeRes {
    int ok = 0;                             // 1: both passes kept ref_min_pts crossings (edge_crossings true)
    unsigned valid = 0;                     // bit k: profile k's crossing kept
    double shift[kEdgeMaxProf];             // the second pass' shifts (meaningful where valid)
};
// `nsets` arrays of jobs (`counts[i]` each, `jobs[i]`), their results into `res[i]`, in one launch with one wait. `bilin` is
// corners_refine.cpp's table (1024 x 4 floats). Same false-means-the-CPU contract: false, nothing written (the CPU measures).
bool refine_edges(const cv::Mat& img_bgr, const float* bilin, const EdgeJob* const* jobs, const int* counts, EdgeRes* const* res,
                  int nsets);

class FrameBind {                                 // RAII form; `on` false: does nothing
public:
    explicit FrameBind(const cv::Mat& img_bgr, bool on = true) : on_(on) {
        if (on_) prev_ = bind_frame(img_bgr);
    }
    ~FrameBind() {
        if (on_) restore_frame(prev_);
    }
    FrameBind(const FrameBind&) = delete;
    FrameBind& operator=(const FrameBind&) = delete;

private:
    bool on_;
    FrameKey prev_;
};

}  // namespace gpu
}  // namespace gv2
