// The gate detector's live path in C++ (flight_client/gate_detector.py, gate_prior.py and the
// camera_model functions they use), with no Python in it: gate_native.cpp binds it.
//
// Every constant arrives in a Config built by flight_client/gate_native.py from the Python
// modules' globals, so Python stays the one source of truth. The numerics follow the Python
// operation for operation (npcompat.hpp for numpy's reduction orders); where a comment says
// "py:" it quotes the line being reproduced.
#pragma once
#include <array>
#include <chrono>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "upright.hpp"

namespace gn {

struct HsvRange {
    int lo[3], hi[3];
};

struct Config {
    // --- camera (camera_model, as gate_detector re-exports it)
    double FX = 0, FY = 0, CX = 0, CY = 0;
    int IMG_W = 0, IMG_H = 0;
    double FRAME_SCALE = 1.0;
    bool dist_active = false;
    cv::Mat dist;                 // 1xN CV_64F (DIST_COEFFS), empty when inactive
    double dist8[8] = {0};        // camera_model._DIST8
    cv::Mat K;                    // 3x3 CV_64F CAMERA_MATRIX
    double tilt_ct = 1, tilt_st = 0;   // cos/sin(CAMERA_TILT), from math.cos/sin
    bool cam_offset_active = false;
    double cam_off[3] = {0, 0, 0};
    // --- gate geometry
    double outer_size = 0, half = 0, inner_size = 0, inner_half = 0;
    // --- segmentation
    int red_dom_margin = 30, red_dom_min_r = 45;
    std::vector<HsvRange> bright_ranges;
    bool c2seg = true, c2hyst = true, c2bloom = false;
    double chroma_min = 0.35;
    int blown_min = 200;
    cv::Mat k5;                   // the close kernel (_K5)
    // --- contour / blob filters
    double min_contour_area = 10, ring_test_min_area = 400, hole_min_frac = 0.05;
    double solid_aspect_limit = 1.8, close_min_area = 400, nf_min_area = 8000;
    int border_margin = 2;
    double min_quad_area = 100;
    // --- flags and knobs
    bool opening = true;
    double opening_min_frac = 0.05, opening_min_area = 400;
    bool mergeguard = true;
    double merge_max_aspect = 1.35;
    bool verified_only = true, publish_inner = true, publish_bearing = true, publish_partial = false;
    double inner_max_range = 12, inner_min_hole_frac = 0.45, bearing_min_area = 8000;
    bool pnp_polish = true, edge_refine = false, prior = true;
    double prior_min_range = 0;
    double max_gate_normal_tilt_z = 0.45, det8_cov_safety = 3.5;
    double apparent_px_floor = 16.3;
    // --- DET_EDGE_REFINE
    double er_half_w = 8, er_step = 0.5, er_min_contrast = 25, er_resid = 1.5, er_max_shift = 8,
           er_max_shift_frac = 0.04;
    int er_min_pts = 8, er_n_in = 8;
    std::vector<double> er_ts, er_offs;   // np.linspace(0.2, 0.8, 24), np.arange(-8, 8+1e-6, 0.5)
    // --- near field (nf)
    double nf_member_w = 0, nf_area_range_k = 0, nf_min_range = 0.3, nf_max_range = 0, nf_min_edge = 0;
    double nf_corner_ang_lo = 0, nf_corner_ang_hi = 0, nf_cos_corner_lo = 0, nf_parallel_cos = 0;
    int nf_beam_min_px = 200, line_border_margin = 2;
    std::vector<double> lin_7, lin_15;    // np.linspace(0.2,0.8,7), np.linspace(0.15,0.85,15)
    // --- chamfer (gate_prior)
    std::vector<double> model_pts;        // (N, 3) row-major, gate_prior._MODEL_PTS
    std::vector<double> blur_schedule;
    double max_step_m = 0.3, huber_delta = 4.0, out_penalty = 40.0;
    double accept_median_dt = 2.5, accept_min_inlier = 0.55;
    int accept_min_inframe = 24;
    // --- partial
    double partial_cos30 = 0;              // math.cos(math.radians(30.0))
    int partial_cx = 0, partial_cy = 0;    // int(round(CX)), int(round(CY))
};

// GateDetector's instance attributes (read on every call, as Python reads self.*).
struct Inst {
    double min_gate_area = 18, min_gate_dim = 5, max_gate_aspect = 3, max_range_m = 180,
           max_reproj_err_px = 8, reliable_range_m = 80, range_trusted_min_px = 18.3,
           near_clip_min_area_px = 8000, max_area_frac = 0.9;
};

// A Detection as observe() sees it. Contours are CV_32SC2 Nx1 (views on numpy's memory when
// they come from Python).
struct Det {
    double bx1 = 0, by1 = 0, bx2 = 0, by2 = 0;   // bbox_xyxy (ints from detect; a Python-built one may be float)
    bool has_area = false;
    double area = 0;
    cv::Mat contour;                          // empty => None
    std::vector<cv::Mat> holes;
    bool has_holes = false;                   // holes is not None
    bool clipped = false;
    int opening_ok = -1;                      // -1 None, 0 False, 1 True
    cv::Mat mask;                             // empty => None
};

struct DetOut {                               // detect() output, one blob
    int x1, y1, x2, y2;
    double area;
    std::vector<cv::Point> contour;
    std::vector<std::vector<cv::Point>> holes;
    bool clipped;
    int opening_ok;
};

// A GateObservation's numbers; the Python side builds the object. kind says which
// constructor in _observe_impl produced it (the types of some fields follow it).
enum ObsKind { OBS_SOLVEPNP = 1, OBS_CHAMFER, OBS_INNER, OBS_NF, OBS_CENTROID, OBS_BBOX };

struct Obs {
    ObsKind kind = OBS_BBOX;
    std::string method;
    double range_m = 0, az = 0, el = 0;
    double pos[3] = {0, 0, 0};
    bool has_normal = false;
    double normal[3] = {0, 0, 0};
    bool has_corners = false;
    double corners[8] = {0};
    bool has_reproj = false;
    double reproj = 0;
    bool reliable = true, range_trusted = true;
    bool opening_center = false;
    int opening_verified = -1;                // -1 None, 0/1
    bool has_sigma = false;
    double range_sigma = 0;
    bool has_center = false;
    double center[2] = {0, 0};
    // nf
    std::string nf_feature, nf_scale_src;     // empty => None
    // chamfer's nf_feature is formatted in Python from these
    double median_dt = 0, inlier_frac = 0;
};

struct LineFit {
    double p0[2], v[2], rms, len;
    double a0 = 0, a1 = 0;     // the inliers' ends along v from p0 (len = a1 - a0)
    int n;
};

struct PartialOut {
    bool has_lines = false;
    std::vector<std::pair<char, LineFit>> lines;   // in 'L','R','T','B' insertion order
    bool has_region = false;
    std::string region_how;
    long region_size = 0;
    int region_ncand = 0;
};

// An optional provider of the chamfer refinement's per-frame maps (FrameCache::accel): the edge distance transform of
// `mask` (mask_edge_distance_transform, as edge_dt), whole, and its GaussianBlur copies for Config::blur_schedule (an
// empty Mat for a sigma of 0) valid inside *blur_valid -- at least `roi` clipped to the image, where the refinement's
// first projection samples them -- CV_32F, image-sized, valid until the frame's next call. Outside *blur_valid the
// refinement blurs on the CPU as it always has (LazyBlur). false: not provided, and the outputs untouched (the CPU
// computes everything). Nothing in this module sets one: the classical lane's GPU stage under v3_fast()
// (native/detector_v2/frame_v2.cpp, cuda/lane_cuda.hpp) does.
struct ChamferAccel {
    virtual ~ChamferAccel() = default;
    virtual bool maps(const cv::Mat& mask, const cv::Rect& roi, cv::Mat& dt, std::vector<cv::Mat>& blur,
                      cv::Rect& blur_valid) = 0;
    // A later refinement of the same frame whose samples leave *blur_valid: the blurs again inside `roi` (which holds the
    // earlier *blur_valid), into the same buffers (2026-11-18). false (the default): LazyBlur blurs on the CPU as before.
    virtual bool reblur(const cv::Mat& mask, const cv::Rect& roi, std::vector<cv::Mat>& blur, cv::Rect& blur_valid) {
        (void)mask;
        (void)roi;
        (void)blur;
        (void)blur_valid;
        return false;
    }
};

// Per-call caches for one frame (observe_all over one image): the chamfer's distance
// transforms and the beam mask depend on the frame only, Python recomputes them per blob.
struct FrameCache {
    ChamferAccel* accel = nullptr;            // nullptr (the default): the maps on the CPU
    bool accel_maps = false;                  // this frame's maps came from accel (ChamferAccel::reblur may add blurs)
    const uint8_t* mask_ptr = nullptr;
    cv::Mat dt;                               // mask_edge_distance_transform(mask)
    std::vector<cv::Mat> dt_blur;             // per blur_schedule sigma (empty Mat for sigma 0), full size
    std::vector<cv::Rect> blur_valid;         // where dt_blur[b] has been computed (see LazyBlur)
    bool beam_done = false;
    bool beam_ok = false;
    double beam_c[2] = {0, 0};
    const uint8_t* full_mask_img = nullptr;   // _red_gate_mask(img) when a det has no mask
    cv::Mat full_mask;
    // _inner_opening_corners on the det's own mask (the frame's _red_gate_mask, Det::mask) cropped, instead of
    // _red_gate_mask of the image crop (2026-11-18; the classical lane under v3_fast(), native/detector_v2/frame_v2.cpp).
    // Not exact: the crop's own mask differs from the frame's near the crop's edges (its closes and hysteresis envelopes
    // stop there), the per-pixel tests are the same. false (the default): the crop's own mask, as gate_detector.
    bool inner_frame_mask = false;
};

// Per-stage wall time (s), accumulated since the last reset; read by the profiling tools.
enum ProfStage {
    P_MASK_PIXELS, P_MASK_CLOSE, P_MASK_CC, P_MASK_FILL, P_CONTOURS, P_REGIME1, P_CHAMFER, P_CHAMFER_DT,
    P_CHAMFER_BLUR, P_CHAMFER_LM, P_INNER, P_NF, P_PARTIAL, P_INNER_CORNERS,
    // (2026-11-16, v3_gsc_bench --prof 1: the classical lane's breakdown) inside the stages above: solvePnP (regime 1,
    // inner), refine_quad_edges, the chamfer's seed / IPPE / final scoring, the frame mask, the near field's beam pass;
    // inside partial_lines: the free-space fill, its labelling, the region's contour, the line fits; FrameV1pV2's partial
    // fit around it, DET_V3_PARTIAL_DIM (its pixel pass, close, detect) and the classical detect. Then COUNTS (not seconds):
    // observe calls, regime-1 tries, chamfer refinements, LM residual evaluations and iterations, blurred pixels,
    // edge refinements, inner-corner searches, near-field calls, partial fits, partial-dim calls.
    P_SOLVEPNP, P_EDGE_REFINE, P_CH_SEED, P_CH_IPPE, P_CH_FINAL, P_FRAME_MASK, P_NF_BEAM,
    P_PL_FREE, P_PL_CC, P_PL_REGION, P_PL_FIT, P_PART, P_PDIM, P_PDIM_PIX, P_PDIM_CLOSE, P_PDIM_DETECT, P_CDETECT,
    C_OBSERVE, C_REGIME1, C_CHAMFER, C_LM_EVAL, C_LM_ITER, C_BLUR_PX, C_EDGE_REFINE, C_INNER_CORNERS, C_NF, C_PARTIAL,
    C_PDIM, P_N
};
constexpr int P_FIRST_COUNT = C_OBSERVE;   // prof[k] for k >= this is a count
extern const char* const kProfNames[P_N];

struct ProfTimer {   // a no-op when acc is null (profiling off, the default)
    double* acc;
    std::chrono::steady_clock::time_point t0;
    explicit ProfTimer(double* a) : acc(a) {
        if (acc) t0 = std::chrono::steady_clock::now();
    }
    ~ProfTimer() {
        if (acc) *acc += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
};

class Core {
public:
    explicit Core(const Config& c) : cfg(c) {}
    Config cfg;
    mutable double prof[P_N] = {0};
    bool prof_on = false;                      // set by the profiling tools only
    double* pf(int stage) const { return prof_on ? &prof[stage] : nullptr; }
    void pcount(int stage, double n = 1.0) const {
        if (prof_on) prof[stage] += n;
    }
    // (2026-11-21) a parallel for, set by the owner (gv2::FrameV1pV2: its V3 pool): par_for(n, f) runs f(0) .. f(n - 1), each
    // independent of the others, to completion. Empty (the default, the Python bindings): the plain loop. partial_lines fits its
    // four sides' lines on it, each into its own slot, so the result is the loop's.
    std::function<void(int, const std::function<void(int)>&)> par_for;

    // gate_detector._red_gate_mask(img_bgr)
    cv::Mat red_gate_mask(const cv::Mat& img_bgr) const;
    void red_gate_mask_into(const cv::Mat& img_bgr, cv::Mat& out) const;
    // red_gate_mask_into in its two halves (detect.cpp): the pixel pass + the k5 closes
    // (`seed_closed`, and `perm_closed` when mask_hysteresis_on(), else empty), then the
    // chroma hysteresis (_chroma_hysteresis: seed grown into perm by connectivity, in place).
    // red_gate_mask_into(img, out) == { stage(img, out, p); if (!p.empty()) hysteresis(out, p); }
    void red_gate_mask_stage(const cv::Mat& img_bgr, cv::Mat& seed_closed, cv::Mat& perm_closed) const;
    void hysteresis(cv::Mat& seed_inout, const cv::Mat& perm) const;
    // hysteresis with OpenCV's labelling and a pixel flood (the original; hysteresis works by runs, the same
    // output: test_v3_lane compares them)
    void hysteresis_reference(cv::Mat& seed_inout, const cv::Mat& perm) const;
    bool mask_hysteresis_on() const;
    // GateDetector._detect_hsv. mask_ready: `mask_out` already holds this frame's
    // _red_gate_mask (HxW CV_8U 0/255, e.g. computed by the v2 segmenter that shares it --
    // SPEED.md row 15) so red_gate_mask_into is skipped; everything after it is unchanged.
    void detect(const cv::Mat& img_bgr, const Inst& inst, cv::Mat& mask_out, std::vector<DetOut>& out,
                bool mask_ready = false) const;

    // quad_corners_from_contour; false => None
    bool quad_corners_from_contour(const cv::Mat& contour, double min_area, double q[8]) const;
    // estimate_pose_solvepnp
    struct Pose {
        double pos_cam[3], normal_cam[3], R[9], reproj;
    };
    bool estimate_pose_solvepnp(const double corners[8], double half_size, Pose& p) const;
    // refine_quad_edges (dom=None)
    bool refine_quad_edges(const cv::Mat& img_bgr, const double coarse[8], bool red_inside, double out[8]) const;
    // _inner_opening_corners
    // `frame_mask` (FrameCache::inner_frame_mask): the image's _red_gate_mask, read over the crop instead of recomputed
    bool inner_opening_corners(const cv::Mat& img_bgr, double bx1, double by1, double bx2, double by2,
                               double pad_frac, double min_area, double out[8], const cv::Mat* frame_mask = nullptr) const;
    // undistort_px (in place, n points)
    void undistort_px(double* pts, int n) const;
    void redistort_px(double* pts, int n) const;
    void camera_to_body(const double v[3], double out[3]) const;
    void camera_pos_to_body(const double v[3], double out[3]) const;

    // GateDetector._observe_impl / observe (prefilter + verification in observe)
    // `up` (--gate-upright level, upright.hpp): the frame's Upright for the normal tests; nullptr =
    // the flown body-frame test
    std::optional<Obs> observe_impl(const Det& d, const cv::Mat& img, const Inst& inst, FrameCache& fc,
                                    const aigp::Upright* up = nullptr) const;
    std::optional<Obs> observe(const Det& d, const cv::Mat& img, const Inst& inst, FrameCache& fc,
                               bool* skipped = nullptr, const aigp::Upright* up = nullptr) const;
    bool observation_verified(const Obs& o, double area_px) const;

    // partial_lines
    PartialOut partial_lines(const cv::Mat& img, const std::vector<const Det*>& dets, double min_area_px,
                             double line_min_px, double line_inlier_px, double region_min_frac) const;

    // gate_prior.refine_detection_pose (the accept flag and the fields _chamfer_observe reads)
    struct ChamferRes {
        double pos_body[3], normal_body[3], range_m, az, el, cost, median_dt, inlier_frac;
        int n_inframe;
        bool accept;
        bool has_center;
        double center[2];
        double t[3];
    };
    bool refine_detection_pose(const cv::Mat& img, const double corners[8], double half_size,
                               const cv::Mat& mask, FrameCache& fc, ChamferRes& res) const;

private:
    // _inner_opening_corners(img, det.bbox) for one blob, computed at most once per observe
    // (the chamfer seed and Regime 2 ask the same question of the same image)
    struct InnerMemo {
        int state = 0;   // 0 not asked, 1 corners, 2 None
        double q[8];
        const cv::Mat* mask = nullptr;   // FrameCache::inner_frame_mask: the det's frame mask
    };
    bool inner_memo(const Det& d, const cv::Mat& img, InnerMemo& m) const;
    std::optional<Obs> chamfer_observe(const Det& d, const cv::Mat& img, double area_px, const std::string& method,
                                       FrameCache& fc, InnerMemo& im) const;
    bool nf_opening_center(const cv::Mat& img, const Det& d, const cv::Mat& mask, FrameCache& fc,
                           double center[2], double& scale, double& range_m, std::string& feature,
                           std::string& scale_src) const;
    const cv::Mat& frame_mask(const cv::Mat& img, FrameCache& fc) const;

public:
    // _nf_backproject / backproject_bbox (also v2's, native/detector_v2/publish_v2.cpp)
    void nf_backproject(const double center[2], double range_m, double& az, double& el, double pos[3]) const;
    void backproject_bbox(double x1, double y1, double x2, double y2, double known_size, double& range_m,
                          double& az, double& el, double pos[3]) const;
};

// the exact fast paths and their once-per-process self-checks (detect.cpp, chamfer.cpp)
bool hsv_formula_active();
void hsv_formula(const uint8_t* bgr, uint8_t* hsv, size_t n);
bool edge_dt_fast_active();
int roi_blur_state();   // >= 0 verified refinements so far, -1 disabled
bool run_cc_active();   // partial_lines labels its free space by runs (observe.cpp run_cc_ok), not cv::connectedComponents
void edge_dt(const cv::Mat& mask, cv::Mat& dt, bool fast);

// numpy-style bool semantics helpers
inline bool touches_border(double x1, double y1, double x2, double y2, int w, int h, int margin) {
    return x1 <= margin || y1 <= margin || x2 >= w - 1 - margin || y2 >= h - 1 - margin;
}

}  // namespace gn
