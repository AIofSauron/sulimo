// frame_v2.hpp -- stage 4b of the C++ port (docs/architecture/cpp-port-and-ros2.md): the rest of
// gate_detector.observe_all's V1pV2 branch, around 4a's v2 half (publish_v2.hpp):
//
//   NativeGateDetector._detect_classical   the classical detect on v2's strong mask (shared)
//   NativeGateDetector._observe_all_classical   largest first, VIS_OBSERVE_BUDGET_MS, the
//                                          partial fit (observe_partial: partial_lines, then
//                                          plane_from_line / partial_geometry / partial_solve,
//                                          whose np.linalg.lstsq is LAPACK dgelsd called as
//                                          numpy calls it), the max_range_m filter
//   GateDetector._merge_v2_into            _stacked_pair_demote, _tall_blob_demote, the IoU rule
//   GateDetector._far_bound                on the final list
//
// One frame in (the image, v2's corners and verdicts, the strong mask v2 segmented with), the
// frame's observations out, as numbers: the Python face builds the GateObservations.
#pragma once

#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "../common/frame_deadline.hpp"
#include "../detector/gate_core.hpp"
#include "publish_v2.hpp"
#include "threads_v2.hpp"

namespace gv2 {

// numpy.linalg.LinAlgError, raised where numpy raises it (the partial solve's lstsq)
struct LinAlgError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// np.linalg.lstsq(A, b, rcond=None) for an m x n A (row-major) and one right-hand side: numpy
// 1.21's _umath_linalg.lstsq -- LAPACK dgelsd on column-major copies, numpy's workspace query,
// rcond = eps * max(m, n). x (n) and the rank out; LinAlgError when dgelsd fails.
void np_lstsq(const double* A, int m, int n, const double* b, double* x, int& rank);

struct FrameConfig {                     // the module globals and instance attributes 4b reads
    double vis_budget_ms = 0.0;          // VIS_OBSERVE_BUDGET_MS
    // the classical lane's GPU stage (cuda/lane_cuda.hpp: the chamfer maps), effective only under v3_fast() (v3_cuda);
    // false keeps them on the CPU there too (v3_gsc_bench --v3-lane-gpu 0: the A/B)
    bool lane_gpu = true;
    bool publish_partial = true;         // DET_PUBLISH_PARTIAL
    double near_clip_min_area_px = 8000; // GateDetector.near_clip_min_area_px
    double max_range_m = 180;            // GateDetector.max_range_m
    // gate_detector.partial_lines' defaults (min_area_px, line_min_px, line_inlier_px, region_min_frac)
    double pl_min_area = 0, pl_line_min = 0, pl_line_inlier = 0, pl_region_min_frac = 0;
    double stacked_tall_min_hw = 1.5;    // STACKED_TALL_MIN_HW
    double far_publish_max_range_m = 20; // FAR_PUBLISH_MAX_RANGE_M
    double merge_iou = 0.5;              // MERGE_IOU
    // DET_V3_CHROMA_SAME_BLOB_IOU: the per-blob rule's "same blob" for a DET_V3_SEG_CHROMA sighting (its own
    // constant, not MERGE_IOU; publish_v2.hpp PublishConfig::chroma_same_blob_iou is the v2 publish's half)
    double chroma_same_blob_iou = 0.5;
    // DET_V3_PARTIAL_DIM: the partial fit's second chance on a dim ring (gate_detector.partial_dim_mask)
    bool partial_dim = false;
    double partial_dim_r_min = 20, partial_dim_dom_min = 12, partial_dim_frac = 0.6, partial_dim_grow = 0.10,
           partial_dim_cos_max_off = 0.8660254037844387;
    // DET_V3_PARTIAL_UPRIGHT: with the frame's Upright (--gate-upright level), the partial fit solves with the
    // world's down from the attitude, not the members' vanishing direction (gate_detector.partial_vertical)
    bool partial_upright = false;
    // DET_V3_PARTIAL_LEVEL_MAX_TILT_DEG (0 = off): a partial fit solved on its members' vanishing direction whose normal leans
    // more than this many degrees out of horizontal under the level frame (the frame's Upright with --gate-upright level, else
    // the level frame the caller hands over beside the frame: FrameDriver::frame's up_level, the ESKF's roll / pitch at capture,
    // else the FC's) goes out bearing-only: its lines are not an upright gate's edges, so the range they give is not one
    // either. No level frame: no test. The normal tests of --gate-upright body stay as flown. 10 in the V3 preset (on
    // 0127/0135/0200 the right partials lean 6.6 deg at most, p99 5.1; the wrong one, 0200 f1819 gate 6 top-clipped at 6.6 m,
    // 17.6). Solving with the attitude's down in place of the vanishing direction (as DET_V3_PARTIAL_UPRIGHT does under
    // --gate-upright level) was measured worse on the same logs: 84 fewer right fixes, 36 more wrong rows (2026-11-20).
    double partial_level_max_tilt_deg = 0.0;
    // DET_V3_PARTIAL_EDGE_ENDS: the partial fit is refused when a horizontal edge runs past a member by more
    // than partial_edge_ends_max of the members' span (gate_detector.partial_edge_overrun)
    bool partial_edge_ends = false;
    double partial_edge_ends_max = 0.10;
    // DET_V3_PARTIAL_RANGE_CONDITIONING: a partial fit whose lines' own errors (partial_range_line_end_px: 1 sigma
    // at each end of a line, px at the native width) leave a range sigma past partial_range_sigma_max of its range
    // goes out bearing-only (gate_detector.partial_range_sigma, partial_condition_demote)
    bool partial_range_conditioning = false;
    double partial_range_line_end_px = 1.0;
    double partial_range_sigma_max = 0.05;
    // DET_V3_LOOSE_FIT_YIELDS: a range-trusted classical corner fit past loose_fit_px (DET_V3_LOOSE_FIT_PX) is
    // removed where a published, range- and pose-trusted flown v2 sighting overlaps it by more than merge_iou
    // (gate_detector._loose_fit_yield); v2's sighting then goes out in its place
    bool loose_fit_yields = false;
    double loose_fit_px = 4.0;
    // DET_V3_EXPOSURE_NORM: the frame scaled by one gain before every stage when it is brighter than
    // expo_norm_ref (exposure_norm.hpp). Applied by the frame's CALLER -- FrameDriver::frame, and
    // gate_native.NativeGateDetector for the worker -- not inside FrameV1pV2, whose image is already the scaled one.
    bool expo_norm = false;
    bool expo_norm_local = true;         // DET_V3_EXPOSURE_NORM_MODE local (else global)
    double expo_norm_ref = 80.0;
    double expo_norm_sigma_px = 60.0;
    double expo_norm_above = 0.0;
    bool warm_fallback = false;          // DET_V3_WARM_FALLBACK (exposure_norm.hpp WarmConfig; FrameDriver runs it)
    double warm_above = 185.0;
    int warm_r_min = 250, warm_g_min = 150, warm_gb_min = 80;
    int expo_norm_stride = 4;
    double expo_norm_below = 0.0;        // DET_V3_EXPOSURE_NORM_BELOW (0: no ceiling)
    // DET_V3_NF_CORNER_OUTER_WITHHOLD: the classical near-field 'corner-outer' bearing (hsv+nf-corner-outer) is not
    // published (gate_detector.nf_corner_outer_withheld); its row stays in `first`
    bool nf_corner_outer_withhold = false;
    // DET_V3_FAR_RED_HOLE_MAX (0 = off; 40 in the V3 preset): a classical corner fit (hsv[+edges]+solvepnp) past the
    // far bound (far_publish_max_range_m) whose OPENING is solid red -- the mean red dominance R - max(G, B) over
    // the inner square of its own corner quad (the quad's homography at +-inner/outer) at or above this -- is not
    // published; its row stays in `first`. It is v2's no-hole `solid_red` reject (VerdictConfig::red_hole_junk,
    // 40) asked of the classical far rows, which never meet the v2 verdict: a red sprinkler riser and red shirts
    // fitted as gates at 35-67 m on 0135 and 0200, published as bearings and fused to a gate 2-4 m away. C++ only
    // (FrameV1pV2::merge); the Python merge has no port.
    double far_red_hole_max = 0.0;
    // DET_V3_UNREFINED_WITHHOLD (off; on in the V3 preset): a range-trusted classical fit of the whole outer border
    // (observe() regime 1, OBS_SOLVEPNP) whose edges Core::refine_quad_edges could not take -- 'hsv+solvepnp', its four
    // corners the vertices of the mask's hull -- is not published; its row stays in `first`, and a v2 sighting of the
    // same blob is published in its place (the IoU rule no longer sees the classical fit, as for the loose fit). The
    // refinement fails exactly where the hull is not the border: the top bar cut through the AI-GP letters (the band
    // above them is not in the blob: the quad is short, the range long), a blob run into a gate behind it (red on both
    // sides of the hull edge), the edges found but further from the hull's corners than er_max_shift. On 0127 / 0135
    // / 0200, 73 such fits were fused as ranged fixes and 22 of them were wrong (0.5-2.4 m at 14-18 m); the refined
    // fits at those ranges, 0 of 97. C++ only (FrameV1pV2::merge); the Python merge has no port.
    bool unrefined_withhold = false;
};

// One classical observation: an observe() result or the partial fit, with what the merge and
// the far bound changed on it.
struct ClassicalObs {
    int det = -1;                        // index into FrameResult::dets (-1: the partial fit)
    gn::Obs obs;                         // the observe() result (det >= 0)
    // the partial fit (det < 0)
    int ring = -1;                       // its bbox and area: FrameResult::dets[ring]
    double p_range = 0.0, p_az = 0.0, p_el = 0.0, p_pos[3] = {0, 0, 0}, p_normal[3] = {0, 0, 0};
    double p_rms = 0.0, p_sigma = 0.0, p_center[2] = {0, 0};
    double p_cond_sigma = std::numeric_limits<double>::quiet_NaN();   // DET_V3_PARTIAL_RANGE_CONDITIONING: the range sigma (m); NaN: arm off
    bool p_sigma_np = false;             // the sigma is the numpy term (a np.float64 in the Python)
    std::string p_feature;
    // what the merge rules read, and wrote
    double bbox[4] = {0, 0, 0, 0};
    double area_px = 0.0, range_m = 0.0;
    bool range_trusted = false, reliable = false, normal_dropped = false;
    std::optional<std::string> localize_reason;
};

// DET_V3_FAR_RED_HOLE_MAX: the mean red dominance R - max(G, B) over the opening of a classical corner quad (TL, TR,
// BR, BL, x, y interleaved): the quad's own homography from the unit square at +-k (k = inner / outer). NaN for a
// degenerate quad or fewer than min_px pixels. (frame_v2.cpp; FrameV1pV2::merge reads it)
double quad_opening_red(const cv::Mat& img, const double q[8], double k, int min_px);

// DET_V3_PARTIAL_LEVEL_MAX_TILT_DEG: how far (deg) a normal in the classical module's camera frame (fwd, right, down) leans
// out of the horizontal plane of the level frame `lv` (frame_v2.cpp; FrameV1pV2::partial reads it)
double partial_level_tilt_deg(const double n_cam[3], const aigp::Upright& lv);

struct FrameResult {
    std::vector<gn::DetOut> dets;        // the classical detect(), in its own order
    cv::Mat mask;                        // its mask (the strong mask it ran on)
    std::vector<ClassicalObs> first;     // _observe_all_classical's list (`first`)
    int vis_truncated_at = -1;
    PublishResult v2;                    // 4a (its V2Obs carry the far bound's changes)
    std::vector<std::pair<int, int>> out;   // the frame's list: (0, index in first) | (1, index in v2.all)
    long stacked = 0, tall = 0, far = 0;    // VIS_OBSERVE_STATS' stacked_demote / tall_demote / far_bound
    // wall ms of frame()'s parts (diagnostics only: v3_gsc_bench's per-stage table; nothing reads them to decide)
    double t_cdetect_ms = 0, t_observe_ms = 0, t_partial_ms = 0, t_publish_ms = 0, t_merge_ms = 0;
    long loose = 0;                         // DET_V3_LOOSE_FIT_YIELDS: classical rows removed (never in `out`)
    long far_red = 0;                       // DET_V3_FAR_RED_HOLE_MAX: classical far rows withheld (never in `out`)
    long unrefined = 0;                     // DET_V3_UNREFINED_WITHHOLD: classical hull fits withheld (never in `out`)
};

// DET_V3_PARTIAL_DIM's pixel pass (frame_v2.cpp partial_dim): the strong mask OR the dim saturated red
// (R >= partial_dim_r_min, dom = R - max(G, B) >= partial_dim_dom_min, dom >= partial_dim_frac * R in double), CV_8UC1
void partial_dim_pixels(const cv::Mat& img_bgr, const cv::Mat& strong, const FrameConfig& c, cv::Mat& out);

class LaneGpu;   // frame_v2.cpp: the classical lane's GPU stage (v3_fast() only)

class FrameV1pV2 {
public:
    FrameV1pV2(const FrameConfig& fc, const gn::Config& classical, const PublishConfig& pc, PipelineV2& filt);
    // observe_all(dets, img) under V1pV2. `strong`: this frame's strong mask as v2 segmented it
    // (gate_detector._shared_strong), empty when there is none (then detect computes its own).
    // `up` (--gate-upright level, upright.hpp): the frame's vertical for the classical and v2 normal
    // tests; nullptr = the flown body-frame tests
    FrameResult frame(const cv::Mat& img_bgr, const cv::Mat& strong, const gn::Inst& inst,
                      const std::vector<GateCorners>& gcs, const std::vector<V2Verdict>& verdicts,
                      double v2_budget_ms, const aigp::Upright* up = nullptr);
    // frame() in its two halves (frame() is exactly merge(classical_part(...))): the classical stage (_detect_classical,
    // _observe_all_classical, the partial fit, the range bound), which reads only the picture and the strong mask and
    // touches nothing but this object's const classical core -- so FrameDriver runs it on its own thread beside v2's
    // segmentation, corners and judge (DriverConfig::classical_thread) -- and then v2's publish and the merge
    FrameResult classical_part(const cv::Mat& img_bgr, const cv::Mat& strong, const gn::Inst& inst,
                               const aigp::Upright* up = nullptr) const;
    FrameResult merge(FrameResult&& classical, const cv::Mat& img_bgr, const std::vector<GateCorners>& gcs,
                      const std::vector<V2Verdict>& verdicts, double v2_budget_ms, const aigp::Upright* up = nullptr);
    const gn::Core& classical() const { return core_; }
    void set_classical_prof(bool on) { core_.prof_on = on; }   // the classical core's own per-stage profile (gn::ProfStage)
    // (2026-11-21) the pool the classical stage's independent pieces may run on (gn::Core::par_for: partial_lines' four side
    // fits), the V3 detect pipeline's: the classical lane takes its idle threads instead of more of its own. Null: serial.
    void set_pool(WorkPool* p) {
        if (p) core_.par_for = [p](int n, const std::function<void(int)>& f) { p->run(n, f); };
        else core_.par_for = nullptr;
    }
    int filter_k() const { return pub_.filter_k(); }
    // frame_deadline_ms (native/common/frame_deadline.hpp): the frame's cut time, read by the classical observe loop beside
    // VIS_OBSERVE_BUDGET_MS (the earlier of the two stops it; the largest blob is always observed). Off: the budget alone, as flown.
    // Set before classical_part runs (FrameDriver sets it before it hands the stage to the lane).
    void set_deadline(const aigp::dl::Deadline& d) { deadline_ = d; }
    // DET_V3_PARTIAL_LEVEL_MAX_TILT_DEG: this frame's level frame (nullptr: none); set before classical_part runs, as the deadline
    void set_level(const aigp::Upright* lv) {
        has_level_ = lv != nullptr;
        if (lv) level_ = *lv;
    }

private:
    std::optional<ClassicalObs> partial_dim(const cv::Mat& img, const gn::Inst& inst, const std::vector<gn::Det>& gd,
                                            const aigp::Upright* up = nullptr) const;
    std::optional<ClassicalObs> partial(const cv::Mat& img, const std::vector<gn::Det>& gate_dets,
                                        const std::vector<int>& det_idx, const aigp::Upright* up = nullptr) const;
    FrameConfig cfg_;
    gn::Core core_;
    V2Publisher pub_;
    // v3_fast(): the chamfer maps on the GPU (cuda/lane_cuda.hpp), made at the first classical_part that wants them;
    // touched only by classical_part (one thread at a time: the lane, or the caller's thread)
    mutable std::shared_ptr<LaneGpu> lane_gpu_;
    aigp::dl::Deadline deadline_;
    bool has_level_ = false;
    aigp::Upright level_;
};

}  // namespace gv2
