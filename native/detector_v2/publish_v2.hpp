// publish_v2.hpp -- stage 4a of the C++ port (docs/architecture/cpp-port-and-ros2.md): v2's half
// of gate_detector.observe_all, the Python that ran between the C++ corners and the classical
// merge on 0185. One frame's GateCorners and verdicts in; its GateObservations out, as
// flight_client/gate_detector.py makes them:
//
//   GateDetector._v2_observation     the pose into the body frame (the same camera helpers the
//                                    classical core uses), the pose-less back-projection, the
//                                    apparent-size range sigma, the corner square, the centre
//   GateDetector.detect_and_observe_v2   largest first, DET_V2_OBSERVE_BUDGET_MS
//   GateDetector._v2_localize        the localize filter's demotion (its own filter core)
//   _observation_verified            DET_VERIFIED_ONLY's v2 rule
//   GateDetector._v2_cap             DET_V2_MAX_BEARING / DET_V2_MAX_SIGHTINGS
//
// No Python here. flight_client/gate_v2_native.py's NativeFrameDetector builds the Python
// objects from the result.
#pragma once

#include <optional>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "../detector/gate_core.hpp"
#include "gate_v2_core.hpp"

namespace gv2 {

// The gate_detector module globals and GateDetector attributes this half reads.
struct PublishConfig {
    double FX = 0.0;                      // FX (the filter's fx, and the far-bearing range)
    double outer_size_m = 0.0;            // GATE_OUTER_SIZE_M
    double apparent_px_floor = 16.3;      // APPARENT_PX_FLOOR
    double apparent_px_sigma = 2.0;       // APPARENT_PX_SIGMA
    double max_normal_tilt_z = 0.45;      // _MAX_GATE_NORMAL_TILT_Z
    double reliable_range_m = 80.0;       // GateDetector.reliable_range_m
    bool far_bearing = false;             // DET_V2_FAR_BEARING
    double far_bearing_window_m = 20.0;   // _V2_FAR_BEARING_WINDOW_M (LOC_MAX_RANGE_M)
    bool localize_filter = true;          // DET_V2_LOCALIZE_FILTER
    bool verified_only = true;            // DET_VERIFIED_ONLY
    long max_bearing = -1;                // DET_V2_MAX_BEARING (< 0: no cap)
    long max_sightings = 0;               // DET_V2_MAX_SIGHTINGS (0: no cap)
    double merge_iou = 0.5;               // MERGE_IOU
    // DET_V3_CREF (docs/V3_CANDIDATE.md section 9). cref_tilt_sin > 0: a kV3CREF sighting, and with
    // chroma_bypass_tilted a chroma one, is blocked only by an overlapping published flown sighting
    // whose normal is UPRIGHT (|normal z| <= cref_tilt_sin, body frame); a tilted flown copy of the
    // same blob does not block it. 0 = off: kV3CREF sightings are never published (none exist then).
    double cref_tilt_sin = 0.0;
    // DET_V3_SEG_CHROMA: the IoU above which a published flown sighting is the chroma sighting's SAME blob. Fixed at
    // the 0.5 the arm was validated at, not the shared MERGE_IOU: at 0.6 a flown row stopped blocking the chroma
    // row on the drone's own nose (0121 / 0128 frames 8-9; docs/V3_CANDIDATE.md section 6).
    double chroma_same_blob_iou = 0.5;
    bool chroma_bypass_tilted = false;
    // DET_V3_SUBSET_CENTRE: a pose-less sighting with an incomplete corner set takes its centre from the
    // least-squares similarity of the gate's square corners onto the present ones (subset_centre below,
    // gate_detector.subset_centre), not their mean. inner_half_m = GATE_INNER_HALF_M (the outer half is
    // 0.5 * outer_size_m).
    bool subset_centre = false;
    double inner_half_m = 0.0;
    // DET_V3_SUBSET_CENTRE_MAX_SHEAR (0 = off; 0.4 in the V3 preset), with subset_centre on: a pose-less sighting
    // whose present corners fix the AFFINE map (three or more off one line of the model) is not published when the
    // images of the gate's two axes under that map are further from perpendicular than this |cos| (0.4: 66 deg).
    // An upright square seen in perspective keeps its axes near perpendicular; three corners that do not are one
    // corner misplaced (an outer corner found on the border's side, not at its end), and with exactly three the
    // affine has no redundancy to show it any other way -- the centre, i.e. the bearing, moves with the bad
    // corner (subset_affine_cos below). On 0135 gate 6 at 3.8 m, 10 fused rows were 5-16 deg off; this removes the 3
    // whose corner sets show it -- a corner misplaced ACROSS the gate (its foreshortened axis) is not observable from
    // three corners, and those rows stay. C++ only.
    double subset_centre_max_shear = 0.0;
    // DET_V3_SUBSET_CENTRE_MAX_STRETCH (0 = off; 1.4 in the V3 preset), with subset_centre on: ...nor when that affine
    // draws the gate's horizontal axis longer than this times its vertical one (subset_affine_stretch below). An
    // upright square seen from near its own height shows its horizontal axis foreshortened by the view's yaw (ratio
    // <= 1) and its vertical one by the elevation only (1.4 = 44 deg above or below it); a corner set stretched wider
    // than that is a corner misplaced ACROSS the gate, which the shear cannot show: 0135 gate 6 at 3.8 m, an outer
    // corner 190 px outside the border with the inner left edge, the bearing 6-13 deg off (6 of 7 such rows; no
    // correctly placed corner set on 0127 / 0135 / 0200 stretches past 1.4). C++ only.
    double subset_centre_max_stretch = 0.0;
    // DET_V2_RING_SPAN: a pose is range-trusted only when its fit corners hold >= 3 of one ring (ring_span_ok below,
    // gate_detector.ring_span_ok). Off: as flown.
    bool ring_span = false;
    // DET_V2_BEARING_NO_NORMAL: a pose whose range is not trusted (any of the rules above) publishes no normal, as the localize
    // filter's and the far bound's demotions already do (gate_detector.V2_BEARING_NO_NORMAL). Off: as flown.
    bool bearing_no_normal = false;
};

// gate_detector.ring_span_ok: >= 3 fit corners of the inner (0-3) or the outer (4-7) ring
bool ring_span_ok(const std::array<bool, 8>& used_mask);

// gate_verdict's (label, score, first reason) as gate_detector._v2_judge hands them on
struct V2Verdict {
    std::string label = "gate";
    double score = 0.0;
    std::optional<std::string> reason;
};

// One GateObservation from _v2_observation, with what the later steps changed on it.
struct V2Obs {
    size_t gc = 0;                         // index into the frame's GateCorners
    double range_m = 0.0, az = 0.0, el = 0.0;
    double pos[3] = {0.0, 0.0, 0.0};
    double bbox[4] = {0.0, 0.0, 0.0, 0.0};
    std::string method;
    bool has_normal = false;
    double normal[3] = {0.0, 0.0, 0.0};
    bool has_corners = false;
    double corners[8] = {0.0};             // 4x2 TL, TR, BR, BL
    bool has_reproj = false;
    double reproj = 0.0, reproj_max = 0.0;
    double area_px = 0.0;
    bool range_trusted = false;            // reliable is the same value
    bool has_sigma = false;
    double range_sigma = 0.0;
    bool has_center = false;
    double center[2] = {0.0, 0.0};
    bool opening_center = false;
    std::optional<bool> opening_verified;
    float uv8[16];
    int vis8[8];
    bool pose_trusted = false;
    std::string verdict;
    double verdict_score = 0.0;
    std::optional<std::string> verdict_reason;
    int n_corners = 0;
    bool merged_junk = false;
    std::optional<int> split_from;
    bool far_bearing = false;
    bool subset_inconsistent = false;      // DET_V3_SUBSET_CENTRE_MAX_SHEAR / _STRETCH refused its corner set (never published)
    bool stacked_half = false;             // _v2_stacked_half (the candidate's flag)
    bool gravity = false;                  // the pose came from the gravity solver (gate_detector._v2_gravity_pose)
    // The V3 x-ray arm (gate_v2_core.hpp XrConfig): this GateCorners' first reason is kXRAY.
    // Published bearing-only: no pose, no normal, no corners, range untrusted, outside the
    // bearing and sightings caps. Never true with the arm off (nothing writes the tag).
    bool xray = false;
    // DET_V3_SEG_CHROMA: the candidate came from the chroma segmentation (kV3CHROMA trace line).
    // Its own localize filter; published only where no published flown v2 sighting overlaps it.
    bool chroma = false;
    // DET_V3_UNION_ARMS: the candidate came from a union arm's segmentation (kV3UNION trace line).
    bool v3union = false;
    // DET_V3_CREF: a flown candidate re-refined on chromaticity (kV3CREF trace line); its own filter.
    bool cref = false;
    std::optional<std::string> localize_reason;   // None until the filter (or a later rule) sets it
};

struct PublishResult {
    std::vector<V2Obs> all;                // detect_and_observe_v2's list (== _v2_frame_all)
    std::vector<int> published;            // indices into `all`: what _v2_published returns
    int truncated_at = -1;                 // the budget stopped the emission here (-1: never)
    long demoted = 0, capped = 0;          // VIS_OBSERVE_STATS' v2_demoted / v2_capped
    bool filter_ran = false;
    std::optional<std::string> filter_error;   // the filter's exception, when it raised
};

class V2Publisher {
public:
    // `cam`: the classical core's camera fields (FX..CY, the image size, the distortion, the
    // mount tilt and lever arm) -- its back-projection is what _v2_observation calls.
    // `filt`: the pipeline whose LocalizeFilter, Judge and frame_dom play the part of the
    // flown gate_detector's LocalizeFilter object (its own core, its own tracks).
    V2Publisher(const PublishConfig& cfg, const gn::Config& cam, PipelineV2& filt);
    const PublishConfig& cfg() const { return cfg_; }
    // _v2_published for one frame. `verdicts` pairs with `gcs` (gate_detector._v2_judge).
    // `budget_ms`: what is left of DET_V2_OBSERVE_BUDGET_MS when the call is made (the Python
    // counts it from before the detection; <= 0 means no budget, as the Python's 0).
    // `up` (--gate-upright level, upright.hpp): the frame's vertical for every normal test here and
    // in the localize filter; nullptr = the flown body/camera-frame tests
    PublishResult publish(const std::vector<GateCorners>& gcs, const std::vector<V2Verdict>& verdicts,
                          const cv::Mat& img_bgr, double budget_ms, const aigp::Upright* up = nullptr);
    int filter_k() const { return filter_k_; }
    // _v2_observation for one GateCorners (public for the differential tests)
    V2Obs observation(const GateCorners& g, const V2Verdict& v, const aigp::Upright* up = nullptr) const;

private:
    PublishConfig cfg_;
    gn::Core cam_;
    PipelineV2& filt_;
    LocalizeFilter chroma_filter_;         // DET_V3_SEG_CHROMA's candidates' own tracks
    LocalizeFilter union_filter_;          // DET_V3_UNION_ARMS' candidates' own tracks
    LocalizeFilter cref_filter_;           // DET_V3_CREF's candidates' own tracks
    int filter_k_ = 0;                     // GateDetector._v2_filter_k
};

// gate_detector.subset_centre: the gate's centre from the present corners of uv8 (16 floats, 8 x (u, v);
// rows 0-3 the opening TL, TR, BR, BL, 4-7 the outer border's) by the least-squares similarity of the
// gate's own square onto them. false with fewer than two corners (or a degenerate set).
bool subset_centre(const float* uv8, const bool* present, double inner_half, double outer_half, double out[2]);
// DET_V3_SUBSET_CENTRE_MAX_SHEAR: |cos| of the angle between the images of the gate's x and y axes under the affine
// map subset_centre fits (its own sums); NaN where subset_centre would not take the affine (fewer than three corners,
// or all on one line of the model).
double subset_affine_cos(const float* uv8, const bool* present, double inner_half, double outer_half);
// DET_V3_SUBSET_CENTRE_MAX_STRETCH: |image of the gate's x axis| / |image of its y axis| under the same affine; NaN
// where subset_affine_cos is NaN, +inf when the y axis collapses to a point.
double subset_affine_stretch(const float* uv8, const bool* present, double inner_half, double outer_half);
// gate_detector._observation_verified, the v2 branch (uv8 is never None here)
bool v2_verified(const V2Obs& o);
// gate_detector._bbox_iou / _bbox_inside_frac
double bbox_iou(const double a[4], const double b[4]);
double bbox_inside_frac(const double a[4], const double b[4]);

}  // namespace gv2
