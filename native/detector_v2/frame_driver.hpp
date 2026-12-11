// frame_driver.hpp -- one camera frame to the frame's sightings, with no Python: what the vision
// worker (onboard/vision_proc.py, map mode) did around stage 4's C++ for every frame, as one
// class a detector node can own (docs/architecture/cpp-port-and-ros2.md, module 3 and stage R1).
//
//   GateDetector._v2_detect      gate_corners_v2.detect_gates_v2 on the detect core (its strong
//                                mask kept for the classical stage: one red mask a frame)
//   gate_detector._v2_judge      judge_all, each verdict as (label, score, first reason)
//   the observe budget           DET_V2_OBSERVE_BUDGET_MS less what the detection took
//   FrameV1pV2::frame            observe_all's V1pV2 branch (frame_v2.hpp): the classical stage,
//                                the partial fit, v2's published half behind DET_VERIFIED_ONLY
//                                and the localize filter, the merge and the far bound
//   Sighting.from_observation    map_fusion's sighting of each published observation
//
// The three v2 cores are the flown ones: the detect core (K and the distortion as gate_detector
// scaled them), the judge's (gate_v2_native's cache hands judge_all the detect core when their
// keys agree, a core of its own when not) and the filter's own (its tracks). Each is built at
// the first frame, for that frame's size, as the Python builds them.
//
// The detector mode is V1pV2 (what flew 0185 and what --native-det covers); the configuration
// says so and the caller refuses another.
//
// Held to the Python by flight_client/test_frame_driver_native.py: the flown detector class and
// this driver over the same frames of 0185's camera.mkv, every sighting's fields bit for bit.
#pragma once

#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "frame_v2.hpp"
#include "gate_v2_core.hpp"
#include "pose_cov.hpp"
#include "publish_v2.hpp"
#include "stack_rigid.hpp"

namespace gv2 {

struct V2CoreConfig {                   // gate_v2_native.config(...), less the image size
    cv::Matx33d K;
    cv::Mat dist;                       // empty: none
    MaskConfig mask;
    SegmentConfig segment;
    CornerConfig corners;
    VerdictConfig verdict;
    LocalizeConfig localize;
    SpeedConfig speed;
};

struct DriverConfig {
    V2CoreConfig detect, judge, filter;
    bool judge_shares_detect = true;    // gate_v2_native._key(detect) == _key(judge)
    PublishConfig publish;
    FrameConfig frame;
    gn::Config classical;
    gn::Inst inst;                      // GateDetector._inst()
    double v2_observe_budget_ms = 0.0;  // DET_V2_OBSERVE_BUDGET_MS
    bool gpu = true;                    // DET_V2_GPU: allow the CUDA dense stage when built
    // v3_cuda (vision_node's parameter, v3_gsc_bench --v3-cuda): V3's GPU stages (cuda/mask_cuda.hpp, via set_dense_gpu) where the build
    // has them; false runs every stage on the CPU (the dense stage too). Effective only with `gpu`.
    // On, it also switches V3's fast path (set_v3_fast: GPU components, run-length CC, fixed-size solves). The struct's default
    // stays false (the exact reference); vision_node and v3_gsc_bench default it to true since 2026-11-17 (docs/runbooks/fly-v3.md
    // "V3's fast path"). Asked for with no GPU, the constructor throws.
    bool v3_cuda = false;
    // v3_classical_thread (vision_node's parameter, v3_gsc_bench --v3-classical-thread): the classical stage
    // (FrameV1pV2::classical_part) on its own thread, started right after the strong mask, beside v2's segmentation,
    // corners and judge; false runs it after them, as before. The same calls on the same inputs either way: the frame's
    // sightings are identical (only the wall time differs).
    bool classical_thread = true;
    bool rs_correct = false;            // DET_RS_CORRECT: frame() moves its sightings with the frame's hint
    double rs_readout_s = 9.8e-3;       // DET_RS_READOUT_MS / 1000
    stack::StageConfig stack;           // DET_V3_STACKED_RIGID: gate 9 as one rigid object (stack_stage.hpp); default off
    std::optional<pc::Config> pose_cov; // --gate-map-pose-cov (flight_client/pose_uncertainty.py): each sighting carries its covariance
};

// rolling_shutter.MotionHint: the airframe's motion at the frame's capture time, BODY frame (fwd,
// right, down) -- the parent's MotionHintSource (onboard/seqlib/motion_hint.py) makes it
struct MotionHint {
    double omega_body[3] = {0.0, 0.0, 0.0};   // rad/s, bias-corrected, the readout window's mean
    double v_body[3] = {0.0, 0.0, 0.0};       // m/s, the CG's velocity at t_cap
};

// map_fusion.Sighting.from_observation's fields (t_cap, frame and det are the caller's)
struct SightingOut {
    double pos[3] = {0.0, 0.0, 0.0};
    bool has_normal = false;
    double normal[3] = {0.0, 0.0, 0.0};
    bool range_trusted = false;
    bool has_sigma = false;             // a finite range_sigma_m
    double range_sigma = 0.0;
    double reproj_px = 0.0;             // NaN: none
    double area_px = 0.0;
    std::string method;
    bool opening_center = false;
    double bbox[4] = {0.0, 0.0, 0.0, 0.0};   // the row's box (x1, y1, x2, y2), the stack stage's "on the stack" test
    // A measured covariance (else the fusion keeps its fixed model): body frame, m^2, row-major, and the normal's
    // sigma (rad; NaN for a bearing). Two writers, one field (merge of stacked-gate-nine-rigid-model and
    // pose-uncertainty-in-fusion, 2026-10-18): --gate-map-pose-cov's annotator (pose_cov.cpp) on every sighting, then
    // DET_V3_STACKED_RIGID's joint pose (stack_stage.cpp) on the stack's own sighting and every row it replaced,
    // overwriting the annotator's there.
    bool has_cov = false;
    double cov[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    double normal_sigma = std::numeric_limits<double>::quiet_NaN();
    std::string note;                    // a replaced row says what it had read
    // the judge's verdict as published (offline scorers: bd_arms treats a row freed by "ext_bg_behind" as not owning the frame)
    std::string verdict, verdict_reason;
    bool frees_frame = false;           // verdict_reason == "ext_bg_behind" (Sighting.msg frees_frame)
    bool pose_trusted = false;
    // (2026-11-21) the main net's rows: each corner's refinement outcome, 8 characters in slot order (inner TL TR BR BL, then outer):
    // '-' absent, 'r' the net's value (not attempted), 'R' refined, 'n' no edge found, 's' past the shift bar, 'f' the foreign-edge
    // abstain (net_refine.hpp). Empty on every other detector's rows.
    std::string corner_flags;
};

// map_fusion.Sighting.from_observation fields of one v2 observation (the frame driver's and the net stage's)
SightingOut v2_sighting_out(const V2Obs& o);

struct DriverFrame {
    std::vector<SightingOut> sightings; // the frame's published list, in observe_all's order
    FrameResult result;                 // everything behind it (the node's diagnostics, the tests)
    size_t n_candidates = 0;            // v2's GateCorners this frame
    stack::StageStats stack;            // what the stack stage did (cfg.stack.enabled)
    double detect_ms = 0.0, total_ms = 0.0;
    // wall ms of frame()'s other parts (diagnostics: v3_gsc_bench's per-stage table): the exposure normalisation (before
    // total_ms's clock starts), the judge, FrameV1pV2::frame (result.t_*_ms split it), the rolling-shutter move + covariance +
    // stack stage, and DET_V3_WARM_FALLBACK's second pass
    double expo_ms = 0.0, judge_ms = 0.0, frame_ms = 0.0, post_ms = 0.0, warm_ms = 0.0;
    double classical_wait_ms = 0.0;     // DriverConfig::classical_thread: how long v2 waited for the classical stage
    // v3_cuda on and V3's GPU module retired mid-run (a CUDA error: gpu::available() turned false): this frame ran its GPU stages
    // on the CPU. gpu_errors / gpu_run: the driver's count of such frames and how many in a row; gpu_error: the module's reason
    bool gpu_error = false;
    long gpu_errors = 0, gpu_run = 0;
    std::string gpu_error_msg;
    double expo_gain = 1.0;             // DET_V3_EXPOSURE_NORM's gain on this frame (1: the frame as captured)
    bool warm_ran = false;              // DET_V3_WARM_FALLBACK: the recoloured frame went through the second driver
    bool warm_used = false;             // ... and its range-trusted rows replaced a list with none
};

class FrameDriver {
public:
    explicit FrameDriver(DriverConfig cfg);
    ~FrameDriver();
    // One frame (BGR, CV_8UC3), in capture order. Throws what the stages throw (LinAlgError
    // from the partial solve): the caller counts it and goes on, as the worker does.
    // `hint` (DET_RS_CORRECT): the frame's motion; with cfg.rs_correct each published sighting is
    // moved to the capture time as gate_detector.GateDetector.rs_correct moves the worker's, then the
    // far bound again. nullptr, or the switch off: the frame's list as it always was.
    // `up` (--gate-upright level, upright.hpp): the frame's vertical at capture for every normal
    // test of the frame (the caller makes it from its attitude, aigp::upright_from_rp); nullptr = flown.
    // `up_level` (DET_V3_PARTIAL_LEVEL_MAX_TILT_DEG): the level frame at capture whatever --gate-upright is (the node's ESKF
    // roll / pitch, else the FC's), read by the partial fit's level test alone; nullptr = none.
    DriverFrame frame(const cv::Mat& img_bgr, const MotionHint* hint = nullptr, const aigp::Upright* up = nullptr,
                      const aigp::Upright* up_level = nullptr);
    int filter_k() const;
    int threads() const;
    // Profiling (v3_gsc_bench --prof 1): the classical core's own per-stage accumulators (gn::Core::prof, gn::ProfStage;
    // seconds, and counts from gn::P_FIRST_COUNT on), switched on for the cores built from now on. nullptr before the
    // first frame. Read between frames only (the classical lane is joined by then).
    void set_classical_prof(bool on);
    const double* classical_prof() const;
    const DriverConfig& config() const { return cfg_; }
    // frame_deadline_ms (native/common/frame_deadline.hpp): the next frame() call's cut time. It caps the observe budgets
    // (DET_V2_OBSERVE_BUDGET_MS and VIS_OBSERVE_BUDGET_MS: the earlier of budget and deadline stops the emission, the largest
    // candidate is always emitted); off (the default) leaves them exactly as flown. DET_V2_BUDGET_MS is thread CPU time inside the
    // segmentation and stays as it is. The warm fallback's driver gets the same cut time.
    void set_deadline(const aigp::dl::Deadline& d);

private:
    struct Cores;
    void build(int w, int h);
    DriverConfig cfg_;
    bool classical_prof_ = false;
    long gpu_errors_ = 0, gpu_run_ = 0;         // frames run with the GPU module retired mid-run (DriverFrame::gpu_error), all / in a row
    std::unique_ptr<Cores> c_;
    std::unique_ptr<pc::Annotator> annot_;      // cfg_.pose_cov
    std::unique_ptr<FrameDriver> warm_;         // DET_V3_WARM_FALLBACK: the same driver (its own cores and tracks), no fallback of its own
    aigp::dl::Deadline deadline_;               // set_deadline
};

}  // namespace gv2
