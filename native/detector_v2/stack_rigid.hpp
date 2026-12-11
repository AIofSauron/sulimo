// stack_rigid.hpp -- PQ1 gate 9 as ONE rigid object, in C++: flight_client/gate_nine_rigid.py function for
// function (the Python is the reference; flight_client/test_stack_rigid_native.py holds the two to each other).
//
// Gate 9 is two 2.69875 m frames stacked directly (course_map_pq1.json: 9b at 1.394 m, 9t at 4.093 m, one plane).
// When corners of BOTH frames are seen, one pose is fit to all of them. The model has 14 distinct points
// (stack frame: origin at 9b's opening centre, x right, y UP, z toward the camera); the candidates' own slot labels
// seed hypotheses only, every corner is assigned by geometry. Everything here is plain float64 loops over
// <= ~30 points, no state kept between calls, no globals mutated.
#pragma once

#include <array>
#include <limits>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace gv2 {
namespace stack {

constexpr double kOuter = 2.69875;
constexpr double kInner = 1.4986;
constexpr int kIds = 14;

struct Config {                              // gate_nine_rigid.StackConfig
    double sigma_quad = 1.0, sigma_line = 1.5, sigma_net = 1.5, sigma_other = 2.0;
    double unconfirmed_scale = 1.5;
    double huber_px = 2.0, outlier_sigma = 3.5;
    int max_drop = 3;
    int min_distinct = 5;
    int min_per_set = 2;
    int iters = 60;
    double max_rms_px = 1.6, max_max_px = 4.0, max_range_sigma_frac = 0.08;
    double tilt_max = 0.45, up_cos_min = 0.5, ambiguity_ratio = 1.5, x_overlap_min = 0.5, dedup_px = 2.5;
    double gate_px_fixed[3] = {6.0, 4.0, 2.5};
    double gate_frac[3] = {0.08, 0.04, 0.02};
    double pair_iou_max = 0.6;               // two candidates whose boxes overlap more than this are one frame seen twice: no pair seed
    int max_sets = 6;                        // the stage solves at most this many candidates (select_sets)
};

struct CornerSet {                           // gate_nine_rigid.CornerSet: one candidate's corners
    std::array<cv::Point2d, 8> uv8;          // DISTORTED pixels of the frame K describes, NaN absent
    std::array<int, 8> vis8{};
    std::array<std::string, 8> src8;
    double bbox[4] = {0.0, 0.0, 0.0, 0.0};
    CornerSet();
};

struct Fit {                                 // gate_nine_rigid.StackFit
    bool ok = false;
    std::string reason;
    cv::Matx33d R = cv::Matx33d::eye();      // stack frame -> camera (OpenCV)
    cv::Vec3d t;
    cv::Matx<double, 6, 6> cov6;             // [rotation (camera axes, left perturbation), translation], inflated
    double rms_px = std::numeric_limits<double>::quiet_NaN();
    double max_px = std::numeric_limits<double>::quiet_NaN();
    int n_obs = 0, n_used = 0, n_distinct = 0;
    std::vector<int> used_ids, obs_ids, obs_set;
    double chi2_scale = 1.0;
    double cost = std::numeric_limits<double>::infinity();
    double alt_cost = std::numeric_limits<double>::infinity();
    bool ambiguous = false;
    char anchor = 'b';
    double up_cos = std::numeric_limits<double>::quiet_NaN();
    double tilt = std::numeric_limits<double>::quiet_NaN();
    int n_sets_used = 0;
    int n_relabelled = 0;
    bool has_pose = false;                   // Python: tvec is not None

    cv::Vec3d centre_cam(char frame) const;
    cv::Matx33d centre_cov(char frame) const;
    double range_sigma(char frame) const;
    cv::Vec3d normal_cam() const;
    double normal_sigma_rad() const;
};

struct Found {                               // gate_nine_rigid.find_stack's (fit, reason)
    Fit fit;
    std::string reason;
    bool accepted = false;
};

// The accepted joint fit of this frame's candidates, or the fit with the reason it failed. `dist`: the
// distortion of the frame K describes (empty: none). `down_cv`: the world's down in the OpenCV camera frame
// (nullptr: the camera's own +y).
Found find_stack(const std::vector<CornerSet>& sets, const cv::Matx33d& K, const cv::Mat& dist, const cv::Vec3d* down_cv,
                 const Config& cfg);

// gate_nine_rigid.select_sets: indices (original order) of at most cfg.max_sets candidates worth solving
std::vector<size_t> select_sets(const std::vector<CornerSet>& sets, const Config& cfg);

// The stage around the solver (stack_stage.hpp): switches, the solver's bars, and what it did to a frame
struct StageConfig {
    bool enabled = false;                    // DET_V3_STACKED_RIGID (default OFF)
    bool suppress = true;                    // DET_V3_STACKED_RIGID_SUPPRESS: replace the rows the joint pose contradicts
    Config solver;
};
struct StageStats {
    int fits = 0, replaced = 0, agreeing = 0;
    std::string reason;                      // why the frame had no accepted joint fit ("" when it had one)
};

// The 14 model points and each frame's slot -> id table (the Python's MODEL_PTS, SLOT_ID)
const std::array<cv::Vec3d, kIds>& model_points();
const std::array<int, 8>& slot_ids(char frame);

}  // namespace stack
}  // namespace gv2
