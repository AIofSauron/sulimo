// pose_cov.hpp -- the per-fix pose covariance (flight_client/pose_uncertainty.py, the Python reference this is held to by
// flight_client/test_pose_cov_native.py): a published fix's corners -> per-corner sigma -> a weighted Levenberg-Marquardt re-fit
// from the published pose -> Sigma = (J' S^-1 J + prior)^-1, Birge-ratio inflated -> the gate centre's 3 x 3 body-frame
// covariance and the normal's tilt sigma. A partial fit (no corners) takes the detector's own range sigma plus the measured
// systematic term. Default off: the driver annotates only when its configuration has a `pose_cov` section.
#pragma once

#include <array>
#include <optional>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace gv2 {
namespace pc {

// one corner-noise model (pose_uncertainty.ClassicalCornerNoise / NetCornerNoise); `net` selects the score term
struct NoiseModel {
    bool net = false;
    double floor_px = 0.0, size_frac = 0.0, blur_gain = 0.0, resid_gain = 0.0, common_mode_px = 0.0;
    double inner_scale = 1.0, inner_only_scale = 1.0;     // inner_only_scale: classical only
    double conf_gain_px = 0.0, conf_missing = 0.5;        // net only
};

struct PartialModel {
    double across_px = 0.0, bias_frac = 0.0, normal_sigma_deg = 0.0;
};

struct BearingModel {
    double near_sigma_m = 1.05, range_frac = 0.06, along_sigma_m = 50.0;
};

struct Config {
    cv::Matx33d K;
    cv::Mat dist;                               // empty: none
    double tilt_rad = 0.0;
    double offset[3] = {0.0, 0.0, 0.0};         // the camera's lever arm, body fwd/right/down
    double frame_scale = 1.0;                   // working width / the calibration's native width
    double outer_half_m = 0.0, inner_half_m = 0.0;
    double birge_prior_dof = 4.0;
    int min_corners = 3;
    double max_gap_frac = 0.35;
    std::optional<NoiseModel> classical, v2, net;
    std::optional<PartialModel> partial;
    std::optional<BearingModel> bearing;
};

// what one observation offers (the GateObservation fields the Python annotator reads)
struct Input {
    bool has_uv8 = false;
    double uv8[16];                             // 8 x 2, working px, NaN where absent (slots 0-3 inner, 4-7 outer)
    bool has_c4 = false;
    double c4[8];                               // 4 x 2, TL TR BR BL
    std::string method;
    bool range_trusted = false, has_normal = false;
    double pos[3] = {0, 0, 0}, normal[3] = {0, 0, 0};
    double reproj_px = 0.0;                     // NaN: none
    double area_px = 0.0;
    bool has_partial_sigma = false;
    double partial_sigma = 0.0;
    bool has_conf8 = false;
    double conf8[8];
    // (2026-11-21, net_refine) a factor on each corner's sigma from the noise model (the net stage: refined / raw measured noise
    // on the corners it refined, 1 elsewhere); false: none (every sigma as modelled)
    bool has_scale8 = false;
    double scale8[8];
};

struct Output {
    bool ok = false;                            // false: none (the fusion keeps its fixed model)
    std::string reason;                         // "ok", "refit_gap", or why not
    double cov[9] = {0};                        // row-major, body frame
    double normal_sigma = 0.0;
    double sigma_range_m = 0.0;
    int n_pts = 0;
    double inflate = 1.0, fit_gap_m = 0.0;
};

class Annotator {
public:
    explicit Annotator(Config cfg);
    Output annotate(const Input& in) const;     // const and thread-safe
    const Config& config() const { return cfg_; }

private:
    Config cfg_;
    std::vector<cv::Point3d> obj8_;
};

}  // namespace pc
}  // namespace gv2
