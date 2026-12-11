// stack_stage.hpp -- flight_client/gate_nine_stage.py in C++: the gate-9 rigid solver applied to one frame's
// published sightings (the FrameDriver's, after its rolling-shutter move).
//
// An accepted joint fit (a) adds ONE sighting for the stack (method "stack9+pnp", centred on the opening nearer the
// camera, with the pose covariance on it) and (b) replaces, in place, every range-trusted row of the list that sits on
// the stack and contradicts the joint pose: the row keeps its box, method and place and takes the pose of the opening
// its bearing points at. Rows that agree, rows of another gate and rows outside the stack's box are untouched.
#pragma once

#include <vector>

#include "frame_driver.hpp"
#include "gate_v2_core.hpp"
#include "stack_rigid.hpp"

namespace gv2 {
namespace stack {

constexpr double kBearingTolDeg = 4.0;
constexpr double kRangeWindowLo = 0.5, kRangeWindowHi = 2.0;
constexpr double kMinTolM = 0.35;
extern const char* const kMethod;   // "stack9+pnp"

// gate_nine_stage.corner_sets: the candidates with at least two finite corners
std::vector<CornerSet> corner_sets(const std::vector<GateCorners>& gcs);

// gate_nine_stage.apply. `up` null: the flown body test, so gravity is the body's down through the mount tilt
// (gate_upright.Upright((0, 0, 1), CAMERA_TILT)). Returns true when the frame had an accepted joint fit.
bool apply_stage(const StageConfig& cfg, const std::vector<GateCorners>& gcs, const cv::Matx33d& K, const cv::Mat& dist,
                 const aigp::Upright* up, const gn::Config& cc, double far_max_range_m, std::vector<SightingOut>& out,
                 StageStats& stats);

// The same on CornerSets already made (the binding's and the parity test's entry)
bool apply_stage_sets(const StageConfig& cfg, const std::vector<CornerSet>& sets, const cv::Matx33d& K, const cv::Mat& dist,
                      const aigp::Upright* up, const gn::Config& cc, double far_max_range_m, std::vector<SightingOut>& out,
                      StageStats& stats);

}  // namespace stack
}  // namespace gv2
