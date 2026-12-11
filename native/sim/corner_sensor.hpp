// The simulator's perfect-corner camera (2026-10-14, branch sim-racing-geometry-rungs): rung 2 of
// the sim racing-line ladder (diagnostics/2026-10-14_sim_racing_line_rungs/README.md). No picture
// is rendered. From the TRUE pose it projects the eight corners of every gate (the frame's outer
// square and its opening, on the frame's face toward the camera) through a drone's calibrated
// camera (K and the distortion at the detector's tap, the mount's tilt, the lens's lever arm),
// drops the corners outside the picture or behind a nearer gate's frame members, adds pixel
// noise, and hands the corners to the STACK'S OWN PnP: gn::Core::estimate_pose_solvepnp, the
// classical detector's IPPE_SQUARE + polish (native/detector/observe.cpp), on the outer square
// when all four of its corners are seen, else on the opening when its four are (the detector's
// regime 2, `+inner-solvepnp`, with its range sigma and its plausibility test). The pose then
// goes through the detector's own camera_pos_to_body / camera_to_body (the tilt, the lever arm)
// and the publish rules the flown classical path applies (the reprojection bound, the trusted
// range, the normal's tilt, the far bound at LOC_MAX_RANGE_M), and comes out as the sightings
// map_fusion takes.
//
// What it does NOT do, on purpose: detect (every corner in the picture is found, exactly where
// the noise puts it), the partial fits and the bearings the real detector also publishes for a
// gate cut by the picture's edge (here such a gate gives nothing), the stands, the drone's own
// plate, motion blur and the rolling shutter.
#pragma once

#include <array>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include <Eigen/Dense>
#include <Eigen/Geometry>

#include "detector/gate_core.hpp"
#include "sim/quad_plant.hpp"

namespace aigp {
namespace sim {

struct CornerCamera {
    // at the detector's tap (the calibration's numbers x tap / native width; the distortion is in
    // normalized coordinates and does not scale)
    double fx = 0, fy = 0, cx = 0, cy = 0;
    int width = 0, height = 0;
    std::vector<double> dist;               // k1 k2 p1 p2 k3 (OpenCV), empty: none
    double tilt_deg = 0.0;                  // up positive (camera_model.CAMERA_TILT_DEG)
    Vec3 offset_body{0.0, 0.0, 0.0};        // the lens from the CG, body FRD (camera_offset_body_m)
};

struct CornerSensorCfg {
    CornerCamera cam;
    double noise_px = 0.4;                  // per corner coordinate, at the tap
    double margin_px = 1.0;                 // a corner this close to the picture's edge is not seen
    bool occlusion = true;                  // nearer gates' members hide corners
    // the classical path's publish rules (gate_detector.GateDetector's instance values and the
    // module constants, as gn::Inst / gn::Config default them; LOC_MAX_RANGE_M for the far bound)
    double max_range_m = 180.0, max_reproj_px = 8.0, reliable_range_m = 80.0, range_trusted_min_px = 18.3;
    double max_normal_tilt_z = 0.45, inner_max_range_m = 12.0, inner_min_hole_frac = 0.45, det8_cov_safety = 3.5;
    double far_publish_max_range_m = 18.0;
    double view_max_range_m = 40.0;         // a gate further than this is not reported in the views
    // --gate-upright (flight_client/gate_upright.py): false = `body`, the flown |normal_body.z| test;
    // true = `level`, the normal against the world's vertical at the frame (the true attitude, the
    // same one the frame's level_rp carries to map_fusion)
    bool upright_level = false;
    // robustness hook (2026-10-14, branch robustness-to-mismodelled-dynamics; ours, simulator only): the camera
    // AS BUILT, when it is not the calibration `cam` the stack believes -- a mount pitched off its file value,
    // intrinsics or a lever arm off theirs. The corners are projected (and hidden, and ranged) through
    // `truth_cam`; the PnP and its camera-to-body conversion use `cam`, as the detector does with the file.
    // false (the default): one camera, the sensor before this hook bit for bit.
    bool has_truth_cam = false;
    CornerCamera truth_cam;
};

// One sighting, map_fusion.Sighting's fields
struct CornerSighting {
    int gate = -1;                          // index into the gate list
    Vec3 pos_body{0, 0, 0}, normal_body{0, 0, 0};
    bool has_normal = false, range_trusted = false, opening_center = true;
    double range_sigma_m = std::numeric_limits<double>::quiet_NaN();
    double reproj_px = 0.0, area_px = 0.0;
    std::string method;
};

// What the camera saw of one gate in one frame (the geometry report reads these)
struct GateView {
    int gate = -1;
    double range_m = 0.0;                   // lens to the opening's centre
    double u = 0.0, v = 0.0;                // the opening's centre in the picture (px at the tap; distorted)
    bool centre_in_image = false;
    double size_px = 0.0;                   // sqrt of the outer square's area in the picture (all four corners projected)
    double roll_deg = 0.0;                  // the gate's up direction in the picture against the picture's up, + clockwise
    double az_deg = 0.0, el_deg = 0.0;      // the centre's direction in the camera, + right / + down
    int n_outer = 0, n_inner = 0;           // corners in the picture and not hidden
    int n_hidden = 0;                       // corners in the picture but behind a nearer gate's member
    int used = 0;                           // 0 nothing, 1 the outer square's PnP, 2 the opening's
    int published = 0;                      // 0 no, 1 ranged, 2 bearing only (the far bound, an untrusted range)
};

struct CornerFrame {
    std::vector<CornerSighting> sightings;
    std::vector<GateView> views;
};

class CornerSensor {
   public:
    CornerSensor(CornerSensorCfg cfg, std::vector<Gate> gates, GateFrame frame);
    // the true pose: the CG in NED and the attitude FRD to NED
    CornerFrame measure(const Vec3& p, const Eigen::Quaterniond& q, std::mt19937& rng) const;
    // the projection alone, no noise (tests, the geometry report): false when behind the camera
    bool project(const Vec3& p, const Eigen::Quaterniond& q, const Vec3& x_world, double uv[2]) const;
    const CornerSensorCfg& config() const { return cfg_; }
    // the eight corners of gate i on the face toward a camera at `lens` (world): outer TL TR BR BL
    // then inner, in the gate's own frame order (not yet the picture's)
    std::array<Vec3, 8> corners_world(size_t i, const Vec3& lens) const;

   private:
    bool hidden(const Vec3& lens, const Vec3& corner, size_t own) const;
    CornerSensorCfg cfg_;
    std::vector<Gate> gates_;
    GateFrame frame_;
    gn::Core core_;
    // the camera the corners are projected through: cfg_.cam, or cfg_.truth_cam (has_truth_cam)
    const CornerCamera& proj_cam() const { return cfg_.has_truth_cam ? cfg_.truth_cam : cfg_.cam; }
    cv::Mat proj_K_, proj_dist_;
    bool proj_dist_active_ = false;
};

}  // namespace sim
}  // namespace aigp
