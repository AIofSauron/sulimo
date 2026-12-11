// rolling_shutter.hpp -- the rolling-shutter correction of a gate sighting, the C++ twin of
// flight_client/rolling_shutter.py (DET_RS_CORRECT; docs/architecture/vision.md "Rolling shutter").
//
// Row v of an image H rows tall is exposed at t_cap + ((v + 0.5) / H - 0.5) * readout (the middle
// row is t_cap, the top row first). A corner seen along the undistorted ray f at depth lam is, in the
// camera at t_cap, P = lam * exp([omega dt]x) f + v dt (OpenCV camera frame: omega the camera's
// angular rate, v its centre's velocity). The corrected corners are P through the same lens.
//
// Everything is the Python's arithmetic in the Python's order (cv::Rodrigues for the exponential,
// gv2::Cam for the lens, pose::polish for the solve), so the two are equal bit for bit where both
// link the same OpenCV (flight_client/test_rolling_shutter.py).
#pragma once

#include <vector>

#include <opencv2/core.hpp>

#include "gate_v2_core.hpp"

namespace gv2 {
namespace rs {

// py row_dt(v_px, img_h, readout_s)
double row_dt(double v_px, int img_h, double readout_s);

// py body_to_cv(vec_body, tilt_rad): body (fwd, right, down) -> OpenCV camera (right, down, optical)
cv::Vec3d body_to_cv(const cv::Vec3d& b, double tilt_rad);

// py camera_motion: the camera's rate and its CENTRE's velocity (v_body + omega x lever), OpenCV frame
void camera_motion(const cv::Vec3d& omega_body, const cv::Vec3d& v_body, double tilt_rad,
                   const cv::Vec3d& lever_body, cv::Vec3d& omega_cv, cv::Vec3d& v_cv);

// py _rot(omega_cv, dt): cv::Rodrigues(omega * dt)
cv::Matx33d rot(const cv::Vec3d& omega_cv, double dt);

// py row_rotations: per corner the normalised undistorted ray (x, y), its row time and exp(omega dt)
struct RowRot {
    std::vector<cv::Point2d> rays;
    std::vector<double> dts;
    std::vector<cv::Matx33d> dRs;
};
RowRot row_rotations(const Pts2d& uv, const Cam& cam, const cv::Vec3d& omega_cv, double readout_s);

// py project_moved: lam dR f + v dt (rotation only when depth == nullptr) through the lens
Pts2d project_moved(const Cam& cam, const RowRot& rr, const cv::Vec3d& v_cv, const std::vector<double>* depth);

// py correct_pixels
Pts2d correct_pixels(const Pts2d& uv, const Cam& cam, const cv::Vec3d& omega_cv, const cv::Vec3d& v_cv,
                     double readout_s, const std::vector<double>* depth);

// py pose_delta: (R_d, t_d), the camera-frame rigid motion the observation's pose is moved by
// (p -> R_d p + t_d, n -> R_d n). Identity when nothing moved.
void pose_delta(const std::vector<cv::Point3d>& obj, const Pts2d& uv, const cv::Vec3d& rvec,
                const cv::Vec3d& tvec, const Cam& cam, const cv::Vec3d& omega_cv, const cv::Vec3d& v_cv,
                double readout_s, int passes, cv::Matx33d& Rd, cv::Vec3d& td);

// py point_motion: a corner-less sighting moved as one point at its centre's row (has_center false:
// the row of p's own projection). Returns false (dR = I, q = p) when the row is unknown.
bool point_motion(const cv::Vec3d& p_cv, bool has_center, const cv::Point2d& center, const Cam& cam,
                  const cv::Vec3d& omega_cv, const cv::Vec3d& v_cv, double readout_s, cv::Matx33d& dR,
                  cv::Vec3d& q);

// py apply_rigid(Rd, td, p): R_d p + t_d (with_t false: rotation only)
cv::Vec3d apply_rigid(const cv::Matx33d& Rd, const cv::Vec3d& td, const cv::Vec3d& p, bool with_t);

}  // namespace rs
}  // namespace gv2
