// rolling_shutter.cpp -- see rolling_shutter.hpp. Each function names the Python it reproduces
// (flight_client/rolling_shutter.py).
#include "rolling_shutter.hpp"

#include <cmath>

#include <opencv2/calib3d.hpp>

#include "corners_pose.hpp"

namespace gv2 {
namespace rs {

double row_dt(double v_px, int img_h, double readout_s) {
    // py: ((float(v_px) + 0.5) / float(img_h) - 0.5) * float(readout_s)
    return ((v_px + 0.5) / static_cast<double>(img_h) - 0.5) * readout_s;
}

cv::Vec3d body_to_cv(const cv::Vec3d& b, double tilt_rad) {
    const double ct = std::cos(tilt_rad), st = std::sin(tilt_rad);
    const double mx = ct * b[0] - st * b[2], my = b[1], mz = st * b[0] + ct * b[2];
    return cv::Vec3d(my, mz, mx);
}

void camera_motion(const cv::Vec3d& w, const cv::Vec3d& vb, double tilt_rad, const cv::Vec3d& r,
                   cv::Vec3d& omega_cv, cv::Vec3d& v_cv) {
    const cv::Vec3d vc(vb[0] + (w[1] * r[2] - w[2] * r[1]), vb[1] + (w[2] * r[0] - w[0] * r[2]),
                       vb[2] + (w[0] * r[1] - w[1] * r[0]));
    omega_cv = body_to_cv(w, tilt_rad);
    v_cv = body_to_cv(vc, tilt_rad);
}

cv::Matx33d rot(const cv::Vec3d& w, double dt) {
    // py: cv2.Rodrigues(np.array([[w0 dt], [w1 dt], [w2 dt]]))
    cv::Mat rv(3, 1, CV_64F);
    rv.at<double>(0) = w[0] * dt;
    rv.at<double>(1) = w[1] * dt;
    rv.at<double>(2) = w[2] * dt;
    cv::Mat R;
    cv::Rodrigues(rv, R);
    cv::Matx33d out;
    for (int i = 0; i < 3; i++)
        for (int k = 0; k < 3; k++) out(i, k) = R.at<double>(i, k);
    return out;
}

RowRot row_rotations(const Pts2d& uv, const Cam& cam, const cv::Vec3d& omega_cv, double readout_s) {
    RowRot rr;
    Pts2d ideal;
    cam.undistort(uv, ideal);
    const double fx = cam.K(0, 0), fy = cam.K(1, 1), cx = cam.K(0, 2), cy = cam.K(1, 2);
    rr.rays.reserve(uv.size());
    rr.dts.reserve(uv.size());
    rr.dRs.reserve(uv.size());
    for (size_t j = 0; j < uv.size(); j++) {
        rr.rays.emplace_back((ideal[j].x - cx) / fx, (ideal[j].y - cy) / fy);
        const double dt = row_dt(uv[j].y, cam.h, readout_s);
        rr.dts.push_back(dt);
        rr.dRs.push_back(rot(omega_cv, dt));
    }
    return rr;
}

Pts2d project_moved(const Cam& cam, const RowRot& rr, const cv::Vec3d& v, const std::vector<double>* depth) {
    const double fx = cam.K(0, 0), fy = cam.K(1, 1), cx = cam.K(0, 2), cy = cam.K(1, 2);
    Pts2d ideal(rr.rays.size());
    for (size_t j = 0; j < rr.rays.size(); j++) {
        const cv::Matx33d& R = rr.dRs[j];
        const double dt = rr.dts[j], x = rr.rays[j].x, y = rr.rays[j].y;
        double p0 = R(0, 0) * x + R(0, 1) * y + R(0, 2);
        double p1 = R(1, 0) * x + R(1, 1) * y + R(1, 2);
        double p2 = R(2, 0) * x + R(2, 1) * y + R(2, 2);
        if (depth) {
            const double lam = (*depth)[j];
            p0 = lam * p0 + v[0] * dt;
            p1 = lam * p1 + v[1] * dt;
            p2 = lam * p2 + v[2] * dt;
        }
        ideal[j] = cv::Point2d(fx * (p0 / p2) + cx, fy * (p1 / p2) + cy);
    }
    Pts2d out;
    cam.redistort(ideal, out);
    return out;
}

Pts2d correct_pixels(const Pts2d& uv, const Cam& cam, const cv::Vec3d& omega_cv, const cv::Vec3d& v_cv,
                     double readout_s, const std::vector<double>* depth) {
    return project_moved(cam, row_rotations(uv, cam, omega_cv, readout_s), v_cv, depth);
}

namespace {

// py _depths: lam_j = Y_z / (dR_j f_j)_z, Y = R X + t
std::vector<double> depths(const std::vector<cv::Point3d>& obj, const cv::Vec3d& rvec, const cv::Vec3d& tvec,
                           const RowRot& rr) {
    cv::Mat Rm;
    cv::Rodrigues(cv::Mat(rvec), Rm);
    std::vector<double> out(rr.rays.size());
    for (size_t j = 0; j < rr.rays.size(); j++) {
        const cv::Point3d& X = obj[j];
        const double yz = (Rm.at<double>(2, 0) * X.x + Rm.at<double>(2, 1) * X.y + Rm.at<double>(2, 2) * X.z) + tvec[2];
        const cv::Matx33d& D = rr.dRs[j];
        const double fz = D(2, 0) * rr.rays[j].x + D(2, 1) * rr.rays[j].y + D(2, 2);
        out[j] = yz / fz;
    }
    return out;
}

bool finite_pts(const Pts2d& p) {
    for (const cv::Point2d& q : p)
        if (!std::isfinite(q.x) || !std::isfinite(q.y)) return false;
    return true;
}

}  // namespace

void pose_delta(const std::vector<cv::Point3d>& obj, const Pts2d& uv, const cv::Vec3d& rvec,
                const cv::Vec3d& tvec, const Cam& cam, const cv::Vec3d& omega_cv, const cv::Vec3d& v_cv,
                double readout_s, int passes, cv::Matx33d& Rd, cv::Vec3d& td) {
    const RowRot rr = row_rotations(uv, cam, omega_cv, readout_s);
    // py: the base -- the same corners through the lens round trip with no motion
    RowRot rr0 = rr;
    for (cv::Matx33d& m : rr0.dRs) m = cv::Matx33d::eye();
    const Pts2d uv_rt = project_moved(cam, rr0, cv::Vec3d(0.0, 0.0, 0.0), nullptr);
    cv::Vec3d rv_b = rvec, tv_b = tvec;
    pose::polish(obj, uv_rt, rv_b, tv_b, cam);
    cv::Vec3d rv = rvec, tv = tvec;
    for (int k = 0; k < passes; k++) {
        const std::vector<double> lam = depths(obj, rv, tv, rr);
        const Pts2d uv_c = project_moved(cam, rr, v_cv, &lam);
        if (!finite_pts(uv_c)) break;
        pose::polish(obj, uv_c, rv, tv, cam);
    }
    // py _compose_delta
    cv::Mat Rbm, Rcm;
    cv::Rodrigues(cv::Mat(rv_b), Rbm);
    cv::Rodrigues(cv::Mat(rv), Rcm);
    auto Rb = [&](int i, int k) { return Rbm.at<double>(i, k); };
    auto Rc = [&](int i, int k) { return Rcm.at<double>(i, k); };
    for (int i = 0; i < 3; i++)
        for (int k = 0; k < 3; k++) Rd(i, k) = (Rc(i, 0) * Rb(k, 0) + Rc(i, 1) * Rb(k, 1)) + Rc(i, 2) * Rb(k, 2);
    for (int i = 0; i < 3; i++) td[i] = tv[i] - ((Rd(i, 0) * tv_b[0] + Rd(i, 1) * tv_b[1]) + Rd(i, 2) * tv_b[2]);
}

bool point_motion(const cv::Vec3d& p, bool has_center, const cv::Point2d& center, const Cam& cam,
                  const cv::Vec3d& omega_cv, const cv::Vec3d& v_cv, double readout_s, cv::Matx33d& dR,
                  cv::Vec3d& q) {
    double v_row;
    if (has_center && std::isfinite(center.x) && std::isfinite(center.y)) {
        v_row = center.y;
    } else if (p[2] > 0.0) {
        Pts2d ideal{cv::Point2d(cam.K(0, 0) * (p[0] / p[2]) + cam.K(0, 2), cam.K(1, 1) * (p[1] / p[2]) + cam.K(1, 2))};
        Pts2d d;
        cam.redistort(ideal, d);
        v_row = d[0].y;
    } else {
        dR = cv::Matx33d::eye();
        q = p;
        return false;
    }
    const double dt = row_dt(v_row, cam.h, readout_s);
    dR = rot(omega_cv, dt);
    for (int i = 0; i < 3; i++) q[i] = (dR(i, 0) * p[0] + dR(i, 1) * p[1] + dR(i, 2) * p[2]) + v_cv[i] * dt;
    return true;
}

cv::Vec3d apply_rigid(const cv::Matx33d& Rd, const cv::Vec3d& td, const cv::Vec3d& p, bool with_t) {
    cv::Vec3d o;
    for (int i = 0; i < 3; i++) {
        const double s = Rd(i, 0) * p[0] + Rd(i, 1) * p[1] + Rd(i, 2) * p[2];
        o[i] = with_t ? s + td[i] : s;
    }
    return o;
}

}  // namespace rs
}  // namespace gv2
