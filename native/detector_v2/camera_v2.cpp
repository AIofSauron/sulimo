// gate_corners_v2._Cam (py :158-193): undistort / redistort bound to the CALLER's K and
// dist. The Python is gate_detector.py:181 and :1645 re-derived against the caller's
// intrinsics; K and dist arrive from camera_model.load_calibration on the Python side and
// are passed to the constructor -- nothing here reads a JSON file.
#include <cmath>

#include <opencv2/calib3d.hpp>

#include "corners_pose_fast.hpp"
#include "gate_v2_core.hpp"

namespace gv2 {

Cam::Cam(const cv::Matx33d& K_, const cv::Mat& dist_, int w_, int h_) : K(K_), w(w_), h(h_) {
    // py: d = None if dist is None else np.asarray(dist, np.float64).reshape(1, -1)
    //     self.dist = d if (d is not None and np.any(d)) else None
    if (dist_.empty()) return;
    cv::Mat d;
    dist_.convertTo(d, CV_64F);
    d = d.reshape(1, 1);
    bool any = false;
    for (int i = 0; i < d.cols; i++) {
        // np.any is "not equal to zero"; NaN != 0 is true in numpy and in C++ alike.
        if (d.at<double>(0, i) != 0.0) {
            any = true;
            break;
        }
    }
    if (any) dist = d.clone();
}

void Cam::undistort(const Pts2d& in, Pts2d& out) const {
    out = in;
    if (!has_dist() || in.empty()) return;
    // v3_fast(): cv::undistortPoints' arithmetic (five fixed-point iterations, then P = K) point by point, without its
    // cv::Mat round trip (corners_pose_fast.hpp); the same "inside" rule
    pose::fastsq::CamModel fm;
    if (v3_fast_solve() && pose::fastsq::cam_model(*this, fm)) {
        const double xlo = -static_cast<double>(w), xhi = 2.0 * static_cast<double>(w);
        const double ylo = -static_cast<double>(h), yhi = 2.0 * static_cast<double>(h);
        for (size_t i = 0; i < in.size(); i++) {
            const cv::Point2d& p = in[i];
            if (!(p.x >= xlo && p.x <= xhi && p.y >= ylo && p.y <= yhi)) continue;
            double x, y;
            pose::fastsq::undistort_point(fm, p.x, p.y, x, y);
            const double xx = K(0, 0) * x + K(0, 1) * y + K(0, 2);
            const double yy = K(1, 0) * x + K(1, 1) * y + K(1, 2);
            const double ww = 1. / (K(2, 0) * x + K(2, 1) * y + K(2, 2));
            out[i] = cv::Point2d(xx * ww, yy * ww);
        }
        return;
    }
    // py: inside = ((p[:,0] >= -w) & (p[:,0] <= 2*w) & (p[:,1] >= -h) & (p[:,1] <= 2*h))
    // A NaN point compares false on every one of those, so it is never "inside" and is
    // returned unchanged -- which is what the Python does with it.
    const double xlo = -static_cast<double>(w), xhi = 2.0 * static_cast<double>(w);
    const double ylo = -static_cast<double>(h), yhi = 2.0 * static_cast<double>(h);
    std::vector<int> idx;
    idx.reserve(in.size());
    for (size_t i = 0; i < in.size(); i++) {
        const cv::Point2d& p = in[i];
        if (p.x >= xlo && p.x <= xhi && p.y >= ylo && p.y <= yhi) idx.push_back(static_cast<int>(i));
    }
    if (idx.empty()) return;                     // py: if not inside.any(): return p
    cv::Mat src(static_cast<int>(idx.size()), 1, CV_64FC2);
    for (size_t k = 0; k < idx.size(); k++) {
        const cv::Point2d& p = in[static_cast<size_t>(idx[k])];
        src.at<cv::Vec2d>(static_cast<int>(k), 0) = cv::Vec2d(p.x, p.y);
    }
    cv::Mat Km(3, 3, CV_64F);
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 3; c++) Km.at<double>(r, c) = K(r, c);
    cv::Mat dst;
    // py: cv2.undistortPoints(p[inside].reshape(-1,1,2), self.K, self.dist, P=self.K)
    cv::undistortPoints(src, dst, Km, dist, cv::noArray(), Km);
    dst = dst.reshape(2, static_cast<int>(idx.size()));
    for (size_t k = 0; k < idx.size(); k++) {
        const cv::Vec2d& q = dst.at<cv::Vec2d>(static_cast<int>(k), 0);
        out[static_cast<size_t>(idx[k])] = cv::Point2d(q[0], q[1]);
    }
}

void Cam::redistort(const Pts2d& in, Pts2d& out) const {
    out = in;
    if (!has_dist() || in.empty()) return;
    // v3_fast(): cv::projectPoints of (xn, yn, 1) at the identity pose, point by point (corners_pose_fast.hpp)
    pose::fastsq::CamModel fm;
    if (v3_fast_solve() && pose::fastsq::cam_model(*this, fm)) {
        const double zero[3] = {0.0, 0.0, 0.0};
        for (size_t i = 0; i < in.size(); i++) {
            const double X[1][3] = {{(in[i].x - K(0, 2)) / K(0, 0), (in[i].y - K(1, 2)) / K(1, 1), 1.0}};
            double q[1][2];
            pose::fastsq::project(fm, X, 1, zero, zero, q);
            out[i] = cv::Point2d(q[0][0], q[0][1]);
        }
        return;
    }
    // py: xn = (p[:,0] - K[0,2]) / K[0,0];  yn = (p[:,1] - K[1,2]) / K[1,1]
    //     obj = np.stack([xn, yn, ones], 1);  cv2.projectPoints(obj, zeros(3), zeros(3), K, dist)
    const int n = static_cast<int>(in.size());
    cv::Mat obj(n, 1, CV_64FC3);
    for (int i = 0; i < n; i++) {
        const double xn = (in[static_cast<size_t>(i)].x - K(0, 2)) / K(0, 0);
        const double yn = (in[static_cast<size_t>(i)].y - K(1, 2)) / K(1, 1);
        obj.at<cv::Vec3d>(i, 0) = cv::Vec3d(xn, yn, 1.0);
    }
    cv::Mat Km(3, 3, CV_64F);
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 3; c++) Km.at<double>(r, c) = K(r, c);
    cv::Mat rvec = cv::Mat::zeros(3, 1, CV_64F), tvec = cv::Mat::zeros(3, 1, CV_64F);
    cv::Mat proj;
    cv::projectPoints(obj, rvec, tvec, Km, dist, proj);
    proj = proj.reshape(2, n);
    for (int i = 0; i < n; i++) {
        const cv::Vec2d& q = proj.at<cv::Vec2d>(i, 0);
        out[static_cast<size_t>(i)] = cv::Point2d(q[0], q[1]);
    }
}

Pts2d Cam::undistort(const Pts2d& in) const {
    Pts2d out;
    undistort(in, out);
    return out;
}

Pts2d Cam::redistort(const Pts2d& in) const {
    Pts2d out;
    redistort(in, out);
    return out;
}

cv::Point2d Cam::undistort1(const cv::Point2d& p) const {
    Pts2d in(1, p), out;
    undistort(in, out);
    return out[0];
}

cv::Point2d Cam::redistort1(const cv::Point2d& p) const {
    Pts2d in(1, p), out;
    redistort(in, out);
    return out[0];
}

}  // namespace gv2
