// aux_post.cpp -- the out-of-frame (amodal) head's pre- and post-processing in C++, for flight_client/aux_heads.py
// (AmodalCorners uses these when _gate_net_native has them, its numpy code otherwise; the numbers are the same:
// flight_client/test_aux_heads.py compares them). Both are line-for-line ports:
//   prep_canvas   the tap -> the 640 x 384 canvas the graph takes (cv::resize INTER_AREA to the picture, grey canvas,
//                 BGR -> RGB, float / 255), aux_heads.AmodalCorners.preprocess
//   solve_pose    tools/amodal_corners/pose.solve through tools/amodal_corners/camera.GateCamera.unproject (whatever camera
//                 aux_heads passes: in flight the drone's calibration at the tap, aux_heads.DroneCamera; its distortion
//                 continued linearly beyond r_lim): planar IPPE on the corners in use, the model plane
//                 moved to the camera's side, the weighted Levenberg-Marquardt refine, the Gauss-Newton covariance and the
//                 normal's sigma, aux_heads.solve_pose.
// Python spends ~8 ms in one solve (~100 small numpy / cv2 calls); this is the same arithmetic without the interpreter.
#include "aux_post.hpp"

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

#include <cmath>
#include <limits>

namespace gnet {

namespace {

const double kInner = 1.4986, kOuter = 2.69875, kDepthHalf = 0.05;

void model_pt(int i, double z, double* p) {
    const double hi = kInner / 2.0, ho = kOuter / 2.0;
    static const double sx[8] = {-1, 1, 1, -1, -1, 1, 1, -1}, sy[8] = {-1, -1, 1, 1, -1, -1, 1, 1};
    const double h = i < 4 ? hi : ho;
    p[0] = sx[i] * h;
    p[1] = sy[i] * h;
    p[2] = z;
}

struct Cam {
    const AmodalCamera& c;
    void poly(double x, double y, double& xd, double& yd) const {
        const double k1 = c.dist[0], k2 = c.dist[1], p1 = c.dist[2], p2 = c.dist[3], k3 = c.dist[4];
        const double r2 = x * x + y * y;
        const double rad = 1 + k1 * r2 + k2 * r2 * r2 + k3 * std::pow(r2, 3);
        xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x);
        yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y;
    }
    void undistort_poly(double xd0, double yd0, double& x, double& y) const {
        const double k1 = c.dist[0], k2 = c.dist[1], p1 = c.dist[2], p2 = c.dist[3], k3 = c.dist[4];
        x = xd0;
        y = yd0;
        for (int it = 0; it < 40; ++it) {
            const double r2 = x * x + y * y;
            const double rad = 1 + k1 * r2 + k2 * r2 * r2 + k3 * std::pow(r2, 3);
            const double drad = k1 + 2 * k2 * r2 + 3 * k3 * r2 * r2;
            double px, py;
            poly(x, y, px, py);
            const double f0 = px - xd0, f1 = py - yd0;
            const double a = rad + 2 * x * x * drad + 2 * p1 * y + 6 * p2 * x;
            const double b = 2 * x * y * drad + 2 * p1 * x + 2 * p2 * y;
            const double d = rad + 2 * y * y * drad + 6 * p1 * y + 2 * p2 * x;
            const double det = a * d - b * b;
            const double nx = x - (d * f0 - b * f1) / det, ny = y - (-b * f0 + a * f1) / det;
            x = nx;
            y = ny;
        }
    }
    void undistort(double xd, double yd, double& x, double& y) const {
        const double k1 = c.dist[0], k2 = c.dist[1], k3 = c.dist[4];
        const double rd = std::sqrt(xd * xd + yd * yd);
        const double rl = c.r_lim, rl2 = rl * rl;
        const double rad_l = 1 + k1 * rl2 + k2 * rl2 * rl2 + k3 * std::pow(rl2, 3);
        const double drad_l = k1 + 2 * k2 * std::pow(rl, 2) + 3 * k3 * std::pow(rl, 4);
        const double slope = rad_l + 2 * rl * rl * drad_l;
        const double r_d_l = rl * rad_l;
        if (rd <= r_d_l) {
            undistort_poly(xd, yd, x, y);
        } else {
            const double s = (rl + (rd - r_d_l) / slope) / rd;
            x = xd * s;
            y = yd * s;
        }
    }
    void unproject(double u, double v, double& x, double& y) const {
        const double uu = (u + 0.5) / c.scale - 0.5, vv = (v + 0.5) / c.scale - 0.5;
        undistort((uu - c.K[2]) / c.K[0], (vv - c.K[5]) / c.K[4], x, y);
    }
};

// residuals (2N) of the pinhole projection (identity K, no distortion), and optionally the 2N x 6 Jacobian
void project(const cv::Mat& pts3, const cv::Mat& rvec, const cv::Mat& tvec, const cv::Mat& xy, cv::Mat& res, cv::Mat* jac6) {
    cv::Mat proj, jac;
    const cv::Mat eye = cv::Mat::eye(3, 3, CV_64F);
    if (jac6) {
        cv::projectPoints(pts3, rvec, tvec, eye, cv::noArray(), proj, jac);
        *jac6 = jac.colRange(0, 6).clone();
    } else {
        cv::projectPoints(pts3, rvec, tvec, eye, cv::noArray(), proj);
    }
    res = proj.reshape(1, pts3.rows * 2) - xy.reshape(1, pts3.rows * 2);
}

double wcost(const cv::Mat& pts3, const cv::Mat& rv, const cv::Mat& tv, const cv::Mat& xy, const cv::Mat& wr) {
    cv::Mat r;
    project(pts3, rv, tv, xy, r, nullptr);
    r = r.mul(wr);
    return r.dot(r);
}

void refine(cv::Mat& rvec, cv::Mat& tvec, const cv::Mat& pts3, const cv::Mat& xy, const cv::Mat& wr) {
    double lam = 1e-3;
    double c = wcost(pts3, rvec, tvec, xy, wr);
    for (int it = 0; it < 15; ++it) {
        cv::Mat r, J;
        project(pts3, rvec, tvec, xy, r, &J);
        J = J.mul(cv::repeat(wr, 1, 6));
        r = r.mul(wr);
        cv::Mat H = J.t() * J;
        cv::Mat A = H.clone();
        for (int i = 0; i < 6; ++i) A.at<double>(i, i) = H.at<double>(i, i) + lam * (H.at<double>(i, i) + 1e-9);
        cv::Mat step;
        cv::solve(A, -(J.t() * r), step, cv::DECOMP_LU);
        cv::Mat rv2 = rvec + step.rowRange(0, 3), tv2 = tvec + step.rowRange(3, 6);
        const double c2 = wcost(pts3, rv2, tv2, xy, wr);
        if (c2 < c) {
            rvec = rv2;
            tvec = tv2;
            c = c2;
            lam *= 0.3;
            if (cv::norm(step) < 1e-9) break;
        } else {
            lam *= 10.0;
        }
    }
}

}  // namespace

bool amodal_solve_pose(const AmodalCamera& cam, const double* uv, const bool* use_in, const double* sigma_px, AmodalPose& out) {
    Cam C{cam};
    int idx[8], n = 0;
    for (int i = 0; i < 8; ++i)
        if (use_in[i] && std::isfinite(uv[2 * i]) && std::isfinite(uv[2 * i + 1])) idx[n++] = i;
    if (n < 4) return false;
    cv::Mat xy(n, 2, CV_64F), pts3(n, 3, CV_64F), w(n, 1, CV_64F);
    const double f = cam.K[0] * cam.scale;
    for (int k = 0; k < n; ++k) {
        C.unproject(uv[2 * idx[k]], uv[2 * idx[k] + 1], xy.at<double>(k, 0), xy.at<double>(k, 1));
        w.at<double>(k) = sigma_px ? 1.0 / std::max(sigma_px[idx[k]] / f, 1e-4) : 1.0;
    }
    cv::Mat wr(2 * n, 1, CV_64F);
    for (int k = 0; k < n; ++k) wr.at<double>(2 * k) = wr.at<double>(2 * k + 1) = w.at<double>(k);
    bool have = false;
    cv::Mat bR, brv, btv, bpts;
    for (int side = 0; side < 2; ++side) {
        if (side == 1 && !have) break;
        double z = 0.0;
        if (side == 1) {
            const double nt = bR.at<double>(0, 2) * btv.at<double>(0) + bR.at<double>(1, 2) * btv.at<double>(1) +
                              bR.at<double>(2, 2) * btv.at<double>(2);
            z = nt > 0 ? -kDepthHalf : kDepthHalf;
        }
        for (int k = 0; k < n; ++k) model_pt(idx[k], z, pts3.ptr<double>(k));
        std::vector<cv::Mat> rvecs, tvecs;
        int ns = 0;
        try {
            ns = cv::solvePnPGeneric(pts3, xy.reshape(2, n), cv::Mat::eye(3, 3, CV_64F), cv::noArray(), rvecs, tvecs, false,
                                     cv::SOLVEPNP_IPPE);
        } catch (const cv::Exception&) {
            return false;
        }
        if (ns == 0) return false;
        int kb = 0;
        double eb = std::numeric_limits<double>::infinity();
        for (int s = 0; s < ns; ++s) {
            cv::Mat r;
            project(pts3, rvecs[s], tvecs[s], xy, r, nullptr);
            const double e = r.dot(r) / (2.0 * n);
            if (e < eb) {
                eb = e;
                kb = s;
            }
        }
        cv::Mat rv = rvecs[kb].clone(), tv = tvecs[kb].clone();
        rv.convertTo(rv, CV_64F);
        tv.convertTo(tv, CV_64F);
        rv = rv.reshape(1, 3);
        tv = tv.reshape(1, 3);
        refine(rv, tv, pts3, xy, wr);
        cv::Rodrigues(rv, bR);
        brv = rv;
        btv = tv;
        bpts = pts3.clone();
        have = true;
    }
    for (int i = 0; i < 3; ++i)
        if (!std::isfinite(btv.at<double>(i))) return false;
    if (btv.at<double>(2) <= 0) return false;
    cv::Mat r, J;
    project(bpts, brv, btv, xy, r, &J);
    J = J.mul(cv::repeat(wr, 1, 6));
    cv::Mat JtJ = J.t() * J + 1e-12 * cv::Mat::eye(6, 6, CV_64F);
    cv::Mat cov;
    if (cv::invert(JtJ, cov, cv::DECOMP_LU) == 0) cov = cv::Mat(6, 6, CV_64F, cv::Scalar(std::numeric_limits<double>::infinity()));
    r = r.mul(wr);
    out.rms_norm = std::sqrt(r.dot(r) / (2.0 * n));
    // the normal's covariance: Rodrigues by finite differences, J_n cov_rot J_n^T
    cv::Mat Jn(3, 3, CV_64F);
    for (int i = 0; i < 3; ++i) {
        cv::Mat rv = brv.clone(), Ri;
        rv.at<double>(i) += 1e-6;
        cv::Rodrigues(rv, Ri);
        for (int j = 0; j < 3; ++j) Jn.at<double>(j, i) = (Ri.at<double>(j, 2) - bR.at<double>(j, 2)) / 1e-6;
    }
    cv::Mat cov_n = Jn * cov(cv::Rect(0, 0, 3, 3)) * Jn.t();
    const double tr = (cov_n.at<double>(0, 0) + cov_n.at<double>(1, 1) + cov_n.at<double>(2, 2)) / 2.0;
    out.cov_n_deg = std::sqrt(std::max(tr, 0.0)) * (180.0 / M_PI);
    for (int i = 0; i < 3; ++i) {
        out.t[i] = btv.at<double>(i);
        for (int j = 0; j < 3; ++j) {
            out.R[3 * i + j] = bR.at<double>(i, j);
            out.cov_t[3 * i + j] = cov.at<double>(3 + i, 3 + j);
        }
    }
    out.n = n;
    return true;
}

void amodal_prep(const cv::Mat& tap, int pic_w, int pic_h, int canvas_w, int canvas_h, int y0, int pad, float* out) {
    cv::Mat small;
    if (tap.cols != pic_w || tap.rows != pic_h)
        cv::resize(tap, small, cv::Size(pic_w, pic_h), 0, 0, cv::INTER_AREA);
    else
        small = tap;
    const size_t plane = static_cast<size_t>(canvas_w) * canvas_h;
    const float padv = static_cast<float>(pad) / 255.0f;
    for (int y = 0; y < canvas_h; ++y) {
        const int sy = y - y0;
        const uint8_t* row = (sy >= 0 && sy < pic_h) ? small.ptr<uint8_t>(sy) : nullptr;
        float* R = out + static_cast<size_t>(y) * canvas_w;
        float* G = R + plane;
        float* B = G + plane;
        for (int x = 0; x < canvas_w; ++x) {
            if (row && x < pic_w) {
                R[x] = static_cast<float>(row[3 * x + 2]) / 255.0f;
                G[x] = static_cast<float>(row[3 * x + 1]) / 255.0f;
                B[x] = static_cast<float>(row[3 * x]) / 255.0f;
            } else {
                R[x] = G[x] = B[x] = padv;
            }
        }
    }
}

}  // namespace gnet
