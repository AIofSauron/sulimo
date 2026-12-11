// gsc_geom.cpp -- the camera, its undistorted cell grid and the face-ring cover (gsc_geom.py Camera, gsc_eval_e2c.py ring_cover).
#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>

#include <cmath>
#include <ctime>

#include "gsc.hpp"

namespace gsc {

const double FPX_GOLLUM = 1267.531247318257 * (1.0 / 3.0);     // gsc_geom.K_at(1 / 3)[0, 0] of gsc_geom.K1920

void k_at_third(const double K1[9], double K[9]) {
    const double scale = 1.0 / 3.0;
    for (int q = 0; q < 9; ++q) K[q] = K1[q];
    K[0] *= scale;
    K[4] *= scale;
    K[2] = (K[2] + 0.5) * scale - 0.5;
    K[5] = (K[5] + 0.5) * scale - 0.5;
}

Camera::Camera(const double K1920[9], const double dist5[5]) {
    k_at_third(K1920, K);
    for (int q = 0; q < 5; ++q) dist[q] = dist5[q];
    f = K[0];
    cv::Mat uv(GH * GW, 1, CV_64FC2);
    for (int j = 0; j < GH; ++j)
        for (int i = 0; i < GW; ++i) {
            cv::Vec2d& p = uv.at<cv::Vec2d>(j * GW + i, 0);
            p[0] = STRIDE * i + (STRIDE - 1) / 2.0;
            p[1] = STRIDE * j + (STRIDE - 1) / 2.0;
        }
    cv::Mat Km(3, 3, CV_64F, K), Dm(1, 5, CV_64F, dist), out;
    // cv2.undistortPointsIter(pts, K, dist, None, None, (COUNT | EPS, 50, 1e-12)): the C++ overload with a TermCriteria
    cv::undistortPoints(uv, out, Km, Dm, cv::noArray(), cv::noArray(),
                        cv::TermCriteria(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 50, 1e-12));
    grid_n.resize(2 * GH * GW);
    for (int q = 0; q < GH * GW; ++q) {
        const cv::Vec2d& p = out.at<cv::Vec2d>(q, 0);
        grid_n[2 * q] = p[0];
        grid_n[2 * q + 1] = p[1];
    }
}

void Camera::project(const double X[3], double uv[2]) const {
    const double z = std::fabs(X[2]) < 1e-9 ? 1e-9 : X[2];
    const double x = X[0] / z, y = X[1] / z;
    const double k1 = dist[0], k2 = dist[1], p1 = dist[2], p2 = dist[3], k3 = dist[4];
    const double r2 = x * x + y * y;
    // numpy float64 scalars: r2 ** 2 and r2 ** 3 are pow()
    const double rad = 1 + k1 * r2 + k2 * std::pow(r2, 2.0) + k3 * std::pow(r2, 3.0);
    const double dx = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x);
    const double dy = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y;
    uv[0] = K[0] * dx + K[2];
    uv[1] = K[4] * dy + K[5];
}

static inline bool in_ring(double x, double y) {
    const double ax = std::fabs(x), ay = std::fabs(y);
    return (ax <= HO) && (ay <= HO) && !((ax < HI) && (ay < HI));
}

std::vector<uint8_t> ring_cover(const Camera& cam, const Mat3& R, const Vec3& t_o) {
    const Vec3 nrm = R.col(2);
    Vec3 p0;
    for (int a = 0; a < 3; ++a) p0[a] = t_o[a] + (R(a, 0) * 0.0 + R(a, 1) * 0.0 + R(a, 2) * (-HD));
    const double np0 = nrm[0] * p0[0] + nrm[1] * p0[1] + nrm[2] * p0[2];
    std::vector<uint8_t> cov(GH * GW, 0);
    for (int q = 0; q < GH * GW; ++q) {
        const double dx = cam.grid_n[2 * q], dy = cam.grid_n[2 * q + 1];
        const double den = dx * nrm[0] + dy * nrm[1] + 1.0 * nrm[2];
        const double lam = std::fabs(den) > 1e-9 ? np0 / den : -1.0;
        if (!(lam > 0.2)) continue;
        const double X0 = lam * dx - t_o[0], X1 = lam * dy - t_o[1], X2 = lam * 1.0 - t_o[2];
        const double l0 = X0 * R(0, 0) + X1 * R(1, 0) + X2 * R(2, 0);
        const double l1 = X0 * R(0, 1) + X1 * R(1, 1) + X2 * R(2, 1);
        cov[q] = in_ring(l0, l1) ? 1 : 0;
    }
    return cov;
}

long long thread_cpu_ns() {
    timespec ts;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return static_cast<long long>(ts.tv_sec) * 1000000000LL + ts.tv_nsec;
}

double np_round(double x, int d) {
    const double f = std::pow(10.0, d);
    return std::nearbyint(x * f) / f;
}

Mat3 round_R(const Mat3& R) {
    Mat3 o;
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) o(a, b) = np_round(R(a, b), 7);
    return o;
}

Vec3 round_t(const Vec3& t) {
    Vec3 o;
    for (int a = 0; a < 3; ++a) o[a] = np_round(t[a], 6);
    return o;
}

}  // namespace gsc
