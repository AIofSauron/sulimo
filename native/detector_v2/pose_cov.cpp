// pose_cov.cpp -- see pose_cov.hpp. A line-for-line port of flight_client/pose_uncertainty.py (seed_pose, polish_pose,
// pose_covariance, PoseUncertainty.for_observation / _partial_cov / _to_body): same constants, same order of operations where
// the order is visible, the same OpenCV calls (projectPoints with its Jacobian, Rodrigues). What differs is the linear algebra
// (numpy's LAPACK against the plain elimination below), which is why the parity is a tolerance, not bit for bit.
#include "pose_cov.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include <opencv2/calib3d.hpp>

namespace gv2 {
namespace pc {

namespace {

constexpr int kSlots = 8;
const double kNaN = std::numeric_limits<double>::quiet_NaN();

using Vec = std::vector<double>;

// A (n x n, row-major) X = B (n x m): Gaussian elimination, partial pivoting. false when singular.
bool solve(Vec A, int n, Vec B, int m, Vec& X) {
    for (int c = 0; c < n; c++) {
        int p = c;
        for (int r = c + 1; r < n; r++)
            if (std::fabs(A[static_cast<size_t>(r * n + c)]) > std::fabs(A[static_cast<size_t>(p * n + c)])) p = r;
        if (A[static_cast<size_t>(p * n + c)] == 0.0) return false;
        if (p != c) {
            for (int k = 0; k < n; k++) std::swap(A[static_cast<size_t>(c * n + k)], A[static_cast<size_t>(p * n + k)]);
            for (int k = 0; k < m; k++) std::swap(B[static_cast<size_t>(c * m + k)], B[static_cast<size_t>(p * m + k)]);
        }
        for (int r = c + 1; r < n; r++) {
            const double f = A[static_cast<size_t>(r * n + c)] / A[static_cast<size_t>(c * n + c)];
            if (f == 0.0) continue;
            for (int k = c; k < n; k++) A[static_cast<size_t>(r * n + k)] -= f * A[static_cast<size_t>(c * n + k)];
            for (int k = 0; k < m; k++) B[static_cast<size_t>(r * m + k)] -= f * B[static_cast<size_t>(c * m + k)];
        }
    }
    X.assign(static_cast<size_t>(n * m), 0.0);
    for (int k = 0; k < m; k++)
        for (int r = n - 1; r >= 0; r--) {
            double s = B[static_cast<size_t>(r * m + k)];
            for (int j = r + 1; j < n; j++) s -= A[static_cast<size_t>(r * n + j)] * X[static_cast<size_t>(j * m + k)];
            X[static_cast<size_t>(r * m + k)] = s / A[static_cast<size_t>(r * n + r)];
        }
    return true;
}

bool inverse(const Vec& A, int n, Vec& Inv) {
    Vec I(static_cast<size_t>(n * n), 0.0);
    for (int i = 0; i < n; i++) I[static_cast<size_t>(i * n + i)] = 1.0;
    return solve(A, n, I, n, Inv);
}

struct Fit {
    cv::Vec3d rv, tv;
    Vec Si;                // 2n x 2n information
    Vec r;                 // 2n residual
    Vec J;                 // 2n x 6
    int n = 0;
};

// cv2.projectPoints(obj, rv, tv, K, dist) -> (2n,) projection, (2n x 6) Jacobian [d/drvec | d/dtvec]
void project(const std::vector<cv::Point3d>& obj, const cv::Vec3d& rv, const cv::Vec3d& tv, const Config& c, Vec& proj, Vec* J) {
    std::vector<cv::Point2d> p;
    cv::Mat jac;
    cv::Mat rvm(3, 1, CV_64F), tvm(3, 1, CV_64F);
    for (int i = 0; i < 3; i++) {
        rvm.at<double>(i) = rv[i];
        tvm.at<double>(i) = tv[i];
    }
    cv::Mat dist = c.dist.empty() ? cv::Mat() : c.dist;
    if (J)
        cv::projectPoints(obj, rvm, tvm, cv::Mat(c.K), dist, p, jac);
    else
        cv::projectPoints(obj, rvm, tvm, cv::Mat(c.K), dist, p);
    proj.resize(obj.size() * 2);
    for (size_t i = 0; i < obj.size(); i++) {
        proj[2 * i] = p[i].x;
        proj[2 * i + 1] = p[i].y;
    }
    if (J) {
        J->resize(obj.size() * 12);
        for (int i = 0; i < jac.rows; i++)
            for (int j = 0; j < 6; j++) (*J)[static_cast<size_t>(i * 6 + j)] = jac.at<double>(i, j);
    }
}

cv::Vec3d cross(const cv::Vec3d& a, const cv::Vec3d& b) {
    return cv::Vec3d(a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]);
}

// seed_pose: t from the published position; rotation with the published normal as its local z, the free angle about it
// from a 5-degree scan for the lowest reprojection error
cv::Vec3d seed_rvec(const std::vector<cv::Point3d>& obj, const Vec& img, const cv::Vec3d& pos_cv, const cv::Vec3d& normal_cv,
                    const Config& c) {
    cv::Vec3d n = normal_cv * (1.0 / cv::norm(normal_cv));
    cv::Vec3d a = cross(n, cv::Vec3d(0.0, 1.0, 0.0));
    if (cv::norm(a) < 1e-6) a = cross(n, cv::Vec3d(1.0, 0.0, 0.0));
    a = a * (1.0 / cv::norm(a));
    const cv::Vec3d b = cross(n, a);
    bool have = false;
    double best_e = std::numeric_limits<double>::infinity();
    cv::Vec3d best(0.0, 0.0, 0.0);
    Vec proj;
    for (int deg = 0; deg < 360; deg += 5) {
        const double al = deg * (M_PI / 180.0);
        const cv::Vec3d y = std::cos(al) * a + std::sin(al) * b;
        const cv::Vec3d x = cross(y, n);
        cv::Matx33d R(x[0], y[0], n[0], x[1], y[1], n[1], x[2], y[2], n[2]);
        cv::Vec3d rv;
        cv::Rodrigues(R, rv);
        project(obj, rv, pos_cv, c, proj, nullptr);
        double e = 0.0;
        for (size_t i = 0; i < proj.size(); i++) e += (proj[i] - img[i]) * (proj[i] - img[i]);
        if (std::isfinite(e) && e < best_e) {
            best_e = e;
            best = rv;
            have = true;
        }
    }
    return have ? best : cv::Vec3d(0.0, 0.0, 0.0);
}

// r' Si r
double quad(const Vec& Si, const Vec& r, int m) {
    double s = 0.0;
    for (int i = 0; i < m; i++) {
        double t = 0.0;
        for (int j = 0; j < m; j++) t += Si[static_cast<size_t>(i * m + j)] * r[static_cast<size_t>(j)];
        s += r[static_cast<size_t>(i)] * t;
    }
    return s;
}

// A = J' Si J (6 x 6), g = J' Si r
void normal_equations(const Vec& Si, const Vec& J, const Vec& r, int m, Vec& A, Vec& g) {
    Vec SiJ(static_cast<size_t>(m * 6), 0.0), Sir(static_cast<size_t>(m), 0.0);
    A.assign(36, 0.0);
    g.assign(6, 0.0);
    for (int i = 0; i < m; i++) {
        for (int k = 0; k < 6; k++) {
            double s = 0.0;
            for (int j = 0; j < m; j++) s += Si[static_cast<size_t>(i * m + j)] * J[static_cast<size_t>(j * 6 + k)];
            SiJ[static_cast<size_t>(i * 6 + k)] = s;
        }
        double s = 0.0;
        for (int j = 0; j < m; j++) s += Si[static_cast<size_t>(i * m + j)] * r[static_cast<size_t>(j)];
        Sir[static_cast<size_t>(i)] = s;
    }
    for (int a = 0; a < 6; a++) {
        for (int b = 0; b < 6; b++) {
            double s = 0.0;
            for (int i = 0; i < m; i++) s += J[static_cast<size_t>(i * 6 + a)] * SiJ[static_cast<size_t>(i * 6 + b)];
            A[static_cast<size_t>(a * 6 + b)] = s;
        }
        double s = 0.0;
        for (int i = 0; i < m; i++) s += J[static_cast<size_t>(i * 6 + a)] * Sir[static_cast<size_t>(i)];
        g[static_cast<size_t>(a)] = s;
    }
}

// polish_pose: weighted Levenberg-Marquardt from (rv, tv); S = diag(sig^2 per coordinate) + cm_var shared
bool polish(const std::vector<cv::Point3d>& obj, const Vec& img, const Vec& sig, cv::Vec3d rv, cv::Vec3d tv, const Config& c,
            double cm_var, int iters, Fit& out) {
    const int n = static_cast<int>(obj.size());
    const int m = 2 * n;
    Vec S(static_cast<size_t>(m * m), 0.0), Si;
    for (int i = 0; i < n; i++) {
        S[static_cast<size_t>((2 * i) * m + 2 * i)] = sig[static_cast<size_t>(i)] * sig[static_cast<size_t>(i)];
        S[static_cast<size_t>((2 * i + 1) * m + 2 * i + 1)] = sig[static_cast<size_t>(i)] * sig[static_cast<size_t>(i)];
    }
    if (cm_var > 0.0)
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                for (int k = 0; k < 2; k++) S[static_cast<size_t>((2 * i + k) * m + 2 * j + k)] += cm_var;
    if (cm_var > 0.0) {
        if (!inverse(S, m, Si)) return false;
    } else {
        Si.assign(static_cast<size_t>(m * m), 0.0);
        for (int i = 0; i < m; i++) Si[static_cast<size_t>(i * m + i)] = 1.0 / S[static_cast<size_t>(i * m + i)];
    }
    Vec proj, J, r(static_cast<size_t>(m));
    project(obj, rv, tv, c, proj, &J);
    for (int i = 0; i < m; i++) r[static_cast<size_t>(i)] = img[static_cast<size_t>(i)] - proj[static_cast<size_t>(i)];
    double cost = quad(Si, r, m);
    double lam = 1e-3;
    for (int it = 0; it < iters; it++) {
        Vec A, g;
        normal_equations(Si, J, r, m, A, g);
        Vec Al = A;
        for (int a = 0; a < 6; a++)
            Al[static_cast<size_t>(a * 6 + a)] = A[static_cast<size_t>(a * 6 + a)] + lam * (A[static_cast<size_t>(a * 6 + a)] + 1e-12);
        Vec step;
        if (!solve(Al, 6, g, 1, step)) return false;
        const cv::Vec3d rv2(rv[0] + step[0], rv[1] + step[1], rv[2] + step[2]);
        const cv::Vec3d tv2(tv[0] + step[3], tv[1] + step[4], tv[2] + step[5]);
        if (tv2[2] <= 0.1) {
            lam *= 10.0;
            continue;
        }
        Vec proj2, J2, r2(static_cast<size_t>(m));
        project(obj, rv2, tv2, c, proj2, &J2);
        for (int i = 0; i < m; i++) r2[static_cast<size_t>(i)] = img[static_cast<size_t>(i)] - proj2[static_cast<size_t>(i)];
        const double c2 = quad(Si, r2, m);
        if (c2 < cost) {
            rv = rv2;
            tv = tv2;
            J = J2;
            r = r2;
            cost = c2;
            lam = std::max(lam * 0.3, 1e-9);
            double mx = 0.0;
            for (double s : step) mx = std::max(mx, std::fabs(s));
            if (mx < 1e-12) break;
        } else {
            lam *= 10.0;
            if (lam > 1e8) break;
        }
    }
    // the damped steps stop where the COST stops falling; finish with undamped Gauss-Newton steps taken on the gradient, near the
    // optimum only (pose_uncertainty.polish_pose: the end point is then the minimiser itself, the same in both implementations)
    for (int it = 0; it < 10; it++) {
        Vec A, g, step;
        normal_equations(Si, J, r, m, A, g);
        if (!solve(A, 6, g, 1, step)) break;
        double mx = 0.0;
        bool fin = true;
        for (double s : step) {
            fin = fin && std::isfinite(s);
            mx = std::max(mx, std::fabs(s));
        }
        if (!fin || mx > 1e-3) break;
        const cv::Vec3d rv2(rv[0] + step[0], rv[1] + step[1], rv[2] + step[2]);
        const cv::Vec3d tv2(tv[0] + step[3], tv[1] + step[4], tv[2] + step[5]);
        if (tv2[2] <= 0.1) break;
        Vec proj2, J2, r2(static_cast<size_t>(m));
        project(obj, rv2, tv2, c, proj2, &J2);
        for (int i = 0; i < m; i++) r2[static_cast<size_t>(i)] = img[static_cast<size_t>(i)] - proj2[static_cast<size_t>(i)];
        rv = rv2;
        tv = tv2;
        J = J2;
        r = r2;
        if (mx < 1e-13) break;
    }
    out.rv = rv;
    out.tv = tv;
    out.Si = std::move(Si);
    out.r = std::move(r);
    out.J = std::move(J);
    out.n = n;
    return true;
}

// the mean of the four edge lengths of a quad, summed in order
double side_of(const double q[4][2]) {
    double s = 0.0;
    for (int i = 0; i < 4; i++) {
        const int j = (i + 1) % 4;
        const double dx = q[i][0] - q[j][0], dy = q[i][1] - q[j][1];
        s += std::sqrt(dx * dx + dy * dy);
    }
    return s / 4.0;
}

bool contains(const std::string& s, const char* t) { return s.find(t) != std::string::npos; }

}  // namespace

Annotator::Annotator(Config cfg) : cfg_(std::move(cfg)) {
    const double i = cfg_.inner_half_m, o = cfg_.outer_half_m;
    for (double h : {i, o}) {
        obj8_.emplace_back(-h, h, 0.0);
        obj8_.emplace_back(h, h, 0.0);
        obj8_.emplace_back(h, -h, 0.0);
        obj8_.emplace_back(-h, -h, 0.0);
    }
}

Output Annotator::annotate(const Input& in) const {
    Output out;
    const Config& c = cfg_;
    if (!in.range_trusted) {
        // a bearing-only row with no PnP range behind it (pose_uncertainty.BearingNoise / _bearing_cov)
        if (!c.bearing || contains(in.method, "solvepnp") || contains(in.method, "+pnp") || !std::isfinite(in.pos[0]) ||
            !std::isfinite(in.pos[1]) || !std::isfinite(in.pos[2])) {
            out.reason = "no fix";
            return out;
        }
        const double pc[3] = {in.pos[0] - c.offset[0], in.pos[1] - c.offset[1], in.pos[2] - c.offset[2]};
        const double r = std::sqrt(pc[0] * pc[0] + pc[1] * pc[1] + pc[2] * pc[2]);
        if (r < 1e-6) {
            out.reason = "no fix";
            return out;
        }
        const double u[3] = {pc[0] / r, pc[1] / r, pc[2] / r};
        const double s = std::hypot(c.bearing->near_sigma_m, c.bearing->range_frac * r);
        const double a2 = c.bearing->along_sigma_m * c.bearing->along_sigma_m;
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) out.cov[3 * i + j] = s * s * ((i == j ? 1.0 : 0.0) - u[i] * u[j]) + a2 * u[i] * u[j];
        out.normal_sigma = std::numeric_limits<double>::quiet_NaN();
        out.sigma_range_m = c.bearing->along_sigma_m;
        out.ok = true;
        out.reason = "ok";
        return out;
    }
    if (!in.has_normal) {
        out.reason = "no fix";
        return out;
    }
    const double fs = c.frame_scale;
    const double ct = std::cos(c.tilt_rad), st = std::sin(c.tilt_rad);
    // cam_to_body(): module camera (fwd, right, down) -> body
    const double c2b[3][3] = {{ct, 0.0, st}, {0.0, 1.0, 0.0}, {-st, 0.0, ct}};
    // ---- the corners: _corners
    std::vector<int> slots;
    Vec img;                                              // 2 per slot
    if (in.has_uv8) {
        for (int k = 0; k < kSlots; k++)
            if (std::isfinite(in.uv8[2 * k]) && std::isfinite(in.uv8[2 * k + 1])) slots.push_back(k);
        if (static_cast<int>(slots.size()) >= c.min_corners) {
            for (int k : slots) {
                img.push_back(in.uv8[2 * k]);
                img.push_back(in.uv8[2 * k + 1]);
            }
        } else {
            slots.clear();
        }
    }
    if (slots.empty() && in.has_c4) {
        bool fin = true;
        for (int i = 0; i < 8; i++) fin = fin && std::isfinite(in.c4[i]);
        if (fin) {
            const bool inner = contains(in.method, "+inner-solvepnp");
            for (int i = 0; i < 4; i++) {
                slots.push_back((inner ? 0 : 4) + i);
                img.push_back(in.c4[2 * i]);
                img.push_back(in.c4[2 * i + 1]);
            }
        }
    }
    if (slots.empty()) {
        // _partial_cov
        if (!c.partial || !contains(in.method, "partial") || !in.has_partial_sigma || !std::isfinite(in.partial_sigma)) {
            out.reason = "no corners";
            return out;
        }
        double pc[3] = {in.pos[0] - c.offset[0], in.pos[1] - c.offset[1], in.pos[2] - c.offset[2]};
        const double r = std::sqrt(pc[0] * pc[0] + pc[1] * pc[1] + pc[2] * pc[2]);
        if (r < 1e-6) {
            out.reason = "no corners";
            return out;
        }
        const double s_r = std::hypot(in.partial_sigma, c.partial->bias_frac * r);
        const double s_t = r * (c.partial->across_px * fs) / c.K(0, 0);
        const double u[3] = {pc[0] / std::max(r, 1e-9), pc[1] / std::max(r, 1e-9), pc[2] / std::max(r, 1e-9)};
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                out.cov[3 * i + j] = (i == j ? s_t * s_t : 0.0) + u[i] * u[j] * (s_r * s_r - s_t * s_t);
        out.normal_sigma = c.partial->normal_sigma_deg * (M_PI / 180.0);
        out.sigma_range_m = s_r;
        out.ok = true;
        out.reason = "ok";
        return out;
    }
    // ---- the noise: kind, features, sigma per corner
    const bool is_net = in.method.rfind("v2+net", 0) == 0 || in.has_conf8;
    const bool is_v2 = in.method.rfind("v2", 0) == 0;
    const std::optional<NoiseModel>& model = is_net ? c.net : (is_v2 ? c.v2 : c.classical);
    if (!model) {
        out.reason = "no model";
        return out;
    }
    bool present[kSlots] = {false};
    for (int k : slots) present[k] = true;
    // size: the gate's apparent side (native px)
    double pts = kNaN;
    bool have_pts = false;
    if (in.has_uv8) {
        const int los[2] = {4, 0};
        for (int lo : los) {
            bool fin = true;
            double q[4][2];
            for (int i = 0; i < 4; i++) {
                q[i][0] = in.uv8[2 * (lo + i)];
                q[i][1] = in.uv8[2 * (lo + i) + 1];
                fin = fin && std::isfinite(q[i][0]) && std::isfinite(q[i][1]);
            }
            if (fin) {
                const double side = side_of(q);
                pts = lo == 4 ? side : side / (c.inner_half_m / c.outer_half_m);
                have_pts = true;
                break;
            }
        }
    }
    if (!have_pts && in.has_c4) {
        double q[4][2];
        for (int i = 0; i < 4; i++) {
            q[i][0] = in.c4[2 * i];
            q[i][1] = in.c4[2 * i + 1];
        }
        const double side = side_of(q);
        pts = !contains(in.method, "+inner-solvepnp") ? side : side / (c.inner_half_m / c.outer_half_m);
        have_pts = true;
    }
    if (!have_pts) pts = std::sqrt(std::max(in.area_px, 1.0));
    const double size_px = pts / fs;
    const double res = std::isfinite(in.reproj_px) ? in.reproj_px / fs : 0.0;
    const NoiseModel& M = *model;
    Vec sig8(kSlots);
    if (!M.net) {
        const double blur = 0.0;                          // no blur estimate on the board's path (NaN -> 0)
        const double s = std::sqrt(M.floor_px * M.floor_px + (M.size_frac * size_px) * (M.size_frac * size_px) +
                                   (M.blur_gain * blur) * (M.blur_gain * blur) + (M.resid_gain * res) * (M.resid_gain * res));
        for (int k = 0; k < kSlots; k++) sig8[static_cast<size_t>(k)] = s;
        for (int k = 0; k < 4; k++) sig8[static_cast<size_t>(k)] *= M.inner_scale;
        if (!(present[4] || present[5] || present[6] || present[7]))
            for (int k = 0; k < kSlots; k++) sig8[static_cast<size_t>(k)] *= M.inner_only_scale;
    } else {
        for (int k = 0; k < kSlots; k++) {
            double conf = M.conf_missing;
            if (in.has_conf8 && std::isfinite(in.conf8[k])) conf = std::min(std::max(in.conf8[k], 0.0), 1.0);
            const double g = M.conf_gain_px * (1.0 - conf);
            sig8[static_cast<size_t>(k)] = std::sqrt(M.floor_px * M.floor_px + (M.size_frac * size_px) * (M.size_frac * size_px) +
                                                     g * g + (M.resid_gain * res) * (M.resid_gain * res));
        }
        for (int k = 0; k < 4; k++) sig8[static_cast<size_t>(k)] *= M.inner_scale;
    }
    if (in.has_scale8)
        for (int k = 0; k < kSlots; k++)
            if (std::isfinite(in.scale8[k]) && in.scale8[k] > 0.0) sig8[static_cast<size_t>(k)] *= in.scale8[k];
    Vec sig;
    for (int k : slots) sig.push_back(sig8[static_cast<size_t>(k)] * fs);
    const double cm_var = (M.common_mode_px * fs) * (M.common_mode_px * fs);
    // ---- the published pose -> the OpenCV camera frame
    double pm[3], nm[3];
    for (int i = 0; i < 3; i++) {
        pm[i] = c2b[0][i] * (in.pos[0] - c.offset[0]) + c2b[1][i] * (in.pos[1] - c.offset[1]) + c2b[2][i] * (in.pos[2] - c.offset[2]);
        nm[i] = c2b[0][i] * in.normal[0] + c2b[1][i] * in.normal[1] + c2b[2][i] * in.normal[2];
    }
    // _MOD_TO_CV: cv = (mod_y, mod_z, mod_x)
    const cv::Vec3d pos_cv(pm[1], pm[2], pm[0]), nrm_cv(nm[1], nm[2], nm[0]);
    if (pos_cv[2] <= 0.1) {
        out.reason = "behind";
        return out;
    }
    std::vector<cv::Point3d> obj;
    for (int k : slots) obj.push_back(obj8_[static_cast<size_t>(k)]);
    const cv::Vec3d rv0 = seed_rvec(obj, img, pos_cv, nrm_cv, c);
    Fit f;
    if (!polish(obj, img, sig, rv0, pos_cv, c, cm_var, 20, f)) {
        out.reason = "singular";
        return out;
    }
    const double rng = cv::norm(f.tv);
    const double gap = cv::norm(f.tv - pos_cv);
    const int n = f.n;
    out.n_pts = n;
    out.fit_gap_m = gap;
    if (gap > c.max_gap_frac * rng) {
        out.reason = "refit_gap";
        return out;
    }
    const int m = 2 * n;
    const double chi2 = quad(f.Si, f.r, m);
    const double dof = std::max(2 * n - 6, 0);
    const double infl = std::max(1.0, (chi2 + c.birge_prior_dof) / (dof + c.birge_prior_dof));
    // pose_covariance: (J' Si J + Pi)^-1, Pi the weak prior (1 rad, max(5, 2 range) m)
    Vec SiJ(static_cast<size_t>(m * 6)), A(36);
    for (int i = 0; i < m; i++)
        for (int k = 0; k < 6; k++) {
            double s = 0.0;
            for (int j = 0; j < m; j++) s += f.Si[static_cast<size_t>(i * m + j)] * f.J[static_cast<size_t>(j * 6 + k)];
            SiJ[static_cast<size_t>(i * 6 + k)] = s;
        }
    const double pt = std::max(5.0, 2.0 * rng);
    for (int a = 0; a < 6; a++)
        for (int b = 0; b < 6; b++) {
            double s = 0.0;
            for (int i = 0; i < m; i++) s += f.J[static_cast<size_t>(i * 6 + a)] * SiJ[static_cast<size_t>(i * 6 + b)];
            if (a == b) s += a < 3 ? 1.0 : 1.0 / (pt * pt);
            A[static_cast<size_t>(a * 6 + b)] = s;
        }
    Vec cov6;
    if (!inverse(A, 6, cov6)) {
        out.reason = "singular";
        return out;
    }
    for (double& v : cov6) v *= infl;
    // _to_body: M = c2b @ MOD_TO_CV.T; Ct = M cov_t M'
    const double MOD_T[3][3] = {{0, 0, 1}, {1, 0, 0}, {0, 1, 0}};      // _MOD_TO_CV.T
    double Mm[3][3];
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            double s = 0.0;
            for (int k = 0; k < 3; k++) s += c2b[i][k] * MOD_T[k][j];
            Mm[i][j] = s;
        }
    double MC[3][3], Ct[3][3];
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            double s = 0.0;
            for (int k = 0; k < 3; k++) s += Mm[i][k] * cov6[static_cast<size_t>((3 + k) * 6 + 3 + j)];
            MC[i][j] = s;
        }
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            double s = 0.0;
            for (int k = 0; k < 3; k++) s += MC[i][k] * Mm[j][k];
            Ct[i][j] = s;
        }
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) out.cov[3 * i + j] = 0.5 * (Ct[i][j] + Ct[j][i]);
    // the normal: column 2 of R(rvec); its first-order dependence on rvec is the Rodrigues Jacobian's rows 2, 5, 8 (transposed)
    cv::Mat R, jac;
    cv::Rodrigues(cv::Mat(f.rv), R, jac);
    const int idx[3] = {2, 5, 8};
    double Jn[3][3];
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) Jn[i][j] = jac.rows == 3 ? jac.at<double>(j, idx[i]) : jac.at<double>(idx[i], j);
    double tr = 0.0;                                      // trace(Jn cov_r Jn')
    for (int i = 0; i < 3; i++)
        for (int a = 0; a < 3; a++)
            for (int b = 0; b < 3; b++) tr += Jn[i][a] * cov6[static_cast<size_t>(a * 6 + b)] * Jn[i][b];
    out.normal_sigma = std::sqrt(std::max(tr / 2.0, 0.0));
    // sigma along the ray
    double u[3];
    for (int i = 0; i < 3; i++) u[i] = Mm[i][0] * f.tv[0] + Mm[i][1] * f.tv[1] + Mm[i][2] * f.tv[2];
    const double un = std::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
    double q = 0.0;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) q += (u[i] / un) * Ct[i][j] * (u[j] / un);
    out.sigma_range_m = std::sqrt(std::max(q, 0.0));
    out.inflate = infl;
    out.ok = true;
    out.reason = "ok";
    return out;
}

}  // namespace pc
}  // namespace gv2
