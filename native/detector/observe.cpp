// The observe() cascade: gate_detector.quad_corners_from_contour, estimate_pose_solvepnp,
// refine_quad_edges, _inner_opening_corners, the near-field (nf) regime, backproject_bbox,
// GateDetector._observe_impl / observe, and partial_lines + fit_line_robust.
#include <algorithm>
#include <cmath>
#include <climits>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>

#include <dlfcn.h>

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

#include "gate_core.hpp"
#include "npcompat.hpp"

namespace gn {

namespace {
const double kInf = std::numeric_limits<double>::infinity();
const double kNaN = std::numeric_limits<double>::quiet_NaN();

// Python's int(round(x)) for a float: round half to even.
inline long py_round(double x) { return static_cast<long>(std::nearbyint(x)); }

// _order_quad_tl_tr_br_bl: argmin(u+v), argmax(u-v), argmax(u+v), argmin(u-v) (first index
// on ties, as numpy); None when a vertex wins twice.
bool order_quad(const double p[8], double out[8]) {
    double s[4], d[4];
    for (int i = 0; i < 4; i++) {
        s[i] = 0.0;
        s[i] += p[2 * i];
        s[i] += p[2 * i + 1];
        d[i] = p[2 * i] - p[2 * i + 1];
    }
    auto argmin = [](const double* v) { int k = 0; for (int i = 1; i < 4; i++) if (v[i] < v[k]) k = i; return k; };
    auto argmax = [](const double* v) { int k = 0; for (int i = 1; i < 4; i++) if (v[i] > v[k]) k = i; return k; };
    int idx[4] = {argmin(s), argmax(d), argmax(s), argmin(d)};
    for (int i = 0; i < 4; i++)
        for (int j = i + 1; j < 4; j++)
            if (idx[i] == idx[j]) return false;
    for (int i = 0; i < 4; i++) {
        out[2 * i] = p[2 * idx[i]];
        out[2 * i + 1] = p[2 * idx[i] + 1];
    }
    return true;
}

// LAPACK dgesdd, the routine numpy.linalg.svd calls: taken from the liblapack.so.3 numpy
// links (already loaded once numpy.linalg is imported) so the TLS direction is numpy's to the
// bit. Without it the closed form below is used (an ulp or two off, the sign irrelevant).
typedef void (*dgesdd_fn)(const char*, const int*, const int*, double*, const int*, double*, double*, const int*,
                          double*, const int*, double*, const int*, int*, int*);
dgesdd_fn lapack_dgesdd() {
    static dgesdd_fn f = []() -> dgesdd_fn {
        const char* names[] = {"liblapack.so.3", "liblapack.so"};
        for (const char* nm : names) {
            void* h = dlopen(nm, RTLD_NOW | RTLD_NOLOAD);
            if (!h) h = dlopen(nm, RTLD_NOW | RTLD_LOCAL);
            if (h) {
                void* s = dlsym(h, "dgesdd_");
                if (s) return reinterpret_cast<dgesdd_fn>(s);
            }
        }
        return nullptr;
    }();
    return f;
}

// np.linalg.svd(X) for X (m, 2), full_matrices: s[0] and vt[0] (numpy's umath_linalg: the
// matrix copied column-major, a workspace query, then jobz 'A').
bool svd_m2(const std::vector<double>& X, int m, double& s0, double vt0[2]) {
    dgesdd_fn f = lapack_dgesdd();
    if (!f) return false;
    const int n = 2, lda = std::max(m, 1), ldu = m, ldvt = 2;
    std::vector<double> a(static_cast<size_t>(m) * 2), s(2), u(static_cast<size_t>(m) * m), vt(4);
    for (int i = 0; i < m; i++) {
        a[i] = X[2 * i];
        a[m + i] = X[2 * i + 1];
    }
    std::vector<int> iwork(8 * std::min(m, n));
    int info = 0, lwork = -1;
    double wq = 0.0;
    f("A", &m, &n, a.data(), &lda, s.data(), u.data(), &ldu, vt.data(), &ldvt, &wq, &lwork, iwork.data(), &info);
    if (info != 0) return false;
    lwork = static_cast<int>(wq);
    if (lwork == 0) lwork = 1;
    std::vector<double> work(lwork);
    f("A", &m, &n, a.data(), &lda, s.data(), u.data(), &ldu, vt.data(), &ldvt, work.data(), &lwork, iwork.data(), &info);
    if (info != 0) return false;
    s0 = s[0];
    vt0[0] = vt[0];          // VT(1,1)
    vt0[1] = vt[ldvt];       // VT(1,2)
    return true;
}

// _fit_line_tls: centroid (sequential mean, as ndarray.mean(axis=0)) and vt[0] of the SVD of
// the centred points, normalised.
bool fit_line_tls(const std::vector<double>& p, double c[2], double d[2]) {
    const size_t n = p.size() / 2;
    if (n < 2) return false;
    double sx = 0.0, sy = 0.0;
    for (size_t i = 0; i < n; i++) {
        sx += p[2 * i];
        sy += p[2 * i + 1];
    }
    c[0] = sx / static_cast<double>(n);
    c[1] = sy / static_cast<double>(n);
    std::vector<double> X(2 * n);
    for (size_t i = 0; i < n; i++) {
        X[2 * i] = p[2 * i] - c[0];
        X[2 * i + 1] = p[2 * i + 1] - c[1];
    }
    double s0;
    if (!svd_m2(X, static_cast<int>(n), s0, d)) {
        double sxx = 0.0, syy = 0.0, sxy = 0.0;
        for (size_t i = 0; i < n; i++) {
            sxx += X[2 * i] * X[2 * i];
            syy += X[2 * i + 1] * X[2 * i + 1];
            sxy += X[2 * i] * X[2 * i + 1];
        }
        const double lam1 = 0.5 * (sxx + syy) + std::hypot(0.5 * (sxx - syy), sxy);
        s0 = std::sqrt(std::max(lam1, 0.0));
        const double th = 0.5 * std::atan2(2.0 * sxy, sxx - syy);
        d[0] = std::cos(th);
        d[1] = std::sin(th);
    }
    if (s0 < 1e-9) return false;
    const double nn = npc::norm2(d[0], d[1]);
    if (nn < 1e-9) return false;
    d[0] = d[0] / nn;
    d[1] = d[1] / nn;
    return true;
}

// _line_intersect(l1, l2, min_sin=0.15)
bool line_intersect(const double p1[2], const double d1[2], const double p2[2], const double d2[2], double out[2]) {
    const double cross = d1[0] * d2[1] - d1[1] * d2[0];
    if (std::fabs(cross) < 0.15) return false;
    const double dp0 = p2[0] - p1[0], dp1 = p2[1] - p1[1];
    const double t = (dp0 * d2[1] - dp1 * d2[0]) / cross;
    out[0] = p1[0] + t * d1[0];
    out[1] = p1[1] + t * d1[1];
    return true;
}

// ndarray.mean(axis=0) of 4 corners
inline void corners_mean(const double c[8], double m[2]) {
    double sx = 0.0, sy = 0.0;
    for (int i = 0; i < 4; i++) {
        sx += c[2 * i];
        sy += c[2 * i + 1];
    }
    m[0] = sx / 4.0;
    m[1] = sy / 4.0;
}
}  // namespace

// ---------------------------------------------------------------- camera ---------
void Core::undistort_px(double* pts, int n) const {
    if (!cfg.dist_active || n <= 0) return;
    std::vector<int> idx;
    idx.reserve(n);
    for (int i = 0; i < n; i++) {
        const double x = pts[2 * i], y = pts[2 * i + 1];
        if (x >= -cfg.IMG_W && x <= 2 * cfg.IMG_W && y >= -cfg.IMG_H && y <= 2 * cfg.IMG_H) idx.push_back(i);
    }
    if (idx.empty()) return;
    cv::Mat src(static_cast<int>(idx.size()), 1, CV_64FC2), dst;
    for (size_t k = 0; k < idx.size(); k++) {
        src.at<cv::Vec2d>(static_cast<int>(k))[0] = pts[2 * idx[k]];
        src.at<cv::Vec2d>(static_cast<int>(k))[1] = pts[2 * idx[k] + 1];
    }
    cv::undistortPoints(src, dst, cfg.K, cfg.dist, cv::noArray(), cfg.K);
    for (size_t k = 0; k < idx.size(); k++) {
        const cv::Vec2d v = dst.at<cv::Vec2d>(static_cast<int>(k));
        pts[2 * idx[k]] = v[0];
        pts[2 * idx[k] + 1] = v[1];
    }
}

void Core::redistort_px(double* pts, int n) const {
    if (!cfg.dist_active || n <= 0) return;
    cv::Mat obj(n, 1, CV_64FC3), proj;
    for (int i = 0; i < n; i++) {
        cv::Vec3d& o = obj.at<cv::Vec3d>(i);
        o[0] = (pts[2 * i] - cfg.CX) / cfg.FX;
        o[1] = (pts[2 * i + 1] - cfg.CY) / cfg.FY;
        o[2] = 1.0;
    }
    cv::Mat z = cv::Mat::zeros(3, 1, CV_64F);
    cv::projectPoints(obj, z, z, cfg.K, cfg.dist, proj);
    for (int i = 0; i < n; i++) {
        const cv::Vec2d v = proj.at<cv::Vec2d>(i);
        pts[2 * i] = v[0];
        pts[2 * i + 1] = v[1];
    }
}

// _camera_to_body: [ct*x + st*z, y, -st*x + ct*z]
void Core::camera_to_body(const double v[3], double o[3]) const {
    const double ct = cfg.tilt_ct, st = cfg.tilt_st;
    o[0] = ct * v[0] + st * v[2];
    o[1] = v[1];
    o[2] = (-st) * v[0] + ct * v[2];
}

void Core::camera_pos_to_body(const double v[3], double o[3]) const {
    camera_to_body(v, o);
    if (cfg.cam_offset_active)
        for (int k = 0; k < 3; k++) o[k] = o[k] + cfg.cam_off[k];
}

// backproject_bbox(bbox, known_size_m=known)
void Core::backproject_bbox(double x1, double y1, double x2, double y2, double known, double& range_m, double& az,
                            double& el, double pos[3]) const {
    if (cfg.dist_active) {
        double p[4] = {x1, y1, x2, y2};
        undistort_px(p, 2);
        x1 = p[0];
        y1 = p[1];
        x2 = p[2];
        y2 = p[3];
    }
    const double w_px = std::max(x2 - x1, 1e-6);
    const double h_px = std::max(y2 - y1, 1e-6);
    const double u_c = (x1 + x2) / 2.0, v_c = (y1 + y2) / 2.0;
    const double range_w = known * cfg.FX / w_px;
    const double range_h = known * cfg.FY / h_px;
    range_m = 0.5 * (range_w + range_h);
    az = std::atan2(u_c - cfg.CX, cfg.FX);
    el = std::atan2(v_c - cfg.CY, cfg.FY);
    double ray[3] = {1.0, (u_c - cfg.CX) / cfg.FX, (v_c - cfg.CY) / cfg.FY};
    const double nr = npc::norm3(ray);
    double pc[3];
    for (int k = 0; k < 3; k++) pc[k] = range_m * (ray[k] / nr);
    const double ct = cfg.tilt_ct, st = cfg.tilt_st;
    pos[0] = ct * pc[0] + st * pc[2];
    pos[1] = pc[1];
    pos[2] = (-st) * pc[0] + ct * pc[2];
    if (cfg.cam_offset_active) {
        for (int k = 0; k < 3; k++) pos[k] = pos[k] + cfg.cam_off[k];
        range_m = npc::norm3(pos);
    }
}

// _nf_backproject(center_px, range_m)
void Core::nf_backproject(const double center[2], double range_m, double& az, double& el, double pos[3]) const {
    double p[2] = {center[0], center[1]};
    if (cfg.dist_active) undistort_px(p, 1);
    az = std::atan2(p[0] - cfg.CX, cfg.FX);
    el = std::atan2(p[1] - cfg.CY, cfg.FY);
    double ray[3] = {1.0, (p[0] - cfg.CX) / cfg.FX, (p[1] - cfg.CY) / cfg.FY};
    const double nr = npc::norm3(ray);
    double pc[3];
    for (int k = 0; k < 3; k++) pc[k] = range_m * (ray[k] / nr);
    camera_pos_to_body(pc, pos);
}

// ---------------------------------------------------------------- corners ---------
bool Core::quad_corners_from_contour(const cv::Mat& contour, double min_area, double q[8]) const {
    const double area = cv::contourArea(contour);
    if (area < min_area) return false;
    const double peri = cv::arcLength(contour, true);
    if (peri <= 0) return false;
    std::vector<cv::Point> hull, approx;
    cv::convexHull(contour, hull);
    static const double fracs[6] = {0.02, 0.03, 0.05, 0.08, 0.12, 0.18};
    for (double eps_frac : fracs) {
        cv::approxPolyDP(hull, approx, eps_frac * peri, true);
        if (approx.size() == 4 && cv::isContourConvex(approx)) {
            double p[8];
            for (int i = 0; i < 4; i++) {
                p[2 * i] = approx[i].x;
                p[2 * i + 1] = approx[i].y;
            }
            if (order_quad(p, q)) return true;
        }
    }
    return false;
}

// estimate_pose_solvepnp(corners, half_size) with DET_PNP_POLISH
bool Core::estimate_pose_solvepnp(const double corners[8], double half, Pose& out) const {
    ProfTimer tprof(pf(P_SOLVEPNP));
    std::vector<cv::Point3d> obj = {{-half, half, 0.0}, {half, half, 0.0}, {half, -half, 0.0}, {-half, -half, 0.0}};
    std::vector<cv::Point2d> img(4);
    for (int i = 0; i < 4; i++) img[i] = cv::Point2d(corners[2 * i], corners[2 * i + 1]);
    std::vector<cv::Mat> rvecs, tvecs;
    cv::Mat errs;
    int ok = cv::solvePnPGeneric(obj, img, cfg.K, cfg.dist, rvecs, tvecs, false, cv::SOLVEPNP_IPPE_SQUARE,
                                 cv::noArray(), cv::noArray(), errs);
    if (!ok || rvecs.empty()) return false;
    const int ns = static_cast<int>(rvecs.size());
    std::vector<double> e(ns);
    for (int k = 0; k < ns; k++) e[k] = errs.at<double>(k);   // (n,1) CV_64F
    std::vector<cv::Mat> rv(ns), tv(ns);
    for (int k = 0; k < ns; k++) {
        rvecs[k].convertTo(rv[k], CV_64F);
        tvecs[k].convertTo(tv[k], CV_64F);
        rv[k] = rv[k].reshape(1, 3).clone();
        tv[k] = tv[k].reshape(1, 3).clone();
    }
    if (cfg.pnp_polish) {
        for (int k = 0; k < ns; k++) {
            cv::Mat rk = rv[k].clone(), tk = tv[k].clone();
            bool okk;
            try {
                okk = cv::solvePnP(obj, img, cfg.K, cfg.dist, rk, tk, true, cv::SOLVEPNP_ITERATIVE);
            } catch (const cv::Exception&) {
                continue;
            }
            if (!okk) continue;
            std::vector<cv::Point2d> proj;
            cv::projectPoints(obj, rk, tk, cfg.K, cfg.dist, proj);
            double nrm[4];
            for (int i = 0; i < 4; i++) nrm[i] = npc::norm2(proj[i].x - img[i].x, proj[i].y - img[i].y);
            const double err_k = npc::np_mean(nrm, 4);
            if (std::isfinite(err_k) && err_k < e[k]) {
                rv[k] = rk;
                tv[k] = tk;
                e[k] = err_k;
            }
        }
    }
    int i = 0;   // np.argmin: the first minimum, or the first NaN
    for (int k = 0; k < ns; k++)
        if (std::isnan(e[k])) { i = k; break; } else if (e[k] < e[i]) i = k;
    cv::Mat R;
    cv::Rodrigues(rv[i], R);
    const double* t = tv[i].ptr<double>();
    out.pos_cam[0] = t[2];
    out.pos_cam[1] = t[0];
    out.pos_cam[2] = t[1];
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 3; c++) out.R[3 * r + c] = R.at<double>(r, c);
    // R @ [0, 0, 1] is exactly R's last column
    out.normal_cam[0] = out.R[8];
    out.normal_cam[1] = out.R[2];
    out.normal_cam[2] = out.R[5];
    out.reproj = e[i];
    return true;
}

// refine_quad_edges(img_bgr, corners, red_inside, dom=None)
bool Core::refine_quad_edges(const cv::Mat& img, const double coarse[8], bool red_inside, double out[8]) const {
    if (img.empty()) return false;
    ProfTimer tprof(pf(P_EDGE_REFINE));
    pcount(C_EDGE_REFINE);
    for (int i = 0; i < 8; i++)
        if (!std::isfinite(coarse[i])) return false;
    const int h_img = img.rows, w_img = img.cols;
    const int m = static_cast<int>(cfg.er_half_w + 2);
    double mnx = coarse[0], mxx = coarse[0], mny = coarse[1], mxy = coarse[1];
    for (int i = 1; i < 4; i++) {
        mnx = std::min(mnx, coarse[2 * i]);
        mxx = std::max(mxx, coarse[2 * i]);
        mny = std::min(mny, coarse[2 * i + 1]);
        mxy = std::max(mxy, coarse[2 * i + 1]);
    }
    const int x0 = std::max(0, static_cast<int>(std::floor(mnx)) - m);
    const int y0 = std::max(0, static_cast<int>(std::floor(mny)) - m);
    const int x1 = std::min(w_img, static_cast<int>(std::ceil(mxx)) + m + 1);
    const int y1 = std::min(h_img, static_cast<int>(std::ceil(mxy)) + m + 1);
    if (x1 - x0 < 8 || y1 - y0 < 8) return false;
    // red_dominance_f32(img[y0:y1, x0:x1]) = f32(r) - f32(max(g, b))
    cv::Mat dom(y1 - y0, x1 - x0, CV_32F);
    for (int y = y0; y < y1; y++) {
        const uint8_t* p = img.ptr<uint8_t>(y);
        float* d = dom.ptr<float>(y - y0);
        for (int x = x0; x < x1; x++) {
            const int b = p[3 * x], g = p[3 * x + 1], r = p[3 * x + 2];
            d[x - x0] = static_cast<float>(r) - static_cast<float>(g > b ? g : b);
        }
    }
    const double ox = x0, oy = y0;
    double centre[2];
    corners_mean(coarse, centre);
    const std::vector<double>& ts = cfg.er_ts;
    const std::vector<double>& offs = cfg.er_offs;
    const int nt = static_cast<int>(ts.size()), no = static_cast<int>(offs.size());
    const int n_in = cfg.er_n_in;
    const float sgn = red_inside ? 1.0f : -1.0f;
    double lp[4][2], ld[4][2];
    cv::Mat mapx(nt, no, CV_32F), mapy(nt, no, CV_32F), prof;
    std::vector<double> base(2 * nt), shift(nt), edge;
    std::vector<float> sp(no), tmp(n_in);
    std::vector<float> spall(static_cast<size_t>(nt) * no);
    std::vector<float> contrast(nt);
    std::vector<int> jmin(nt);
    std::vector<char> found(nt);
    for (int i = 0; i < 4; i++) {
        const double ax = coarse[2 * i], ay = coarse[2 * i + 1];
        const double bx = coarse[2 * ((i + 1) % 4)], by = coarse[2 * ((i + 1) % 4) + 1];
        double dx = bx - ax, dy = by - ay;
        const double L = npc::norm2(dx, dy);
        if (L < 4.0) return false;
        dx = dx / L;
        dy = dy / L;
        double nx = dy, ny = -dx;
        {
            const double mx = ax + 0.5 * (bx - ax), my = ay + 0.5 * (by - ay);
            if (npc::dot2(nx, ny, mx - centre[0], my - centre[1]) < 0.0) {
                nx = -nx;
                ny = -ny;
            }
        }
        for (int k = 0; k < nt; k++) {
            base[2 * k] = ax + ts[k] * (bx - ax);
            base[2 * k + 1] = ay + ts[k] * (by - ay);
            shift[k] = 0.0;
        }
        for (int pass = 0; pass < 2; pass++) {
            double pmnx = kInf, pmny = kInf, pmxx = -kInf, pmxy = -kInf;
            bool nanp = false;
            for (int k = 0; k < nt; k++) {
                const double cxk = base[2 * k] + shift[k] * nx, cyk = base[2 * k + 1] + shift[k] * ny;
                float* mxr = mapx.ptr<float>(k);
                float* myr = mapy.ptr<float>(k);
                for (int j = 0; j < no; j++) {
                    const double px = cxk + offs[j] * nx, py = cyk + offs[j] * ny;
                    if (std::isnan(px) || std::isnan(py)) nanp = true;
                    pmnx = std::min(pmnx, px);
                    pmxx = std::max(pmxx, px);
                    pmny = std::min(pmny, py);
                    pmxy = std::max(pmxy, py);
                    mxr[j] = static_cast<float>(px - ox);
                    myr[j] = static_cast<float>(py - oy);
                }
            }
            // numpy's min()/max() return NaN when a row's shift is NaN (not found on the
            // first pass), and every comparison with NaN is False: the check is then off.
            if (!nanp && (pmnx < 0 || pmny < 0 || pmxx > w_img - 1 || pmxy > h_img - 1)) return false;
            cv::remap(dom, prof, mapx, mapy, cv::INTER_LINEAR, cv::BORDER_REPLICATE);
            int nfound = 0;
            for (int k = 0; k < nt; k++) {
                const float* pr = prof.ptr<float>(k);
                for (int q = 0; q < n_in; q++) tmp[q] = pr[q];
                std::sort(tmp.begin(), tmp.end());
                const float inside = 0.5f * (tmp[(n_in - 1) / 2] + tmp[n_in / 2]);
                for (int q = 0; q < n_in; q++) tmp[q] = pr[no - n_in + q];
                std::sort(tmp.begin(), tmp.end());
                const float outside = 0.5f * (tmp[(n_in - 1) / 2] + tmp[n_in / 2]);
                const float con = red_inside ? (inside - outside) : (outside - inside);
                const float half = 0.5f * (inside + outside);
                float* spk = &spall[static_cast<size_t>(k) * no];
                for (int j = 0; j < no; j++) spk[j] = (pr[j] - half) * sgn;
                int jb = 0;
                double cb = kInf;
                for (int j = 0; j < no - 1; j++) {
                    const bool cross = (spk[j] > 0.0f) && (spk[j + 1] <= 0.0f);
                    const double c = cross ? std::fabs(offs[j]) : kInf;
                    if (c < cb) {
                        cb = c;
                        jb = j;
                    }
                }
                jmin[k] = jb;
                contrast[k] = con;
                found[k] = std::isfinite(cb) && (con >= cfg.er_min_contrast);
                nfound += found[k] ? 1 : 0;
            }
            if (nfound < cfg.er_min_pts) return false;
            for (int k = 0; k < nt; k++) {
                const float* spk = &spall[static_cast<size_t>(k) * no];
                const int j = jmin[k];
                const float s0 = spk[j], s1 = spk[std::min(j + 1, no - 1)];
                const float den = (s0 - s1 != 0.0f) ? (s0 - s1) : 1.0f;
                const float f = found[k] ? (s0 / den) : 0.0f;
                const float fs = f * static_cast<float>(cfg.er_step);
                shift[k] = found[k] ? ((shift[k] + offs[j]) + static_cast<double>(fs)) : kNaN;
            }
        }
        edge.clear();
        for (int k = 0; k < nt; k++) {
            if (std::isfinite(shift[k])) {
                edge.push_back(base[2 * k] + shift[k] * nx);
                edge.push_back(base[2 * k + 1] + shift[k] * ny);
            }
        }
        const int ne = static_cast<int>(edge.size() / 2);
        if (ne < cfg.er_min_pts) return false;
        undistort_px(edge.data(), ne);
        double c[2], d[2];
        if (!fit_line_tls(edge, c, d)) return false;
        std::vector<double> kept;
        int nk = 0;
        for (int q = 0; q < ne; q++) {
            const double r = std::fabs(npc::dot2(edge[2 * q] - c[0], edge[2 * q + 1] - c[1], d[1], -d[0]));
            if (r <= cfg.er_resid) {
                kept.push_back(edge[2 * q]);
                kept.push_back(edge[2 * q + 1]);
                nk++;
            }
        }
        if (nk < cfg.er_min_pts) return false;
        if (nk < ne) {
            if (!fit_line_tls(kept, c, d)) return false;
        }
        lp[i][0] = c[0];
        lp[i][1] = c[1];
        ld[i][0] = d[0];
        ld[i][1] = d[1];
    }
    double rf[4][2];
    for (int i = 0; i < 4; i++)
        if (!line_intersect(lp[i], ld[i], lp[(i + 1) % 4], ld[(i + 1) % 4], rf[i])) return false;
    double r[8] = {rf[3][0], rf[3][1], rf[0][0], rf[0][1], rf[1][0], rf[1][1], rf[2][0], rf[2][1]};
    for (int k = 0; k < 8; k++)
        if (!std::isfinite(r[k])) return false;
    redistort_px(r, 4);
    double sides[4];
    for (int k = 0; k < 4; k++) {
        const int k1 = (k + 1) % 4;
        sides[k] = npc::norm2(coarse[2 * k1] - coarse[2 * k], coarse[2 * k1 + 1] - coarse[2 * k + 1]);
    }
    const double side = npc::np_mean(sides, 4);
    const double max_shift = std::max(cfg.er_max_shift, cfg.er_max_shift_frac * side);
    double mxs = -kInf;
    bool nan_shift = false;
    for (int k = 0; k < 4; k++) {
        const double s = npc::norm2(r[2 * k] - coarse[2 * k], r[2 * k + 1] - coarse[2 * k + 1]);
        if (std::isnan(s)) nan_shift = true;
        mxs = std::max(mxs, s);
    }
    if (!nan_shift && mxs > max_shift) return false;
    std::vector<cv::Point2f> rq(4);
    for (int k = 0; k < 4; k++) rq[k] = cv::Point2f(static_cast<float>(r[2 * k]), static_cast<float>(r[2 * k + 1]));
    if (!cv::isContourConvex(rq)) return false;
    for (int k = 0; k < 8; k++) out[k] = r[k];
    return true;
}

// _inner_opening_corners(img_bgr, bbox, pad_frac, ranges=None, min_area)
bool Core::inner_opening_corners(const cv::Mat& img, double x1, double y1, double x2, double y2, double pad_frac,
                                 double min_area, double out[8], const cv::Mat* frame_mask) const {
    ProfTimer tr(pf(P_INNER_CORNERS));
    pcount(C_INNER_CORNERS);
    const int h_img = img.rows, w_img = img.cols;
    const double bw = x2 - x1, bh = y2 - y1;
    const double px = bw * pad_frac, py = bh * pad_frac;
    const int cx1 = std::max(0, static_cast<int>(x1 - px));
    const int cy1 = std::max(0, static_cast<int>(y1 - py));
    const int cx2 = std::min(w_img, static_cast<int>(x2 + px));
    const int cy2 = std::min(h_img, static_cast<int>(y2 + py));
    if (cx2 <= cx1 || cy2 <= cy1) return false;
    cv::Mat crop = img(cv::Rect(cx1, cy1, cx2 - cx1, cy2 - cy1));
    const bool fm = frame_mask != nullptr && frame_mask->size() == img.size() && frame_mask->type() == CV_8UC1;
    // findContours reads a submatrix alone (its border isolated), so the frame mask's crop needs no copy
    const cv::Mat mask = fm ? (*frame_mask)(cv::Rect(cx1, cy1, cx2 - cx1, cy2 - cy1)) : red_gate_mask(crop);
    std::vector<std::vector<cv::Point>> contours;
    std::vector<cv::Vec4i> hier;
    cv::findContours(mask, contours, hier, cv::RETR_CCOMP, cv::CHAIN_APPROX_NONE);
    if (hier.empty()) return false;
    int best = -1;
    double best_area = 0.0;
    for (int i = 0; i < static_cast<int>(hier.size()); i++) {
        if (hier[i][3] == -1) continue;
        const double a = cv::contourArea(contours[i]);
        if (a < min_area || a <= best_area) continue;
        best = i;
        best_area = a;
    }
    if (best < 0) return false;
    const cv::Rect br = cv::boundingRect(contours[best]);
    const int fx1 = cx1 + br.x, fy1 = cy1 + br.y;
    if (touches_border(fx1, fy1, fx1 + br.width, fy1 + br.height, w_img, h_img, cfg.border_margin)) return false;
    double q[8];
    cv::Mat cm(contours[best]);
    if (!quad_corners_from_contour(cm, min_area, q)) return false;
    for (int k = 0; k < 4; k++) {
        q[2 * k] += cx1;
        q[2 * k + 1] += cy1;
    }
    if (cfg.edge_refine) {
        double rq[8];
        if (refine_quad_edges(img, q, false, rq))
            for (int k = 0; k < 8; k++) q[k] = rq[k];
    }
    for (int k = 0; k < 8; k++) out[k] = q[k];
    return true;
}

// ---------------------------------------------------------------- near field -------
namespace {
struct Seg {
    double a[2], b[2], mid[2], d[2], n_open[2], L;
};
}  // namespace

const cv::Mat& Core::frame_mask(const cv::Mat& img, FrameCache& fc) const {
    if (fc.full_mask_img != img.data || fc.full_mask.empty()) {
        ProfTimer tprof(pf(P_FRAME_MASK));
        fc.full_mask = red_gate_mask(img);
        fc.full_mask_img = img.data;
    }
    return fc.full_mask;
}

bool Core::nf_opening_center(const cv::Mat& img, const Det& det, const cv::Mat& mask_in, FrameCache& fc,
                             double center_out[2], double& scale_out, double& range_out, std::string& feature,
                             std::string& scale_src) const {
    if (det.contour.empty() || img.empty()) return false;
    const int h_img = img.rows, w_img = img.cols;
    const cv::Mat& mask = mask_in.empty() ? frame_mask(img, fc) : mask_in;
    auto mask_at = [&](long xx, long yy) { return mask.ptr<uint8_t>(static_cast<int>(yy))[xx] != 0; };
    // _nf_free_segments
    std::vector<Seg> segs;
    {
        const int n = det.contour.rows * det.contour.cols;
        if (n < 10) return false;
        const cv::Point* cp = det.contour.ptr<cv::Point>();
        const int m = cfg.line_border_margin;
        std::vector<char> onb(n);
        bool any_onb = false, any_free = false;
        int first_onb = 0;
        for (int i = 0; i < n; i++) {
            const double x = cp[i].x, y = cp[i].y;
            onb[i] = (x <= m) || (y <= m) || (x >= w_img - 1 - m) || (y >= h_img - 1 - m);
            if (onb[i] && !any_onb) {
                any_onb = true;
                first_onb = i;
            }
            if (!onb[i]) any_free = true;
        }
        if (!any_free) return false;
        std::vector<std::vector<int>> runs;
        std::vector<int> cur;
        for (int k = 0; k < n; k++) {
            const int j = any_onb ? (k + first_onb) % n : k;
            if (!onb[j]) cur.push_back(j);
            else {
                if (cur.size() >= 8) runs.push_back(cur);
                cur.clear();
            }
        }
        if (cur.size() >= 8) runs.push_back(cur);
        const std::vector<double>& l7 = cfg.lin_7;
        for (const auto& run : runs) {
            std::vector<cv::Point2f> rp(run.size()), ap;
            for (size_t k = 0; k < run.size(); k++)
                rp[k] = cv::Point2f(static_cast<float>(cp[run[k]].x), static_cast<float>(cp[run[k]].y));
            cv::approxPolyDP(rp, ap, 3.0, false);
            for (int k = 0; k + 1 < static_cast<int>(ap.size()); k++) {
                Seg s;
                s.a[0] = ap[k].x;
                s.a[1] = ap[k].y;
                s.b[0] = ap[k + 1].x;
                s.b[1] = ap[k + 1].y;
                const double ex = s.b[0] - s.a[0], ey = s.b[1] - s.a[1];
                const double L = npc::norm2(ex, ey);
                if (L < cfg.nf_min_edge) continue;
                s.d[0] = ex / L;
                s.d[1] = ey / L;
                const double nrm[2] = {-s.d[1], s.d[0]};
                auto red_frac = [&](double side) {
                    int hits = 0, cnt = 0;
                    for (double t : l7) {
                        const double px = (s.a[0] + t * ex) + (side * 4.0) * nrm[0];
                        const double py = (s.a[1] + t * ey) + (side * 4.0) * nrm[1];
                        const long xx = py_round(px), yy = py_round(py);
                        if (0 <= xx && xx < w_img && 0 <= yy && yy < h_img) {
                            hits += mask_at(xx, yy) ? 1 : 0;
                            cnt += 1;
                        }
                    }
                    return static_cast<double>(hits) / static_cast<double>(std::max(cnt, 1));
                };
                const double fp = red_frac(+1.0), fm = red_frac(-1.0);
                if (fp == fm) continue;
                if (fp < fm) {
                    s.n_open[0] = nrm[0];
                    s.n_open[1] = nrm[1];
                } else {
                    s.n_open[0] = -nrm[0];
                    s.n_open[1] = -nrm[1];
                }
                s.mid[0] = (s.a[0] + s.b[0]) / 2.0;
                s.mid[1] = (s.a[1] + s.b[1]) / 2.0;
                s.L = L;
                segs.push_back(s);
            }
        }
    }
    if (segs.empty()) return false;
    const double area = det.has_area ? det.area : 0.0;   // float(det.area or 0.0)
    const bool has_r_area = area > 0;
    const double r_area = has_r_area ? std::sqrt(cfg.nf_area_range_k / area) : 0.0;
    auto mk = [&](const double c[2], double scale, const char* feat, const char* src) {
        const double rng = cfg.FX / scale;
        if (!(cfg.nf_min_range <= rng && rng <= 2.0 * cfg.nf_max_range)) return false;
        center_out[0] = c[0];
        center_out[1] = c[1];
        scale_out = scale;
        range_out = rng;
        feature = feat;
        scale_src = src;
        return true;
    };
    auto red_between = [&](const double p1[2], const double p2[2]) {
        int hits = 0, cnt = 0;
        for (double t : cfg.lin_15) {
            const double px = p1[0] + t * (p2[0] - p1[0]), py = p1[1] + t * (p2[1] - p1[1]);
            const long xx = py_round(px), yy = py_round(py);
            if (0 <= xx && xx < w_img && 0 <= yy && yy < h_img) {
                hits += mask_at(xx, yy) ? 1 : 0;
                cnt += 1;
            }
        }
        return static_cast<double>(hits) / static_cast<double>(std::max(cnt, 1));
    };
    const int ns = static_cast<int>(segs.size());
    // ---- 'pair'
    {
        int bi = -1, bj = -1;
        double bscore = 0, bgap = 0;
        for (int i = 0; i < ns; i++)
            for (int j = i + 1; j < ns; j++) {
                const Seg &s1 = segs[i], &s2 = segs[j];
                if (std::fabs(npc::dot2(s1.d[0], s1.d[1], s2.d[0], s2.d[1])) < cfg.nf_parallel_cos) continue;
                const double sep[2] = {s2.mid[0] - s1.mid[0], s2.mid[1] - s1.mid[1]};
                const double gap = std::fabs(npc::dot2(sep[0], sep[1], s1.n_open[0], s1.n_open[1]));
                if (gap < cfg.nf_min_edge) continue;
                const bool facing = npc::dot2(s1.n_open[0], s1.n_open[1], sep[0], sep[1]) > 0 &&
                                    npc::dot2(s2.n_open[0], s2.n_open[1], -sep[0], -sep[1]) > 0;
                if (!facing) continue;
                if (red_between(s1.mid, s2.mid) > 0.5) continue;
                const double score = std::min(s1.L, s2.L);
                if (bi < 0 || score > bscore) {
                    bi = i;
                    bj = j;
                    bscore = score;
                    bgap = gap;
                }
            }
        if (bi >= 0) {
            const Seg &s1 = segs[bi], &s2 = segs[bj];
            const double scale = bgap / cfg.inner_size;
            double center[2] = {(s1.mid[0] + s2.mid[0]) / 2.0, (s1.mid[1] + s2.mid[1]) / 2.0};
            const double* axis = s1.L >= s2.L ? s1.d : s2.d;
            for (int k = 0; k < ns; k++) {
                if (k == bi || k == bj) continue;
                const Seg& s3 = segs[k];
                if (std::fabs(npc::dot2(s3.d[0], s3.d[1], axis[0], axis[1])) > cfg.nf_cos_corner_lo) continue;
                const double tg[2] = {center[0] - s3.mid[0], center[1] - s3.mid[1]};
                if (npc::dot2(s3.n_open[0], s3.n_open[1], tg[0], tg[1]) <= 0) continue;
                const double off = cfg.inner_half * scale;
                const double proj[2] = {s3.mid[0] + s3.n_open[0] * off, s3.mid[1] + s3.n_open[1] * off};
                const double an = npc::norm2(axis[0], axis[1]);
                const double along[2] = {axis[0] / an, axis[1] / an};
                const double a = npc::dot2(proj[0] - center[0], proj[1] - center[1], along[0], along[1]);
                center[0] = center[0] + along[0] * a;
                center[1] = center[1] + along[1] * a;
                break;
            }
            if (mk(center, scale, "pair", "gap")) return true;
        }
    }
    // ---- 'strip'
    int st_i = -1, st_j = -1;
    double st_score = 0, st_wid = 0;
    for (int i = 0; i < ns; i++)
        for (int j = i + 1; j < ns; j++) {
            const Seg &s1 = segs[i], &s2 = segs[j];
            if (std::fabs(npc::dot2(s1.d[0], s1.d[1], s2.d[0], s2.d[1])) < cfg.nf_parallel_cos) continue;
            const double sep[2] = {s2.mid[0] - s1.mid[0], s2.mid[1] - s1.mid[1]};
            const double wid = std::fabs(npc::dot2(sep[0], sep[1], s1.n_open[0], s1.n_open[1]));
            if (wid < cfg.nf_min_edge / 2.0) continue;
            const bool apart = npc::dot2(s1.n_open[0], s1.n_open[1], sep[0], sep[1]) < 0 &&
                               npc::dot2(s2.n_open[0], s2.n_open[1], -sep[0], -sep[1]) < 0;
            if (!apart) continue;
            if (red_between(s1.mid, s2.mid) < 0.5) continue;
            if (std::min(s1.L, s2.L) < wid) continue;
            const double score = std::min(s1.L, s2.L);
            if (st_i < 0 || score > st_score) {
                st_i = i;
                st_j = j;
                st_score = score;
                st_wid = wid;
            }
        }
    const bool has_strip = st_i >= 0;
    const double scale_strip = has_strip ? st_wid / cfg.nf_member_w : 0.0;
    bool has_coarse = has_strip;
    double scale_coarse = scale_strip;
    const char* src_coarse = "strip";
    if (!has_coarse) {
        if (!has_r_area || !(cfg.nf_min_range <= r_area && r_area <= 2.0 * cfg.nf_max_range)) {
            has_coarse = false;
        } else {
            has_coarse = true;
            scale_coarse = cfg.FX / r_area;
            src_coarse = "area";
        }
    }
    // ---- 'corner'
    if (has_coarse) {
        bool have = false;
        double bscore = 0, bcorner[2] = {0, 0}, bbis[2] = {0, 0}, bhalf = 0;
        bool binside = false;
        for (int i = 0; i < ns; i++)
            for (int j = 0; j < ns; j++) {
                if (i == j) continue;
                const Seg &s1 = segs[i], &s2 = segs[j];
                const double gv[2] = {s2.a[0] - s1.b[0], s2.a[1] - s1.b[1]};
                if (npc::norm2(gv[0], gv[1]) > 0.5 * std::min(s1.L, s2.L)) continue;
                const double corner[2] = {(s1.b[0] + s2.a[0]) / 2.0, (s1.b[1] + s2.a[1]) / 2.0};
                const double d1[2] = {-s1.d[0], -s1.d[1]};
                const double* d2 = s2.d;
                const double dd = npc::dot2(d1[0], d1[1], d2[0], d2[1]);
                const double ang = std::acos(std::max(-1.0, std::min(1.0, dd)));
                if (!(cfg.nf_corner_ang_lo <= ang && ang <= cfg.nf_corner_ang_hi)) continue;
                const double bis[2] = {d1[0] + d2[0], d1[1] + d2[1]};
                const double bl = npc::norm2(bis[0], bis[1]);
                if (bl < 1e-6) continue;
                const double probe[2] = {corner[0] + (bis[0] / bl) * 6.0, corner[1] + (bis[1] / bl) * 6.0};
                const long xx = py_round(probe[0]), yy = py_round(probe[1]);
                const bool inside_red = 0 <= xx && xx < w_img && 0 <= yy && yy < h_img && mask_at(xx, yy);
                const double score = std::min(s1.L, s2.L);
                if (!have || score > bscore) {
                    have = true;
                    bscore = score;
                    bcorner[0] = corner[0];
                    bcorner[1] = corner[1];
                    bbis[0] = bis[0];
                    bbis[1] = bis[1];
                    bhalf = inside_red ? cfg.half : cfg.inner_half;
                    binside = inside_red;
                }
            }
        if (have) {
            const double k = bhalf * scale_coarse;
            const double center[2] = {bcorner[0] + bbis[0] * k, bcorner[1] + bbis[1] * k};
            if (mk(center, scale_coarse, binside ? "corner-outer" : "corner-inner", src_coarse)) return true;
        }
    }
    // ---- beam (the frame's blue-dominance centroid, once per frame)
    if (!fc.beam_done) {
        ProfTimer tprof(pf(P_NF_BEAM));
        fc.beam_done = true;
        // integer sums, exact in any order (and as doubles: every partial sum is an integer below 2^53), so a row's
        // count and x sum are taken branch-free and the totals converted once
        long long sx = 0, sy = 0, cnt = 0;
        const int margin = cfg.red_dom_margin, min_b = cfg.red_dom_min_r;
        for (int y = 0; y < h_img; y++) {
            const uint8_t* p = img.ptr<uint8_t>(y);
            int rc = 0, rx = 0;
            for (int x = 0; x < w_img; x++) {
                const int b = p[3 * x], g = p[3 * x + 1], r = p[3 * x + 2];
                const int on = static_cast<int>(b - (g > r ? g : r) >= margin) & static_cast<int>(b >= min_b);
                rc += on;
                rx += on * x;
            }
            cnt += rc;
            sx += rx;
            sy += static_cast<long long>(rc) * y;
        }
        fc.beam_ok = cnt >= cfg.nf_beam_min_px;
        if (fc.beam_ok) {
            fc.beam_c[0] = static_cast<double>(sx) / static_cast<double>(cnt);
            fc.beam_c[1] = static_cast<double>(sy) / static_cast<double>(cnt);
        }
    }
    const double* beam_c = fc.beam_c;
    // ---- 'strip-beam'
    if (has_strip && fc.beam_ok) {
        const Seg &s1 = segs[st_i], &s2 = segs[st_j];
        const double mid[2] = {(s1.mid[0] + s2.mid[0]) / 2.0, (s1.mid[1] + s2.mid[1]) / 2.0};
        const double* nrm = s1.n_open;
        const double side = npc::dot2(beam_c[0] - mid[0], beam_c[1] - mid[1], nrm[0], nrm[1]) > 0 ? 1.0 : -1.0;
        const double off = (cfg.nf_member_w / 2.0 + cfg.inner_half) * scale_strip;
        const double center[2] = {mid[0] + (side * nrm[0]) * off, mid[1] + (side * nrm[1]) * off};
        if (mk(center, scale_strip, "strip-beam", "strip")) return true;
    }
    // ---- 'edge-beam'
    if (fc.beam_ok && has_coarse && !segs.empty()) {
        int bi = 0;
        for (int k = 1; k < ns; k++)
            if (segs[k].L > segs[bi].L) bi = k;
        const Seg& s1 = segs[bi];
        if (npc::dot2(beam_c[0] - s1.mid[0], beam_c[1] - s1.mid[1], s1.n_open[0], s1.n_open[1]) > 0) {
            const double k = cfg.inner_half * scale_coarse;
            const double center[2] = {s1.mid[0] + s1.n_open[0] * k, s1.mid[1] + s1.n_open[1] * k};
            if (mk(center, scale_coarse, "edge-beam", src_coarse)) return true;
        }
    }
    return false;
}

// ---------------------------------------------------------------- the cascade ------
bool Core::observation_verified(const Obs& o, double area_px) const {
    // (the "+partial" branch is observe_partial's, never an observe() result)
    if (!o.has_corners)
        return cfg.publish_bearing && o.opening_verified != 0 && area_px >= cfg.bearing_min_area;
    return cfg.opening ? (o.opening_verified == 1) : true;
}

std::optional<Obs> Core::observe(const Det& d, const cv::Mat& img, const Inst& inst, FrameCache& fc,
                                 bool* skipped, const aigp::Upright* up) const {
    const double area_px = d.has_area ? d.area : std::max(0.0, d.bx2 - d.bx1) * std::max(0.0, d.by2 - d.by1);
    if (skipped) *skipped = false;
    if (cfg.verified_only) {
        // Blobs whose every regime would be refused by the verification below are not
        // measured at all (same outputs, no work): see gate_native.py.
        const bool could_bearing = cfg.publish_bearing && d.opening_ok != 0 && area_px >= cfg.bearing_min_area;
        bool skip;
        if (!d.clipped) {
            const bool corners_publishable = cfg.opening ? (d.opening_ok == 1) : true;
            skip = !corners_publishable && !could_bearing;
        } else {
            skip = !(area_px >= inst.near_clip_min_area_px) && !could_bearing;
        }
        if (skip) {
            if (skipped) *skipped = true;
            return std::nullopt;
        }
    }
    std::optional<Obs> o = observe_impl(d, img, inst, fc, up);
    if (!o) return o;
    if (o->opening_verified == -1) o->opening_verified = d.opening_ok;
    if (cfg.verified_only && !observation_verified(*o, area_px)) return std::nullopt;
    return o;
}

std::optional<Obs> Core::observe_impl(const Det& d, const cv::Mat& img, const Inst& inst, FrameCache& fc,
                                      const aigp::Upright* up) const {
    const bool have_img = !img.empty();
    pcount(C_OBSERVE);
    const std::string method = "hsv";
    const double bx1 = d.bx1, by1 = d.by1, bx2 = d.bx2, by2 = d.by2;
    const double area_px = d.has_area ? d.area : std::max(0.0, bx2 - bx1) * std::max(0.0, by2 - by1);

    // Regime 1: the whole outer border
    if (!d.contour.empty() && !d.clipped) {
        ProfTimer tr(pf(P_REGIME1));
        pcount(C_REGIME1);
        double corners[8];
        if (quad_corners_from_contour(d.contour, cfg.min_quad_area, corners)) {
            std::string m = method;
            Pose pose;
            bool have_pose = estimate_pose_solvepnp(corners, cfg.half, pose);
            if (have_pose && (pose.pos_cam[0] <= 0.0 || npc::norm3(pose.pos_cam) > inst.max_range_m ||
                              pose.reproj > inst.max_reproj_err_px))
                have_pose = false;
            if (cfg.edge_refine && have_pose && have_img && d.opening_ok != 0 &&
                npc::norm3(pose.pos_cam) <= inst.reliable_range_m) {
                double refined[8];
                if (refine_quad_edges(img, corners, true, refined)) {
                    Pose pr;
                    if (estimate_pose_solvepnp(refined, cfg.half, pr) && pr.pos_cam[0] > 0.0 &&
                        pr.reproj <= inst.max_reproj_err_px) {
                        for (int k = 0; k < 8; k++) corners[k] = refined[k];
                        pose = pr;
                        m += "+edges";
                    }
                }
            }
            if (have_pose) {
                Obs o;
                o.kind = OBS_SOLVEPNP;
                camera_pos_to_body(pose.pos_cam, o.pos);
                camera_to_body(pose.normal_cam, o.normal);
                o.has_normal = true;
                o.range_m = npc::norm3(o.pos);
                o.az = std::atan2(o.pos[1], o.pos[0]);
                o.el = std::atan2(o.pos[2], o.pos[0]);
                const bool normal_ok = aigp::tilt_body(o.normal, up) <= cfg.max_gate_normal_tilt_z;
                const bool trusted = (o.range_m <= inst.reliable_range_m) && normal_ok;
                o.method = m + "+solvepnp";
                o.has_corners = true;
                for (int k = 0; k < 8; k++) o.corners[k] = corners[k];
                o.has_reproj = true;
                o.reproj = pose.reproj;
                o.reliable = trusted;
                o.range_trusted = trusted && std::sqrt(std::max(area_px, 0.0)) >= inst.range_trusted_min_px;
                o.has_center = true;
                corners_mean(corners, o.center);
                o.opening_center = true;
                return o;
            }
        }
    }
    const bool near_clip_ok = area_px >= inst.near_clip_min_area_px;

    InnerMemo im;
    if (fc.inner_frame_mask && !d.mask.empty()) im.mask = &d.mask;
    if (cfg.prior && d.clipped && have_img) {
        ProfTimer tr(pf(P_CHAMFER));
        std::optional<Obs> g = chamfer_observe(d, img, area_px, method, fc, im);
        if (g) return g;
    }

    // Regime 2: the inner opening
    if (d.clipped && near_clip_ok && have_img) {
        ProfTimer tr(pf(P_INNER));
        if (inner_memo(d, img, im)) {
            const double* inner = im.q;
            Pose pose;
            bool have_pose = estimate_pose_solvepnp(inner, cfg.inner_half, pose);
            if (have_pose && (pose.pos_cam[0] <= 0.0 || npc::norm3(pose.pos_cam) > inst.max_range_m ||
                              pose.reproj > inst.max_reproj_err_px))
                have_pose = false;
            if (have_pose) {
                Obs o;
                o.kind = OBS_INNER;
                camera_pos_to_body(pose.pos_cam, o.pos);
                camera_to_body(pose.normal_cam, o.normal);
                o.has_normal = true;
                o.range_m = npc::norm3(o.pos);
                o.az = std::atan2(o.pos[1], o.pos[0]);
                o.el = std::atan2(o.pos[2], o.pos[0]);
                double mnx = inner[0], mxx = inner[0], mny = inner[1], mxy = inner[1];
                for (int k = 1; k < 4; k++) {
                    mnx = std::min(mnx, inner[2 * k]);
                    mxx = std::max(mxx, inner[2 * k]);
                    mny = std::min(mny, inner[2 * k + 1]);
                    mxy = std::max(mxy, inner[2 * k + 1]);
                }
                const double hole_px = std::sqrt(std::max(1e-6, (mxx - mnx) * (mxy - mny)));
                const bool plaus = cfg.publish_inner && o.range_m <= cfg.inner_max_range &&
                                   hole_px >= cfg.inner_min_hole_frac * std::max(bx2 - bx1, by2 - by1) &&
                                   aigp::tilt_body(o.normal, up) <= cfg.max_gate_normal_tilt_z;
                o.method = method + "+inner-solvepnp";
                o.has_corners = true;
                for (int k = 0; k < 8; k++) o.corners[k] = inner[k];
                o.has_reproj = true;
                o.reproj = pose.reproj;
                o.reliable = plaus;
                o.range_trusted = plaus;
                if (plaus) {
                    o.has_sigma = true;
                    const double a = 0.03 * o.range_m;
                    const double b = cfg.det8_cov_safety * o.range_m * std::max(pose.reproj, 0.5) / hole_px;
                    o.range_sigma = b > a ? b : a;
                }
                o.has_center = true;
                corners_mean(inner, o.center);
                o.opening_center = true;
                o.opening_verified = plaus ? 1 : -1;
                return o;
            }
        }
    }

    // Regime 2.5: near-field opening centre
    if (d.clipped && near_clip_ok) {
        ProfTimer tr(pf(P_NF));
        pcount(C_NF);
        double c[2], scale, rng;
        std::string feature, src;
        if (nf_opening_center(img, d, d.mask, fc, c, scale, rng, feature, src)) {
            Obs o;
            o.kind = OBS_NF;
            o.range_m = rng;
            nf_backproject(c, rng, o.az, o.el, o.pos);
            o.method = method + "+nf-" + feature;
            o.reliable = false;
            o.range_trusted = false;
            o.has_center = true;
            o.center[0] = c[0];
            o.center[1] = c[1];
            o.opening_center = true;
            o.nf_feature = feature;
            o.nf_scale_src = src;
            return o;
        }
    }

    // Regime 3: centroid
    if (d.clipped && near_clip_ok && !d.contour.empty()) {
        double cxp, cyp;
        const cv::Moments mo = cv::moments(d.contour);
        if (std::fabs(mo.m00) > 1e-6) {
            cxp = mo.m10 / mo.m00;
            cyp = mo.m01 / mo.m00;
        } else {
            const cv::Rect r = cv::boundingRect(d.contour);
            cxp = r.x + r.width / 2.0;
            cyp = r.y + r.height / 2.0;
        }
        const double apparent = std::max(std::max(bx2 - bx1, by2 - by1), 1.0);
        const double half = std::max(apparent, 1.0) / 2.0;
        Obs o;
        o.kind = OBS_CENTROID;
        backproject_bbox(cxp - half, cyp - half, cxp + half, cyp + half, cfg.inner_size, o.range_m, o.az, o.el, o.pos);
        o.method = method + "+centroid";
        o.reliable = false;
        o.range_trusted = false;
        o.has_center = true;
        o.center[0] = cxp;
        o.center[1] = cyp;
        return o;
    }

    if (cfg.mergeguard && !d.clipped && area_px >= cfg.ring_test_min_area) {
        const double gw = bx2 - bx1, gh = by2 - by1;
        if (std::min(gw, gh) > 0 && std::max(gw, gh) / std::min(gw, gh) > cfg.merge_max_aspect) return std::nullopt;
    }

    Obs o;
    o.kind = OBS_BBOX;
    backproject_bbox(bx1, by1, bx2, by2, cfg.outer_size, o.range_m, o.az, o.el, o.pos);
    o.method = method + "+bbox-only";
    o.has_center = true;
    o.center[0] = (bx1 + bx2) / 2.0;
    o.center[1] = (by1 + by2) / 2.0;
    o.reliable = (!d.clipped) && o.range_m <= inst.reliable_range_m;
    o.range_trusted = false;
    return o;
}

bool Core::inner_memo(const Det& d, const cv::Mat& img, InnerMemo& m) const {
    if (m.state == 0)
        m.state = inner_opening_corners(img, d.bx1, d.by1, d.bx2, d.by2, 0.15, cfg.min_quad_area, m.q, m.mask) ? 1 : 2;
    return m.state == 1;
}

std::optional<Obs> Core::chamfer_observe(const Det& d, const cv::Mat& img, double area_px, const std::string& method,
                                         FrameCache& fc, InnerMemo& im) const {
    double seed[8];
    double seed_half;
    bool have = false;
    std::optional<ProfTimer> tseed(std::in_place, pf(P_CH_SEED));
    if (!d.contour.empty() && quad_corners_from_contour(d.contour, cfg.min_quad_area, seed)) {
        seed_half = cfg.half;
        have = true;
    } else if (inner_memo(d, img, im)) {
        for (int k = 0; k < 8; k++) seed[k] = im.q[k];
        seed_half = cfg.inner_half;
        have = true;
    }
    tseed.reset();
    if (!have) return std::nullopt;
    const cv::Mat& mask = d.mask.empty() ? frame_mask(img, fc) : d.mask;
    ChamferRes res;
    if (!refine_detection_pose(img, seed, seed_half, mask, fc, res)) return std::nullopt;
    if (!res.accept) return std::nullopt;
    if (cfg.prior_min_range > 0.0 && res.range_m < cfg.prior_min_range) return std::nullopt;
    Obs o;
    o.kind = OBS_CHAMFER;
    o.range_m = res.range_m;
    o.az = res.az;
    o.el = res.el;
    for (int k = 0; k < 3; k++) {
        o.pos[k] = res.pos_body[k];
        o.normal[k] = res.normal_body[k];
    }
    o.has_normal = true;
    o.method = method + "+chamfer";
    o.has_reproj = true;
    o.reproj = res.median_dt;
    o.reliable = false;
    o.range_trusted = false;
    o.has_center = res.has_center;
    o.center[0] = res.center[0];
    o.center[1] = res.center[1];
    o.opening_center = true;
    o.median_dt = res.median_dt;
    o.inlier_frac = res.inlier_frac;
    o.nf_scale_src = "chamfer";
    return o;
}

// ---------------------------------------------------------------- partial ----------
namespace {
// fit_line_robust(pts, line_inlier_px); pts are the undistorted (N, 2)
bool fit_line_robust(const std::vector<double>& pts, double inlier_px, LineFit& f) {
    const int n = static_cast<int>(pts.size() / 2);
    std::vector<cv::Point2f> p32(n);
    for (int i = 0; i < n; i++) p32[i] = cv::Point2f(static_cast<float>(pts[2 * i]), static_cast<float>(pts[2 * i + 1]));
    cv::Vec4f l;
    cv::fitLine(p32, l, cv::DIST_HUBER, 0, 0.01, 0.01);
    double v[2] = {l[0], l[1]}, p0[2] = {l[2], l[3]};
    std::vector<char> inl(n);
    int ninl = 0;
    for (int i = 0; i < n; i++) {
        const double dd = std::fabs(npc::dot2(pts[2 * i] - p0[0], pts[2 * i + 1] - p0[1], -v[1], v[0]));
        inl[i] = dd < inlier_px;
        ninl += inl[i] ? 1 : 0;
    }
    if (static_cast<double>(ninl) < std::max(30.0, 0.6 * n)) return false;
    std::vector<cv::Point2f> q32;
    q32.reserve(ninl);
    for (int i = 0; i < n; i++)
        if (inl[i]) q32.push_back(p32[i]);
    cv::fitLine(q32, l, cv::DIST_L2, 0, 0.01, 0.01);
    v[0] = l[0];
    v[1] = l[1];
    p0[0] = l[2];
    p0[1] = l[3];
    std::vector<double> dist2;
    dist2.reserve(ninl);
    double amin = kInf, amax = -kInf;
    for (int i = 0; i < n; i++) {
        if (!inl[i]) continue;
        const double dx = pts[2 * i] - p0[0], dy = pts[2 * i + 1] - p0[1];
        const double dd = npc::dot2(dx, dy, -v[1], v[0]);
        const double al = npc::dot2(dx, dy, v[0], v[1]);
        dist2.push_back(dd * dd);
        amin = std::min(amin, al);
        amax = std::max(amax, al);
    }
    f.p0[0] = p0[0];
    f.p0[1] = p0[1];
    f.v[0] = v[0];
    f.v[1] = v[1];
    f.rms = std::sqrt(npc::np_mean(dist2.data(), static_cast<std::ptrdiff_t>(dist2.size())));
    f.n = ninl;
    f.len = amax - amin;
    f.a0 = amin;
    f.a1 = amax;
    return true;
}

// cv::connectedComponentsWithStats(m, labels, stats, centroids, 4, CV_32S) for what partial_lines reads of it -- each
// label's area, box and whether it touches the first or last column, the label at one pixel, and one label's pixels --
// computed on the image's runs instead of a label image. A 4-connected component is a set of row runs joined where runs
// of adjacent rows overlap in x; OpenCV numbers the components in the raster order of their first pixel (its labellers
// give each new pixel the next provisional label and keep the least label of a merged set), which is the order of each
// component's first run here, label 0 being the zero pixels. `free` is 0/1, mostly 1 with a few runs a row, so this is
// a word-at-a-time scan and a union-find over a few thousand runs instead of a full-frame labelling. Checked once per
// process against OpenCV on synthetic masks (run_cc_ok); on any difference OpenCV's labelling is used.
struct RunCC {
    struct Run {
        int x0, x1, lab;    // x1 inclusive
    };
    int W = 0, H = 0, n = 1;                 // n: labels, 0 included
    std::vector<Run> runs;
    std::vector<int> row0;                   // row y's runs: [row0[y], row0[y + 1])
    std::vector<long> area;
    std::vector<int> left, top, right, bottom;   // right, bottom inclusive
    std::vector<char> side;                  // touches column 0 or W - 1
    int label_at(int x, int y) const {
        for (int i = row0[y]; i < row0[y + 1]; i++)
            if (runs[i].x0 <= x && x <= runs[i].x1) return runs[i].lab;
        return 0;
    }
};

void run_cc(const cv::Mat& m, RunCC& cc) {
    const int W = m.cols, H = m.rows;
    cc.W = W;
    cc.H = H;
    cc.runs.clear();
    cc.row0.assign(H + 1, 0);
    for (int y = 0; y < H; y++) {
        cc.row0[y] = static_cast<int>(cc.runs.size());
        const uint8_t* p = m.ptr<uint8_t>(y);
        int x = 0;
        while (x < W) {
            while (x + 8 <= W) {       // zeros, eight at a time where the whole word is zero
                uint64_t w;
                std::memcpy(&w, p + x, 8);
                if (w != 0) break;
                x += 8;
            }
            while (x < W && p[x] == 0) x++;
            if (x >= W) break;
            const int x0 = x;
            while (x + 8 <= W) {       // a word of eight nonzero bytes
                uint64_t w;
                std::memcpy(&w, p + x, 8);
                if (((w - 0x0101010101010101ULL) & ~w & 0x8080808080808080ULL) != 0) break;   // some byte is 0
                x += 8;
            }
            while (x < W && p[x] != 0) x++;
            cc.runs.push_back({x0, x - 1, 0});
        }
    }
    cc.row0[H] = static_cast<int>(cc.runs.size());
    const int nr = static_cast<int>(cc.runs.size());
    std::vector<int> par(nr);
    for (int i = 0; i < nr; i++) par[i] = i;
    auto find = [&](int i) {
        while (par[i] != i) {
            par[i] = par[par[i]];
            i = par[i];
        }
        return i;
    };
    for (int y = 1; y < H; y++) {
        int i = cc.row0[y], j = cc.row0[y - 1];
        const int ie = cc.row0[y + 1], je = cc.row0[y];
        while (i < ie && j < je) {
            const RunCC::Run &a = cc.runs[i], &b = cc.runs[j];
            if (a.x0 <= b.x1 && b.x0 <= a.x1) {
                const int ra = find(i), rb = find(j);
                if (ra != rb) {
                    if (ra < rb) par[rb] = ra;
                    else par[ra] = rb;
                }
            }
            if (a.x1 < b.x1) i++;
            else j++;
        }
    }
    cc.n = 1;
    std::vector<int> lab(nr, 0);
    for (int i = 0; i < nr; i++) {
        const int r = find(i);
        lab[i] = r == i ? cc.n++ : lab[r];
    }
    cc.area.assign(cc.n, 0);
    cc.left.assign(cc.n, INT_MAX);
    cc.top.assign(cc.n, INT_MAX);
    cc.right.assign(cc.n, -1);
    cc.bottom.assign(cc.n, -1);
    cc.side.assign(cc.n, 0);
    for (int y = 0; y < H; y++)
        for (int i = cc.row0[y]; i < cc.row0[y + 1]; i++) {
            RunCC::Run& r = cc.runs[i];
            const int k = lab[i];
            r.lab = k;
            cc.area[k] += r.x1 - r.x0 + 1;
            cc.left[k] = std::min(cc.left[k], r.x0);
            cc.right[k] = std::max(cc.right[k], r.x1);
            cc.top[k] = std::min(cc.top[k], y);
            cc.bottom[k] = std::max(cc.bottom[k], y);
            if (r.x0 == 0 || r.x1 == W - 1) cc.side[k] = 1;
        }
}

// run_cc against OpenCV on masks with blobs, rings, 1-px gaps and diagonal-only contacts (4- and 8-connectivity
// differ there), border-touching shapes and empty rows and columns: the label image and every statistic, exactly
bool run_cc_ok() {
    static const bool ok = []() {
        const cv::Size sizes[4] = {cv::Size(211, 97), cv::Size(640, 360), cv::Size(37, 300), cv::Size(960, 540)};
        cv::RNG rng(424242);
        for (int pass = 0; pass < 3; pass++)
            for (const cv::Size& sz : sizes) {
                cv::Mat m(sz, CV_8U, cv::Scalar(1));
                for (int k = 0; k < 14; k++) {
                    const cv::Point p(rng.uniform(-20, sz.width + 20), rng.uniform(-20, sz.height + 20));
                    const int r = rng.uniform(2, std::max(3, sz.height / 3));
                    if (k % 4 == 0) cv::circle(m, p, r, cv::Scalar(0), rng.uniform(1, 12));
                    else if (k % 4 == 1) cv::rectangle(m, cv::Rect(p.x, p.y, r, r / 2 + 1), cv::Scalar(0), -1);
                    else if (k % 4 == 2)
                        cv::line(m, p, cv::Point(rng.uniform(0, sz.width), rng.uniform(0, sz.height)), cv::Scalar(0), 1);
                    else cv::circle(m, p, r, cv::Scalar(1), -1);
                }
                for (int k = 0; k < 40; k++) {   // diagonal-only contacts and isolated pixels
                    const int x = rng.uniform(1, sz.width - 1), y = rng.uniform(1, sz.height - 1);
                    m.at<uint8_t>(y, x) = 1;
                    m.at<uint8_t>(y - 1, x) = 0;
                    m.at<uint8_t>(y, x - 1) = 0;
                    m.at<uint8_t>(y - 1, x - 1) = static_cast<uint8_t>(k & 1);
                }
                if (pass == 1) m.row(sz.height / 2).setTo(0);
                if (pass == 2) m.col(0).setTo(0);
                cv::Mat lab, st, cen;
                const int n = cv::connectedComponentsWithStats(m, lab, st, cen, 4, CV_32S);
                RunCC cc;
                run_cc(m, cc);
                if (cc.n != n) return false;
                cv::Mat mine(sz, CV_32S, cv::Scalar(0));
                for (int y = 0; y < sz.height; y++)
                    for (int i = cc.row0[y]; i < cc.row0[y + 1]; i++)
                        for (int x = cc.runs[i].x0; x <= cc.runs[i].x1; x++) mine.at<int>(y, x) = cc.runs[i].lab;
                if (cv::countNonZero(mine != lab) != 0) return false;
                for (int k = 1; k < n; k++)
                    if (cc.area[k] != st.at<int>(k, cv::CC_STAT_AREA) || cc.left[k] != st.at<int>(k, cv::CC_STAT_LEFT) ||
                        cc.top[k] != st.at<int>(k, cv::CC_STAT_TOP) ||
                        cc.right[k] - cc.left[k] + 1 != st.at<int>(k, cv::CC_STAT_WIDTH) ||
                        cc.bottom[k] - cc.top[k] + 1 != st.at<int>(k, cv::CC_STAT_HEIGHT))
                        return false;
                for (int y = 0; y < sz.height; y++)   // side: the labels of the first and last columns
                    for (int x : {0, sz.width - 1}) {
                        const int k = lab.at<int>(y, x);
                        if (k > 0 && !cc.side[k]) return false;
                    }
                for (int k = 1; k < n; k++)
                    if (cc.side[k]) {
                        bool any = false;
                        for (int y = 0; y < sz.height && !any; y++)
                            any = lab.at<int>(y, 0) == k || lab.at<int>(y, sz.width - 1) == k;
                        if (!any) return false;
                    }
            }
        return true;
    }();
    return ok;
}
}  // namespace

bool run_cc_active() { return run_cc_ok(); }

PartialOut Core::partial_lines(const cv::Mat& img, const std::vector<const Det*>& dets, double min_area_px,
                               double line_min_px, double line_inlier_px, double region_min_frac) const {
    PartialOut out;
    ProfTimer tr(pf(P_PARTIAL));
    const int h_img = img.rows, w_img = img.cols;
    double a_max = -kInf;
    for (const Det* d : dets) a_max = std::max(a_max, d->has_area ? d->area : 0.0);
    std::vector<const Det*> ring;
    for (const Det* d : dets) {
        const double a = d->has_area ? d->area : 0.0;
        if (d->clipped && a >= std::max(0.25 * a_max, min_area_px)) ring.push_back(d);
    }
    if (ring.empty()) return out;
    // free = 1 - blob: ones, the ring blobs filled with 0, their holes with 1 again (the same
    // pixels drawContours sets in the Python's zeros/1/0 blob)
    pcount(C_PARTIAL);
    std::optional<ProfTimer> tsub(std::in_place, pf(P_PL_FREE));
    cv::Mat freem(h_img, w_img, CV_8U, cv::Scalar(1));
    {
        std::vector<cv::Mat> cs;
        for (const Det* d : ring) cs.push_back(d->contour);
        cv::drawContours(freem, cs, -1, cv::Scalar(0), cv::FILLED);
        std::vector<cv::Mat> hs;
        for (const Det* d : ring)
            for (const cv::Mat& h : d->holes) hs.push_back(h);
        if (!hs.empty()) cv::drawContours(freem, hs, -1, cv::Scalar(1), cv::FILLED);
    }
    // connectedComponents(free, 4): the same labelling with its sizes (np.bincount) and boxes
    tsub.emplace(pf(P_PL_CC));
    // run_cc where it reproduces OpenCV (run_cc_ok), else the label image
    const bool runs = run_cc_ok();
    RunCC rc;
    cv::Mat flab, fst, fcen;
    int n_free = 0;
    std::vector<char> side;
    if (runs) {
        run_cc(freem, rc);
        n_free = rc.n;
        side = rc.side;
    } else {
        n_free = cv::connectedComponentsWithStats(freem, flab, fst, fcen, 4, CV_32S);
        side.assign(std::max(n_free, 1), 0);
        for (int y = 0; y < h_img; y++) {
            side[flab.at<int>(y, 0)] = 1;
            side[flab.at<int>(y, w_img - 1)] = 1;
        }
    }
    auto size_of = [&](int k) { return runs ? rc.area[k] : static_cast<long>(fst.at<int>(k, cv::CC_STAT_AREA)); };
    std::vector<int> cands;
    const double thr = region_min_frac * h_img * w_img;
    for (int k = 1; k < n_free; k++)
        if (!side[k] && static_cast<double>(size_of(k)) >= thr) cands.push_back(k);
    if (cands.empty()) return out;
    tsub.emplace(pf(P_PL_REGION));
    const int cx = std::min(std::max(cfg.partial_cx, 0), w_img - 1);
    const int cy = std::min(std::max(cfg.partial_cy, 0), h_img - 1);
    const int k_pp = runs ? rc.label_at(cx, cy) : flab.at<int>(cy, cx);
    int k = -1;
    if (std::find(cands.begin(), cands.end(), k_pp) != cands.end()) k = k_pp;
    else {
        k = cands[0];
        for (int c : cands)
            if (size_of(c) > size_of(k)) k = c;
    }
    out.has_region = true;
    out.region_how = k == k_pp ? "principal" : "largest";
    out.region_size = size_of(k);
    out.region_ncand = static_cast<int>(cands.size());
    // region = (flab == k): nonzero only inside its box, so the contour and the moments are
    // taken there (findContours' offset gives image coordinates; a binary image's m00, m10,
    // m01 are exact integer sums whatever the order)
    const cv::Rect kb = runs ? cv::Rect(rc.left[k], rc.top[k], rc.right[k] - rc.left[k] + 1, rc.bottom[k] - rc.top[k] + 1)
                             : cv::Rect(fst.at<int>(k, cv::CC_STAT_LEFT), fst.at<int>(k, cv::CC_STAT_TOP),
                                        fst.at<int>(k, cv::CC_STAT_WIDTH), fst.at<int>(k, cv::CC_STAT_HEIGHT));
    const cv::Rect rb = cv::Rect(kb.x - 1, kb.y - 1, kb.width + 2, kb.height + 2) & cv::Rect(0, 0, w_img, h_img);
    cv::Mat region(rb.size(), CV_8U);
    long m00 = 0, m10 = 0, m01 = 0;
    if (runs) {
        region.setTo(0);
        for (int y = rb.y; y < rb.y + rb.height; y++) {
            uint8_t* r = region.ptr<uint8_t>(y - rb.y);
            long cnt = 0, sx = 0;
            for (int i = rc.row0[y]; i < rc.row0[y + 1]; i++) {
                const RunCC::Run& q = rc.runs[i];
                if (q.lab != k) continue;
                const long len = q.x1 - q.x0 + 1;
                std::memset(r + (q.x0 - rb.x), 1, static_cast<size_t>(len));
                cnt += len;
                sx += len * (q.x0 + q.x1) / 2;   // x0 + ... + x1 (len * (x0 + x1) is even)
            }
            m00 += cnt;
            m10 += sx;
            m01 += cnt * y;
        }
    }
    for (int y = 0; !runs && y < rb.height; y++) {
        const int* l = flab.ptr<int>(rb.y + y) + rb.x;
        uint8_t* r = region.ptr<uint8_t>(y);
        long cnt = 0, sx = 0;
        for (int x = 0; x < rb.width; x++) {
            const int on = l[x] == k;
            r[x] = static_cast<uint8_t>(on);
            cnt += on;
            sx += on ? (rb.x + x) : 0;
        }
        m00 += cnt;
        m10 += sx;
        m01 += cnt * (rb.y + y);
    }
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(region, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE, cv::Point(rb.x, rb.y));
    if (contours.empty()) return out;
    int bi = 0;
    double ba = cv::contourArea(contours[0]);
    for (int i = 1; i < static_cast<int>(contours.size()); i++) {
        const double a = cv::contourArea(contours[i]);
        if (a > ba) {
            ba = a;
            bi = i;
        }
    }
    const std::vector<cv::Point>& c = contours[bi];
    const int n = static_cast<int>(c.size());
    if (n < 50) return out;
    if (m00 <= 0) return out;
    const double gx = static_cast<double>(m10) / static_cast<double>(m00),
                 gy = static_cast<double>(m01) / static_cast<double>(m00);
    tsub.emplace(pf(P_PL_FIT));
    const int kk = 8;
    std::vector<char> gL(n), gR(n), gT(n), gB(n);
    const double border = 3.0;
    for (int i = 0; i < n; i++) {
        const double tx = static_cast<double>(c[(i + kk) % n].x) - static_cast<double>(c[((i - kk) % n + n) % n].x);
        const double ty = static_cast<double>(c[(i + kk) % n].y) - static_cast<double>(c[((i - kk) % n + n) % n].y);
        const double ang = std::atan2(ty, tx);
        const bool vert = std::fabs(std::fabs(std::sin(ang))) > cfg.partial_cos30;
        const bool horz = std::fabs(std::cos(ang)) > cfg.partial_cos30;
        const double x = c[i].x, y = c[i].y;
        const bool inside = (x > border) && (x < w_img - 1 - border) && (y > border) && (y < h_img - 1 - border);
        gL[i] = inside && vert && (x < gx);
        gR[i] = inside && vert && (x >= gx);
        gT[i] = inside && horz && (y < gy);
        gB[i] = inside && horz && (y >= gy);
    }
    const std::pair<char, std::vector<char>*> groups[4] = {{'L', &gL}, {'R', &gR}, {'T', &gT}, {'B', &gB}};
    // (2026-11-21) the four sides' fits are independent (each reads the contour and its own group): on par_for when the owner
    // gave one, each into its own slot, appended in side order as the loop did
    bool fitted[4] = {false, false, false, false};
    LineFit fits[4];
    const auto fit_side = [&](int gi) {
        const std::vector<char>& g = *groups[gi].second;
        std::vector<double> pts;
        for (int i = 0; i < n; i++)
            if (g[i]) {
                pts.push_back(c[i].x);
                pts.push_back(c[i].y);
            }
        const int np_ = static_cast<int>(pts.size() / 2);
        if (np_ < 30) return;
        undistort_px(pts.data(), np_);
        LineFit f;
        if (!fit_line_robust(pts, line_inlier_px, f)) return;
        if (f.len < line_min_px * cfg.FRAME_SCALE) return;
        fits[gi] = f;
        fitted[gi] = true;
    };
    if (par_for) par_for(4, fit_side);
    else
        for (int gi = 0; gi < 4; gi++) fit_side(gi);
    for (int gi = 0; gi < 4; gi++)
        if (fitted[gi]) out.lines.emplace_back(groups[gi].first, fits[gi]);
    out.has_lines = !out.lines.empty();
    return out;
}

}  // namespace gn
