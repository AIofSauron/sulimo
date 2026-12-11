// stack_rigid.cpp -- see stack_rigid.hpp. A function-for-function port of flight_client/gate_nine_rigid.py; the
// comments name the Python function each block mirrors.
#include "stack_rigid.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <set>

#include <Eigen/Dense>
#include <opencv2/calib3d.hpp>

namespace gv2 {
namespace stack {

namespace {

const double kNaN = std::numeric_limits<double>::quiet_NaN();
const double kInf = std::numeric_limits<double>::infinity();

// ---------------------------------------------------------------------------------------- the model
struct Model {
    std::array<cv::Vec3d, kIds> pts;
    std::array<int, 8> slot_b, slot_t;
};

double round9(double v) { return std::round(v * 1e9) / 1e9; }

// gate_nine_rigid.build_model
Model build_model() {
    Model m;
    std::vector<std::pair<double, double>> pts;
    for (int fi = 0; fi < 2; fi++) {
        const double cy = fi == 0 ? 0.0 : kOuter;
        std::array<int, 8>& ids = fi == 0 ? m.slot_b : m.slot_t;
        int n = 0;
        for (int si = 0; si < 2; si++) {
            const double h = (si == 0 ? kInner : kOuter) / 2.0;
            const double sq[4][2] = {{-h, +h}, {+h, +h}, {+h, -h}, {-h, -h}};    // TL TR BR BL, +y up
            for (const auto& q : sq) {
                const std::pair<double, double> p(round9(q[0]), round9(q[1] + cy));
                int found = -1;
                for (size_t k = 0; k < pts.size(); k++)
                    if (std::fabs(pts[k].first - p.first) < 1e-7 && std::fabs(pts[k].second - p.second) < 1e-7) {
                        found = static_cast<int>(k);
                        break;
                    }
                if (found < 0) {
                    pts.push_back(p);
                    found = static_cast<int>(pts.size()) - 1;
                }
                ids[static_cast<size_t>(n++)] = found;
            }
        }
    }
    for (size_t k = 0; k < pts.size() && k < static_cast<size_t>(kIds); k++) m.pts[k] = cv::Vec3d(pts[k].first, pts[k].second, 0.0);
    if (pts.size() != static_cast<size_t>(kIds)) throw std::logic_error("stack_rigid: the model is not 14 points");
    return m;
}

const Model& model() {
    static const Model m = build_model();       // constant after the first call; nothing mutates it
    return m;
}

// ----------------------------------------------------------------------- small linear algebra
cv::Matx33d skew(const cv::Vec3d& v) { return cv::Matx33d(0.0, -v[2], v[1], v[2], 0.0, -v[0], -v[1], v[0], 0.0); }

cv::Matx33d rodrigues(const cv::Vec3d& w) {         // gate_nine_rigid.rodrigues
    const double th = cv::norm(w);
    if (th < 1e-12) return cv::Matx33d::eye() + skew(w);
    const cv::Vec3d k = w * (1.0 / th);
    const cv::Matx33d kk = skew(k);
    return cv::Matx33d::eye() + std::sin(th) * kk + (1.0 - std::cos(th)) * (kk * kk);
}

cv::Vec3d rvec_of(const cv::Matx33d& R) {         // gate_nine_rigid.rvec_of
    double c = (R(0, 0) + R(1, 1) + R(2, 2) - 1.0) / 2.0;
    c = std::max(-1.0, std::min(1.0, c));
    const double th = std::acos(c);
    const cv::Vec3d v(R(2, 1) - R(1, 2), R(0, 2) - R(2, 0), R(1, 0) - R(0, 1));
    if (th < 1e-9) return v * 0.5;
    if (M_PI - th < 1e-6) {
        cv::Matx33d a = (R + cv::Matx33d::eye()) * 0.5;
        double k[3] = {std::sqrt(std::max(a(0, 0), 0.0)), std::sqrt(std::max(a(1, 1), 0.0)), std::sqrt(std::max(a(2, 2), 0.0))};
        int i = 0;
        for (int j = 1; j < 3; j++)
            if (k[j] > k[i]) i = j;
        k[i] = std::max(k[i], 1e-12);
        for (int j = 0; j < 3; j++)
            if (j != i) k[j] = std::copysign(k[j], a(i, j));
        const double nk = std::sqrt(k[0] * k[0] + k[1] * k[1] + k[2] * k[2]);
        return cv::Vec3d(th * k[0] / nk, th * k[1] / nk, th * k[2] / nk);
    }
    return v * (th / (2.0 * std::sin(th)));
}

// ------------------------------------------------------------------------------ observations
// gate_nine_rigid.corner_sigma: the 1-sigma of one measured corner, or -1 for a corner that is not a measurement
double corner_sigma(const std::string& src, int vis, const Config& cfg) {
    if (src.rfind("derived", 0) == 0 || src.empty() || src == "none") return -1.0;
    double sg;
    if (src.rfind("quad", 0) == 0) sg = cfg.sigma_quad;
    else if (src.rfind("line", 0) == 0) sg = cfg.sigma_line;
    else if (src.rfind("net", 0) == 0) sg = cfg.sigma_net;
    else sg = cfg.sigma_other;
    return sg * (vis == 1 ? cfg.unconfirmed_scale : 1.0);
}

// gate_nine_rigid.undistort: DISTORTED pixels -> the ideal pinhole's pixels, same K
std::vector<cv::Point2d> undistort(const std::vector<cv::Point2d>& uv, const cv::Matx33d& K, const cv::Mat& dist) {
    bool any = false;
    if (!dist.empty()) {
        cv::Mat d;
        dist.convertTo(d, CV_64F);
        for (int i = 0; i < static_cast<int>(d.total()); i++) any = any || d.at<double>(i) != 0.0;
    }
    if (!any || uv.empty()) return uv;
    cv::Mat d;
    dist.convertTo(d, CV_64F);
    d = d.reshape(1, 1);
    std::vector<cv::Point2d> out;
    cv::undistortPoints(uv, out, cv::Mat(K), d, cv::noArray(), cv::Mat(K));
    return out;
}

// ------------------------------------------------------------------------ the least squares
using Obs = std::vector<cv::Point2d>;

struct Project {                                    // gate_nine_rigid._project
    std::vector<cv::Point2d> uv;
    std::vector<cv::Vec3d> pc;
};

Project project(const std::vector<cv::Vec3d>& P, const cv::Matx33d& R, const cv::Vec3d& t, const cv::Matx33d& K) {
    Project o;
    for (const cv::Vec3d& p : P) {
        const cv::Vec3d c = R * p + t;
        o.pc.push_back(c);
        o.uv.emplace_back(K(0, 0) * c[0] / c[2] + K(0, 2), K(1, 1) * c[1] / c[2] + K(1, 2));
    }
    return o;
}

std::vector<cv::Vec3d> pts_of(const std::vector<int>& ids) {
    std::vector<cv::Vec3d> p;
    for (int i : ids) p.push_back(model().pts[static_cast<size_t>(i)]);
    return p;
}

// gate_nine_rigid._jacobian: d(projection)/d[rotation (left, camera axes), translation], (2n, 6)
Eigen::MatrixXd jacobian(const std::vector<cv::Vec3d>& P, const cv::Matx33d& R, const cv::Vec3d& t, const cv::Matx33d& K) {
    const size_t n = P.size();
    Eigen::MatrixXd jac = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(2 * n), 6);
    const double fx = K(0, 0), fy = K(1, 1);
    for (size_t i = 0; i < n; i++) {
        const cv::Vec3d rp = R * P[i];
        const cv::Vec3d pc = rp + t;
        const double x = pc[0], y = pc[1], z = pc[2];
        const double jp[2][3] = {{fx / z, 0.0, -fx * x / (z * z)}, {0.0, fy / z, -fy * y / (z * z)}};
        const cv::Matx33d sk = skew(rp);
        for (int r = 0; r < 2; r++) {
            for (int c = 0; c < 3; c++) {
                double s = 0.0;
                for (int k = 0; k < 3; k++) s += jp[r][k] * sk(k, c);
                jac(static_cast<Eigen::Index>(2 * i + static_cast<size_t>(r)), c) = -s;
                jac(static_cast<Eigen::Index>(2 * i + static_cast<size_t>(r)), 3 + c) = jp[r][c];
            }
        }
    }
    return jac;
}

double huber_w(double e, double k) { return e <= k ? 1.0 : k / std::max(e, 1e-12); }
double robust_cost(const std::vector<double>& e, double k) {
    double s = 0.0;
    for (double v : e) s += v <= k ? 0.5 * v * v : k * (v - 0.5 * k);
    return s;
}

struct Residuals {
    Eigen::VectorXd r;                  // interleaved u, v
    std::vector<double> e;              // |r_i| / sigma_i
    bool front = true;                  // all z > 1e-3
};

Residuals residuals(const std::vector<cv::Vec3d>& P, const Obs& uv, const std::vector<double>& sig, const cv::Matx33d& R,
                    const cv::Vec3d& t, const cv::Matx33d& K) {
    Residuals o;
    const Project pr = project(P, R, t, K);
    o.r.resize(static_cast<Eigen::Index>(2 * P.size()));
    for (size_t i = 0; i < P.size(); i++) {
        const double du = pr.uv[i].x - uv[i].x, dv = pr.uv[i].y - uv[i].y;
        o.r(static_cast<Eigen::Index>(2 * i)) = du;
        o.r(static_cast<Eigen::Index>(2 * i + 1)) = dv;
        o.e.push_back(std::sqrt(du * du + dv * dv) / sig[i]);
        if (pr.pc[i][2] <= 1e-3) o.front = false;
    }
    return o;
}

struct Refined {
    cv::Matx33d R;
    cv::Vec3d t;
    double cost;
    bool ok;
};

// gate_nine_rigid.refine: Huber-weighted Levenberg-Marquardt from (R0, t0)
Refined refine(const std::vector<cv::Vec3d>& P, const Obs& uv, const std::vector<double>& sig, const cv::Matx33d& R0,
               const cv::Vec3d& t0, const cv::Matx33d& K, const Config& cfg) {
    cv::Matx33d R = R0;
    cv::Vec3d t = t0;
    double lam = 1e-3;
    Residuals res = residuals(P, uv, sig, R, t, K);
    if (!res.front) return {R, t, kInf, false};
    double cost = robust_cost(res.e, cfg.huber_px);
    const Eigen::Index n = static_cast<Eigen::Index>(P.size());
    for (int it = 0; it < cfg.iters; it++) {
        const Eigen::MatrixXd jac = jacobian(P, R, t, K);
        Eigen::VectorXd wr(2 * n);
        for (Eigen::Index i = 0; i < n; i++) {
            const double w = huber_w(res.e[static_cast<size_t>(i)], cfg.huber_px) / (sig[static_cast<size_t>(i)] * sig[static_cast<size_t>(i)]);
            wr(2 * i) = wr(2 * i + 1) = w;
        }
        const Eigen::MatrixXd h = jac.transpose() * wr.asDiagonal() * jac;
        const Eigen::VectorXd g = jac.transpose() * (wr.array() * res.r.array()).matrix();
        bool have = false;
        cv::Matx33d Rn;
        cv::Vec3d tn;
        Residuals rn;
        double cn = 0.0;
        Eigen::VectorXd d(6);
        for (int tr = 0; tr < 12; tr++) {
            Eigen::MatrixXd a = h;
            for (int i = 0; i < 6; i++) a(i, i) += lam * std::max(h(i, i), 1e-9);
            Eigen::PartialPivLU<Eigen::MatrixXd> lu(a);
            if (!(std::fabs(lu.determinant()) > 0.0)) {           // numpy raises LinAlgError on an exactly singular matrix
                lam *= 10.0;
                continue;
            }
            d = -lu.solve(g);
            Rn = rodrigues(cv::Vec3d(d(0), d(1), d(2))) * R;
            tn = cv::Vec3d(t[0] + d(3), t[1] + d(4), t[2] + d(5));
            rn = residuals(P, uv, sig, Rn, tn, K);
            if (rn.front) {
                cn = robust_cost(rn.e, cfg.huber_px);
                if (cn <= cost) {
                    have = true;
                    break;
                }
            }
            lam *= 10.0;
        }
        if (!have) break;
        R = Rn;
        t = tn;
        res = rn;
        lam = std::max(lam / 10.0, 1e-9);
        const double dn = d.norm();
        const bool done = std::fabs(cost - cn) <= 1e-12 * std::max(1.0, cost) && dn < 1e-9;
        cost = cn;
        if (done || dn < 1e-10) break;
    }
    return {R, t, cost, true};
}

// gate_nine_rigid._seeds: the IPPE twins and SQPNP of the planar point set (duplicates averaged)
std::vector<std::pair<cv::Matx33d, cv::Vec3d>> seeds(const std::vector<cv::Vec3d>& P, const Obs& uv, const cv::Matx33d& K) {
    std::vector<std::pair<cv::Matx33d, cv::Vec3d>> out;
    std::vector<std::vector<size_t>> groups;
    std::map<std::pair<long, long>, size_t> key;
    for (size_t i = 0; i < P.size(); i++) {
        const std::pair<long, long> k(std::lround(P[i][0] * 1e6), std::lround(P[i][1] * 1e6));
        auto f = key.find(k);
        if (f == key.end()) {
            key[k] = groups.size();
            groups.push_back({i});
        } else {
            groups[f->second].push_back(i);
        }
    }
    if (groups.size() < 4) return out;
    std::vector<cv::Point3d> obj;
    std::vector<cv::Point2d> img;
    for (const auto& g : groups) {
        obj.emplace_back(P[g[0]][0], P[g[0]][1], P[g[0]][2]);
        double u = 0.0, v = 0.0;
        for (size_t i : g) {
            u += uv[i].x;
            v += uv[i].y;
        }
        img.emplace_back(u / static_cast<double>(g.size()), v / static_cast<double>(g.size()));
    }
    for (cv::SolvePnPMethod flag : {cv::SOLVEPNP_IPPE, cv::SOLVEPNP_SQPNP}) {
        std::vector<cv::Mat> rvs, tvs;
        try {
            cv::solvePnPGeneric(obj, img, cv::Mat(K), cv::noArray(), rvs, tvs, false, flag);
        } catch (const cv::Exception&) {
            continue;
        }
        for (size_t j = 0; j < rvs.size() && j < tvs.size(); j++) {
            cv::Mat rm, tm;
            rvs[j].convertTo(rm, CV_64F);
            tvs[j].convertTo(tm, CV_64F);
            const cv::Vec3d rv(rm.at<double>(0), rm.at<double>(1), rm.at<double>(2));
            const cv::Vec3d tv(tm.at<double>(0), tm.at<double>(1), tm.at<double>(2));
            bool fin = true;
            for (int i = 0; i < 3; i++) fin = fin && std::isfinite(rv[i]) && std::isfinite(tv[i]);
            if (!fin || tv[2] <= 0.0) continue;
            cv::Mat Rm;
            cv::Rodrigues(cv::Mat(rv), Rm);
            cv::Matx33d R;
            for (int a = 0; a < 3; a++)
                for (int b = 0; b < 3; b++) R(a, b) = Rm.at<double>(a, b);
            out.emplace_back(R, tv);
        }
    }
    return out;
}

// gate_nine_rigid._covariance
cv::Matx<double, 6, 6> covariance(const std::vector<cv::Vec3d>& P, const std::vector<double>& sig, const cv::Matx33d& R,
                                  const cv::Vec3d& t, const cv::Matx33d& K) {
    const Eigen::MatrixXd jac = jacobian(P, R, t, K);
    Eigen::VectorXd wr(static_cast<Eigen::Index>(2 * P.size()));
    for (size_t i = 0; i < P.size(); i++) wr(static_cast<Eigen::Index>(2 * i)) = wr(static_cast<Eigen::Index>(2 * i + 1)) = 1.0 / (sig[i] * sig[i]);
    const Eigen::MatrixXd h = jac.transpose() * wr.asDiagonal() * jac;
    cv::Matx<double, 6, 6> out;
    Eigen::PartialPivLU<Eigen::MatrixXd> lu(h);
    if (!(std::fabs(lu.determinant()) > 0.0)) {
        for (int i = 0; i < 6; i++)
            for (int j = 0; j < 6; j++) out(i, j) = kInf;
        return out;
    }
    const Eigen::MatrixXd inv = lu.inverse();
    for (int i = 0; i < 6; i++)
        for (int j = 0; j < 6; j++) out(i, j) = inv(i, j);
    return out;
}

cv::Vec3d down_of(const cv::Vec3d* d) {             // gate_nine_rigid._down
    if (!d) return cv::Vec3d(0.0, 1.0, 0.0);
    const double n = std::max(cv::norm(*d), 1e-12);
    return cv::Vec3d((*d)[0] / n, (*d)[1] / n, (*d)[2] / n);
}

double up_cos_of(const cv::Matx33d& R, const cv::Vec3d* down) {
    const cv::Vec3d d = down_of(down);
    return -(R(0, 1) * d[0] + R(1, 1) * d[1] + R(2, 1) * d[2]);
}

bool up_ok(const cv::Matx33d& R, const cv::Vec3d* down, const Config& cfg) { return up_cos_of(R, down) >= cfg.up_cos_min; }

// ---------------------------------------------------------------------------------- the pool
struct Pool {
    Obs uv;
    std::vector<double> sig;
    std::vector<int> set_idx, label_b, label_t;
    int n_sets = 0;
};

// gate_nine_rigid.build_pool
Pool build_pool(const std::vector<CornerSet>& sets, const cv::Matx33d& K, const cv::Mat& dist, const Config& cfg) {
    struct Raw {
        int k, s;
        cv::Point2d u;
        double sg;
    };
    std::vector<Raw> raw;
    for (size_t k = 0; k < sets.size(); k++)
        for (int s = 0; s < 8; s++) {
            const cv::Point2d& u = sets[k].uv8[static_cast<size_t>(s)];
            if (!(std::isfinite(u.x) && std::isfinite(u.y))) continue;
            const double sg = corner_sigma(sets[k].src8[static_cast<size_t>(s)], sets[k].vis8[static_cast<size_t>(s)], cfg);
            if (sg < 0.0) continue;
            raw.push_back({static_cast<int>(k), s, u, sg});
        }
    Pool p;
    p.n_sets = static_cast<int>(sets.size());
    if (raw.empty()) return p;
    std::vector<cv::Point2d> in;
    for (const Raw& r : raw) in.push_back(r.u);
    const std::vector<cv::Point2d> und = undistort(in, K, dist);
    const Model& m = model();
    for (size_t j = 0; j < raw.size(); j++) {
        const Raw& r = raw[j];
        const cv::Point2d& u = und[j];
        int dup = -1;
        for (size_t i = 0; i < p.uv.size(); i++)
            if (p.set_idx[i] != r.k && std::hypot(p.uv[i].x - u.x, p.uv[i].y - u.y) < cfg.dedup_px) {
                dup = static_cast<int>(i);
                break;
            }
        if (dup >= 0) {
            const size_t d = static_cast<size_t>(dup);
            if (r.sg < p.sig[d]) {                  // the same corner twice: keep the better measured one
                p.uv[d] = u;
                p.sig[d] = r.sg;
                p.set_idx[d] = r.k;
                p.label_b[d] = m.slot_b[static_cast<size_t>(r.s)];
                p.label_t[d] = m.slot_t[static_cast<size_t>(r.s)];
            }
            continue;
        }
        p.uv.push_back(u);
        p.sig.push_back(r.sg);
        p.set_idx.push_back(r.k);
        p.label_b.push_back(m.slot_b[static_cast<size_t>(r.s)]);
        p.label_t.push_back(m.slot_t[static_cast<size_t>(r.s)]);
    }
    return p;
}

double gate_px(const cv::Vec3d& t, const cv::Matx33d& K, int level, const Config& cfg) {   // _gate_px
    const double s = K(0, 0) * kOuter / std::max(cv::norm(t), 0.5);
    return cfg.gate_px_fixed[level] + cfg.gate_frac[level] * s;
}

// gate_nine_rigid.assign_by_geometry: pool index -> model id (or -1)
std::vector<int> assign_by_geometry(const Pool& pool, const cv::Matx33d& R, const cv::Vec3d& t, const cv::Matx33d& K, double gate) {
    std::vector<cv::Vec3d> all(model().pts.begin(), model().pts.end());
    const Project pr = project(all, R, t, K);
    const size_t n = pool.uv.size();
    std::vector<int> best(n, -1);
    std::vector<double> bd(n, kInf);
    for (size_t i = 0; i < n; i++) {
        int j = 0;
        double dj = kInf;
        for (int q = 0; q < kIds; q++) {
            double d = std::hypot(pr.uv[static_cast<size_t>(q)].x - pool.uv[i].x, pr.uv[static_cast<size_t>(q)].y - pool.uv[i].y);
            if (pr.pc[static_cast<size_t>(q)][2] <= 0.2) d = kInf;
            if (d < dj) {                                   // np.argmin: the first minimum
                dj = d;
                j = q;
            }
        }
        if (dj <= gate) {
            best[i] = j;
            bd[i] = dj;
        }
    }
    for (int j = 0; j < kIds; j++) {
        std::vector<size_t> who;
        for (size_t i = 0; i < n; i++)
            if (best[i] == j) who.push_back(i);
        if (who.size() > 1) {
            size_t keep = who[0];
            for (size_t i : who)
                if (bd[i] < bd[keep]) keep = i;
            for (size_t i : who)
                if (i != keep) best[i] = -1;
        }
    }
    return best;
}

bool collinear(const std::vector<int>& ids) {             // _collinear
    std::set<int> u(ids.begin(), ids.end());
    if (u.size() < 3) return true;
    Eigen::MatrixXd p(static_cast<Eigen::Index>(u.size()), 2);
    Eigen::Index r = 0;
    double mx = 0.0, my = 0.0;
    for (int i : u) {
        p(r, 0) = model().pts[static_cast<size_t>(i)][0];
        p(r, 1) = model().pts[static_cast<size_t>(i)][1];
        mx += p(r, 0);
        my += p(r, 1);
        r++;
    }
    mx /= static_cast<double>(u.size());
    my /= static_cast<double>(u.size());
    p.col(0).array() -= mx;
    p.col(1).array() -= my;
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(p);
    int rank = 0;
    for (Eigen::Index i = 0; i < svd.singularValues().size(); i++)
        if (svd.singularValues()(i) > 1e-6) rank++;
    return rank < 2;
}

struct Pose {
    cv::Matx33d R;
    cv::Vec3d t;
    double cost;
};

// gate_nine_rigid._fit_ids: seeds (IPPE twins, SQPNP, or a warm start) refined; the best that passes the up test
bool fit_ids(const std::vector<int>& ids, const Obs& uv, const std::vector<double>& sig, const cv::Matx33d& K, const cv::Vec3d* down,
             const Config& cfg, const Pose* start, Pose* out) {
    const std::vector<cv::Vec3d> P = pts_of(ids);
    std::vector<std::pair<cv::Matx33d, cv::Vec3d>> sd;
    if (start) sd.emplace_back(start->R, start->t);
    else sd = seeds(P, uv, K);
    std::vector<Pose> cands;
    for (const auto& s : sd) {
        const Refined r = refine(P, uv, sig, s.first, s.second, K, cfg);
        if (r.ok && std::isfinite(r.cost)) cands.push_back({r.R, r.t, r.cost});
    }
    if (cands.empty()) return false;
    std::stable_sort(cands.begin(), cands.end(), [](const Pose& a, const Pose& b) { return a.cost < b.cost; });
    for (const Pose& c : cands)
        if (up_ok(c.R, down, cfg)) {
            *out = c;
            return true;
        }
    *out = cands[0];
    return true;
}

template <class T>
std::vector<T> take(const std::vector<T>& v, const std::vector<size_t>& idx) {
    std::vector<T> o;
    for (size_t i : idx) o.push_back(v[i]);
    return o;
}

bool columns_overlap(const CornerSet& a, const CornerSet& b, const Config& cfg) {   // _columns_overlap
    return std::min(a.bbox[2], b.bbox[2]) - std::max(a.bbox[0], b.bbox[0]) >
           cfg.x_overlap_min * std::min(a.bbox[2] - a.bbox[0], b.bbox[2] - b.bbox[0]);
}

double box_iou(const double* a, const double* b) {              // _box_iou
    const double ix = std::max(0.0, std::min(a[2], b[2]) - std::max(a[0], b[0]));
    const double iy = std::max(0.0, std::min(a[3], b[3]) - std::max(a[1], b[1]));
    const double inter = ix * iy;
    const double uni = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
    return uni > 0.0 ? inter / uni : 0.0;
}

size_t distinct(const std::vector<int>& v) { return std::set<int>(v.begin(), v.end()).size(); }

// gate_nine_rigid._seed_poses: each candidate alone as frame b or t, each column-overlapping pair as (b, t) and (t, b)
std::vector<Pose> seed_poses(const Pool& pool, const cv::Matx33d& K, const cv::Vec3d* down, const Config& cfg,
                             const std::vector<CornerSet>& sets) {
    std::vector<Pose> out;
    std::vector<std::vector<size_t>> members(static_cast<size_t>(pool.n_sets));
    for (size_t i = 0; i < pool.uv.size(); i++) members[static_cast<size_t>(pool.set_idx[i])].push_back(i);
    for (size_t k = 0; k < members.size(); k++) {
        for (int which = 0; which < 2; which++) {
            const std::vector<int>& lab = which == 0 ? pool.label_b : pool.label_t;
            const std::vector<int> l = take(lab, members[k]);
            if (distinct(l) >= 4 && !collinear(l)) {
                Pose f;
                if (fit_ids(l, take(pool.uv, members[k]), take(pool.sig, members[k]), K, down, cfg, nullptr, &f)) out.push_back(f);
            }
        }
    }
    for (size_t a = 0; a < members.size(); a++)
        for (size_t b = a + 1; b < members.size(); b++) {
            if (members[a].size() < 2 || members[b].size() < 2 || !columns_overlap(sets[a], sets[b], cfg)) continue;
            if (box_iou(sets[a].bbox, sets[b].bbox) > cfg.pair_iou_max) continue;
            for (int which = 0; which < 2; which++) {
                const std::vector<int>& la = which == 0 ? pool.label_b : pool.label_t;
                const std::vector<int>& lb = which == 0 ? pool.label_t : pool.label_b;
                std::vector<size_t> m = members[a];
                m.insert(m.end(), members[b].begin(), members[b].end());
                std::vector<int> lab = take(la, members[a]);
                const std::vector<int> lbm = take(lb, members[b]);
                lab.insert(lab.end(), lbm.begin(), lbm.end());
                if (distinct(lab) >= 5 && !collinear(lab)) {
                    Pose f;
                    if (fit_ids(lab, take(pool.uv, m), take(pool.sig, m), K, down, cfg, nullptr, &f)) out.push_back(f);
                }
            }
        }
    return out;
}

struct Hyp {
    int n_in;
    double cost;
    cv::Matx33d R;
    cv::Vec3d t;
    std::vector<int> a;
    std::vector<size_t> sel;
};

// gate_nine_rigid._finalise
Fit finalise(const Pool& pool, const std::vector<int>& a, const std::vector<size_t>& sel, const cv::Matx33d& R, const cv::Vec3d& t,
             const cv::Matx33d& K, const cv::Vec3d* down, const Config& cfg) {
    Fit fit;
    fit.n_obs = static_cast<int>(pool.uv.size());
    std::vector<int> ids;
    for (size_t i : sel) ids.push_back(a[i]);
    const std::vector<cv::Vec3d> P = pts_of(ids);
    const Obs uv = take(pool.uv, sel);
    const std::vector<double> sg = take(pool.sig, sel);
    const Project pr = project(P, R, t, K);
    std::vector<double> px;
    for (size_t i = 0; i < P.size(); i++) px.push_back(std::hypot(pr.uv[i].x - uv[i].x, pr.uv[i].y - uv[i].y));
    fit.R = R;
    fit.t = t;
    const std::set<int> u(ids.begin(), ids.end());
    fit.used_ids.assign(u.begin(), u.end());
    fit.n_used = static_cast<int>(sel.size());
    fit.n_distinct = static_cast<int>(u.size());
    double s2 = 0.0, mx = 0.0;
    for (double v : px) {
        s2 += v * v;
        mx = std::max(mx, v);
    }
    fit.rms_px = std::sqrt(s2 / static_cast<double>(px.size()));
    fit.max_px = mx;
    const int dof = std::max(2 * static_cast<int>(sel.size()) - 6, 1);
    double chi2 = 0.0;
    std::vector<double> e;
    for (size_t i = 0; i < px.size(); i++) {
        chi2 += (px[i] / sg[i]) * (px[i] / sg[i]);
        e.push_back(px[i] / sg[i]);
    }
    fit.chi2_scale = 2 * static_cast<int>(sel.size()) > 6 ? std::max(1.0, chi2 / dof) : 1.0;
    fit.cost = robust_cost(e, cfg.huber_px) / dof;
    fit.cov6 = covariance(P, sg, R, t, K) * fit.chi2_scale;
    fit.obs_ids = ids;
    for (size_t i : sel) fit.obs_set.push_back(pool.set_idx[i]);
    int nrel = 0;
    for (size_t j = 0; j < sel.size(); j++)
        if (ids[j] != pool.label_b[sel[j]] && ids[j] != pool.label_t[sel[j]]) nrel++;
    fit.n_relabelled = nrel;
    const cv::Vec3d d = down_of(down);
    fit.up_cos = up_cos_of(R, down);
    fit.tilt = std::fabs(R(0, 2) * d[0] + R(1, 2) * d[1] + R(2, 2) * d[2]);
    std::map<int, int> per;
    for (int s : fit.obs_set) per[s]++;
    int ns = 0;
    for (const auto& kv : per)
        if (kv.second >= cfg.min_per_set) ns++;
    fit.n_sets_used = ns;
    fit.has_pose = true;
    fit.ok = true;
    return fit;
}

// gate_nine_rigid.fit_stack
Fit fit_stack(const std::vector<CornerSet>& sets, const cv::Matx33d& K, const cv::Mat& dist, const cv::Vec3d* down,
              const Config& cfg) {
    const Pool pool = build_pool(sets, K, dist, cfg);
    Fit fail;
    fail.n_obs = static_cast<int>(pool.uv.size());
    if (static_cast<int>(pool.uv.size()) < cfg.min_distinct) {
        fail.reason = "corners: " + std::to_string(pool.uv.size());
        return fail;
    }
    const std::vector<Pose> all_seeds = seed_poses(pool, K, down, cfg, sets);
    if (all_seeds.empty()) {
        fail.reason = "no seed";
        return fail;
    }
    // seeds that are the same pose (within 1 % in translation and 0.02 rad) would run the same hypothesis again
    std::vector<Pose> sd;
    for (const Pose& q : all_seeds) {
        bool fresh = true;
        for (const Pose& u : sd)
            if (!(cv::norm(q.t - u.t) > 0.01 * cv::norm(u.t) || cv::norm(rvec_of(q.R * u.R.t())) > 0.02)) {
                fresh = false;
                break;
            }
        if (fresh) sd.push_back(q);
    }
    std::vector<Hyp> results;
    for (const Pose& s : sd) {
        cv::Matx33d R = s.R;
        cv::Vec3d t = s.t;
        bool ok = true;
        for (int level = 0; level < 3; level++) {
            const std::vector<int> a = assign_by_geometry(pool, R, t, K, gate_px(t, K, level, cfg));
            std::vector<size_t> sel;
            for (size_t i = 0; i < a.size(); i++)
                if (a[i] >= 0) sel.push_back(i);
            const std::vector<int> ids = take(a, sel);
            if (static_cast<int>(distinct(ids)) < cfg.min_distinct || collinear(ids)) {
                ok = false;
                break;
            }
            const Pose st{R, t, 0.0};
            Pose f;
            if (!fit_ids(ids, take(pool.uv, sel), take(pool.sig, sel), K, down, cfg, &st, &f)) {
                ok = false;
                break;
            }
            R = f.R;
            t = f.t;
        }
        if (!ok) continue;
        const std::vector<int> a = assign_by_geometry(pool, R, t, K, gate_px(t, K, 2, cfg));
        std::vector<size_t> sel;
        for (size_t i = 0; i < a.size(); i++)
            if (a[i] >= 0) sel.push_back(i);
        {
            const std::vector<cv::Vec3d> P = pts_of(take(a, sel));
            const Project pr = project(P, R, t, K);
            std::vector<size_t> kept;
            for (size_t j = 0; j < sel.size(); j++) {
                const size_t i = sel[j];
                const double e = std::hypot(pr.uv[j].x - pool.uv[i].x, pr.uv[j].y - pool.uv[i].y) / pool.sig[i];
                if (e <= cfg.outlier_sigma) kept.push_back(i);
            }
            sel = kept;
        }
        const std::vector<int> ids = take(a, sel);
        if (static_cast<int>(distinct(ids)) < cfg.min_distinct || collinear(ids)) continue;
        const Pose st{R, t, 0.0};
        Pose f;
        if (!fit_ids(ids, take(pool.uv, sel), take(pool.sig, sel), K, down, cfg, &st, &f)) continue;
        results.push_back({static_cast<int>(sel.size()), f.cost / static_cast<double>(std::max(2 * static_cast<int>(sel.size()) - 6, 1)),
                           f.R, f.t, a, sel});
    }
    if (results.empty()) {
        fail.reason = "no hypothesis kept " + std::to_string(cfg.min_distinct) + " distinct corners";
        return fail;
    }
    std::stable_sort(results.begin(), results.end(), [](const Hyp& x, const Hyp& y) {
        if (x.n_in != y.n_in) return x.n_in > y.n_in;
        return std::round(x.cost * 1e9) < std::round(y.cost * 1e9);     // costs equal to 1e-9 tie: the seed order decides
    });
    const Hyp& best = results[0];
    Fit fit = finalise(pool, best.a, best.sel, best.R, best.t, K, down, cfg);
    const Hyp* alt = nullptr;
    for (size_t i = 1; i < results.size(); i++) {
        const Hyp& r2 = results[i];
        if (cv::norm(r2.t - best.t) > 0.05 * cv::norm(best.t) || cv::norm(rvec_of(r2.R * best.R.t())) > 0.1) {
            alt = &r2;
            break;
        }
    }
    fit.alt_cost = alt ? alt->cost : kInf;
    fit.ambiguous = alt && alt->n_in >= best.n_in && alt->cost < cfg.ambiguity_ratio * std::max(best.cost, 1e-9) && up_ok(alt->R, down, cfg);
    return fit;
}

// gate_nine_rigid.accept: (ok, reason)
std::pair<bool, std::string> accept(const Fit& fit, const Config& cfg) {
    char buf[96];
    if (!fit.ok) return {false, fit.reason.empty() ? "no fit" : fit.reason};
    if (fit.n_sets_used < 2) return {false, "one candidate's corners only"};
    if (fit.up_cos < cfg.up_cos_min) {
        std::snprintf(buf, sizeof buf, "up %.2f", fit.up_cos);
        return {false, buf};
    }
    if (fit.ambiguous) return {false, "ambiguous hypotheses"};
    if (fit.rms_px > cfg.max_rms_px) {
        std::snprintf(buf, sizeof buf, "rms %.2f", fit.rms_px);
        return {false, buf};
    }
    if (fit.max_px > cfg.max_max_px) {
        std::snprintf(buf, sizeof buf, "max %.2f", fit.max_px);
        return {false, buf};
    }
    if (fit.tilt > cfg.tilt_max) {
        std::snprintf(buf, sizeof buf, "tilt %.2f", fit.tilt);
        return {false, buf};
    }
    const double rng = cv::norm(fit.centre_cam('b'));
    const double rs = fit.range_sigma('b');
    if (!(rs <= cfg.max_range_sigma_frac * rng)) {
        std::snprintf(buf, sizeof buf, "range sigma %.0f%%", 100.0 * rs / std::max(rng, 1e-9));
        return {false, buf};
    }
    return {true, "ok"};
}

}  // namespace

// ------------------------------------------------------------------------------------ Fit
CornerSet::CornerSet() {
    for (auto& u : uv8) u = cv::Point2d(kNaN, kNaN);
    for (auto& s : src8) s = "none";
}

namespace {
cv::Vec3d centre_of(char frame) { return cv::Vec3d(0.0, frame == 't' ? kOuter : 0.0, 0.0); }
}  // namespace

cv::Vec3d Fit::centre_cam(char frame) const { return R * centre_of(frame) + t; }

namespace {
// StackFit._centre_jac: (centre in camera, d centre / d [rotation, translation] as 3x6)
void centre_jac(const Fit& f, char frame, cv::Vec3d* a, cv::Matx<double, 3, 6>* jac) {
    const cv::Vec3d rc = f.R * centre_of(frame);
    *a = rc + f.t;
    const cv::Matx33d sk = skew(rc);
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            (*jac)(i, j) = -sk(i, j);
            (*jac)(i, 3 + j) = i == j ? 1.0 : 0.0;
        }
}
}  // namespace

cv::Matx33d Fit::centre_cov(char frame) const {
    cv::Vec3d a;
    cv::Matx<double, 3, 6> jac;
    centre_jac(*this, frame, &a, &jac);
    return jac * cov6 * jac.t();
}

double Fit::range_sigma(char frame) const {
    cv::Vec3d a;
    cv::Matx<double, 3, 6> jac;
    centre_jac(*this, frame, &a, &jac);
    const double n = std::max(cv::norm(a), 1e-12);
    const cv::Vec3d u(a[0] / n, a[1] / n, a[2] / n);
    const cv::Matx33d s = jac * cov6 * jac.t();
    const cv::Vec3d su = s * u;
    return std::sqrt(std::max(u.dot(su), 0.0));
}

cv::Vec3d Fit::normal_cam() const { return cv::Vec3d(R(0, 2), R(1, 2), R(2, 2)); }

double Fit::normal_sigma_rad() const {
    const cv::Vec3d n = normal_cam();
    const cv::Matx33d s = skew(n);
    cv::Matx33d top;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) top(i, j) = cov6(i, j);
    const cv::Matx33d c = s * top * s.t();
    return std::sqrt(std::max((c(0, 0) + c(1, 1) + c(2, 2)) / 2.0, 0.0));
}

// ------------------------------------------------------------------------------- the entry point
Found find_stack(const std::vector<CornerSet>& sets, const cv::Matx33d& K, const cv::Mat& dist, const cv::Vec3d* down_cv,
                 const Config& cfg) {
    Found out;
    if (sets.size() < 2) {
        out.fit.reason = "candidates: " + std::to_string(sets.size());
        out.reason = out.fit.reason;
        return out;
    }
    out.fit = fit_stack(sets, K, dist, down_cv, cfg);
    const std::pair<bool, std::string> a = accept(out.fit, cfg);
    out.accepted = a.first;
    out.reason = a.second;
    if (a.first) {
        const double rb = cv::norm(out.fit.centre_cam('b')), rt = cv::norm(out.fit.centre_cam('t'));
        out.fit.anchor = rb <= rt ? 'b' : 't';                // choose_anchor
    }
    return out;
}

std::vector<size_t> select_sets(const std::vector<CornerSet>& sets, const Config& cfg) {
    std::vector<size_t> all;
    for (size_t i = 0; i < sets.size(); i++) all.push_back(i);
    if (static_cast<int>(sets.size()) <= cfg.max_sets) return all;
    std::vector<std::vector<cv::Point2d>> pts(sets.size());
    for (size_t k = 0; k < sets.size(); k++)
        for (size_t s = 0; s < 8; s++) {
            const cv::Point2d& u = sets[k].uv8[s];
            if (std::isfinite(u.x) && std::isfinite(u.y) && corner_sigma(sets[k].src8[s], sets[k].vis8[s], cfg) >= 0.0) pts[k].push_back(u);
        }
    std::vector<size_t> chosen;
    std::vector<cv::Point2d> covered;
    while (static_cast<int>(chosen.size()) < cfg.max_sets) {
        int best = -1, best_new = -1, best_own = -1;
        for (size_t k = 0; k < sets.size(); k++) {
            if (std::find(chosen.begin(), chosen.end(), k) != chosen.end()) continue;
            int nw = 0;
            for (const cv::Point2d& p : pts[k]) {
                bool fresh = true;
                for (const cv::Point2d& c : covered)
                    if (std::hypot(p.x - c.x, p.y - c.y) < cfg.dedup_px) {
                        fresh = false;
                        break;
                    }
                nw += fresh;
            }
            const int own = static_cast<int>(pts[k].size());
            if (best < 0 || nw > best_new || (nw == best_new && own > best_own)) {      // ties: more own corners, then the earlier
                best = static_cast<int>(k);
                best_new = nw;
                best_own = own;
            }
        }
        if (best < 0 || best_new == 0) break;
        chosen.push_back(static_cast<size_t>(best));
        covered.insert(covered.end(), pts[static_cast<size_t>(best)].begin(), pts[static_cast<size_t>(best)].end());
    }
    std::sort(chosen.begin(), chosen.end());
    return chosen;
}

const std::array<cv::Vec3d, kIds>& model_points() { return model().pts; }
const std::array<int, 8>& slot_ids(char frame) { return frame == 't' ? model().slot_t : model().slot_b; }

}  // namespace stack
}  // namespace gv2
