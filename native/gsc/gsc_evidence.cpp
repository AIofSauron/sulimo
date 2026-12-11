// gsc_evidence.cpp -- the E2g / E2h hypothesis evidence (gsc_ambig.planar_alternatives, seeded_alternatives, t_for_R, _align, _dist;
// gsc_solver.resid_corr_inflation), the face-ring counts (chain e2g_amb.py ring_ev, e2h_nn.py ring at psi = 0) and R0' (rootcause/r0p.py,
// the absorbed / host decision with the stage-1 poses as inputs).  gsc-port S3; see gsc_ev.hpp.
#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

#include "gsc_cuda.hpp"
#include "gsc_ev.hpp"
#include "gsc_fastpath.hpp"

namespace gsc {

namespace {

constexpr double DEG = M_PI / 180.0;              // math.radians: x * (pi / 180)
const int UP_YAW_DEG[12] = {0, 30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330};
const int WIDE[13][2] = {{0, 60}, {0, -60}, {0, 90}, {0, -90}, {1, 60}, {1, -60}, {1, 90}, {1, -90}, {2, 90}, {2, -90}, {0, 180}, {1, 180}, {2, 180}};

double norm3(const Vec3& v) { return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); }

Vec3 rodrigues_vec(const Mat3& R) {
    cv::Mat Rm(3, 3, CV_64F), v;
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) Rm.at<double>(a, b) = R(a, b);
    cv::Rodrigues(Rm, v);
    return Vec3(v.at<double>(0), v.at<double>(1), v.at<double>(2));
}

Mat3 rodrigues_mat(const cv::Mat& v) {
    cv::Mat Rm;
    cv::Rodrigues(v, Rm);
    Mat3 R;
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) R(a, b) = Rm.at<double>(a, b);
    return R;
}

bool distinct_ev(const Mat3& R1, const Vec3& t1, const Mat3& R2, const Vec3& t2) {
    double dc, da;
    ev_dist(R1, t1, R2, t2, dc, da);
    return dc > 0.10 || da > 3.0;
}

EvAlt make_alt(const std::string& src, const Sol& rr, const Sol& ref, bool distinct_flag_from_dist) {
    EvAlt a;
    a.src = src;
    a.R_raw = rr.R;
    a.t_raw = rr.t;
    a.R = round_R(rr.R);
    a.t = round_t(rr.t);
    a.cost = rr.cost;
    a.support = rr.support;
    a.n_in = rr.n_in;
    a.dcost = rr.cost - ref.cost;
    ev_dist(rr.R, rr.t, ref.R, ref.t, a.dc, a.da);
    a.distinct = distinct_flag_from_dist ? (a.dc > 0.10 || a.da > 3.0) : true;
    return a;
}

// seeded_alternatives' loop on the CUDA path: every seed refined on the GPU; the loop's duplicate decisions taken on the GPU poses with
// their error radius (a decision inside it recomputes the refine on the CPU); every seed that is published (distinct) recomputed on the
// CPU, so o.seeded and the counts are the CPU path's. A published seed whose CPU refine fails or is not finite was never one the CPU
// would publish or add to `found`: the loop is run again with that knowledge (the set of CPU results only grows, so it ends).
void seeded_cuda(PlanarOut& o, const Problem& pb, const std::vector<Seed>& seeds, const std::vector<std::pair<Mat3, Vec3>>& found0) {
    const int ns = static_cast<int>(seeds.size());
    CudaStats& S = cuda_stats();
    std::vector<Vec3> ti(ns);
    std::vector<Mat3> R0(ns);
    for (int i = 0; i < ns; ++i) {
        ti[i] = seeds[i].has_t ? seeds[i].t : t_for_R(pb, seeds[i].R);
        R0[i] = seeds[i].R;
    }
    const std::vector<GRef> gr = cuda_refines(pb, R0, ti);
    S.e2h_gpu += ns;
    std::vector<Sol> rs(ns);
    std::vector<uint8_t> hx(ns, 0), lin(ns, 0);
    auto one = [&](int i) {
        try {
            rs[i] = refine(pb, seeds[i].R, ti[i]);
        } catch (const std::runtime_error&) {      // np.linalg.LinAlgError
            lin[i] = 1;
        }
        hx[i] = 1;
    };
    auto exact = [&](int i, std::atomic<long long>& why) {
        if (hx[i]) return;
        one(i);
        ++why;
        ++S.e2h_cpu;
        if (cuda_check() && !lin[i]) cuda_check_refine(gr[i], rs[i]);
    };
    auto batch = [&](const std::vector<int>& L, std::atomic<long long>& why) {
        parallel_for(static_cast<int>(L.size()), [&](int j) { one(L[j]); });
        for (int i : L) {
            ++why;
            ++S.e2h_cpu;
            if (cuda_check() && !lin[i]) cuda_check_refine(gr[i], rs[i]);
        }
    };
    {
        std::vector<int> U;
        for (int i = 0; i < ns; ++i)
            if (!gr[i].cert) U.push_back(i);
        batch(U, S.ref_cpu_dec);
    }
    if (cuda_check())
        for (int i = 0; i < ns; ++i)
            if (!hx[i]) {
                try {
                    cuda_check_refine(gr[i], refine(pb, seeds[i].R, ti[i]));
                } catch (...) {
                }
            }
    struct F { Mat3 R; Vec3 t; double er, et; int src; };     // src: the seed (-1: an input alternative / the reference)
    enum { LIN, NONFIN, DUP, OUT };
    for (;;) {
        std::vector<F> fd;
        for (const auto& f : found0) fd.push_back({f.first, f.second, 0.0, 0.0, -1});
        bool restart = false;
        std::vector<int> outs;
        int nsr = 0, nsl = 0;
        auto decide = [&](int i) -> int {
            for (;;) {
                if (hx[i] && lin[i]) return LIN;
                if (hx[i] && !std::isfinite(rs[i].cost)) return NONFIN;
                Mat3 R;
                Vec3 t;
                double er = 0, et = 0;
                if (hx[i]) {
                    R = rs[i].R;
                    t = rs[i].t;
                } else {
                    R = gr[i].R;
                    t = gr[i].t;
                    er = gr[i].er;
                    et = gr[i].et;
                }
                int unsure = -1;
                bool dup = false;
                for (size_t f = 0; f < fd.size(); ++f) {
                    const int d = distinct_ev_cert(R, t, er, et, fd[f].R, fd[f].t, fd[f].er, fd[f].et);
                    if (d < 0) { unsure = static_cast<int>(f); break; }
                    if (!d) { dup = true; break; }
                }
                if (unsure < 0) return dup ? DUP : OUT;
                if (!hx[i]) {
                    exact(i, S.ref_cpu_dec);
                    continue;
                }
                const int j = fd[unsure].src;          // a GPU pose of an earlier published seed: its CPU refine (published anyway)
                if (j < 0) throw std::logic_error("seeded_cuda: an exact pair inside the radius");
                exact(j, S.ref_cpu_out);
                if (lin[j] || !std::isfinite(rs[j].cost)) {
                    restart = true;
                    return DUP;
                }
                fd[unsure] = F{rs[j].R, rs[j].t, 0.0, 0.0, j};
            }
        };
        for (int i = 0; i < ns && !restart; ++i) {
            ++nsr;
            const int r = decide(i);
            if (restart) break;
            if (r == LIN) { ++nsl; continue; }
            if (r != OUT) continue;
            outs.push_back(i);
            if (hx[i]) fd.push_back({rs[i].R, rs[i].t, 0.0, 0.0, i});
            else fd.push_back({gr[i].R, gr[i].t, gr[i].er, gr[i].et, i});
        }
        if (restart) continue;
        std::vector<int> L;
        for (int i : outs)
            if (!hx[i]) L.push_back(i);
        batch(L, S.ref_cpu_out);
        for (int i : L)
            if (lin[i] || !std::isfinite(rs[i].cost)) restart = true;
        if (restart) continue;
        o.seeded.clear();
        for (int i : outs) o.seeded.push_back(make_alt("s:" + seeds[i].name, rs[i], o.ref, false));
        o.n_seed_refines += nsr;
        o.n_seed_linalg += nsl;
        return;
    }
}

}  // namespace

void ev_dist(const Mat3& R1, const Vec3& t1, const Mat3& R2, const Vec3& t2, double& dc, double& da) {
    dc = norm3(t1 - t2);
    const Mat3 Rd = R1 * R2.transpose();
    da = norm3(rodrigues_vec(Rd)) * (180.0 / M_PI);          // math.degrees: x * (180 / pi)
}

Mat3 align_rot(const Vec3& a, const Vec3& b) {
    // np.cross
    const Vec3 v(a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]);
    const double s = norm3(v);
    const double c = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    if (s < 1e-9) {
        if (c > 0) return Mat3::Identity();
        // antiparallel: a rotation by pi about any axis normal to a (numpy takes the first left singular vector of I - a a^T; the
        // choice among the normal axes is LAPACK's -- this one is Eigen's.  Never met on the parity sets.)
        const Mat3 M = Mat3::Identity() - a * a.transpose();
        Eigen::JacobiSVD<Mat3> svd(M, Eigen::ComputeFullU);
        return so3_exp(M_PI * Vec3(svd.matrixU().col(0)));
    }
    const double ang = std::atan2(s, c);
    return so3_exp(Vec3(v[0] / s * ang, v[1] / s * ang, v[2] / s * ang));
}

Vec3 t_for_R(const Problem& pb, const Mat3& R) {
    // X = P R^T; rows (1, 0, -u) t = u X_z - X_x and (0, 1, -v) t = v X_z - X_y; least squares by the 3 x 3 normal equations
    const int n = pb.n;
    double Su = 0, Sv = 0, Suv2 = 0, Bx = 0, By = 0, Bz = 0, zmin = std::numeric_limits<double>::infinity();
    std::vector<double> Xz(n);
    for (int q = 0; q < n; ++q) {
        const double* p = &pb.P[3 * q];
        const double X0 = R(0, 0) * p[0] + R(0, 1) * p[1] + R(0, 2) * p[2];
        const double X1 = R(1, 0) * p[0] + R(1, 1) * p[1] + R(1, 2) * p[2];
        const double X2 = R(2, 0) * p[0] + R(2, 1) * p[1] + R(2, 2) * p[2];
        const double u = pb.m[2 * q], v = pb.m[2 * q + 1];
        const double bx = u * X2 - X0, by = v * X2 - X1;
        Su += u;
        Sv += v;
        Suv2 += u * u + v * v;
        Bx += bx;
        By += by;
        Bz += -u * bx - v * by;
        Xz[q] = X2;
    }
    Eigen::Matrix3d A;
    A << n, 0, -Su, 0, n, -Sv, -Su, -Sv, Suv2;
    Vec3 t = A.ldlt().solve(Vec3(Bx, By, Bz));
    for (int q = 0; q < n; ++q) zmin = std::min(zmin, Xz[q] + t[2]);
    if (zmin < 0.15) t[2] += 0.15 - zmin;
    return t;
}

// ------------------------------------------------------------------------------------------------ c_frame
double resid_corr_inflation(const Net& net, const Problem& pb, const Mat3& R, const Vec3& t, int max_lag) {
    const int n = pb.n;
    std::vector<double> d2(n), r(2 * n), Wi(4 * n), Xc(3 * n);
    pb.eval(R, t, d2.data(), r.data(), Wi.data(), Xc.data());
    int nin = 0;
    for (int q = 0; q < n; ++q) nin += d2[q] < CHI2_2_99;
    if (nin < 20) return std::numeric_limits<double>::quiet_NaN();
    const int SH0 = 2 * GH, SH1 = 2 * GW;
    cv::Mat F0 = cv::Mat::zeros(SH0, SH1, CV_64F), F1 = cv::Mat::zeros(SH0, SH1, CV_64F), M = cv::Mat::zeros(SH0, SH1, CV_64F);
    for (int q = 0; q < n; ++q) {
        if (!(d2[q] < CHI2_2_99)) continue;
        // np.linalg.cholesky(Wi + 1e-30 I) (LAPACK potf2, lower: the column scaled by 1 / L00), e = L^T r
        const double w00 = Wi[4 * q] + 1e-30, w10 = Wi[4 * q + 2], w11 = Wi[4 * q + 3] + 1e-30;
        const double l00 = std::sqrt(w00);
        const double l10 = w10 * (1.0 / l00);
        const double l11 = std::sqrt(w11 - l10 * l10);
        const double r0 = r[2 * q], r1 = r[2 * q + 1];
        const double e0 = l00 * r0 + l10 * r1;
        const double e1 = 0.0 * r0 + l11 * r1;
        const int c = pb.idx[q], j = net.js[c], i = net.is[c];
        F0.at<double>(j, i) = e0;
        F1.at<double>(j, i) = e1;
        M.at<double>(j, i) = 1.0;
    }
    auto acf_of = [&](const cv::Mat& X) {
        cv::Mat S, P, A;
        cv::dft(X, S, 0);
        cv::mulSpectrums(S, S, P, 0, true);
        cv::dft(P, A, cv::DFT_INVERSE | cv::DFT_SCALE | cv::DFT_REAL_OUTPUT);
        return A;
    };
    const cv::Mat nM = acf_of(M);
    const cv::Mat acf = acf_of(F0) + acf_of(F1);
    const double nn = static_cast<double>(nin);
    const double var0 = acf.at<double>(0, 0) / nn;
    // the ring entries (|lag| <= max_lag + 0.5) in numpy's boolean-gather order: row-major over the padded array
    std::vector<int> rows, cols;
    const int L = max_lag + 1;
    for (int jj = 0; jj < SH0; ++jj)
        if (jj <= L || jj >= SH0 - L) rows.push_back(jj);
    for (int ii = 0; ii < SH1; ++ii)
        if (ii <= L || ii >= SH1 - L) cols.push_back(ii);
    double c = 1.0;
    std::vector<double> va, vm;
    for (int lag = 1; lag <= max_lag; ++lag) {
        va.clear();
        vm.clear();
        for (int jj : rows) {
            const double dj = jj < (SH0 + 1) / 2 ? jj : jj - SH0;        // np.fft.fftfreq(n) * n
            for (int ii : cols) {
                const double di = ii < (SH1 + 1) / 2 ? ii : ii - SH1;
                const double RR = std::hypot(dj, di);
                if (RR > lag - 0.5 && RR <= lag + 0.5) {
                    va.push_back(acf.at<double>(jj, ii));
                    vm.push_back(nM.at<double>(jj, ii));
                }
            }
        }
        const double npair = 0.0 + pairwise_sum(vm.data(), static_cast<long>(vm.size()));
        if (npair < 1) continue;
        const double rho = ((0.0 + pairwise_sum(va.data(), static_cast<long>(va.size()))) / npair) / var0;
        if (rho < 0.02) break;
        c += rho * npair / nn;
    }
    return c;
}

// ------------------------------------------------------------------------------------------------ planar + seeded alternatives
PlanarOut planar_alternatives(const Net& net, const std::vector<int>& gidx, const Mat3& R, const Vec3& t, const SeedCfg* cfg) {
    PlanarOut o;
    o.cntp = std::make_shared<Counters>();
    o.pb = std::make_shared<Problem>(net, gidx, std::vector<std::array<double, 3>>(gidx.size(), {0.0, 0.0, 0.0}));
    Problem& pb = *o.pb;
    pb.cnt = o.cntp.get();
    o.n = pb.n;
    if (pb.n < 8) {
        o.cnt = *o.cntp;
        return o;
    }
    long long t0 = thread_cpu_ns();
    // the IPPE twins of the face inliers of the INPUT pose (they need only (R, t), not the reference refine)
    std::vector<double> d2(pb.n);
    pb.eval(R, t, d2.data());
    std::vector<int> inl;
    for (int q = 0; q < pb.n; ++q)
        if (pb.face[q] && d2[q] < CHI2_2_99) inl.push_back(q);
    if (inl.size() < 6) {
        inl.clear();
        for (int q = 0; q < pb.n; ++q)
            if (pb.face[q]) inl.push_back(q);
    }
    std::vector<std::pair<Mat3, Vec3>> twins;
    if (inl.size() >= 6) {
        const int ni = static_cast<int>(inl.size());
        o.n_inl = ni;
        std::vector<double> z(ni);
        for (int k = 0; k < ni; ++k) z[k] = pb.P[3 * inl[k] + 2];
        const double z0 = (0.0 + pairwise_sum(z.data(), ni)) / ni;          // np.mean
        cv::Mat obj(ni, 3, CV_64F), img(ni, 1, CV_64FC2);
        for (int k = 0; k < ni; ++k) {
            obj.at<double>(k, 0) = pb.P[3 * inl[k]];
            obj.at<double>(k, 1) = pb.P[3 * inl[k] + 1];
            obj.at<double>(k, 2) = 0.0;
            img.at<cv::Vec2d>(k, 0) = cv::Vec2d(pb.m[2 * inl[k]], pb.m[2 * inl[k] + 1]);
        }
        std::vector<cv::Mat> rv, tv;
        if (pb.cnt) cnt_add(pb.cnt->ippe, 1);
        try {
            cv::solvePnPGeneric(obj, img, cv::Mat::eye(3, 3, CV_64F), cv::noArray(), rv, tv, false, cv::SOLVEPNP_IPPE);
        } catch (const cv::Exception&) {
            rv.clear();
            tv.clear();
        }
        for (size_t j = 0; j < rv.size() && j < tv.size(); ++j) {
            const Mat3 Ri = rodrigues_mat(rv[j]);
            Vec3 ti;
            for (int a = 0; a < 3; ++a) ti[a] = tv[j].at<double>(a) - z0 * Ri(a, 2);
            twins.emplace_back(Ri, ti);
        }
    }
    // item 0: the reference refine, its s2, moved and c_frame; items 1..: the twins' refines (serial order of the Python: ref, c_frame,
    // twin 0, twin 1 -- independent computations)
    const int nt = static_cast<int>(twins.size());
    std::vector<Sol> tw(nt);
    if (fast_active()) {           // the reference and the twins in one GPU call; c_frame by the direct autocorrelation
        std::vector<Mat3> R0{R};
        std::vector<Vec3> T0{t};
        for (const auto& w : twins) {
            R0.push_back(w.first);
            T0.push_back(w.second);
        }
        const long long t1 = thread_cpu_ns();
        std::vector<Sol> rs = refine_many(pb, R0, T0, nullptr);
        o.ref = std::move(rs[0]);
        o.has_ref = true;
        const double med = median_of(o.ref.d2) / MED_CHI2_2;
        o.ref_s2 = (med > 1.0) ? med : 1.0;
        ev_dist(o.ref.R, o.ref.t, R, t, o.moved_dc, o.moved_da);
        for (int j = 0; j < nt; ++j) tw[j] = std::move(rs[1 + j]);
        o.ns_ref = thread_cpu_ns() - t1;
        const long long t2 = thread_cpu_ns();
        o.c_frame = resid_corr_direct(net, pb, o.ref.R, o.ref.t);
        o.ns_cframe = thread_cpu_ns() - t2;
    } else parallel_for(1 + nt, [&](int i) {
        if (i == 0) {
            const long long t1 = thread_cpu_ns();
            o.ref = refine(pb, R, t);
            o.has_ref = true;
            const double med = median_of(o.ref.d2) / MED_CHI2_2;
            o.ref_s2 = (med > 1.0) ? med : 1.0;               // max(1.0, med): 1.0 when med is NaN
            ev_dist(o.ref.R, o.ref.t, R, t, o.moved_dc, o.moved_da);
            o.ns_ref = thread_cpu_ns() - t1;
            const long long t2 = thread_cpu_ns();
            o.c_frame = resid_corr_inflation(net, pb, o.ref.R, o.ref.t);
            o.ns_cframe = thread_cpu_ns() - t2;
        } else {
            tw[i - 1] = refine(pb, twins[i - 1].first, twins[i - 1].second);
        }
    });
    for (int j = 0; j < nt; ++j) o.alts.push_back(make_alt("ippe" + std::to_string(j), tw[j], o.ref, true));
    o.ns_twin = thread_cpu_ns() - t0;
    if (cfg) seeded_alternatives(o, *cfg);
    o.cnt = *o.cntp;
    return o;
}

void seeded_alternatives(PlanarOut& o, const SeedCfg& cfg) {
    o.has_seeded = true;
    o.seeded.clear();
    if (!o.has_ref) return;
    const long long t0 = thread_cpu_ns();
    const Problem& pb = *o.pb;
    const Mat3& R0 = o.ref.R;
    std::vector<Seed> seeds = cfg.extra;
    if (cfg.has_up) {
        const double nu = norm3(cfg.up_cam);
        const Vec3 un(cfg.up_cam[0] / nu, cfg.up_cam[1] / nu, cfg.up_cam[2] / nu);
        const Vec3 upg(R0(0, 0) * 0.0 + R0(0, 1) * -1.0 + R0(0, 2) * 0.0, R0(1, 0) * 0.0 + R0(1, 1) * -1.0 + R0(1, 2) * 0.0,
                       R0(2, 0) * 0.0 + R0(2, 1) * -1.0 + R0(2, 2) * 0.0);    // R0 @ UP_GATE
        const Mat3 Q = align_rot(upg, un);
        for (int psi : UP_YAW_DEG) {
            const double ang = psi * DEG;
            const Mat3 Rs = Mat3(so3_exp(Vec3(un[0] * ang, un[1] * ang, un[2] * ang)) * Q) * R0;
            seeds.push_back({"up:" + std::to_string(psi), Rs, false, Vec3::Zero()});
        }
    }
    for (const auto& wd : WIDE) {
        Vec3 w = Vec3::Zero();
        w[wd[0]] = wd[1] * DEG;
        char nm[32];
        std::snprintf(nm, sizeof nm, "wide:%d%+d", wd[0], wd[1]);
        seeds.push_back({nm, Mat3(R0 * so3_exp(w)), false, Vec3::Zero()});
    }
    std::vector<std::pair<Mat3, Vec3>> found;
    for (const auto& a : o.alts) found.emplace_back(a.R, a.t);        // np.array(a['R']): the rounded alternative
    found.emplace_back(o.ref.R, o.ref.t);
    o.n_seeds = static_cast<int>(seeds.size());
    const int ns = static_cast<int>(seeds.size());
    if (fast_active()) {           // every seed in one GPU call, then the CPU path's loop
        std::vector<Mat3> R0(ns);
        std::vector<Vec3> T0(ns);
        for (int i = 0; i < ns; ++i) {
            R0[i] = seeds[i].R;
            T0[i] = seeds[i].has_t ? seeds[i].t : t_for_R(pb, seeds[i].R);
        }
        std::vector<uint8_t> lin;
        const std::vector<Sol> rs = refine_many(pb, R0, T0, &lin);
        for (int i = 0; i < ns; ++i) {
            ++o.n_seed_refines;
            if (lin[i]) {
                ++o.n_seed_linalg;
                continue;
            }
            const Sol& rr = rs[i];
            if (!std::isfinite(rr.cost)) continue;
            bool dup = false;
            for (const auto& f : found)
                if (!distinct_ev(rr.R, rr.t, f.first, f.second)) { dup = true; break; }
            if (dup) continue;
            found.emplace_back(rr.R, rr.t);
            o.seeded.push_back(make_alt("s:" + seeds[i].name, rr, o.ref, false));
        }
        o.ns_seed += thread_cpu_ns() - t0;
        o.cnt = *o.cntp;
        return;
    }
    if (cuda_active()) {
        seeded_cuda(o, pb, seeds, found);
        o.ns_seed += thread_cpu_ns() - t0;
        o.cnt = *o.cntp;
        return;
    }
    std::vector<Sol> rs(ns);
    std::vector<uint8_t> lin(ns, 0);
    parallel_for(ns, [&](int i) {
        const Seed& s = seeds[i];
        const Vec3 ti = s.has_t ? s.t : t_for_R(pb, s.R);
        try {
            rs[i] = refine(pb, s.R, ti);
        } catch (const std::runtime_error&) {      // np.linalg.LinAlgError
            lin[i] = 1;
        }
    });
    for (int i = 0; i < ns; ++i) {
        const Seed& s = seeds[i];
        ++o.n_seed_refines;
        if (lin[i]) {
            ++o.n_seed_linalg;
            continue;
        }
        const Sol& rr = rs[i];
        if (!std::isfinite(rr.cost)) continue;
        bool dup = false;
        for (const auto& f : found)
            if (!distinct_ev(rr.R, rr.t, f.first, f.second)) { dup = true; break; }
        if (dup) continue;
        found.emplace_back(rr.R, rr.t);
        o.seeded.push_back(make_alt("s:" + s.name, rr, o.ref, false));
    }
    o.ns_seed += thread_cpu_ns() - t0;
    o.cnt = *o.cntp;
}

// ------------------------------------------------------------------------------------------------ rings
RingCount ring_count(const Camera& cam, const uint8_t* seg, const Mat3& R, const Vec3& t, double tol) {
    const Vec3 nrm = R.col(2);
    Vec3 p0;
    for (int a = 0; a < 3; ++a) p0[a] = t[a] + (R(a, 0) * 0.0 + R(a, 1) * 0.0 + R(a, 2) * (-HD));
    const double np0 = nrm[0] * p0[0] + nrm[1] * p0[1] + nrm[2] * p0[2];
    const double ho = HO - tol, hi = HI + tol;
    RingCount rc;
    for (int j = 2; j < GH - 2; ++j)
        for (int i = 2; i < GW - 2; ++i) {
            const int q = j * GW + i;
            const double dx = cam.grid_n[2 * q], dy = cam.grid_n[2 * q + 1];
            const double den = dx * nrm[0] + dy * nrm[1] + 1.0 * nrm[2];
            const double lam = std::fabs(den) > 1e-9 ? np0 / den : -1.0;
            if (!(lam > 0.2)) continue;
            const double X0 = lam * dx - t[0], X1 = lam * dy - t[1], X2 = lam * 1.0 - t[2];
            const double ax = std::fabs(X0 * R(0, 0) + X1 * R(1, 0) + X2 * R(2, 0));
            const double ay = std::fabs(X0 * R(0, 1) + X1 * R(1, 1) + X2 * R(2, 1));
            if (!(ax <= ho && ay <= ho && !(ax < hi && ay < hi))) continue;
            rc.n++;
            rc.n_bg += seg[q] == 0;
            rc.n_gate += seg[q] == 1 || seg[q] == 2;
        }
    return rc;
}

RingCount nn_ring0(const Camera& cam, const uint8_t* seg, const Mat3& R_H, const Vec3& t_H, bool H_is_9b, const Vec3& a) {
    const double s = H_is_9b ? 1.0 : -1.0;
    const double sd = s * 2.699;
    const Vec3 cO(t_H[0] + sd * a[0], t_H[1] + sd * a[1], t_H[2] + sd * a[2]);
    const Vec3 upg(R_H(0, 0) * 0.0 + R_H(0, 1) * -1.0 + R_H(0, 2) * 0.0, R_H(1, 0) * 0.0 + R_H(1, 1) * -1.0 + R_H(1, 2) * 0.0,
                   R_H(2, 0) * 0.0 + R_H(2, 1) * -1.0 + R_H(2, 2) * 0.0);
    const Mat3 Rup = align_rot(upg, a) * R_H;          // so3_exp(a * 0) = I at psi = 0
    return ring_count(cam, seg, Rup, cO, 0.1);
}

// ------------------------------------------------------------------------------------------------ E2g group
E2gGroup e2g_group(const Picture& pic, int g, const std::vector<HypIn>& hyps, const std::vector<int>& sub) {
    const long long t0 = thread_cpu_ns();
    const Net& N = pic.net();
    const std::vector<int>& idx = pic.groups().at(g);
    E2gGroup o;
    for (int q : idx) {
        if (N.surf[q] != 0) continue;
        o.n_face++;
        o.n_open += std::fabs(N.s[2 * q]) < HI - 0.05 && std::fabs(N.s[2 * q + 1]) < HI - 0.05;
    }
    std::vector<int> gidx;
    for (int q : sub) gidx.push_back(idx.at(q));
    const double TOLS[3] = {0.0, 0.1, 0.2};
    std::vector<std::pair<std::vector<double>, std::string>> done;      // (np.round(R, 6), np.round(t, 5)) -> H
    for (const HypIn& h : hyps) {
        E2gHyp e;
        e.H = h.H;
        std::vector<double> sig;
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) sig.push_back(np_round(h.R(a, b), 6));
        for (int a = 0; a < 3; ++a) sig.push_back(np_round(h.t[a], 5));
        for (const auto& d : done)
            if (d.first == sig) { e.same_as = d.second; break; }
        if (!e.same_as.empty()) {
            o.hyps.push_back(std::move(e));
            continue;
        }
        done.emplace_back(sig, h.H);
        for (int k = 0; k < 3; ++k) e.ring[k] = ring_count(pic.cam(), pic.seg().data(), h.R, h.t, TOLS[k]);
        e.amb = planar_alternatives(N, gidx, h.R, h.t, nullptr);
        for (const EvAlt& a : e.amb.alts) {
            std::array<RingCount, 3> rr;
            for (int k = 0; k < 3; ++k) rr[k] = ring_count(pic.cam(), pic.seg().data(), a.R, a.t, TOLS[k]);
            e.alt_ring.push_back(rr);
        }
        o.hyps.push_back(std::move(e));
    }
    o.cpu_ns = thread_cpu_ns() - t0;
    return o;
}

// ------------------------------------------------------------------------------------------------ R0'
R0pOut r0p(const Picture& pic, const std::vector<R0pGroup>& h, double fit_min, double vote_k) {
    const long long t0 = thread_cpu_ns();
    const Net& N = pic.net();
    const auto& groups = pic.groups();
    const int ng = static_cast<int>(groups.size());
    if (static_cast<int>(h.size()) != ng) throw std::invalid_argument("r0p: one pose per group");
    std::vector<double> vu(ng), vv(ng), rad(ng);
    for (int g = 0; g < ng; ++g) {
        std::vector<double> u, v, l;
        for (int q : groups[g]) {
            u.push_back((STRIDE * N.is[q] + 1.5) + N.ctr[3 * q] * 64.0);
            v.push_back((STRIDE * N.js[q] + 1.5) + N.ctr[3 * q + 1] * 64.0);
            l.push_back(N.ctr[3 * q + 2]);
        }
        vu[g] = median_of(u);
        vv[g] = median_of(v);
        const double cl = median_of(l);
        const double size = pic.cam().f * 2.7 / std::exp(std::min(4.0, std::max(-2.0, cl)));
        rad[g] = std::min(120.0, std::max(16.0, 0.2 * size));
    }
    std::vector<int> order(ng);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return groups[a].size() > groups[b].size(); });
    R0pOut out;
    out.absorbed_by.assign(ng, -1);
    std::vector<int> kept;
    for (int a : order) {
        int host = -1;
        for (int b : kept) {
            if (!h[b].solved) continue;
            if (std::hypot(vu[a] - vu[b], vv[a] - vv[b]) > vote_k * rad[b]) continue;
            Problem pf(N, groups[a], std::vector<std::array<double, 3>>(groups[a].size(), {0.0, 0.0, 0.0}));
            std::vector<double> d2(pf.n);
            pf.eval(h[b].R, h[b].t, d2.data());
            int nin = 0;
            for (double x : d2) nin += x < CHI2_2_99;
            if (static_cast<double>(nin) / pf.n >= fit_min) {
                host = b;
                break;
            }
        }
        if (host < 0) kept.push_back(a);
        else out.absorbed_by[a] = host;
    }
    out.cpu_ns = thread_cpu_ns() - t0;
    return out;
}

}  // namespace gsc
