// gsc_solver.cpp -- gsc_solver.py's Problem (Mahalanobis residuals), refine (Cauchy IRLS / LM), ransac (4-point IPPE), subsample and solve,
// in the frozen chain's settings (unimodal net, no seeds, no search, no H-corr, no pb.fs, no residual-correlation inflation).
#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

#include "gsc.hpp"
#include "gsc_cuda.hpp"
#include "gsc_fastpath.hpp"

namespace gsc {

// numpy's pairwise summation (the add.reduce of a contiguous axis): < 8 sequential, <= 128 eight accumulators, else halves
double pairwise_sum(const double* a, long n) {
    if (n < 8) {
        double s = -0.0;
        for (long q = 0; q < n; ++q) s += a[q];
        return s;
    }
    if (n <= 128) {
        double r[8];
        for (int q = 0; q < 8; ++q) r[q] = a[q];
        long q = 8;
        for (; q < n - (n % 8); q += 8)
            for (int k = 0; k < 8; ++k) r[k] += a[q + k];
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; q < n; ++q) res += a[q];
        return res;
    }
    long n2 = n / 2;
    n2 -= n2 % 8;
    return pairwise_sum(a, n2) + pairwise_sum(a + n2, n - n2);
}

Mat3 so3_exp(const Vec3& w) {
    const double th = std::sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
    if (th < 1e-12) return Mat3::Identity();
    const Vec3 k = w / th;
    Mat3 Kx;
    Kx << 0, -k[2], k[1], k[2], 0, -k[0], -k[1], k[0], 0;
    return Mat3::Identity() + std::sin(th) * Kx + (1 - std::cos(th)) * (Kx * Kx);
}

namespace {

double cauchy_cost(const std::vector<double>& d2, double c2, std::vector<double>& tmp) {
    tmp.resize(d2.size());
    for (size_t q = 0; q < d2.size(); ++q) tmp[q] = c2 * std::log1p(d2[q] / c2);
    return pairwise_sum(tmp.data(), static_cast<long>(tmp.size()));
}

}  // namespace

double median_of(std::vector<double> v) {      // np.median (NaN-free input)
    const size_t n = v.size();
    if (n == 0) return std::numeric_limits<double>::quiet_NaN();
    const size_t h = n / 2;
    std::nth_element(v.begin(), v.begin() + h, v.end());
    const double hi = v[h];
    if (n % 2) return hi;
    const double lo = *std::max_element(v.begin(), v.begin() + h);
    return (lo + hi) / 2.0;
}

namespace {

// numpy.linalg.pinv (SVD, rcond 1e-15 of the largest singular value)
Mat6 pinv6(const Mat6& A) {
    Eigen::JacobiSVD<Mat6> svd(A, Eigen::ComputeFullU | Eigen::ComputeFullV);
    const auto& s = svd.singularValues();
    const double cut = 1e-15 * s.maxCoeff();
    Vec6 si;
    for (int q = 0; q < 6; ++q) si[q] = s[q] > cut ? 1.0 / s[q] : 0.0;
    return svd.matrixV() * si.asDiagonal() * svd.matrixU().transpose();
}

Vec3 rot_log(const Mat3& R) {
    cv::Mat Rm(3, 3, CV_64F), v;
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) Rm.at<double>(a, b) = R(a, b);
    cv::Rodrigues(Rm, v);
    return Vec3(v.at<double>(0), v.at<double>(1), v.at<double>(2));
}

void pose_dist(const Mat3& R1, const Vec3& t1, const Mat3& R2, const Vec3& t2, double& dc, double& da) {
    const Vec3 d = t1 - t2;           // c_local = 0: R @ 0 + t = t
    dc = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    double tr = 0;
    for (int i = 0; i < 3; ++i) {
        double s = 0;
        for (int k = 0; k < 3; ++k) s += R1(k, i) * R2(k, i);
        tr += s;
    }
    const double c = std::max(-1.0, std::min(1.0, (tr - 1) / 2));
    da = std::acos(c) * (180.0 / M_PI);
}

bool distinct(const Mat3& R1, const Vec3& t1, const Mat3& R2, const Vec3& t2) {
    double dc, da;
    pose_dist(R1, t1, R2, t2, dc, da);
    return dc > 0.10 || da > 3.0;
}

}  // namespace

// ------------------------------------------------------------------------------------------------ numpy's argsort (kind='quicksort')
// numpy 1.21 / 1.26 npysort aquicksort + aheapsort for float64 without AVX-512 (this laptop's i9 and the Orin's
// A78AE have none): median-of-3 quicksort, insertion sort for 16 or fewer, heapsort past 2 * msb(n) levels; NaN sorts last.
namespace {

inline bool np_less(double a, double b) { return a < b || (b != b && a == a); }

void np_aheapsort(const double* v, int* tosort, long n) {
    int* a = tosort - 1;
    long i, j, l;
    int tmp;
    for (l = n >> 1; l > 0; --l) {
        tmp = a[l];
        for (i = l, j = l << 1; j <= n;) {
            if (j < n && np_less(v[a[j]], v[a[j + 1]])) j += 1;
            if (np_less(v[tmp], v[a[j]])) { a[i] = a[j]; i = j; j += j; }
            else break;
        }
        a[i] = tmp;
    }
    for (; n > 1;) {
        tmp = a[n];
        a[n] = a[1];
        n -= 1;
        for (i = 1, j = 2; j <= n;) {
            if (j < n && np_less(v[a[j]], v[a[j + 1]])) j++;
            if (np_less(v[tmp], v[a[j]])) { a[i] = a[j]; i = j; j += j; }
            else break;
        }
        a[i] = tmp;
    }
}

}  // namespace

std::vector<int> np_argsort(const std::vector<double>& key) {
    const long num = static_cast<long>(key.size());
    std::vector<int> idx(num);
    std::iota(idx.begin(), idx.end(), 0);
    if (num < 2) return idx;
    const double* v = key.data();
    int* pl = idx.data();
    int* pr = idx.data() + num - 1;
    int* stack[128];
    int** sptr = stack;
    int depth[128];
    int* psdepth = depth;
    int cdepth = 0;
    for (long n = num; n >>= 1;) ++cdepth;
    cdepth *= 2;
    int *pm, *pi, *pj, *pk;
    for (;;) {
        if (cdepth < 0) {
            np_aheapsort(v, pl, pr - pl + 1);
            goto stack_pop;
        }
        while ((pr - pl) > 15) {     // SMALL_QUICKSORT
            pm = pl + ((pr - pl) >> 1);
            if (np_less(v[*pm], v[*pl])) std::swap(*pm, *pl);
            if (np_less(v[*pr], v[*pm])) std::swap(*pr, *pm);
            if (np_less(v[*pm], v[*pl])) std::swap(*pm, *pl);
            const double vp = v[*pm];
            pi = pl;
            pj = pr - 1;
            std::swap(*pm, *pj);
            for (;;) {
                do { ++pi; } while (np_less(v[*pi], vp));
                do { --pj; } while (np_less(vp, v[*pj]));
                if (pi >= pj) break;
                std::swap(*pi, *pj);
            }
            pk = pr - 1;
            std::swap(*pi, *pk);
            if (pi - pl < pr - pi) {
                *sptr++ = pi + 1;
                *sptr++ = pr;
                pr = pi - 1;
            } else {
                *sptr++ = pl;
                *sptr++ = pi - 1;
                pl = pi + 1;
            }
            *psdepth++ = --cdepth;
        }
        for (pi = pl + 1; pi <= pr; ++pi) {
            const int vi = *pi;
            const double vp = v[vi];
            pj = pi;
            pk = pi - 1;
            while (pj > pl && np_less(vp, v[*pk])) *pj-- = *pk--;
            *pj = vi;
        }
    stack_pop:
        if (sptr == stack) break;
        pr = *(--sptr);
        pl = *(--sptr);
        cdepth = *(--psdepth);
    }
    return idx;
}

// ------------------------------------------------------------------------------------------------ Problem
Problem::Problem(const Net& net, const std::vector<int>& cells, const std::vector<std::array<double, 3>>& off, double sig_floor_px) {
    n = n_all = static_cast<int>(cells.size());
    idx = cells;
    P.resize(3 * n);
    c0.resize(n);
    c1.resize(n);
    Ss.resize(4 * n);
    m.resize(2 * n);
    face.resize(n);
    bars.resize(n);
    static const double VAL[10] = {-HD, HD, -HO, HO, HO, -HO, -HI, HI, HI, -HI};
    for (int q = 0; q < n; ++q) {
        const int c = cells[q], sf = net.surf[c];
        const double s0 = net.s[2 * c], s1 = net.s[2 * c + 1];
        double p[3];
        if (sf <= 1) {                       // faces: (s0, s1, +-HD); tangent (ex, ey)
            p[0] = s0; p[1] = s1; p[2] = VAL[sf];
            c0[q] = 0; c1[q] = 1;
        } else if (sf == 3 || sf == 5 || sf == 7 || sf == 9) {     // x = const sides: (val, s0, s1); (ey, ez)
            p[0] = VAL[sf]; p[1] = s0; p[2] = s1;
            c0[q] = 1; c1[q] = 2;
        } else {                             // y = const sides: (s0, val, s1); (ex, ez)
            p[0] = s0; p[1] = VAL[sf]; p[2] = s1;
            c0[q] = 0; c1[q] = 2;
        }
        for (int a = 0; a < 3; ++a) P[3 * q + a] = p[a] + off[q][a];
        for (int a = 0; a < 4; ++a) Ss[4 * q + a] = net.Ss[4 * c + a];
        m[2 * q] = net.m[2 * c];
        m[2 * q + 1] = net.m[2 * c + 1];
        face[q] = sf == 0;
        bars[q] = net.bars[c];
    }
    floor = std::pow(sig_floor_px / FPX_GOLLUM, 2.0);
}

void Problem::eval(const Mat3& R, const Vec3& t, double* d2, double* r, double* Wi, double* Xc) const {
    if (cnt) cnt_add(cnt->resid, n);
    for (int q = 0; q < n; ++q) {
        const double* p = &P[3 * q];
        const double X = R(0, 0) * p[0] + R(0, 1) * p[1] + R(0, 2) * p[2] + t[0];
        const double Y = R(1, 0) * p[0] + R(1, 1) * p[1] + R(1, 2) * p[2] + t[1];
        const double Z = R(2, 0) * p[0] + R(2, 1) * p[1] + R(2, 2) * p[2] + t[2];
        const bool bad = Z < 0.1;
        const double Zs = bad ? 1.0 : Z;
        const double x = X / Zs, y = Y / Zs;
        const double r0 = x - m[2 * q], r1 = y - m[2 * q + 1];
        const int k0 = c0[q], k1 = c1[q];
        const double a00 = (R(0, k0) - x * R(2, k0)) / Zs;
        const double a01 = (R(0, k1) - x * R(2, k1)) / Zs;
        const double a10 = (R(1, k0) - y * R(2, k0)) / Zs;
        const double a11 = (R(1, k1) - y * R(2, k1)) / Zs;
        const double* s = &Ss[4 * q];
        const double b00 = a00 * s[0] + a01 * s[2], b01 = a00 * s[1] + a01 * s[3];
        const double b10 = a10 * s[0] + a11 * s[2], b11 = a10 * s[1] + a11 * s[3];
        double S00 = b00 * a00 + b01 * a01, S01 = b00 * a10 + b01 * a11;
        double S10 = b10 * a00 + b11 * a01, S11 = b10 * a10 + b11 * a11;
        S00 += floor;
        S11 += floor;
        const double det = S00 * S11 - S01 * S10;
        const double w00 = S11 / det, w01 = -S01 / det, w10 = -S10 / det, w11 = S00 / det;
        double dd = r0 * (w00 * r0 + w01 * r1) + r1 * (w10 * r0 + w11 * r1);
        if (bad) dd = 1e6;
        d2[q] = dd;
        if (r) {
            r[2 * q] = r0;
            r[2 * q + 1] = r1;
            Wi[4 * q] = w00; Wi[4 * q + 1] = w01; Wi[4 * q + 2] = w10; Wi[4 * q + 3] = w11;
            Xc[3 * q] = X; Xc[3 * q + 1] = Y; Xc[3 * q + 2] = Z;
        }
    }
}

double Problem::support_of(const Mat3& R, const Vec3& t) const {
    std::vector<double> d2(n);
    eval(R, t, d2.data());
    for (int q = 0; q < n; ++q) {
        const double v = 1 - d2[q] / CHI2_2_99;
        d2[q] = std::isnan(v) ? v : (v > 0.0 ? v : 0.0);     // np.maximum(0, .) propagates NaN
    }
    return pairwise_sum(d2.data(), n);
}

// ------------------------------------------------------------------------------------------------ refine
namespace {

// J = d(normalized x, y) / d(left rotation, translation) of one cell (gsc_solver.Problem._jac with proj_jac: the RAW Z, not Zs)
inline void jac(const double* Xc, double J[2][6]) {
    const double X = Xc[0], Y = Xc[1], Z = Xc[2];
    const double x = X / Z, y = Y / Z;
    const double n00 = 1 / Z, n02 = -x / Z, n11 = 1 / Z, n12 = -y / Z;
    // Jx rows: (0, Z, -Y, 1, 0, 0), (-Z, 0, X, 0, 1, 0), (Y, -X, 0, 0, 0, 1)
    const double Jx[3][6] = {{0, Z, -Y, 1, 0, 0}, {-Z, 0, X, 0, 1, 0}, {Y, -X, 0, 0, 0, 1}};
    for (int c = 0; c < 6; ++c) {
        J[0][c] = n00 * Jx[0][c] + 0.0 * Jx[1][c] + n02 * Jx[2][c];
        J[1][c] = 0.0 * Jx[0][c] + n11 * Jx[1][c] + n12 * Jx[2][c];
    }
}

Vec6 lu_solve(const Mat6& A, const Vec6& b) {
    Eigen::PartialPivLU<Mat6> lu(A);
    const Mat6& LU = lu.matrixLU();
    for (int q = 0; q < 6; ++q)
        if (LU(q, q) == 0.0) throw std::runtime_error("LinAlgError: Singular matrix");
    return lu.solve(b);
}

}  // namespace

Sol refine(const Problem& pb, const Mat3& R0, const Vec3& t0, int iters, double c2) {
    if (fast_active()) return refine_fast(pb, R0, t0, iters, c2);        // FP32 on the GPU (gsc_fastpath.hpp)
    const int n = pb.n;
    if (pb.cnt) cnt_add(pb.cnt->refine, 1);
    Mat3 R = R0;
    Vec3 t = t0;
    double lam = 1e-3;
    std::vector<double> d2(n), r(2 * n), Wi(4 * n), Xc(3 * n), d21(n), tmp;
    Sol out;
    int it_done = 0;
    for (int it = 0; it < iters; ++it) {
        ++it_done;
        if (pb.cnt) cnt_add(pb.cnt->lm_iter, 1);
        pb.eval(R, t, d2.data(), r.data(), Wi.data(), Xc.data());
        const double c_now = cauchy_cost(d2, c2, tmp);
        Mat6 Hm = Mat6::Zero();
        Vec6 g = Vec6::Zero();
        for (int q = 0; q < n; ++q) {
            const double w = 1 / (1 + d2[q] / c2);
            double J[2][6];
            jac(&Xc[3 * q], J);
            const double* Wq = &Wi[4 * q];
            double JW[6][2];
            for (int i = 0; i < 6; ++i) {
                JW[i][0] = (J[0][i] * Wq[0] + J[1][i] * Wq[2]) * w;
                JW[i][1] = (J[0][i] * Wq[1] + J[1][i] * Wq[3]) * w;
            }
            for (int i = 0; i < 6; ++i) {
                for (int j = 0; j < 6; ++j) Hm(i, j) += JW[i][0] * J[0][j] + JW[i][1] * J[1][j];
                g[i] += JW[i][0] * r[2 * q] + JW[i][1] * r[2 * q + 1];
            }
        }
        bool improved = false;
        Vec6 step = Vec6::Zero();
        for (int k = 0; k < 6; ++k) {
            if (pb.cnt) cnt_add(pb.cnt->lm_try, 1);
            Mat6 A = Hm;
            for (int q = 0; q < 6; ++q) A(q, q) = Hm(q, q) + lam * (Hm(q, q) + 1e-12);
            step = -lu_solve(A, g);
            const Mat3 Rk = so3_exp(step.head<3>());
            const Mat3 R1 = Rk * R;
            const Vec3 t1 = Rk * t + step.tail<3>();
            pb.eval(R1, t1, d21.data());
            const double c1 = cauchy_cost(d21, c2, tmp);
            if (c1 <= c_now) {
                R = R1;
                t = t1;
                lam = std::max(lam / 3, 1e-7);
                improved = true;
                break;
            }
            lam *= 10;
        }
        if (!improved || std::sqrt(step.squaredNorm()) < 1e-7) break;
    }
    pb.eval(R, t, d2.data(), r.data(), Wi.data(), Xc.data());
    Mat6 Hm = Mat6::Zero();
    int n_in = 0;
    for (int q = 0; q < n; ++q) {
        const double w = 1 / (1 + d2[q] / c2);
        double J[2][6];
        jac(&Xc[3 * q], J);
        const double* Wq = &Wi[4 * q];
        for (int i = 0; i < 6; ++i) {
            const double a0 = J[0][i] * w, a1 = J[1][i] * w;
            const double b0 = a0 * Wq[0] + a1 * Wq[2], b1 = a0 * Wq[1] + a1 * Wq[3];
            for (int j = 0; j < 6; ++j) Hm(i, j) += b0 * J[0][j] + b1 * J[1][j];
        }
        if (d2[q] < CHI2_2_99) ++n_in;
    }
    out.R = R;
    out.t = t;
    out.H = Hm;
    out.cost = cauchy_cost(d2, c2, tmp);
    for (int q = 0; q < n; ++q) {
        const double v = 1 - d2[q] / CHI2_2_99;
        tmp[q] = std::isnan(v) ? v : (v > 0.0 ? v : 0.0);
    }
    out.support = pairwise_sum(tmp.data(), n);
    out.n_in = n_in;
    out.iters = it_done;
    out.d2 = std::move(d2);
    return out;
}

// ------------------------------------------------------------------------------------------------ draws
std::vector<int> subsample(const std::vector<int>& bars, Rng& rng, int nmax) {
    const int n = static_cast<int>(bars.size());
    std::vector<int> out;
    if (n <= nmax) {
        out.resize(n);
        std::iota(out.begin(), out.end(), 0);
        return out;
    }
    std::vector<int> ub = bars;
    std::sort(ub.begin(), ub.end());
    ub.erase(std::unique(ub.begin(), ub.end()), ub.end());
    const int quota = nmax / static_cast<int>(ub.size());
    std::vector<std::vector<int>> pools;
    for (int b : ub) {
        std::vector<int> w;
        for (int q = 0; q < n; ++q)
            if (bars[q] == b) w.push_back(q);
        pools.push_back(rng.permutation(w));
    }
    for (auto& p : pools)
        for (int q = 0; q < quota && q < static_cast<int>(p.size()); ++q) out.push_back(p[q]);
    const int left = nmax - static_cast<int>(out.size());
    std::vector<uint8_t> used(n, 0);
    for (int q : out) used[q] = 1;
    std::vector<int> rest;
    for (int q = 0; q < n; ++q)
        if (!used[q]) rest.push_back(q);
    for (int q : rng.choice(rest, std::min(left, static_cast<int>(rest.size())))) out.push_back(q);
    std::sort(out.begin(), out.end());
    return out;
}

// ------------------------------------------------------------------------------------------------ ransac
extern "C" void dgesdd_(const char* jobz, const int* m, const int* n, double* a, const int* lda, double* s, double* u, const int* ldu,
                        double* vt, const int* ldvt, double* work, const int* lwork, int* iwork, int* info);

namespace {

// numpy.linalg.svd(A, full_matrices=False) for the (nf, 2) centred face rays, first row of vh: umath_linalg's gesdd call (Fortran-order
// copy, jobz 'S', lda = ldu = m, ldvt = min(m, n), workspace from the lwork = -1 query, iwork 8 min(m, n))
Eigen::Vector2d svd_vt0(const Problem& pb, const std::vector<int>& face, double mx, double my) {
    const int m = static_cast<int>(face.size()), n = 2, k = std::min(m, n), lda = std::max(m, 1), ldu = m, ldvt = k;
    std::vector<double> A(static_cast<size_t>(m) * n), S(k), U(static_cast<size_t>(m) * k), VT(static_cast<size_t>(k) * n);
    for (int q = 0; q < m; ++q) {
        A[q] = pb.m[2 * face[q]] - mx;
        A[m + q] = pb.m[2 * face[q] + 1] - my;
    }
    std::vector<int> iw(8 * k);
    int info = 0, lw = -1;
    double wq = 0;
    dgesdd_("S", &m, &n, A.data(), &lda, S.data(), U.data(), &ldu, VT.data(), &ldvt, &wq, &lw, iw.data(), &info);
    if (info != 0) throw std::runtime_error("LinAlgError: SVD did not converge");
    lw = static_cast<int>(wq);
    if (lw == 0) lw = 1;
    std::vector<double> W(lw);
    dgesdd_("S", &m, &n, A.data(), &lda, S.data(), U.data(), &ldu, VT.data(), &ldvt, W.data(), &lw, iw.data(), &info);
    if (info != 0) throw std::runtime_error("LinAlgError: SVD did not converge");
    return Eigen::Vector2d(VT[0], VT[ldvt]);       // VT(0, 0), VT(0, 1), column-major
}

}  // namespace

std::vector<std::array<int, 4>> ransac_picks(const Problem& pb, Rng* rng, int n_draw) {
    std::vector<int> face;
    for (int q = 0; q < pb.n; ++q)
        if (pb.face[q]) face.push_back(q);
    std::vector<std::array<int, 4>> own;
    if (face.size() < 4) return own;
    {           // the flight draws: gsc_solver.ransac's strata with this RNG
        std::vector<int> ub;
        for (int q : face) ub.push_back(pb.bars[q]);
        std::sort(ub.begin(), ub.end());
        ub.erase(std::unique(ub.begin(), ub.end()), ub.end());
        const int nf = static_cast<int>(face.size());
        double mx = 0, my = 0;
        for (int q : face) { mx += pb.m[2 * q]; my += pb.m[2 * q + 1]; }
        mx /= nf;
        my /= nf;
        double sxx = 0, sxy = 0, syy = 0;
        for (int q : face) {
            const double dx = pb.m[2 * q] - mx, dy = pb.m[2 * q + 1] - my;
            sxx += dx * dx; sxy += dx * dy; syy += dy * dy;
        }
        // np.linalg.svd(mm - mm.mean(0), full_matrices=False)[2][0]: numpy's own LAPACK call (dgesdd, jobz 'S', the optimal
        // workspace), so the principal axis carries numpy's sign and the quartile strata below are numpy's
        const Eigen::Vector2d ax = svd_vt0(pb, face, mx, my);
        std::vector<double> pr(nf), srt;
        for (int q = 0; q < nf; ++q) pr[q] = (pb.m[2 * face[q]] - mx) * ax[0] + (pb.m[2 * face[q] + 1] - my) * ax[1];
        srt = pr;
        std::sort(srt.begin(), srt.end());
        auto quant = [&](double p) {      // np.quantile 'linear' (numpy 1.21 _lerp; 1.26's virtual index is the same at these q)
            const double vi = p * (nf - 1);
            const int lo = static_cast<int>(std::floor(vi)), hi = std::min(lo + 1, nf - 1);
            const double w = vi - lo, a_ = srt[lo], b_ = srt[hi], d = b_ - a_;
            return w >= 0.5 ? b_ - d * (1 - w) : a_ + d * w;
        };
        const double q0 = quant(0.25), q1 = quant(0.5), q2 = quant(0.75);
        std::vector<int> bins[4];
        for (int q = 0; q < nf; ++q) {
            const int b = pr[q] <= q0 ? 0 : pr[q] <= q1 ? 1 : pr[q] <= q2 ? 2 : 3;
            bins[b].push_back(face[q]);
        }
        const bool allb = !bins[0].empty() && !bins[1].empty() && !bins[2].empty() && !bins[3].empty();
        for (int d = 0; d < n_draw; ++d) {
            std::array<int, 4> pk;
            if (d % 2 == 1 && allb) {
                for (int k = 0; k < 4; ++k) pk[k] = bins[k][rng->below(static_cast<int>(bins[k].size()))];
            } else if (ub.size() >= 2) {
                const std::vector<int> b2 = rng->choice(ub, 2);
                for (int k = 0; k < 2; ++k) {
                    std::vector<int> pool;
                    for (int q : face)
                        if (pb.bars[q] == b2[k]) pool.push_back(q);
                    pk[k] = pool[rng->below(static_cast<int>(pool.size()))];
                }
                const std::vector<int> rest = rng->choice(face, 2);
                pk[2] = rest[0];
                pk[3] = rest[1];
            } else {
                const std::vector<int> c = rng->choice(face, 4);
                for (int k = 0; k < 4; ++k) pk[k] = c[k];
            }
            own.push_back(pk);
        }
    }
    return own;
}

void ransac(const Problem& pb, const std::vector<std::array<int, 4>>* picks, Rng* rng, int n_draw, std::vector<Mat3>& Rs,
            std::vector<Vec3>& ts) {
    Rs.clear();
    ts.clear();
    int nface = 0;
    for (int q = 0; q < pb.n; ++q) nface += pb.face[q];
    if (nface < 4) return;
    std::vector<std::array<int, 4>> own;
    if (!picks) {
        own = ransac_picks(pb, rng, n_draw);
        picks = &own;
    }
    // the IPPE of every pick (independent; collected in pick order, so the hypothesis list is the serial one)
    const std::vector<std::array<int, 4>>& P4 = *picks;
    std::vector<std::vector<std::pair<Mat3, Vec3>>> per(P4.size());
    parallel_for(static_cast<int>(P4.size()), [&](int ip) {
        const auto& pk = P4[ip];
        std::array<int, 4> u = pk;
        std::sort(u.begin(), u.end());
        if (std::unique(u.begin(), u.end()) != u.end()) return;
        const cv::Mat K = cv::Mat::eye(3, 3, CV_64F);
        cv::Mat obj(4, 1, CV_64FC3), img(4, 1, CV_64FC2);
        double zs = -0.0;
        for (int k = 0; k < 4; ++k) zs += pb.P[3 * pk[k] + 2];
        const double z0 = zs / 4;
        for (int k = 0; k < 4; ++k) {
            obj.at<cv::Vec3d>(k, 0) = cv::Vec3d(pb.P[3 * pk[k]], pb.P[3 * pk[k] + 1], 0.0);
            img.at<cv::Vec2d>(k, 0) = cv::Vec2d(pb.m[2 * pk[k]], pb.m[2 * pk[k] + 1]);
        }
        std::vector<cv::Mat> rv, tv;
        if (pb.cnt) cnt_add(pb.cnt->ippe, 1);
        try {
            cv::solvePnPGeneric(obj, img, K, cv::noArray(), rv, tv, false, cv::SOLVEPNP_IPPE);
        } catch (const cv::Exception&) {
            return;
        }
        for (size_t s = 0; s < rv.size() && s < tv.size(); ++s) {
            cv::Mat Rm;
            cv::Rodrigues(rv[s], Rm);
            Mat3 R;
            for (int a = 0; a < 3; ++a)
                for (int b = 0; b < 3; ++b) R(a, b) = Rm.at<double>(a, b);
            Vec3 t;
            for (int a = 0; a < 3; ++a) t[a] = tv[s].at<double>(a) - z0 * R(a, 2);
            per[ip].emplace_back(R, t);
        }
    });
    for (const auto& v : per)
        for (const auto& rt : v) {
            Rs.push_back(rt.first);
            ts.push_back(rt.second);
        }
}

// ------------------------------------------------------------------------------------------------ solve
SolveOut solve(const Problem& pb, const std::vector<std::array<int, 4>>* picks, Rng* rng, int n_draw, int n_refine) {
    if (fast_active()) return solve_fast(pb, picks, rng, n_draw, n_refine);      // FP32 on the GPU, no certification (gsc_fastpath.hpp)
    if (cuda_active()) return solve_cuda(pb, picks, rng, n_draw, n_refine);      // the same SolveOut, bit for bit (gsc_cuda.hpp)
    SolveOut o;
    o.n_all = pb.n_all;
    if (pb.n < 8) return o;
    long long tc0 = thread_cpu_ns();
    ransac(pb, picks, rng, n_draw, o.Rs, o.ts);
    if (pb.cnt) pb.cnt->ns_hyp += thread_cpu_ns() - tc0;
    if (o.Rs.empty()) return o;
    const int nh = static_cast<int>(o.Rs.size());
    o.n_hyp = nh;
    o.sup.resize(nh);
    tc0 = thread_cpu_ns();
    parallel_for(nh, [&](int h) { o.sup[h] = pb.support_of(o.Rs[h], o.ts[h]); });
    if (pb.cnt) pb.cnt->ns_sup += thread_cpu_ns() - tc0;
    tc0 = thread_cpu_ns();
    // np.argsort(-sup) with numpy's own (unstable) introsort, so exact ties -- the same 4 cells drawn twice give the same pose and the
    // same support -- come out in numpy's order whenever every other comparison agrees
    std::vector<double> key(nh);
    for (int h = 0; h < nh; ++h) key[h] = -o.sup[h];
    o.order = np_argsort(key);
    // the serial loop below, with the refines it will ask for computed ahead in parallel: a refine depends only on its start, so a
    // cached result is the one the loop would compute; candidates are speculated in order from those distinct from the solutions so far
    std::vector<int> have(nh, 0);
    std::vector<Sol> cache(nh);
    auto ahead = [&](int qi0, int first_k) {
        std::vector<int> ks;
        if (first_k >= 0 && !have[first_k]) ks.push_back(first_k);
        const int B = std::max(1, par_threads());
        for (int qi = qi0; qi < nh && static_cast<int>(ks.size()) < B; ++qi) {
            const int k = o.order[qi];
            if (have[k] || (!ks.empty() && ks[0] == k)) continue;
            bool all_d = true;
            for (int s : o.sols)
                if (!distinct(o.Rs[k], o.ts[k], o.refines[s].sol.R, o.refines[s].sol.t)) { all_d = false; break; }
            if (all_d) ks.push_back(k);
        }
        std::vector<std::exception_ptr> errs(ks.size());
        parallel_for(static_cast<int>(ks.size()), [&](int j) {
            try {
                cache[ks[j]] = refine(pb, o.Rs[ks[j]], o.ts[ks[j]]);
            } catch (...) {
                errs[j] = std::current_exception();
            }
        });
        for (size_t j = 0; j < ks.size(); ++j) {
            if (errs[j]) {
                if (static_cast<int>(j) == 0 && ks[0] == first_k) std::rethrow_exception(errs[j]);
                continue;                       // a speculated refine that failed: computed again (and raised) if the loop asks
            }
            have[ks[j]] = 1;
        }
    };
    auto get = [&](int qi) -> Sol {
        const int k = o.order[qi];
        if (!have[k]) ahead(qi + 1, k);
        if (!have[k]) return refine(pb, o.Rs[k], o.ts[k]);
        return cache[k];
    };
    o.refines.push_back({o.order[0], true, get(0)});
    o.sols.push_back(0);
    int tries = 0;
    for (int qi = 1; qi < nh; ++qi) {
        const int k = o.order[qi];
        if (static_cast<int>(o.sols.size()) >= n_refine || tries >= 2 * n_refine) break;
        bool all_d = true;
        for (int s : o.sols)
            if (!distinct(o.Rs[k], o.ts[k], o.refines[s].sol.R, o.refines[s].sol.t)) { all_d = false; break; }
        if (!all_d) continue;
        Sol rr = get(qi);
        ++tries;
        bool kept = true;
        for (int s : o.sols)
            if (!distinct(rr.R, rr.t, o.refines[s].sol.R, o.refines[s].sol.t)) { kept = false; break; }
        o.refines.push_back({k, kept, std::move(rr)});
        if (kept) o.sols.push_back(static_cast<int>(o.refines.size()) - 1);
    }
    if (pb.cnt) pb.cnt->ns_refine += thread_cpu_ns() - tc0;
    solve_finish(o);
    return o;
}

void pose_dist_deg(const Mat3& R1, const Vec3& t1, const Mat3& R2, const Vec3& t2, double& dc, double& da) { pose_dist(R1, t1, R2, t2, dc, da); }

void solve_finish(SolveOut& o) {
    // best = min(sols, key=cost): the first minimum
    int ib = 0;
    for (int s = 1; s < static_cast<int>(o.sols.size()); ++s)
        if (o.refines[o.sols[s]].sol.cost < o.refines[o.sols[ib]].sol.cost) ib = s;
    o.ibest = ib;
    const Sol& best = o.refines[o.sols[ib]].sol;
    const double med = median_of(best.d2) / MED_CHI2_2;
    o.s2 = std::max(1.0, med);
    if (std::isnan(med)) o.s2 = 1.0;
    const Mat6 Cb = o.s2 * pinv6(best.H);
    const Mat6 Ci = pinv6(Cb);
    int ir = -1;
    for (int s = 0; s < static_cast<int>(o.sols.size()); ++s) {
        if (s == ib) continue;
        const Sol& rr = o.refines[o.sols[s]].sol;
        double dc, da;
        pose_dist(rr.R, rr.t, best.R, best.t, dc, da);
        if (dc > 0.10 || da > 3.0) {
            const Mat3 Rd = rr.R * best.R.transpose();
            Vec6 dxi;
            dxi.head<3>() = rot_log(Rd);
            dxi.tail<3>() = rr.t - Rd * best.t;
            const double maha = dxi.dot(Ci * dxi);
            if (maha > 16.81 && (ir < 0 || rr.support > o.refines[o.sols[ir]].sol.support)) ir = s;
        }
    }
    o.irunner = ir;
    o.margin = ir >= 0 ? best.support / std::max(o.refines[o.sols[ir]].sol.support, 1e-9) : std::numeric_limits<double>::infinity();
    o.ok = true;
}

// ------------------------------------------------------------------------------------------------ solve, CUDA path (gsc_cuda.hpp)
// solve() with the MSAC supports and the speculative refines on the GPU: the same IPPE hypotheses (CPU), the same order (certified
// supports), the same serial loop -- its distinct decisions taken on GPU poses with their error radius, a decision inside the radius
// recomputing the refine(s) on the CPU -- and every kept solution recomputed on the CPU, so the SolveOut's hypotheses, order, refine
// sequence, solutions, best, runner, s2 and margin are the CPU path's. Only the trace of a refine that was not kept (its pose: the GPU's;
// cost / support / n_in: NaN / NaN / -1; never read by a later stage) and the GPU supports of certified hypotheses differ.
SolveOut solve_cuda(const Problem& pb, const std::vector<std::array<int, 4>>* picks, Rng* rng, int n_draw, int n_refine) {
    SolveOut o;
    o.n_all = pb.n_all;
    if (pb.n < 8) return o;
    long long tc0 = thread_cpu_ns();
    ransac(pb, picks, rng, n_draw, o.Rs, o.ts);
    if (pb.cnt) pb.cnt->ns_hyp += thread_cpu_ns() - tc0;
    if (o.Rs.empty()) return o;
    const int nh = static_cast<int>(o.Rs.size());
    o.n_hyp = nh;
    tc0 = thread_cpu_ns();
    CudaSection sec;                             // supports and the refine waves back to back (the batcher may gather groups)
    std::vector<uint8_t> sx;
    cuda_supports_certified(pb, o.Rs, o.ts, o.sup, sx);
    if (pb.cnt) pb.cnt->ns_sup += thread_cpu_ns() - tc0;
    tc0 = thread_cpu_ns();
    std::vector<double> key(nh);
    for (int h = 0; h < nh; ++h) key[h] = -o.sup[h];
    o.order = np_argsort(key);
    CudaStats& S = cuda_stats();
    std::vector<GRef> gr(nh);
    std::vector<Sol> ex(nh);
    std::vector<uint8_t> hx(nh, 0);
    std::vector<int> solk;                       // the hypothesis of each solution, in order
    auto exact = [&](int k, std::atomic<long long>& why) -> const Sol& {
        if (!hx[k]) {
            ex[k] = refine(pb, o.Rs[k], o.ts[k]);    // may raise LinAlgError, as the CPU path's refine of k
            hx[k] = 1;
            ++why;
            ++S.s1_cpu;
            if (gr[k].have && cuda_check()) cuda_check_refine(gr[k], ex[k]);
        }
        return ex[k];
    };
    auto view = [&](int k, Mat3& R, Vec3& t, double& er, double& et) {
        if (hx[k]) {
            R = ex[k].R;
            t = ex[k].t;
            er = et = 0;
        } else {
            R = gr[k].R;
            t = gr[k].t;
            er = gr[k].er;
            et = gr[k].et;
        }
    };
    // one GPU wave from position qi0 of the order: the hypotheses not yet refined, each pose-distinct (speculation only: the plain test)
    // from every current solution and from those already picked, up to 16
    auto wave = [&](int qi0) {
        std::vector<int> ks;
        for (int qi = qi0; qi < nh && static_cast<int>(ks.size()) < cuda_wave(); ++qi) {
            const int k = o.order[qi];
            if (gr[k].have || hx[k]) continue;
            if (!ks.empty()) {
                bool d = true;
                for (int s : solk) {
                    Mat3 R;
                    Vec3 t;
                    double er, et;
                    view(s, R, t, er, et);
                    if (!distinct(o.Rs[k], o.ts[k], R, t)) { d = false; break; }
                }
                for (int j = 0; d && j < static_cast<int>(ks.size()); ++j)
                    if (!distinct(o.Rs[k], o.ts[k], o.Rs[ks[j]], o.ts[ks[j]])) d = false;
                if (!d) continue;
            }
            ks.push_back(k);
        }
        std::vector<Mat3> R0;
        std::vector<Vec3> t0;
        for (int k : ks) {
            R0.push_back(o.Rs[k]);
            t0.push_back(o.ts[k]);
        }
        const std::vector<GRef> g = cuda_refines(pb, R0, t0);
        for (size_t j = 0; j < ks.size(); ++j) gr[ks[j]] = g[j];
        S.s1_gpu += static_cast<long long>(ks.size());
        if (cuda_check())
            for (size_t j = 0; j < ks.size(); ++j) {
                try {
                    cuda_check_refine(g[j], refine(pb, o.Rs[ks[j]], o.ts[ks[j]]));
                } catch (...) {
                }
            }
    };
    auto need = [&](int k, int qi) {             // a usable result for k: a certified GPU one, or the CPU's
        if (hx[k]) return;
        if (!gr[k].have) wave(qi);
        if (!gr[k].cert) exact(k, S.ref_cpu_dec);
    };
    std::vector<int> rk;
    std::vector<uint8_t> rkept;
    need(o.order[0], 0);
    rk.push_back(o.order[0]);
    rkept.push_back(1);
    solk.push_back(o.order[0]);
    int tries = 0;
    for (int qi = 1; qi < nh; ++qi) {
        const int k = o.order[qi];
        if (static_cast<int>(solk.size()) >= n_refine || tries >= 2 * n_refine) break;
        bool all_d = true;
        for (int s : solk) {
            Mat3 R;
            Vec3 t;
            double er, et;
            view(s, R, t, er, et);
            int d = distinct_cert(o.Rs[k], o.ts[k], 0, 0, R, t, er, et);
            if (d < 0) {                         // a solution: computed on the CPU anyway
                exact(s, S.ref_cpu_out);
                view(s, R, t, er, et);
                d = distinct_cert(o.Rs[k], o.ts[k], 0, 0, R, t, er, et);
            }
            if (!d) { all_d = false; break; }
        }
        if (!all_d) continue;
        need(k, qi);
        ++tries;
        bool kept = true;
        for (int s : solk) {
            Mat3 R1, R2;
            Vec3 t1, t2;
            double er1, et1, er2, et2;
            view(k, R1, t1, er1, et1);
            view(s, R2, t2, er2, et2);
            int d = distinct_cert(R1, t1, er1, et1, R2, t2, er2, et2);
            if (d < 0) {
                exact(k, S.ref_cpu_dec);
                view(k, R1, t1, er1, et1);
                d = distinct_cert(R1, t1, er1, et1, R2, t2, er2, et2);
                if (d < 0) {
                    exact(s, S.ref_cpu_out);
                    view(s, R2, t2, er2, et2);
                    d = distinct_cert(R1, t1, er1, et1, R2, t2, er2, et2);
                }
            }
            if (!d) { kept = false; break; }
        }
        rk.push_back(k);
        rkept.push_back(kept ? 1 : 0);
        if (kept) solk.push_back(k);
    }
    sec.leave();
    // every solution on the CPU (in parallel; the first failure in solution order is the one raised)
    std::vector<int> L;
    for (int s : solk)
        if (!hx[s]) L.push_back(s);
    std::vector<std::exception_ptr> errs(L.size());
    parallel_for(static_cast<int>(L.size()), [&](int j) {
        try {
            ex[L[j]] = refine(pb, o.Rs[L[j]], o.ts[L[j]]);
        } catch (...) {
            errs[j] = std::current_exception();
        }
    });
    for (size_t j = 0; j < L.size(); ++j)
        if (errs[j]) std::rethrow_exception(errs[j]);
    for (int s : L) {
        hx[s] = 1;
        ++S.ref_cpu_out;
        ++S.s1_cpu;
        if (gr[s].have && cuda_check()) cuda_check_refine(gr[s], ex[s]);
    }
    for (size_t i = 0; i < rk.size(); ++i) {
        const int k = rk[i];
        Sol sol;
        if (hx[k]) {
            sol = ex[k];
        } else {                                 // a refine not kept: the GPU's pose (trace only)
            sol.R = gr[k].R;
            sol.t = gr[k].t;
            sol.H = Mat6::Zero();
            sol.cost = sol.support = std::numeric_limits<double>::quiet_NaN();
            sol.n_in = -1;
            sol.iters = gr[k].iters;
        }
        o.refines.push_back({k, rkept[i] != 0, std::move(sol)});
        if (rkept[i]) o.sols.push_back(static_cast<int>(o.refines.size()) - 1);
    }
    if (pb.cnt) pb.cnt->ns_refine += thread_cpu_ns() - tc0;
    solve_finish(o);
    return o;
}

}  // namespace gsc
