// eskf15_core.cpp -- see eskf15_core.hpp. Each function names the reference code it
// ports (flight_client/eskf15.py, flight_client/ekf.py) and keeps its evaluation order.
#include "eskf15_core.hpp"

#include <algorithm>
#include <cstdio>
#include <limits>

namespace eskf {

// ------------------------------------------------------------------- libm --
// Called through volatile pointers: GCC folds pow(x, 2.0) into x*x (glibc's pow is not
// correctly rounded, so the two differ) and merges sin/cos of one argument into sincos.
static double (*volatile p_pow)(double, double) = &::pow;
static double (*volatile p_sin)(double) = &::sin;
static double (*volatile p_cos)(double) = &::cos;
double lpow(double x, double y) { return p_pow(x, y); }
double lsin(double x) { return p_sin(x); }
double lcos(double x) { return p_cos(x); }

int64_t TUs::to_int() const {
    if (k == INT) return i;
    if (k == FLT) {
        if (std::isnan(f)) throw std::domain_error("cannot convert float NaN to integer");
        if (std::isinf(f)) throw std::overflow_error("cannot convert float infinity to integer");
        double t = std::trunc(f);
        if (!(t >= -9.2233720368547758e18 && t < 9.2233720368547758e18))
            throw std::overflow_error("t_us out of int64 range");
        return static_cast<int64_t>(t);
    }
    throw std::invalid_argument("t_us is None");
}

// --------------------------------------------------------------- products --
M3 mm3(const M3& a, const M3& b) {
    M3 c;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            double s = 0.0;
            for (int k = 0; k < 3; ++k) s = s + a(i, k) * b(k, j);
            c(i, j) = s;
        }
    return c;
}

V3 mv3(const M3& a, const V3& x) {
    V3 y;
    for (int i = 0; i < 3; ++i) {
        double s = 0.0;
        for (int k = 0; k < 3; ++k) s = s + a(i, k) * x(k);
        y(i) = s;
    }
    return y;
}

V3 mtv3(const M3& a, const V3& x) {
    V3 y;
    for (int i = 0; i < 3; ++i) {
        double s = 0.0;
        for (int k = 0; k < 3; ++k) s = s + a(k, i) * x(k);
        y(i) = s;
    }
    return y;
}

// c(i, j) = sum_k a(i, k) b(k, j), k ascending: the j loop is innermost so it vectorises
// without changing any element's order of additions.
void mm15(const M15& a, const M15& b, M15& c) {
    for (int i = 0; i < 15; ++i) {
        double row[15];
        for (int j = 0; j < 15; ++j) row[j] = 0.0;
        for (int k = 0; k < 15; ++k) {
            const double aik = a(i, k);
            const double* bk = b.data() + 15 * k;
            for (int j = 0; j < 15; ++j) row[j] = row[j] + aik * bk[j];
        }
        for (int j = 0; j < 15; ++j) c(i, j) = row[j];
    }
}

void mm15_bt(const M15& a, const M15& b, M15& c) {
    M15 bt = b.transpose();
    mm15(a, bt, c);
}

// The same products with the left factor's zero entries skipped. Exact: every sum starts
// at +0 and can never become -0 (x + (-x) rounds to +0), so adding a term 0 * b(k, j) --
// a signed zero when b(k, j) is finite -- changes nothing. Hence the guard: with a
// non-finite b the dense product is used (0 * inf is NaN there, as in the reference).
// The propagation's F and the updates' I - KH and G are mostly zeros.
static void mm15_skip(const M15& a, const M15& b, M15& c) {
    if (!b.allFinite()) {
        mm15(a, b, c);
        return;
    }
    for (int i = 0; i < 15; ++i) {
        double row[15];
        for (int j = 0; j < 15; ++j) row[j] = 0.0;
        for (int k = 0; k < 15; ++k) {
            const double aik = a(i, k);
            if (aik == 0.0) continue;
            const double* bk = b.data() + 15 * k;
            for (int j = 0; j < 15; ++j) row[j] = row[j] + aik * bk[j];
        }
        for (int j = 0; j < 15; ++j) c(i, j) = row[j];
    }
}

// c = a @ b.T with b's zeros skipped: c(i, j) = sum_k b(j, k) a(i, k) = (b @ a.T)(j, i),
// the same products added in the same order.
static void mm15_bt_skip(const M15& a, const M15& b, M15& c) {
    const M15 at = a.transpose();
    M15 ct;
    mm15_skip(b, at, ct);
    c = ct.transpose();
}

double norm3(const V3& x) {
    double s = 0.0;
    for (int i = 0; i < 3; ++i) s = s + x(i) * x(i);
    return std::sqrt(s);
}

static double norm4(const V4& x) {
    double s = 0.0;
    for (int i = 0; i < 4; ++i) s = s + x(i) * x(i);
    return std::sqrt(s);
}

// ------------------------------------------------ ekf.py quaternion helpers --
M3 skew(const V3& v) {
    M3 s;
    s << 0.0, -v(2), v(1),
         v(2), 0.0, -v(0),
         -v(1), v(0), 0.0;
    return s;
}

M3 quat_to_rot(const V4& q) {
    const double qw = q(0), qx = q(1), qy = q(2), qz = q(3);
    M3 R;
    R << 1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw), 2.0 * (qx * qz + qy * qw),
         2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw),
         2.0 * (qx * qz - qy * qw), 2.0 * (qy * qz + qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy);
    return R;
}

V4 quat_normalize(const V4& q) {
    const double n = norm4(q);
    if (n > 1e-12) {
        V4 r;
        for (int i = 0; i < 4; ++i) r(i) = q(i) / n;
        return r;
    }
    return V4(1.0, 0.0, 0.0, 0.0);
}

V4 quat_mul(const V4& a, const V4& b) {
    const double w1 = a(0), x1 = a(1), y1 = a(2), z1 = a(3);
    const double w2 = b(0), x2 = b(1), y2 = b(2), z2 = b(3);
    return V4(w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
              w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
              w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
              w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2);
}

V4 quat_from_rotvec(const V3& rv) {
    const double angle = norm3(rv);
    if (angle < 1e-8) return quat_normalize(V4(1.0, rv(0) / 2.0, rv(1) / 2.0, rv(2) / 2.0));
    V3 axis;
    for (int i = 0; i < 3; ++i) axis(i) = rv(i) / angle;
    const double half = angle / 2.0;
    const double c = lcos(half), s = lsin(half);
    return V4(c, axis(0) * s, axis(1) * s, axis(2) * s);
}

// eskf15._right_jacobian
M3 right_jacobian(const V3& phi) {
    const double a = norm3(phi);
    const M3 K = skew(phi);
    const M3 KK = mm3(K, K);
    M3 out;
    if (a < 1e-7) {
        const double c6 = 1.0 / 6.0;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                out(i, j) = ((i == j ? 1.0 : 0.0) - 0.5 * K(i, j)) + c6 * KK(i, j);
        return out;
    }
    const double c1 = (1.0 - lcos(a)) / (a * a);
    const double c2 = (a - lsin(a)) / lpow(a, 3.0);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            out(i, j) = ((i == j ? 1.0 : 0.0) - c1 * K(i, j)) + c2 * KK(i, j);
    return out;
}

// ---------------------------------------------------------- LAPACK dgesv --
namespace {
const double SFMIN = std::numeric_limits<double>::min();   // dlamch('S')

struct CM {                                   // column-major view, leading dimension lda
    double* a;
    int lda;
    double& operator()(int r, int c) const { return a[r + static_cast<size_t>(c) * lda]; }
};

void laswp(const CM& A, int r0, int c0, int ncols, int k1, int k2, const int* ipiv) {
    for (int i = k1; i < k2; ++i) {
        const int ip = ipiv[i];
        if (ip != i)
            for (int j = 0; j < ncols; ++j) std::swap(A(r0 + i, c0 + j), A(r0 + ip, c0 + j));
    }
}

// Reference LAPACK 3.10 DGETRF2 (recursive LU with partial pivoting) on the m x n block at
// (r0, c0); ipiv[] 0-based, relative to r0. Returns INFO.
int dgetrf2(const CM& A, int r0, int c0, int m, int n, int* ipiv) {
    int info = 0;
    if (m == 0 || n == 0) return 0;
    if (m == 1) {
        ipiv[0] = 0;
        if (A(r0, c0) == 0.0) info = 1;
    } else if (n == 1) {
        int i = 0;                                         // IDAMAX: first max |x|
        double dmax = std::fabs(A(r0, c0));
        for (int k = 1; k < m; ++k) {
            const double t = std::fabs(A(r0 + k, c0));
            if (t > dmax) { i = k; dmax = t; }
        }
        ipiv[0] = i;
        if (A(r0 + i, c0) != 0.0) {
            if (i != 0) std::swap(A(r0, c0), A(r0 + i, c0));
            if (std::fabs(A(r0, c0)) >= SFMIN) {
                const double s = 1.0 / A(r0, c0);           // DSCAL by the reciprocal
                for (int k = 1; k < m; ++k) A(r0 + k, c0) = s * A(r0 + k, c0);
            } else {
                for (int k = 1; k < m; ++k) A(r0 + k, c0) = A(r0 + k, c0) / A(r0, c0);
            }
        } else {
            info = 1;
        }
    } else {
        const int n1 = std::min(m, n) / 2, n2 = n - n1;
        int iinfo = dgetrf2(A, r0, c0, m, n1, ipiv);
        if (info == 0 && iinfo > 0) info = iinfo;
        laswp(A, r0, c0 + n1, n2, 0, n1, ipiv);
        // DTRSM('L','L','N','U'): A12 := inv(L11) A12
        for (int j = 0; j < n2; ++j)
            for (int k = 0; k < n1; ++k) {
                const double bk = A(r0 + k, c0 + n1 + j);
                if (bk != 0.0)
                    for (int i = k + 1; i < n1; ++i)
                        A(r0 + i, c0 + n1 + j) = A(r0 + i, c0 + n1 + j) - bk * A(r0 + i, c0 + k);
            }
        // DGEMM('N','N', alpha=-1, beta=1): A22 := A22 - A21 A12
        for (int j = 0; j < n2; ++j)
            for (int l = 0; l < n1; ++l) {
                const double temp = -1.0 * A(r0 + l, c0 + n1 + j);
                for (int i = 0; i < m - n1; ++i)
                    A(r0 + n1 + i, c0 + n1 + j) = A(r0 + n1 + i, c0 + n1 + j) + temp * A(r0 + n1 + i, c0 + l);
            }
        iinfo = dgetrf2(A, r0 + n1, c0 + n1, m - n1, n2, ipiv + n1);
        if (info == 0 && iinfo > 0) info = iinfo + n1;
        for (int i = n1; i < std::min(m, n); ++i) ipiv[i] += n1;
        laswp(A, r0, c0, n1, n1, std::min(m, n), ipiv);
    }
    return info;
}
}  // namespace

bool lapack_solve(const MatX& Ain, MatX& B) {
    const int n = static_cast<int>(Ain.rows());
    if (Ain.cols() != n || B.rows() != n) throw std::invalid_argument("lapack_solve: shape");
    if (n > 64) throw std::invalid_argument("lapack_solve: n > 64 (blocked DGETRF not ported)");
    const int nrhs = static_cast<int>(B.cols());
    std::vector<double> a(static_cast<size_t>(n) * n), b(static_cast<size_t>(n) * nrhs);
    CM A{a.data(), n}, Bm{b.data(), n};
    for (int c = 0; c < n; ++c)
        for (int r = 0; r < n; ++r) A(r, c) = Ain(r, c);
    for (int c = 0; c < nrhs; ++c)
        for (int r = 0; r < n; ++r) Bm(r, c) = B(r, c);
    std::vector<int> ipiv(n > 0 ? n : 1);
    if (dgetrf2(A, 0, 0, n, n, ipiv.data()) > 0) return false;
    // DGETRS('N'): row interchanges, then L (unit) and U solves, column by column
    laswp(Bm, 0, 0, nrhs, 0, n, ipiv.data());
    for (int j = 0; j < nrhs; ++j) {
        for (int k = 0; k < n; ++k) {
            const double bk = Bm(k, j);
            if (bk != 0.0)
                for (int i = k + 1; i < n; ++i) Bm(i, j) = Bm(i, j) - bk * A(i, k);
        }
        for (int k = n - 1; k >= 0; --k) {
            if (Bm(k, j) != 0.0) {
                Bm(k, j) = Bm(k, j) / A(k, k);
                const double bk = Bm(k, j);
                for (int i = 0; i < k; ++i) Bm(i, j) = Bm(i, j) - bk * A(i, k);
            }
        }
    }
    for (int c = 0; c < nrhs; ++c)
        for (int r = 0; r < n; ++r) B(r, c) = Bm(r, c);
    return true;
}

// ================================================================== Core ==
Core::Core() {
    double* s = accel_scale.fresh();
    double* k = gyro_scale.fresh();
    for (int i = 0; i < 3; ++i) { s[i] = 1.0; k[i] = 1.0; }
    q.fresh()[0] = 1.0;
    last_F.setZero();
}

// ESKF15.reset -- the array/scalar part; the Python side computes p0/v0/q0/P0 and the
// sigmas with the reference's own expressions.
void Core::reset_core(const V3& p0, const V3& v0, const V4& q0, const M15& P0) {
    set3(p, p0);
    set3(v, v0);
    setq(q0);
    set3(ab, V3::Zero());
    set3(wb, V3::Zero());
    setP(P0);
    dsa_valid = false;
    has_prev_a = has_prev_w = false;
    last_k = V3::Ones();
    t_us = TUs::none();
    buf.clear();
    abz_inflate_us = TUs::none();
    armed = false;
    has_rest_since = false;
    rest_since = 0.0;
    at_rest = false;
    has_arm_p = false;
    arm_us = TUs::none();
    n_predict = n_dt_reject = ab_sanity_hits = 0;
    set3(w_body, V3::Zero());
    set3(a_body, V3::Zero());
    set3(last_a_world, V3::Zero());
}

// ESKF15.predict
bool Core::predict(const V3& a_m, const V3& w_m_in, double dt, const TUs& t, const V3* a_rest) {
    if (!(a_m.allFinite() && w_m_in.allFinite())) return false;
    if (!std::isfinite(dt) || dt <= 0.0) {
        n_dt_reject += 1;
        return false;
    }
    if (dt > cfg.dt_max) {
        n_dt_reject += 1;
        inflate_for_gap(dt);
        if (t.has()) t_us = t;
        has_prev_a = has_prev_w = false;
        return false;
    }
    const V3 k = get3(gyro_scale);
    const V3 w_raw = w_m_in;
    V3 w_m = w_m_in;
    if (!gyro_map_is_eye) w_m = mv3(gyro_map, w_m_in);
    const V3 a_prev = has_prev_a ? prev_a : a_m;
    const V3 w_prev = has_prev_w ? prev_w : w_m;

    const V3 sA = get3(accel_scale);
    const V3 ab0 = get3(ab), wb0 = get3(wb);
    V3 ac, wc, ac_prev, wc_prev;
    for (int i = 0; i < 3; ++i) {
        ac(i) = sA(i) * (a_m(i) - ab0(i));
        wc(i) = k(i) * (w_m(i) - wb0(i));
        ac_prev(i) = sA(i) * (a_prev(i) - ab0(i));
        wc_prev(i) = k(i) * (w_prev(i) - wb0(i));
    }
    set3(a_body, ac);
    set3(w_body, wc);

    const bool half_step = !euler_integration;
    const V4 q0 = getq();
    V3 dtheta, a_eff;
    M3 R_eff;
    if (euler_integration) {
        for (int i = 0; i < 3; ++i) dtheta(i) = wc(i) * dt;
        R_eff = quat_to_rot(q0);
        a_eff = ac;
    } else {
        V3 w_mid, cr;
        for (int i = 0; i < 3; ++i) w_mid(i) = 0.5 * (wc_prev(i) + wc(i));
        cr << wc_prev(1) * wc(2) - wc_prev(2) * wc(1),
              wc_prev(2) * wc(0) - wc_prev(0) * wc(2),
              wc_prev(0) * wc(1) - wc_prev(1) * wc(0);
        const double c12 = dt * dt / 12.0;
        for (int i = 0; i < 3; ++i) dtheta(i) = w_mid(i) * dt + c12 * cr(i);
        V3 half;
        for (int i = 0; i < 3; ++i) half(i) = 0.5 * dtheta(i);
        const V4 q_half = quat_normalize(quat_mul(q0, quat_from_rotvec(half)));
        R_eff = quat_to_rot(q_half);
        for (int i = 0; i < 3; ++i) a_eff(i) = 0.5 * (ac_prev(i) + ac(i));
    }
    const V3 g = get3(g_ned);
    const V3 Ra = mv3(R_eff, a_eff);
    V3 a_world;
    for (int i = 0; i < 3; ++i) a_world(i) = Ra(i) + g(i);
    set3(last_a_world, a_world);

    propagate_cov(R_eff, a_eff, dtheta, dt, half_step, &k);

    const V3 p0 = get3(p), v0 = get3(v);
    V3 p1, v1;
    for (int i = 0; i < 3; ++i) {
        p1(i) = (p0(i) + v0(i) * dt) + ((0.5 * a_world(i)) * dt) * dt;
        v1(i) = v0(i) + a_world(i) * dt;
    }
    set3(p, p1);
    set3(v, v1);
    setq(quat_normalize(quat_mul(q0, quat_from_rotvec(dtheta))));

    prev_a = a_m;
    has_prev_a = true;
    prev_w = w_m;
    has_prev_w = true;
    if (t.has()) t_us = t;
    n_predict += 1;

    // RELOCJERK first-motion launch relief (RELOC_ARM_SIG_V, read at this moment)
    if (has_arm_p && launch_relief_done == 0) {
        V3 d;
        for (int i = 0; i < 3; ++i) d(i) = p1(i) - arm_p(i);
        if (norm3(d) > 0.3) {
            launch_relief_done = 1;
            const double sv = envf ? envf("RELOC_ARM_SIG_V", 0.0) : 0.0;
            if (sv > 0.0) {
                const double sth = envf ? envf("RELOC_ARM_SIG_TH", 0.11) : 0.11;
                inject_collision_burst(sv, sth, 0.0);
                if (print) {
                    char msg[96];
                    std::snprintf(msg, sizeof msg, "[RELOC][MOTIONBURST] first-motion relief sig_v=%.3f", sv);
                    print(msg);
                }
            }
        }
    }
    if (norm3(get3(ab)) > cfg.ab_sanity) ab_sanity_hits += 1;

    // the at-rest test on the raw sample: a lead (ESKF15_ACC_LAG_S) amplifies the accelerometer's count steps ~3.6x
    update_rest_state(a_rest ? *a_rest : a_m, w_m, dt);
    push_snapshot(t, dt, a_m, w_raw, a_rest);
    return true;
}

// ESKF15.transition_matrix
M15 Core::transition_matrix(const M3& R_eff, const V3& a_eff, const V3& dtheta, double dt,
                            bool half_step, const V3* k) {
    M3 Dk = M3::Zero();
    for (int i = 0; i < 3; ++i) Dk(i, i) = k ? (*k)(i) : 1.0;
    M15 F = M15::Identity();
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) F(IP + i, IV + j) = (i == j ? 1.0 : 0.0) * dt;
    const M3 S_a = skew(a_eff);
    const M3 Jr = right_jacobian(dtheta);
    V3 half;
    for (int i = 0; i < 3; ++i) half(i) = 0.5 * dtheta(i);
    const M3 M = half_step ? M3(quat_to_rot(quat_from_rotvec(half)).transpose()) : M3::Identity();
    if (!dsa_valid) {
        const V3 s = get3(accel_scale);
        dsa = M3::Zero();
        for (int i = 0; i < 3; ++i) dsa(i, i) = s(i);
        dsa_valid = true;
    }
    const M3 negR = -R_eff;
    const M3 RSM = mm3(mm3(negR, S_a), M);                 // -R_eff @ S_a @ M
    const M3 RD = mm3(negR, dsa);                           // -R_eff @ Dsa
    const M3 negJr = -Jr;
    const M3 JD = mm3(negJr, Dk);                           // -Jr @ Dk
    const M3 Rot_T = quat_to_rot(quat_from_rotvec(dtheta)).transpose();
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            F(IV + i, ITH + j) = RSM(i, j) * dt;
            F(IV + i, IAB + j) = RD(i, j) * dt;
            F(ITH + i, ITH + j) = Rot_T(i, j);
            F(ITH + i, IWB + j) = JD(i, j) * dt;
        }
    M3 X = M3::Zero();                                      // R_eff @ S_a @ Jr_h @ Dk
    if (half_step) {
        const M3 Jr_h = right_jacobian(half);
        X = mm3(mm3(mm3(R_eff, S_a), Jr_h), Dk);
        const double c = 0.5 * dt * dt;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) F(IV + i, IWB + j) = c * X(i, j);
    }
    if (second_order) {
        const M3 hR = -0.5 * R_eff;                         // (-0.5) * R_eff, elementwise
        const M3 A1 = mm3(mm3(hR, S_a), M);
        const M3 A2 = mm3(hR, dsa);
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) {
                F(IP + i, ITH + j) = (A1(i, j) * dt) * dt;
                F(IP + i, IAB + j) = (A2(i, j) * dt) * dt;
            }
        if (half_step) {
            const double c = 0.25 * lpow(dt, 3.0);
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j) F(IP + i, IWB + j) = c * X(i, j);
        }
    }
    return F;
}

// ESKF15._propagate_cov
void Core::propagate_cov(const M3& R_eff, const V3& a_eff, const V3& dtheta, double dt,
                         bool half_step, const V3* k) {
    const M15 F = transition_matrix(R_eff, a_eff, dtheta, dt, half_step, k);
    last_F = F;
    has_last_F = true;
    last_k = k ? *k : V3::Ones();
    M15 FP, P1;
    mm15_skip(F, Pm(), FP);
    mm15_bt_skip(FP, F, P1);
    const double vi = lpow(sigma_a, 2.0) * dt;
    const double th = lpow(sigma_w, 2.0) * dt;
    const double ai = lpow(sigma_aw, 2.0) * dt;
    const double wi = lpow(sigma_ww, 2.0) * dt;
    double qd[15];
    const double prw = lpow(sigma_prw, 2.0) * dt;
    const double prw_diag[3] = {1.0, 1.0, lpow(sigma_prw_z_scale, 2.0)};
    const double aw_diag[3] = {1.0, 1.0, lpow(sigma_aw_z_scale, 2.0)};
    for (int i = 0; i < 3; ++i) {
        qd[IP + i] = prw_diag[i] * prw;
        qd[IV + i] = vi;
        qd[ITH + i] = (last_k(i) * last_k(i)) * th;     // numpy array ** 2 is a square
        qd[IAB + i] = aw_diag[i] * ai;
        qd[IWB + i] = wi;
    }
    for (int i = 0; i < 15; ++i) P1(i, i) = P1(i, i) + qd[i];
    M15 Pn;
    for (int i = 0; i < 15; ++i)
        for (int j = 0; j < 15; ++j) Pn(i, j) = 0.5 * (P1(i, j) + P1(j, i));
    setP(Pn);
    if (cb.on && cb.m()) cb_decay(dt, &F);           // ColoredBias: X <- F X rho, B, u (gsc-corrfus)
}

// ColoredBias.decay (gsc-corrfus): rho = exp(-dt / tau); X <- (F X) rho, B <- rho^2 B + (1 - rho^2) I, u <- rho u
void Core::cb_decay(double dt, const M15* F) {
    if (cb.m() == 0 || !(dt > 0.0)) return;
    const double rho = std::exp(-dt / cb.tau);
    const int n3 = 3 * cb.m();
    bool any_const = false;
    for (uint8_t k : cb.konst) any_const = any_const || (k != 0);
    if (any_const) {
        // gsc-corrsig: per-slot rho, 1 for a random-constant slot -- ColoredBias.decay's second branch, the same products
        // in the same order (X * r, outer(r, r) * B + diag(1 - r r), r * u)
        std::vector<double> r(n3);
        for (int s = 0; s < cb.m(); ++s)
            for (int k = 0; k < 3; ++k) r[3 * s + k] = cb.konst[s] ? 1.0 : rho;
        MatX Xc = F ? mm(*F, cb.X) : cb.X;
        for (int i = 0; i < NX; ++i)
            for (int j = 0; j < n3; ++j) Xc(i, j) = Xc(i, j) * r[j];
        cb.X = Xc;
        MatX Bc(n3, n3);
        for (int i = 0; i < n3; ++i)
            for (int j = 0; j < n3; ++j) Bc(i, j) = (r[i] * r[j]) * cb.B(i, j) + (i == j ? 1.0 - r[i] * r[i] : 0.0);
        MatX Bs(n3, n3);
        for (int i = 0; i < n3; ++i)
            for (int j = 0; j < n3; ++j) Bs(i, j) = 0.5 * (Bc(i, j) + Bc(j, i));
        cb.B = Bs;
        for (int i = 0; i < n3; ++i) cb.u(i) = r[i] * cb.u(i);
        return;
    }
    MatX X1 = F ? mm(*F, cb.X) : cb.X;
    for (int i = 0; i < NX; ++i)
        for (int j = 0; j < n3; ++j) X1(i, j) = X1(i, j) * rho;
    cb.X = X1;
    const double rr = rho * rho;
    const double c = 1.0 - rho * rho;
    MatX B1(n3, n3);
    for (int i = 0; i < n3; ++i)
        for (int j = 0; j < n3; ++j) B1(i, j) = rr * cb.B(i, j) + c * (i == j ? 1.0 : 0.0);
    MatX B2(n3, n3);
    for (int i = 0; i < n3; ++i)
        for (int j = 0; j < n3; ++j) B2(i, j) = 0.5 * (B1(i, j) + B1(j, i));
    cb.B = B2;
    for (int i = 0; i < n3; ++i) cb.u(i) = rho * cb.u(i);
}

void Core::cb_zero_row(int row) {
    if (cb.on && cb.m())
        for (int j = 0; j < 3 * cb.m(); ++j) cb.X(row, j) = 0.0;
}

// ESKF15._inflate_for_gap
void Core::inflate_for_gap(double gap_s) {
    const double g0 = (0.0 > gap_s) ? 0.0 : gap_s;           // Python max(gap_s, 0.0)
    const double g = (5.0 < g0) ? 5.0 : g0;                   // min(..., 5.0)
    const double va = lpow(sigma_a, 2.0);
    const double prw = lpow(sigma_prw, 2.0);
    const M15 Pc = Pm();
    M15 Pw = Pc;
    const double prw_z[3] = {1.0, 1.0, lpow(sigma_prw_z_scale, 2.0)};
    const double tr = (Pc(IV, IV) + Pc(IV + 1, IV + 1)) + Pc(IV + 2, IV + 2);   // np.trace
    const double xp = (va * lpow(g, 3.0)) / 3.0 + ((tr / 3.0) * g) * g;
    const double xv = va * g;
    const double xth = lpow(sigma_w, 2.0) * g;
    const double xab = lpow(sigma_aw, 2.0) * g;
    const double ab_d[3] = {1.0, 1.0, lpow(sigma_aw_z_scale, 2.0)};
    const double xwb = lpow(sigma_ww, 2.0) * g;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            const double e = (i == j ? 1.0 : 0.0);
            Pw(IP + i, IP + j) = Pw(IP + i, IP + j) + e * xp;
        }
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) Pw(IP + i, IP + j) = Pw(IP + i, IP + j) + (i == j ? prw_z[i] : 0.0) * (prw * g);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            const double e = (i == j ? 1.0 : 0.0);
            Pw(IV + i, IV + j) = Pw(IV + i, IV + j) + e * xv;
            Pw(ITH + i, ITH + j) = Pw(ITH + i, ITH + j) + e * xth;
            Pw(IAB + i, IAB + j) = Pw(IAB + i, IAB + j) + (i == j ? ab_d[i] : 0.0) * xab;
            Pw(IWB + i, IWB + j) = Pw(IWB + i, IWB + j) + e * xwb;
        }
    M15 Pn;
    for (int i = 0; i < 15; ++i)
        for (int j = 0; j < 15; ++j) Pn(i, j) = 0.5 * (Pw(i, j) + Pw(j, i));
    setP(Pn);
    if (cb.on && cb.m()) cb_decay(g, nullptr);       // ColoredBias over the skipped gap (the state coasts)
}

// ESKF15._update_rest_state
void Core::update_rest_state(const V3& a_m, const V3& w_m, double dt) {
    bool ok = norm3(w_m) < cfg.rest_w;
    if (ok) {
        const V3 s = get3(accel_scale);
        V3 as;
        for (int i = 0; i < 3; ++i) as(i) = a_m(i) * s(i);
        ok = std::fabs(norm3(as) - g_ned.r()[2]) < cfg.rest_a;
    }
    if (!ok) {
        has_rest_since = false;
        at_rest = false;
        return;
    }
    rest_since = (has_rest_since ? rest_since : 0.0) + dt;
    has_rest_since = true;
    at_rest = rest_since >= cfg.rest_hold_s;
}

// ESKF15._push_snapshot
void Core::push_snapshot(const TUs& t, double dt, const V3& a_m, const V3& w_m, const V3* a_rest) {
    if (!t.has()) return;
    Snap e;
    e.t_us = t.to_int();
    e.dt = dt;
    e.a = a_m;
    e.a_rest = a_rest ? *a_rest : a_m;
    e.w = w_m;
    e.p = get3(p);
    e.v = get3(v);
    e.q = getq();
    e.ab = get3(ab);
    e.wb = get3(wb);
    e.P = Pm();
    e.has_pa = has_prev_a;
    e.pa = prev_a;
    e.has_pw = has_prev_w;
    e.pw = prev_w;
    e.has_rs = has_rest_since;
    e.rs = rest_since;
    e.ar = at_rest;
    if (cb.on) e.cb = cb;
    buf.push_back(std::move(e));
    const double horizon = cfg.rewind_buf_s * 1e6;
    const int64_t t_new = buf.back().t_us;
    while (buf.size() > 2 && static_cast<double>(t_new - buf.front().t_us) > horizon) buf.pop_front();
}

// ESKF15._restore
void Core::restore(const Snap& e) {
    set3(p, e.p);
    set3(v, e.v);
    setq(e.q);
    set3(ab, e.ab);
    set3(wb, e.wb);
    setP(e.P);
    has_prev_a = e.has_pa;
    prev_a = e.pa;
    has_prev_w = e.has_pw;
    prev_w = e.pw;
    t_us = TUs::of_int(e.t_us);
    has_rest_since = e.has_rs;
    rest_since = e.rs;
    at_rest = e.ar;
    if (cb.on) {                      // an epoch buffered before the states were enabled had none: empty
        if (e.cb.on) {
            cb = e.cb;
        } else {
            cb.clear();
        }
    }
}

// ESKF15._mark_pad
void Core::mark_pad(const Pad& rec) {
    if (buf.empty() || !t_us.eq_int(buf.back().t_us)) return;
    Snap& e = buf.back();
    e.p = get3(p);
    e.v = get3(v);
    e.q = getq();
    e.ab = get3(ab);
    e.wb = get3(wb);
    e.P = Pm();
    if (cb.on) e.cb = cb;
    e.pads.push_back(rec);
}

// ESKF15._rewind_begin, after its `cap_us is None or len(buf) < 2` test and int(cap_us)
bool Core::rewind_begin(int64_t cap, std::vector<Snap>& tail, double& rewound_ms) {
    if (cap <= buf.front().t_us || cap >= buf.back().t_us) return false;
    size_t k = 0;
    for (size_t i = 0; i < buf.size(); ++i) {
        if (buf[i].t_us <= cap)
            k = i;
        else
            break;
    }
    if (buf[k + 1].t_us - cap < cap - buf[k].t_us) ++k;   // the nearer epoch
    rewound_ms = static_cast<double>(buf.back().t_us - buf[k].t_us) * 1e-3;
    tail.assign(std::make_move_iterator(buf.begin() + k + 1), std::make_move_iterator(buf.end()));
    buf.erase(buf.begin() + k + 1, buf.end());
    restore(buf[k]);
    return true;
}

// ESKF15._rewind_end
void Core::rewind_end(std::vector<Snap>& tail) {
    if (!buf.empty()) {            // the anchor write-back
        Snap& e = buf.back();
        e.p = get3(p);
        e.v = get3(v);
        e.q = getq();
        e.ab = get3(ab);
        e.wb = get3(wb);
        e.P = Pm();
        if (cb.on) e.cb = cb;
    }
    for (const Snap& e : tail) {
        predict(e.a, e.w, e.dt, TUs::of_int(e.t_us), &e.a_rest);
        if (abz_inflate_us.has() && abz_inflate_us.eq_int(e.t_us)) inflate_abz();
        for (const Pad& ev : e.pads) {
            if (ev.kind == 1)
                apply_rest(ev.a, ev.w);
            else if (ev.kind == 2)
                apply_zupt(ev.s);
            else
                apply_level_fc(ev.a, ev.s);
            mark_pad(ev);
        }
    }
    tail.clear();
}

// ESKF15._inflate_abz
void Core::inflate_abz() {
    const double target = lpow(cfg.sigma_ab0 * sigma_ab0_z_scale, 2.0);
    const int zi = IAB + 2;
    if (Pm()(zi, zi) < target) {
        M15 Pw = Pm();
        for (int j = 0; j < 15; ++j) Pw(zi, j) = 0.0;
        for (int i = 0; i < 15; ++i) Pw(i, zi) = 0.0;
        Pw(zi, zi) = target;
        M15 Pn;
        for (int i = 0; i < 15; ++i)
            for (int j = 0; j < 15; ++j) Pn(i, j) = 0.5 * (Pw(i, j) + Pw(j, i));
        setP(Pn);
        cb_zero_row(zi);
    }
    if (!buf.empty() && t_us.eq_int(buf.back().t_us)) {
        buf.back().P = Pm();
        if (cb.on) buf.back().cb = cb;
    }
}

static MatX eye_times(int n, double s) {       // np.eye(n) * s
    MatX m(n, n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) m(i, j) = (i == j ? 1.0 : 0.0) * s;
    return m;
}

// ESKF15._apply_level_fc
Rec& Core::apply_level_fc(const V3& y, double sig) {
    const V3 h0 = mtv3(quat_to_rot(getq()), V3(0.0, 0.0, 1.0));
    MatX H = MatX::Zero(3, NX);
    const M3 S = skew(h0);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) H(i, ITH + j) = S(i, j);
    VecX r(3);
    for (int i = 0; i < 3; ++i) r(i) = y(i) - h0(i);
    MatX V = eye_times(3, sig);                 // np.eye(3) * sig * sig
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) V(i, j) = V(i, j) * sig;
    return correct(H, r, V, "level_fc", 2, true, 1.0, 1.0);
}

// ESKF15._apply_rest (a_m already accel-scaled)
void Core::apply_rest(const V3& a_m, const V3& w_m) {
    MatX H = MatX::Zero(3, NX);
    for (int i = 0; i < 3; ++i) H(i, IV + i) = 1.0;
    {
        const V3 v0 = get3(v);
        VecX r(3);
        for (int i = 0; i < 3; ++i) r(i) = -v0(i);
        correct(H, r, eye_times(3, lpow(cfg.sigma_zupt, 2.0)), "zupt", 3, true, 1.0, 1.0);
    }
    {
        const M3 Rm = quat_to_rot(getq());
        const V3 g = get3(g_ned);
        V3 ng;
        for (int i = 0; i < 3; ++i) ng(i) = -g(i);
        const V3 h0 = mtv3(Rm, ng);
        MatX H2 = MatX::Zero(3, NX);
        const M3 S = skew(h0);
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) H2(i, ITH + j) = S(i, j);
        VecX r(3);
        for (int i = 0; i < 3; ++i) r(i) = a_m(i) - h0(i);
        correct(H2, r, eye_times(3, lpow(cfg.sigma_lvl, 2.0)), "level", 3, true, 1.0, 1.0);
    }
    {
        MatX H3 = MatX::Zero(3, NX);
        for (int i = 0; i < 3; ++i) H3(i, IWB + i) = 1.0;
        const V3 wb0 = get3(wb);
        VecX r(3);
        for (int i = 0; i < 3; ++i) r(i) = w_m(i) - wb0(i);
        correct(H3, r, eye_times(3, lpow(cfg.sigma_gb, 2.0)), "gyrobias", 3, true, 1.0, 1.0);
    }
}

// ESKF15._apply_zupt
void Core::apply_zupt(double s) {
    MatX H = MatX::Zero(3, NX);
    for (int i = 0; i < 3; ++i) H(i, IV + i) = 1.0;
    const V3 v0 = get3(v);
    VecX r(3);
    for (int i = 0; i < 3; ++i) r(i) = -v0(i);
    correct(H, r, eye_times(3, lpow(s, 2.0)), "zupt", 3, false, 1.0, 1.0);
}

Rec& Core::reject(const std::string& name, long dof, const double* nis, const VecX* innov) {
    Rec r;
    r.name = name;
    r.accepted = false;
    r.dof = static_cast<int>(dof);
    if (nis) { r.has_nis = true; r.nis = *nis; }
    if (innov) { r.has_innov = true; r.innov = *innov; }
    return record(std::move(r));
}

static M15 sym15(const M15& A) {                 // 0.5 * (A + A.T)
    M15 S;
    for (int i = 0; i < 15; ++i)
        for (int j = 0; j < 15; ++j) S(i, j) = 0.5 * (A(i, j) + A(j, i));
    return S;
}

// ESKF15Base._correct_aug (gsc-corrfus): _correct on the state augmented with the ColoredBias states -- the same
// gate and gain scaling, Joseph form on the (15 + 3m) covariance [[P, X], [X^T, B]], H_a = [H, Hu]; cb.consider: no
// gain on u. Every expression in numpy's order (mm / mm_bt: sum over k ascending), as correct() below.
Rec& Core::correct_aug(const MatX& H, const VecX& r, const MatX& V0, const std::string& name, long dof,
                       bool gate, double att_gain_scale, double bias_gain_scale, const MatX* Hu, const MatX* consider) {
    const int m = static_cast<int>(r.size());
    const int n3 = 3 * cb.m();
    const int n = NX + n3;
    MatX Hb = MatX::Zero(m, n3);
    if (Hu) {
        if (Hu->rows() != m || Hu->cols() != n3) throw std::invalid_argument("correct: Hu shape (m x 3 slots)");
        Hb = *Hu;
    }
    if (!Hb.allFinite()) return reject(name, dof, nullptr, nullptr);
    const M15 P0 = Pm();
    MatX Pa(n, n);
    for (int i = 0; i < NX; ++i)
        for (int j = 0; j < NX; ++j) Pa(i, j) = P0(i, j);
    for (int i = 0; i < NX; ++i)
        for (int j = 0; j < n3; ++j) {
            Pa(i, NX + j) = cb.X(i, j);
            Pa(NX + j, i) = cb.X(i, j);
        }
    for (int i = 0; i < n3; ++i)
        for (int j = 0; j < n3; ++j) Pa(NX + i, NX + j) = cb.B(i, j);
    MatX Ha(m, n);
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < NX; ++j) Ha(i, j) = H(i, j);
        for (int j = 0; j < n3; ++j) Ha(i, NX + j) = Hb(i, j);
    }
    const MatX PHt = mm_bt(Pa, Ha);                      // Pa @ Ha.T   (n x m)
    const MatX HPHt = mm(Ha, PHt);                       // Ha @ PHt    (m x m)
    auto make_S = [&](const MatX& V) {
        MatX S(m, m);
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < m; ++j) S(i, j) = HPHt(i, j) + V(i, j);
        MatX Ss(m, m);
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < m; ++j) Ss(i, j) = 0.5 * (S(i, j) + S(j, i));
        return Ss;
    };
    MatX S = make_S(V0);
    double nis;
    {
        MatX x = r;
        if (!lapack_solve(S, x)) return reject(name, dof, nullptr, nullptr);
        double s = 0.0;
        for (int i = 0; i < m; ++i) s = s + r(i) * x(i, 0);
        nis = s;
    }
    if (!std::isfinite(nis)) return reject(name, dof, nullptr, nullptr);
    double inflate = 1.0;
    MatX V = V0;
    if (gate) {
        const double hard = cfg.chi2_999_get(dof), soft = cfg.chi2_95_get(dof);
        if (nis > hard) return reject(name, dof, &nis, &r);
        if (nis > soft) {
            inflate = nis / soft;
            for (int i = 0; i < m; ++i)
                for (int j = 0; j < m; ++j) V(i, j) = V0(i, j) * inflate;
            S = make_S(V);
        }
    }
    MatX Xs = PHt.transpose();                           // m x n
    MatX St = S.transpose();
    if (!lapack_solve(St, Xs)) return reject(name, dof, &nis, nullptr);
    MatX K = Xs.transpose();                             // n x m
    if (att_gain_scale != 1.0)
        for (int i = ITH; i < ITH + 3; ++i)
            for (int j = 0; j < m; ++j) K(i, j) = K(i, j) * att_gain_scale;
    if (bias_gain_scale != 1.0)
        for (int i = IAB; i < IAB + 3; ++i)
            for (int j = 0; j < m; ++j) K(i, j) = K(i, j) * bias_gain_scale;
    if (consider) {
        // C = zeros(NX + 3m, c); C[:NX] = consider; K = K - C @ (C.T @ K)
        const int c = static_cast<int>(consider->cols());
        MatX Cp = MatX::Zero(n, c);
        for (int i = 0; i < NX; ++i)
            for (int j = 0; j < c; ++j) Cp(i, j) = (*consider)(i, j);
        const MatX CtK = mm(Cp.transpose(), K);
        const MatX CCtK = mm(Cp, CtK);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < m; ++j) K(i, j) = K(i, j) - CCtK(i, j);
    }
    if (cb.consider)
        for (int i = NX; i < n; ++i)
            for (int j = 0; j < m; ++j) K(i, j) = 0.0;
    VecX dx(n);
    for (int i = 0; i < n; ++i) {
        double s = 0.0;
        for (int j = 0; j < m; ++j) s = s + K(i, j) * r(j);
        dx(i) = s;
    }
    if (!dx.allFinite()) return reject(name, dof, &nis, nullptr);
    const MatX KH = mm(K, Ha);                           // n x n
    MatX IKH(n, n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) IKH(i, j) = (i == j ? 1.0 : 0.0) - KH(i, j);
    const MatX A = mm(IKH, Pa);
    const MatX Bm = mm_bt(A, IKH);
    const MatX KV = mm(K, V);
    const MatX KVKt = mm_bt(KV, K);
    MatX Pj(n, n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) Pj(i, j) = Bm(i, j) + KVKt(i, j);
    MatX Pn(n, n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) Pn(i, j) = 0.5 * (Pj(i, j) + Pj(j, i));
    V15 dxx;
    for (int i = 0; i < NX; ++i) dxx(i) = dx(i);
    const V3 dth = dxx.segment<3>(ITH);
    inject(dxx);
    for (int i = 0; i < n3; ++i) cb.u(i) = cb.u(i) + dx(NX + i);
    MatX G = MatX::Identity(NX, NX);
    V3 hd;
    for (int i = 0; i < 3; ++i) hd(i) = 0.5 * dth(i);
    const M3 Sk = skew(hd);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) G(ITH + i, ITH + j) = (i == j ? 1.0 : 0.0) - Sk(i, j);
    const MatX P11 = Pn.block(0, 0, NX, NX);
    const MatX GP = mm(G, P11);
    const MatX GPG = mm_bt(GP, G);
    M15 P1;
    for (int i = 0; i < NX; ++i)
        for (int j = 0; j < NX; ++j) P1(i, j) = 0.5 * (GPG(i, j) + GPG(j, i));
    setP(P1);
    const MatX P12 = Pn.block(0, NX, NX, n3);
    cb.X = mm(G, P12);
    MatX B2(n3, n3);
    for (int i = 0; i < n3; ++i)
        for (int j = 0; j < n3; ++j) B2(i, j) = 0.5 * (Pn(NX + i, NX + j) + Pn(NX + j, NX + i));
    cb.B = B2;

    Rec rec;
    rec.name = name;
    rec.accepted = true;
    rec.has_nis = true;
    rec.nis = nis;
    rec.dof = static_cast<int>(dof);
    rec.inflated = inflate;
    rec.dp = norm3(dxx.segment<3>(IP));
    rec.dv = norm3(dxx.segment<3>(IV));
    rec.dth = norm3(dth);
    rec.has_innov = true;
    rec.innov = r;
    return record(std::move(rec));
}

// ESKF15._correct (Sola eqs. 274-276, Joseph form, injection, reset)
Rec& Core::correct(const MatX& H, const VecX& r, const MatX& V0, const std::string& name, long dof,
                   bool gate, double att_gain_scale, double bias_gain_scale, const MatX* Hu, const MatX* consider) {
    const int m = static_cast<int>(r.size());
    if (H.rows() != m || H.cols() != NX || V0.rows() != m || V0.cols() != m)
        throw std::invalid_argument("correct: shapes (H m x 15, r m, V m x m)");
    if (!(H.allFinite() && r.allFinite() && V0.allFinite())) return reject(name, dof, nullptr, nullptr);
    if (cb.on && cb.m()) return correct_aug(H, r, V0, name, dof, gate, att_gain_scale, bias_gain_scale, Hu, consider);
    if (consider && (consider->rows() != NX)) throw std::invalid_argument("correct: consider shape (15 x c)");

    const M15 P0 = Pm();
    const MatX PHt = mm_bt(P0, H);                       // P @ H.T      (15 x m)
    const MatX HPHt = mm(H, PHt);                        // H @ PHt      (m x m)
    auto make_S = [&](const MatX& V) {
        MatX S(m, m);
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < m; ++j) S(i, j) = HPHt(i, j) + V(i, j);
        MatX Ss(m, m);
        for (int i = 0; i < m; ++i)
            for (int j = 0; j < m; ++j) Ss(i, j) = 0.5 * (S(i, j) + S(j, i));
        return Ss;
    };
    MatX S = make_S(V0);
    double nis;
    {
        MatX x = r;
        if (!lapack_solve(S, x)) return reject(name, dof, nullptr, nullptr);
        double s = 0.0;
        for (int i = 0; i < m; ++i) s = s + r(i) * x(i, 0);
        nis = s;
    }
    if (!std::isfinite(nis)) return reject(name, dof, nullptr, nullptr);

    double inflate = 1.0;
    MatX V = V0;
    if (gate) {
        const double hard = cfg.chi2_999_get(dof), soft = cfg.chi2_95_get(dof);
        if (nis > hard) return reject(name, dof, &nis, &r);
        if (nis > soft) {
            inflate = nis / soft;
            for (int i = 0; i < m; ++i)
                for (int j = 0; j < m; ++j) V(i, j) = V0(i, j) * inflate;
            S = make_S(V);
        }
    }
    // K = solve(S.T, PHt.T).T ; S is exactly symmetric, so S.T is S
    MatX X = PHt.transpose();                            // m x 15, column j = PHt row j
    MatX St = S.transpose();
    if (!lapack_solve(St, X)) return reject(name, dof, &nis, nullptr);
    MatX K = X.transpose();                              // 15 x m
    if (att_gain_scale != 1.0 || bias_gain_scale != 1.0) {
        if (att_gain_scale != 1.0)
            for (int i = ITH; i < ITH + 3; ++i)
                for (int j = 0; j < m; ++j) K(i, j) = K(i, j) * att_gain_scale;
        if (bias_gain_scale != 1.0)
            for (int i = IAB; i < IAB + 3; ++i)
                for (int j = 0; j < m; ++j) K(i, j) = K(i, j) * bias_gain_scale;
    }
    if (consider) {                                      // K - C @ (C.T @ K): Schmidt, no gain along C
        const MatX CtK = mm(consider->transpose(), K);
        const MatX CCtK = mm(*consider, CtK);
        for (int i = 0; i < NX; ++i)
            for (int j = 0; j < m; ++j) K(i, j) = K(i, j) - CCtK(i, j);
    }
    V15 dx;
    for (int i = 0; i < NX; ++i) {
        double s = 0.0;
        for (int j = 0; j < m; ++j) s = s + K(i, j) * r(j);
        dx(i) = s;
    }
    if (!dx.allFinite()) return reject(name, dof, &nis, nullptr);

    const MatX KH = mm(K, H);                            // 15 x 15
    M15 IKH;
    for (int i = 0; i < NX; ++i)
        for (int j = 0; j < NX; ++j) IKH(i, j) = (i == j ? 1.0 : 0.0) - KH(i, j);
    M15 A, B;
    mm15_skip(IKH, P0, A);
    mm15_bt_skip(A, IKH, B);
    const MatX KV = mm(K, V);                            // 15 x m
    const MatX KVKt = mm_bt(KV, K);                      // 15 x 15
    M15 Pj;
    for (int i = 0; i < NX; ++i)
        for (int j = 0; j < NX; ++j) Pj(i, j) = B(i, j) + KVKt(i, j);
    const M15 P1 = sym15(Pj);
    setP(P1);

    const V3 dth = dx.segment<3>(ITH);
    inject(dx);
    M15 G = M15::Identity();
    V3 hd;
    for (int i = 0; i < 3; ++i) hd(i) = 0.5 * dth(i);
    const M3 Sk = skew(hd);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) G(ITH + i, ITH + j) = (i == j ? 1.0 : 0.0) - Sk(i, j);
    M15 GP, GPG;
    mm15_skip(G, P1, GP);
    mm15_bt_skip(GP, G, GPG);
    setP(sym15(GPG));

    Rec rec;
    rec.name = name;
    rec.accepted = true;
    rec.has_nis = true;
    rec.nis = nis;
    rec.dof = static_cast<int>(dof);
    rec.inflated = inflate;
    rec.dp = norm3(dx.segment<3>(IP));
    rec.dv = norm3(dx.segment<3>(IV));
    rec.dth = norm3(dth);
    rec.has_innov = true;
    rec.innov = r;
    return record(std::move(rec));
}

// ESKF15._inject
void Core::inject(const V15& dx) {
    const V3 p0 = get3(p), v0 = get3(v), ab0 = get3(ab), wb0 = get3(wb);
    V3 p1, v1, ab1, wb1;
    for (int i = 0; i < 3; ++i) {
        p1(i) = p0(i) + dx(IP + i);
        v1(i) = v0(i) + dx(IV + i);
        ab1(i) = ab0(i) + dx(IAB + i);
        wb1(i) = wb0(i) + dx(IWB + i);
    }
    set3(p, p1);
    set3(v, v1);
    setq(quat_normalize(quat_mul(getq(), quat_from_rotvec(dx.segment<3>(ITH)))));
    set3(ab, ab1);
    set3(wb, wb1);
}

// ESKF15.landmark_H
void Core::landmark_H(const V3& p_L, MatX& H, V3& h0) const {
    const M3 Rm = quat_to_rot(getq());
    const V3 p0 = get3(p);
    V3 d;
    for (int i = 0; i < 3; ++i) d(i) = p_L(i) - p0(i);
    h0 = mtv3(Rm, d);
    H = MatX::Zero(3, NX);
    const M3 S = skew(h0);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            H(i, IP + j) = -Rm(j, i);
            H(i, ITH + j) = S(i, j);
        }
}

// ESKF15._along_gate_V
MatX Core::along_gate_V(const MatX& H, const VecX& r, const MatX& V, const V3& pos_body,
                        double chi2, const MatX* Hu) const {
    const double n = norm3(pos_body);
    if (n < 1e-6) return V;
    V3 u;
    for (int i = 0; i < 3; ++i) u(i) = pos_body(i) / n;
    const M15 P0 = Pm();
    const MatX HP = mm(H, P0);
    const MatX HPHt = mm_bt(HP, H);
    MatX S(3, 3);
    if (Hu) {
        // H P H^T + H X Hu^T + Hu X^T H^T + Hu B Hu^T + V, each product left to right, the sums in that order
        const MatX A2 = mm_bt(mm(H, cb.X), *Hu);
        const MatX A3 = mm_bt(mm_bt(*Hu, cb.X), H);
        const MatX A4 = mm_bt(mm(*Hu, cb.B), *Hu);
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) S(i, j) = (((HPHt(i, j) + A2(i, j)) + A3(i, j)) + A4(i, j)) + V(i, j);
    } else {
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) S(i, j) = HPHt(i, j) + V(i, j);
    }
    V3 uS;
    for (int j = 0; j < 3; ++j) {
        double s = 0.0;
        for (int i = 0; i < 3; ++i) s = s + u(i) * S(i, j);
        uS(j) = s;
    }
    double S_a = 0.0;
    for (int j = 0; j < 3; ++j) S_a = S_a + uS(j) * u(j);
    if (S_a <= 1e-12) return V;
    double r_a = 0.0;
    for (int i = 0; i < 3; ++i) r_a = r_a + u(i) * r(i);
    const double nis_a = (r_a * r_a) / S_a;
    if (nis_a <= chi2) return V;
    const double target_Sa = (r_a * r_a) / chi2;
    const double dV = target_Sa - S_a;
    MatX out(3, 3);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) out(i, j) = V(i, j) + (u(i) * u(j)) * dV;
    return out;
}

// update_landmark_body's _do, for an evaluated pos_body
Rec& Core::landmark_do(const V3& pb, const V3& p_L, const MatX& V, double ags, bool honest,
                       double chi2) {
    MatX H;
    V3 h0;
    landmark_H(p_L, H, h0);
    VecX r(3);
    for (int i = 0; i < 3; ++i) r(i) = pb(i) - h0(i);
    const MatX Vc = honest ? along_gate_V(H, r, V, pb, chi2) : V;
    return correct(H, r, Vc, "landmark", 3, true, ags, 1.0);
}

// update_landmark_body's _do with bias slots (gsc-fbgate map states): r = pb - h0 - Hu u
Rec& Core::landmark_do_hu(const V3& pb, const V3& p_L, const MatX& V, const MatX& Hu, double ags, bool honest,
                          double chi2) {
    MatX H;
    V3 h0;
    landmark_H(p_L, H, h0);
    const int n3 = 3 * cb.m();
    if (Hu.rows() != 3 || Hu.cols() != n3) throw std::invalid_argument("landmark_do_hu: Hu shape (3 x 3 slots)");
    VecX r(3);
    for (int i = 0; i < 3; ++i) r(i) = pb(i) - h0(i);
    for (int i = 0; i < 3; ++i) {
        double s = 0.0;
        for (int j = 0; j < n3; ++j) s = s + Hu(i, j) * cb.u(j);
        r(i) = r(i) - s;
    }
    const MatX Vc = honest ? along_gate_V(H, r, V, pb, chi2, &Hu) : V;
    return correct(H, r, Vc, "landmark", 3, true, ags, 1.0, &Hu);
}

// ESKF15Base.landmark_partial (see the header)
LmPartial Core::landmark_partial(const V3& pos_body, const MatX& U, const MatX& R_sub, const V3& p_L_in,
                                 const std::vector<V3>* alias, PBiasMode mode, const std::vector<PBias>& bias) const {
    if (U.rows() != 3 || U.cols() < 1 || U.cols() > 3) throw std::invalid_argument("landmark_partial: U 3 x k, k 1..3");
    const int k = static_cast<int>(U.cols());
    if (R_sub.rows() != k || R_sub.cols() != k) throw std::invalid_argument("landmark_partial: R_sub k x k");
    const M3 Rm = quat_to_rot(getq());
    V3 p_L = p_L_in;
    if (alias) {                                          // A.mean(axis=0): the rows summed in order, / n
        if (alias->empty()) throw std::invalid_argument("landmark_partial: empty alias");
        V3 s = (*alias)[0];
        for (size_t i = 1; i < alias->size(); ++i)
            for (int j = 0; j < 3; ++j) s(j) = s(j) + (*alias)[i](j);
        const double n = static_cast<double>(alias->size());
        for (int j = 0; j < 3; ++j) p_L(j) = s(j) / n;
    }
    MatX H;
    V3 h0;
    landmark_H(p_L, H, h0);
    LmPartial out;
    const MatX Ut = U.transpose();
    out.Hk = mm(Ut, H);                                   // U.T @ H
    MatX pbm(3, 1), h0m(3, 1);
    for (int i = 0; i < 3; ++i) {
        pbm(i, 0) = pos_body(i);
        h0m(i, 0) = h0(i);
    }
    const MatX a = mm(Ut, pbm), b = mm(Ut, h0m);
    out.r.resize(k);
    for (int i = 0; i < k; ++i) out.r(i) = a(i, 0) - b(i, 0);
    MatX V = R_sub;
    if (alias) {
        const int na = static_cast<int>(alias->size());
        MatX AmT(3, na);                                  // (A - p_L).T
        for (int c = 0; c < na; ++c)
            for (int i = 0; i < 3; ++i) AmT(i, c) = (*alias)[c](i) - p_L(i);
        MatX RmT(3, 3);
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) RmT(i, j) = Rm(j, i);
        const MatX D = mm(mm(Ut, RmT), AmT);              // U.T @ Rm.T @ (A - p_L).T
        const MatX DDt = mm_bt(D, D);
        for (int i = 0; i < k; ++i)
            for (int j = 0; j < k; ++j) V(i, j) = V(i, j) + DDt(i, j) / static_cast<double>(na);
    }
    MatX Vs(k, k);
    for (int i = 0; i < k; ++i)
        for (int j = 0; j < k; ++j) Vs(i, j) = 0.5 * (V(i, j) + V(j, i));
    out.V = Vs;
    const M15 P0 = Pm();
    const MatX HkPHkt = mm_bt(mm(out.Hk, P0), out.Hk);
    MatX S(k, k);
    auto add_to = [&](MatX& acc, const MatX& t) {
        for (int i = 0; i < k; ++i)
            for (int j = 0; j < k; ++j) acc(i, j) = acc(i, j) + t(i, j);
    };
    const int n3 = 3 * cb.m();
    auto hu_terms = [&](const MatX& Hu) {                 // HkPHk^T + Hk X Hu^T + Hu X^T Hk^T + Hu B Hu^T, left to right
        MatX acc = HkPHkt;
        add_to(acc, mm_bt(mm(out.Hk, cb.X), Hu));
        add_to(acc, mm_bt(mm_bt(Hu, cb.X), out.Hk));
        add_to(acc, mm_bt(mm(Hu, cb.B), Hu));
        return acc;
    };
    auto minus_hu_u = [&](const MatX& Hu) {               // r - Hu @ cb.u
        for (int i = 0; i < k; ++i) {
            double s = 0.0;
            for (int j = 0; j < n3; ++j) s = s + Hu(i, j) * cb.u(j);
            out.r(i) = out.r(i) - s;
        }
    };
    if (mode == PB_LIST && cb.on) {
        MatX Hu = MatX::Zero(k, n3);
        MatX prior = MatX::Zero(k, k);
        for (const PBias& pb : bias) {
            const int i = cb_slot(pb.key);
            if (i < 0) {
                add_to(prior, mm_bt(pb.Hb, pb.Hb));
            } else {
                for (int rr = 0; rr < k; ++rr)
                    for (int c = 0; c < 3; ++c) Hu(rr, 3 * i + c) = pb.Hb(rr, c);
            }
        }
        minus_hu_u(Hu);
        S = hu_terms(Hu);
        add_to(S, Vs);
        add_to(S, prior);
        out.Hu = Hu;
        out.has_hu = true;
    } else if (mode == PB_TUPLE && cb.on) {
        const PBias& pb = bias.at(0);
        const int i = cb_slot(pb.key);
        if (i < 0) {
            S = HkPHkt;
            add_to(S, Vs);
            add_to(S, mm_bt(pb.Hb, pb.Hb));
            out.Hu = MatX::Zero(k, n3);
        } else {
            MatX Hu = MatX::Zero(k, n3);
            for (int rr = 0; rr < k; ++rr)
                for (int c = 0; c < 3; ++c) Hu(rr, 3 * i + c) = pb.Hb(rr, c);
            minus_hu_u(Hu);
            S = hu_terms(Hu);
            add_to(S, Vs);
            out.Hu = Hu;
        }
        out.has_hu = true;
    } else {
        S = HkPHkt;
        add_to(S, Vs);
    }
    MatX Ss(k, k);
    for (int i = 0; i < k; ++i)
        for (int j = 0; j < k; ++j) Ss(i, j) = 0.5 * (S(i, j) + S(j, i));
    out.S = Ss;
    return out;
}

// ESKF15Base.stack_consider_basis
MatX Core::stack_consider_basis(const V3& axis_world) const {
    const double nn = norm3(axis_world);
    const double d = nn > 1e-12 ? nn : 1e-12;             // max(norm, 1e-12)
    V3 a;
    for (int i = 0; i < 3; ++i) a(i) = axis_world(i) / d;
    MatX C = MatX::Zero(NX, 3);
    const V3 ab_ = mtv3(quat_to_rot(getq()), a);
    for (int i = 0; i < 3; ++i) {
        C(IP + i, 0) = a(i);
        C(IV + i, 1) = a(i);
        C(IAB + i, 2) = ab_(i);
    }
    return C;
}

// update_landmark_body_partial's _do
Rec& Core::landmark_partial_do(const V3& pos_body, const MatX& U, const MatX& R_sub, const V3& p_L,
                               const std::vector<V3>* alias, double ags, const V3* consider_axis, PBiasMode mode,
                               const std::vector<PBias>& bias) {
    const int k = static_cast<int>(U.cols());
    const std::string name = "landmark_partial";
    if (mode == PB_LIST) {
        for (const PBias& b : bias) cb_admit(b.key, b.konst);
    } else if (mode == PB_TUPLE) {
        cb_admit(bias.at(0).key, false);
    }
    const LmPartial lp = landmark_partial(pos_body, U, R_sub, p_L, alias, mode, bias);
    if (!(lp.Hk.allFinite() && lp.r.allFinite() && lp.V.allFinite())) return reject(name, k, nullptr, nullptr);
    double nis;
    {
        MatX x = lp.r;
        if (!lapack_solve(lp.S, x)) return reject(name, k, nullptr, nullptr);
        double s = 0.0;
        for (int i = 0; i < k; ++i) s = s + lp.r(i) * x(i, 0);
        nis = s;
    }
    static const double CHI2_99[4] = {0.0, 6.635, 9.210, 11.345};
    if (!std::isfinite(nis)) return reject(name, k, nullptr, &lp.r);
    if (nis > CHI2_99[k]) return reject(name, k, &nis, &lp.r);
    MatX Cb;
    if (consider_axis) Cb = stack_consider_basis(*consider_axis);
    return correct(lp.Hk, lp.r, lp.V, name, k, false, ags, 1.0, lp.has_hu ? &lp.Hu : nullptr,
                   consider_axis ? &Cb : nullptr);
}

// ColoredBias.slot
int Core::cb_slot(int64_t key) const {
    for (int i = 0; i < cb.m(); ++i)
        if (cb.keys[i] == key) return i;
    return -1;
}

// ColoredBias.drop: the slot's rows and columns marginalised out
void Core::cb_drop(int i) {
    const int m = cb.m(), n3 = 3 * m;
    std::vector<int> keep;
    for (int k = 0; k < n3; ++k)
        if (k < 3 * i || k >= 3 * i + 3) keep.push_back(k);
    const int nk = static_cast<int>(keep.size());
    VecX u(nk);
    MatX X(NX, nk), B(nk, nk);
    for (int a = 0; a < nk; ++a) {
        u(a) = cb.u(keep[a]);
        for (int r = 0; r < NX; ++r) X(r, a) = cb.X(r, keep[a]);
        for (int b = 0; b < nk; ++b) B(a, b) = cb.B(keep[a], keep[b]);
    }
    cb.keys.erase(cb.keys.begin() + i);
    cb.has_last.erase(cb.has_last.begin() + i);
    cb.last.erase(cb.last.begin() + i);
    cb.konst.erase(cb.konst.begin() + i);
    cb.u = u;
    cb.X = X;
    cb.B = B;
}

// ColoredBias.prune(self.t_us): an OU slot silent for drop_tau taus goes; a constant slot never
void Core::cb_prune() {
    if (!t_us.has()) return;
    const double now = t_us.as_double();
    for (int i = cb.m() - 1; i >= 0; --i)
        if (!cb.konst[i] && cb.has_last[i] && (now - cb.last[i]) * 1e-6 > cb.drop_tau * cb.tau) cb_drop(i);
}

// ColoredBias.add(key, self.t_us, const): each kind its own LRU pool of max_slots; the new slot at its prior (u 0, B I)
void Core::cb_add(int64_t key, bool konst) {
    int n_same = 0, lru = -1;
    double lru_v = 0.0;
    for (int i = 0; i < cb.m(); ++i) {
        if ((cb.konst[i] != 0) != konst) continue;
        ++n_same;
        const double v = cb.has_last[i] ? cb.last[i] : -1.0;
        if (lru < 0 || v < lru_v) {          // min(): the first of the smallest
            lru = i;
            lru_v = v;
        }
    }
    if (n_same >= cb.max_slots) cb_drop(lru);
    const int m = cb.m(), n3 = 3 * m;
    cb.keys.push_back(key);
    cb.has_last.push_back(t_us.has() ? 1 : 0);
    cb.last.push_back(t_us.has() ? t_us.as_double() : 0.0);
    cb.konst.push_back(konst ? 1 : 0);
    VecX u = VecX::Zero(n3 + 3);
    for (int k = 0; k < n3; ++k) u(k) = cb.u(k);
    MatX X = MatX::Zero(NX, n3 + 3);
    for (int r = 0; r < NX; ++r)
        for (int k = 0; k < n3; ++k) X(r, k) = cb.X(r, k);
    MatX B = MatX::Zero(n3 + 3, n3 + 3);
    for (int a = 0; a < n3; ++a)
        for (int b = 0; b < n3; ++b) B(a, b) = cb.B(a, b);
    for (int k = 0; k < 3; ++k) B(n3 + k, n3 + k) = 1.0;
    cb.u = u;
    cb.X = X;
    cb.B = B;
}

// ESKF15Base._cb_admit
void Core::cb_admit(int64_t key, bool konst) {
    if (!cb.on) throw std::runtime_error("cb_admit: enable_colored_bias first");
    cb_prune();
    const int i = cb_slot(key);
    if (i < 0) {
        cb_add(key, konst);
    } else {
        cb.has_last[i] = t_us.has() ? 1 : 0;
        cb.last[i] = t_us.has() ? t_us.as_double() : 0.0;
    }
}

// update_normal_body's _do (n_b, n_L already unit)
Rec& Core::normal_do(const V3& n_b, const V3& n_L, double sigma) {
    const M3 Rm = quat_to_rot(getq());
    const V3 h0 = mtv3(Rm, n_L);
    double d = 0.0;
    for (int i = 0; i < 3; ++i) d = d + n_b(i) * h0(i);
    if (std::fabs(d) < 0.5) return reject("normal", 3, nullptr, nullptr);
    V3 y = n_b;
    if (!(d > 0.0)) y = -n_b;
    MatX H = MatX::Zero(3, NX);
    const M3 S = skew(h0);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) H(i, ITH + j) = S(i, j);
    VecX r(3);
    for (int i = 0; i < 3; ++i) r(i) = y(i) - h0(i);
    return correct(H, r, eye_times(3, lpow(sigma, 2.0)), "normal", 3, true, 1.0, 1.0);
}

// ESKF15.joint_landmark_nis (3-vectors and square V blocks; the Python side checks)
std::pair<double, long> Core::joint_landmark_nis(const std::vector<V3>& pbs, const std::vector<V3>& pLs,
                                                 const std::vector<MatX>& Vs) const {
    const size_t N = pbs.size();
    if (N == 0) return {0.0, 0};
    const int m = static_cast<int>(3 * N);
    MatX Hb(m, NX);
    VecX rb(m);
    for (size_t k = 0; k < N; ++k) {
        MatX H;
        V3 h0;
        landmark_H(pLs[k], H, h0);
        Hb.block(3 * k, 0, 3, NX) = H;
        for (int i = 0; i < 3; ++i) rb(3 * k + i) = pbs[k](i) - h0(i);
    }
    MatX Vb = MatX::Zero(m, m);
    int off = 0;
    for (const MatX& V : Vs) {
        const int kk = static_cast<int>(V.rows());
        if (V.cols() != kk || off + kk > m) throw std::invalid_argument("joint_landmark_nis: V blocks");
        Vb.block(off, off, kk, kk) = V;
        off += kk;
    }
    const MatX HP = mm(Hb, Pm());
    const MatX HPHt = mm_bt(HP, Hb);
    MatX S(m, m);
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < m; ++j) S(i, j) = HPHt(i, j) + Vb(i, j);
    MatX Ss(m, m);
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < m; ++j) Ss(i, j) = 0.5 * (S(i, j) + S(j, i));
    MatX x = rb;
    if (!lapack_solve(Ss, x)) return {std::numeric_limits<double>::infinity(), m};
    double nis = 0.0;
    for (int i = 0; i < m; ++i) nis = nis + rb(i) * x(i, 0);
    return {nis, m};
}

// ESKF15.inject_collision_burst (the launch-relief path; the Python method is the reference's)
void Core::inject_collision_burst(double sig_v, double sig_theta, double sig_wb) {
    M15 Pw = Pm();
    auto add = [&](int i0, double s) {
        const double x = lpow(s, 2.0);
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) Pw(i0 + i, i0 + j) = Pw(i0 + i, i0 + j) + (i == j ? 1.0 : 0.0) * x;
    };
    if (sig_v != 0.0 && sig_v > 0.0) add(IV, sig_v);
    if (sig_theta != 0.0 && sig_theta > 0.0) add(ITH, sig_theta);
    if (sig_wb != 0.0 && sig_wb > 0.0) add(IWB, sig_wb);
    setP(sym15(Pw));
}

}  // namespace eskf
