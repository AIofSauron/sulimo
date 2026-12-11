// eskf15_orch.cpp -- stage 2a of the C++ port (docs/architecture/cpp-port-and-ros2.md): the
// orchestration the flown native class kept as the Python reference's own methods, ported
// line for line from flight_client/eskf15.py (ESKF15Base) and aigp/rotations.py. Bound by
// eskf15_native.make_full_class (ESKF15_NATIVE_FULL, start_sequence --native-est on).
//
// Numerics as eskf15_core.hpp's contract says; three things specific to this file:
//   * math.hypot is CPython 3.10's own algorithm (vector_norm: scaled, compensated), which
//     differs from libm's hypot in the last bit; py_hypot is its port;
//   * math.radians(x) is x * (pi / 180.0), CPython's degToRad;
//   * np.mean(w, axis=0) of an (N, 3) array sums the rows in order from the first, then
//     divides by N (numpy reduces a non-contiguous axis without pairwise blocking).
// flight_client/test_eskf15_full.py holds each of them to the flown code.
#include <cmath>
#include <limits>

#include "eskf15_core.hpp"

namespace eskf {

namespace {
constexpr double NaN = std::numeric_limits<double>::quiet_NaN();
constexpr double DEG_TO_RAD = 3.141592653589793 / 180.0;   // CPython mathmodule.c degToRad

bool int_lt(int64_t a, const TUs& b) {         // Python `a < b` for an int a
    if (b.k == TUs::INT) return a < b.i;
    return static_cast<double>(a) < b.f;
}
}  // namespace

// CPython 3.10 Modules/mathmodule.c: vector_norm, as math_hypot calls it for two arguments.
double py_hypot(double x0, double x1) {
    double vec[2] = {std::fabs(x0), std::fabs(x1)};
    double max = 0.0;
    bool found_nan = false;
    for (double x : vec) {
        found_nan |= std::isnan(x);
        if (x > max) max = x;
    }
    const double T27 = 134217729.0;           // ldexp(1.0, 27) + 1.0
    double x, scale, oldcsum, csum = 1.0, frac1 = 0.0, frac2 = 0.0, frac3 = 0.0;
    double t, hi, lo, h;
    int max_e;
    if (std::isinf(max)) return max;
    if (found_nan) return NaN;
    if (max == 0.0) return max;
    std::frexp(max, &max_e);
    if (max_e >= -1023) {
        scale = std::ldexp(1.0, -max_e);
        for (int i = 0; i < 2; ++i) {
            x = vec[i];
            x *= scale;
            t = x * T27;
            hi = t - (t - x);
            lo = x - hi;
            x = hi * hi;
            oldcsum = csum;
            csum += x;
            frac1 += (oldcsum - csum) + x;
            x = 2.0 * hi * lo;
            oldcsum = csum;
            csum += x;
            frac2 += (oldcsum - csum) + x;
            frac3 += lo * lo;
        }
        h = std::sqrt(csum - 1.0 + (frac1 + frac2 + frac3));

        x = h;
        t = x * T27;
        hi = t - (t - x);
        lo = x - hi;

        x = -hi * hi;
        oldcsum = csum;
        csum += x;
        frac1 += (oldcsum - csum) + x;

        x = -2.0 * hi * lo;
        oldcsum = csum;
        csum += x;
        frac2 += (oldcsum - csum) + x;

        x = -lo * lo;
        oldcsum = csum;
        csum += x;
        frac3 += (oldcsum - csum) + x;

        x = csum - 1.0 + (frac1 + frac2 + frac3);
        return (h + x / (2.0 * h)) / scale;
    }
    // max_e < -1023: ldexp(1.0, -max_e) would overflow; divide by max instead
    for (int i = 0; i < 2; ++i) {
        x = vec[i];
        x /= max;
        x = x * x;
        oldcsum = csum;
        csum += x;
        frac1 += (oldcsum - csum) + x;
    }
    return max * std::sqrt(csum - 1.0 + frac1);
}

V3 quat_to_euler(const V4& q) {
    const double qw = q(0), qx = q(1), qy = q(2), qz = q(3);
    const double roll = std::atan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy));
    double sinp = 2.0 * (qw * qy - qz * qx);
    sinp = sinp < -1.0 ? -1.0 : (sinp > 1.0 ? 1.0 : sinp);    // np.clip (a NaN stays NaN)
    const double pitch = std::asin(sinp);
    const double yaw = std::atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz));
    return V3(roll, pitch, yaw);
}

V4 euler_to_quat(double roll, double pitch, double yaw) {
    const double cr = lcos(roll / 2), sr = lsin(roll / 2);
    const double cp = lcos(pitch / 2), sp = lsin(pitch / 2);
    const double cy = lcos(yaw / 2), sy = lsin(yaw / 2);
    return V4(cr * cp * cy + sr * sp * sy,
              sr * cp * cy - cr * sp * sy,
              cr * sp * cy + sr * cp * sy,
              cr * cp * sy - sr * sp * cy);
}

// ------------------------------------------------------------------ the rewind ----
// ESKF15Base._stale
bool Core::is_stale(const TUs& cap_us) const {
    if (!cap_us.has()) return false;
    const int64_t cap = cap_us.to_int();
    if (t_reset_us.has() && int_lt(cap, t_reset_us)) return true;
    return buf.size() >= 2 && cap < buf.front().t_us;
}

// ESKF15Base.rewind_scope, up to its yield
int Core::scope_begin(const TUs& cap_us) {
    if (scope.open || !ocfg.capts_batch) return 0;
    if (is_stale(cap_us)) {
        scope = Scope();
        scope.open = scope.drop = true;
        scope.cap = cap_us.to_int();
        scope.rewound_ms = NaN;
        return 2;
    }
    if (!cap_us.has() || buf.size() < 2) return 0;           // _rewind_begin -> None
    std::vector<Snap> tail;
    double ms = 0.0;
    if (!rewind_begin(cap_us.to_int(), tail, ms)) return 0;
    scope = Scope();
    scope.open = true;
    scope.cap = cap_us.to_int();
    scope.rewound_ms = ms;
    scope.tail = std::move(tail);
    return 1;
}

// ESKF15Base.rewind_scope's finally
void Core::scope_end() {
    if (!scope.open) return;
    const bool drop = scope.drop;
    std::vector<Snap> tail = std::move(scope.tail);
    scope = Scope();
    if (!drop) rewind_end(tail);
}

// ESKF15Base.apply_at, before fn()
int Core::apply_begin(const TUs& cap_us) {
    if (scope.open && scope.drop && cap_us.has() && cap_us.to_int() == scope.cap) {
        ++n_stale;
        return 0;
    }
    if (scope.open) return 1;
    if (is_stale(cap_us)) {
        ++n_stale;
        return 2;
    }
    if (!cap_us.has() || buf.size() < 2) return 3;
    Pending pd;
    if (!rewind_begin(cap_us.to_int(), pd.tail, pd.ms)) return 3;
    pending_.push_back(std::move(pd));
    return 4;
}

double Core::apply_scope_ms(const TUs& cap_us) {
    ++scope.n;
    return (cap_us.has() && cap_us.to_int() == scope.cap) ? scope.rewound_ms : NaN;
}

double Core::apply_end() {
    if (pending_.empty()) return NaN;
    Pending pd = std::move(pending_.back());
    pending_.pop_back();
    rewind_end(pd.tail);
    return pd.ms;
}

Rec Core::stale_rec() {
    Rec r;                                                     // not recorded, as the reference
    r.name = "stale";
    r.dof = 0;
    r.rewound_ms = NaN;
    return r;
}

// ESKF15Base.mark_reset
void Core::mark_reset() {
    buf.clear();
    t_reset_us = t_us;
}

// ESKF15Base.reanchor
void Core::reanchor(const V3* p0, const V3* v0, const V4* q0, const double* sigma_p, const double* sigma_v,
                    const double* sigma_yaw) {
    if (q0) setq(quat_normalize(*q0));
    if (p0) set3(p, *p0);
    if (v0) set3(v, *v0);
    M15 Pw = Pm();
    auto block = [&Pw](int i0, int n, double s2) {
        for (int i = i0; i < i0 + n; ++i)
            for (int j = 0; j < 15; ++j) Pw(i, j) = 0.0;
        for (int i = 0; i < 15; ++i)
            for (int j = i0; j < i0 + n; ++j) Pw(i, j) = 0.0;
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) Pw(i0 + i, i0 + j) = (i == j ? 1.0 : 0.0) * s2;   // np.eye(n) * s2
    };
    if (sigma_p) block(IP, 3, lpow(*sigma_p, 2.0));
    if (sigma_v) block(IV, 3, lpow(*sigma_v, 2.0));
    if (sigma_yaw) block(ITH + 2, 1, lpow(*sigma_yaw, 2.0));
    M15 Pn;
    for (int i = 0; i < 15; ++i)
        for (int j = 0; j < 15; ++j) Pn(i, j) = 0.5 * (Pw(i, j) + Pw(j, i));
    setP(Pn);
    // ColoredBias (gsc-corrfus): a fresh prior is uncorrelated with the bias states too
    if (sigma_p)
        for (int i = 0; i < 3; ++i) cb_zero_row(IP + i);
    if (sigma_v)
        for (int i = 0; i < 3; ++i) cb_zero_row(IV + i);
    if (sigma_yaw) cb_zero_row(ITH + 2);
    mark_reset();
}

// ------------------------------------------------------------------ the updates ---
// ESKF15Base.yaw_H
bool Core::yaw_H(V3& j) const {
    const V3 e = quat_to_euler(getq());
    const double cp = lcos(e(1));
    if (std::fabs(cp) < 1e-6) return false;
    j = V3(0.0, lsin(e(0)) / cp, lcos(e(0)) / cp);
    return true;
}

// ESKF15Base.update_yaw
Rec Core::update_yaw(double psi_meas, double sigma, const TUs& cap) {
    return apply_at(cap, [&]() -> Rec {
        V3 j;
        if (!yaw_H(j)) {
            Rec r;
            r.name = "yaw";
            r.dof = 1;
            return record(std::move(r));
        }
        MatX H = MatX::Zero(1, NX);
        for (int k = 0; k < 3; ++k) H(0, ITH + k) = j(k);
        const double psi = quat_to_euler(getq())(2);
        VecX r(1);
        r(0) = std::atan2(lsin(psi_meas - psi), lcos(psi_meas - psi));      // wrapped
        MatX V(1, 1);
        V(0, 0) = lpow(sigma, 2.0);
        return correct(H, r, V, "yaw", 1, true, 1.0, 1.0);
    });
}

// ESKF15Base.update_level_fc; false: skipped (the reference returns None)
bool Core::update_level_fc(double roll, double pitch, const double* sigma, const TUs& cap, Rec& out) {
    if (at_rest || (armed && !ocfg.level_fc_in_flight)) return false;
    if (cap.has()) {
        const int64_t c = cap.to_int();
        if (last_lvl_us.has() && static_cast<double>(c - last_lvl_us.to_int()) * 1e-6 < ocfg.level_fc_min_dt)
            return false;
        last_lvl_us = TUs::of_int(c);
    }
    const double sig = sigma ? *sigma : lsin(ocfg.level_fc_sigma_deg * DEG_TO_RAD);
    const double cr = lcos(roll), sr = lsin(roll), cp = lcos(pitch), sp = lsin(pitch);
    const V3 y(-sp, sr * cp, cr * cp);
    out = apply_at(cap, [&]() -> Rec {
        Rec r = apply_level_fc(y, sig);
        if (r.accepted) {
            Pad pd;
            pd.kind = 3;
            pd.a = y;
            pd.s = sig;
            mark_pad(pd);                                          // a later fix's rewind replays it
        }
        return r;
    });
    return true;
}

// ESKF15Base.update_at_rest
bool Core::update_at_rest(const V3& a_in, const V3& w_m, const double* throttle) {
    if (armed) return false;
    if (throttle && *throttle >= 0.05) return false;
    if (!at_rest) return false;
    const V3 s = get3(accel_scale);
    const V3 a_m(a_in(0) * s(0), a_in(1) * s(1), a_in(2) * s(2));
    apply_rest(a_m, w_m);
    Pad pd;
    pd.kind = 1;
    pd.a = a_m;
    pd.w = w_m;
    mark_pad(pd);
    return true;
}

// ESKF15Base.update_zupt
bool Core::update_zupt(const double* sigma) {
    if (armed) return false;
    const double s = sigma ? *sigma : cfg.sigma_zupt;
    apply_zupt(s);
    Pad pd;
    pd.kind = 2;
    pd.s = s;
    mark_pad(pd);
    return true;
}

// ESKF15Base.set_armed
void Core::set_armed(bool on) {
    const bool was = armed;
    armed = on;
    if (on && !was) {
        has_arm_p = true;
        arm_p = get3(p);
        arm_us = t_us;
        launch_relief_done = 0;
    }
    if (on && !was && sigma_ab0_z_scale != 1.0) {
        abz_inflate_us = t_us;
        inflate_abz();
    }
}

// ESKF15Base.seed_from_rest
void Core::seed_from_rest(const V3& a_in, const MatX* w_samples, const double* yaw) {
    const V3 s = get3(accel_scale);
    const V3 a_m(a_in(0) * s(0), a_in(1) * s(1), a_in(2) * s(2));
    const double n = norm3(a_m);
    if (ocfg.g_from_seed && std::fabs(n - 9.81) < ocfg.g_seed_tol) {
        set3(g_ned, V3(0.0, 0.0, n));
        has_g_seed = true;
        g_seed = n;
    } else {
        set3(g_ned, ocfg.g_ned0);
        has_g_seed = false;
    }
    if (n > 1e-6) {
        const V3 u(a_m(0) / n, a_m(1) / n, a_m(2) / n);
        const double roll = std::atan2(-u(1), -u(2));
        const double pitch = std::atan2(u(0), py_hypot(u(1), u(2)));
        setq(euler_to_quat(roll, pitch, yaw ? *yaw : spawn_yaw));
    } else if (yaw) {
        setq(euler_to_quat(0.0, 0.0, *yaw));
    }
    if (w_samples && w_samples->rows() > 0) {
        const MatX& W = *w_samples;
        V3 m = W.row(0).transpose();                                // np.mean(W, axis=0)
        for (Eigen::Index i = 1; i < W.rows(); ++i)
            for (int k = 0; k < 3; ++k) m(k) = m(k) + W(i, k);
        const double N = static_cast<double>(W.rows());
        set3(wb, V3(m(0) / N, m(1) / N, m(2) / N));
    }
    set3(ab, V3::Zero());
    mark_reset();
}

// ESKF15Base.at_rest_residual
double Core::at_rest_residual(const V3& a_in) const {
    const V3 s = get3(accel_scale);
    const V3 a_m(a_in(0) * s(0), a_in(1) * s(1), a_in(2) * s(2));
    const V3 b = get3(ab), g = get3(g_ned);
    const V3 x = mv3(quat_to_rot(getq()), V3(a_m(0) - b(0), a_m(1) - b(1), a_m(2) - b(2)));
    return norm3(V3(x(0) + g(0), x(1) + g(1), x(2) + g(2)));
}

// NativeESKF15.update_landmark_body with an array pos_body
Rec Core::update_landmark_body(const V3& pb, const V3& p_L, const MatX& V, const TUs& cap, const double* ags) {
    const double a = ags ? *ags : ocfg.lm_att_couple;
    return apply_at(cap, [&]() -> Rec { return landmark_do(pb, p_L, V, a, ocfg.r5_honest, ocfg.r5_chi2); });
}

// update_landmark_body(bias=...) (gsc-fbgate map states): the slots admitted at the capture epoch, inside the rewind
Rec Core::update_landmark_body_bias(const V3& pb, const V3& p_L, const MatX& V, const TUs& cap, const double* ags,
                                    const std::vector<int64_t>& keys, const std::vector<uint8_t>& konst,
                                    const std::vector<MatX>& Hbs) {
    if (!cb.on) throw std::runtime_error("update_landmark_body(bias=...): enable_colored_bias first");
    if (keys.size() != konst.size() || keys.size() != Hbs.size()) throw std::invalid_argument("bias: keys / const / Hb");
    const double a = ags ? *ags : ocfg.lm_att_couple;
    return apply_at(cap, [&]() -> Rec {
        for (size_t k = 0; k < keys.size(); ++k) cb_admit(keys[k], konst[k] != 0);
        MatX Hu = MatX::Zero(3, 3 * cb.m());
        for (size_t k = 0; k < keys.size(); ++k) {
            const int i = cb_slot(keys[k]);
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c) Hu(r, 3 * i + c) = Hbs[k](r, c);
        }
        return landmark_do_hu(pb, p_L, V, Hu, a, ocfg.r5_honest, ocfg.r5_chi2);
    });
}

// eskf15.ESKF15Base.update_landmark_body_partial: the bias slots admitted at the capture epoch, inside the rewind
Rec Core::update_landmark_body_partial(const V3& pos_body, const MatX& U, const MatX& R_sub, const V3& p_L,
                                       const std::vector<V3>* alias, const TUs& cap, const double* ags,
                                       const V3* consider_axis, PBiasMode mode, const std::vector<PBias>& bias) {
    if (mode != PB_NONE && !cb.on) throw std::runtime_error("update_landmark_body_partial(bias=...): enable_colored_bias first");
    const double a = ags ? *ags : ocfg.lm_att_couple;
    return apply_at(cap, [&]() -> Rec {
        return landmark_partial_do(pos_body, U, R_sub, p_L, alias, a, consider_axis, mode, bias);
    });
}

// NativeESKF15.update_normal_body
Rec Core::update_normal_body(const V3& n_b_in, const V3& n_L_in, double sigma, const TUs& cap) {
    const double nb = norm3(n_b_in), nl = norm3(n_L_in);
    if (nb < 1e-9 || nl < 1e-9) {
        Rec r;
        r.name = "normal";
        r.dof = 3;
        return record(std::move(r));
    }
    const V3 n_b(n_b_in(0) / nb, n_b_in(1) / nb, n_b_in(2) / nb);
    const V3 n_L(n_L_in(0) / nl, n_L_in(1) / nl, n_L_in(2) / nl);
    return apply_at(cap, [&]() -> Rec { return normal_do(n_b, n_L, sigma); });
}

}  // namespace eskf
