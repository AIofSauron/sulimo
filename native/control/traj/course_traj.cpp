#include "control/traj/course_traj.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace traj {

using V3 = Eigen::Vector3d;

FlatState Trajectory::at(double t) const {
    FlatState f;
    f.p = {x.eval(t, 0), y.eval(t, 0), z.eval(t, 0)};
    f.v = {x.eval(t, 1), y.eval(t, 1), z.eval(t, 1)};
    f.a = {x.eval(t, 2), y.eval(t, 2), z.eval(t, 2)};
    f.j = {x.eval(t, 3), y.eval(t, 3), z.eval(t, 3)};
    f.s = {x.eval(t, 4), y.eval(t, 4), z.eval(t, 4)};
    f.psi = psi.eval(t, 0);
    f.psi_d = psi.eval(t, 1);
    f.psi_dd = psi.eval(t, 2);
    return f;
}

Trajectory fit(const std::vector<Keyframe>& kf, const std::vector<double>& T) {
    std::vector<double> wx, wy, wz, wp;
    std::vector<bool> psi_fixed;
    for (const Keyframe& k : kf) {
        wx.push_back(k.p.x());
        wy.push_back(k.p.y());
        wz.push_back(k.p.z());
        wp.push_back(k.psi);
        psi_fixed.push_back(k.psi_fixed);
    }
    return {solve(wx, T, 4), solve(wy, T, 4), solve(wz, T, 4), solve(wp, T, 2, {}, {}, psi_fixed)};
}

double snap_cost(const Trajectory& tr) { return cost(tr.x) + cost(tr.y) + cost(tr.z); }

std::vector<double> optimise_ratios(const std::vector<Keyframe>& kf, std::vector<double> T, int iters) {
    // gradient descent on u = log T at a fixed total, with backtracking (Mellinger & Kumar sec. V-C;
    // log keeps every duration positive)
    const size_t M = T.size();
    double total = 0.0;
    for (double t : T) total += t;
    auto times = [&](const std::vector<double>& u) {
        std::vector<double> t(M);
        double sum = 0.0;
        for (size_t i = 0; i < M; ++i) sum += t[i] = std::exp(u[i]);
        for (double& ti : t) ti *= total / sum;
        return t;
    };
    auto J = [&](const std::vector<double>& u) { return std::log(snap_cost(fit(kf, times(u)))); };
    std::vector<double> u(M);
    for (size_t i = 0; i < M; ++i) u[i] = std::log(T[i]);
    double Ju = J(u), step = 0.5;
    for (int it = 0; it < iters && step > 1e-6; ++it) {
        std::vector<double> grad(M);
        double gn = 0.0;
        for (size_t i = 0; i < M; ++i) {
            std::vector<double> up = u;
            up[i] += 1e-5;
            grad[i] = (J(up) - Ju) / 1e-5;
            gn += grad[i] * grad[i];
        }
        gn = std::sqrt(gn);
        if (gn < 1e-9) break;
        for (;;) {
            std::vector<double> un(M);
            for (size_t i = 0; i < M; ++i) un[i] = u[i] - step * grad[i] / gn;
            const double Jn = J(un);
            if (Jn < Ju) {
                u = un;
                Ju = Jn;
                step *= 1.5;
                break;
            }
            step *= 0.5;
            if (step < 1e-6) break;
        }
    }
    return times(u);
}

namespace {

Eigen::Matrix3d upright_frame_at(const FlatState& f, const V3& D, double drag_kq) {
    return flat_ref(f, D, 9.80665, drag_kq).R;
}

Eigen::Quaterniond align_vec(const V3& a, const V3& b) {
    const double d = std::clamp(a.dot(b), -1.0, 1.0);
    if (d < -0.999999) {
        V3 ax = a.cross(V3::UnitX());
        if (ax.squaredNorm() < 1e-6) ax = a.cross(V3::UnitY());
        return Eigen::Quaterniond(Eigen::AngleAxisd(M_PI, ax.normalized()));
    }
    return Eigen::Quaterniond::FromTwoVectors(a, b);
}

V3 so3_log(const Eigen::Matrix3d& R) {
    const double tr = std::clamp(0.5 * (R.trace() - 1.0), -1.0, 1.0);
    const double theta = std::acos(tr);
    const V3 v(R(2, 1) - R(1, 2), R(0, 2) - R(2, 0), R(1, 0) - R(0, 1));
    if (theta < 1e-7) return 0.5 * v;
    const double s = std::sin(theta);
    if (std::fabs(s) < 1e-7) {
        Eigen::AngleAxisd aa(R);
        return aa.angle() * aa.axis();
    }
    return (0.5 * theta / s) * v;
}

}  // namespace

std::vector<FlatState> build_full_attitude(std::vector<FlatState> rows, const V3& D, double drag_kq, double dt, double c_min,
                                           double yaw_blend_rate) {
    const double G = 9.80665;
    const size_t N = rows.size();
    if (N == 0) return rows;
    std::vector<Eigen::Matrix3d> Rs;
    Rs.reserve(N);

    Eigen::Matrix3d R_cur = upright_frame_at(rows[0], D, drag_kq);
    for (size_t k = 0; k < N; ++k) {
        FlatState& f = rows[k];
        const V3 fq = (drag_kq != 0.0) ? V3(drag_kq * f.v.norm() * f.v) : V3::Zero();
        Eigen::Matrix3d R_next = R_cur;
        double c = G;
        for (int it = 0; it < 3; ++it) {
            const V3 F = G * V3::UnitZ() - f.a - R_next * D.asDiagonal() * R_next.transpose() * f.v - fq;
            c = F.norm();
            const V3 b3_prev = R_cur.col(2).normalized();
            const V3 b3 = (c > 1e-6) ? V3(F / c) : b3_prev;
            R_next = align_vec(b3_prev, b3).toRotationMatrix() * R_cur;
            const V3 c2 = R_next.col(2).normalized();
            const V3 c0 = (R_next.col(0) - c2 * c2.dot(R_next.col(0))).normalized();
            R_next.col(0) = c0;
            R_next.col(1) = c2.cross(c0);
            R_next.col(2) = c2;
        }
        const V3 b3 = R_next.col(2);
        // Keep yaw_se3's vision heading active on steep upright corners (up to ~85 deg, b3.z > 0.08),
        // then smoothly release to pure S^2 parallel transport before 90-180 deg inverted Split-S.
        if (b3.z() > 0.08 && yaw_blend_rate > 0.0) {
            const double w = std::clamp((b3.z() - 0.08) / 0.14, 0.0, 1.0);
            const double smooth_w = w * w * (3.0 - 2.0 * w);
            const V3 yC(-std::sin(f.psi), std::cos(f.psi), 0.0);
            const V3 xB_des_raw = yC.cross(b3);
            if (xB_des_raw.norm() > 0.15) {
                const V3 xB_des = xB_des_raw.normalized();
                const double cos_d = std::clamp(R_next.col(0).dot(xB_des), -1.0, 1.0);
                const double sin_d = b3.dot(R_next.col(0).cross(xB_des));
                const double dpsi = std::atan2(sin_d, cos_d);
                const double max_step = yaw_blend_rate * smooth_w * dt;
                const double step = std::clamp(dpsi, -max_step, max_step);
                R_next = R_next * Eigen::AngleAxisd(step, V3::UnitZ()).toRotationMatrix();
            }
        }
        R_cur = R_next;
        Rs.push_back(R_cur);
        f.has_att = true;
        f.q = Eigen::Quaterniond(R_cur).normalized();
        if (k > 0 && rows[k - 1].q.coeffs().dot(f.q.coeffs()) < 0.0) f.q.coeffs() = -f.q.coeffs();
        f.c_ref = std::max(c, c_min);
    }
    for (size_t k = 0; k < N; ++k) {
        if (N < 2) {
            rows[k].w_ref = V3::Zero();
        } else if (k == 0) {
            rows[k].w_ref = so3_log(Rs[0].transpose() * Rs[1]) / dt;
        } else if (k == N - 1) {
            rows[k].w_ref = so3_log(Rs[N - 2].transpose() * Rs[N - 1]) / dt;
        } else {
            rows[k].w_ref = so3_log(Rs[k - 1].transpose() * Rs[k + 1]) / (2.0 * dt);
        }
    }
    return rows;
}

std::vector<FlatState> sample_full_attitude(const Trajectory& tr, const V3& D, double drag_kq, double dt, double c_min,
                                            double yaw_blend_rate) {
    const int N = static_cast<int>(std::floor(tr.duration() / dt + 1e-9)) + 1;
    std::vector<FlatState> rows;
    rows.reserve(N);
    for (int k = 0; k < N; ++k) rows.push_back(tr.at(std::min(k * dt, tr.duration())));
    return build_full_attitude(std::move(rows), D, drag_kq, dt, c_min, yaw_blend_rate);
}

Peaks peaks(const Trajectory& tr, const V3& D, double dt, double drag_kq, bool allow_inverted) {
    Peaks pk;
    if (allow_inverted) {
        const auto rows = sample_full_attitude(tr, D, drag_kq, dt, 0.0);
        for (const FlatState& f : rows) {
            const Eigen::Matrix3d R = f.q.toRotationMatrix();
            pk.tilt = std::max(pk.tilt, std::acos(std::clamp(R(2, 2), -1.0, 1.0)));
            pk.c_min = std::min(pk.c_min, f.c_ref);
            pk.c_max = std::max(pk.c_max, f.c_ref);
            pk.rate = std::max(pk.rate, f.w_ref.cwiseAbs().maxCoeff());
            pk.v = std::max(pk.v, f.v.norm());
        }
        return pk;
    }
    for (double t = 0.0; t <= tr.duration() + 1e-12; t += dt) {
        const FlatState f = tr.at(t);
        const FlatRef r = flat_ref(f, D, 9.80665, drag_kq);
        pk.tilt = std::max(pk.tilt, std::acos(std::clamp(r.R(2, 2), -1.0, 1.0)));
        pk.c_min = std::min(pk.c_min, r.c);
        pk.c_max = std::max(pk.c_max, r.c);
        pk.rate = std::max(pk.rate, r.w.cwiseAbs().maxCoeff());
        pk.v = std::max(pk.v, f.v.norm());
    }
    return pk;
}

bool within(const Peaks& pk, const Limits& lim) {
    const double k = 1.0 - lim.margin;
    const bool tilt_ok = lim.allow_inverted || (pk.tilt <= k * lim.tilt_max);
    return tilt_ok && pk.c_max <= k * lim.c_max && pk.c_min >= (1.0 + lim.margin) * lim.c_min &&
           pk.rate <= k * lim.rate_max && pk.v <= k * lim.v_max;
}

Trajectory scale_to_limits(const std::vector<Keyframe>& kf, const std::vector<double>& T, const Limits& lim,
                           double* alpha_out) {
    auto scaled = [&](double a) {
        std::vector<double> Ta(T);
        for (double& t : Ta) t *= a;
        return Ta;
    };
    auto ok = [&](double a) { return within(peaks(fit(kf, scaled(a)), lim.D, 0.01 * a, lim.drag_kq, lim.allow_inverted), lim); };
    double hi = 1.0;
    while (!ok(hi)) {
        hi *= 2.0;
        if (hi > 100.0) throw std::runtime_error("scale_to_limits: nothing inside the limits up to 100x the times");
    }
    while (hi > 1e-3 && ok(hi / 2.0)) hi /= 2.0;
    double lo = hi / 2.0;         // lo: outside the limits, hi: inside (the peaks grow monotonically with speed)
    while (hi / lo > 1.001) {
        const double mid = std::sqrt(lo * hi);
        (ok(mid) ? hi : lo) = mid;
    }
    if (alpha_out) *alpha_out = hi;
    return fit(kf, scaled(hi));
}

namespace {

double segment_utilization(const Trajectory& tr, double t0, double t1, const Limits& lim) {
    const double G = 9.80665;
    const double k = 1.0 - lim.margin;
    const double dt = std::max(0.004, (t1 - t0) / 16.0);
    const double tan_lim = std::tan(std::min(k * lim.tilt_max, 1.50));
    const double cmax_lim = k * lim.c_max;
    const double cmin_lim = (1.0 + lim.margin) * lim.c_min;
    const double c2_lim = std::max(1.0, cmax_lim * cmax_lim - G * G);
    double u = 0.0;
    if (lim.allow_inverted) {
        Eigen::Matrix3d R_prev = Eigen::Matrix3d::Identity();
        bool first = true;
        for (double t = t0; t <= t1 + 1e-9; t += dt) {
            const FlatState f = tr.at(std::min(t, tr.duration()));
            if (first) {
                R_prev = Eigen::AngleAxisd(f.psi, V3::UnitZ()).toRotationMatrix();
                first = false;
            }
            const FlatRef r = flat_ref_continuous(f, lim.D, R_prev, G, lim.drag_kq, 0.0);
            R_prev = r.R;
            const double rate = r.w.cwiseAbs().maxCoeff();
            const double v = f.v.norm();
            const double u_v = v / (k * lim.v_max);
            const double u_cmax = (r.c > G) ? std::pow((r.c * r.c - G * G) / c2_lim, 0.25) : 0.0;
            const double u_cmin = (r.c < cmin_lim) ? std::sqrt((G - r.c) / std::max(0.5, G - cmin_lim)) : 0.0;
            const double u_w = std::cbrt(std::max(0.0, rate / (k * lim.rate_max)));
            u = std::max({u, u_v, u_cmax, u_cmin, u_w});
        }
        return u;
    }
    for (double t = t0; t <= t1 + 1e-9; t += dt) {
        const FlatState f = tr.at(std::min(t, tr.duration()));
        const FlatRef r = flat_ref(f, lim.D, G, lim.drag_kq);
        const double tilt = std::acos(std::clamp(r.R(2, 2), -1.0, 1.0));
        const double rate = r.w.cwiseAbs().maxCoeff();
        const double v = f.v.norm();
        // Physics-guided scaling exponents: v ~ 1/T, tan(tilt) ~ 1/T^2, sqrt(c^2 - g^2) ~ 1/T^2, rate ~ 1/T^3
        const double u_v = v / (k * lim.v_max);
        const double u_t = std::sqrt(std::max(0.0, std::tan(std::min(tilt, 1.50)) / tan_lim));
        const double u_cmax = (r.c > G) ? std::pow((r.c * r.c - G * G) / c2_lim, 0.25) : 0.0;
        const double u_cmin = (r.c < cmin_lim) ? std::sqrt((G - r.c) / std::max(0.5, G - cmin_lim)) : 0.0;
        const double u_w = std::cbrt(std::max(0.0, rate / (k * lim.rate_max)));
        u = std::max({u, u_v, u_t, u_cmax, u_cmin, u_w});
    }
    return u;
}

}  // namespace

std::vector<double> optimise_per_segment(const std::vector<Keyframe>& kf, std::vector<double> T, const Limits& lim,
                                         int outer_iters) {
    const size_t M = T.size();
    const double k_lim = 1.0 - lim.margin;
    // Physical lower bound per segment: cannot fly chord d_i faster than k_lim * v_max
    std::vector<double> T_min(M, 0.08);
    for (size_t i = 0; i < M; ++i) {
        const double d = (kf[i + 1].p - kf[i].p).norm();
        T_min[i] = std::max(0.08, d / std::max(1.0, k_lim * lim.v_max));
    }
    auto clamp_condition = [&](std::vector<double>& tv) {
        double hi = 0.0;
        for (size_t i = 0; i < M; ++i) {
            tv[i] = std::max(tv[i], T_min[i]);
            hi = std::max(hi, tv[i]);
        }
        // Keep T_max / T_min <= 12 so minsnap's O((T_max/T_min)^7) Hessian stays well-conditioned in FP64
        const double lo_cond = hi / 12.0;
        for (size_t i = 0; i < M; ++i) tv[i] = std::max(tv[i], lo_cond);
    };

    // Seed from snap-optimal ratios so per-segment optimisation starts from a clean, non-bowing spline
    // that is already at least as good as global scaling.
    const int seed_iters = (M <= 45) ? 20 : 6;
    T = optimise_ratios(kf, T, seed_iters);
    clamp_condition(T);

    double alpha = 1.0;
    scale_to_limits(kf, T, lim, &alpha);
    for (double& ti : T) ti *= alpha;

    auto total_time = [](const std::vector<double>& v) {
        double s = 0.0;
        for (double x : v) s += x;
        return s;
    };
    std::vector<double> best_T = T;
    double best_dur = total_time(T);

    const int polish_start = std::max(1, outer_iters - std::min(15, outer_iters / 4));
    for (int it = 0; it < outer_iters; ++it) {
        const Trajectory tr = fit(kf, T);
        std::vector<double> u(M, 1.0);
        double t_acc = 0.0;
        bool ok_num = true;
        for (size_t i = 0; i < M; ++i) {
            u[i] = segment_utilization(tr, t_acc, t_acc + T[i], lim);
            if (!std::isfinite(u[i])) ok_num = false;
            t_acc += T[i];
        }
        if (!ok_num) break;
        const bool polish = (it >= polish_start);
        const double step_up = polish ? 0.30 : 0.35;
        const double step_dn = polish ? 0.00 : ((it < polish_start / 2) ? 0.16 : 0.08);
        std::vector<double> Tnew(M);
        for (size_t i = 0; i < M; ++i) {
            double u_nb = u[i];
            if (i > 0) u_nb = std::max(u_nb, 0.25 * u[i - 1] + 0.75 * u[i]);
            if (i + 1 < M) u_nb = std::max(u_nb, 0.25 * u[i + 1] + 0.75 * u[i]);
            const double sc = std::clamp(u_nb, 0.75, 1.30);
            const double p = (sc >= 1.0) ? step_up : step_dn;
            Tnew[i] = T[i] * std::pow(sc, p);
        }
        clamp_condition(Tnew);
        T = std::move(Tnew);
        // Snapshot the best globally-feasible scaled vector without resetting T's per-segment pressure
        if ((it + 1) % 5 == 0 || it + 1 == outer_iters) {
            double a_cur = 1.0;
            scale_to_limits(kf, T, lim, &a_cur);
            const double dur = a_cur * total_time(T);
            if (dur < best_dur) {
                best_dur = dur;
                best_T = T;
                for (double& ti : best_T) ti *= a_cur;
            }
        }
    }
    return best_T;
}

Clearance clearance(const Trajectory& tr, const std::vector<Gate>& gates, const GateFrame& gf, double radius,
                    double floor_min_m, double dt) {
    // the members as boxes in the gate's frame (x through, y left of travel, z up), as
    // native/sim/quad_plant.cpp's contact_gates draws them
    const double wm = (gf.outer - gf.inner) / 2.0, off = gf.inner / 2.0 + wm / 2.0;
    struct Member {
        const char* name;
        V3 c, half;
    };
    const Member members[4] = {{"top bar", {0, 0, off}, {gf.depth / 2, gf.outer / 2, wm / 2}},
                               {"bottom bar", {0, 0, -off}, {gf.depth / 2, gf.outer / 2, wm / 2}},
                               {"left post", {0, off, 0}, {gf.depth / 2, wm / 2, gf.inner / 2}},
                               {"right post", {0, -off, 0}, {gf.depth / 2, wm / 2, gf.inner / 2}}};
    const V3 up(0, 0, -1);
    Clearance cl;
    for (double t = 0.0; t <= tr.duration() + 1e-12; t += dt) {
        const V3 p = tr.at(t).p;
        for (const Gate& g : gates) {
            const V3 rel = p - g.centre;
            if (rel.norm() > gf.outer + radius) continue;
            const V3 ax = g.axis.normalized(), left = up.cross(ax);
            const V3 loc(rel.dot(ax), rel.dot(left), rel.dot(up));
            for (const Member& m : members) {
                const double d = ((loc - m.c).cwiseAbs() - m.half).cwiseMax(0.0).norm() - radius;
                if (d < cl.margin_m) cl = {d, t, "gate " + g.label + " " + m.name};
            }
        }
        // the floor (NED z = 0), outside the first and last half second (takeoff and stop are the hover's)
        if (t > 0.5 && t < tr.duration() - 0.5 && -p.z() - floor_min_m < cl.margin_m) cl = {-p.z() - floor_min_m, t, "floor"};
    }
    return cl;
}

}  // namespace traj
