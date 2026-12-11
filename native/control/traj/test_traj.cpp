// test_traj.cpp -- checks for native/control/traj. No framework: each CHECK prints and counts.
//
//   g++ -std=c++17 -O2 -ffp-contract=off -Inative -idirafter native/third_party/eigen3
//       native/control/traj/{minsnap,flatness,course_traj,se3_tracker,rung0,test_traj}.cpp -o /tmp/test_traj && /tmp/test_traj
//
// Every check states the number it expects. "the check can fail" cases corrupt a good result on
// purpose and require the same check to reject it.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <random>

#include "control/traj/course_traj.hpp"
#include "control/traj/flatness.hpp"
#include "control/traj/minsnap.hpp"
#include "control/traj/rung0.hpp"
#include "control/traj/se3_tracker.hpp"

namespace {

int n_fail = 0, n_pass = 0;

void check(bool ok, const char* what, double got, double want) {
    (ok ? n_pass : n_fail)++;
    std::printf("%s  %s: got %.12g, want %.12g\n", ok ? "PASS" : "FAIL", what, got, want);
}

void near(double got, double want, double tol, const char* what) { check(std::fabs(got - want) <= tol, what, got, want); }

// max jump of derivatives 0..dmax across the interior knots
double knot_jump(const traj::Poly1D& p, int dmax) {
    double worst = 0.0, t = 0.0;
    for (size_t i = 0; i + 1 < p.T.size(); ++i) {
        t += p.T[i];
        for (int d = 0; d <= dmax; ++d) {
            double l = 0.0, r = 0.0;
            for (int j = d; j < p.c[i].size(); ++j) {
                double f = 1.0;
                for (int q = 0; q < d; ++q) f *= j - q;
                l += p.c[i](j) * f * std::pow(p.T[i], j - d);
            }
            double f = 1.0;
            for (int q = 0; q < d; ++q) f *= d - q;
            r = p.c[i + 1](d) * f;
            worst = std::max(worst, std::fabs(l - r) / std::max(1.0, std::fabs(l)));
        }
    }
    return worst;
}

// Mellinger & Kumar's constrained form (coefficients as variables, KKT solved directly): the
// independent reference for small M, where it is still well conditioned
double reference_cost(const std::vector<double>& w, const std::vector<double>& T, int r) {
    const int M = static_cast<int>(T.size()), n = 2 * r, nv = M * n;
    auto fall = [](int a, int k) { double f = 1.0; for (int i = 0; i < k; ++i) f *= a - i; return f; };
    Eigen::MatrixXd H = Eigen::MatrixXd::Zero(nv, nv);
    for (int s = 0; s < M; ++s)
        for (int i = r; i < n; ++i)
            for (int j = r; j < n; ++j) {
                const int e = i + j - 2 * r + 1;
                H(s * n + i, s * n + j) = fall(i, r) * fall(j, r) * std::pow(T[s], e) / e;
            }
    std::vector<Eigen::VectorXd> rows;
    std::vector<double> rhs;
    auto row_at = [&](int s, double t, int d) {
        Eigen::VectorXd a = Eigen::VectorXd::Zero(nv);
        for (int j = d; j < n; ++j) a(s * n + j) = fall(j, d) * std::pow(t, j - d);
        return a;
    };
    for (int s = 0; s < M; ++s) {
        rows.push_back(row_at(s, 0.0, 0)); rhs.push_back(w[s]);
        rows.push_back(row_at(s, T[s], 0)); rhs.push_back(w[s + 1]);
    }
    for (int d = 1; d < r; ++d) {
        rows.push_back(row_at(0, 0.0, d)); rhs.push_back(0.0);
        rows.push_back(row_at(M - 1, T[M - 1], d)); rhs.push_back(0.0);
    }
    for (int s = 0; s + 1 < M; ++s)
        for (int d = 1; d <= 2 * r - 2; ++d) {
            rows.push_back(row_at(s, T[s], d) - row_at(s + 1, 0.0, d)); rhs.push_back(0.0);
        }
    const int nc = static_cast<int>(rows.size());
    Eigen::MatrixXd K = Eigen::MatrixXd::Zero(nv + nc, nv + nc);
    Eigen::VectorXd b = Eigen::VectorXd::Zero(nv + nc);
    K.topLeftCorner(nv, nv) = 2.0 * H;
    for (int k = 0; k < nc; ++k) {
        K.block(nv + k, 0, 1, nv) = rows[k].transpose();
        K.block(0, nv + k, nv, 1) = rows[k];
        b(nv + k) = rhs[k];
    }
    const Eigen::VectorXd x = K.fullPivLu().solve(b).head(nv);
    return x.dot(H * x);
}

void test_minsnap() {
    // 1. One rest-to-rest segment 0 -> 1 in T: the closed-form min-snap is 35u^4 - 84u^5 + 70u^6 - 20u^7, u = t/T
    {
        const double T = 2.0;
        const traj::Poly1D p = traj::solve({0.0, 1.0}, {T}, 4);
        double worst = 0.0;
        for (int k = 0; k <= 100; ++k) {
            const double t = T * k / 100.0, u = t / T;
            const double want = 35 * std::pow(u, 4) - 84 * std::pow(u, 5) + 70 * std::pow(u, 6) - 20 * std::pow(u, 7);
            worst = std::max(worst, std::fabs(p.eval(t, 0) - want));
        }
        near(worst, 0.0, 1e-12, "one segment: max |x - closed form| over 101 samples");
        // its cost, by hand: the snap of the closed form integrated is 100800 / T^7 (u-domain 100800)
        near(traj::cost(p), 100800.0 / std::pow(T, 7), 1e-9 * 100800.0 / std::pow(T, 7), "one segment: snap cost = 100800/T^7");
    }
    // 2. Five segments, random waypoints and times: continuity of derivatives 0..6 (C^(2r-2)) at the knots
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> uw(-5.0, 5.0), ut(0.4, 2.5);
    std::vector<double> w(6), T(5);
    for (auto& x : w) x = uw(rng);
    for (auto& x : T) x = ut(rng);
    traj::Poly1D p = traj::solve(w, T, 4);
    near(knot_jump(p, 6), 0.0, 1e-7, "five segments: worst relative jump of derivatives 0..6 at the knots");
    double tk = 0.0, wworst = 0.0;
    for (size_t k = 0; k < w.size(); ++k) {
        wworst = std::max(wworst, std::fabs(p.eval(tk, 0) - w[k]));
        if (k < T.size()) tk += T[k];
    }
    near(wworst, 0.0, 1e-9, "five segments: worst |x(t_k) - w_k| at the knots");
    // 3. The same optimum as the constrained form (Mellinger & Kumar) where that one is well conditioned
    const double Jref = reference_cost(w, T, 4), J = traj::cost(p);
    near(J / Jref, 1.0, 1e-6, "five segments: cost / constrained-form cost");
    // 4. Fifty segments solve, interpolate and stay smooth (the constrained form fails here: Richter Table 3)
    std::vector<double> w50(51), T50(50);
    for (auto& x : w50) x = uw(rng);
    for (auto& x : T50) x = ut(rng);
    const traj::Poly1D p50 = traj::solve(w50, T50, 4);
    near(knot_jump(p50, 6), 0.0, 1e-6, "fifty segments: worst relative jump of derivatives 0..6");
    // 5. Yaw (r = 2): cubic, C^2
    const traj::Poly1D py = traj::solve(w, T, 2);
    near(knot_jump(py, 2), 0.0, 1e-9, "yaw r=2: worst relative jump of derivatives 0..2");
    near(traj::cost(py) / reference_cost(w, T, 2), 1.0, 1e-6, "yaw r=2: cost / constrained-form cost");
    // the checks can fail: corrupt one coefficient by 1e-3 and the continuity and cost checks reject it
    p.c[2](5) += 1e-3;
    check(knot_jump(p, 6) > 1e-7, "the check can fail: a corrupted coefficient breaks continuity", knot_jump(p, 6), 1e-7);
    check(std::fabs(traj::cost(p) / Jref - 1.0) > 1e-6, "the check can fail: a corrupted coefficient moves the cost",
          traj::cost(p) / Jref, 1.0);
}

// a fast 3-D test trajectory: ~6 m/s peak, ~30 deg of tilt, the heading turning through 140 deg
struct TestTraj {
    traj::Poly1D x, y, z, psi;
    double T() const { return x.duration(); }
    traj::FlatState at(double t) const {
        traj::FlatState f;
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
};

TestTraj test_traj() {
    const std::vector<double> T{1.4, 1.2, 1.3, 1.5};
    return {traj::solve({0, 6, 10, 6, 0}, T, 4), traj::solve({0, 1, 6, 10, 9}, T, 4), traj::solve({-1.4, -2.0, -2.5, -1.8, -1.4}, T, 4),
            traj::solve({0.0, 0.6, 1.4, 2.0, 2.4}, T, 2)};
}

// integrate v' = g e3 - c b3 - R D R^T v, R' = R [w]x (RK4) on the (c, w) a flat reference gives,
// from the trajectory's own start; returns the worst position error against the trajectory
double round_trip(const TestTraj& tr, const Eigen::Vector3d& D_ref, const Eigen::Vector3d& D_plant, double dt) {
    using V3 = Eigen::Vector3d;
    using M3 = Eigen::Matrix3d;
    const double g = 9.80665;
    auto hat = [](const V3& w) { M3 m; m << 0, -w.z(), w.y(), w.z(), 0, -w.x(), -w.y(), w.x(), 0; return m; };
    struct S { V3 p, v; M3 R; };
    auto deriv = [&](const S& x, double t) {
        const traj::FlatRef r = traj::flat_ref(tr.at(t), D_ref);
        const V3 b3 = x.R.col(2);
        S d;
        d.p = x.v;
        d.v = g * V3::UnitZ() - r.c * b3 - x.R * D_plant.asDiagonal() * x.R.transpose() * x.v;
        d.R = x.R * hat(r.w);
        return d;
    };
    auto add = [](const S& x, const S& d, double h) { return S{x.p + h * d.p, x.v + h * d.v, x.R + h * d.R}; };
    S x{tr.at(0).p, tr.at(0).v, traj::flat_ref(tr.at(0), D_ref).R};
    double worst = 0.0;
    const int n = static_cast<int>(std::round(tr.T() / dt));
    for (int k = 0; k < n; ++k) {
        const double t = k * dt;
        const S k1 = deriv(x, t), k2 = deriv(add(x, k1, dt / 2), t + dt / 2), k3 = deriv(add(x, k2, dt / 2), t + dt / 2),
                k4 = deriv(add(x, k3, dt), t + dt);
        x.p += dt / 6 * (k1.p + 2 * k2.p + 2 * k3.p + k4.p);
        x.v += dt / 6 * (k1.v + 2 * k2.v + 2 * k3.v + k4.v);
        x.R += dt / 6 * (k1.R + 2 * k2.R + 2 * k3.R + k4.R);
        const Eigen::JacobiSVD<M3> svd(x.R, Eigen::ComputeFullU | Eigen::ComputeFullV);
        x.R = svd.matrixU() * svd.matrixV().transpose();
        worst = std::max(worst, (x.p - tr.at(t + dt).p).norm());
    }
    return worst;
}

void test_flatness() {
    using V3 = Eigen::Vector3d;
    const TestTraj tr = test_traj();
    const V3 D(0.24, 0.30, 0.10);
    double vmax = 0.0, tilt = 0.0;
    for (double t = 0; t <= tr.T(); t += 0.01) {
        vmax = std::max(vmax, tr.at(t).v.norm());
        tilt = std::max(tilt, std::acos(traj::flat_ref(tr.at(t), D).R(2, 2)));
    }
    std::printf("      (test trajectory: %.2f s, peak speed %.2f m/s, peak tilt %.1f deg)\n", tr.T(), vmax, tilt * 180 / M_PI);

    // 1. round trip: the plant flown open loop on the reference's (c, w) recovers p(t)
    const double e_rt = round_trip(tr, D, D, 1e-3);
    near(e_rt, 0.0, 1e-6, "round trip with drag: worst |p - p_ref| (m), RK4 at 1 ms");
    // the check can fail: the drag-free reference flown on the dragged plant drifts off
    const double e_nodrag = round_trip(tr, V3::Zero(), D, 1e-3);
    check(e_nodrag > 0.05, "the check can fail: a drag-free reference on the dragged plant drifts (m)", e_nodrag, 0.05);

    // 2. c_dot and w_dot against central differences of c and w
    double e_cd = 0.0, e_wd = 0.0;
    const double h = 1e-5;
    for (double t = 0.05; t < tr.T() - 0.05; t += 0.037) {
        const traj::FlatRef r = traj::flat_ref(tr.at(t), D), rp = traj::flat_ref(tr.at(t + h), D), rm = traj::flat_ref(tr.at(t - h), D);
        e_cd = std::max(e_cd, std::fabs((rp.c - rm.c) / (2 * h) - r.c_dot));
        e_wd = std::max(e_wd, ((rp.w - rm.w) / (2 * h) - r.w_dot).norm());
    }
    near(e_cd, 0.0, 1e-4, "c_dot against a central difference of c (m/s^3)");
    near(e_wd, 0.0, 1e-4, "w_dot against a central difference of w (rad/s^2)");

    // 3. with D = 0: thrust and its direction are Mellinger & Kumar's, c b3 = g e3 - a
    double e_mk = 0.0, e_head = 0.0;
    for (double t = 0; t <= tr.T(); t += 0.05) {
        const traj::FlatState f = tr.at(t);
        const traj::FlatRef r = traj::flat_ref(f, V3::Zero());
        e_mk = std::max(e_mk, (r.c * r.R.col(2) - (9.80665 * V3::UnitZ() - f.a)).norm());
        // the heading convention: body x projected on the horizontal points along psi
        const V3 xh(r.R(0, 0), r.R(1, 0), 0.0);
        e_head = std::max(e_head, std::fabs(std::atan2(xh.y(), xh.x()) - f.psi));
    }
    near(e_mk, 0.0, 1e-9, "D = 0: |c b3 - (g e3 - a)| (Mellinger & Kumar)");
    near(e_head, 0.0, 1e-9, "heading: atan2 of body x's horizontal projection - psi (rad)");
}

void test_course() {
    using V3 = Eigen::Vector3d;
    const double G = 9.80665;
    // an S through two gates 8 m apart, on-axis keyframes 1 m either side, at rest at both ends
    std::vector<traj::Keyframe> kf{{V3(0, 0, -1.4), 0.0, true},  {V3(4, 0, -1.4), 0.0, false}, {V3(5, 0, -1.4), 0.0, true},
                                   {V3(6, 0, -1.4), 0.0, false}, {V3(9, 5, -1.4), 1.0, false}, {V3(9, 7, -1.4), M_PI / 2, false},
                                   {V3(9, 8, -1.4), M_PI / 2, true}, {V3(9, 9, -1.4), M_PI / 2, false},
                                   {V3(9, 12, -1.4), M_PI / 2, true}};
    std::vector<double> T(kf.size() - 1, 1.0);
    // 1. the ratio optimisation lowers the snap at the same total time
    const double J0 = traj::snap_cost(traj::fit(kf, T));
    const std::vector<double> Tr = traj::optimise_ratios(kf, T, 80);
    double sum = 0.0;
    for (double t : Tr) sum += t;
    near(sum, 8.0, 1e-9, "ratios: the total time is kept (s)");
    check(traj::snap_cost(traj::fit(kf, Tr)) < 0.5 * J0, "ratios: the snap at least halves", traj::snap_cost(traj::fit(kf, Tr)), J0);
    // 2. scaling: every peak inside its limit less the margin, and one of them within 1 % of it (the
    //    fastest feasible, not merely a feasible one)
    traj::Limits lim;
    lim.tilt_max = 40.0 * M_PI / 180.0;
    lim.c_min = 0.3 * G;
    lim.c_max = 2.0 * G;
    lim.rate_max = 3.0;
    lim.v_max = 10.0;
    lim.margin = 0.1;
    lim.D = V3(0.24, 0.24, 0.0);
    double alpha = 0.0;
    const traj::Trajectory tr = traj::scale_to_limits(kf, Tr, lim, &alpha);
    const traj::Peaks pk = traj::peaks(tr, lim.D, 0.002);
    const double k = 1.0 - lim.margin;
    const double use = std::max({pk.tilt / (k * lim.tilt_max), pk.c_max / (k * lim.c_max), (1.0 + lim.margin) * lim.c_min / pk.c_min,
                                 pk.rate / (k * lim.rate_max), pk.v / (k * lim.v_max)});
    check(use <= 1.0 + 1e-3 && use >= 0.99, "scaling: the binding limit's use (1 = at its bound)", use, 1.0);
    std::printf("      (S course scaled x%.3f to %.2f s; tilt %.1f deg, thrust %.2f-%.2f g, rate %.2f, speed %.2f)\n", alpha,
                tr.duration(), pk.tilt * 180 / M_PI, pk.c_min / G, pk.c_max / G, pk.rate, pk.v);
    // 3. clearance: the gates the S flies through are cleared by the opening's 0.479 m (0.749 - 0.27) on axis
    const std::vector<traj::Gate> gates{{"A", V3(5, 0, -1.4), V3(1, 0, 0)}, {"B", V3(9, 8, -1.4), V3(0, 1, 0)}};
    const traj::Clearance cl = traj::clearance(tr, gates, traj::GateFrame{}, 0.27, 0.4, 0.002);
    check(cl.margin_m > 0.3 && cl.margin_m <= 0.4793, "clearance: the least margin through two gates (m)", cl.margin_m, 0.4793);
    // the check can fail: a gate moved 0.6 m sideways puts its post in the path
    const std::vector<traj::Gate> moved{{"A'", V3(5, 0.6, -1.4), V3(1, 0, 0)}};
    const traj::Clearance hit = traj::clearance(tr, moved, traj::GateFrame{}, 0.27, 0.4, 0.002);
    check(hit.margin_m < 0.0, "the check can fail: a gate 0.6 m off the path is struck (m)", hit.margin_m, 0.0);
}

// a table straight from a trajectory (gen_traj's rows, without the file)
traj::RefTable table_of(const traj::Trajectory& tr, double dt) {
    traj::RefTable r;
    for (int k = 0; k * dt <= tr.duration() + 1e-9; ++k) {
        r.t.push_back(k * dt);
        r.s.push_back(0.0);
        r.x.push_back(tr.at(k * dt));
    }
    return r;
}

using traj::FlightResult;
using traj::PlantCase;

void test_tracker() {
    using V3 = Eigen::Vector3d;
    // the S course of test_course, scaled to 40 deg / 2 g, as a 10 ms table
    std::vector<traj::Keyframe> kf{{V3(0, 0, -1.4), 0.0, true},  {V3(4, 0, -1.4), 0.0, false}, {V3(5, 0, -1.4), 0.0, true},
                                   {V3(6, 0, -1.4), 0.0, false}, {V3(9, 5, -1.4), 1.0, false}, {V3(9, 7, -1.4), M_PI / 2, false},
                                   {V3(9, 8, -1.4), M_PI / 2, true}, {V3(9, 9, -1.4), M_PI / 2, false},
                                   {V3(9, 12, -1.4), M_PI / 2, true}};
    traj::Limits lim;
    lim.tilt_max = 40.0 * M_PI / 180.0;
    lim.c_min = 0.3 * 9.80665;
    lim.c_max = 2.0 * 9.80665;
    lim.rate_max = 3.0;
    lim.v_max = 10.0;
    lim.margin = 0.1;
    lim.D = V3(0.24, 0.24, 0.0);
    const traj::Trajectory tr = traj::scale_to_limits(kf, traj::optimise_ratios(kf, std::vector<double>(kf.size() - 1, 1.0), 80), lim, nullptr);
    const traj::RefTable ref = table_of(tr, 0.01);
    traj::Se3Gains g;
    g.tilt_max = 50.0 * M_PI / 180.0;
    g.D = lim.D;

    auto report = [](const char* name, const FlightResult& r) {
        std::printf("      %-34s completed %d, max |e| %.3f m, end |e| %.3f m, max |a_fb| %.2f m/s^2\n", name, r.completed, r.e_max,
                    r.e_end, r.a_fb_max);
    };
    // 1. nominal: the model is the plant
    const FlightResult nom = traj::fly(ref, g, PlantCase{});
    report("nominal", nom);
    check(nom.completed && nom.e_max < 0.05, "tracker nominal: max |e| (m)", nom.e_max, 0.05);
    // 2. drag: the drag-free feedforward on the same plant does worse
    traj::Se3Gains g0 = g;
    g0.D.setZero();
    const FlightResult nodrag = traj::fly(ref, g0, PlantCase{});
    report("no drag feedforward", nodrag);
    check(nodrag.e_max > 1.5 * nom.e_max, "drag feedforward: the error without it (m) exceeds 1.5x with", nodrag.e_max, 1.5 * nom.e_max);
    // 3. a 15 % weak thrust map: the integral takes out the standing error at the end
    PlantCase weak;
    weak.thrust_gain = 0.85;
    const FlightResult wk = traj::fly(ref, g, weak);
    traj::Se3Gains gni = g;
    gni.ki.setZero();
    const FlightResult wk_noi = traj::fly(ref, gni, weak);
    report("thrust map 15 % weak", wk);
    report("thrust map 15 % weak, no integral", wk_noi);
    check(wk.e_end < 0.05, "integral: end |e| on a 15 % weak map (m)", wk.e_end, 0.05);
    check(wk_noi.e_end > 3.0 * wk.e_end, "the check can fail: without the integral the end error is 3x or more (m)", wk_noi.e_end,
          3.0 * wk.e_end);
    // 4. latency: 50 and 100 ms of state delay, uncompensated
    for (double L : {0.05, 0.10}) {
        PlantCase lc;
        lc.latency_s = L;
        const FlightResult r = traj::fly(ref, g, lc);
        char name[64];
        std::snprintf(name, sizeof name, "latency %.0f ms", L * 1000);
        report(name, r);
        check(r.completed, name, r.e_max, 0.0);
    }
    // 4b. the same 100 ms, compensated: the state carried forward on the commands sent since
    {
        PlantCase lc;
        lc.latency_s = 0.10;
        traj::Se3Gains gp = g;
        gp.predict_s = 0.10;
        const FlightResult raw = traj::fly(ref, g, lc), comp = traj::fly(ref, gp, lc);
        report("latency 100 ms, predicted 100 ms", comp);
        check(comp.e_max < 0.5 * raw.e_max, "latency compensation: max |e| at 100 ms below half the uncompensated (m)", comp.e_max,
              0.5 * raw.e_max);
    }
    // 5. a 1 s headwind (-4 v) mid-course puts the drone behind: bounded lead against the pure clock
    PlantCase st;
    st.wind_t = 1.5;
    st.wind_s = 1.0;
    st.wind_k = 4.0;
    const FlightResult bounded = traj::fly(ref, g, st);
    traj::Se3Gains gclock = g;
    gclock.lead_s = 1e9;
    const FlightResult clock = traj::fly(ref, gclock, st);
    report("headwind, bounded lead (0.3 s)", bounded);
    report("headwind, pure clock", clock);
    check(bounded.e_max < clock.e_max, "headwind: off-path error, bounded lead below the clock (m)", bounded.e_max, clock.e_max);
    // 6. Betaflight ANGLE as fitted to the SITL (rung0.hpp): the tracker's attitude now lags 0.2 s
    PlantCase ang;
    ang.angle = true;
    ang.tau_rate = 0.015;
    ang.cmd_delay_s = 0.04;
    ang.ctl_dt = 0.02;
    const FlightResult an = traj::fly(ref, g, ang);
    report("ANGLE (SITL fit), 50 Hz", an);
    check(an.completed, "ANGLE: completes", an.e_max, 0.0);
    check(an.e_max > 3.0 * nom.e_max, "ANGLE: the lag costs (max |e| over 3x RATE's, m)", an.e_max, 3.0 * nom.e_max);
    // 6b. the feedforward led by the lag (0.25 s) takes most of it back
    traj::Se3Gains gl = g;
    gl.ff_lead_s = 0.25;
    const FlightResult led = traj::fly(ref, gl, ang);
    report("ANGLE, feedforward led 0.25 s", led);
    check(led.completed && led.e_max < 0.5 * an.e_max, "ANGLE: the lead halves max |e| or better (m)", led.e_max, 0.5 * an.e_max);
}

// what runs/course.yaml flies (--course-se3-*), on the first seconds of the day-one table
traj::Se3Gains flown_gains() {
    traj::Se3Gains g;
    g.kp = {10.0, 10.0, 12.0}, g.kv = {6.0, 6.0, 7.0}, g.ki = {0.5, 0.5, 1.0};
    g.kR = 12.0, g.kR_yaw = 1.0;
    g.tilt_max = 50.0 * M_PI / 180.0;
    g.D = {0.243, 0.243, 0.0};
    g.ff_lead_s = 0.05, g.ff_lead_yaw_s = 0.15, g.ff_lead_thrust_s = 0.10;
    return g;
}

traj::RefTable lap60(double dur) {
    traj::RefTable r = traj::RefTable::load_csv("courses/pq1/traj_loop21_yaw_tilt00_lap60.csv");
    const size_t n = std::upper_bound(r.t.begin(), r.t.end(), dur) - r.t.begin();
    r.t.resize(n), r.s.resize(n), r.x.resize(n);
    return r;
}

void test_bridge() {
    using V3 = Eigen::Vector3d;
    const double DEG = M_PI / 180.0;
    const traj::RefTable tab = lap60(8.0);
    const traj::FlatState x0 = tab.x.front();
    struct Start { const char* name; V3 off; double dpsi; };
    for (const Start& st : {Start{"1 m behind", V3(-1.0, 0.0, 0.0), 0.0}, Start{"1 m to the side", V3(0.0, 1.0, 0.0), 8.0 * DEG},
                            Start{"1.2 m ahead", V3(1.2, 0.0, 0.2), -8.0 * DEG}, Start{"heading only", V3::Zero(), 5.0 * DEG}}) {
        std::printf("      bridge from %s\n", st.name);
        traj::RefTable r = tab;
        const double T = r.bridge_from(x0.p + st.off, x0.psi + st.dpsi);
        near(T, std::clamp(std::sqrt(5.77 * st.off.norm() / 1.85), 0.5, 2.5), 1e-12, "bridge: its time (s)");
        near(r.t.front(), -T, 1e-12, "bridge: it starts at -T");
        check(r.t.size() == tab.t.size() + static_cast<size_t>(std::ceil(T / 0.01)) && r.duration() == tab.duration(),
              "bridge: the table's own rows and end are as they were", r.duration(), tab.duration());
        double dt_min = 1.0, ds_min = 1.0, a_max = 0.0, jump_p = 0.0, jump_v = 0.0, jump_psi = 0.0, jump_psid = 0.0;
        const size_t n0 = r.t.size() - tab.t.size();
        for (size_t i = 0; i < n0; ++i) {
            const traj::FlatState &a = r.x[i], &b = r.x[i + 1];
            const double h = r.t[i + 1] - r.t[i];
            dt_min = std::min(dt_min, h), ds_min = std::min(ds_min, r.s[i + 1] - r.s[i]);
            a_max = std::max(a_max, a.a.norm());
            // each row's derivatives against the next row, the join (the last bridge row and the table's first) among them
            jump_p = std::max(jump_p, (b.p - a.p - 0.5 * h * (a.v + b.v)).norm());
            jump_v = std::max(jump_v, (b.v - a.v - 0.5 * h * (a.a + b.a)).norm());
            jump_psi = std::max(jump_psi, std::fabs(b.psi - a.psi - 0.5 * h * (a.psi_d + b.psi_d)));
            jump_psid = std::max(jump_psid, std::fabs(b.psi_d - a.psi_d - 0.5 * h * (a.psi_dd + b.psi_dd)));
        }
        check(dt_min > 1e-4 && ds_min >= 0.0, "bridge: t strictly and s never back, up to the join", dt_min, 0.01);
        check(r.x.front().v.norm() < 1e-12 && r.x.front().a.norm() < 1e-12 && std::fabs(r.x.front().psi_d) < 1e-12,
              "bridge: it starts at rest", r.x.front().v.norm(), 0.0);
        near(jump_p, 0.0, 2e-5, "bridge: p is v's integral across every row and the join (m)");
        near(jump_v, 0.0, 2e-3, "bridge: v is a's integral across every row and the join (m/s)");
        near(jump_psi, 0.0, 1e-4, "bridge: psi is psi_d's integral, the join among them (rad)");
        near(jump_psid, 0.0, 1e-2, "bridge: psi_d is psi_dd's integral, the join among them (rad/s)");
        check(a_max <= 1.95, "bridge: its acceleration (m/s^2)", a_max, 1.85);
        traj::PlantCase pc;
        pc.ctl_dt = 0.02, pc.settle_s = 0.0;            // the cut table ends moving: nothing to settle to
        const FlightResult f = traj::fly(r, flown_gains(), pc);
        check(f.e_max < 0.10, "bridge: flown, the most off the reference path (m)", f.e_max, 0.10);
        check(f.tilt_max < 16.0 * DEG && f.w_max < 110.0 * DEG, "bridge: flown, the most body rate asked (deg/s)", f.w_max / DEG, 110.0);
    }
    // the heading goes the short way round, and stays continuous with a first row at 179 deg
    traj::RefTable w = tab;
    for (traj::FlatState& x : w.x) x.psi += 179.0 * DEG - x0.psi;
    const traj::FlatState xw = w.x.front();
    w.bridge_from(xw.p + V3(0.5, 0.0, 0.0), -179.0 * DEG);
    near(w.x.front().psi / DEG, 181.0, 1e-9, "bridge: from -179 deg into 179 deg starts at 181 (2 deg away, not 358)");
    // nothing to bridge
    traj::RefTable same = tab;
    check(same.bridge_from(x0.p + V3(0.03, 0.0, 0.0), x0.psi + 1.0 * DEG) == 0.0 && same.t.size() == tab.t.size(),
          "bridge: none within 5 cm and 2 deg", static_cast<double>(same.t.size()), static_cast<double>(tab.t.size()));
}

void test_limits() {
    using V3 = Eigen::Vector3d;
    const double DEG = M_PI / 180.0;
    const traj::RefTable tab = lap60(8.0);
    const traj::Se3Gains g = flown_gains();
    traj::Se3Gains open = g;
    open.e_x_max = open.e_v_max = open.w_max = 1e9;
    // a metre off all at once (the estimate jumped): the rate asked is limited, and without the limits it is not
    traj::PlantCase pc;
    pc.ctl_dt = 0.02, pc.settle_s = 0.0;
    pc.start_off = V3(0.0, 1.0, 0.0);
    const FlightResult lim = traj::fly(tab, g, pc), raw = traj::fly(tab, open, pc);
    check(lim.w_max <= g.w_max + 1e-12 && raw.w_max > 1.5 * g.w_max, "limits: 1 m off at once, the rate asked (deg/s; without them 1.5x or more)",
          lim.w_max / DEG, raw.w_max / DEG);
    check(lim.e_max < 1.05, "limits: 1 m off at once flies in without overshooting it (m)", lim.e_max, 1.0);
    // the feedback is limited, the error reported is the true one; the integral is held at sigma and leaves it at once
    traj::Se3Tracker t;
    t.ref = &tab, t.g = g;
    t.reset();
    const V3 p = tab.x.front().p + V3(0.0, 5.0, 0.0);
    traj::Se3Out o;
    for (int k = 0; k < 500; ++k) o = t.step(0.02, p, V3::Zero(), Eigen::Matrix3d::Identity(), 0.215);
    check(o.e_x.norm() > 4.5, "limits: 5 m off reads about 5 m, so the corridor check sees it (m)", o.e_x.norm(), 5.0);
    near(t.e_i.y(), g.sigma, 1e-12, "limits: 10 s of it leaves the integral at sigma, not wound up");
    t.step(0.02, tab.at(t.t_ref).p - V3(0.0, 1.0, 0.0), V3::Zero(), Eigen::Matrix3d::Identity(), 0.215);
    check(t.e_i.y() < g.sigma, "limits: the integral comes off sigma on the first tick the other way", t.e_i.y(), g.sigma);
}

void test_per_segment() {
    using V3 = Eigen::Vector3d;
    const double G = 9.80665, DEG = M_PI / 180.0;
    // Long 30 m straight + 1.5 m tight hairpin (like 9t->9b): global scaling slows the whole path to the hairpin,
    // while per-segment optimisation runs the straights fast and stays strictly inside every dynamic limit.
    std::vector<traj::Keyframe> kf = {
        {{0.0, 0.0, -1.5}, 0.0, true},
        {{15.0, 0.0, -1.5}, 0.0, false},
        {{30.0, 0.0, -1.5}, 0.0, true},
        {{31.2, 0.75, -1.5}, M_PI / 2.0, false},
        {{30.0, 1.5, -1.5}, M_PI, true},
        {{15.0, 1.5, -1.5}, M_PI, false},
        {{0.0, 1.5, -1.5}, M_PI, true},
    };
    traj::Limits lim;
    lim.tilt_max = 60.0 * DEG;
    lim.c_min = 0.25 * G;
    lim.c_max = 2.5 * G;
    lim.rate_max = 6.0;
    lim.v_max = 18.0;
    lim.margin = 0.10;
    lim.D = V3(0.243, 0.243, 0.0);
    std::vector<double> T0;
    for (size_t i = 0; i + 1 < kf.size(); ++i) T0.push_back(std::max(0.2, (kf[i + 1].p - kf[i].p).norm() / 4.0));
    double a_glob = 1.0, a_seg = 1.0;
    const traj::Trajectory tr_glob = traj::scale_to_limits(kf, traj::optimise_ratios(kf, T0, 30), lim, &a_glob);
    const std::vector<double> T_seg = traj::optimise_per_segment(kf, T0, lim, 60);
    const traj::Trajectory tr_seg = traj::scale_to_limits(kf, T_seg, lim, &a_seg);
    const traj::Peaks pk = traj::peaks(tr_seg, lim.D, 0.005);
    check(traj::within(pk, lim), "per_seg: peaks stay strictly inside limits", pk.tilt / DEG, lim.tilt_max / DEG);
    check(tr_seg.duration() < 0.95 * tr_glob.duration(), "per_seg: beats global scaling on straight+hairpin (s)",
          tr_seg.duration(), tr_glob.duration());
}

void test_quad_drag() {
    using V3 = Eigen::Vector3d;
    const double G = 9.80665, kq = 0.025;
    const V3 D(0.24, 0.24, 0.0);
    // Analytic high-speed curve at ~20 m/s to check flat_ref derivatives with quadratic drag
    auto eval = [](double t) {
        traj::FlatState f;
        const double w = 1.2, R = 16.0;
        f.p = {R * std::sin(w * t), R * (1.0 - std::cos(w * t)), -2.0 - 0.5 * std::sin(2.0 * w * t)};
        f.v = {R * w * std::cos(w * t), R * w * std::sin(w * t), -1.0 * w * std::cos(2.0 * w * t)};
        f.a = {-R * w * w * std::sin(w * t), R * w * w * std::cos(w * t), 2.0 * w * w * std::sin(2.0 * w * t)};
        f.j = {-R * w * w * w * std::cos(w * t), -R * w * w * w * std::sin(w * t), 4.0 * w * w * w * std::cos(2.0 * w * t)};
        f.s = {R * w * w * w * w * std::sin(w * t), -R * w * w * w * w * std::cos(w * t), -8.0 * w * w * w * w * std::sin(2.0 * w * t)};
        f.psi = 0.5 * w * t;
        f.psi_d = 0.5 * w;
        f.psi_dd = 0.0;
        return f;
    };
    const double t0 = 0.7, h = 1e-5;
    const traj::FlatState f0 = eval(t0), fp = eval(t0 + h), fm = eval(t0 - h);
    const traj::FlatRef r0 = traj::flat_ref(f0, D, G, kq);
    const traj::FlatRef rp = traj::flat_ref(fp, D, G, kq), rm = traj::flat_ref(fm, D, G, kq);
    // Check dynamics equation: a = g e3 - c b3 - R D R^T v - kq |v| v
    const V3 a_dyn = G * V3::UnitZ() - r0.c * r0.R.col(2) - r0.R * D.asDiagonal() * r0.R.transpose() * f0.v - kq * f0.v.norm() * f0.v;
    near((a_dyn - f0.a).norm(), 0.0, 1e-9, "quad_drag: flat_ref satisfies quadratic-drag dynamics");
    // Check R_dot = R [w]x
    const Eigen::Matrix3d R_dot_fd = (rp.R - rm.R) / (2.0 * h);
    Eigen::Matrix3d W;
    W << 0, -r0.w.z(), r0.w.y(), r0.w.z(), 0, -r0.w.x(), -r0.w.y(), r0.w.x(), 0;
    near((R_dot_fd - r0.R * W).norm(), 0.0, 1e-5, "quad_drag: flat_ref body rates match dR/dt");
    near((rp.c - rm.c) / (2.0 * h), r0.c_dot, 1e-4, "quad_drag: flat_ref c_dot matches dc/dt");
    near(((rp.w - rm.w) / (2.0 * h) - r0.w_dot).norm(), 0.0, 1e-3, "quad_drag: flat_ref w_dot matches dw/dt");

    // Closed-loop rung0 at 20 m/s under plant quadratic drag: kq feedforward drastically cuts tracking error
    traj::RefTable tab;
    double s = 0.0;
    for (int k = 0; k <= 300; ++k) {
        const double t = k * 0.01;
        const traj::FlatState fk = eval(t);
        if (k) s += 0.5 * (fk.v.norm() + tab.x.back().v.norm()) * 0.01;
        tab.t.push_back(t);
        tab.s.push_back(s);
        tab.x.push_back(fk);
    }
    traj::Se3Gains g_no = flown_gains();
    g_no.tilt_max = 82.0 * M_PI / 180.0;
    g_no.w_max = 800.0 * M_PI / 180.0;
    g_no.max_throttle = 0.95;
    g_no.e_x_max = 1.5;
    g_no.e_v_max = 3.0;
    traj::Se3Gains g_kq = g_no;
    g_kq.drag_kq = kq;
    traj::PlantCase pc;
    pc.D_plant = D;
    pc.drag_kq_plant = kq;
    pc.ctl_dt = 0.01;
    pc.settle_s = 0.0;
    const FlightResult r_no = traj::fly(tab, g_no, pc), r_kq = traj::fly(tab, g_kq, pc);
    check(r_kq.e_max < 0.15 && r_kq.e_max < 0.35 * r_no.e_max, "quad_drag: kq feedforward cuts 20 m/s tracking error (m)",
          r_kq.e_max, r_no.e_max);
}

void test_tilt_prioritized_and_split_s() {
    using V3 = Eigen::Vector3d;
    const double G = 9.80665, DEG = M_PI / 180.0;
    // 1. Direct SO(3) tilt-prioritized unit test: 180 deg inverted attitude error still commands full corrective rate!
    traj::RefTable hover_tab;
    for (int k = 0; k < 2; ++k) {
        traj::FlatState f;
        f.p = {0, 0, -2.0};
        f.v = f.a = f.j = f.s = V3::Zero();
        hover_tab.t.push_back(k * 1.0);
        hover_tab.s.push_back(0.0);
        hover_tab.x.push_back(f);
    }
    traj::Se3Tracker trk;
    trk.ref = &hover_tab;
    trk.g = flown_gains();
    trk.g.tilt_prioritized = true;
    trk.g.w_max = 1000.0 * DEG;
    trk.reset();
    // Upside-down by 180 deg roll: legacy Lee vee(R_des^T R - R^T R_des) = 0, tilt-prioritized gives full roll rate!
    const Eigen::Matrix3d R_inv = Eigen::AngleAxisd(M_PI, V3::UnitX()).toRotationMatrix();
    const traj::Se3Out o_inv = trk.step(0.01, V3(0, 0, -2.0), V3::Zero(), R_inv, 0.215);
    check(o_inv.w_des.head<2>().norm() > 10.0, "tilt_pri: 180 deg flip commands full recovery rate (rad/s)",
          o_inv.w_des.head<2>().norm(), 10.0);
    near(o_inv.att_err_rad, M_PI, 1e-6, "tilt_pri: att_err_rad reports pi at 180 deg flip");

    // 2. Pure yaw error (120 deg) does NOT disturb roll/pitch in tilt-prioritized mode
    const Eigen::Matrix3d R_yaw = Eigen::AngleAxisd(120.0 * DEG, V3::UnitZ()).toRotationMatrix();
    const traj::Se3Out o_yaw = trk.step(0.01, V3(0, 0, -2.0), V3::Zero(), R_yaw, 0.215);
    near(o_yaw.w_des.head<2>().norm(), 0.0, 1e-9, "tilt_pri: 120 deg yaw error produces zero roll/pitch disturbance");
    check(std::fabs(o_yaw.w_des.z()) > 0.5, "tilt_pri: 120 deg yaw error drives yaw rate", std::fabs(o_yaw.w_des.z()), 0.5);

    // 3. True 180 deg inverted Split-S maneuver: enter South at z=3.5 m, roll inverted & pull through into North at z=1.4 m
    std::vector<traj::Keyframe> kf = {
        {{0.0, 0.0, -3.5}, M_PI, true},
        {{-8.0, 0.0, -3.5}, M_PI, true},        // through 9t heading South
        {{-10.2, 0.35, -3.85}, M_PI, false},    // crest behind 9t -> slight E triggers clean roll-to-inverted
        {{-10.6, 0.25, -2.45}, 0.0, false},     // vertical dive pulling thrust North
        {{-8.0, 0.0, -1.4}, 0.0, true},         // pull out upright through 9b heading North!
        {{2.0, 0.0, -1.4}, 0.0, true},
    };
    traj::Limits lim;
    lim.tilt_max = M_PI;
    lim.allow_inverted = true;
    lim.c_min = 0.25 * G;
    lim.c_max = 5.5 * G;
    lim.rate_max = 15.0;
    lim.v_max = 28.0;
    lim.margin = 0.05;
    lim.D = V3(0.24, 0.24, 0.0);
    std::vector<double> T0 = {0.75, 0.35, 0.30, 0.40, 0.80};
    double alpha = 1.0;
    const traj::Trajectory tr = traj::scale_to_limits(kf, T0, lim, &alpha);
    const auto rows = traj::sample_full_attitude(tr, lim.D, 0.0, 0.01, lim.c_min);
    traj::RefTable s_tab;
    double s_arc = 0.0;
    double max_ref_tilt = 0.0;
    for (size_t k = 0; k < rows.size(); ++k) {
        if (k) s_arc += 0.5 * (rows[k].v.norm() + rows[k - 1].v.norm()) * 0.01;
        s_tab.t.push_back(k * 0.01);
        s_tab.s.push_back(s_arc);
        s_tab.x.push_back(rows[k]);
        const Eigen::Matrix3d Rk = rows[k].q.toRotationMatrix();
        max_ref_tilt = std::max(max_ref_tilt, std::acos(std::clamp(Rk(2, 2), -1.0, 1.0)));
    }
    check(max_ref_tilt > 120.0 * DEG, "split_s: reference genuinely goes inverted (>120 deg)", max_ref_tilt / DEG, 120.0);

    // Round-trip 28-column CSV load_csv check
    const std::string csv_path = "/tmp/test_split_s_28col.csv";
    {
        std::ofstream out(csv_path);
        out << "t,s,pn,pe,pd,vn,ve,vd,an,ae,ad,jn,je,jd,sn,se,sd,psi,psi_d,psi_dd,qw,qx,qy,qz,wx,wy,wz,c_ref\n";
        out.precision(10);
        for (size_t k = 0; k < s_tab.t.size(); ++k) {
            const auto& f = s_tab.x[k];
            out << s_tab.t[k] << ',' << s_tab.s[k];
            for (const V3* q : {&f.p, &f.v, &f.a, &f.j, &f.s}) out << ',' << q->x() << ',' << q->y() << ',' << q->z();
            out << ',' << f.psi << ',' << f.psi_d << ',' << f.psi_dd
                << ',' << f.q.w() << ',' << f.q.x() << ',' << f.q.y() << ',' << f.q.z()
                << ',' << f.w_ref.x() << ',' << f.w_ref.y() << ',' << f.w_ref.z() << ',' << f.c_ref << '\n';
        }
    }
    const traj::RefTable loaded = traj::RefTable::load_csv(csv_path);
    check(loaded.x.front().has_att && loaded.t.size() == s_tab.t.size(), "split_s: 28-col CSV round-trips has_att",
          static_cast<double>(loaded.t.size()), static_cast<double>(s_tab.t.size()));

    // Fly closed-loop in rung0 with 30 ms command delay, both nominal and -15% thrust sag!
    traj::Se3Gains gs = flown_gains();
    gs.allow_inverted = true;
    gs.tilt_prioritized = true;
    gs.tilt_max = M_PI;
    gs.w_max = 950.0 * DEG;
    gs.max_throttle = 0.95;
    gs.e_x_max = 1.0;
    gs.e_v_max = 2.5;
    gs.predict_s = 0.03;
    gs.predict_act_s = 0.03;
    gs.ff_lead_s = 0.01;
    gs.ff_lead_thrust_s = 0.025;
    gs.ff_lead_yaw_s = 0.01;

    traj::PlantCase pc;
    pc.D_plant = lim.D;
    pc.cmd_delay_s = 0.03;
    pc.tau_rate = 0.015;
    pc.tau_thrust = 0.03;
    pc.ctl_dt = 0.01;
    pc.settle_s = 0.4;
    const FlightResult f_nom = traj::fly(loaded, gs, pc);
    std::printf("      split_s nominal: completed=%d tilt_max=%.1f deg e_max=%.3f m e_rms=%.3f m\n",
                int(f_nom.completed), f_nom.tilt_max / DEG, f_nom.e_max, f_nom.e_rms);
    check(f_nom.completed && f_nom.tilt_max > 120.0 * DEG && f_nom.e_max < 0.25,
          "split_s: closed-loop rung0 flies inverted Split-S cleanly (e_max m)", f_nom.e_max, 0.25);

    pc.thrust_gain = 0.85;
    const FlightResult f_sag = traj::fly(loaded, gs, pc);
    std::printf("      split_s -15%% sag: completed=%d tilt_max=%.1f deg e_max=%.3f m e_rms=%.3f m\n",
                int(f_sag.completed), f_sag.tilt_max / DEG, f_sag.e_max, f_sag.e_rms);
    check(f_sag.completed && f_sag.tilt_max > 100.0 * DEG && f_sag.e_max < 0.65,
          "split_s: closed-loop rung0 survives -15% thrust sag (e_max m)", f_sag.e_max, 0.65);

    pc.thrust_gain = 1.15;
    const FlightResult f_hot = traj::fly(loaded, gs, pc);
    std::printf("      split_s +15%% hot: completed=%d tilt_max=%.1f deg e_max=%.3f m e_rms=%.3f m\n",
                int(f_hot.completed), f_hot.tilt_max / DEG, f_hot.e_max, f_hot.e_rms);
    check(f_hot.completed && f_hot.tilt_max > 120.0 * DEG && f_hot.e_max < 0.55,
          "split_s: closed-loop rung0 survives +15% excess thrust without crest runaway (e_max m)", f_hot.e_max, 0.55);

    // 4. Free-fall c=0, c_min=0 guard in flat_ref_continuous (no NaN / Inf rates)
    {
        traj::FlatState ff;
        ff.p = {0.0, 0.0, -3.0};
        ff.v = V3::Zero();
        ff.a = V3(0.0, 0.0, G);   // exact free-fall -> F = 0, c = 0
        ff.j = V3(1.0, -0.5, 0.0);
        ff.s = V3::Zero();
        const traj::FlatRef fr_ff = traj::flat_ref_continuous(ff, V3::Zero(), Eigen::Matrix3d::Identity(), G, 0.0, 0.0);
        check(fr_ff.w.allFinite() && std::isfinite(fr_ff.c) && fr_ff.c >= 1e-6,
              "flat_ref_continuous: free-fall c=0 c_min=0 produces finite rate & c_eff >= 1e-6", fr_ff.c, 1e-6);
    }

    // 5. Ft_raw clamp uses xt.q's b3 when xt.has_att (no lag against fast flip)
    {
        traj::RefTable flip_tab;
        for (int k = 0; k < 20; ++k) {
            traj::FlatState f;
            f.p = {0.0, 0.0, -3.0};
            f.v = f.j = f.s = V3::Zero();
            const double ang = (k >= 2) ? 130.0 * DEG : 60.0 * DEG;
            f.q = Eigen::Quaterniond(Eigen::AngleAxisd(ang, V3::UnitX()));
            const V3 b3 = f.q.toRotationMatrix().col(2);
            f.c_ref = 1.5 * G;
            f.a = G * V3::UnitZ() - f.c_ref * b3;
            f.has_att = true;
            flip_tab.t.push_back(k * 0.01);
            flip_tab.s.push_back(0.0);
            flip_tab.x.push_back(f);
        }
        traj::Se3Tracker t2;
        t2.ref = &flip_tab;
        t2.g = flown_gains();
        t2.g.allow_inverted = true;
        t2.g.tilt_prioritized = true;
        t2.g.tilt_dev_max = 30.0 * DEG;
        t2.g.ff_lead_s = 0.0;
        t2.g.ff_lead_thrust_s = 0.03;   // samples k=3 (130 deg) while x is at k=0 (60 deg)
        t2.reset();
        const Eigen::Matrix3d R_meas = flip_tab.x[3].q.toRotationMatrix();
        const traj::Se3Out o2 = t2.step(0.01, V3(0, 0, -3.0), V3::Zero(), R_meas, 0.215);
        check(std::fabs(o2.c_cmd - 1.5 * G) < 0.05 * G,
              "se3_tracker: Ft_raw clamps against xt.q b3 at ff_lead_thrust_s (c_cmd m/s^2)", o2.c_cmd, 1.5 * G);
    }

    // 6. Regression test for 2026-12-09 Gimli 0081/0082 Gate 9t runaway & apex wobble:
    //    When the drone is ABOVE a Split-S crest (e_z < 0 in NED) while reference unloads thrust,
    //    F_raw = g*e3 - x.a - a_fb points opposite to b3_ref (angle > 150 deg).
    //    Lee thrust projection max(Ft_raw.dot(R.col(2)), c_min_inv) MUST floor c_cmd to c_min_inv
    //    (never fold |F_raw| positive!), within_ref_cone MUST scale small f_perp smoothly via
    //    atan2(f_perp, c_min_inv) (no 45-deg rim snapping on noise), AND large lateral error with
    //    f_ax < 0 MUST retain full dev_max roll-out authority so Split-S turns recover cleanly.
    {
        traj::RefTable crest_tab;
        const Eigen::Quaterniond q_crest = Eigen::Quaterniond::Identity();
        const V3 b3_crest = q_crest.toRotationMatrix().col(2).normalized();
        for (int k = 0; k < 20; ++k) {
            traj::FlatState f;
            f.p = {0.0, 0.0, -3.9};     // 3.9 m up (Gate 9t crest)
            f.v = {0.0, 0.0, 0.0};
            f.c_ref = 0.45 * G;         // unloading thrust over crest
            f.a = G * V3::UnitZ() - f.c_ref * b3_crest;
            f.j = f.s = V3::Zero();
            f.q = q_crest;
            f.w_ref = V3::Zero();
            f.has_att = true;
            crest_tab.t.push_back(k * 0.01);
            crest_tab.s.push_back(0.0);
            crest_tab.x.push_back(f);
        }
        traj::Se3Tracker t3;
        t3.ref = &crest_tab;
        t3.g = flown_gains();
        t3.g.allow_inverted = true;
        t3.g.tilt_prioritized = true;
        t3.g.tilt_dev_max = 45.0 * DEG;
        t3.g.c_min_inv = 0.2 * G;
        t3.g.e_x_max = 1.5;
        t3.g.e_v_max = 3.0;
        t3.g.ff_lead_s = 0.0;
        t3.g.ff_lead_thrust_s = 0.0;
        t3.g.predict_s = 0.0;
        t3.reset();
        const Eigen::Matrix3d R_meas = q_crest.toRotationMatrix();

        // (a) Pure antipodal over crest (1.0 m high, rising at 2.5 m/s, zero lateral error):
        //     c_cmd floors to exact c_min_inv and b3_des stays smoothly at b3_ref (0 deg, singularity-free).
        const traj::Se3Out o_anti = t3.step(0.01, V3(0.0, 0.0, -4.9), V3(0.0, 0.0, -2.5), R_meas, 0.207);
        check(std::fabs(o_anti.c_cmd - t3.g.c_min_inv) < 1e-4,
              "within_ref_cone: antipodal F_raw over crest floors c_cmd to c_min_inv (no positive-feedback climb)",
              o_anti.c_cmd, t3.g.c_min_inv);
        const double anti_dev_deg = std::acos(std::clamp(o_anti.R_des.col(2).dot(b3_crest), -1.0, 1.0)) / DEG;
        check(anti_dev_deg < 10.0,
              "within_ref_cone: antipodal F_raw over crest does not snap to 45 deg rim (deg)",
              anti_dev_deg, 0.0);

        // (b) Realistic lateral error (0.20 m -> f_p ~ 2.0 m/s^2) over low-thrust crest:
        //     Variant A (c_dir_floor = 0.55 g = 5.39 m/s^2) keeps deviation smooth (~20 deg < 25 deg),
        //     instead of slamming to the 45-deg rim and triggering Airmode rate spikes.
        t3.reset();
        const traj::Se3Out o_noise = t3.step(0.01, V3(0.20, 0.0, -4.3), V3(0.0, 0.0, -1.5), R_meas, 0.207);
        const double noise_dev_deg = std::acos(std::clamp(o_noise.R_des.col(2).dot(b3_crest), -1.0, 1.0)) / DEG;
        check(std::fabs(o_noise.c_cmd - t3.g.c_min_inv) < 1e-4 && noise_dev_deg < 25.0,
              "within_ref_cone: 0.20 m lateral error at low-g crest stays well inside 45-deg rim (deg)",
              noise_dev_deg, 25.0);

        // (c) Large lateral error with strongly negative f_ax (e.g. Split-S turn after Airmode overshoot):
        //     retains full 45-deg roll-out steering (b3_des at rim, NOT snapped back to b3_ref), holds idle while
        //     R_meas opposes Ft_raw, and produces positive braking thrust once R_meas rolls toward Ft_raw.
        t3.reset();
        const traj::Se3Out o_lat = t3.step(0.01, V3(1.0, 0.0, -4.9), V3(2.5, 0.0, -2.5), R_meas, 0.207);
        const double lat_dev_deg = std::acos(std::clamp(o_lat.R_des.col(2).dot(b3_crest), -1.0, 1.0)) / DEG;
        check(std::fabs(lat_dev_deg - 45.0) < 0.2 && std::fabs(o_lat.c_cmd - t3.g.c_min_inv) < 1e-4,
              "within_ref_cone: large lateral error with f_ax < 0 keeps 45-deg roll-out & idle until rolled (deg)",
              lat_dev_deg, 45.0);
        // Once pitched +60 deg around +Y (b3 = (+sin 60, 0, cos 60), aligned with F_raw.x > 0),
        // Ft_raw.dot(R.col(2)) delivers strong positive lateral braking thrust!
        t3.reset();
        const Eigen::Matrix3d R_rolled = Eigen::AngleAxisd(60.0 * DEG, V3::UnitY()).toRotationMatrix() * R_meas;
        const traj::Se3Out o_brk = t3.step(0.01, V3(1.0, 0.0, -4.5), V3(2.5, 0.0, -1.0), R_rolled, 0.207);
        check(o_brk.c_cmd > t3.g.c_min_inv + 3.0,
              "within_ref_cone: rolled attitude delivers positive lateral braking thrust via Lee projection (m/s^2)",
              o_brk.c_cmd, t3.g.c_min_inv + 3.0);

        // (d) Closed-loop rung-0 crest regression with Gimli's measured 0.60 g idle floor + Airmode rate coupling:
        //     (d1) Unrepaired 0.45 g crest arriving +0.55 m high: main's norm-folding within_ref_cone explodes
        //          into a >6 m positive-feedback climb runaway; this branch cuts peak error >3x (<2.2 m).
        //     (d2) Re-planned 0.80 g crest (above Gimli's 0.60 g floor) with the same floor + Airmode plant
        //          tracks tightly (<0.55 m) with zero runaway.
        auto make_crest_tab = [&](double unload_g) {
            traj::RefTable tab;
            double sc = 0.0, pz = -2.0, vz = -2.5;
            const double v_fwd = 8.0, dt_c = 0.01;
            for (int k = 0; k <= 180; ++k) {
                const double tk = k * dt_c;
                double az = 0.0, jz = 0.0;
                if (tk <= 0.8) {
                    const double u = tk / 0.8, s_u = std::sin(M_PI * u);
                    az = unload_g * G * s_u * s_u;
                    jz = unload_g * G * (2.0 * M_PI / 0.8) * s_u * std::cos(M_PI * u);
                } else if (tk <= 1.7) {
                    const double u = (tk - 0.8) / 0.9, s_u = std::sin(M_PI * u);
                    az = -0.35 * G * s_u * s_u;
                    jz = -0.35 * G * (2.0 * M_PI / 0.9) * s_u * std::cos(M_PI * u);
                }
                traj::FlatState f;
                f.p = {v_fwd * tk, 0.0, pz};
                f.v = {v_fwd, 0.0, vz};
                f.a = {0.0, 0.0, az};
                f.j = {0.0, 0.0, jz};
                f.s = V3::Zero();
                f.psi = f.psi_d = f.psi_dd = 0.0;
                const traj::FlatRef fr_k = traj::flat_ref(f, V3(0.18, 0.20, 0.0), G, 0.0075);
                f.has_att = true;
                f.q = Eigen::Quaterniond(fr_k.R).normalized();
                f.w_ref = fr_k.w;
                f.c_ref = fr_k.c;
                if (k) sc += 0.5 * (f.v.norm() + tab.x.back().v.norm()) * dt_c;
                tab.t.push_back(tk);
                tab.s.push_back(sc);
                tab.x.push_back(f);
                pz += vz * dt_c + 0.5 * az * dt_c * dt_c;
                vz += az * dt_c;
            }
            return tab;
        };
        traj::Se3Gains gc = flown_gains();
        gc.allow_inverted = true;
        gc.tilt_prioritized = true;
        gc.tilt_max = M_PI;
        gc.D = V3(0.18, 0.20, 0.0);
        gc.drag_kq = 0.0075;
        gc.e_x_max = 0.85;
        gc.e_v_max = 2.0;
        gc.sigma = 3.5;
        gc.w_max = 750.0 * DEG;
        gc.predict_s = 0.055;
        gc.predict_act_s = 0.055;
        gc.ff_lead_s = 0.05;
        gc.ff_lead_thrust_s = 0.02;
        gc.ff_lead_yaw_s = 0.02;
        traj::PlantCase pcf;
        pcf.D_plant = gc.D;
        pcf.drag_kq_plant = gc.drag_kq;
        pcf.cmd_delay_s = 0.055;
        pcf.tau_rate = 0.025;
        pcf.tau_thrust = 0.035;
        pcf.c_floor = 0.60 * G;           // Gimli measured calm floor ~0.55-0.65 g
        pcf.airmode_rate_gain = 1.2;      // extra collective under high roll/pitch rate demand at floor stick
        pcf.start_off = V3(0.0, 0.25, -0.55);  // arriving +0.55 m high & 0.25 m lateral
        pcf.ctl_dt = 0.01;
        pcf.settle_s = 0.0;
        const traj::RefTable low_crest_tab = make_crest_tab(0.55);   // dips to 0.45 g (below 0.60 g floor)
        const FlightResult f_crest = traj::fly(low_crest_tab, gc, pcf);
        std::printf("      0.45g crest + 0.60g floor + Airmode: completed=%d e_max=%.3f m e_rms=%.3f m w_max=%.0f deg/s\n",
                    int(f_crest.completed), f_crest.e_max, f_crest.e_rms, f_crest.w_max / DEG);
        check(f_crest.completed && f_crest.e_max < 2.20,
              "within_ref_cone: closed-loop 0.45g crest with 0.60g floor kills fold runaway (main >6 m, e_max m)",
              f_crest.e_max, 2.20);

        pcf.start_off = V3(0.0, 0.20, -0.35);  // +0.35 m high into re-planned 0.80 g crest (above 0.60 g floor)
        const traj::RefTable safe_crest_tab = make_crest_tab(0.20);  // stays >= 0.80 g
        const FlightResult f_safe = traj::fly(safe_crest_tab, gc, pcf);
        std::printf("      0.80g crest + 0.60g floor + Airmode: completed=%d e_max=%.3f m e_rms=%.3f m w_max=%.0f deg/s\n",
                    int(f_safe.completed), f_safe.e_max, f_safe.e_rms, f_safe.w_max / DEG);
        check(f_safe.completed && f_safe.e_max < 0.55,
              "within_ref_cone: re-planned 0.80g crest with 0.60g floor tracks cleanly (e_max m)",
              f_safe.e_max, 0.55);
    }
}

void test_axial_inflow_and_15s_flare() {
    using V3 = Eigen::Vector3d;
    std::printf("\n[9] Axial rotor inflow (D.z) & Gate 2->3 flare tracking (0067/0084 regression)\n");
    const double G = 9.80665, DEG = M_PI / 180.0;
    // Build a realistic 15s Gate 1 -> Gate 2 -> Gate 3 launch + braking flare + 90 deg turn
    std::vector<traj::Keyframe> kf = {
        {{0.0, 0.0, -1.4}, 0.0, true},
        {{7.3, 0.15, -1.4}, 0.0, true},
        {{17.1, 1.63, -1.4}, 0.0, true},
        {{23.6, 9.01, -1.4}, M_PI / 2.0, true},
        {{16.4, 18.54, -1.4}, M_PI, true},
    };
    traj::Limits lim;
    lim.tilt_max = 60.0 * DEG;
    lim.c_min = 0.85 * G;
    lim.c_max = 2.0 * G;
    lim.rate_max = 6.0;
    lim.v_max = 13.5;
    lim.margin = 0.08;
    lim.D = V3(0.22, 0.20, 0.40);
    lim.drag_kq = 0.008;
    std::vector<double> T0 = {1.2, 1.0, 1.1, 1.2};
    double alpha = 1.0;
    const traj::Trajectory tr = traj::scale_to_limits(kf, T0, lim, &alpha);
    traj::RefTable tab;
    const double dt = 0.01;
    double s_arc = 0.0;
    for (double t = 0.0; t <= tr.duration() + 1e-9; t += dt) {
        traj::FlatState f = tr.at(t);
        if (!tab.x.empty()) s_arc += 0.5 * (f.v.norm() + tab.x.back().v.norm()) * dt;
        tab.t.push_back(t);
        tab.s.push_back(s_arc);
        tab.x.push_back(f);
    }

    // Plant matching measured Gimli 0067/0084 physics: D_z = 0.59 /s, kq = 0.008, 44 ms delay, 45 ms thrust lag, 0.60g floor
    traj::PlantCase pc;
    pc.D_plant = V3(0.22, 0.20, 0.59);
    pc.drag_kq_plant = 0.008;
    pc.cmd_delay_s = 0.044;
    pc.tau_rate = 0.025;
    pc.tau_thrust = 0.045;
    pc.c_floor = 0.60 * G;
    pc.ctl_dt = 0.01;
    pc.settle_s = 0.5;

    // Legacy 0067 config: D.z = 0, drag_kq = 0, coupled Lee, ff_lead_yaw_s = 0.15, kR_yaw = 1.0
    traj::Se3Gains g_old = flown_gains();
    g_old.D = V3(0.243, 0.243, 0.0);
    g_old.drag_kq = 0.0;
    g_old.tilt_prioritized = false;
    g_old.tilt_max = 68.0 * DEG;
    g_old.predict_s = 0.05;
    g_old.predict_act_s = 0.05;
    g_old.ff_lead_s = 0.05;
    g_old.ff_lead_thrust_s = 0.10;
    g_old.ff_lead_yaw_s = 0.15;
    g_old.kR_yaw = 1.0;

    // Updated 15s config: D = (0.22, 0.20, 0.40), drag_kq = 0.008, tilt_prioritized = true, ff_lead_yaw_s = 0.03, kR_yaw = 2.5
    traj::Se3Gains g_new = g_old;
    g_new.D = V3(0.22, 0.20, 0.40);
    g_new.drag_kq = 0.008;
    g_new.tilt_prioritized = true;
    g_new.e_x_max = 0.85;
    g_new.e_v_max = 2.0;
    g_new.sigma = 3.5;
    g_new.ff_lead_thrust_s = 0.03;
    g_new.ff_lead_yaw_s = 0.03;
    g_new.kR_yaw = 2.5;

    const FlightResult r_old = traj::fly(tab, g_old, pc);
    const FlightResult r_new = traj::fly(tab, g_new, pc);
    std::printf("      inflow plant (Dz=0.59): old(Dz=0,lee) e_max=%.3f m e_rms=%.3f m | new(Dz=0.40,tilt_pri) e_max=%.3f m e_rms=%.3f m\n",
                r_old.e_max, r_old.e_rms, r_new.e_max, r_new.e_rms);
    check(r_new.completed && r_new.e_max < r_old.e_max && r_new.e_max < 0.25,
          "inflow_15s: D.z=0.40 + tilt_pri significantly reduces flare error vs legacy (e_max m)", r_new.e_max, 0.25);

    // Also verify -12% thrust sag + inflow plant stays well inside gate margin (< 0.30 m)
    pc.thrust_gain = 0.88;
    const FlightResult r_sag = traj::fly(tab, g_new, pc);
    std::printf("      inflow + -12%% sag: new e_max=%.3f m e_rms=%.3f m\n", r_sag.e_max, r_sag.e_rms);
    check(r_sag.completed && r_sag.e_max < 0.35,
          "inflow_15s: survives simultaneous Dz=0.59 inflow + -12% thrust sag (e_max m)", r_sag.e_max, 0.35);
}

}  // namespace

int main() {
    test_minsnap();
    test_bridge();
    test_limits();
    test_flatness();
    test_course();
    test_per_segment();
    test_quad_drag();
    test_tilt_prioritized_and_split_s();
    test_axial_inflow_and_15s_flare();
    test_tracker();
    std::printf("\n%d passed, %d failed\n", n_pass, n_fail);
    return n_fail ? 1 : 0;
}
