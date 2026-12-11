#include "control/traj/se3_tracker.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace traj {

using V3 = Eigen::Vector3d;
using M3 = Eigen::Matrix3d;

namespace {
constexpr double G = 9.80665;

V3 vee(const M3& m) { return V3(m(2, 1), m(0, 2), m(1, 0)); }

V3 limited(const V3& e, double n_max) {
    const double n = e.norm();
    return n > n_max ? V3(e * (n_max / n)) : e;
}

// the force within tilt_max of up, the vertical kept (the thrust's direction before its size: Faessler 2017)
V3 within_tilt(V3 F, double tilt_max) {
    F.z() = std::max(F.z(), 0.1 * G);
    const double Fh = std::hypot(F.x(), F.y()), Fh_max = F.z() * std::tan(tilt_max);
    if (Fh > Fh_max) F.head<2>() *= Fh_max / Fh;
    return F;
}

// Singularity-free SO(3) generalization of within_tilt (Faessler 2017) around b3_ref:
//  - Floors the axial component at c_min (f_ax = max(F.dot(b3_ref), c_min)), so negative axial
//    force never folds back into positive thrust and small lateral errors near zero-g crests
//    scale smoothly as atan2(f_perp, c_min) instead of snapping to the full dev_max rim.
//  - Caps the perpendicular component to f_ax * tan(dev_max) (for dev_max < pi/2), preserving
//    up to dev_max of lateral roll-out steering authority even when f_ax_raw < 0 (e.g. high-rate
//    Split-S turns with Airmode overshoot).
V3 within_ref_cone(V3 F, const V3& b3_ref, double c_min, double dev_max) {
    const double f_ax_raw = F.dot(b3_ref);
    const V3 f_perp = F - f_ax_raw * b3_ref;
    const double fp = f_perp.norm();
    const double f_ax = std::max(f_ax_raw, c_min);
    if (dev_max <= 0.0) return f_ax * b3_ref;
    if (dev_max < 0.5 * M_PI - 1e-4) {
        const double fp_max = f_ax * std::tan(dev_max);
        if (fp > fp_max && fp > 1e-9) return f_ax * b3_ref + f_perp * (fp_max / fp);
    }
    return f_ax * b3_ref + f_perp;
}

// Minimal rotation aligning unit vector a onto unit vector b, safe at 180 deg antipodal
Eigen::Quaterniond align_vectors(const V3& a, const V3& b) {
    const double d = std::clamp(a.dot(b), -1.0, 1.0);
    if (d < -0.999999) {
        V3 axis = a.cross(V3::UnitX());
        if (axis.squaredNorm() < 1e-6) axis = a.cross(V3::UnitY());
        return Eigen::Quaterniond(Eigen::AngleAxisd(M_PI, axis.normalized()));
    }
    return Eigen::Quaterniond::FromTwoVectors(a, b);
}
}  // namespace

RefTable RefTable::load_csv(const std::string& path) {
    RefTable r;
    std::ifstream in(path);
    if (!in) throw std::runtime_error("RefTable: cannot open " + path);
    std::string line;
    std::getline(in, line);           // header
    while (std::getline(in, line)) {
        std::istringstream ls(line);
        std::vector<double> c;
        for (std::string f; std::getline(ls, f, ',');) c.push_back(std::stod(f));
        if (c.size() != 20 && c.size() != 28)
            throw std::runtime_error("RefTable: expected 20 or 28 columns in " + path);
        FlatState x;
        x.p = {c[2], c[3], c[4]};
        x.v = {c[5], c[6], c[7]};
        x.a = {c[8], c[9], c[10]};
        x.j = {c[11], c[12], c[13]};
        x.s = {c[14], c[15], c[16]};
        x.psi = c[17];
        x.psi_d = c[18];
        x.psi_dd = c[19];
        if (c.size() == 28) {
            x.has_att = true;
            x.q = Eigen::Quaterniond(c[20], c[21], c[22], c[23]).normalized();
            if (!r.x.empty() && r.x.back().has_att && r.x.back().q.coeffs().dot(x.q.coeffs()) < 0.0) {
                x.q.coeffs() = -x.q.coeffs();
            }
            x.w_ref = {c[24], c[25], c[26]};
            x.c_ref = c[27];
        }
        r.t.push_back(c[0]);
        r.s.push_back(c[1]);
        r.x.push_back(x);
    }
    if (r.t.size() < 2) throw std::runtime_error("RefTable: fewer than two rows in " + path);
    return r;
}

FlatState RefTable::at(double tq) const {
    tq = std::clamp(tq, t.front(), t.back());
    const size_t i = std::min<size_t>(std::upper_bound(t.begin(), t.end(), tq) - t.begin(), t.size() - 1);
    const size_t i0 = i - 1;
    const double u = (tq - t[i0]) / (t[i] - t[i0]);
    const FlatState &a = x[i0], &b = x[i];
    FlatState f;
    f.p = a.p + u * (b.p - a.p);
    f.v = a.v + u * (b.v - a.v);
    f.a = a.a + u * (b.a - a.a);
    f.j = a.j + u * (b.j - a.j);
    f.s = a.s + u * (b.s - a.s);
    f.psi = a.psi + u * (b.psi - a.psi);
    f.psi_d = a.psi_d + u * (b.psi_d - a.psi_d);
    f.psi_dd = a.psi_dd + u * (b.psi_dd - a.psi_dd);
    if (a.has_att && b.has_att) {
        f.has_att = true;
        f.q = a.q.slerp(u, b.q);
        f.w_ref = a.w_ref + u * (b.w_ref - a.w_ref);
        f.c_ref = a.c_ref + u * (b.c_ref - a.c_ref);
    }
    return f;
}

double RefTable::bridge_from(const V3& p0, double psi0) {
    const FlatState b = x.front();
    const double d = (b.p - p0).norm(), dpsi = std::remainder(b.psi - psi0, 2.0 * M_PI), t1 = t.front(), s1 = s.front();
    if (d < 0.05 && std::fabs(dpsi) < 2.0 * M_PI / 180.0) return 0.0;
    const double T = std::clamp(std::sqrt(5.77 * d / 1.85), 0.5, 2.5);      // a rest-to-rest quintic's peak acceleration is 5.77 d / T^2
    // position and heading as one 4-vector: from x0, at rest, to x1 with v1 and a1 after T
    using V4 = Eigen::Vector4d;
    auto v4 = [](const V3& a, double w) { return V4(a.x(), a.y(), a.z(), w); };
    const V4 x0 = v4(p0, b.psi - dpsi), D = v4(b.p, b.psi) - x0, vT = v4(b.v, b.psi_d) * T, aT = v4(b.a, b.psi_dd) * T * T;
    const V4 c3 = 10.0 * D - 4.0 * vT + 0.5 * aT, c4 = -15.0 * D + 7.0 * vT - aT, c5 = 6.0 * D - 3.0 * vT + 0.5 * aT;
    const int n = static_cast<int>(std::ceil(T / 0.01));
    std::vector<double> tb(n), sb(n);
    std::vector<FlatState> xb(n);
    for (int i = 0; i < n; ++i) {
        const double u = static_cast<double>(i) / n;
        const V4 q = x0 + u * u * u * (c3 + u * (c4 + u * c5));
        const V4 q1 = u * u * (3.0 * c3 + u * (4.0 * c4 + u * 5.0 * c5)) / T;
        const V4 q2 = u * (6.0 * c3 + u * (12.0 * c4 + u * 20.0 * c5)) / (T * T);
        const V4 q3 = (6.0 * c3 + u * (24.0 * c4 + u * 60.0 * c5)) / (T * T * T);
        const V4 q4 = (24.0 * c4 + u * 120.0 * c5) / (T * T * T * T);
        tb[i] = t1 - T + u * T;
        xb[i].p = q.head<3>(), xb[i].v = q1.head<3>(), xb[i].a = q2.head<3>(), xb[i].j = q3.head<3>(), xb[i].s = q4.head<3>();
        xb[i].psi = q[3], xb[i].psi_d = q1[3], xb[i].psi_dd = q2[3];
        if (b.has_att) {
            const FlatRef br = flat_ref(xb[i], V3::Zero());
            xb[i].has_att = true;
            xb[i].q = Eigen::Quaterniond(br.R).normalized();
            if (i > 0 && xb[i - 1].q.coeffs().dot(xb[i].q.coeffs()) < 0.0) xb[i].q.coeffs() = -xb[i].q.coeffs();
            xb[i].w_ref = br.w;
            xb[i].c_ref = br.c;
        }
    }
    if (b.has_att && n > 0 && xb.back().q.coeffs().dot(b.q.coeffs()) < 0.0) {
        for (auto& r : xb) r.q.coeffs() = -r.q.coeffs();
    }
    double s_next = s1;                        // the arc length runs up to the first row's
    V3 p_next = b.p;
    for (int i = n - 1; i >= 0; --i) {
        sb[i] = s_next - (p_next - xb[i].p).norm();
        s_next = sb[i], p_next = xb[i].p;
    }
    t.insert(t.begin(), tb.begin(), tb.end());
    s.insert(s.begin(), sb.begin(), sb.end());
    x.insert(x.begin(), xb.begin(), xb.end());
    return T;
}

double RefTable::project(const V3& p, double t_hint, double back, double fwd) const {
    const size_t lo = std::lower_bound(t.begin(), t.end(), t_hint - back) - t.begin();
    const size_t hi = std::min<size_t>(std::upper_bound(t.begin(), t.end(), t_hint + fwd) - t.begin(), t.size());
    size_t best = lo;
    double d_best = 1e300;
    for (size_t i = lo; i < hi; ++i) {
        const double d = (x[i].p - p).squaredNorm();
        if (d < d_best) d_best = d, best = i;
    }
    return t[best];
}

double throttle_for(double c, double u_hover, double n, double idle, double max_throttle) {
    return std::clamp(u_hover * std::pow(std::max(c, 0.0) / G, 1.0 / n), idle, max_throttle);
}

Se3Out Se3Tracker::step(double dt, const V3& p_meas, const V3& v_meas, const M3& R_meas, double u_hover) {
    Se3Out o;
    // latency compensation: the measured state flown forward through the model on the commands sent since
    V3 p = p_meas, v = v_meas;
    M3 R = R_meas;
    // exactly predict_s: the kept commands span up to one tick more, so the oldest counts for the part inside
    double over = -g.predict_s;
    for (const Cmd& k : sent) over += k.dt;
    for (size_t i = 0; i < sent.size(); ++i) {
        const Cmd& k = sent[i];
        const double kdt = i == 0 ? std::max(k.dt - std::max(over, 0.0), 0.0) : k.dt;
        const V3 fq_pred = (g.drag_kq != 0.0) ? V3(g.drag_kq * v.norm() * v) : V3::Zero();
        const V3 acc = G * V3::UnitZ() - k.c * R.col(2) - R * g.D.asDiagonal() * R.transpose() * v - fq_pred;
        p += kdt * v + 0.5 * kdt * kdt * acc;
        v += kdt * acc;
        const V3 th = k.w * kdt;
        R = R * Eigen::AngleAxisd(th.norm(), th.norm() > 0.0 ? V3(th.normalized()) : V3::UnitZ()).toRotationMatrix();
    }
    // the reference time: the clock, at most lead_s ahead of the projection, never backwards.
    // On a stationary dwell (same position across [t_proj, t_next + lead_s]), spatial projection has no
    // forward progress to measure, so advance on the clock (moving trajectories are unchanged bit for bit).
    t_proj = ref->project(p, t_proj, g.back_s, g.fwd_s);
    const double t_next = std::min(t_ref + dt, ref->duration());
    const V3 p_proj = ref->at(t_proj).p;
    const bool dwell = (ref->at(t_next).p - p_proj).squaredNorm() < 1e-10
                       && (ref->at(std::min(t_next + g.lead_s, ref->duration())).p - p_proj).squaredNorm() < 1e-10;
    if (dwell) {
        t_ref = t_next;
        t_proj = t_ref;
    } else {
        t_ref = std::max(t_ref, std::min(t_next, t_proj + g.lead_s));
    }
    o.t_ref = t_ref;
    o.t_proj = t_proj;
    o.done = t_ref >= ref->duration();

    // the part of the prediction that is the command's own delay puts the state ahead of the clock, where this tick's
    // command will act: its reference is that far ahead too (against the reference at t_ref such a drone reads
    // v x the delay ahead of its place, and is held back by it). The part that is the measurement's age only brings
    // the state up to now
    const double tp = t_ref + g.predict_act_s;
    const FlatState xe = ref->at(tp), xy = ref->at(tp + g.ff_lead_yaw_s);
    FlatState x = ref->at(tp + g.ff_lead_s);
    x.psi = xy.psi, x.psi_d = xy.psi_d, x.psi_dd = xy.psi_dd;
    if (g.face_target_ne) {
        const double dn = (*g.face_target_ne)[0] - p.x(), de = (*g.face_target_ne)[1] - p.y();
        if (std::hypot(dn, de) >= 1.0) {
            x.psi = std::atan2(de, dn);
            x.psi_d = 0.0;
            x.psi_dd = 0.0;
        }
    }
    o.yaw_ref = x.psi;
    const FlatRef fr = x.has_att
                           ? FlatRef{x.q.toRotationMatrix(), x.c_ref, 0.0, x.w_ref, V3::Zero()}
                           : (g.allow_inverted ? flat_ref_continuous(x, g.D, R, G, g.drag_kq, g.c_min_inv)
                                               : flat_ref(x, g.D, G, g.drag_kq));

    // position loop with Goodarzi's saturated integral
    o.e_x = p - xe.p;
    o.e_v = v - xe.v;
    const V3 ex = limited(o.e_x, g.e_x_max), ev = limited(o.e_v, g.e_v_max);
    e_i = (e_i + dt * (ev + g.c1 * ex)).cwiseMax(-g.sigma).cwiseMin(g.sigma);
    o.a_int = -g.ki.cwiseProduct(e_i);
    o.a_fb = -g.kp.cwiseProduct(ex) - g.kv.cwiseProduct(ev) + o.a_int;

    const V3 fq_x = (g.drag_kq != 0.0) ? V3(g.drag_kq * x.v.norm() * x.v) : V3::Zero();
    const V3 F_raw = G * V3::UnitZ() - x.a - o.a_fb - fr.R * g.D.asDiagonal() * fr.R.transpose() * x.v - fq_x;
    const FlatState xt = ref->at(tp + g.ff_lead_thrust_s);
    const V3 fq_t = (g.drag_kq != 0.0) ? V3(g.drag_kq * xt.v.norm() * xt.v) : V3::Zero();
    const V3 Ft_raw = G * V3::UnitZ() - xt.a - o.a_fb - fr.R * g.D.asDiagonal() * fr.R.transpose() * xt.v - fq_t;

    const bool full_so3 = g.allow_inverted || g.tilt_prioritized || x.has_att;
    if (!full_so3) {
        // Legacy upright Lee geometric tracker (bit-for-bit identical to flown stack)
        const V3 F = within_tilt(F_raw, g.tilt_max);
        const V3 b3 = F.normalized();
        const V3 yC(-std::sin(x.psi), std::cos(x.psi), 0.0);
        const V3 xB = yC.cross(b3).normalized();
        o.R_des.col(0) = xB;
        o.R_des.col(1) = b3.cross(xB);
        o.R_des.col(2) = b3;

        const V3 Ft = within_tilt(Ft_raw, g.tilt_max);
        o.c_cmd = Ft.dot(R.col(2));
        o.throttle = throttle_for(o.c_cmd, u_hover, g.thrust_exp, g.idle, g.max_throttle);

        const V3 e_R = 0.5 * vee(o.R_des.transpose() * R - R.transpose() * o.R_des);
        o.w_des = R.transpose() * o.R_des * fr.w - V3(g.kR, g.kR, g.kR_yaw).cwiseProduct(e_R);
        o.w_des = o.w_des.cwiseMax(-g.w_max).cwiseMin(g.w_max);
    } else {
        // Full SO(3) tilt-prioritized quaternion attitude control (Brescianini & D'Andrea 2018):
        // globally singularity-free through 90 deg and 180 deg inverted Split-S / barrel rolls.
        const V3 b3_ref = fr.R.col(2).normalized();
        const double c_dir = std::max(g.c_min_inv, g.c_dir_floor);
        const V3 F = g.allow_inverted ? within_ref_cone(F_raw, b3_ref, c_dir, g.tilt_dev_max)
                                      : within_tilt(F_raw, g.tilt_max);
        const V3 b3 = F.normalized();
        const Eigen::Quaterniond q_ref = x.has_att ? x.q : Eigen::Quaterniond(fr.R).normalized();
        const Eigen::Quaterniond q_des = (align_vectors(b3_ref, b3) * q_ref).normalized();
        o.R_des = q_des.toRotationMatrix();

        if (g.allow_inverted) {
            // Exact minimum-norm collective thrust along the current body thrust axis (Lee 2010 eq. 15):
            // argmin_{c >= c_min} ||Ft_raw - c * R.col(2)||^2 = max(Ft_raw.dot(R.col(2)), c_min).
            // Never fires thrust against Ft_raw when antipodal (floors cleanly to c_min_inv), while
            // delivering full braking authority as soon as R.col(2) tilts toward Ft_raw.
            o.c_cmd = std::max(Ft_raw.dot(R.col(2)), g.c_min_inv);
        } else {
            const V3 Ft = within_tilt(Ft_raw, g.tilt_max);
            o.c_cmd = Ft.dot(R.col(2));
        }
        o.throttle = throttle_for(o.c_cmd, u_hover, g.thrust_exp, g.idle, g.max_throttle);

        // q_e = q_meas^-1 * q_des in body FRD (shortest arc: q_e.w >= 0)
        const Eigen::Quaterniond q_meas(R);
        Eigen::Quaterniond qe = (q_meas.conjugate() * q_des).normalized();
        if (qe.w() < 0.0) qe.coeffs() = -qe.coeffs();
        const double qw = qe.w(), qx = qe.x(), qy = qe.y(), qz = qe.z();
        const double nwz = std::hypot(qw, qz);
        V3 w_fb;
        if (nwz > 1e-6) {
            const double inv = 1.0 / nwz;
            const double rx = (qw * qx - qy * qz) * inv;
            const double ry = (qw * qy + qx * qz) * inv;
            const double yz = qz * inv;  // qw >= 0 => sgn(qw) = +1
            w_fb = V3(2.0 * g.kR * rx, 2.0 * g.kR * ry, 2.0 * g.kR_yaw * yz);
        } else {
            // 180 deg inverted error: full thrust-alignment rate around (qx, qy, 0)
            w_fb = V3(2.0 * g.kR * qx, 2.0 * g.kR * qy, 0.0);
        }
        o.w_des = R.transpose() * o.R_des * fr.w + w_fb;
        o.w_des = o.w_des.cwiseMax(-g.w_max).cwiseMin(g.w_max);
    }
    const double tr_err = std::clamp(0.5 * ((o.R_des.transpose() * R).trace() - 1.0), -1.0, 1.0);
    o.att_err_rad = std::acos(tr_err);

    // ANGLE: the desired attitude's ZYX roll and pitch (FRD)
    o.roll_des = std::atan2(o.R_des(2, 1), o.R_des(2, 2));
    o.pitch_des = -std::asin(std::clamp(o.R_des(2, 0), -1.0, 1.0));

    if (g.predict_s > 0.0) {
        sent.push_back({dt, o.c_cmd, o.w_des});
        double span = 0.0;
        for (const Cmd& k : sent) span += k.dt;
        while (!sent.empty() && span - sent.front().dt >= g.predict_s - 1e-9) span -= sent.front().dt, sent.erase(sent.begin());
    }
    return o;
}

}  // namespace traj
