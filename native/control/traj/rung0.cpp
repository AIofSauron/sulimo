#include "control/traj/rung0.hpp"

#include <algorithm>
#include <cmath>
#include <deque>
#include <vector>

namespace traj {

FlightResult fly(const RefTable& ref, const Se3Gains& g, const PlantCase& pc) {
    using V3 = Eigen::Vector3d;
    using M3 = Eigen::Matrix3d;
    const double G = 9.80665, dt = 0.001, u_hover = 0.215;
    auto hat = [](const V3& w) { M3 m; m << 0, -w.z(), w.y(), w.z(), 0, -w.x(), -w.y(), w.x(), 0; return m; };
    Se3Tracker trk;
    trk.ref = &ref;
    trk.g = g;
    trk.reset();
    const FlatState x0 = ref.x.front();
    V3 p = x0.p + pc.start_off, v = x0.v, w = V3::Zero();
    M3 R = x0.has_att ? x0.q.toRotationMatrix() : flat_ref(x0, g.D, G, g.drag_kq).R;
    double c = G, u_cmd = u_hover, e2 = 0.0, t_true = ref.t.front();   // t_true: the true position's own projection
    int n_e = 0;
    V3 w_cmd = V3::Zero();
    double roll_des = 0.0, pitch_des = 0.0;
    struct Cmd { double t; V3 w; double roll, pitch, u; };
    std::deque<Cmd> sent;
    struct Snap { V3 p, v; M3 R; };
    std::vector<Snap> hist;
    const int lag = static_cast<int>(std::round(pc.latency_s / dt));
    const int every = std::max(1, static_cast<int>(std::round(pc.ctl_dt / dt)));
    FlightResult fr;
    const int n = static_cast<int>((ref.duration() - ref.t.front() + pc.settle_s) / dt);
    for (int k = 0; k < n; ++k) {
        const double t = k * dt;
        hist.push_back({p, v, R});
        if (k % every == 0) {
            const Snap& s = hist[std::max(0, static_cast<int>(hist.size()) - 1 - lag)];
            const Se3Out o = trk.step(every * dt, s.p, s.v, s.R, u_hover);
            sent.push_back({t + pc.cmd_delay_s, o.w_des, std::clamp(o.roll_des, -pc.level_limit, pc.level_limit),
                            std::clamp(o.pitch_des, -pc.level_limit, pc.level_limit), o.throttle});
            fr.a_fb_max = std::max(fr.a_fb_max, o.a_fb.norm());
            fr.w_max = std::max(fr.w_max, o.w_des.cwiseAbs().maxCoeff());
            // off the path: the TRUE position against the nearest point of the table (what clears a gate)
            t_true = ref.project(p, t_true, 0.5, 1.5);
            const double e = (p - ref.at(t_true).p).norm();
            fr.e_max = std::max(fr.e_max, e);
            if (!fr.completed) e2 += e * e, ++n_e;
            if (o.done && !fr.completed) fr.completed = true, fr.t_end = t;
        }
        while (!sent.empty() && sent.front().t <= t + 1e-9) {
            w_cmd = sent.front().w, roll_des = sent.front().roll, pitch_des = sent.front().pitch, u_cmd = sent.front().u;
            sent.pop_front();
        }
        const bool wind = pc.wind_t >= 0.0 && t >= pc.wind_t && t < pc.wind_t + pc.wind_s;
        V3 w_sp = w_cmd;
        if (pc.angle) {
            w_sp.x() = pc.level_gain * (roll_des - std::atan2(R(2, 1), R(2, 2)));
            w_sp.y() = pc.level_gain * (pitch_des + std::asin(std::clamp(R(2, 0), -1.0, 1.0)));
        }
        double c_target = pc.thrust_gain * G * std::pow(u_cmd / u_hover, 2.0);
        if (pc.c_floor > 0.0) {
            const double floor_eff = pc.c_floor + pc.airmode_rate_gain * w_sp.head<2>().norm();
            c_target = std::max(c_target, floor_eff);
        }
        c += dt / pc.tau_thrust * (c_target - c);
        w += dt / pc.tau_rate * (w_sp - w);
        const V3 fq_p = (pc.drag_kq_plant != 0.0) ? V3(pc.drag_kq_plant * v.norm() * v) : V3::Zero();
        const V3 acc = G * V3::UnitZ() - c * R.col(2) - R * pc.D_plant.asDiagonal() * R.transpose() * v - fq_p - (wind ? pc.wind_k : 0.0) * v;
        p += dt * v + 0.5 * dt * dt * acc;
        v += dt * acc;
        R = R * (M3::Identity() + hat(w * dt) + 0.5 * hat(w * dt) * hat(w * dt));
        const Eigen::JacobiSVD<M3> svd(R, Eigen::ComputeFullU | Eigen::ComputeFullV);
        R = svd.matrixU() * svd.matrixV().transpose();
        fr.tilt_max = std::max(fr.tilt_max, std::acos(std::clamp(R(2, 2), -1.0, 1.0)));
    }
    fr.e_end = (p - ref.x.back().p).norm();
    fr.e_rms = n_e ? std::sqrt(e2 / n_e) : 0.0;
    return fr;
}

}  // namespace traj
