// gen_traj -- the course's timed reference, offline: keyframes in (tools/traj/keyframes.py), a sampled
// table and a report out. The numbers it is flown with are its arguments; every default is marked with
// where it comes from.
//
//   gen_traj KEYFRAMES OUT.csv [--tilt-deg 45] [--c-min-g 0.3] [--c-max-g 2.0] [--rate 4.0] [--v-max 12]
//            [--margin 0.15] [--drag 0.243 0.243 0] [--radius 0.27] [--floor 0.4] [--iters 60]
//
// The table: t, s (arc length), p, v, a, j, snap (NED, 3 each), psi, psi_d, psi_dd at 10 ms.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

#include "control/traj/course_traj.hpp"

using namespace traj;

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: gen_traj KEYFRAMES OUT.csv [options]\n");
        return 2;
    }
    const double G = 9.80665, DEG = M_PI / 180.0;
    Limits lim;
    lim.tilt_max = 45.0 * DEG;       // estimate: inside Betaflight's 55 deg level_limit (Gollum's dump), not flown
    lim.c_min = 0.3 * G;             // estimate: keeps the rotors well above idle
    lim.c_max = 2.0 * G;             // estimate: the thrust ceiling is not measured (SIM_PLAN B5); ~4-6 g is the prior
    lim.rate_max = 4.0;              // rad/s per axis, estimate: well inside Betaflight's rate curve
    lim.v_max = 12.0;                // m/s, a perception stand-in until the vision speed limit is measured
    lim.margin = 0.15;
    lim.D = Eigen::Vector3d(0.243, 0.243, 0.0);   // measured: Neel's fit of Gollum's flights 0123-0185 (unvalidated)
    double radius = 0.27, floor_min = 0.4;        // the prop circle (8" on 0.18 m arms); floor clearance
    int iters = 60, seg_iters = 60;
    bool per_seg = false, full_att = false, reatt = false;
    double yaw_blend_rate = 6.0;
    for (int i = 3; i < argc; ++i) {
        auto num = [&]() { return std::stod(argv[++i]); };
        if (!std::strcmp(argv[i], "--tilt-deg")) lim.tilt_max = num() * DEG;
        else if (!std::strcmp(argv[i], "--c-min-g")) lim.c_min = num() * G;
        else if (!std::strcmp(argv[i], "--c-max-g")) lim.c_max = num() * G;
        else if (!std::strcmp(argv[i], "--rate")) lim.rate_max = num();
        else if (!std::strcmp(argv[i], "--v-max")) lim.v_max = num();
        else if (!std::strcmp(argv[i], "--margin")) lim.margin = num();
        else if (!std::strcmp(argv[i], "--drag")) { lim.D.x() = num(); lim.D.y() = num(); lim.D.z() = num(); }
        else if (!std::strcmp(argv[i], "--drag-kq")) lim.drag_kq = num();
        else if (!std::strcmp(argv[i], "--allow-inverted")) { lim.allow_inverted = true; full_att = true; }
        else if (!std::strcmp(argv[i], "--full-att")) full_att = true;
        else if (!std::strcmp(argv[i], "--reatt")) { reatt = true; full_att = true; }
        else if (!std::strcmp(argv[i], "--yaw-blend-rate")) yaw_blend_rate = num();
        else if (!std::strcmp(argv[i], "--radius")) radius = num();
        else if (!std::strcmp(argv[i], "--floor")) floor_min = num();
        else if (!std::strcmp(argv[i], "--iters")) iters = static_cast<int>(num());
        else if (!std::strcmp(argv[i], "--per-seg")) per_seg = true;
        else if (!std::strcmp(argv[i], "--seg-iters")) seg_iters = static_cast<int>(num());
        else throw std::invalid_argument(std::string("gen_traj: unknown option ") + argv[i]);
    }
    if (reatt) {
        // Re-attach singularity-free 28-col full-attitude quaternions + rates onto a yaw-planned 20/28-col CSV
        std::ifstream in(argv[1]);
        if (!in) throw std::runtime_error(std::string("gen_traj --reatt: cannot open ") + argv[1]);
        std::string line;
        std::getline(in, line);
        std::vector<double> ts, ss;
        std::vector<FlatState> rows;
        while (std::getline(in, line)) {
            if (line.empty()) continue;
            std::istringstream ls(line);
            std::vector<double> c;
            for (std::string tok; std::getline(ls, tok, ',');) c.push_back(std::stod(tok));
            if (c.size() < 20) throw std::runtime_error("gen_traj --reatt: expected >= 20 columns");
            FlatState f;
            f.p = {c[2], c[3], c[4]};
            f.v = {c[5], c[6], c[7]};
            f.a = {c[8], c[9], c[10]};
            f.j = {c[11], c[12], c[13]};
            f.s = {c[14], c[15], c[16]};
            f.psi = c[17]; f.psi_d = c[18]; f.psi_dd = c[19];
            ts.push_back(c[0]); ss.push_back(c[1]); rows.push_back(f);
        }
        const double dt = ts.size() >= 2 ? (ts[1] - ts[0]) : 0.01;
        rows = build_full_attitude(std::move(rows), lim.D, lim.drag_kq, dt, lim.c_min, yaw_blend_rate);
        std::ofstream out(argv[2]);
        out << "t,s,pn,pe,pd,vn,ve,vd,an,ae,ad,jn,je,jd,sn,se,sd,psi,psi_d,psi_dd,qw,qx,qy,qz,wx,wy,wz,c_ref\n";
        out.precision(10);
        double max_tilt = 0.0, max_w = 0.0, max_c = 0.0, min_c = 1e300;
        for (size_t k = 0; k < rows.size(); ++k) {
            const FlatState& f = rows[k];
            const Eigen::Matrix3d R = f.q.toRotationMatrix();
            max_tilt = std::max(max_tilt, std::acos(std::clamp(R(2, 2), -1.0, 1.0)));
            max_w = std::max(max_w, f.w_ref.cwiseAbs().maxCoeff());
            max_c = std::max(max_c, f.c_ref);
            min_c = std::min(min_c, f.c_ref);
            out << ts[k] << ',' << ss[k];
            for (const Eigen::Vector3d* q : {&f.p, &f.v, &f.a, &f.j, &f.s}) out << ',' << q->x() << ',' << q->y() << ',' << q->z();
            out << ',' << f.psi << ',' << f.psi_d << ',' << f.psi_dd
                << ',' << f.q.w() << ',' << f.q.x() << ',' << f.q.y() << ',' << f.q.z()
                << ',' << f.w_ref.x() << ',' << f.w_ref.y() << ',' << f.w_ref.z() << ',' << f.c_ref << '\n';
        }
        std::printf("reatt %zu rows -> %s; peaks: tilt %.1f deg, thrust %.2f-%.2f g, rate %.2f rad/s\n",
                    rows.size(), argv[2], max_tilt / DEG, min_c / G, max_c / G, max_w);
        return 0;
    }

    std::vector<Keyframe> kf;
    std::vector<Gate> gates;
    std::ifstream in(argv[1]);
    for (std::string line; std::getline(in, line);) {
        std::istringstream ls(line);
        std::string tag;
        ls >> tag;
        if (tag == "kf") {
            Keyframe k;
            int fixed;
            ls >> k.p.x() >> k.p.y() >> k.p.z() >> k.psi >> fixed;
            k.psi_fixed = fixed != 0;
            kf.push_back(k);
        } else if (tag == "gate") {
            Gate g;
            ls >> g.label >> g.centre.x() >> g.centre.y() >> g.centre.z() >> g.axis.x() >> g.axis.y() >> g.axis.z();
            gates.push_back(g);
        }
    }
    if (kf.size() < 2) throw std::runtime_error("gen_traj: fewer than two keyframes read");

    // first guess along the chords (Richter: start conservative)
    std::vector<double> T;
    const double init_v = per_seg ? 5.0 : 2.0, min_t = per_seg ? 0.15 : 0.2;
    for (size_t i = 0; i + 1 < kf.size(); ++i) T.push_back(std::max(min_t, (kf[i + 1].p - kf[i].p).norm() / init_v));

    Trajectory tr;
    Clearance cl;
    double alpha = 1.0;
    for (int repair = 0;; ++repair) {
        if (per_seg) {
            T = optimise_per_segment(kf, T, lim, seg_iters);
            tr = scale_to_limits(kf, T, lim, &alpha);
            for (double& t : T) t *= alpha;
        } else {
            T = optimise_ratios(kf, T, iters);
            tr = scale_to_limits(kf, T, lim, &alpha);
            for (double& t : T) t *= alpha;
        }
        cl = clearance(tr, gates, GateFrame{}, radius, floor_min, 0.005);
        std::printf("pass %d: %zu keyframes, %.2f s, clearance %+.3f m at t %.2f (%s)\n", repair, kf.size(), tr.duration(),
                    cl.margin_m, cl.t, cl.where.c_str());
        if (cl.margin_m >= 0.0) break;
        if (repair == 10) {
            std::fprintf(stderr, "gen_traj: still hitting %s after 10 repairs\n", cl.where.c_str());
            return 1;
        }
        // split the segment that hits at its keyframes' midpoint (Richter sec. 3.5), heading free there
        size_t i = 0;
        for (double t = cl.t; i + 1 < T.size() && t > T[i]; ++i) t -= T[i];
        kf.insert(kf.begin() + i + 1, Keyframe{(kf[i].p + kf[i + 1].p) / 2.0, (kf[i].psi + kf[i + 1].psi) / 2.0, false});
        T[i] /= 2.0;
        T.insert(T.begin() + i + 1, T[i]);
    }

    const Peaks pk = peaks(tr, lim.D, 0.005, lim.drag_kq, lim.allow_inverted);
    std::printf("duration %.2f s; peaks: speed %.2f m/s, tilt %.1f deg, thrust %.2f-%.2f g, rate %.2f rad/s\n", tr.duration(), pk.v,
                pk.tilt / DEG, pk.c_min / G, pk.c_max / G, pk.rate);

    std::ofstream out(argv[2]);
    if (full_att) {
        out << "t,s,pn,pe,pd,vn,ve,vd,an,ae,ad,jn,je,jd,sn,se,sd,psi,psi_d,psi_dd,qw,qx,qy,qz,wx,wy,wz,c_ref\n";
    } else {
        out << "t,s,pn,pe,pd,vn,ve,vd,an,ae,ad,jn,je,jd,sn,se,sd,psi,psi_d,psi_dd\n";
    }
    out.precision(10);
    const double dt = 0.01;
    double s = 0.0, v_prev = 0.0;
    if (full_att) {
        const auto rows = sample_full_attitude(tr, lim.D, lim.drag_kq, dt, lim.c_min);
        for (size_t k = 0; k < rows.size(); ++k) {
            const FlatState& f = rows[k];
            const double v = f.v.norm();
            if (k) s += 0.5 * (v + v_prev) * dt;
            v_prev = v;
            out << k * dt << ',' << s;
            for (const Eigen::Vector3d* q : {&f.p, &f.v, &f.a, &f.j, &f.s}) out << ',' << q->x() << ',' << q->y() << ',' << q->z();
            out << ',' << f.psi << ',' << f.psi_d << ',' << f.psi_dd
                << ',' << f.q.w() << ',' << f.q.x() << ',' << f.q.y() << ',' << f.q.z()
                << ',' << f.w_ref.x() << ',' << f.w_ref.y() << ',' << f.w_ref.z() << ',' << f.c_ref << '\n';
        }
    } else {
        for (int k = 0; k * dt <= tr.duration() + 1e-9; ++k) {
            const FlatState f = tr.at(k * dt);
            const double v = f.v.norm();
            if (k) s += 0.5 * (v + v_prev) * dt;
            v_prev = v;
            out << k * dt << ',' << s;
            for (const Eigen::Vector3d* q : {&f.p, &f.v, &f.a, &f.j, &f.s}) out << ',' << q->x() << ',' << q->y() << ',' << q->z();
            out << ',' << f.psi << ',' << f.psi_d << ',' << f.psi_dd << '\n';
        }
    }
    std::printf("arc length %.1f m; table %s\n", s, argv[2]);
    return 0;
}
