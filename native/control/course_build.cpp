// course_build.cpp -- see course_build.hpp.
#include "course_build.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace ctl {

namespace {

double norm(const V3& a) { return std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]); }

// round(x, 3): the correctly rounded three-decimal text, read back
double round3(double x) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.3f", x);
    return std::strtod(buf, nullptr);
}

}  // namespace

BuiltCourse build_course(const RaceTables& race, const V3& hover, double stop_past_m, const std::string& stop_after_gate,
                         int samples, double min_approach_m, double run_out_m) {
    if (race.pts.empty() || race.knots.empty()) throw std::invalid_argument("course: an empty race path");
    const V3 p1 = race.pts[0], T1 = race.T[0], dT1 = race.dT[0];
    const V3 chord{p1[0] - hover[0], p1[1] - hover[1], p1[2] - hover[2]};
    const double L = norm(chord);
    if (L < min_approach_m) {
        char buf[200];
        std::snprintf(buf, sizeof buf, "hover point is %.2f m from the first knot; need at least %g m of approach", L,
                      min_approach_m);
        throw std::invalid_argument(buf);
    }
    // Start tangent: level, toward the first knot; end: the race path's own tangent and
    // curvature. Parameter t in [0, L] with |dp/dt| ~ 1.
    V3 t0{chord[0], chord[1], 0.0};
    const double n0 = std::max(norm(t0), 1e-9);
    t0 = {t0[0] / n0, t0[1] / n0, 0.0};

    const size_t n = static_cast<size_t>(samples);
    std::vector<V3> pts(n), d(n);
    for (size_t i = 0; i < n; ++i) {
        // np.linspace(0, L, samples)
        const double t = i + 1 == n ? L : static_cast<double>(i) * (L / static_cast<double>(samples - 1));
        const double u = t / L, u2 = u * u, u3 = u2 * u, u4 = u3 * u, u5 = u4 * u;
        // the quintic Hermite basis: p(0), p'(0), p''(0) = 0, p(L), p'(L), p''(L)
        const double h00 = 1 - 10 * u3 + 15 * u4 - 6 * u5, h10 = u - 6 * u3 + 8 * u4 - 3 * u5;
        const double h01 = 10 * u3 - 15 * u4 + 6 * u5, h11 = -4 * u3 + 7 * u4 - 3 * u5, h21 = 0.5 * u3 - u4 + 0.5 * u5;
        const double g00 = -30 * u2 + 60 * u3 - 30 * u4, g10 = 1 - 18 * u2 + 32 * u3 - 15 * u4;
        const double g01 = 30 * u2 - 60 * u3 + 30 * u4, g11 = -12 * u2 + 28 * u3 - 15 * u4, g21 = 1.5 * u2 - 4 * u3 + 2.5 * u4;
        for (int k = 0; k < 3; ++k) {
            pts[i][k] = h00 * hover[k] + h10 * L * t0[k] + h01 * p1[k] + h11 * L * T1[k] + h21 * L * L * dT1[k];
            d[i][k] = (g00 * hover[k] + g10 * L * t0[k] + g01 * p1[k] + g11 * L * T1[k] + g21 * L * L * dT1[k]) / L;
        }
    }
    std::vector<double> s(n, 0.0);
    for (size_t i = 1; i < n; ++i)
        s[i] = s[i - 1] + norm({pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1], pts[i][2] - pts[i - 1][2]});
    std::vector<V3> T(n), dT(n);
    for (size_t i = 0; i < n; ++i) {
        const double m = std::max(norm(d[i]), 1e-9);
        T[i] = {d[i][0] / m, d[i][1] / m, d[i][2] / m};
    }
    // np.gradient (unit spacing): central inside, one-sided at the ends
    auto grad = [n](const std::vector<double>& f, size_t i) {
        if (i == 0) return f[1] - f[0];
        if (i + 1 == n) return f[n - 1] - f[n - 2];
        return (f[i + 1] - f[i - 1]) / 2.0;
    };
    for (size_t i = 0; i < n; ++i) {
        const double ds = std::max(grad(s, i), 1e-9);
        for (int k = 0; k < 3; ++k) {
            double g;
            if (i == 0) g = T[1][k] - T[0][k];
            else if (i + 1 == n) g = T[n - 1][k] - T[n - 2][k];
            else g = (T[i + 1][k] - T[i - 1][k]) / 2.0;
            dT[i][k] = g / ds;
        }
    }

    BuiltCourse out;
    CoursePath& cp = out.path;
    cp.s_race0 = s[n - 1];
    out.approach_length = cp.s_race0;
    // concatenate: drop the approach's last sample (it is the race's first)
    cp.pts.assign(pts.begin(), pts.end() - 1);
    cp.T.assign(T.begin(), T.end() - 1);
    cp.dT.assign(dT.begin(), dT.end() - 1);
    cp.s.assign(s.begin(), s.end() - 1);
    cp.pts.insert(cp.pts.end(), race.pts.begin(), race.pts.end());
    cp.T.insert(cp.T.end(), race.T.begin(), race.T.end());
    cp.dT.insert(cp.dT.end(), race.dT.begin(), race.dT.end());
    for (double x : race.s) cp.s.push_back(x + cp.s_race0);
    cp.kappa.resize(cp.dT.size());
    for (size_t i = 0; i < cp.dT.size(); ++i) cp.kappa[i] = norm(cp.dT[i]);
    cp.length = cp.s.back();
    for (double x : race.s_knot) out.s_knot.push_back(x + cp.s_race0);
    for (size_t i = 0; i < race.knots.size(); ++i) {
        if (race.knots[i].gate_id < 0) continue;
        out.s_gate[race.knots[i].name] = out.s_knot[i];
        out.s_of_gate_id[race.knots[i].gate_id] = out.s_knot[i];
    }
    if (!stop_after_gate.empty() && !out.s_gate.count(stop_after_gate))
        throw std::invalid_argument("stop_after_gate '" + stop_after_gate + "' is not a gate knot");
    // THE stop station: past a named gate knot, or past the last one, never past the end
    double s_end = std::min(cp.length, out.s_knot[race.knots.size() - 1] + run_out_m);
    if (!stop_after_gate.empty()) s_end = std::min(s_end, out.s_gate[stop_after_gate] + stop_past_m);
    cp.s_end = s_end;
    return out;
}

CourseProgress build_progress(const BuiltCourse& course, const std::vector<MapCrossing>& gates) {
    CourseProgress pr;
    pr.n_cross = static_cast<long>(gates.size());
    std::vector<V3> keys;
    for (const MapCrossing& g : gates) {
        auto it = course.s_of_gate_id.find(g.gate_id);
        if (it == course.s_of_gate_id.end())
            throw std::invalid_argument("course progress: the map's crossing " + std::to_string(g.gate_id) + " is not a knot");
        pr.s_cross.push_back(it->second);
        pr.lap_of.push_back(g.lap);
        pr.label_of.push_back(g.lap_gate);
        const V3 key{round3(g.centre[0]), round3(g.centre[1]), round3(g.centre[2])};
        long idx = -1;
        for (size_t k = 0; k < keys.size(); ++k)
            if (keys[k] == key) idx = static_cast<long>(k);
        if (idx < 0) {
            idx = static_cast<long>(keys.size());
            keys.push_back(key);
            pr.pos_of_open.push_back(key);
            const double m = std::max(norm(g.axis), 1e-9);
            pr.axis_of_open.push_back({g.axis[0] / m, g.axis[1] / m, g.axis[2] / m});
        }
        pr.opening_of.push_back(idx);
    }
    pr.n_open = static_cast<long>(pr.pos_of_open.size());
    for (size_t k = 1; k < pr.s_cross.size(); ++k)
        if (!(pr.s_cross[k] > pr.s_cross[k - 1])) throw std::invalid_argument("crossing stations must increase");
    pr.init();
    return pr;
}

}  // namespace ctl
