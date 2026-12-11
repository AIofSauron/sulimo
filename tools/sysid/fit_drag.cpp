// fit_drag -- the rotor drag's D (docs/architecture/simulator.md §3.4, §6) from recorded flights.
//
//   fit_drag --flightlogs DIR --runs 0101,0105,... [--drone gollum] [--min-speed 1.0] [--out FIT.csv]
//
// In the body frame the rotors' thrust has no x or y component, so the accelerometer's x and y read
// the drag (and the body's, quadratic and small below ~3 m/s) and nothing else: f_bx = -d_x v_bx,
// f_by = -d_y v_by at the hover's rotor speed (Faessler, Franchi & Scaramuzza 2018). Per run, over
// TAKEOFF..COURSE: the FC's accelerometer (csv/fc_imu.csv, 512 counts a g, board x forward y left z up
// -> FRD) against the ESKF's velocity (csv/est.csv, NED) turned into the body by its attitude, both
// low-passed at 2 Hz (the ESKF's velocity is no faster). Least squares with an intercept, f = c - d v
// per run and axis: the intercept takes the accelerometer's bias and the board's tilt on the frame
// (the ESKF's own bias estimate is not used: in long steady flight it can take up the drag itself).
// Runs are weighted by what they inform (samples x the variance of the speed); the uncertainty is a
// jackknife over runs -- runs, not samples, are independent. --min-speed: a run whose fastest is
// below it is left out (nothing to fit).
//
// Built by hand: g++ -O2 -std=c++17 -idirafter native/third_party/eigen3 tools/sysid/fit_drag.cpp -o ~/bf_sitl/fit_drag
#include <cmath>
#include <cstdio>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include <Eigen/Dense>
#include <Eigen/Geometry>

#include "logs.hpp"

using aigp::sysid::at;
using aigp::sysid::read_csv;
using aigp::sysid::Table;

namespace {

constexpr double G = 9.80665, DEG = 3.14159265358979323846 / 180.0;

// a first-order low-pass at fc over irregular samples (forward and back: no lag)
std::vector<double> lowpass(const std::vector<double>& t, const std::vector<double>& x, double fc) {
    std::vector<double> y(x);
    for (int pass = 0; pass < 2; ++pass) {
        const long n = static_cast<long>(y.size());
        for (long i = 1; i < n; ++i) {
            const long k = pass == 0 ? i : n - 1 - i, km = pass == 0 ? i - 1 : n - i;
            const double dt = std::fabs(t[k] - t[km]), a = 1.0 - std::exp(-2.0 * 3.14159265358979323846 * fc * dt);
            if (std::isfinite(y[k]) && std::isfinite(y[km])) y[k] = y[km] + a * (y[k] - y[km]);
        }
    }
    return y;
}

// the sums of a straight-line fit f = c - d v
struct Line {
    double n = 0, v = 0, f = 0, vv = 0, fv = 0;
    void add(double vi, double fi) { n += 1, v += vi, f += fi, vv += vi * vi, fv += fi * vi; }
    double sxx() const { return vv - v * v / n; }                 // n x the speed's variance
    double d() const { return -(fv - v * f / n) / sxx(); }
};

// the information-weighted mean of per-run values, and its jackknife standard error over runs
std::pair<double, double> weighted(const std::vector<double>& x, const std::vector<double>& w) {
    auto mean_without = [&](size_t skip) {
        double sw = 0, sx = 0;
        for (size_t i = 0; i < x.size(); ++i)
            if (i != skip) sw += w[i], sx += w[i] * x[i];
        return sx / sw;
    };
    const double m = mean_without(x.size());
    if (x.size() < 2) return {m, NAN};
    double s2 = 0;
    for (size_t i = 0; i < x.size(); ++i) s2 += std::pow(mean_without(i) - m, 2);
    return {m, std::sqrt(s2 * (x.size() - 1) / x.size())};
}

}  // namespace

int main(int argc, char** argv) {
    std::map<std::string, std::string> a{{"--flightlogs", ""}, {"--runs", ""}, {"--drone", "gollum"}, {"--min-speed", "1.0"}, {"--out", ""}};
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!a.count(argv[i])) {
            std::cerr << "fit_drag: unknown option " << argv[i] << "\n";
            return 2;
        }
        a[argv[i]] = argv[i + 1];
    }
    if (a["--flightlogs"].empty() || a["--runs"].empty()) {
        std::cerr << "fit_drag: --flightlogs DIR --runs 0101,0105,...\n";
        return 2;
    }
    const double vmin = std::stod(a["--min-speed"]);
    std::vector<std::string> runs;
    std::stringstream rs(a["--runs"]);
    for (std::string r; std::getline(rs, r, ',');) runs.push_back(r);

    std::FILE* out = a["--out"].empty() ? nullptr : std::fopen(a["--out"].c_str(), "w");
    if (out) std::fprintf(out, "run,samples,d_x,d_y,max_speed\n");
    std::vector<double> dxs, dys, wxs, wys;
    long total = 0;
    for (const std::string& run : runs) {
        // the run's folder: <flightlogs>/<drone>/<run>_*
        std::string dir;
        for (const char* suffix : {"_auto", "_manual", "_manual_flight"}) {
            const std::string d = a["--flightlogs"] + "/" + a["--drone"] + "/" + run + suffix;
            if (std::ifstream(d + "/csv/est.csv").good()) {
                dir = d;
                break;
            }
        }
        if (dir.empty()) {
            std::fprintf(stderr, "fit_drag: %s has no csv/est.csv, skipped\n", run.c_str());
            continue;
        }
        const Table imu = read_csv(dir + "/csv/fc_imu.csv"), est = read_csv(dir + "/csv/est.csv"), cmd = read_csv(dir + "/csv/cmd.csv");
        // the window: TAKEOFF..COURSE (the stack flying, airborne)
        double t0 = 1e30, t1 = -1e30;
        for (size_t i = 0; i < cmd.rows; ++i) {
            const std::string& ph = cmd.str("phase")[i];
            if (ph == "TAKEOFF" || ph == "HOVER" || ph == "COURSE") {
                t0 = std::min(t0, cmd.col("t_mono_s")[i]);
                t1 = std::max(t1, cmd.col("t_mono_s")[i]);
            }
        }
        if (t1 <= t0) continue;
        t0 += 2.0;   // past the liftoff
        const std::vector<double>& ti = imu.col("t_mono_s");
        const std::vector<double> ax = lowpass(ti, imu.col("ax"), 2.0), ay = lowpass(ti, imu.col("ay"), 2.0);
        const std::vector<double>& te = est.col("t_mono_s");
        const std::vector<double> vx = lowpass(te, est.col("vx"), 2.0), vy = lowpass(te, est.col("vy"), 2.0), vz = lowpass(te, est.col("vz"), 2.0);
        Line lx, ly;
        double vmax = 0.0;
        for (size_t i = 0; i < imu.rows; ++i) {
            const double t = ti[i];
            if (t < t0 || t > t1) continue;
            const Eigen::Quaterniond q = Eigen::AngleAxisd(at(te, est.col("yaw_deg"), t) * DEG, Eigen::Vector3d::UnitZ()) *
                                         Eigen::AngleAxisd(at(te, est.col("pitch_deg"), t) * DEG, Eigen::Vector3d::UnitY()) *
                                         Eigen::AngleAxisd(at(te, est.col("roll_deg"), t) * DEG, Eigen::Vector3d::UnitX());
            const Eigen::Vector3d vb = q.conjugate() * Eigen::Vector3d(at(te, vx, t), at(te, vy, t), at(te, vz, t));
            // board x forward, y left -> FRD
            const double fx = ax[i] * G / 512.0, fy = -ay[i] * G / 512.0;
            if (!std::isfinite(fx + fy + vb.x() + vb.y())) continue;
            vmax = std::max(vmax, std::hypot(vb.x(), vb.y()));
            lx.add(vb.x(), fx);
            ly.add(vb.y(), fy);
        }
        if (lx.n < 100 || vmax < vmin) {
            std::printf("  %s: left out (%.0f samples, fastest %.2f m/s)\n", run.c_str(), lx.n, vmax);
            continue;
        }
        dxs.push_back(lx.d()), wxs.push_back(lx.sxx());
        dys.push_back(ly.d()), wys.push_back(ly.sxx());
        total += static_cast<long>(lx.n);
        std::printf("  %s: %.0f samples, d_x %.3f, d_y %.3f /s, speed sd %.2f / %.2f m/s, fastest %.2f\n", run.c_str(), lx.n, lx.d(), ly.d(),
                    std::sqrt(lx.sxx() / lx.n), std::sqrt(ly.sxx() / ly.n), vmax);
        if (out) std::fprintf(out, "%s,%.0f,%.4f,%.4f,%.3f\n", run.c_str(), lx.n, lx.d(), ly.d(), vmax);
    }
    if (dxs.empty()) {
        std::cerr << "fit_drag: no run fitted\n";
        return 1;
    }
    const auto mx = weighted(dxs, wxs), my = weighted(dys, wys);
    std::printf("fit_drag: %zu runs, %ld samples: d_x %.3f +- %.3f, d_y %.3f +- %.3f /s (weighted by information; +- the "
                "jackknife standard error over runs)\n",
                dxs.size(), total, mx.first, mx.second, my.first, my.second);
    if (out) std::fclose(out);
    return 0;
}
