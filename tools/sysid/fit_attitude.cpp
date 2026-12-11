// fit_attitude -- plant parameters from recorded flights' attitude, through the real Betaflight in
// lockstep (docs/architecture/simulator.md §6, §7.2 C).
//
//   fit_attitude --flightlogs DIR --runs 0166,0167 --sitl ELF --work DIR --lockstep-fly BIN
//                [--plant BASE.yaml] [--fit ixx,iyy] [--evals 40] [--drone gollum] [--scratch DIR] [--out FIT.csv]
//   fit_attitude ... --evals 0     (score the base only: the held-out check)
//
// Each run's sticks (csv/cmd.csv, the rows with the override engaged from TAKEOFF to the end of
// COURSE, as tools/betaflight/replay_sticks.py takes them) fly the plant open loop under Betaflight
// (lockstep_fly --replay, 1000 m up so no drift reaches the floor); Betaflight's own MSP_ATTITUDE is
// compared with the drone FC's (csv/fc_attitude.csv). The cost is the mean square of roll's and
// pitch's differences over every run. The parameters named by --fit (plant-file keys) are searched
// by Nelder-Mead on their logarithms (positive, scale-free) from the base file's values, the simplex
// +-25 % about them. Each evaluation runs the SITL afresh (the lockstep build is deterministic, so
// the cost is a function and the search sees no noise). Reported: the best values, the cost's
// curvature about them along each axis (its Fisher information for a Gaussian error: how well the
// runs pin each one), and per run the RMS and p90 of the difference.
//
// Built by hand (the SITL is started and stopped by its process id, not by name):
//   g++ -O2 -std=c++17 -I native -idirafter native/third_party/eigen3 tools/sysid/fit_attitude.cpp native/sim/plant_file.cpp
//       native/sim/plant.cpp native/sim/rigid_body.cpp native/sim/rotor.cpp native/sim/motor.cpp native/sim/battery.cpp
//       native/sim/aero.cpp native/sim/contact.cpp -o ~/bf_sitl/fit_attitude
#include <fcntl.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "logs.hpp"
#include "sim/plant_file.hpp"

using aigp::sysid::at;
using aigp::sysid::read_csv;
using aigp::sysid::Table;
namespace sim = aigp::sim;

namespace {

constexpr double T_PRE = 7.0;   // lockstep_fly: a replay's first row at 7 s

struct Run {
    std::string id, sticks;     // the replay's sticks file
    std::vector<double> t, roll, pitch;   // the drone FC's attitude, on the replay's clock
    double end = 0.0;
};

std::map<std::string, std::string> g;   // the options

Run load(const std::string& id) {
    Run r;
    r.id = id;
    const std::string dir = g["--flightlogs"] + "/" + g["--drone"] + "/" + id + "_auto";
    const Table cmd = read_csv(dir + "/csv/cmd.csv"), att = read_csv(dir + "/csv/fc_attitude.csv");
    r.sticks = g["--scratch"] + "/sticks_" + id + ".csv";
    std::FILE* f = std::fopen(r.sticks.c_str(), "w");
    std::fprintf(f, "t,roll,pitch,yaw,throttle\n");
    double t0 = NAN, t_last = 0.0;
    for (size_t i = 0; i < cmd.rows; ++i) {
        const std::string& ph = cmd.str("phase")[i];
        if (cmd.col("override")[i] != 1.0 || !(ph == "TAKEOFF" || ph == "HOVER" || ph == "COURSE")) continue;
        const double t = cmd.col("t_mono_s")[i];
        if (!std::isfinite(t0)) t0 = t;
        t_last = t - t0;
        std::fprintf(f, "%.4f,%.6f,%.6f,%.6f,%.6f\n", t_last, cmd.col("stick_r")[i], cmd.col("stick_p")[i], cmd.col("stick_y")[i],
                     cmd.col("throttle")[i]);
    }
    std::fclose(f);
    for (size_t i = 0; i < att.rows; ++i) {
        r.t.push_back(att.col("t_mono_s")[i] - t0);
        r.roll.push_back(att.col("roll_deg")[i]);
        r.pitch.push_back(att.col("pitch_deg")[i]);
    }
    r.end = t_last;
    return r;
}

// one replay of `run` with plant file `plant`: the mean square roll and pitch difference, and RMS/p90
struct Score {
    double ms = NAN, rms_r = NAN, rms_p = NAN, p90_r = NAN, p90_p = NAN;
};

// the SITL in its configured directory, its output to the scratch log; its process id
pid_t start_sitl() {
    const pid_t pid = fork();
    if (pid == 0) {
        if (chdir(g["--work"].c_str()) != 0) _exit(127);
        const int fd = open((g["--scratch"] + "/sitl.log").c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd >= 0) dup2(fd, 1), dup2(fd, 2);
        execl(g["--sitl"].c_str(), g["--sitl"].c_str(), static_cast<char*>(nullptr));
        _exit(127);
    }
    return pid;
}

void stop(pid_t pid) {
    if (pid <= 0) return;
    kill(pid, SIGTERM);
    for (int k = 0; k < 50 && waitpid(pid, nullptr, WNOHANG) == 0; ++k) std::this_thread::sleep_for(std::chrono::milliseconds(20));
    kill(pid, SIGKILL);
    waitpid(pid, nullptr, 0);
}

Score fly(const Run& run, const std::string& plant) {
    const std::string out = g["--scratch"] + "/fly_" + run.id + ".csv";
    std::remove(out.c_str());
    const pid_t sitl = start_sitl();
    std::this_thread::sleep_for(std::chrono::milliseconds(1200));
    const std::string cmd = "'" + g["--lockstep-fly"] + "' --replay '" + run.sticks + "' --start-alt-m 1000 --plant '" + plant +
                            "' --out '" + out + "' > '" + g["--scratch"] + "/fly.log' 2>&1";
    const int rc = std::system(cmd.c_str());
    stop(sitl);
    Score s;
    if (rc != 0) return s;
    const Table f = read_csv(out);
    std::vector<double> dr, dp;
    for (size_t i = 0; i < f.rows; ++i) {
        const double t = f.col("t")[i] - T_PRE;
        if (t < 0.0 || t > run.end || !std::isfinite(f.col("bf_roll")[i])) continue;
        dr.push_back(f.col("bf_roll")[i] - at(run.t, run.roll, t));
        dp.push_back(f.col("bf_pitch")[i] - at(run.t, run.pitch, t));
    }
    if (dr.empty()) return s;
    auto rms = [](const std::vector<double>& v) {
        double a = 0;
        for (double x : v) a += x * x;
        return std::sqrt(a / v.size());
    };
    auto p90 = [](std::vector<double> v) {
        for (double& x : v) x = std::fabs(x);
        std::sort(v.begin(), v.end());
        return v[static_cast<size_t>(0.9 * (v.size() - 1))];
    };
    s.rms_r = rms(dr), s.rms_p = rms(dp), s.p90_r = p90(dr), s.p90_p = p90(dp);
    s.ms = 0.5 * (s.rms_r * s.rms_r + s.rms_p * s.rms_p);
    return s;
}

}  // namespace

int main(int argc, char** argv) {
    g = {{"--flightlogs", ""}, {"--runs", ""}, {"--sitl", ""}, {"--work", ""}, {"--lockstep-fly", ""}, {"--plant", ""},
         {"--fit", "ixx,iyy"}, {"--evals", "40"},  {"--drone", "gollum"}, {"--scratch", "/tmp/fit_attitude"}, {"--out", ""}};
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!g.count(argv[i])) {
            std::cerr << "fit_attitude: unknown option " << argv[i] << "\n";
            return 2;
        }
        g[argv[i]] = argv[i + 1];
    }
    for (const char* k : {"--flightlogs", "--runs", "--sitl", "--work", "--lockstep-fly"})
        if (g[k].empty()) {
            std::cerr << "fit_attitude: " << k << " is needed\n";
            return 2;
        }
    if (std::system(("mkdir -p '" + g["--scratch"] + "'").c_str()) != 0) return 2;
    sim::PlantParams base;
    std::string err;
    if (!g["--plant"].empty() && !sim::read_plant_file(g["--plant"], base, err)) {
        std::cerr << "fit_attitude: " << err << "\n";
        return 2;
    }
    std::vector<std::string> keys;
    std::stringstream ks(g["--fit"]);
    for (std::string k; std::getline(ks, k, ',');) {
        double v;
        if (!sim::plant_param(base, k, v)) {
            std::cerr << "fit_attitude: no plant key " << k << "\n";
            return 2;
        }
        keys.push_back(k);
    }
    std::vector<Run> runs;
    std::stringstream rs(g["--runs"]);
    for (std::string r; std::getline(rs, r, ',');) runs.push_back(load(r));

    // a candidate: the base file with the fitted keys at exp(x)
    const size_t n = keys.size();
    auto write_plant = [&](const std::vector<double>& x, const std::string& path) {
        std::FILE* f = std::fopen(path.c_str(), "w");
        for (const std::string& k : sim::plant_file_keys()) {
            double v;
            sim::plant_param(base, k, v);
            for (size_t j = 0; j < n; ++j)
                if (keys[j] == k) v = std::exp(x[j]);
            std::fprintf(f, "%s: %.9g\n", k.c_str(), v);
        }
        std::fclose(f);
    };
    int evals = 0;
    auto cost = [&](const std::vector<double>& x, std::vector<Score>* per_run = nullptr) {
        const std::string path = g["--scratch"] + "/candidate.yaml";
        write_plant(x, path);
        double c = 0.0;
        for (const Run& r : runs) {
            const Score s = fly(r, path);
            if (per_run) per_run->push_back(s);
            c += std::isfinite(s.ms) ? s.ms : 1e9;
        }
        ++evals;
        std::printf("  eval %d:", evals);
        for (size_t j = 0; j < n; ++j) std::printf(" %s %.5g", keys[j].c_str(), std::exp(x[j]));
        std::printf("  cost %.4f deg^2\n", c / runs.size());
        std::fflush(stdout);
        return c / runs.size();
    };

    std::vector<double> x0(n);
    for (size_t j = 0; j < n; ++j) {
        double v;
        sim::plant_param(base, keys[j], v);
        x0[j] = std::log(v);
    }
    std::vector<double> best = x0;
    double best_c = NAN;
    const int max_evals = std::stoi(g["--evals"]);
    if (max_evals > 0) {
        // Nelder-Mead
        std::vector<std::vector<double>> simplex{x0};
        for (size_t j = 0; j < n; ++j) {
            std::vector<double> v = x0;
            v[j] += std::log(1.25);
            simplex.push_back(v);
        }
        std::vector<double> f;
        for (const auto& v : simplex) f.push_back(cost(v));
        while (evals < max_evals) {
            std::vector<size_t> idx(simplex.size());
            for (size_t i = 0; i < idx.size(); ++i) idx[i] = i;
            std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return f[a] < f[b]; });
            const size_t lo = idx.front(), hi = idx.back(), nh = idx[idx.size() - 2];
            if (f[hi] - f[lo] < 1e-4 * std::max(1.0, f[lo])) break;
            std::vector<double> c(n, 0.0);
            for (size_t i : idx)
                if (i != hi)
                    for (size_t j = 0; j < n; ++j) c[j] += simplex[i][j] / n;
            auto along = [&](double t) {
                std::vector<double> v(n);
                for (size_t j = 0; j < n; ++j) v[j] = c[j] + t * (simplex[hi][j] - c[j]);
                return v;
            };
            const std::vector<double> xr = along(-1.0);
            const double fr = cost(xr);
            if (fr < f[lo]) {
                const std::vector<double> xe = along(-2.0);
                const double fe = cost(xe);
                if (fe < fr) simplex[hi] = xe, f[hi] = fe;
                else simplex[hi] = xr, f[hi] = fr;
            } else if (fr < f[nh]) {
                simplex[hi] = xr, f[hi] = fr;
            } else {
                const std::vector<double> xc = along(0.5);
                const double fc = cost(xc);
                if (fc < f[hi]) {
                    simplex[hi] = xc, f[hi] = fc;
                } else {
                    for (size_t i : idx)
                        if (i != lo) {
                            for (size_t j = 0; j < n; ++j) simplex[i][j] = simplex[lo][j] + 0.5 * (simplex[i][j] - simplex[lo][j]);
                            f[i] = cost(simplex[i]);
                        }
                }
            }
        }
        size_t lo = 0;
        for (size_t i = 1; i < f.size(); ++i)
            if (f[i] < f[lo]) lo = i;
        best = simplex[lo];
        best_c = f[lo];
    }
    // the best, scored per run, and the cost's curvature about it along each axis (+-10 %)
    std::vector<Score> per;
    const double c0 = cost(best, &per);
    if (!std::isfinite(best_c)) best_c = c0;
    std::printf("fit_attitude: %d evaluations; cost %.4f deg^2 (the mean square of roll's and pitch's differences)\n", evals, c0);
    for (size_t j = 0; j < n && max_evals > 0; ++j) {
        std::vector<double> up = best, dn = best;
        up[j] += std::log(1.1), dn[j] -= std::log(1.1);
        const double cu = cost(up), cd = cost(dn), h = std::log(1.1);
        const double curv = (cu - 2 * c0 + cd) / (h * h);
        std::printf("  %s %.5g: the cost's curvature in log %s %.3f deg^2 (%s)\n", keys[j].c_str(), std::exp(best[j]), keys[j].c_str(),
                    curv, curv > 0.05 ? "pinned by the runs" : "barely informed: hold it to its prior");
    }
    for (size_t i = 0; i < runs.size(); ++i)
        std::printf("  %s: RMS %.2f / %.2f deg, p90 %.2f / %.2f deg (roll / pitch)\n", runs[i].id.c_str(), per[i].rms_r, per[i].rms_p,
                    per[i].p90_r, per[i].p90_p);
    if (!g["--out"].empty()) write_plant(best, g["--out"]);
    return 0;
}
