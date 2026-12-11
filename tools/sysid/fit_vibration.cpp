// fit_vibration -- the rotors' vibration amplitude from the FC's level drift (docs/architecture/simulator.md
// §5.2, §7.3 postdiction 1).
//
//   fit_vibration --flightlogs DIR --runs 0166,0167 --sitl ELF --work DIR --lockstep-fly BIN [--plant FILE]
//                 [--amplitudes 0,1,2,4,8] [--drone gollum] [--scratch DIR]
//
// The vibration's spectrum is in no log (no blackbox; the IMU polled at ~200 Hz behind the FC's
// filters), but its effect is: Betaflight corrects its attitude only on accelerometer samples whose
// filtered magnitude is inside 0.9-1.1 g, and vibration that reaches the filter's output pushes
// samples out, so the FC's level walks off the gyro. The drift, in the logs: the FC's attitude
// (csv/fc_attitude.csv) less the ESKF's (csv/est.csv), low-passed at 0.5 Hz, its standard deviation
// over TAKEOFF..COURSE (Neel's measure; the ESKF fuses the FC's level only weakly). In the simulator:
// Betaflight's own MSP_ATTITUDE less the plant's truth, likewise, the run's sticks replayed open loop
// through the lockstep Betaflight with the run's dump (its acc_lpf_hz). One amplitude A (m/s^2 at the
// hover's rotor speed) for the imbalance family (each rotor's speed, ~130 Hz at hover: the chip's
// 258 Hz filter passes it, acc_lpf_hz 100 only partly stops it), A along body z and A/2 along x and
// y; the blade-pass family (3x, ~400 Hz, stopped by both filters) left at zero. Each amplitude on
// the grid is flown on every run; the drift against A, set beside the logs'.
//
// Built by hand: g++ -O2 -std=c++17 -I native -idirafter native/third_party/eigen3 tools/sysid/fit_vibration.cpp -o ~/bf_sitl/fit_vibration
#include <cmath>
#include <cstdio>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "lockstep.hpp"
#include "logs.hpp"

using aigp::sysid::at;
using aigp::sysid::Lockstep;
using aigp::sysid::read_csv;
using aigp::sysid::Table;

namespace {

constexpr double T_PRE = 7.0, PI = 3.14159265358979323846;

// zero-phase first-order low-pass at fc of a series sampled dt apart
std::vector<double> lowpass(const std::vector<double>& x, double dt, double fc) {
    std::vector<double> y(x);
    const double a = 1.0 - std::exp(-2.0 * PI * fc * dt);
    for (size_t i = 1; i < y.size(); ++i) y[i] = y[i - 1] + a * (y[i] - y[i - 1]);
    for (size_t i = y.size() - 1; i-- > 0;) y[i] = y[i + 1] + a * (y[i] - y[i + 1]);
    return y;
}

double sd(const std::vector<double>& x) {
    double s = 0, s2 = 0;
    for (double v : x) s += v, s2 += v * v;
    return std::sqrt(std::max(0.0, s2 / x.size() - (s / x.size()) * (s / x.size())));
}

// the drift's standard deviation, roll and pitch, of a - b on a 100 Hz grid over [t0, t1]
std::pair<double, double> drift(const std::vector<double>& ta, const std::vector<double>& ar, const std::vector<double>& ap,
                                const std::vector<double>& tb, const std::vector<double>& br, const std::vector<double>& bp,
                                double t0, double t1, double pitch_sign) {
    std::vector<double> dr, dp;
    for (double t = t0; t <= t1; t += 0.01) {
        dr.push_back(at(ta, ar, t) - at(tb, br, t));
        dp.push_back(at(ta, ap, t) - pitch_sign * at(tb, bp, t));
    }
    return {sd(lowpass(dr, 0.01, 0.5)), sd(lowpass(dp, 0.01, 0.5))};
}

}  // namespace

int main(int argc, char** argv) {
    std::map<std::string, std::string> a{{"--flightlogs", ""}, {"--runs", ""}, {"--sitl", ""}, {"--work", ""}, {"--lockstep-fly", ""},
                                         {"--plant", ""}, {"--amplitudes", "0,1,2,4,8"}, {"--drone", "gollum"},
                                         {"--scratch", "/tmp/fit_vibration"}};
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!a.count(argv[i])) {
            std::cerr << "fit_vibration: unknown option " << argv[i] << "\n";
            return 2;
        }
        a[argv[i]] = argv[i + 1];
    }
    if (std::system(("mkdir -p '" + a["--scratch"] + "'").c_str()) != 0) return 2;
    const Lockstep ls{a["--sitl"], a["--work"], a["--lockstep-fly"], a["--scratch"]};
    std::vector<std::string> runs;
    std::stringstream rs(a["--runs"]);
    for (std::string r; std::getline(rs, r, ',');) runs.push_back(r);
    std::vector<double> amps;
    std::stringstream as(a["--amplitudes"]);
    for (std::string v; std::getline(as, v, ',');) amps.push_back(std::stod(v));

    std::printf("fit_vibration: the FC's level drift, sd of (FC - reference) low-passed at 0.5 Hz, roll / pitch, deg\n");
    for (const std::string& id : runs) {
        const std::string dir = a["--flightlogs"] + "/" + a["--drone"] + "/" + id + "_auto";
        const Table cmd = read_csv(dir + "/csv/cmd.csv"), att = read_csv(dir + "/csv/fc_attitude.csv"), est = read_csv(dir + "/csv/est.csv");
        // the replay's sticks and window, as fit_attitude takes them
        const std::string sticks = a["--scratch"] + "/sticks_" + id + ".csv";
        std::FILE* f = std::fopen(sticks.c_str(), "w");
        std::fprintf(f, "t,roll,pitch,yaw,throttle\n");
        double t0 = NAN, t_end = 0.0;
        for (size_t i = 0; i < cmd.rows; ++i) {
            const std::string& ph = cmd.str("phase")[i];
            if (cmd.col("override")[i] != 1.0 || !(ph == "TAKEOFF" || ph == "HOVER" || ph == "COURSE")) continue;
            const double t = cmd.col("t_mono_s")[i];
            if (!std::isfinite(t0)) t0 = t;
            t_end = t - t0;
            std::fprintf(f, "%.4f,%.6f,%.6f,%.6f,%.6f\n", t_end, cmd.col("stick_r")[i], cmd.col("stick_p")[i], cmd.col("stick_y")[i],
                         cmd.col("throttle")[i]);
        }
        std::fclose(f);
        // the logs' drift: the FC's attitude (MSP: pitch nose-down +) less the ESKF's (FRD: nose-up +), past the liftoff
        std::vector<double> ta, ar, ap, te, er, ep;
        for (size_t i = 0; i < att.rows; ++i)
            ta.push_back(att.col("t_mono_s")[i] - t0), ar.push_back(att.col("roll_deg")[i]), ap.push_back(att.col("pitch_deg")[i]);
        for (size_t i = 0; i < est.rows; ++i)
            te.push_back(est.col("t_mono_s")[i] - t0), er.push_back(est.col("roll_deg")[i]), ep.push_back(est.col("pitch_deg")[i]);
        // which sign makes the two pitches one quantity: the one that makes their difference smallest
        const auto plus = drift(ta, ar, ap, te, er, ep, 2.0, t_end, 1.0), minus = drift(ta, ar, ap, te, er, ep, 2.0, t_end, -1.0);
        const double sign = plus.second < minus.second ? 1.0 : -1.0;
        const auto logged = sign > 0 ? plus : minus;
        std::printf("  %s (%.0f s): the logs %.2f / %.2f\n", id.c_str(), t_end, logged.first, logged.second);
        for (double A : amps) {
            char args[768];
            std::snprintf(args, sizeof args, "--replay '%s' --start-alt-m 1000 --out '%s/fly.csv' --vib-acc-1x %.4g,%.4g,%.4g %s%s",
                          sticks.c_str(), a["--scratch"].c_str(), A / 2, A / 2, A, a["--plant"].empty() ? "" : "--plant ",
                          a["--plant"].c_str());
            if (!ls.run(args)) {
                std::printf("    A %5.2f m/s^2: the flight failed\n", A);
                continue;
            }
            const Table fly = read_csv(a["--scratch"] + "/fly.csv");
            std::vector<double> tf, br, bp, mr, mp;
            for (size_t i = 0; i < fly.rows; ++i) {
                if (!std::isfinite(fly.col("bf_roll")[i])) continue;
                tf.push_back(fly.col("t")[i] - T_PRE);
                br.push_back(fly.col("bf_roll")[i]), bp.push_back(fly.col("bf_pitch")[i]);
                mr.push_back(fly.col("roll")[i]), mp.push_back(fly.col("pitch")[i]);
            }
            // Betaflight's attitude less the plant's truth (truth pitch nose-up +, MSP's nose-down +)
            const auto sim = drift(tf, br, bp, tf, mr, mp, 2.0, t_end, -1.0);
            std::printf("    A %5.2f m/s^2: the simulator %.2f / %.2f\n", A, sim.first, sim.second);
            std::fflush(stdout);
        }
    }
    return 0;
}
