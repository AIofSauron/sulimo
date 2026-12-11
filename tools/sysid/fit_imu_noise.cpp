// fit_imu_noise -- the IMU's noise densities from a recorded run's time on the pad, as MSP reported it
// (docs/architecture/simulator.md §5.1, §7.2 E).
//
//   fit_imu_noise --flightlogs DIR --run 0184 --sitl ELF --work DIR --lockstep-fly BIN [--score 0185]
//                 [--drone gollum] [--scratch DIR]
//
// The run's MSP_RAW_IMU (csv/fc_imu.csv, counts) while the drone sat disarmed (cmd.csv's WAIT_ARM):
// each axis's standard deviation. The same through the lockstep Betaflight on the pad (lockstep_fly
// --script pad --imu-out, polled as the stack polls), from the IMU model's densities: each density
// rescaled by the ratio of the two deviations above the counts' quantisation (1/12 count^2), then
// flown again to show the match. Betaflight's filters stand between the two (its gyro LPFs, the
// accelerometer's acc_lpf_hz), so the SITL must be configured with the run's own dump. --score: a
// held-out run of the same configuration, its deviations set beside the fit's.
//
// Built by hand: g++ -O2 -std=c++17 -I native -idirafter native/third_party/eigen3 tools/sysid/fit_imu_noise.cpp -o ~/bf_sitl/fit_imu_noise
#include <array>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "lockstep.hpp"
#include "logs.hpp"

using aigp::sysid::Lockstep;
using aigp::sysid::read_csv;
using aigp::sysid::Table;

namespace {

const char* AXES[6] = {"ax", "ay", "az", "gx", "gy", "gz"};

// each axis's standard deviation over rows whose time is in [t0, t1]
std::array<double, 6> deviations(const Table& t, const char* const cols[6], const std::vector<double>& times, double t0, double t1) {
    std::array<double, 6> sd{};
    for (int k = 0; k < 6; ++k) {
        double s = 0, s2 = 0;
        long n = 0;
        for (size_t i = 0; i < t.rows; ++i) {
            if (times[i] < t0 || times[i] > t1) continue;
            const double x = t.col(cols[k])[i];
            if (!std::isfinite(x)) continue;
            s += x, s2 += x * x, ++n;
        }
        sd[k] = n > 1 ? std::sqrt(std::max(0.0, s2 / n - (s / n) * (s / n))) : NAN;
    }
    return sd;
}

// a run's pad: WAIT_ARM, from cmd.csv's phases
std::array<double, 6> pad_of(const std::string& dir) {
    const Table cmd = read_csv(dir + "/csv/cmd.csv"), imu = read_csv(dir + "/csv/fc_imu.csv");
    double t0 = 1e30, t1 = -1e30;
    for (size_t i = 0; i < cmd.rows; ++i)
        if (cmd.str("phase")[i] == "WAIT_ARM") t0 = std::min(t0, cmd.col("t_mono_s")[i]), t1 = std::max(t1, cmd.col("t_mono_s")[i]);
    const char* cols[6] = {"ax", "ay", "az", "gx", "gy", "gz"};
    std::printf("  %s: WAIT_ARM %.1f s\n", dir.substr(dir.rfind('/') + 1).c_str(), t1 - t0);
    return deviations(imu, cols, imu.col("t_mono_s"), t0, t1);
}

}  // namespace

int main(int argc, char** argv) {
    std::map<std::string, std::string> a{{"--flightlogs", ""}, {"--run", ""}, {"--sitl", ""}, {"--work", ""}, {"--lockstep-fly", ""},
                                         {"--score", ""}, {"--drone", "gollum"}, {"--scratch", "/tmp/fit_imu_noise"}};
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!a.count(argv[i])) {
            std::cerr << "fit_imu_noise: unknown option " << argv[i] << "\n";
            return 2;
        }
        a[argv[i]] = argv[i + 1];
    }
    if (std::system(("mkdir -p '" + a["--scratch"] + "'").c_str()) != 0) return 2;
    const std::string base = a["--flightlogs"] + "/" + a["--drone"] + "/";
    const std::array<double, 6> target = pad_of(base + a["--run"] + "_auto");
    const Lockstep ls{a["--sitl"], a["--work"], a["--lockstep-fly"], a["--scratch"]};

    // the IMU model's datasheet densities (imu.hpp), deg/s and m/s^2 per sqrt(Hz)
    std::array<double, 6> dens = {6.9e-4, 6.9e-4, 6.9e-4, 0.0028, 0.0028, 0.0028};
    auto fly = [&](const std::array<double, 6>& d) {
        char args[512];
        std::snprintf(args, sizeof args, "--script pad --imu-out '%s/imu.csv' --acc-noise %.6g,%.6g,%.6g --gyro-noise %.6g,%.6g,%.6g",
                      a["--scratch"].c_str(), d[0], d[1], d[2], d[3], d[4], d[5]);
        std::array<double, 6> sd{};
        sd.fill(NAN);
        if (!ls.run(args)) return sd;
        const Table t = read_csv(a["--scratch"] + "/imu.csv");
        Table imu;   // the imu rows only, as columns v0..v5
        std::vector<double> times;
        const char* cols[6] = {"v0", "v1", "v2", "v3", "v4", "v5"};
        for (int k = 0; k < 6; ++k) imu.num[cols[k]];
        for (size_t i = 0; i < t.rows; ++i) {
            if (t.str("stream")[i] != "imu") continue;
            times.push_back(t.col("t")[i]);
            for (int k = 0; k < 6; ++k) imu.num[cols[k]].push_back(t.col(cols[k])[i]);
            ++imu.rows;
        }
        return deviations(imu, cols, times, 3.0, 14.5);
    };
    const double q2 = 1.0 / 12.0;
    std::array<double, 6> sim = fly(dens);
    for (int round = 0; round < 2; ++round) {
        for (int k = 0; k < 6; ++k)
            dens[k] *= std::sqrt(std::max(target[k] * target[k] - q2, 1e-4) / std::max(sim[k] * sim[k] - q2, 1e-4));
        sim = fly(dens);
    }
    std::array<double, 6> held{};
    held.fill(NAN);
    if (!a["--score"].empty()) held = pad_of(base + a["--score"] + "_auto");
    std::printf("fit_imu_noise: on the pad, MSP_RAW_IMU's standard deviation (counts: 512 a g, 16.4 a deg/s)\n");
    std::printf("  axis   %-8s  sim     %-8s  density\n", ("run " + a["--run"]).c_str(), a["--score"].empty() ? "" : ("held " + a["--score"]).c_str());
    for (int k = 0; k < 6; ++k)
        std::printf("  %s     %6.3f  %6.3f  %6.3f    %.3g %s/sqrt(Hz)\n", AXES[k], target[k], sim[k], held[k], dens[k], k < 3 ? "m/s^2" : "deg/s");
    return 0;
}
