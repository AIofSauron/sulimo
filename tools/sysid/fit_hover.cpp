// fit_hover -- the rotors' static coefficients from recorded hovers (docs/architecture/simulator.md §6, §6.1).
//
//   fit_hover --flightlogs DIR --runs 0090,0105,... --chain CHAIN.csv [--kv 1104 --kv-sd 25] [--drone gollum]
//             [--out FIT.csv]
//
// In a steady hover each rotor makes a quarter of the weight (over the ground's small help at hover
// height): omega_h = omega_for_thrust(m g / 4 / GE). The motor turns at it on duty d of bus V:
//   d V = omega_h / K_v + i R,   k_t (i - i_0) = Q(omega_h),   the meter's I = s (4 d i / eta + I_av)
// d is Betaflight's output for the stick the stack held (CHAIN.csv: stick -> output, measured on the
// lockstep Betaflight with lockstep_fly --hold; the chain is Gollum's dump's thr_mid, thr_expo,
// thrust_linear and DShot idle), V and I the FC's (csv/fc_battery.csv), all averaged over each run's
// HOVER phase past its first second.
//
// What the hover identifies (the reason for §6.1's identifiability): omega_h / K_v, so K_v sqrt(C_T0),
// and Q, so C_P0 x s. K_v is Bilbo 0007's props-off measurement (the same motors: --kv, --kv-sd), which
// gives C_T0; C_P0 and the meter's scale s are not separable here -- they are reported against each
// other, with the figure of merit each pair implies (FM = C_T0^1.5 / (sqrt(2) C_P0)).
// Per run, then the information-free mean over runs with its jackknife standard error; K_v's own
// uncertainty is carried into C_T0 (C_T0 goes as 1 / K_v^2).
//
//
//   fit_hover --plant PLANT.yaml --chain CHAIN.csv --predict 22,23.2,25 [--height 1.0]
//
// The other way round, threshold A of docs/architecture/simulator.md §7.2: a plant file's hover at
// each bus voltage -- the duty, the stick that gives it through the chain, the FC meter's current --
// and the stick's exponent against the voltage (stick ~ V^-n) over the voltages given.
//
// Built by hand (one line): g++ -O2 -std=c++17 -I native -idirafter native/third_party/eigen3 tools/sysid/fit_hover.cpp
//     native/sim/rotor.cpp native/sim/motor.cpp native/sim/aero.cpp native/sim/plant_file.cpp -o ~/bf_sitl/fit_hover
#include <cmath>
#include <cstdio>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "logs.hpp"
#include "sim/aero.hpp"
#include "sim/motor.hpp"
#include "sim/plant.hpp"
#include "sim/plant_file.hpp"
#include "sim/rotor.hpp"

using aigp::sysid::at;
using aigp::sysid::read_csv;
using aigp::sysid::Table;
namespace sim = aigp::sim;

namespace {

constexpr double PI = 3.14159265358979323846;

struct Hover {
    double stick, volts, amps, height, duty;
};

// the duty and the winding current a hover needs, for these coefficients, at bus V and height h
void hover_point(const sim::PlantParams& p, double volts, double height, double& duty, double& i_m, double& omega) {
    const double r = p.prop.diameter_m / 2.0, h = p.arm_m / std::sqrt(2.0);
    const double ge = sim::ground_effect(r, height + p.rotor_height_on_pad_m, 2.0 * h, 2.0 * p.arm_m, p.aero.ground_kb);
    omega = sim::omega_for_thrust(p.prop, p.body.mass_kg * sim::GRAVITY / 4.0 / ge, p.rho);
    const double q = sim::rotor_force(p.prop, omega, 0.0, p.rho).torque_nm;
    i_m = q / p.motor.kt() + p.motor.i0_a * std::tanh(omega / 10.0);
    duty = (omega / p.motor.kv_rad() + i_m * p.motor.r_ohm) / volts;
}

std::pair<double, double> mean_jackknife(const std::vector<double>& x) {
    auto mean_without = [&](size_t skip) {
        double s = 0;
        size_t n = 0;
        for (size_t i = 0; i < x.size(); ++i)
            if (i != skip) s += x[i], ++n;
        return s / n;
    };
    const double m = mean_without(x.size());
    double s2 = 0;
    for (size_t i = 0; i < x.size(); ++i) s2 += std::pow(mean_without(i) - m, 2);
    return {m, x.size() > 1 ? std::sqrt(s2 * (x.size() - 1) / x.size()) : NAN};
}

// the plant file's hover at each voltage, through the chain backwards; the exponent by least squares in logs
int predict(const std::string& plant, const Table& chain, const std::string& volts_list, double height) {
    sim::PlantParams p;
    sim::SensorParams sens;
    std::string err;
    if (!sim::read_plant_file(plant, p, err, &sens)) {
        std::cerr << "fit_hover: " << err << "\n";
        return 2;
    }
    // the chain's rising part: a staircase's last step can be read as the hold ends (disarming)
    std::vector<double> out{chain.col("output").front()}, stick{chain.col("stick").front()};
    for (size_t i = 1; i < chain.rows && chain.col("output")[i] > out.back(); ++i)
        out.push_back(chain.col("output")[i]), stick.push_back(chain.col("stick")[i]);
    std::vector<double> lv, ls;
    std::stringstream vs(volts_list);
    for (std::string v; std::getline(vs, v, ',');) {
        const double volts = std::stod(v);
        double d, i_m, w;
        hover_point(p, volts, height, d, i_m, w);
        const double s = at(out, stick, d);   // the chain rises: read it backwards
        const double meter = sens.current_scale * (4.0 * d * i_m / p.motor.esc_eff + p.avionics_a);
        std::printf("  %.2f V: duty %.4f (%.0f rpm), stick %.4f, the FC's meter %.2f A\n", volts, d, w * 60 / (2 * PI), s, meter);
        lv.push_back(std::log(volts)), ls.push_back(std::log(s));
    }
    if (lv.size() > 1) {
        double mx = 0, my = 0, sxy = 0, sxx = 0;
        for (size_t i = 0; i < lv.size(); ++i) mx += lv[i] / lv.size(), my += ls[i] / ls.size();
        for (size_t i = 0; i < lv.size(); ++i) sxy += (lv[i] - mx) * (ls[i] - my), sxx += (lv[i] - mx) * (lv[i] - mx);
        std::printf("fit_hover: the stick goes as V^-%.3f over %.1f-%.1f V\n", -sxy / sxx, std::exp(lv.front()), std::exp(lv.back()));
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::map<std::string, std::string> a{{"--flightlogs", ""}, {"--runs", ""}, {"--chain", ""}, {"--kv", "1104"},
                                         {"--kv-sd", "25"},     {"--drone", "gollum"}, {"--out", ""},
                                         {"--plant", ""},       {"--predict", ""},     {"--height", "1.0"}};
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!a.count(argv[i])) {
            std::cerr << "fit_hover: unknown option " << argv[i] << "\n";
            return 2;
        }
        a[argv[i]] = argv[i + 1];
    }
    if (!a["--predict"].empty()) {
        if (a["--plant"].empty() || a["--chain"].empty()) {
            std::cerr << "fit_hover: --predict needs --plant and --chain\n";
            return 2;
        }
        return predict(a["--plant"], read_csv(a["--chain"]), a["--predict"], std::stod(a["--height"]));
    }
    if (a["--flightlogs"].empty() || a["--runs"].empty() || a["--chain"].empty()) {
        std::cerr << "fit_hover: --flightlogs DIR --runs 0090,... --chain CHAIN.csv\n";
        return 2;
    }
    const Table chain = read_csv(a["--chain"]);
    sim::PlantParams p;
    p.motor.kv_rpm_per_v = std::stod(a["--kv"]);
    const double kv_rel_sd = std::stod(a["--kv-sd"]) / p.motor.kv_rpm_per_v;

    std::vector<std::string> runs;
    std::stringstream rs(a["--runs"]);
    for (std::string r; std::getline(rs, r, ',');) runs.push_back(r);
    std::FILE* out = a["--out"].empty() ? nullptr : std::fopen(a["--out"].c_str(), "w");
    if (out) std::fprintf(out, "run,stick,volts,amps,height,duty,ct0,cp0_s1,omega_rpm\n");

    std::vector<double> ct0s, cp0s, kvsqrtct;
    for (const std::string& run : runs) {
        const std::string dir = a["--flightlogs"] + "/" + a["--drone"] + "/" + run + "_auto";
        if (!std::ifstream(dir + "/csv/cmd.csv").good()) {
            std::fprintf(stderr, "fit_hover: %s has no csv/cmd.csv, skipped\n", run.c_str());
            continue;
        }
        const Table cmd = read_csv(dir + "/csv/cmd.csv"), bat = read_csv(dir + "/csv/fc_battery.csv");
        const std::vector<double>& tc = cmd.col("t_mono_s");
        double t_hover = NAN;
        Hover h{0, 0, 0, 0, 0};
        int n = 0;
        for (size_t i = 0; i < cmd.rows; ++i) {
            if (cmd.str("phase")[i] != "HOVER") continue;
            if (!std::isfinite(t_hover)) t_hover = tc[i];
            if (tc[i] < t_hover + 1.0 || cmd.col("override")[i] != 1.0) continue;
            h.stick += cmd.col("throttle")[i];
            h.volts += at(bat.col("t_mono_s"), bat.col("voltage_v"), tc[i]);
            h.amps += at(bat.col("t_mono_s"), bat.col("amps"), tc[i]);
            h.height += cmd.col("z_up")[i];
            ++n;
        }
        if (n < 50) {
            std::printf("  %s: left out (%d hover samples)\n", run.c_str(), n);
            continue;
        }
        h.stick /= n, h.volts /= n, h.amps /= n, h.height /= n;
        h.duty = at(chain.col("stick"), chain.col("output"), h.stick);
        // C_T0 by bisection on the duty (C_P0 from the current, at s = 1), a few rounds
        sim::PlantParams q = p;
        for (int round = 0; round < 6; ++round) {
            double lo = 0.03, hi = 0.40;
            for (int k = 0; k < 60; ++k) {
                q.prop.ct0 = 0.5 * (lo + hi);
                double d, i_m, w;
                hover_point(q, h.volts, h.height, d, i_m, w);
                (d > h.duty ? lo : hi) = q.prop.ct0;   // more C_T0: a slower rotor, less duty
            }
            double d, i_m, w;
            hover_point(q, h.volts, h.height, d, i_m, w);
            const double i_need = (h.amps - p.avionics_a) * p.motor.esc_eff / (4.0 * h.duty);
            const double q_need = p.motor.kt() * (i_need - p.motor.i0_a);
            const double n_rev = w / (2 * PI), dd = q.prop.diameter_m;
            q.prop.cp0 = q_need * 2 * PI / (q.rho * n_rev * n_rev * std::pow(dd, 5));
        }
        double d, i_m, w;
        hover_point(q, h.volts, h.height, d, i_m, w);
        ct0s.push_back(q.prop.ct0);
        cp0s.push_back(q.prop.cp0);
        kvsqrtct.push_back(p.motor.kv_rpm_per_v * std::sqrt(q.prop.ct0));
        std::printf("  %s: %d samples, stick %.4f at %.2f V, %.1f A, %.2f m -> duty %.4f: C_T0 %.4f (%.0f rpm), C_P0 x s %.4f\n",
                    run.c_str(), n, h.stick, h.volts, h.amps, h.height, h.duty, q.prop.ct0, w * 60 / (2 * PI), q.prop.cp0);
        if (out)
            std::fprintf(out, "%s,%.4f,%.3f,%.2f,%.3f,%.4f,%.5f,%.5f,%.0f\n", run.c_str(), h.stick, h.volts, h.amps, h.height, h.duty,
                         q.prop.ct0, q.prop.cp0, w * 60 / (2 * PI));
    }
    if (ct0s.empty()) {
        std::cerr << "fit_hover: no run fitted\n";
        return 1;
    }
    const auto ct = mean_jackknife(ct0s), cp = mean_jackknife(cp0s), ks = mean_jackknife(kvsqrtct);
    const double ct_sd = std::hypot(ct.second, 2.0 * kv_rel_sd * ct.first);
    std::printf("fit_hover: %zu runs. K_v sqrt(C_T0) %.1f +- %.1f (what the hover measures); with K_v %.0f +- %.0f rpm/V: "
                "C_T0 %.4f +- %.4f (runs +- %.4f, K_v +- %.4f)\n",
                ct0s.size(), ks.first, ks.second, p.motor.kv_rpm_per_v, kv_rel_sd * p.motor.kv_rpm_per_v, ct.first, ct_sd, ct.second,
                2.0 * kv_rel_sd * ct.first);
    std::printf("  C_P0 x s %.4f +- %.4f (s: the FC's current meter against the truth). Against each other:\n", cp.first, cp.second);
    for (double s : {0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3}) {
        const double cp0 = cp.first / s;
        std::printf("    s %.1f: C_P0 %.4f, figure of merit %.2f\n", s, cp0, std::pow(ct.first, 1.5) / (std::sqrt(2.0) * cp0));
    }
    if (out) std::fclose(out);
    return 0;
}
