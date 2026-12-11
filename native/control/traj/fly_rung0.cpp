// fly_rung0 -- a gen_traj table flown by the tracker on rung0's plant, case by case.
//
//   fly_rung0 TABLE.csv [--drag 0.243 0.243 0] [--ff-lead 0]
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>

#include "control/traj/rung0.hpp"

using namespace traj;

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: fly_rung0 TABLE.csv [--drag dx dy dz]\n");
        return 2;
    }
    const RefTable ref = RefTable::load_csv(argv[1]);
    Se3Gains g;
    g.tilt_max = 50.0 * M_PI / 180.0;
    g.D = Eigen::Vector3d(0.243, 0.243, 0.0);
    for (int i = 2; i < argc; ++i)
        if (!std::strcmp(argv[i], "--ff-lead")) g.ff_lead_s = std::stod(argv[++i]);
        else if (!std::strcmp(argv[i], "--drag")) g.D = Eigen::Vector3d(std::stod(argv[i + 1]), std::stod(argv[i + 2]), std::stod(argv[i + 3])), i += 3;

    struct Case { const char* name; PlantCase pc; };
    PlantCase weak, l50, l100, wind, angle, angle_l100;
    weak.thrust_gain = 0.85;
    l50.latency_s = 0.05;
    l100.latency_s = 0.10;
    wind.wind_t = ref.duration() / 3.0, wind.wind_s = 1.0, wind.wind_k = 4.0;
    angle.angle = angle_l100.angle = true;
    angle.tau_rate = angle_l100.tau_rate = 0.015;
    angle.cmd_delay_s = angle_l100.cmd_delay_s = 0.04;
    angle.ctl_dt = angle_l100.ctl_dt = 0.02;
    angle_l100.latency_s = 0.10;
    const Case cases[] = {{"nominal", PlantCase{}}, {"thrust map 15 % weak", weak}, {"latency 50 ms", l50},
                          {"latency 100 ms", l100}, {"1 s headwind (-4 v)", wind},
                          {"ANGLE (SITL fit), 50 Hz", angle}, {"ANGLE, latency 100 ms", angle_l100}};
    std::printf("%s: %.2f s\n", argv[1], ref.duration());
    for (double predict : {0.0, 0.05, 0.10}) {
        Se3Gains gp = g;
        gp.predict_s = predict;
        std::printf(" state prediction %.0f ms:\n", predict * 1000.0);
        for (const Case& c : cases) {
            const FlightResult r = fly(ref, gp, c.pc);
            std::printf("  %-22s completed %d at %.2f s, |e| rms %.3f max %.3f end %.3f m, max |a_fb| %.2f m/s^2, max tilt %.1f deg\n",
                        c.name, r.completed, r.t_end, r.e_rms, r.e_max, r.e_end, r.a_fb_max, r.tilt_max * 180.0 / M_PI);
        }
    }
    return 0;
}
