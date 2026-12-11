// Measured disturbances beyond the simulator's plant: SIMULATOR ONLY, every one OFF by default.
//
// The flight code never reads this. sim_node holds one Disturbance and, once a step, hands the plant what it
// returns (QuadPlant::set_push, QuadPlant::set_att_bias_deg), delays the sticks, and jitters the IMU's arrival.
// The numbers come from a named set in the plant file (tools/ros2/plant/gollum.yaml `disturbance_sets`), fitted
// from Gollum 0185 and the quiet-accelerometer Frodo runs 0199 and 0200 (diagnostics/2026-10-16_sim_against_0185_at_pq1_settings,
// section 7). A default-constructed config is the simulator before this file existed: no draw is taken from any
// generator, nothing is added to any output (native tests: test/test_disturbance.cpp).
#pragma once
#include <array>
#include <cstdint>
#include <random>

#include "sim/quad_plant.hpp"

namespace aigp {
namespace sim {

struct DisturbanceCfg {
    // the sticks reach the FC this late beyond the graph's own delay
    double stick_delay_s = 0.0;
    // a constant specific force on the body, NED m/s^2 (the static vertical offset is its d)
    std::array<double, 3> push_ned{0.0, 0.0, 0.0};
    // an Ornstein-Uhlenbeck specific force on the body, NED: sigma m/s^2 and correlation time s; sigma 0 = none
    std::array<double, 3> force_sigma{0.0, 0.0, 0.0};
    std::array<double, 3> force_tau_s{0.25, 0.25, 0.25};
    // the FC's level against the truth drifting as an OU process, roll and pitch deg; sigma 0 = none
    std::array<double, 2> level_sigma_deg{0.0, 0.0};
    std::array<double, 2> level_tau_s{5.0, 5.0};
    // each IMU sample reaches the stack this much later: an exponential delay of this mean (s), kept in order; 0 = on time
    double imu_delay_mean_s = 0.0;
    // the IMU's rate (Hz); 0 = the bundle's
    double imu_hz = 0.0;
    // sensor noise (the counts the simulator adds): attitude in tenths of a degree, gyro and accelerometer per board axis
    // (x forward, y left, z up) while armed. The defaults are the values sim_node carried before this set existed
    double att_noise_tenths = 2.0;
    std::array<double, 3> gyro_noise_counts{8.0, 8.0, 8.0};
    std::array<double, 3> acc_noise_counts{5.0, 5.0, 5.0};

    // does any term change the plant's inputs (the noise terms are separate: they are sim_node's own constants)
    bool active() const;
};

// One OU process, exact for any step: x' = a x + sigma sqrt(1 - a^2) z, a = exp(-dt / tau), z a standard normal
// the caller draws. sigma 0 is a constant 0 and takes no draw.
class OrnsteinUhlenbeck {
   public:
    OrnsteinUhlenbeck(double sigma = 0.0, double tau_s = 1.0) : sigma_(sigma), tau_(tau_s) {}
    bool on() const { return sigma_ > 0.0; }
    double value() const { return x_; }
    void set(double x) { x_ = x; }
    void step(double dt, double z);
    double sigma() const { return sigma_; }
    double tau() const { return tau_; }

   private:
    double sigma_, tau_, x_ = 0.0;
};

class Disturbance {
   public:
    // `seed` for the disturbances' own generator: the simulator's sensor noise stream is not touched
    Disturbance(const DisturbanceCfg& cfg, uint32_t seed);

    // advance every process by dt (s); no generator is read unless a term is on
    void step(double dt);
    // the specific force to give the plant: the constant push plus the OU force, NED m/s^2
    Vec3 push() const;
    // the FC level drift, roll and pitch deg (add to the constant bias)
    std::array<double, 2> level_deg() const;
    // one IMU sample's arrival delay (s): exponential with mean imu_delay_mean_s; 0 without a draw when it is off
    double imu_delay_s();
    const DisturbanceCfg& cfg() const { return cfg_; }
    // how many numbers the generator has produced: 0 for as long as every term is off (the default is bit-identical)
    long draws() const { return draws_; }

   private:
    double normal() {
        ++draws_;
        return normal_(rng_);
    }

    DisturbanceCfg cfg_;
    std::mt19937 rng_;
    std::normal_distribution<double> normal_{0.0, 1.0};
    long draws_ = 0;
    std::array<OrnsteinUhlenbeck, 3> force_;
    std::array<OrnsteinUhlenbeck, 2> level_;
};

}  // namespace sim
}  // namespace aigp
