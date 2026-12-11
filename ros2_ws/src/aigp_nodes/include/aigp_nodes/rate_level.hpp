// rate_level.hpp -- what a drone in RATE gets when nothing is left to fly it: level on the FC's own attitude at the hover throttle, and
// zero rates when that attitude is stale too. Centred sticks, ANGLE's answer, hold the current bank in RATE. Used by the transmitter's
// guard (fc_link_node, sim_node: TxCore::level) and by guidance on a stale estimate. Never the override switch, never ARM.
#pragma once

#include <yaml-cpp/yaml.h>

#include <array>
#include <vector>

#include "control/control_core.hpp"

namespace aigp {

struct RateLevel {
    static constexpr double ATT_FRESH_S = 0.2;
    bool rate = false;                           // the FC flies RATE: in ANGLE none of this is used
    double kp = 0.0, rate_max_dps = 0.0;
    double idle_throttle = 0.0;
    ctl::RateSticks plant;
    bool curves = false;
    double roll_deg = 0.0, pitch_deg = 0.0, att_t = -1e9, throttle = 0.0;
    std::array<double, 4> q{1.0, 0.0, 0.0, 0.0};
    double q_t = -1e9;

    explicit RateLevel(const YAML::Node& law) {  // the bundle's guidance.law
        rate = !law["angle"].as<bool>();
        kp = law["att_kp"].as<double>();
        rate_max_dps = law["max_rate_dps"].as<double>();
        if (law["idle_throttle"]) idle_throttle = law["idle_throttle"].as<double>();
        for (size_t i = 0; i < 3; ++i) plant.stick_signs[i] = law["stick_signs"][i].as<double>();
    }
    void set_tuning(const std::vector<uint8_t>& rc_tuning) { curves = ctl::decode_rc_tuning(rc_tuning, plant.curves).empty(); }
    void set_attitude(double t, double roll, double pitch) { att_t = t, roll_deg = roll, pitch_deg = pitch; }
    void set_quaternion(double t, const std::array<double, 4>& qq) { q_t = t; q = qq; }

    bool inverted(double now) const {
        if (now - q_t < ATT_FRESH_S) return ctl::body_down_z_quat(q) <= 0.0;
        if (now - att_t < ATT_FRESH_S) return ctl::body_down_z_rp(roll_deg, pitch_deg) <= 0.0;
        return false;
    }

    std::array<double, 4> operator()(double now) const {       // roll, pitch, yaw, throttle
        ctl::V3 s{0.0, 0.0, 0.0};
        const bool inv = inverted(now);
        if (curves) {
            if (now - q_t < ATT_FRESH_S && ctl::body_down_z_quat(q) <= 0.05) {
                s = ctl::level_sticks_quat(plant, kp, rate_max_dps, q);
            } else if (now - att_t < ATT_FRESH_S) {
                s = ctl::level_sticks(plant, kp, rate_max_dps, roll_deg, pitch_deg);
            } else if (now - q_t < ATT_FRESH_S) {
                s = ctl::level_sticks_quat(plant, kp, rate_max_dps, q);
            }
        }
        return {s[0], s[1], s[2], inv ? idle_throttle : throttle};
    }
};

}  // namespace aigp
