#include "sim/disturbance.hpp"

#include <cmath>

namespace aigp {
namespace sim {

bool DisturbanceCfg::active() const {
    for (double x : push_ned)
        if (x != 0.0) return true;
    for (double x : force_sigma)
        if (x > 0.0) return true;
    for (double x : level_sigma_deg)
        if (x > 0.0) return true;
    return false;
}

void OrnsteinUhlenbeck::step(double dt, double z) {
    if (!on() || dt <= 0.0) return;
    const double a = std::exp(-dt / tau_);
    x_ = a * x_ + sigma_ * std::sqrt(1.0 - a * a) * z;
}

Disturbance::Disturbance(const DisturbanceCfg& cfg, uint32_t seed) : cfg_(cfg), rng_(seed) {
    for (size_t k = 0; k < 3; ++k) {
        force_[k] = OrnsteinUhlenbeck(cfg.force_sigma[k], cfg.force_tau_s[k]);
        if (force_[k].on()) force_[k].set(cfg.force_sigma[k] * normal());      // a stationary start
    }
    for (size_t k = 0; k < 2; ++k) {
        level_[k] = OrnsteinUhlenbeck(cfg.level_sigma_deg[k], cfg.level_tau_s[k]);
        if (level_[k].on()) level_[k].set(cfg.level_sigma_deg[k] * normal());
    }
}

void Disturbance::step(double dt) {
    for (auto& p : force_)
        if (p.on()) p.step(dt, normal());
    for (auto& p : level_)
        if (p.on()) p.step(dt, normal());
}

Vec3 Disturbance::push() const {
    return Vec3(cfg_.push_ned[0] + force_[0].value(), cfg_.push_ned[1] + force_[1].value(), cfg_.push_ned[2] + force_[2].value());
}

std::array<double, 2> Disturbance::level_deg() const { return {level_[0].value(), level_[1].value()}; }

double Disturbance::imu_delay_s() {
    if (cfg_.imu_delay_mean_s <= 0.0) return 0.0;
    std::exponential_distribution<double> e(1.0 / cfg_.imu_delay_mean_s);
    ++draws_;
    return e(rng_);
}

}  // namespace sim
}  // namespace aigp
