// The IMU as Betaflight samples it: see imu.hpp.
#include "sim/sensors/imu.hpp"

#include <cmath>

namespace aigp {
namespace sim {

namespace {
constexpr double PI = 3.14159265358979323846, DEG = PI / 180.0;

// splitmix64: the generator, small and the same everywhere
uint64_t next(uint64_t& s) {
    uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
double uniform(uint64_t& s) { return (next(s) >> 11) * (1.0 / 9007199254740992.0); }   // [0, 1)
}  // namespace

Imu::Imu(const ImuParams& p) : p_(p) { reset(); }

void Imu::reset() {
    rng_ = p_.seed;
    have_spare_ = false;
    gyro_bias_ = p_.gyro_bias0_dps * DEG;
    acc_bias_ = p_.acc_bias0_mss;
    for (size_t m = 0; m < 4; ++m) {
        phase_[m] = 2 * PI * uniform(rng_);
        for (int k = 0; k < 3; ++k) {
            axis_phase_1x_[m](k) = 2 * PI * uniform(rng_);
            axis_phase_3x_[m](k) = 2 * PI * uniform(rng_);
        }
    }
    aaf_gyro_ = Biquad();
    aaf_acc_ = Biquad();
    designed_dt_ = 0.0;
}

double Imu::normal() {
    // Marsaglia's polar method on the generator's uniforms
    if (have_spare_) {
        have_spare_ = false;
        return spare_;
    }
    double u, v, s;
    do {
        u = 2.0 * uniform(rng_) - 1.0;
        v = 2.0 * uniform(rng_) - 1.0;
        s = u * u + v * v;
    } while (s >= 1.0 || s == 0.0);
    const double m = std::sqrt(-2.0 * std::log(s) / s);
    spare_ = v * m;
    have_spare_ = true;
    return u * m;
}

void Imu::design(double dt) {
    // second-order Butterworth low-pass by the bilinear transform, prewarped
    const double w = std::tan(PI * p_.aaf_hz * dt), q = 1.0 / std::sqrt(2.0);
    const double n = 1.0 / (1.0 + w / q + w * w);
    Biquad b;
    b.b0 = w * w * n;
    b.b1 = 2.0 * b.b0;
    b.b2 = b.b0;
    b.a1 = 2.0 * (w * w - 1.0) * n;
    b.a2 = (1.0 - w / q + w * w) * n;
    for (Biquad* f : {&aaf_gyro_, &aaf_acc_}) {
        f->b0 = b.b0, f->b1 = b.b1, f->b2 = b.b2, f->a1 = b.a1, f->a2 = b.a2;
    }
    designed_dt_ = dt;
}

Eigen::Vector3d Imu::Biquad::apply(const Eigen::Vector3d& x) {
    if (!primed) {   // start settled on the first sample: no transient from zero
        x1 = x2 = y1 = y2 = x;
        primed = true;
    }
    const Eigen::Vector3d y = b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
    x2 = x1, x1 = x, y2 = y1, y1 = y;
    return y;
}

ImuSample Imu::step(double dt, const Eigen::Vector3d& specific_force, const Eigen::Vector3d& body_rates,
                    const std::array<double, 4>& omega) {
    if (dt != designed_dt_) design(dt);
    // the biases walk
    for (int k = 0; k < 3; ++k) {
        gyro_bias_(k) += p_.gyro_bias_walk_dps(k) * DEG * std::sqrt(dt) * normal();
        acc_bias_(k) += p_.acc_bias_walk_mss(k) * std::sqrt(dt) * normal();
    }
    // the rotors' vibration
    Eigen::Vector3d vib_acc = Eigen::Vector3d::Zero(), vib_gyro = Eigen::Vector3d::Zero();
    for (size_t m = 0; m < 4; ++m) {
        phase_[m] = std::fmod(phase_[m] + omega[m] * dt, 2 * PI);
        const double r = omega[m] / p_.vib_omega_ref, g = r * r;
        for (int k = 0; k < 3; ++k) {
            const double s1 = std::sin(phase_[m] + axis_phase_1x_[m](k)), s3 = std::sin(3.0 * phase_[m] + axis_phase_3x_[m](k));
            vib_acc(k) += g * (p_.vib_acc_1x_mss(k) * s1 + p_.vib_acc_3x_mss(k) * s3);
            vib_gyro(k) += g * (p_.vib_gyro_1x_dps(k) * s1 + p_.vib_gyro_3x_dps(k) * s3) * DEG;
        }
    }
    // white noise, N / sqrt(dt) a sample
    Eigen::Vector3d n_acc, n_gyro;
    for (int k = 0; k < 3; ++k) {
        n_gyro(k) = p_.gyro_noise_dps(k) * DEG / std::sqrt(dt) * normal();
        n_acc(k) = p_.acc_noise_mss(k) / std::sqrt(dt) * normal();
    }
    ImuSample s;
    s.gyro_rads = p_.gyro_T * body_rates + gyro_bias_ + vib_gyro + n_gyro;
    s.acc_mss = p_.acc_T * specific_force + acc_bias_ + vib_acc + n_acc;
    if (p_.aaf_hz * dt < 0.45) {   // a filter above the sampling's Nyquist is no filter at that rate
        s.gyro_rads = aaf_gyro_.apply(s.gyro_rads);
        s.acc_mss = aaf_acc_.apply(s.acc_mss);
    }
    return s;
}

MspGyro::MspGyro(const MspGyroParams& p) : p_(p) { reset(); }

void MspGyro::reset() {
    rng_ = p_.seed * 0x2545F4914F6CDD1DULL + 0x51ED270B0B8DD0B5ULL;   // its own stream, not the chip model's
    have_spare_ = false;
    scale_.setOnes();
    bias_.setZero();
    for (int k = 0; k < 3; ++k) {   // the per-run draws, in a fixed order; none is taken for a term that is off
        if (p_.scale_err_max(k) > 0.0) scale_(k) += p_.scale_err_max(k) * (2.0 * uniform(rng_) - 1.0);
        if (p_.bias0_sigma_dps(k) > 0.0) bias_(k) = p_.bias0_sigma_dps(k) * DEG * normal();
    }
}

double MspGyro::normal() {
    if (have_spare_) {
        have_spare_ = false;
        return spare_;
    }
    double u, v, s;
    do {
        u = 2.0 * uniform(rng_) - 1.0;
        v = 2.0 * uniform(rng_) - 1.0;
        s = u * u + v * v;
    } while (s >= 1.0 || s == 0.0);
    const double m = std::sqrt(-2.0 * std::log(s) / s);
    spare_ = v * m;
    have_spare_ = true;
    return u * m;
}

Eigen::Vector3d MspGyro::step(double dt, const Eigen::Vector3d& w, double omega, bool pad) {
    const double r = omega / p_.omega_ref, a = r * r;
    Eigen::Vector3d out;
    for (int k = 0; k < 3; ++k) {
        const double walk = p_.bias_walk_dps(k) + a * p_.bias_walk_flight_dps(k);
        if (walk > 0.0) bias_(k) += walk * DEG * std::sqrt(dt) * normal();
        // the vibration: white, its density at the hover's speed, grown with a
        const double vib = p_.flight_noise_dps(k) > 0.0 ? p_.flight_noise_dps(k) * a * DEG / std::sqrt(dt) * normal() : 0.0;
        const double pd = pad ? p_.pad_gyro_floor_dps(k) + p_.pad_gyro_slope_dps(k) * a : 0.0;
        const double padn = pd > 0.0 ? pd * DEG / std::sqrt(dt) * normal() : 0.0;
        out(k) = scale_(k) * w(k) + bias_(k) + vib + padn;
    }
    return out;
}

Eigen::Vector3d MspGyro::pad_acc(double dt, double omega, bool pad) {
    Eigen::Vector3d out = Eigen::Vector3d::Zero();
    if (!pad) return out;
    const double r = omega / p_.omega_ref, a = r * r;
    for (int k = 0; k < 3; ++k) {
        const double d = p_.pad_acc_floor_mss(k) + p_.pad_acc_slope_mss(k) * a;
        if (d > 0.0) out(k) = d / std::sqrt(dt) * normal();
    }
    return out;
}

}  // namespace sim
}  // namespace aigp
