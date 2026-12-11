// The IMU model (native/sim/sensors/imu.hpp) against closed forms (docs/architecture/simulator.md
// §8): the truth through the chip's filter, white noise's Allan deviation, the bias walk's growth,
// the vibration's frequencies and its speed-squared scaling, the anti-alias filter's cutoff, the seed.
//
//   colcon test --packages-select aigp_core   (or build/aigp_core/test_imu)
#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <vector>

#include "sim/sensors/imu.hpp"

using aigp::sim::Imu;
using aigp::sim::ImuParams;
using aigp::sim::ImuSample;
using Vec3 = Eigen::Vector3d;

namespace {

constexpr double PI = 3.14159265358979323846, DEG = PI / 180.0, DT = 1.0 / 8000.0;

ImuParams quiet() {
    ImuParams p;
    p.gyro_noise_dps.setZero();
    p.acc_noise_mss.setZero();
    p.gyro_bias_walk_dps.setZero();
    p.acc_bias_walk_mss.setZero();
    return p;
}

std::array<double, 4> rotors(double w) { return {w, w, w, w}; }

// the amplitude of x at frequency f (a single DFT bin over a whole number of periods, near enough)
double amplitude_at(const std::vector<double>& x, double f, double dt) {
    std::complex<double> s = 0;
    for (size_t n = 0; n < x.size(); ++n) s += x[n] * std::exp(std::complex<double>(0, -2 * PI * f * n * dt));
    return 2.0 * std::abs(s) / x.size();
}

// non-overlapping Allan deviation of x (samples dt apart) at tau
double allan(const std::vector<double>& x, double dt, double tau) {
    const size_t m = static_cast<size_t>(std::lround(tau / dt)), k = x.size() / m;
    std::vector<double> means(k, 0.0);
    for (size_t i = 0; i < k; ++i) {
        for (size_t j = 0; j < m; ++j) means[i] += x[i * m + j];
        means[i] /= m;
    }
    double s = 0.0;
    for (size_t i = 0; i + 1 < k; ++i) s += (means[i + 1] - means[i]) * (means[i + 1] - means[i]);
    return std::sqrt(0.5 * s / (k - 1));
}

}  // namespace

TEST(Imu, NoiseFreeItIsTheTruth) {
    Imu imu(quiet());
    const Vec3 f(0.3, -0.2, -9.8), w(0.1, -0.05, 0.4);
    ImuSample s;
    for (int k = 0; k < 2000; ++k) s = imu.step(DT, f, w, rotors(800.0));
    EXPECT_LT((s.acc_mss - f).norm(), 1e-12);
    EXPECT_LT((s.gyro_rads - w).norm(), 1e-12);
}

TEST(Imu, WhiteNoiseHasItsAllanDeviation) {
    // sigma(tau) = N / sqrt(tau): the noise density is Allan's random-walk coefficient
    ImuParams p = quiet();
    p.gyro_noise_dps = Vec3(0.0028, 0.0028, 0.0028);
    p.acc_noise_mss = Vec3(6.9e-4, 6.9e-4, 6.9e-4);
    Imu imu(p);
    std::vector<double> gx, az;
    for (int k = 0; k < 8000 * 200; ++k) {
        const ImuSample s = imu.step(DT, Vec3::Zero(), Vec3::Zero(), rotors(0.0));
        gx.push_back(s.gyro_rads.x() / DEG);
        az.push_back(s.acc_mss.z());
    }
    for (double tau : {0.02, 0.05}) {   // 10000 and 4000 blocks: the estimate within 0.7 and 1.1 %, 1 sigma
        EXPECT_NEAR(allan(gx, DT, tau), 0.0028 / std::sqrt(tau), 0.04 * 0.0028 / std::sqrt(tau)) << "tau " << tau;
        EXPECT_NEAR(allan(az, DT, tau), 6.9e-4 / std::sqrt(tau), 0.04 * 6.9e-4 / std::sqrt(tau)) << "tau " << tau;
    }
}

TEST(Imu, TheBiasWalksAsItsDensitySays) {
    // after T seconds a random walk of K / sqrt(s) has spread K^2 T, over many seeds
    ImuParams p = quiet();
    p.gyro_bias_walk_dps = Vec3(1e-3, 1e-3, 1e-3);
    const double T = 10.0, dt = 0.01;
    double sum2 = 0.0;
    const int seeds = 400;
    for (int k = 0; k < seeds; ++k) {
        p.seed = 1000 + k;
        Imu imu(p);
        ImuSample s;
        for (int n = 0; n < static_cast<int>(T / dt); ++n) s = imu.step(dt, Vec3::Zero(), Vec3::Zero(), rotors(0.0));
        sum2 += std::pow(s.gyro_rads.y() / DEG, 2);
    }
    EXPECT_NEAR(sum2 / seeds, 1e-6 * T, 0.15 * 1e-6 * T);
}

TEST(Imu, VibrationIsAtTheRotorsSpeedAndItsBladePassAndGoesWithItSquared) {
    ImuParams p = quiet();
    p.vib_acc_1x_mss = Vec3(0, 0, 2.0);
    p.vib_acc_3x_mss = Vec3(0, 0, 1.0);
    p.vib_omega_ref = 800.0;
    p.aaf_hz = 1e6;                      // the chip's filter out of it, to read the amplitudes plainly
    auto run = [&](double w) {
        Imu imu(p);
        std::vector<double> z;
        for (int k = 0; k < 8000; ++k) z.push_back(imu.step(DT, Vec3::Zero(), Vec3::Zero(), {w, w, w, w}).acc_mss.z());
        return z;
    };
    const std::vector<double> z = run(800.0);
    const double f1 = 800.0 / (2 * PI);
    // four rotors at one speed, random phases: the sum's amplitude is between 0 and 4x one rotor's
    const double a1 = amplitude_at(z, f1, DT), a3 = amplitude_at(z, 3 * f1, DT), off = amplitude_at(z, 2 * f1, DT);
    EXPECT_GT(a1, 0.5);
    EXPECT_LT(a1, 8.0 + 1e-9);
    EXPECT_GT(a3, 0.25);
    EXPECT_LT(off, 0.02 * a1);
    // half the speed, a quarter of the amplitude (at its own frequency)
    const std::vector<double> h = run(400.0);
    EXPECT_NEAR(amplitude_at(h, 400.0 / (2 * PI), DT) / a1, 0.25, 0.01);
}

TEST(Imu, TheChipsAntiAliasFilterIsAt258Hz) {
    ImuParams p = quiet();
    auto gain_at = [&](double f) {
        Imu imu(p);
        std::vector<double> y;
        for (int k = 0; k < 16000; ++k) {
            const double x = std::sin(2 * PI * f * k * DT);
            const ImuSample s = imu.step(DT, Vec3(0, 0, x), Vec3::Zero(), rotors(0.0));
            if (k >= 8000) y.push_back(s.acc_mss.z());
        }
        return amplitude_at(y, f, DT);
    };
    EXPECT_NEAR(gain_at(258.0), 1.0 / std::sqrt(2.0), 0.01);
    EXPECT_NEAR(gain_at(20.0), 1.0, 0.005);
    EXPECT_LT(gain_at(2000.0), 0.03);
}

TEST(Imu, TheSameSeedGivesTheSameSamples) {
    ImuParams p;
    p.vib_acc_3x_mss = Vec3(0.5, 0.5, 1.0);
    Imu a(p), b(p);
    p.seed = 2;
    Imu c(p);
    double d_same = 0.0, d_other = 0.0;
    for (int k = 0; k < 1000; ++k) {
        const ImuSample sa = a.step(DT, Vec3(0, 0, -9.8), Vec3::Zero(), rotors(800.0));
        const ImuSample sb = b.step(DT, Vec3(0, 0, -9.8), Vec3::Zero(), rotors(800.0));
        const ImuSample sc = c.step(DT, Vec3(0, 0, -9.8), Vec3::Zero(), rotors(800.0));
        d_same += (sa.acc_mss - sb.acc_mss).norm() + (sa.gyro_rads - sb.gyro_rads).norm();
        d_other += (sa.acc_mss - sc.acc_mss).norm();
    }
    EXPECT_EQ(d_same, 0.0);
    EXPECT_GT(d_other, 1.0);
}

// ---- the MSP link's gyro errors (MspGyro): the real flights' scale, bias walk and rotor-vibration noise ----

using aigp::sim::MspGyro;
using aigp::sim::MspGyroParams;

TEST(MspGyro, OffItIsTheTruthAndTakesNoDraw) {
    MspGyroParams p;
    EXPECT_FALSE(p.on());
    MspGyro g(p);
    const Vec3 w(0.3, -0.2, 1.1);
    for (int k = 0; k < 100; ++k) EXPECT_EQ((g.step(0.005, w, 800.0) - w).norm(), 0.0);
}

TEST(MspGyro, ScaleAndTurnOnBiasAreDrawnOnceARunWithinTheirBounds) {
    MspGyroParams p;
    p.scale_err_max = Vec3::Constant(0.005);
    p.bias0_sigma_dps = Vec3::Constant(0.03);
    double s2 = 0.0, b2 = 0.0, smax = 0.0;
    const int runs = 2000;
    for (int k = 0; k < runs; ++k) {
        p.seed = 1 + k;
        MspGyro g(p);
        for (int a = 0; a < 3; ++a) {
            smax = std::max(smax, std::abs(g.scale()(a) - 1.0));
            s2 += std::pow(g.scale()(a) - 1.0, 2);
            b2 += std::pow(g.bias_rads()(a) / DEG, 2);
        }
        // the sample carries them, with no walk and no noise
        const Vec3 w(0.5, 0.0, -0.5), y = g.step(0.005, w, 800.0);
        for (int a = 0; a < 3; ++a) EXPECT_NEAR(y(a), g.scale()(a) * w(a) + g.bias_rads()(a), 1e-12);
    }
    EXPECT_LE(smax, 0.005);
    EXPECT_NEAR(std::sqrt(s2 / (3 * runs)), 0.005 / std::sqrt(3.0), 0.05 * 0.005);   // uniform: sd = max / sqrt 3
    EXPECT_NEAR(std::sqrt(b2 / (3 * runs)), 0.03, 0.05 * 0.03);
}

TEST(MspGyro, TheBiasWalksAsStaticPlusFlightDensityAtItsActivity) {
    // K = 1e-3 at rest, plus 3e-3 at the hover's speed: at half the hover speed a = 1/4, so 1.75e-3
    MspGyroParams p;
    p.bias_walk_dps = Vec3::Constant(1e-3);
    p.bias_walk_flight_dps = Vec3::Constant(3e-3);
    const double T = 10.0, dt = 0.005;
    double at_rest = 0.0, half = 0.0;
    const int seeds = 300;
    for (int k = 0; k < seeds; ++k) {
        p.seed = 50 + k;
        MspGyro a(p), b(p);
        Vec3 ya, yb;
        for (int n = 0; n < static_cast<int>(T / dt); ++n) ya = a.step(dt, Vec3::Zero(), 0.0), yb = b.step(dt, Vec3::Zero(), 400.0);
        at_rest += std::pow(ya.y() / DEG, 2);
        half += std::pow(yb.y() / DEG, 2);
    }
    EXPECT_NEAR(at_rest / seeds, 1e-6 * T, 0.2 * 1e-6 * T);
    EXPECT_NEAR(half / seeds, std::pow(1.75e-3, 2) * T, 0.2 * std::pow(1.75e-3, 2) * T);
}

TEST(MspGyro, VibrationNoiseIsZeroOnThePadAndTheDensityAtTheHoverAndGrowsAsOmegaToTheFourthInVariance) {
    MspGyroParams p;
    p.flight_noise_dps = Vec3::Constant(0.05);
    const double dt = 1.0 / 8000.0;
    MspGyro g(p);
    for (int k = 0; k < 100; ++k) EXPECT_EQ(g.step(dt, Vec3::Zero(), 0.0).norm(), 0.0);
    auto var_at = [&](double omega) {
        MspGyro m(p);
        double s2 = 0.0;
        const int n = 80000;
        for (int k = 0; k < n; ++k) s2 += std::pow(m.step(dt, Vec3::Zero(), omega).x() / DEG, 2);
        return s2 / n;
    };
    const double full = var_at(800.0);
    EXPECT_NEAR(full, 0.05 * 0.05 / dt, 0.03 * 0.05 * 0.05 / dt);   // density^2 / dt a sample
    EXPECT_NEAR(var_at(400.0) / full, 1.0 / 16.0, 0.01);            // a = 1/4, variance a^2
}

TEST(MspGyro, TheSameSeedGivesTheSameStreamAndTheChipsStreamIsUntouched) {
    MspGyroParams p;
    p.flight_noise_dps = Vec3::Constant(0.05);
    p.scale_err_max = Vec3::Constant(0.005);
    p.bias_walk_dps = Vec3::Constant(1e-3);
    MspGyro a(p), b(p);
    p.seed = 2;
    MspGyro c(p);
    double same = 0.0, other = 0.0;
    for (int k = 0; k < 500; ++k) {
        const Vec3 ya = a.step(0.005, Vec3(0.1, 0, 0), 800.0), yb = b.step(0.005, Vec3(0.1, 0, 0), 800.0), yc = c.step(0.005, Vec3(0.1, 0, 0), 800.0);
        same += (ya - yb).norm();
        other += (ya - yc).norm();
    }
    EXPECT_EQ(same, 0.0);
    EXPECT_GT(other, 0.1);
}

TEST(MspGyro, PadNoiseIsOnlyOnThePadAndItsDensityIsFloorPlusSlopeTimesA) {
    MspGyroParams p;
    p.pad_gyro_floor_dps = Vec3::Constant(0.02);
    p.pad_gyro_slope_dps = Vec3::Constant(0.10);
    p.pad_acc_floor_mss = Vec3::Constant(0.01);
    p.pad_acc_slope_mss = Vec3::Constant(0.05);
    EXPECT_TRUE(p.on());
    const double dt = 1.0 / 8000.0;
    const int n = 80000;
    // off the pad: nothing, in either sensor, and no draw taken
    MspGyro off(p);
    for (int k = 0; k < 100; ++k) {
        EXPECT_EQ(off.step(dt, Vec3::Zero(), 400.0, false).norm(), 0.0);
        EXPECT_EQ(off.pad_acc(dt, 400.0, false).norm(), 0.0);
    }
    // on the pad at half the hover's speed (a = 1/4): density floor + slope a, per sample sd density / sqrt(dt)
    MspGyro g(p);
    double sg = 0.0, sa = 0.0;
    for (int k = 0; k < n; ++k) {
        sg += std::pow(g.step(dt, Vec3::Zero(), 400.0, true).y() / DEG, 2);
        sa += std::pow(g.pad_acc(dt, 400.0, true).z(), 2);
    }
    EXPECT_NEAR(sg / n, std::pow(0.02 + 0.10 * 0.25, 2) / dt, 0.04 * std::pow(0.045, 2) / dt);
    EXPECT_NEAR(sa / n, std::pow(0.01 + 0.05 * 0.25, 2) / dt, 0.04 * std::pow(0.0225, 2) / dt);
}
