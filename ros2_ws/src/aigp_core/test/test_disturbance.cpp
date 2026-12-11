// The simulator's measured disturbances (native/sim/disturbance.hpp): off by default and then bit-identical, and, switched on,
// the numbers the plant file's `pq1_0185_fit` set asks for.
//
//   colcon test --packages-select aigp_core   (or build/aigp_core/test_disturbance)
#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "sim/disturbance.hpp"
#include "sim/quad_plant.hpp"

using aigp::sim::Airframe;
using aigp::sim::Betaflight;
using aigp::sim::Disturbance;
using aigp::sim::DisturbanceCfg;
using aigp::sim::QuadPlant;
using aigp::sim::Sticks;
using aigp::sim::Vec3;

namespace {

double stddev(const std::vector<double>& x) {
    double m = 0.0, v = 0.0;
    for (double a : x) m += a;
    m /= static_cast<double>(x.size());
    for (double a : x) v += (a - m) * (a - m);
    return std::sqrt(v / static_cast<double>(x.size()));
}

// the lag-k autocorrelation of x (mean removed)
double autocorr(const std::vector<double>& x, size_t k) {
    double m = 0.0, c0 = 0.0, ck = 0.0;
    for (double a : x) m += a;
    m /= static_cast<double>(x.size());
    for (size_t i = 0; i + k < x.size(); ++i) ck += (x[i] - m) * (x[i + k] - m);
    for (double a : x) c0 += (a - m) * (a - m);
    return ck / c0;
}

}  // namespace

TEST(Disturbance, TheDefaultTakesNoDrawAndAddsNothing) {
    const DisturbanceCfg off;
    EXPECT_FALSE(off.active());
    Disturbance d(off, 12345);
    for (int k = 0; k < 20000; ++k) d.step(0.001 + 1e-5 * (k % 7));
    EXPECT_EQ(d.draws(), 0) << "an all-off set read the generator " << d.draws() << " times: the simulator's streams would shift";
    EXPECT_EQ(d.push().x(), 0.0);
    EXPECT_EQ(d.push().y(), 0.0);
    EXPECT_EQ(d.push().z(), 0.0);
    EXPECT_EQ(d.level_deg()[0], 0.0);
    EXPECT_EQ(d.level_deg()[1], 0.0);
    EXPECT_EQ(d.imu_delay_s(), 0.0);
    EXPECT_EQ(d.draws(), 0);
    // the sensor-noise constants are the ones sim_node carried before the set existed
    EXPECT_EQ(off.att_noise_tenths, 2.0);
    EXPECT_EQ(off.gyro_noise_counts[0] + off.gyro_noise_counts[1] + off.gyro_noise_counts[2], 24.0);
    EXPECT_EQ(off.acc_noise_counts[0] + off.acc_noise_counts[1] + off.acc_noise_counts[2], 15.0);
    EXPECT_EQ(off.stick_delay_s, 0.0);
    EXPECT_EQ(off.imu_hz, 0.0);
    EXPECT_EQ(off.imu_delay_mean_s, 0.0);
}

TEST(Disturbance, AConstantPushIsExactlyThatPushAndTakesNoDraw) {
    DisturbanceCfg c;
    c.push_ned = {0.0, 0.0, -0.17};
    EXPECT_TRUE(c.active());
    Disturbance d(c, 1);
    for (int k = 0; k < 1000; ++k) d.step(0.002);
    EXPECT_EQ(d.push().z(), -0.17);
    EXPECT_EQ(d.push().x(), 0.0);
    EXPECT_EQ(d.draws(), 0);
}

TEST(Disturbance, TheForceIsAnOUProcessOfTheAskedSigmaAndTau) {
    // the set's vertical force: sigma 0.10 m/s^2, tau 0.24 s; lateral 0.05, 0.26. A step the loop really takes (1 to 20 ms)
    DisturbanceCfg c;
    c.force_sigma = {0.05, 0.05, 0.10};
    c.force_tau_s = {0.26, 0.26, 0.24};
    Disturbance d(c, 7);
    const double dt = 0.005;
    std::vector<double> n, e, dn;
    for (int k = 0; k < 400000; ++k) {            // 2000 s: 8000 correlation times
        d.step(dt);
        n.push_back(d.push().x()), e.push_back(d.push().y()), dn.push_back(d.push().z());
    }
    EXPECT_NEAR(stddev(n), 0.05, 0.05 * 0.05) << "lateral n sigma";
    EXPECT_NEAR(stddev(e), 0.05, 0.05 * 0.05) << "lateral e sigma";
    EXPECT_NEAR(stddev(dn), 0.10, 0.10 * 0.05) << "vertical sigma";
    // the autocorrelation at one tau is 1/e
    const size_t lag = static_cast<size_t>(std::lround(0.24 / dt));
    EXPECT_NEAR(autocorr(dn, lag), std::exp(-1.0), 0.04) << "vertical correlation at tau";
    EXPECT_GT(d.draws(), 0);
}

TEST(Disturbance, TheOUStepDoesNotDependOnHowTheTimeIsSliced) {
    // the same process however the interval is cut: the variance after a long run is sigma^2 for 1 ms and for 20 ms steps
    for (double dt : {0.001, 0.02}) {
        DisturbanceCfg c;
        c.level_sigma_deg = {0.6, 0.6};
        c.level_tau_s = {5.0, 5.0};
        Disturbance d(c, 99);
        std::vector<double> r;
        const int n = static_cast<int>(std::lround(40000.0 / dt));        // 40000 s: 8000 correlation times
        const int every = static_cast<int>(std::lround(5.0 / dt));        // one in a tau: nearly independent
        for (int k = 0; k < n; ++k) {
            d.step(dt);
            if (k % every == 0) r.push_back(d.level_deg()[0]);
        }
        EXPECT_NEAR(stddev(r), 0.6, 0.6 * 0.06) << "step " << dt << " s";
    }
}

TEST(Disturbance, TheImuDelayIsExponentialOfTheAskedMean) {
    DisturbanceCfg c;
    c.imu_delay_mean_s = 0.0024;
    Disturbance d(c, 3);
    std::vector<double> x;
    for (int k = 0; k < 200000; ++k) x.push_back(d.imu_delay_s());
    double m = 0.0;
    for (double a : x) m += a;
    m /= static_cast<double>(x.size());
    EXPECT_NEAR(m, 0.0024, 0.0024 * 0.02);
    EXPECT_NEAR(stddev(x), 0.0024, 0.0024 * 0.03) << "an exponential's std is its mean";
    // two such delays apart: the interval's std is sqrt(2) times the mean, 3.4 ms, the link's measured 3.35
    std::vector<double> iv;
    for (size_t k = 1; k < x.size(); ++k) iv.push_back(x[k] - x[k - 1]);
    EXPECT_NEAR(stddev(iv), std::sqrt(2.0) * 0.0024, 0.0001);
}

TEST(Disturbance, ASameSeedIsTheSameDisturbance) {
    DisturbanceCfg c;
    c.force_sigma = {0.05, 0.05, 0.10};
    c.level_sigma_deg = {0.6, 0.6};
    Disturbance a(c, 5), b(c, 5), other(c, 6);
    for (int k = 0; k < 500; ++k) {
        a.step(0.004), b.step(0.004), other.step(0.004);
    }
    EXPECT_EQ(a.push().z(), b.push().z());
    EXPECT_EQ(a.level_deg()[1], b.level_deg()[1]);
    EXPECT_NE(a.push().z(), other.push().z());
}

// ---- the plant's one new method: the FC's level changed in flight ----

namespace {
Airframe gollum() {
    Airframe af;
    af.v_ref = 23.2;
    return af;
}

QuadPlant hovering(const Betaflight& fc) {
    QuadPlant q(gollum(), fc);
    q.reset(Vec3(0.0, 0.0, -3.0), 0.0, true);
    return q;
}

void fly3s(QuadPlant& q, double roll_stick) {
    Sticks s;
    s.roll = roll_stick, s.armed = true;
    for (int k = 0; k < 3000; ++k) {
        s.throttle = gollum().hover_throttle * gollum().v_ref / q.voltage();      // the stack's hover law at the pack's voltage
        q.step(0.001, s);
    }
}
}  // namespace

TEST(QuadPlantLevel, NeverCallingTheSetterAndSettingZeroAreTheSameFlightToTheBit) {
    QuadPlant a = hovering(Betaflight()), b = hovering(Betaflight());
    b.set_att_bias_deg(0.0, 0.0);
    fly3s(a, 0.1), fly3s(b, 0.1);
    EXPECT_EQ(a.p().x(), b.p().x());
    EXPECT_EQ(a.p().y(), b.p().y());
    EXPECT_EQ(a.p().z(), b.p().z());
    EXPECT_EQ(a.q().w(), b.q().w());
    EXPECT_EQ(a.q().x(), b.q().x());
    EXPECT_EQ(a.q().y(), b.q().y());
}

TEST(QuadPlantLevel, ABiasSetInFlightIsTheBiasBuiltIn) {
    Betaflight biased;
    biased.att_bias_deg = {0.8, -0.5};
    QuadPlant built = hovering(biased), set = hovering(Betaflight());
    set.set_att_bias_deg(0.8, -0.5);
    fly3s(built, 0.0), fly3s(set, 0.0);
    EXPECT_EQ(built.p().x(), set.p().x());
    EXPECT_EQ(built.p().y(), set.p().y());
    EXPECT_EQ(built.q().x(), set.q().x());
    EXPECT_EQ(built.q().y(), set.q().y());
    // and it is a real tilt: the FC holds its own level, so the truth sits off it by about the bias
    const Vec3 rpy = set.rpy() * (180.0 / 3.14159265358979323846);
    EXPECT_NEAR(rpy.x(), -0.8, 0.15);
    EXPECT_NEAR(rpy.y(), 0.5, 0.15);
}
