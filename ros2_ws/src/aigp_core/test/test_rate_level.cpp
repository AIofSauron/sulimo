// The transmitter's answer to a silent controller in RATE (TxCore::level over ctl::level_sticks): centred sticks hold a bank there,
// so the guard levels on the FC's own attitude at the hover throttle.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>

#include "control/control_core.hpp"
#include "fc_link/fc_link_core.hpp"

using aigp::fc_link::TxCore;

namespace {
// MSP_RC_TUNING of Gollum's FC (tools/replay/cases.yaml)
const std::vector<uint8_t> TUNING = {55, 0, 75, 75, 70, 0, 54, 68, 114, 6, 0, 57, 55, 0, 0, 100, 206, 7, 206, 7, 206, 7, 0};
const double KP = 4.0, RATE_MAX = 120.0;

ctl::RateSticks plant() {
    ctl::RateSticks p;
    EXPECT_EQ(ctl::decode_rc_tuning(TUNING, p.curves), "");
    return p;
}
}  // namespace

TEST(RateTuning, TheUnusableRepliesSayWhy) {
    std::array<ctl::RateCurve, 3> c;
    ASSERT_EQ(ctl::decode_rc_tuning(TUNING, c), "");
    EXPECT_EQ(c[0].rc_rate, 55.0);
    EXPECT_EQ(c[1].srate, 75.0);
    EXPECT_EQ(c[2].rc_rate, 57.0);
    EXPECT_EQ(c[2].srate, 70.0);
    EXPECT_EQ(c[0].rate_limit, 1998.0);
    EXPECT_NE(ctl::decode_rc_tuning({}, c).find("0 bytes"), std::string::npos);
    std::vector<uint8_t> t = TUNING;
    t[22] = 3;                                   // ACTUAL
    EXPECT_NE(ctl::decode_rc_tuning(t, c).find("rates_type 3"), std::string::npos);
    t = TUNING;
    t[12] = 0;                                   // no pitch rate
    EXPECT_NE(ctl::decode_rc_tuning(t, c), "");
}

TEST(LevelSticks, EachSignTurnsBackAndLevelIsCentred) {
    const ctl::RateSticks p = plant();
    const ctl::V3 zero = ctl::level_sticks(p, KP, RATE_MAX, 0.0, 0.0);
    EXPECT_EQ(zero[0], 0.0);
    EXPECT_EQ(zero[1], 0.0);
    // Betaflight: roll right +, pitch nose down +; stick right rolls right, stick forward (+) puts the nose down
    for (const double s : {-1.0, 1.0}) {
        EXPECT_LT(s * ctl::level_sticks(p, KP, RATE_MAX, 20.0 * s, 0.0)[0], 0.0);
        EXPECT_LT(s * ctl::level_sticks(p, KP, RATE_MAX, 0.0, 20.0 * s)[1], 0.0);
        EXPECT_NEAR(p.curves[0].rate_dps(ctl::level_sticks(p, KP, RATE_MAX, 20.0 * s, 0.0)[0]), -KP * 20.0 * s, 1e-6);
        EXPECT_NEAR(p.curves[1].rate_dps(ctl::level_sticks(p, KP, RATE_MAX, 0.0, 70.0 * s)[1]), -RATE_MAX * s, 1e-6);
    }
    EXPECT_EQ(ctl::level_sticks(p, KP, RATE_MAX, 20.0, -20.0)[2], 0.0);
}

TEST(TxCoreLevel, TheGuardFliesABankedDroneLevelAtTheHoverThrottle) {
    const ctl::RateSticks p = plant();
    for (const double s : {-1.0, 1.0}) {
        double roll = 40.0 * s, pitch = -35.0 * s;
        TxCore tx(100.0, 8, 0.55, 1.0, 2.0, aigp::fc_link::IDX_AUX1);
        tx.level = [&](double) {
            const ctl::V3 k = ctl::level_sticks(p, KP, RATE_MAX, roll, pitch);
            return std::array<double, 4>{k[0], k[1], k[2], 0.215};
        };
        tx.guard_state(true, true);
        tx.set_control(1.0, 0.6, -0.4, 0.2, 0.4);              // a turn, and then silence
        tx.beat(1.0);
        const long gen = tx.guard_start(0.2, 0.165);
        double t = 1.0, next = 1.0;
        bool fired = false;
        for (; t < 3.0; t += 0.01) {
            if (t >= next) {
                const int r = tx.guard_tick(gen, t);
                EXPECT_EQ(r == 1, t - 1.0 > 0.2) << t;
                fired = fired || r == 1;
                next += TxCore::GUARD_PERIOD_S;
            }
            const std::vector<int> rc = tx.frame(t).rc;
            EXPECT_EQ(rc[4], aigp::fc_link::AUX_LOW);          // ARM and the aux channels as they were
            EXPECT_EQ(rc[5], aigp::fc_link::AUX_LOW);
            if (!fired) continue;
            EXPECT_EQ(rc[2], 1215);
            roll += 0.01 * p.curves[0].rate_dps((rc[0] - 1500) / 500.0);
            pitch += 0.01 * p.curves[1].rate_dps((rc[1] - 1500) / 500.0);
        }
        EXPECT_LT(std::fabs(roll), 1.0);
        EXPECT_LT(std::fabs(pitch), 1.0);
        EXPECT_EQ(tx.snapshot()[3], 1500);
    }
}

TEST(TxCoreLevel, AStaleFrameIsLevelledAnewAndADryRunStaysAtIdle) {
    TxCore tx(100.0, 8, 0.06, 1.0, 0.25, aigp::fc_link::IDX_AUX1);       // the dry run's cap (bundle.py)
    double stick = -0.3;
    tx.level = [&](double) { return std::array<double, 4>{stick, 0.0, 0.0, 0.215}; };
    tx.set_control(1.0, 0.5, 0.0, 0.0, 0.0);
    EXPECT_EQ(tx.frame(1.1).rc[0], 1750);                      // a fresh command is the command
    EXPECT_EQ(tx.frame(1.1).rc[2], 1000);
    tx.guard_state(true, true);
    EXPECT_EQ(tx.frame(1.4).rc[0], 1350);
    EXPECT_EQ(tx.frame(1.4).rc[2], 1060);
    stick = 0.1;
    EXPECT_EQ(tx.frame(1.41).rc[0], 1550);
    EXPECT_TRUE(tx.frame(1.42).stale);
}

TEST(LevelSticks, InvertedAndGimbalLockRecoverUprightOnSo3) {
    const ctl::RateSticks p = plant();
    // Inverted 150 deg roll + 20 deg nose-down pitch: body_down_z <= 0, and SO(3) rates drive b3.z back to +1
    EXPECT_LT(ctl::body_down_z_rp(150.0, 20.0), 0.0);
    EXPECT_LT(ctl::body_down_z_rp(180.0, 0.0), 0.0);
    EXPECT_GT(ctl::body_down_z_rp(20.0, -15.0), 0.0);

    // Closed-loop SO(3) integration of level_sticks_quat from inverted + pitch=+-90 deg gimbal lock
    const double rad = M_PI / 180.0;
    const std::array<std::array<double, 4>, 3> starts = {{
        // 150 deg roll + 20 deg pitch (inverted)
        {std::cos(75.0 * rad) * std::cos(10.0 * rad), std::sin(75.0 * rad) * std::cos(10.0 * rad),
         std::cos(75.0 * rad) * std::sin(10.0 * rad), -std::sin(75.0 * rad) * std::sin(10.0 * rad)},
        // exact 180 deg roll flip
        {0.0, 1.0, 0.0, 0.0},
        // exact -90 deg pitch gimbal lock
        {std::cos(-45.0 * rad), 0.0, std::sin(-45.0 * rad), 0.0},
    }};
    for (std::array<double, 4> q : starts) {
        if (q[0] == 0.0 && q[1] == 1.0) EXPECT_LT(ctl::body_down_z_quat(q), -0.99);
        for (int k = 0; k < 250; ++k) {
            const ctl::V3 s = ctl::level_sticks_quat(p, KP, 300.0, q);
            const double wx = p.curves[0].rate_dps(s[0]) * rad;
            const double wy = -p.curves[1].rate_dps(s[1]) * rad;
            const double wn = std::hypot(wx, wy);
            if (wn > 1e-9) {
                const double half = 0.5 * wn * 0.01;
                const double sh = std::sin(half) / wn;
                const double dw = std::cos(half), dx = wx * sh, dy = wy * sh;
                const std::array<double, 4> nq = {
                    q[0] * dw - q[1] * dx - q[2] * dy,
                    q[0] * dx + q[1] * dw - q[3] * dy,
                    q[0] * dy + q[2] * dw + q[3] * dx,
                    q[3] * dw + q[1] * dy - q[2] * dx,
                };
                const double n = std::sqrt(nq[0] * nq[0] + nq[1] * nq[1] + nq[2] * nq[2] + nq[3] * nq[3]);
                for (int i = 0; i < 4; ++i) q[i] = nq[i] / n;
            }
        }
        EXPECT_GT(ctl::body_down_z_quat(q), 0.99);
    }
}
