// The console's lap time (control/lap_timer.hpp): first-gate plane crossings, interpolated, in the through direction only.
#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "control/lap_timer.hpp"

using ctl::LapTimer;

namespace {
// a circle of 10 m radius flown in `period` seconds, 100 Hz, starting a quarter lap before the gate at (0, 10, -1.4) facing -N
std::vector<double> circle(LapTimer& lt, double period, double seconds, double sign = 1.0, double radius = 10.0) {
    std::vector<double> laps;
    for (int i = 0; i * 0.01 <= seconds; ++i) {
        const double t = i * 0.01, w = sign * 2.0 * M_PI * t / period;
        if (auto s = lt.at(100.0 + t, {radius * std::cos(w), radius * std::sin(w), -1.4})) laps.push_back(*s);
    }
    return laps;
}
LapTimer gate() { return LapTimer({0.0, 10.0, -1.4}, {-1.0, 0.0, 0.0}); }
}  // namespace

TEST(LapTimer, TheLapIsFromTheFirstGateToTheFirstGate) {
    LapTimer lt = gate();
    const auto laps = circle(lt, 12.345, 3.2 * 12.345);
    ASSERT_EQ(laps.size(), 2u);                  // three crossings: the start to the first gate is not a lap
    EXPECT_NEAR(laps[0], 12.345, 1e-3);
    EXPECT_NEAR(laps[1], 12.345, 1e-3);
}

TEST(LapTimer, TheWrongWayOrWideOfTheGateIsNoCrossing) {
    LapTimer back = gate(), wide = gate();
    EXPECT_TRUE(circle(back, 12.0, 40.0, -1.0).empty());
    EXPECT_TRUE(circle(wide, 12.0, 40.0, 1.0, 14.0).empty());
}

TEST(LapTimer, AWobbleOnThePlaneIsNotALap) {
    LapTimer lt = gate();
    int laps = 0;
    for (int i = 0; i < 200; ++i) laps += lt.at(i * 0.01, {i % 2 ? -0.01 : 0.01, 10.0, -1.4}).has_value();
    EXPECT_EQ(laps, 0);
}

TEST(LapTimer, AResetForgetsTheLastRunsCrossing) {
    LapTimer lt = gate();
    EXPECT_EQ(circle(lt, 12.0, 4.0).size(), 0u);
    lt.reset();
    EXPECT_EQ(circle(lt, 12.0, 13.0).size(), 0u);
}

TEST(LapTimer, ANanPositionIsIgnored) {
    LapTimer lt = gate();
    EXPECT_FALSE(lt.at(0.0, {NAN, NAN, NAN}).has_value());
    EXPECT_EQ(circle(lt, 12.0, 16.0).size(), 1u);
}
