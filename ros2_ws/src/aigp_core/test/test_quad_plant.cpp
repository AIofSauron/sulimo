// The simulator's quadcopter (native/sim/quad_plant.hpp) with Gollum's numbers: it hovers where
// Gollum hovers, its ANGLE mode settles where the stick says, its ceiling, drag, battery, pad and
// gates behave as the plant file says they do.
//
//   colcon test --packages-select aigp_core   (or build/aigp_core/test_quad_plant)
#include <gtest/gtest.h>

#include <cmath>

#include "sim/quad_plant.hpp"

using aigp::sim::Airframe;
using aigp::sim::Betaflight;
using aigp::sim::Gate;
using aigp::sim::QuadPlant;
using aigp::sim::Sticks;
using aigp::sim::Vec3;

namespace {

constexpr double DT = 0.001, G = 9.80665, DEG = 3.14159265358979323846 / 180.0;

Airframe gollum() {
    Airframe af;              // the struct's defaults are tools/ros2/plant/gollum.yaml's `legacy` set (its `nominal` is the bundle's)
    af.v_ref = 23.2;          // hover_v_ref
    return af;
}

// the stack's hover law: the hover throttle at the battery's voltage (hover_v_exp 1), raised for a
// tilt as the thrust map's exponent 2 asks
double hover_thr(const QuadPlant& q, const Airframe& af, double tilt = 0.0) {
    return af.hover_throttle * af.v_ref / q.voltage() / std::sqrt(std::cos(tilt));
}

void fly(QuadPlant& q, const Sticks& s, double seconds) {
    for (int k = 0; k < static_cast<int>(std::lround(seconds / DT)); ++k) q.step(DT, s);
}

// in the air at `p0` (NED), level, its motors at the hover's thrust
QuadPlant airborne(const Airframe& af, const Vec3& p0, std::vector<Gate> gates = {}) {
    QuadPlant q(af, Betaflight(), std::move(gates));
    q.reset(p0, 0.0, true);
    return q;
}

}  // namespace

TEST(QuadPlant, HoversAtTheMeasuredHoverThrottleAndVoltage) {
    const Airframe af = gollum();
    QuadPlant q = airborne(af, Vec3(0.0, 0.0, -2.0));
    Sticks s;
    s.armed = true;
    for (int k = 0; k < 5000; ++k) {
        s.throttle = hover_thr(q, af);
        q.step(DT, s);
    }
    EXPECT_LT(std::fabs(q.v().z()), 0.05);
    EXPECT_LT(std::fabs(q.p().z() + 2.0), 0.15);
    EXPECT_LT(std::fabs(q.rpy().x()), 0.5 * DEG);
    EXPECT_LT(std::fabs(q.rpy().y()), 0.5 * DEG);
    EXPECT_NEAR(q.current(), 19.0, 0.5);       // run 0090: 19 A in the hover
    EXPECT_NEAR(q.voltage(), 23.19, 0.05);     // 24.74 V resting, 23.19 V loaded
}

TEST(QuadPlant, AngleModeSettlesOnTheStickTimesTheLevelLimit) {
    const Airframe af = gollum();
    for (int axis = 0; axis < 2; ++axis) {
        QuadPlant q = airborne(af, Vec3(0.0, 0.0, -5.0));
        Sticks s;
        s.armed = true;
        (axis == 0 ? s.roll : s.pitch) = 0.3;  // 0.3 x 55 deg; stick forward is nose down
        const double target = axis == 0 ? 16.5 * DEG : -16.5 * DEG;
        double peak = 0.0, t90 = -1.0;
        for (int k = 0; k < 2000; ++k) {
            s.throttle = hover_thr(q, af, std::fabs(q.rpy()(axis)));
            q.step(DT, s);
            const double x = q.rpy()(axis) / target;
            peak = std::max(peak, x);
            if (t90 < 0 && x >= 0.9) t90 = (k + 1) * DT;
        }
        EXPECT_NEAR(q.rpy()(axis), target, 0.5 * DEG) << "axis " << axis;
        EXPECT_LT(peak, 1.15) << "axis " << axis << ": overshoot";
        EXPECT_GT(t90, 0.2) << "axis " << axis << ": the angle loop's gain is 5 /s, not a step";
        EXPECT_LT(t90, 1.0) << "axis " << axis;
    }
}

TEST(QuadPlant, YawFollowsTheRateCurve) {
    const Airframe af = gollum();
    QuadPlant q = airborne(af, Vec3(0.0, 0.0, -5.0));
    Sticks s;
    s.armed = true;
    s.yaw = 0.5;
    for (int k = 0; k < 1500; ++k) {
        s.throttle = hover_thr(q, af);
        q.step(DT, s);
    }
    const ctl::RateCurve curve(57.0, 70.0, 0.0, ctl::SETPOINT_RATE_LIMIT);
    EXPECT_NEAR(q.w().z(), curve.rate_dps(0.5) * DEG, 0.05 * curve.rate_dps(0.5) * DEG);
}

TEST(QuadPlant, FullThrottleIsTheCeilingAndStaysLevel) {
    const Airframe af = gollum();
    QuadPlant q = airborne(af, Vec3(0.0, 0.0, -5.0));
    Sticks s;
    s.armed = true;
    s.throttle = 1.0;
    fly(q, s, 0.5);
    double total = 0.0;
    for (double t : q.thrust()) total += t;
    EXPECT_NEAR(total, af.twr * af.mass_kg * G, 0.01 * af.twr * af.mass_kg * G);
    EXPECT_LT(std::fabs(q.rpy().x()), 1.0 * DEG);
    EXPECT_LT(std::fabs(q.rpy().y()), 1.0 * DEG);
    EXPECT_LT(q.v().z(), -8.0);                 // climbing hard
}

TEST(QuadPlant, ForwardFlightReachesTheDragsTerminalSpeed) {
    const Airframe af = gollum();
    QuadPlant q = airborne(af, Vec3(0.0, 0.0, -5.0));
    Sticks s;
    s.armed = true;
    s.pitch = 0.2;                              // 11 deg nose down
    for (int k = 0; k < 15000; ++k) {
        // the height held on the climb rate, as the stack's altitude loop would: the body-z drag
        // (V5's -d_z v_bz) pulls a tilted drone down as it speeds up
        s.throttle = hover_thr(q, af, std::fabs(q.rpy().y())) + 0.1 * q.v().z();
        q.step(DT, s);
    }
    EXPECT_LT(std::fabs(q.v().z()), 0.05);
    EXPECT_LT(q.p().z(), -3.0);                 // still in the air
    // in the horizontal plane kq v^2 = g tan(tilt): sqrt(9.80665 x 0.1944 / 0.0493) = 6.2 m/s
    const double expect = std::sqrt(G * std::tan(11.0 * DEG) / af.drag_kq);
    EXPECT_NEAR(std::hypot(q.v().x(), q.v().y()), expect, 0.15 * expect);
    EXPECT_GT(q.v().x(), 0.0);                  // north: nose down flies forward
}

// The drag's low end (tools/ros2/plant/gollum.yaml `drag: low`, 2026-10-14): linear 0.243 /s and no quadratic,
// so the same 11 deg nose-down settles where kl v = g tan(tilt): 9.80665 x 0.1944 / 0.243 = 7.8 m/s.
TEST(QuadPlant, TheLinearDragsTerminalSpeed) {
    Airframe af = gollum();
    af.drag_kl = 0.243;
    af.drag_kq = 0.0;
    QuadPlant q = airborne(af, Vec3(0.0, 0.0, -5.0));
    Sticks s;
    s.armed = true;
    s.pitch = 0.2;
    for (int k = 0; k < 25000; ++k) {
        s.throttle = hover_thr(q, af, std::fabs(q.rpy().y())) + 0.1 * q.v().z();
        q.step(DT, s);
    }
    const double expect = G * std::tan(11.0 * DEG) / af.drag_kl;
    EXPECT_NEAR(std::hypot(q.v().x(), q.v().y()), expect, 0.1 * expect);
}

TEST(QuadPlant, ThePadHoldsItAndTheAccelerometerReadsOneG) {
    const Airframe af = gollum();
    QuadPlant q(af, Betaflight());
    Sticks s;
    s.armed = true;                             // armed at idle: the motors turn, it stays
    fly(q, s, 2.0);
    EXPECT_TRUE(q.on_ground());
    EXPECT_EQ(q.p().z(), 0.0);
    EXPECT_NEAR(q.specific_force_body().z(), -G, 1e-9);
    s.throttle = 0.3;                           // over the hover: it lifts off
    fly(q, s, 2.0);
    EXPECT_FALSE(q.on_ground());
    EXPECT_LT(q.p().z(), -0.5);
    s.armed = false;                            // disarmed: it falls back
    fly(q, s, 5.0);
    EXPECT_TRUE(q.on_ground());
}

TEST(QuadPlant, AFlatterPackGivesLessThrustForTheSameThrottle) {
    Airframe low = gollum();
    low.cell_v_rest = 3.9;                       // 23.4 V resting against 24.74
    const Airframe af = gollum();
    QuadPlant full = airborne(af, Vec3(0.0, 0.0, -5.0)), flat = airborne(low, Vec3(0.0, 0.0, -5.0));
    Sticks s;
    s.armed = true;
    s.throttle = af.hover_throttle;              // the throttle a full pack hovers on
    fly(full, s, 3.0);
    fly(flat, s, 3.0);
    EXPECT_LT(std::fabs(full.v().z()), 0.1);
    EXPECT_GT(flat.v().z(), 0.1);                // sinking
}

// --- step_motors: a real Betaflight's outputs (sim_node fc:=betaflight, native/sim/bf_sitl.hpp) ---

namespace {
// Gollum's FC (onboard/fc_config/gollum, PID profile 2, rate profile 0): thr_mid 54, thr_expo 68, thrust_linear 40
QuadPlant gollum_sitl(const Airframe& af) {
    QuadPlant q(af, Betaflight{});
    q.set_sitl_chain(54.0, 68.0, 40.0);
    return q;
}
// that FC's motor output for the stack's throttle at zero mix, forward (what thrust_of_output inverts)
double bf_output(double throttle) {
    Betaflight f;
    return ctl::bf::motor_output(throttle, f.min_check, f.idle, true, 40.0, 0.0, ctl::bf::throttle_lut(54.0, 68.0));
}
}  // namespace

TEST(QuadPlant, AnOutputsThrustIsTheMapsForTheStickThatMakesIt) {
    const Airframe af;                                   // v_ref 0: the thrust ignores the voltage
    const QuadPlant q = gollum_sitl(af);
    const double w4 = af.mass_kg * G / 4.0;
    auto thrust = [&](double thr) {
        return std::min(w4 * std::pow(q.motor_output(thr) / q.motor_output(af.hover_throttle), af.thrust_exp), q.motor_ceiling_n());
    };
    // the RC stream's sticks are whole microseconds; the curve's steps are up to 2 us there, so the
    // inverse finds the stick to within a microsecond
    for (double thr : {0.100, 0.150, 0.224, 0.300, 0.450}) {
        EXPECT_NEAR(q.thrust_of_output(bf_output(thr)), thrust(thr), thrust(thr + 0.001) - thrust(thr)) << "stick " << thr;
    }
    EXPECT_EQ(q.thrust_of_output(0.0), 0.0);             // the disarmed command stops the motor
}

TEST(QuadPlant, BetaflightsHoverOutputHovers) {
    const Airframe af = gollum();
    QuadPlant q = gollum_sitl(af);
    q.reset(Vec3(0.0, 0.0, -2.0), 0.0, true);
    for (int k = 0; k < 3000; ++k) {
        const double o = bf_output(std::round(hover_thr(q, af) * 1000.0) / 1000.0);   // the stream's whole microseconds
        q.step_motors(DT, {o, o, o, o}, true);
    }
    EXPECT_LT(std::fabs(q.v().z()), 0.05);
    EXPECT_LT(std::fabs(q.p().z() + 2.0), 0.15);
    EXPECT_NEAR(q.current(), 19.0, 0.5);
}

TEST(QuadPlant, TheOpeningIsClearAndThePostIsAStrike) {
    const Airframe af = gollum();
    const Gate g{"2", Vec3(10.0, 0.0, -1.394), Vec3(1.0, 0.0, 0.0)};   // facing north, 1.394 m up
    for (double east : {0.0, 1.05}) {             // the opening's centre; the post's (0.75 + 0.6 / 2)
        QuadPlant q = airborne(af, Vec3(5.0, east, -1.394), {g});
        Sticks s;
        s.armed = true;
        s.pitch = 0.15;
        for (int k = 0; k < 6000 && !q.struck(); ++k) {
            s.throttle = hover_thr(q, af, std::fabs(q.rpy().y()));
            q.step(DT, s);
        }
        if (east == 0.0) {
            EXPECT_FALSE(q.struck()) << q.strike();
            EXPECT_GT(q.p().x(), 11.0);          // flown through
        } else {
            ASSERT_TRUE(q.struck());
            EXPECT_NE(q.strike().find("gate 2 right post"), std::string::npos) << q.strike();
            fly(q, s, 5.0);                      // its motors stop: it falls to the floor
            EXPECT_TRUE(q.on_ground());
            for (double t : q.thrust()) EXPECT_LT(t, 1e-3);
        }
    }
}

// The disturbances the course law's repeats fly (2026-10-14). A push of 0.4 m/s^2 north on a level
// hover: 0.4 m/s of northward speed after 1 s (drag at that speed is 0.0493 x 0.4^2 = 0.008 m/s^2).
TEST(QuadPlant, APushAcceleratesTheBodyByItself) {
    const Airframe af = gollum();
    QuadPlant q = airborne(af, Vec3(0.0, 0.0, -3.0));
    q.set_push(Vec3(0.4, 0.0, 0.0));
    Sticks s;
    s.armed = true;
    for (int k = 0; k < 1000; ++k) {
        s.throttle = hover_thr(q, af);
        q.step(DT, s);
    }
    EXPECT_NEAR(q.v().x(), 0.4, 0.01) << "northward speed after 1 s of a 0.4 m/s^2 push";
    EXPECT_NEAR(q.v().y(), 0.0, 1e-6);
}

// The FC's level 2 deg off in pitch: ANGLE holds ITS attitude at the stick's target, so a centred
// stick holds the TRUE pitch at -2 deg (nose down) and the body accelerates forward at ~g tan 2 deg.
TEST(QuadPlant, AnFcLevelBiasIsARealTilt) {
    const Airframe af = gollum();
    Betaflight fc;
    fc.att_bias_deg = {0.0, 2.0};
    QuadPlant q(af, fc);
    q.reset(Vec3(0.0, 0.0, -3.0), 0.0, true);
    Sticks s;
    s.armed = true;
    for (int k = 0; k < 2000; ++k) {
        s.throttle = hover_thr(q, af, 2.0 * DEG);
        q.step(DT, s);
    }
    EXPECT_NEAR(q.rpy().y(), -2.0 * DEG, 0.05 * DEG) << "the true pitch, deg " << q.rpy().y() / DEG;
    EXPECT_NEAR(q.a().x(), G * std::tan(2.0 * DEG), 0.03) << "forward acceleration, m/s^2";
}

// ---- Betaflight 4.4.3's throttle path and mixer (quad_plant.hpp Betaflight, 2026-10-14 evening), each term from the
// source and the dump 2026-09-22_1_acclpf10 (PID profile 2, rate profile 0). Off, each is Alex's plant bit for bit
// (the tests above fly with every term off). The numbers below are the source's arithmetic, worked by hand where
// they can be and otherwise measured on the Python twin (tools/sim_racing/plant.py, which agrees to 1e-13).
namespace {

Betaflight gollum_fc() {           // every term on, the dump's numbers
    Betaflight fc;
    fc.throttle_curve = true, fc.thr_mid = 54.0, fc.thr_expo = 68.0;
    fc.thrust_linear = 40.0;
    fc.tpa_rate = 80.0, fc.tpa_breakpoint = 1300.0;
    fc.airmode = true;
    fc.dyn_idle_min_rpm = 2900.0;
    return fc;
}

double slowest_rpm(const QuadPlant& q, const Airframe& af) {
    const double w4 = af.mass_kg * G / 4.0;
    double t = 1e9;
    for (double x : q.thrust()) t = std::min(t, x);
    return af.rpm_hover * std::sqrt(std::max(t, 0.0) / w4);
}

}  // namespace

// rc.c rcLookupThrottle on thr_mid 54 / thr_expo 68: the table is 1000 1202 1343 1432 1490 1528 1559 1604 1677 1802
// 2000; stick 0.215 is rcData 1215, (1215 - 1050) x 1000 / 950 = 173, 1202 + 73 x 141 / 100 = 1304 -> 0.304
TEST(QuadPlantBetaflight, TheThrottleCurveIsTheFcsLookupTable) {
    Betaflight fc;
    fc.throttle_curve = true, fc.thr_mid = 54.0, fc.thr_expo = 68.0;
    const QuadPlant q(gollum(), fc);
    EXPECT_DOUBLE_EQ(q.fc_throttle(0.0), 0.0);
    EXPECT_DOUBLE_EQ(q.fc_throttle(0.05), 0.0);          // under min_check
    EXPECT_DOUBLE_EQ(q.fc_throttle(0.1), 0.105);
    EXPECT_DOUBLE_EQ(q.fc_throttle(0.215), 0.304);       // the stack's hover throttle
    EXPECT_DOUBLE_EQ(q.fc_throttle(0.5), 0.517);
    EXPECT_DOUBLE_EQ(q.fc_throttle(0.75), 0.630);
    EXPECT_DOUBLE_EQ(q.fc_throttle(1.0), 1.0);
    const QuadPlant off(gollum(), Betaflight());
    EXPECT_NEAR(off.fc_throttle(0.215), 165.0 / 950.0, 1e-15) << "no curve: min_check up, linear";
    // the collective with the idle 5.5 %: 0.055 + 0.945 x 0.304
    EXPECT_NEAR(q.motor_output(0.215), 0.34228, 1e-12);
}

// pid.c pidCompensate/ApplyThrustLinearization, thrust_linear 40: c = 0.4 - 0.08 = 0.32; stick 0.215 (no curve)
// is 0.173684, compensated 0.173684 / (1 + 0.32 x 0.826316^2) = 0.142538, applied x (1 + 0.4 x 0.857462^2) = 0.184458,
// then the idle: 0.055 + 0.945 x 0.184458 = 0.229315 (0.219132 without)
TEST(QuadPlantBetaflight, ThrustLinearRaisesTheBottomOfTheRange) {
    Betaflight fc;
    fc.thrust_linear = 40.0;
    const QuadPlant q(gollum(), fc);
    EXPECT_NEAR(q.motor_output(0.215), 0.229314892, 1e-9);
    EXPECT_NEAR(QuadPlant(gollum(), Betaflight()).motor_output(0.215), 0.219131579, 1e-9);
    EXPECT_NEAR(q.motor_output(1.0), 1.0, 1e-12) << "full throttle is full output with or without it";
    // every term: the stack's 0.215 is a collective of 0.320 (the curve's 0.304, compensated 0.2632, applied, from 0)
    EXPECT_NEAR(QuadPlant(gollum(), gollum_fc()).motor_output(0.215), 0.320354303, 1e-9);
}

// pid.c pidUpdateTpaFactor, tpa_rate 80 past 1300: the factor on D is 1 - 0.8 (thr - 0.3) / 0.7 above 0.3 of the
// mixer's throttle, 0.2 at full; tpa_mode D leaves P alone, PD cuts it too
TEST(QuadPlantBetaflight, TpaCutsTheDPastTheBreakpoint) {
    Betaflight fc;
    fc.tpa_rate = 80.0, fc.tpa_breakpoint = 1300.0;
    const QuadPlant q(gollum(), fc);
    EXPECT_DOUBLE_EQ(q.tpa_factor(0.2), 1.0);
    EXPECT_DOUBLE_EQ(q.tpa_factor(0.3), 1.0);
    EXPECT_NEAR(q.tpa_factor(0.304), 1.0 - 0.8 * 0.004 / 0.7, 1e-12);   // the hover: 0.9954
    EXPECT_NEAR(q.tpa_factor(0.552), 0.712, 1e-12);
    EXPECT_NEAR(q.tpa_factor(1.0), 0.2, 1e-12);
    EXPECT_DOUBLE_EQ(QuadPlant(gollum(), Betaflight()).tpa_factor(1.0), 1.0) << "off";
    // a 0.5 roll stick at stick throttle 0.6 (no curve: mixer throttle 0.579): with P cut too (PD) the angle loop
    // overshoots its 27.5 deg target, D alone barely moves the step (measured on the twin: peak 26.37 / 26.40 / 27.43)
    auto peak = [](const Betaflight& f) {
        QuadPlant p(gollum(), f);
        p.reset(Vec3(0.0, 0.0, -50.0), 0.0, true);
        Sticks s;
        s.armed = true, s.roll = 0.5, s.throttle = 0.6;
        double pk = 0.0;
        for (int k = 0; k < 600; ++k) {
            p.step(DT, s);
            pk = std::max(pk, p.rpy().x());
        }
        return pk / DEG;
    };
    Betaflight pd = fc;
    pd.tpa_pd = true;
    EXPECT_NEAR(peak(Betaflight()), 26.369, 0.01);
    EXPECT_NEAR(peak(fc), 26.395, 0.01);
    EXPECT_NEAR(peak(pd), 27.427, 0.01);
}

// mixer.c applyMixerAdjustment with AIRMODE: at zero throttle the collective rises so that no motor clips, where
// the plant without it (Alex's mixer) clips the low side at the idle and keeps half the authority. A full roll stick
// at zero throttle reaches 17.4 deg in 100 ms with it, 8.8 without (the twin)
TEST(QuadPlantBetaflight, AirmodeKeepsTheAuthorityAtZeroThrottle) {
    auto roll_100ms = [](bool airmode) {
        Betaflight fc;
        fc.airmode = airmode;
        QuadPlant q(gollum(), fc);
        q.reset(Vec3(0.0, 0.0, -80.0), 0.0, true);
        Sticks s;
        s.armed = true, s.throttle = 0.4;
        fly(q, s, 0.5);
        s.roll = 1.0, s.throttle = 0.0;
        fly(q, s, 0.1);
        return q.rpy().x() / DEG;
    };
    EXPECT_NEAR(roll_100ms(true), 17.394, 0.01);
    EXPECT_NEAR(roll_100ms(false), 8.820, 0.01);
}

// core.c processRxModes: until AIRMODE is activated (the throttle once at 25 %) a throttle under min_check resets the
// I terms; after it they keep winding at zero throttle (the plant without AIRMODE resets them whenever the throttle is
// under min_check). After a reset the stored I is the step's own (the FC resets after its PID, the plant before: the
// same output)
TEST(QuadPlantBetaflight, AirmodeKeepsTheITermOnceActivated) {
    auto iterm = [](bool airmode, bool activate) {
        Betaflight fc;
        fc.airmode = airmode;
        QuadPlant q(gollum(), fc);
        q.reset(Vec3(0.0, 0.0, -50.0), 0.0, true);
        Sticks s;
        s.armed = true;
        if (activate) {
            s.throttle = 0.4;
            fly(q, s, 0.2);
        }
        s.roll = 0.3, s.throttle = 0.0;
        fly(q, s, 0.3);
        return q.iterm()[0];
    };
    EXPECT_LT(std::fabs(iterm(true, false)), 1.0) << "not activated: reset every step";
    EXPECT_LT(std::fabs(iterm(false, true)), 1.0) << "no AIRMODE: reset every step";
    EXPECT_NEAR(iterm(true, true), -24.77, 0.05) << "activated: the I winds at zero throttle";
}

// mixer.c dynamic idle: at zero throttle the bottom of the range rises to hold the slowest rotor at dyn_idle_min_rpm,
// by at most dyn_idle_max_increase (15 %) once AIRMODE is active and 5 % before: 4000 rpm is held with AIRMODE, capped
// near 2900 without it; the static idle alone leaves 2131 rpm (the twin, rpm_hover 8000)
TEST(QuadPlantBetaflight, DynamicIdleHoldsTheSlowestRotor) {
    auto rpm = [](double min_rpm, bool airmode) {
        Betaflight fc;
        fc.dyn_idle_min_rpm = min_rpm, fc.airmode = airmode;
        const Airframe af = gollum();
        QuadPlant q(af, fc);
        q.reset(Vec3(0.0, 0.0, -200.0), 0.0, true);
        Sticks s;
        s.armed = true, s.throttle = 0.4;
        fly(q, s, 0.5);
        s.throttle = 0.0;
        fly(q, s, 1.5);
        return slowest_rpm(q, af);
    };
    EXPECT_NEAR(rpm(0.0, false), 2131.4, 1.0) << "no dynamic idle";
    EXPECT_NEAR(rpm(2900.0, true), 2900.0, 0.01 * 2900.0);
    EXPECT_NEAR(rpm(4000.0, true), 4000.0, 0.01 * 4000.0);
    EXPECT_NEAR(rpm(4000.0, false), 2904.1, 1.0) << "capped at a 5 % raise before AIRMODE";
}

// every term on, Alex's airframe: the stack's hover throttle at the battery still holds the hover (the anchor is the
// post-curve collective). It drifts up 6 cm in 5 s where the linear map drifts 0.2 cm: the FC rounds rcData to the
// microsecond, so the stack's voltage compensation (0.215 x 23.2 / V moves the stick ~0.2 us) does not reach the motors
TEST(QuadPlantBetaflight, HoversAtTheHoverThrottleWithEveryTermOn) {
    const Airframe af = gollum();
    QuadPlant q(af, gollum_fc());
    q.reset(Vec3(0.0, 0.0, -2.0), 0.0, true);
    Sticks s;
    s.armed = true;
    for (int k = 0; k < 5000; ++k) {
        s.throttle = hover_thr(q, af);
        q.step(DT, s);
    }
    EXPECT_LT(std::fabs(q.v().z()), 0.05);
    EXPECT_LT(std::fabs(q.p().z() + 2.0), 0.15);
    EXPECT_NEAR(q.voltage(), 23.19, 0.05);
}
