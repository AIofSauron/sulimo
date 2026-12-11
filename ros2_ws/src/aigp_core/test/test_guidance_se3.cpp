// Guidance::command_se3 -- the se3 tracker's tick through the plant layer the guidance node flies: RATE sticks by
// the FC's rate curve (ANGLE: the attitude over the level limit), the throttle by the square thrust map, the slew,
// the end of the table. Each case against a number the code does not compute itself.
#include <gtest/gtest.h>

#include <cmath>
#include <memory>

#include "control/guidance.hpp"

namespace {

constexpr double G = 9.80665, HOVER = 0.215, DT = 0.02;

// a table at constant velocity v along north (v 0: at rest), from N 0 at 1.394 m up, for `dur` s
std::unique_ptr<traj::RefTable> table(double v, double dur) {
    auto t = std::make_unique<traj::RefTable>();
    for (double s = 0.0; s <= dur + 1e-9; s += 0.01) {
        traj::FlatState x;
        x.p = Eigen::Vector3d(v * s, 0.0, -1.394);
        x.v = Eigen::Vector3d(v, 0.0, 0.0);
        x.a = x.j = x.s = Eigen::Vector3d::Zero();
        t->t.push_back(s);
        t->s.push_back(v * s);
        t->x.push_back(x);
    }
    return t;
}

// Gollum's guidance in RATE (or ANGLE): its rate profile 0 (55/75, 55/75, 57/70), the slew and the throttle range
// fc_path: the throttle through Gollum's own throttle path (the dump 2026-09-22_1_acclpf10: min_check 1050, thr_mid 54,
// thr_expo 68, thrust_linear 40, dynamic idle on), as --course-se3-throttle fc; predict_s: the state prediction
std::unique_ptr<ctl::Guidance> guidance(bool angle, std::unique_ptr<traj::RefTable> ref, double slew = 0.5, bool fc_path = false,
                                        double predict_s = 0.0) {
    ctl::GuidanceCfg c;
    c.angle = angle;
    c.att_source_fc = false;
    c.idle_throttle = 0.06, c.max_throttle = 0.60, c.thr_slew = slew;
    if (fc_path) c.fc_throttle = ctl::FcThrottlePath(1050.0, 0.055, true, 54.0, 68.0, 40.0, 2900.0, 2.0, HOVER);
    auto g = std::make_unique<ctl::Guidance>(c, ctl::FlightLawCfg{});
    ctl::RateSticks plant;
    plant.curves = {ctl::RateCurve(55, 75, 0, ctl::SETPOINT_RATE_LIMIT), ctl::RateCurve(55, 75, 0, ctl::SETPOINT_RATE_LIMIT),
                    ctl::RateCurve(57, 70, 0, ctl::SETPOINT_RATE_LIMIT)};
    ctl::HoverGains hg;
    hg.hover_throttle = HOVER;
    g->set_hover(hg, plant, ctl::Hold::POSITION);
    traj::Se3Gains sg;
    sg.tilt_max = 50.0 * M_PI / 180.0;
    sg.kR_yaw = 1.0;
    sg.ff_lead_s = angle ? 0.25 : 0.05, sg.ff_lead_yaw_s = 0.15, sg.ff_lead_thrust_s = 0.10;
    sg.D = Eigen::Vector3d(0.243, 0.243, 0.0);
    sg.idle = c.idle_throttle, sg.max_throttle = c.max_throttle;
    sg.predict_s = sg.predict_act_s = predict_s;      // the command's delay, as the guidance node sets it
    const Eigen::Vector3d p0 = ref->x.front().p;
    g->enter_course_se3(std::move(ref), sg, {p0.x(), p0.y(), p0.z()}, 0.0, HOVER);
    return g;
}

ctl::TickIn tick(ctl::V3 p, ctl::V3 v = {0, 0, 0}, ctl::V3 eul = {0, 0, 0}, double thr = HOVER) {
    ctl::TickIn in;
    in.phase = "COURSE";
    in.dt = DT, in.u_hover = HOVER, in.thr = thr;
    in.p = p, in.v = v, in.eul = eul;
    return in;
}

}  // namespace

TEST(GuidanceSe3, AtTheReferenceAtRestTheThrottleIsTheHoversAndTheSticksCentred) {
    auto g = guidance(false, table(0.0, 3.0));
    const ctl::TickOut o = g->command(tick({0.0, 0.0, -1.394}));
    EXPECT_NEAR(o.thr, HOVER, 1e-6);                     // thrust g on the square map: u_hover (g / g)^(1/2)
    for (int k = 0; k < 3; ++k) EXPECT_NEAR(o.sticks[k], 0.0, 1e-9);
}

TEST(GuidanceSe3, RateSticksGiveBackTheCommandedRatesThroughTheFcsCurve) {
    auto g = guidance(false, table(0.0, 3.0));
    const ctl::TickOut o = g->command(tick({0.0, 0.0, -1.394}, {0, 0, 0}, {0.10, -0.05, 0.08}));   // tilted, turned
    const ctl::V3 w = g->course_state->rates;
    ASSERT_GT(std::fabs(w[0]), 0.05);                                // the attitude error commands a rate
    // Betaflight's rate curve (rates_type BETAFLIGHT) on the sticks sent is the rate asked: the stick is its inverse.
    // Pitch: Betaflight's stick forward is nose down, a negative FRD rate (as tools/betaflight/rate_check.py measured)
    const ctl::RateCurve rp(55, 75, 0, ctl::SETPOINT_RATE_LIMIT), y(57, 70, 0, ctl::SETPOINT_RATE_LIMIT);
    EXPECT_NEAR(rp.rate_dps(o.sticks[0]), w[0] * 180.0 / M_PI, 0.05);
    EXPECT_NEAR(rp.rate_dps(o.sticks[1]), -w[1] * 180.0 / M_PI, 0.05);
    EXPECT_NEAR(y.rate_dps(o.sticks[2]), w[2] * 180.0 / M_PI, 0.05);
}

TEST(GuidanceSe3, AngleSticksAreTheAttitudeOverTheLevelLimit) {
    auto g = guidance(true, table(0.0, 3.0));
    const ctl::TickOut o = g->command(tick({0.0, 0.0, -1.394}, {0, 0, 0}, {0.10, -0.05, 0.0}));
    const ctl::V2 att = g->course_state->att_des;
    EXPECT_NEAR(o.sticks[0], att[0] / (55.0 * M_PI / 180.0), 1e-9);
    EXPECT_NEAR(o.sticks[1], -att[1] / (55.0 * M_PI / 180.0), 1e-9);   // stick forward is nose down
}

TEST(GuidanceSe3, ADroneBelowTheReferenceAsksForMoreThrottle) {
    auto g = guidance(false, table(0.0, 3.0), 100.0);                // a slew that cannot bind: the map's answer (0 would
                                                                     // hold the throttle where it was, guidance.cpp)
    const ctl::TickOut o = g->command(tick({0.0, 0.0, -0.994}));     // 0.4 m low
    // kp_z 6: 2.4 m/s^2 more, so thrust 1.24 g and the square map's u_hover sqrt(1.24) = 0.240 (the integral starts at 0)
    EXPECT_NEAR(o.thr, HOVER * std::sqrt((G + 2.4) / G), 2e-3);
    auto h = guidance(false, table(0.0, 3.0), 100.0);
    EXPECT_NEAR(h->command(tick({0.0, 0.0, -0.394})).thr, HOVER * std::sqrt((G + 3.0) / G), 2e-3);   // 1 m low: e_x_max 0.5 m
    EXPECT_NEAR(h->course_state->cross_track, 1.0, 1e-9);            // and the corridor check still reads the metre
}

TEST(GuidanceSe3, TheSlewHoldsAThrottleStep) {
    auto g = guidance(false, table(0.0, 3.0), 0.5);
    const ctl::TickOut o = g->command(tick({0.0, 0.0, -1.394}, {0, 0, 0}, {0, 0, 0}, 0.10));   // last sent 0.10
    EXPECT_NEAR(o.thr, 0.10 + 0.5 * DT, 1e-12);                    // 0.215 wanted, 0.5 / s x 20 ms allowed
}

TEST(GuidanceSe3, FlyingTheTableReachesItsEnd) {
    auto g = guidance(false, table(2.0, 2.0));                      // 2 m/s north for 2 s
    bool done = false;
    double t = 0.0;
    for (int k = 0; k < 200 && !done; ++k, t += DT) {
        const double s = std::min(t, 2.0);
        g->command(tick({2.0 * s, 0.0, -1.394}, {t < 2.0 ? 2.0 : 0.0, 0, 0}));
        done = g->course_state->done;
    }
    EXPECT_TRUE(done);
    EXPECT_NEAR(t, 2.0, 0.4);                                       // at the table's end, not long after
}

TEST(GuidanceSe3, TheFcsThrottlePathGivesTheHoverAtOneGAndMoreStickThanTheSquareMapAbove) {
    auto g = guidance(false, table(0.0, 3.0), 100.0, true);
    EXPECT_NEAR(g->command(tick({0.0, 0.0, -1.394})).thr, HOVER, 1e-3);          // anchored at the hover, to the stick's 1 us
    auto h = guidance(false, table(0.0, 3.0), 100.0, true);
    h->se3->g.e_x_max = 10.0;                                                    // the map is what is tested, not the limit
    const ctl::TickOut o = h->command(tick({0.0, 0.0, -0.394}));                 // 1 m low: 1.61 g asked (kp_z 6)
    // the stick sent gives that thrust through the path: (collective / the hover's)^2 = 1.61 (the stick's 1 us is 0.4 %)
    const ctl::FcThrottlePath& f = *h->cfg.fc_throttle;
    EXPECT_NEAR(std::pow(f.collective(o.thr) / f.collective(HOVER), 2.0), (G + 6.0) / G, 0.01);
    // and it is more stick than the square map's 0.273, which gives 1.48 g on this path (thr_expo 68 flattens it)
    EXPECT_GT(o.thr, HOVER * std::sqrt((G + 6.0) / G) + 0.008);
}

TEST(GuidanceSe3, TheHoverLawsThrottleDoesNotStepAtTheHandover) {
    // the hover law ended 0.02 over the hover throttle (a heavy drone); on the table's start at rest the se3 law asks for the
    // same stick, through either throttle map, and one that the integral's limit (2.5 m/s^2) cuts stays within it
    for (bool fc_path : {false, true}) {
        auto g = guidance(false, table(0.0, 3.0), 100.0, fc_path);
        g->hover->alt_int = 0.02;
        traj::Se3Gains sg = g->se3->g;
        const auto [T, a_z] = g->enter_course_se3(table(0.0, 3.0), sg, {0.0, 0.0, -1.394}, 0.0, HOVER);
        EXPECT_EQ(T, 0.0);
        EXPECT_LT(a_z, -1.0);                                       // NED: up
        EXPECT_NEAR(g->command(tick({0.0, 0.0, -1.394})).thr, HOVER + 0.02, 1.5e-3);
        g->hover->alt_int = 0.20;
        EXPECT_NEAR(g->enter_course_se3(table(0.0, 3.0), sg, {0.0, 0.0, -1.394}, 0.0, HOVER).second, -2.5, 1e-9);
        g->hover->alt_int = -HOVER - 0.05;                          // under no throttle at all, where a power of 1.7 has no value
        sg.thrust_exp = 1.7;
        EXPECT_NEAR(g->enter_course_se3(table(0.0, 3.0), sg, {0.0, 0.0, -1.394}, 0.0, HOVER).second, 2.5, 1e-9);
    }
}

TEST(GuidanceSe3, ADisplacedHoverIsTheFirstReference) {
    // the hover ended 1 m east of the table's start and 5 deg off its heading: the first tick reads no error, the reference
    // starts there and reaches the table's start after the bridge
    auto g = guidance(false, table(0.0, 3.0), 100.0);
    const double T = g->enter_course_se3(table(0.0, 3.0), g->se3->g, {0.0, 1.0, -1.394}, 5.0 * M_PI / 180.0, HOVER).first;
    EXPECT_NEAR(T, 1.766, 1e-3);                                    // sqrt(5.77 x 1 / 1.85)
    g->command(tick({0.0, 1.0, -1.394}, {0, 0, 0}, {0.0, 0.0, 5.0 * M_PI / 180.0}));
    EXPECT_LT(g->course_state->cross_track, 0.01);
    EXPECT_LT(std::fabs(g->course_state->rates[0]) + std::fabs(g->course_state->rates[1]), 110.0 * M_PI / 180.0);
    EXPECT_LT(g->course_state->s, 0.0);                             // before the table's arc length starts
    for (double t = DT; t < T + 0.5; t += DT) g->command(tick({g->course_state->x_d[0], g->course_state->x_d[1], g->course_state->x_d[2]}));
    EXPECT_NEAR(g->course_state->x_d[1], 0.0, 1e-9);
    EXPECT_GE(g->course_state->s, 0.0);
}

TEST(GuidanceSe3, APredictedDroneOnTheReferenceReadsNoError) {
    // 2 m/s north along the table, on it and on time, level, at the hover's thrust: with the state carried 30 ms forward
    // (a tick and a half: the prediction is not rounded up to whole ticks) the error is taken against the reference
    // 30 ms on, and stays zero (it read 0.06 m ahead against t_ref's, 0.02 m with the prediction a whole 40 ms)
    auto g = guidance(false, table(2.0, 3.0), 100.0, false, 0.03);
    double t = 0.0;
    for (int k = 0; k < 50; ++k) {
        t += DT;
        g->command(tick({2.0 * t, 0.0, -1.394}, {2.0, 0, 0}));
    }
    EXPECT_NEAR(g->course_state->e_x[0], 0.0, 0.01);
    EXPECT_NEAR(g->course_state->x_d[0], 2.0 * t, 0.01);      // the logged reference stays the clock's
}

TEST(GuidanceSe3, ThePredictionRunsOnTheThrottleThatWasSent) {
    for (bool fc_path : {false, true}) {
        auto thrust_of = [&](const ctl::Guidance& g, double u) {
            const double r = fc_path ? g.cfg.fc_throttle->collective(u) / g.cfg.fc_throttle->collective(HOVER) : u / HOVER;
            return G * r * r;
        };
        // nothing limits it: the thrust asked for, bit for bit
        auto g = guidance(false, table(0.0, 3.0), 100.0, fc_path, 0.03);
        g->command(tick({0.0, 0.0, -0.994}));
        ASSERT_EQ(g->se3->sent.size(), 1u);
        EXPECT_EQ(g->se3->sent.back().c, g->course_state->thrust);
        EXPECT_GT(g->course_state->thrust, G + 1.0);
        // the slew: 0.10 last sent, 0.5 / s x 20 ms more allowed, the hover's 0.215 wanted
        auto s = guidance(false, table(0.0, 3.0), 0.5, fc_path, 0.03);
        const ctl::TickOut o = s->command(tick({0.0, 0.0, -1.394}, {0, 0, 0}, {0, 0, 0}, 0.10));
        EXPECT_NEAR(o.thr, 0.11, 1e-12);
        EXPECT_NEAR(s->se3->sent.back().c, thrust_of(*s, 0.11), 1e-9);
        EXPECT_LT(s->se3->sent.back().c, 0.6 * G);
        // the top of the range (0.22 here) and the bottom (0.21), each with a slew that cannot bind
        auto top = guidance(false, table(0.0, 3.0), 100.0, fc_path, 0.03);
        top->cfg.max_throttle = top->se3->g.max_throttle = 0.22;
        EXPECT_EQ(top->command(tick({0.0, 0.0, -0.994})).thr, 0.22);
        EXPECT_NEAR(top->se3->sent.back().c, thrust_of(*top, 0.22), 1e-9);
        EXPECT_LT(top->se3->sent.back().c, top->course_state->thrust);
        auto low = guidance(false, table(0.0, 3.0), 100.0, fc_path, 0.03);
        low->cfg.idle_throttle = low->se3->g.idle = 0.21;
        EXPECT_EQ(low->command(tick({0.0, 0.0, -1.794})).thr, 0.21);
        EXPECT_NEAR(low->se3->sent.back().c, thrust_of(*low, 0.21), 1e-9);
        EXPECT_GT(low->se3->sent.back().c, low->course_state->thrust);
        // no hover throttle: nothing to divide by, the thrust asked for stays
        auto z = guidance(false, table(0.0, 3.0), 0.5, fc_path, 0.03);
        ctl::TickIn in = tick({0.0, 0.0, -1.394}, {0, 0, 0}, {0, 0, 0}, 0.10);
        in.u_hover = 0.0;
        z->command(in);
        EXPECT_TRUE(std::isfinite(z->se3->sent.back().c));
        // prediction off: nothing is kept
        auto off = guidance(false, table(0.0, 3.0), 0.5, fc_path, 0.0);
        off->command(tick({0.0, 0.0, -1.394}, {0, 0, 0}, {0, 0, 0}, 0.10));
        EXPECT_TRUE(off->se3->sent.empty());
    }
}

TEST(GuidanceSe3, FaceInitGatePointsHoverAndSe3AtTheGate) {
    // Gate at (7.10, 0.0) m; drone offset +0.5 m east -> inward bearing atan2(-0.5, 7.10) = -4.028 deg
    const double want = std::atan2(-0.5, 7.10);
    // 1. HoverController via Guidance::command("HOVER")
    auto gh = guidance(false, table(0.0, 3.0));
    gh->cfg.face_target_ne = ctl::V2{7.10, 0.0};
    ctl::TickIn hi = tick({0.0, 0.5, -1.394});
    hi.phase = "HOVER";
    hi.z_up = 1.394, hi.z_ref_up = 1.394;
    gh->command(hi);
    EXPECT_NEAR(gh->hover->yaw_ref, want, 1e-9);
    // Singularity guard (< 1.0 m from gate): holds previous yaw_ref cleanly without NaN or flip
    hi.p = {6.8, 0.2, -1.394};
    gh->command(hi);
    EXPECT_NEAR(gh->hover->yaw_ref, want, 1e-9);

    // 2. Se3Tracker via Guidance::command("COURSE")
    auto gs = guidance(false, table(0.0, 3.0));
    gs->cfg.face_target_ne = ctl::V2{7.10, 0.0};
    gs->enter_course_se3(table(0.0, 3.0), gs->se3->g, {0.0, 0.0, -1.394}, 0.0, HOVER);
    gs->command(tick({0.0, 0.5, -1.394}));
    EXPECT_NEAR(gs->course_state->yaw_ref, want, 1e-9);
    EXPECT_LT(gs->course_state->rates[2], 0.0);              // turns left (negative yaw rate) toward gate
    // Singularity guard (< 1.0 m from gate): falls back to table's yaw (0.0) with finite output
    gs->command(tick({6.8, 0.2, -1.394}));
    EXPECT_NEAR(gs->course_state->yaw_ref, 0.0, 1e-9);
    EXPECT_TRUE(std::isfinite(gs->course_state->rates[2]));
}

TEST(GuidanceSe3, StationaryTableAdvancesToEndWithAndWithoutBridge) {
    // 1. Unbridged 20 s stationary hover table (cage_gate_7m10 pattern)
    auto g = guidance(false, table(0.0, 20.0));
    bool done = false;
    double t = 0.0;
    for (int k = 0; k < 1200 && !done; ++k, t += DT) {
        g->command(tick({0.0, 0.0, -1.394}));
        done = g->course_state->done;
    }
    EXPECT_TRUE(done);
    EXPECT_NEAR(t, 20.0, 0.05);

    // 2. Displaced hover (0.3 m east) bridged into a 5 s stationary table
    auto gb = guidance(false, table(0.0, 5.0));
    const double T = gb->enter_course_se3(table(0.0, 5.0), gb->se3->g, {0.0, 0.3, -1.394}, 0.0, HOVER).first;
    ASSERT_GT(T, 0.4);
    done = false;
    t = 0.0;
    for (int k = 0; k < 600 && !done; ++k, t += DT) {
        const ctl::V3 pos = gb->course_state ? gb->course_state->x_d : ctl::V3{0.0, 0.3, -1.394};
        gb->command(tick(pos));
        done = gb->course_state->done;
    }
    EXPECT_TRUE(done);
    EXPECT_NEAR(t, T + 5.0, 0.15);
}

TEST(GuidanceSe3, CourseSe3ThrSlewOverridesDefaultSlewInCourseOnly) {
    // Default thr_slew 0.30/s limits a single 20 ms tick to +0.006; course_se3_thr_slew 2.0/s allows +0.040.
    auto g_slow = guidance(false, table(0.0, 3.0), 0.30);
    const ctl::TickOut o_slow = g_slow->command(tick({0.0, 0.0, -0.994}));   // 0.4 m low -> wants strong throttle jump
    EXPECT_NEAR(o_slow.thr - HOVER, 0.30 * DT, 1e-9);

    auto g_fast = guidance(false, table(0.0, 3.0), 0.30);
    g_fast->cfg.course_se3_thr_slew = 2.0;
    const ctl::TickOut o_fast = g_fast->command(tick({0.0, 0.0, -0.994}));
    EXPECT_GT(o_fast.thr - HOVER, 0.30 * DT + 0.01);
    EXPECT_LE(o_fast.thr - HOVER, 2.0 * DT + 1e-9);
}

TEST(GuidanceSe3, CommandSe3UsesQuaternionDirectlyAtPitchGimbalLock) {
    // At pitch = +-90 deg, Euler round-trip suffers gimbal lock; passing q_est directly keeps exact R and zero error.
    for (double pitch_deg : {-90.0, 90.0}) {
        const double pitch_rad = pitch_deg * M_PI / 180.0;
        const Eigen::Quaterniond q_true(Eigen::AngleAxisd(0.4, Eigen::Vector3d::UnitZ()) *
                                        Eigen::AngleAxisd(pitch_rad, Eigen::Vector3d::UnitY()) *
                                        Eigen::AngleAxisd(-0.3, Eigen::Vector3d::UnitX()));
        const Eigen::Matrix3d R_true = q_true.toRotationMatrix();
        const Eigen::Vector3d b3 = R_true.col(2);

        auto ref = std::make_unique<traj::RefTable>();
        for (int k = 0; k < 50; ++k) {
            traj::FlatState f;
            f.p = {0.0, 0.0, -3.0};
            f.v = f.j = f.s = Eigen::Vector3d::Zero();
            f.q = q_true;
            f.c_ref = 1.5 * G;
            f.a = G * Eigen::Vector3d::UnitZ() - f.c_ref * b3;
            f.w_ref = Eigen::Vector3d::Zero();
            f.has_att = true;
            ref->t.push_back(k * 0.01);
            ref->s.push_back(0.0);
            ref->x.push_back(f);
        }
        auto g = guidance(false, std::move(ref), 100.0);
        g->se3->g.allow_inverted = true;
        g->se3->g.tilt_prioritized = true;
        g->se3->g.tilt_max = M_PI;
        g->se3->g.D = Eigen::Vector3d::Zero();
        g->se3->g.ff_lead_s = 0.0;
        g->se3->g.ff_lead_thrust_s = 0.0;
        g->se3->g.ff_lead_yaw_s = 0.0;

        // Deliberately pass gimbal-corrupted Euler angles alongside the exact quaternion q_est:
        ctl::TickIn in = tick({0.0, 0.0, -3.0}, {0.0, 0.0, 0.0}, {1.23, pitch_rad, -2.34});
        in.q_est = std::array<double, 4>{q_true.w(), q_true.x(), q_true.y(), q_true.z()};
        g->command(in);
        ASSERT_TRUE(g->course_state.has_value());
        EXPECT_NEAR(g->course_state->att_err_rad, 0.0, 1e-6);
        EXPECT_NEAR(g->course_state->rates[0], 0.0, 1e-5);
        EXPECT_NEAR(g->course_state->rates[1], 0.0, 1e-5);
        EXPECT_NEAR(g->course_state->rates[2], 0.0, 1e-5);
    }
}

TEST(GuidanceSe3, InvertedLandFloorsThrottleToIdleAndRecoversUprightOnSo3) {
    // Triggering LAND while inverted (150 deg roll + 20 deg pitch, and exact 180 deg flip) must immediately floor
    // throttle to idle_throttle (never amplify thrust downward) and smoothly roll upright on SO(3) with no pitch sign flip.
    for (const Eigen::Quaterniond& q0 : {
             Eigen::Quaterniond(Eigen::AngleAxisd(150.0 * M_PI / 180.0, Eigen::Vector3d::UnitX()) *
                                Eigen::AngleAxisd(20.0 * M_PI / 180.0, Eigen::Vector3d::UnitY())),
             Eigen::Quaterniond(Eigen::AngleAxisd(M_PI, Eigen::Vector3d::UnitX())),
         }) {
        ctl::HoverController hc;
        hc.g.hover_throttle = HOVER;
        hc.g.idle_throttle = 0.06;
        hc.g.max_throttle = 0.80;
        hc.g.thr_slew = 1.0;
        hc.g.att_kp = 6.0;
        hc.g.att_kd = 0.2;
        hc.g.rate_max = 6.0;
        hc.g.ang_accel_max = 80.0;
        hc.g.rate_tau = 0.02;
        hc.plant.curves = {ctl::RateCurve(55, 89, 0, ctl::SETPOINT_RATE_LIMIT),
                           ctl::RateCurve(55, 89, 0, ctl::SETPOINT_RATE_LIMIT),
                           ctl::RateCurve(55, 89, 0, ctl::SETPOINT_RATE_LIMIT)};
        hc.reset(0.55);   // entered LAND from high-throttle COURSE
        hc.set_reference({0.0, 0.0}, 0.0);

        Eigen::Quaterniond q = q0.normalized();
        Eigen::Vector3d w = Eigen::Vector3d::Zero();
        for (int k = 0; k < 150; ++k) {
            const Eigen::Matrix3d R = q.toRotationMatrix();
            const double bz = R(2, 2);
            const double r_e = std::atan2(R(2, 1), R(2, 2));
            const double p_e = -std::asin(std::clamp(R(2, 0), -1.0, 1.0));
            const double y_e = std::atan2(R(1, 0), R(0, 0));
            const std::array<double, 4> qa{q.w(), q.x(), q.y(), q.z()};
            const ctl::HoverOut o = hc.step(0.01, {0, 0, -2.0}, {0, 0, 0}, r_e, p_e, y_e, {w.x(), w.y(), w.z()},
                                            2.0, 0.0, 2.0, -0.4, {0, 0}, {0, 0}, std::nullopt, HOVER, &qa);
            if (bz <= 0.0) {
                EXPECT_DOUBLE_EQ(o.throttle, hc.g.idle_throttle) << "step " << k << " bz=" << bz;
            }
            w = Eigen::Vector3d(o.w_cmd[0], o.w_cmd[1], o.w_cmd[2]);
            const double wn = w.norm();
            if (wn > 1e-9) {
                q = (q * Eigen::Quaterniond(Eigen::AngleAxisd(wn * 0.01, w / wn))).normalized();
            }
        }
        EXPECT_GT(q.toRotationMatrix()(2, 2), 0.99);
    }
}
