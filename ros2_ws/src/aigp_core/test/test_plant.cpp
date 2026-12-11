// The first-principles quadcopter (native/sim/plant.hpp), against closed forms
// (docs/architecture/simulator.md §8): the prop's curve, the hover's equilibrium, a free body's
// energy and angular momentum with its rotors spinning, the motor's time constant, the pack's
// step, Cheeseman-Bennett, the rotor drag's decay in the body's axes, the torques' signs, the pad
// and the gates.
//
//   colcon test --packages-select aigp_core   (or build/aigp_core/test_plant)
#include <gtest/gtest.h>

#include <cmath>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "sim/plant.hpp"

using aigp::sim::Aero;
using aigp::sim::BodyState;
using aigp::sim::Gate;
using aigp::sim::Plant;
using aigp::sim::PlantParams;
using aigp::sim::Prop;
using aigp::sim::RotorForce;
using Vec3 = Eigen::Vector3d;

namespace {

constexpr double DT = 0.001, G = aigp::sim::GRAVITY, PI = 3.14159265358979323846;

std::array<double, 4> all(double d) { return {d, d, d, d}; }

void fly(Plant& q, const std::array<double, 4>& d, double seconds, bool armed = true) {
    for (int k = 0; k < static_cast<int>(std::lround(seconds / DT)); ++k) q.step(DT, d, armed);
}

// no aerodynamics past the rotors' static thrust: the closed forms' world
PlantParams still_air() {
    PlantParams p;
    p.aero = Aero();
    p.aero.d_x = p.aero.d_y = p.aero.d_z = p.aero.k_h = p.aero.body_cda_m2 = 0.0;
    p.rotor_height_on_pad_m = 1e4;      // the ground 10 km below: out of ground effect anywhere
    return p;
}

BodyState at(const Vec3& p, const Vec3& v = Vec3::Zero(), double yaw = 0.0, const Vec3& w = Vec3::Zero()) {
    BodyState s;
    s.p = p;
    s.v = v;
    s.q = Eigen::Quaterniond(Eigen::AngleAxisd(yaw, Vec3::UnitZ()));
    s.w = w;
    return s;
}

}  // namespace

TEST(Rotor, ThrustAndTorqueFollowTheMeasuredCurve) {
    const Prop prop;
    const double rho = 1.18, omega = 800.0, n = omega / (2 * PI), d = prop.diameter_m;
    const RotorForce st = aigp::sim::rotor_force(prop, omega, 0.0, rho);
    EXPECT_NEAR(st.thrust_n, prop.ct0 * rho * n * n * std::pow(d, 4), 1e-12);
    EXPECT_NEAR(st.torque_nm, prop.cp0 * rho * n * n * std::pow(d, 5) / (2 * PI), 1e-12);
    // climbing at J 0.204 (UIUC 0.0725 against the static 0.0916)
    const RotorForce cl = aigp::sim::rotor_force(prop, omega, 0.204 * n * d, rho);
    EXPECT_NEAR(cl.thrust_n / st.thrust_n, 0.0725 / 0.0916, 1e-9);
    EXPECT_NEAR(cl.torque_nm / st.torque_nm, 0.0369 / 0.0366, 1e-9);
    // descending gains thrust; past half the induced velocity it is held and flagged
    const double v_h = std::sqrt(st.thrust_n / (2 * rho * PI * d * d / 4));
    const RotorForce de = aigp::sim::rotor_force(prop, omega, -0.3 * v_h, rho);
    EXPECT_GT(de.thrust_n, st.thrust_n);
    EXPECT_FALSE(de.vortex_ring);
    const RotorForce vr = aigp::sim::rotor_force(prop, omega, -2.0 * v_h, rho);
    EXPECT_TRUE(vr.vortex_ring);
    EXPECT_NEAR(vr.thrust_n, aigp::sim::rotor_force(prop, omega, -0.5 * v_h, rho).thrust_n, 1e-12);
    EXPECT_EQ(aigp::sim::rotor_force(prop, 0.0, 1.0, rho).thrust_n, 0.0);
}

TEST(Plant, HoversAtItsEquilibrium) {
    Plant q(still_air());
    q.reset(Vec3(0, 0, -5), 0.0, true);
    const double d = q.hover_duty();
    fly(q, all(d), 3.0);
    const double weight = q.params().body.mass_kg * G;
    double total = 0.0;
    for (double t : q.thrust()) total += t;
    EXPECT_NEAR(total, weight, 2e-3 * weight);
    EXPECT_LT(std::fabs(q.body().v.z()), 0.01);
    EXPECT_LT(std::fabs(q.body().p.z() + 5.0), 0.02);
    EXPECT_LT(q.body().w.norm(), 1e-9);
    for (double w : q.omega()) EXPECT_NEAR(w, q.hover_omega(), 1e-3 * q.hover_omega());
    // the pack: what the motors draw is what the bus gives (the slow branch settled at reset)
    double drawn = q.params().avionics_a;
    for (double i : q.motor_current()) drawn += d * i / q.params().motor.esc_eff;
    EXPECT_NEAR(q.current(), drawn, 1e-9);
    // the accelerometer reads one g up
    EXPECT_NEAR(q.specific_force_body().z(), -G, 2e-3 * G);
    std::printf("hover: duty %.3f, %.0f rpm, %.2f V, %.1f A\n", d, q.hover_omega() * 60 / (2 * PI), q.voltage(), q.current());
}

TEST(Plant, AFreeBodyKeepsItsEnergyAndAngularMomentum) {
    // the rotors spin freely (no air, no friction, ESCs off), unevenly, so their momentum is not
    // zero and the tumbling body precesses about it
    PlantParams p = still_air();
    p.prop.ct0 = p.prop.cp0 = 0.0;
    p.motor.i0_a = 0.0;
    Plant q(p);
    const std::array<double, 4> spin = {900.0, 600.0, 900.0, 300.0};
    q.set_state(at(Vec3(0, 0, -100), Vec3(1.0, -0.5, 0.0), 0.3, Vec3(2.0, -1.0, 0.5)), spin);
    const double m = p.body.mass_kg, jr = p.motor.j_rotor;
    auto energy = [&] {
        const BodyState& s = q.body();
        return 0.5 * m * s.v.squaredNorm() + 0.5 * s.w.dot(p.body.inertia * s.w) - m * G * s.p.z();
    };
    auto momentum = [&] {
        const BodyState& s = q.body();
        Vec3 h = p.body.inertia * s.w;
        for (size_t k = 0; k < 4; ++k) h.z() += jr * q.spins()[k] * q.omega()[k];
        return Vec3(s.q.toRotationMatrix() * h);
    };
    const double e0 = energy();
    const Vec3 l0 = momentum();
    fly(q, all(0.0), 3.0, false);
    EXPECT_NEAR(energy(), e0, 1e-7 * std::fabs(e0));
    EXPECT_LT((momentum() - l0).norm(), 1e-9);
    for (size_t k = 0; k < 4; ++k) EXPECT_NEAR(q.omega()[k], spin[k], 1e-9);
}

TEST(Plant, ARotorSpoolsUpWithTheMotorsTimeConstant) {
    // an ideal source (no sag), a small duty step from hover: omega follows a first-order lag of
    // tau = J_r / (k_t^2 / R + dQ/domega) about the hover point
    PlantParams p = still_air();
    p.pack.r0_ohm = p.pack.r1_ohm = 0.0;
    p.avionics_a = 0.0;
    Plant q(p);
    q.reset(Vec3(0, 0, -50), 0.0, true);
    const double d0 = q.hover_duty(), w0 = q.hover_omega();
    // the end speed of the step, from the same torque balance
    double lo = w0, hi = 2 * w0;
    const double v = q.voltage(), d1 = d0 + 0.01;
    for (int k = 0; k < 80; ++k) {
        const double mid = 0.5 * (lo + hi);
        const double tm = aigp::sim::motor_torque(p.motor, aigp::sim::motor_current(p.motor, d1, v, mid), mid);
        (tm > aigp::sim::rotor_force(p.prop, mid, 0.0, p.rho).torque_nm ? lo : hi) = mid;
    }
    const double w1 = 0.5 * (lo + hi);
    const double kt = p.motor.kt(), dq = 2.0 * aigp::sim::rotor_force(p.prop, w0, 0.0, p.rho).torque_nm / w0;
    const double tau = p.motor.j_rotor / (kt * kt / p.motor.r_ohm + dq);
    double t63 = -1.0;
    for (int k = 1; k <= 200 && t63 < 0; ++k) {
        q.step(DT / 10, all(d1), true);   // finer than the plant's 1 ms to time it
        if (q.omega()[0] >= w0 + 0.632 * (w1 - w0)) t63 = k * DT / 10;
    }
    EXPECT_NEAR(t63, tau, 0.05 * tau);
    std::printf("motor: tau %.1f ms (closed form %.1f ms), %.0f -> %.0f rad/s\n", t63 * 1e3, tau * 1e3, w0, w1);
}

TEST(Plant, ThePackStepsThroughItsTwoBranches) {
    // a constant draw (the avionics at 20 A, the ESCs off) on a pack too large to discharge:
    // V(t) = V_oc - R0 I - R1 I (1 - exp(-t / tau1))
    PlantParams p = still_air();
    p.avionics_a = 20.0;
    p.pack.capacity_ah = 1e6;
    const double voc = p.pack.cells * p.pack.cell_v_rest, i = p.avionics_a;
    Plant r(p);
    r.reset(Vec3(0, 0, 0), 0.0);
    double t = 0.0;
    for (double mark : {0.5, 3.0, 12.0, 40.0}) {
        while (t < mark - 1e-9) {
            r.step(DT * 10, all(0.0), false);
            t += DT * 10;
        }
        const double expect = voc - p.pack.r0_ohm * i - p.pack.r1_ohm * i * (1.0 - std::exp(-t / p.pack.tau1_s));
        EXPECT_NEAR(r.voltage(), expect, 1e-6) << "at " << t << " s";
    }
}

TEST(Aero, GroundEffectIsCheesemanBennettAloneAndFadesWithHeight) {
    const double r = 0.1016;
    EXPECT_NEAR(aigp::sim::ground_effect(r, r, 1e6, 1e6, 0.0), 1.0 / (1.0 - 1.0 / 16.0), 1e-12);
    EXPECT_NEAR(aigp::sim::ground_effect(r, 0.1 * r, 1e6, 1e6, 0.0), aigp::sim::ground_effect(r, 0.5 * r, 1e6, 1e6, 0.0), 1e-12);
    EXPECT_LT(aigp::sim::ground_effect(r, 20 * r, 0.24, 0.34, 2.0) - 1.0, 2e-3);
    // the neighbours and the body add to it (Sanchez-Cuevas 2017)
    EXPECT_GT(aigp::sim::ground_effect(r, r, 0.24, 0.34, 2.0), aigp::sim::ground_effect(r, r, 1e6, 1e6, 0.0));
}

TEST(Plant, RotorDragDecaysTheSpeedInTheBodysAxes) {
    // level at hover, heading east (yaw 90 deg), moving east: body x. The drag's d_x and d_y differ,
    // so a drag taken in the world's axes would decay it at the other rate
    PlantParams p = still_air();
    p.rotor_above_cg_m = 0.0;           // the drag at the centre's height: no pitching moment
    p.aero.d_x = 0.4;
    p.aero.d_y = 0.2;
    Plant q(p);
    q.reset(Vec3(0, 0, -50), 0.0, true);
    const std::array<double, 4> w = q.omega();
    q.set_state(at(Vec3(0, 0, -50), Vec3(0, 2.0, 0), PI / 2), w);
    fly(q, all(q.hover_duty()), 1.0);
    EXPECT_NEAR(q.body().v.y(), 2.0 * std::exp(-p.aero.d_x), 0.01 * 2.0 * std::exp(-p.aero.d_x));
    EXPECT_LT(std::fabs(q.body().v.x()), 1e-6);
}

TEST(Plant, TheMotorsTurnItTheWayBetaflightsMixerExpects) {
    // QUADX, props in: more on the CCW pair (front-right, rear-left) yaws right; more on the left
    // pair rolls right; more on the front pair pitches the nose up
    auto rates_after = [](const std::array<double, 4>& delta) {
        Plant q(still_air());
        q.reset(Vec3(0, 0, -50), 0.0, true);
        const double d = q.hover_duty();
        fly(q, {d + delta[0], d + delta[1], d + delta[2], d + delta[3]}, 0.2);
        return q.body().w;
    };
    const double e = 0.01;
    const Vec3 yaw = rates_after({e, -e, e, -e}), roll = rates_after({-e, -e, e, e}), pitch = rates_after({e, -e, -e, e});
    EXPECT_GT(yaw.z(), 0.05);
    EXPECT_GT(roll.x(), 0.5);
    EXPECT_GT(pitch.y(), 0.5);
    EXPECT_LT(std::fabs(yaw.x()) + std::fabs(yaw.y()), 0.1 * yaw.z());
}

TEST(Plant, ThePadHoldsItAndTheAccelerometerReadsOneG) {
    Plant q{PlantParams()};
    q.reset(Vec3(0, 0, 0), 0.4);
    fly(q, all(0.1), 1.0);
    EXPECT_TRUE(q.on_ground());
    EXPECT_EQ(q.body().p.z(), 0.0);
    EXPECT_NEAR(q.specific_force_body().z(), -G, 1e-12);
    EXPECT_NEAR(q.rpy().z(), 0.4, 1e-12);
}

TEST(Plant, ThroughTheOpeningIsClearAndAPostIsAStrike) {
    std::vector<Gate> gates = {{"3", Vec3(5.0, 0.0, -1.35), Vec3(1.0, 0.0, 0.0)}};
    auto fly_past = [&](double east) {
        Plant q(still_air(), gates);
        q.reset(Vec3(0, east, -1.35), 0.0, true);
        q.set_state(at(Vec3(0, east, -1.35), Vec3(2.0, 0, 0)), q.omega());
        fly(q, all(q.hover_duty()), 4.0);
        return q.strike();
    };
    EXPECT_EQ(fly_past(0.0), "");
    EXPECT_EQ(fly_past(1.05).rfind("gate 3 right post", 0), 0u);
}

TEST(Plant, ClimbingLosesThrustAndDescendingGainsIt) {
    // at the hover's rotor speed: climbing 3 m/s the air comes into the discs faster (J > 0, the
    // curve falls); descending 1.5 m/s it comes slower
    auto thrust_moving = [](double v_down) {
        Plant q(still_air());
        q.reset(Vec3(0, 0, -50), 0.0, true);
        q.set_state(at(Vec3(0, 0, -50), Vec3(0, 0, v_down)), q.omega());
        double total = 0.0;
        for (double t : q.thrust()) total += t;
        return total;
    };
    const double hover = thrust_moving(0.0);
    EXPECT_LT(thrust_moving(-3.0), 0.95 * hover);
    EXPECT_GT(thrust_moving(1.5), 1.02 * hover);
}

TEST(Plant, ItsRigidBodyFliesRotorPysTrajectory) {
    // tools/sysid/rotorpy_fixture.py: RotorPy's quadcopter with this plant's mass, inertia, hubs,
    // spins and rotor coefficients, tumbling on four sinusoids for 3 s. This plant's rigid body
    // (body_rate, RK4 at 1 ms) on the rotor speeds RotorPy turned, through this plant's own hubs,
    // spins and static rotor forces, must fly the same path: within 1 cm, 0.1 deg and 0.01 rad/s
    std::ifstream f(std::string(FIXTURES) + "/rotorpy_tumble.csv");
    ASSERT_TRUE(f.good());
    std::vector<std::vector<double>> rows;
    for (std::string line; std::getline(f, line);) {
        if (line.empty() || line[0] == '#' || line[0] == 't') continue;
        std::vector<double> r;
        std::stringstream ss(line);
        for (std::string x; std::getline(ss, x, ',');) r.push_back(std::stod(x));
        rows.push_back(r);
    }
    ASSERT_EQ(rows.size(), 3001u);
    const PlantParams p = still_air();
    const Plant q(p);
    auto state_of = [](const std::vector<double>& r) {
        BodyState s;
        s.p = Vec3(r[5], r[6], r[7]);
        s.v = Vec3(r[8], r[9], r[10]);
        s.q = Eigen::Quaterniond(r[11], r[12], r[13], r[14]);
        s.w = Vec3(r[15], r[16], r[17]);
        return s;
    };
    auto omega_at = [&](size_t k, double frac) {
        std::array<double, 4> w;
        for (size_t m = 0; m < 4; ++m) w[m] = rows[k][1 + m] + frac * (rows[k + 1][1 + m] - rows[k][1 + m]);
        return w;
    };
    auto rate = [&](const BodyState& s, const std::array<double, 4>& w) {
        Vec3 f = Vec3::Zero(), tau = Vec3::Zero();
        for (size_t m = 0; m < 4; ++m) {
            const RotorForce rf = aigp::sim::rotor_force(p.prop, w[m], 0.0, p.rho);
            const Vec3 fm(0.0, 0.0, -rf.thrust_n);
            f += fm;
            tau += q.hubs()[m].cross(fm);
            tau.z() -= q.spins()[m] * rf.torque_nm;     // a rotor without inertia: its motor's torque is the drag's
        }
        return aigp::sim::body_rate(p.body, s, f, tau, Vec3::Zero());
    };
    auto advance = [](const BodyState& s, const aigp::sim::BodyRate& r, double h) {
        BodyState o = s;
        o.p += h * r.p;
        o.v += h * r.v;
        o.q = Eigen::Quaterniond(s.q.w() + h * r.q(0), s.q.x() + h * r.q(1), s.q.y() + h * r.q(2), s.q.z() + h * r.q(3));
        o.w += h * r.w;
        return o;
    };
    BodyState s = state_of(rows[0]);
    double worst_p = 0.0, worst_att = 0.0, worst_w = 0.0;
    for (size_t k = 0; k + 1 < rows.size(); ++k) {
        const aigp::sim::BodyRate k1 = rate(s, omega_at(k, 0.0));
        const aigp::sim::BodyRate k2 = rate(advance(s, k1, 0.5 * DT), omega_at(k, 0.5));
        const aigp::sim::BodyRate k3 = rate(advance(s, k2, 0.5 * DT), omega_at(k, 0.5));
        const aigp::sim::BodyRate k4 = rate(advance(s, k3, DT), omega_at(k, 1.0));
        aigp::sim::BodyRate sum;
        sum.p = k1.p + 2 * k2.p + 2 * k3.p + k4.p;
        sum.v = k1.v + 2 * k2.v + 2 * k3.v + k4.v;
        sum.q = k1.q + 2 * k2.q + 2 * k3.q + k4.q;
        sum.w = k1.w + 2 * k2.w + 2 * k3.w + k4.w;
        s = advance(s, sum, DT / 6.0);
        s.q.normalize();
        const BodyState ref = state_of(rows[k + 1]);
        worst_p = std::max(worst_p, (s.p - ref.p).norm());
        worst_att = std::max(worst_att, s.q.angularDistance(ref.q.normalized()));
        worst_w = std::max(worst_w, (s.w - ref.w).norm());
    }
    std::printf("rotorpy: worst over 3 s: %.2e m, %.2e deg, %.2e rad/s; it fell %.1f m and turned %.0f deg\n", worst_p,
                worst_att * 180 / PI, worst_w, state_of(rows.back()).p.z() - state_of(rows[0]).p.z(),
                state_of(rows.back()).q.angularDistance(state_of(rows[0]).q) * 180 / PI);
    EXPECT_LT(worst_p, 0.01);
    EXPECT_LT(worst_att * 180 / PI, 0.1);
    EXPECT_LT(worst_w, 0.01);
}
