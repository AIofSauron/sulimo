// The simulator's quadcopter from first principles: see plant.hpp.
#include "sim/plant.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>

namespace aigp {
namespace sim {

namespace {
using Vec3 = Eigen::Vector3d;
double clampd(double x, double lo, double hi) { return std::min(std::max(x, lo), hi); }
}  // namespace

Plant::Plant(const PlantParams& prm, std::vector<Gate> gates, GateFrame frame)
    : prm_(prm), gates_(std::move(gates)), frame_(frame) {
    const double h = prm_.arm_m / std::sqrt(2.0), up = -prm_.rotor_above_cg_m;
    hub_ = {Vec3(h, h, up), Vec3(-h, h, up), Vec3(-h, -h, up), Vec3(h, -h, up)};
    spin_ = {-1.0, 1.0, -1.0, 1.0};
    adjacent_m_ = 2.0 * h;
    opposite_m_ = 2.0 * prm_.arm_m;
    omega_hover_ = omega_for_thrust(prm_.prop, prm_.body.mass_kg * GRAVITY / 4.0, prm_.rho);
    reset(Vec3::Zero(), 0.0);
}

double Plant::bus_voltage(const std::array<double, 4>& d, const std::array<double, 4>& omega, bool armed, double v1,
                          double e, double r_series) const {
    // V = V_oc - v1 - R (I_av + sum d_i (d_i V - omega_i / K_v) / (R_w eta)): linear in V
    const double k = 1.0 / (prm_.motor.r_ohm * prm_.motor.esc_eff);
    double sdd = 0.0, sde = 0.0;
    if (armed) {
        for (size_t m = 0; m < 4; ++m) {
            sdd += d[m] * d[m];
            sde += d[m] * omega[m] / prm_.motor.kv_rad();
        }
    }
    const double v_oc = prm_.pack.cells * cell_ocv(e);
    return (v_oc - v1 - r_series * (prm_.avionics_a - k * sde)) / (1.0 + r_series * k * sdd);
}

double Plant::hover_duty() const {
    const std::array<double, 4> w = {omega_hover_, omega_hover_, omega_hover_, omega_hover_};
    const RotorForce rf = rotor_force(prm_.prop, omega_hover_, 0.0, prm_.rho);
    const double e0 = energy_at_ocv(prm_.pack.cell_v_rest);
    double lo = 0.0, hi = 1.0;
    for (int k = 0; k < 60; ++k) {
        const double mid = 0.5 * (lo + hi);
        const std::array<double, 4> d = {mid, mid, mid, mid};
        const double v = bus_voltage(d, w, true, 0.0, e0, prm_.pack.r0_ohm + prm_.pack.r1_ohm);
        const double torque = motor_torque(prm_.motor, sim::motor_current(prm_.motor, mid, v, omega_hover_), omega_hover_);
        (torque < rf.torque_nm ? lo : hi) = mid;
    }
    return 0.5 * (lo + hi);
}

void Plant::reset(const Vec3& p_ned, double yaw, bool motors_at_hover) {
    s_ = BodyState();
    s_.p = p_ned;
    s_.q = Eigen::Quaterniond(Eigen::AngleAxisd(yaw, Vec3::UnitZ()));
    omega_.fill(motors_at_hover ? omega_hover_ : 0.0);
    e_ = energy_at_ocv(prm_.pack.cell_v_rest);
    used_ah_ = 0.0;
    v1_ = 0.0;
    on_ground_ = p_ned.z() >= 0.0;
    strike_.clear();
    std::array<double, 4> d{};
    bool armed = false;
    if (motors_at_hover) {
        d.fill(hover_duty());
        armed = true;
        // the slow branch settled at the hover's current
        const double v = bus_voltage(d, omega_, true, 0.0, e_, prm_.pack.r0_ohm + prm_.pack.r1_ohm);
        double i_bus = prm_.avionics_a;
        for (size_t m = 0; m < 4; ++m) i_bus += d[m] * sim::motor_current(prm_.motor, d[m], v, omega_[m]) / prm_.motor.esc_eff;
        v1_ = prm_.pack.r1_ohm * i_bus;
    }
    take(eval(pack_state(), d, armed));
}

void Plant::set_state(const BodyState& s, const std::array<double, 4>& omega, const std::array<double, 4>& motor_out,
                      bool armed) {
    s_ = s;
    s_.q.normalize();
    omega_ = omega;
    on_ground_ = false;
    std::array<double, 4> d;
    for (size_t m = 0; m < 4; ++m) d[m] = clampd(motor_out[m], 0.0, 1.0);
    take(eval(pack_state(), d, armed && !struck()));
}

Plant::X Plant::pack_state() const {
    X x;
    x.segment<3>(0) = s_.p;
    x.segment<3>(3) = s_.v;
    x.segment<4>(6) = Eigen::Vector4d(s_.q.w(), s_.q.x(), s_.q.y(), s_.q.z());
    x.segment<3>(10) = s_.w;
    for (size_t m = 0; m < 4; ++m) x(13 + m) = omega_[m];
    x(17) = v1_;
    x(18) = e_;
    x(19) = used_ah_;
    return x;
}

void Plant::unpack_state(const X& x) {
    s_.p = x.segment<3>(0);
    s_.v = x.segment<3>(3);
    s_.q = Eigen::Quaterniond(x(6), x(7), x(8), x(9)).normalized();
    s_.w = x.segment<3>(10);
    for (size_t m = 0; m < 4; ++m) omega_[m] = std::max(x(13 + m), 0.0);
    v1_ = x(17);
    e_ = x(18);
    used_ah_ = x(19);
}

Plant::Eval Plant::eval(const X& x, const std::array<double, 4>& d, bool armed) const {
    BodyState s;
    s.p = x.segment<3>(0);
    s.v = x.segment<3>(3);
    s.q = Eigen::Quaterniond(x(6), x(7), x(8), x(9)).normalized();
    s.w = x.segment<3>(10);
    std::array<double, 4> omega;
    for (size_t m = 0; m < 4; ++m) omega[m] = std::max(x(13 + m), 0.0);
    const double v1 = x(17), e = x(18);
    const Eigen::Matrix3d R = s.q.toRotationMatrix();
    const Vec3 vb = R.transpose() * s.v;
    const double mass = prm_.body.mass_kg, r_prop = prm_.prop.diameter_m / 2.0;

    Eval ev;
    ev.dx.setZero();
    ev.vortex_ring = false;
    ev.v_bus = bus_voltage(d, omega, armed, v1, e, prm_.pack.r0_ohm);
    ev.i_bus = prm_.avionics_a;
    Vec3 f = body_drag(prm_.aero, prm_.rho, vb), tau = Vec3::Zero(), h_rotor = Vec3::Zero();
    for (size_t m = 0; m < 4; ++m) {
        const double i = armed ? sim::motor_current(prm_.motor, d[m], ev.v_bus, omega[m]) : 0.0;
        if (armed) ev.i_bus += d[m] * i / prm_.motor.esc_eff;
        ev.i_motor[m] = i;
        // the rotor's air: the body's velocity at its hub; climb (along body -z) positive
        const Vec3 v_hub = vb + s.w.cross(hub_[m]);
        const RotorForce rf = rotor_force(prm_.prop, omega[m], -v_hub.z(), prm_.rho);
        ev.vortex_ring = ev.vortex_ring || rf.vortex_ring;
        // the rotor plane's height over the ground: on the pad it is rotor_height_on_pad_m
        const double hub_z = s.p.z() + (R * hub_[m]).z() + prm_.rotor_above_cg_m;
        const double ge = ground_effect(r_prop, prm_.rotor_height_on_pad_m - hub_z, adjacent_m_, opposite_m_, prm_.aero.ground_kb);
        const double ratio = omega[m] / omega_hover_;
        const double thrust = rf.thrust_n * ge + (mass / 4.0) * prm_.aero.k_h * (vb.x() * vb.x() + vb.y() * vb.y()) * ratio * ratio;
        ev.thrust[m] = thrust;
        const Vec3 fm = Vec3(0.0, 0.0, -thrust) + rotor_drag(prm_.aero, mass, ratio, v_hub);
        f += fm;
        tau += hub_[m].cross(fm);
        // the motor drives the rotor and reacts on the body; the air drags the rotor
        const double tm = motor_torque(prm_.motor, i, omega[m]);
        tau.z() -= spin_[m] * tm;
        double wdot = (tm - rf.torque_nm) / prm_.motor.j_rotor;
        if (omega[m] <= 0.0 && wdot < 0.0) wdot = 0.0;
        ev.dx(13 + m) = wdot;
        h_rotor.z() += prm_.motor.j_rotor * spin_[m] * omega[m];
    }
    const BodyRate br = body_rate(prm_.body, s, f, tau, h_rotor);
    ev.dx.segment<3>(0) = br.p;
    ev.dx.segment<3>(3) = br.v;
    ev.dx.segment<4>(6) = br.q;
    ev.dx.segment<3>(10) = br.w;
    ev.dx(17) = (prm_.pack.r1_ohm * ev.i_bus - v1) / prm_.pack.tau1_s;
    ev.dx(18) = ev.v_bus * ev.i_bus / (prm_.pack.cells * prm_.pack.capacity_ah * 3600.0);
    ev.dx(19) = ev.i_bus / 3600.0;
    ev.f_body = f;
    return ev;
}

void Plant::take(const Eval& ev) {
    f_body_ = ev.f_body;
    thrust_ = ev.thrust;
    i_motor_ = ev.i_motor;
    v_bus_ = ev.v_bus;
    i_bus_ = ev.i_bus;
    vortex_ring_ = ev.vortex_ring;
}

void Plant::step(double dt, const std::array<double, 4>& motor_out, bool armed) {
    armed = armed && !struck();
    std::array<double, 4> d;
    for (size_t m = 0; m < 4; ++m) d[m] = clampd(motor_out[m], 0.0, 1.0);
    const X x = pack_state();
    const X k1 = eval(x, d, armed).dx;
    const X k2 = eval(x + 0.5 * dt * k1, d, armed).dx;
    const X k3 = eval(x + 0.5 * dt * k2, d, armed).dx;
    const X k4 = eval(x + dt * k3, d, armed).dx;
    unpack_state(x + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4));

    // the pad: pressed into it, the drone sits level and still on it
    if (s_.p.z() >= 0.0) {
        s_.p.z() = 0.0;
        if (s_.v.z() >= 0.0) {
            const double yaw = rpy().z();
            s_.v.setZero();
            s_.w.setZero();
            s_.q = Eigen::Quaterniond(Eigen::AngleAxisd(yaw, Vec3::UnitZ()));
            on_ground_ = true;
        }
    } else {
        on_ground_ = false;
    }
    if (!on_ground_ && !struck()) {
        const std::string hit = gate_member_touched(gates_, frame_, s_.p, prm_.strike_radius_m);
        if (!hit.empty()) {
            std::ostringstream os;
            os.precision(2);
            os << std::fixed << hit << " at " << s_.v.norm() << " m/s";
            strike_ = os.str();
        }
    }
    take(eval(pack_state(), d, armed));
}

Vec3 Plant::rpy() const {
    const Eigen::Matrix3d R = s_.q.toRotationMatrix();
    return Vec3(std::atan2(R(2, 1), R(2, 2)), -std::asin(clampd(R(2, 0), -1.0, 1.0)), std::atan2(R(1, 0), R(0, 0)));
}

Vec3 Plant::specific_force_body() const {
    // on the pad the ground holds the weight
    if (on_ground_) return s_.q.toRotationMatrix().transpose() * Vec3(0.0, 0.0, -GRAVITY);
    return f_body_ / prm_.body.mass_kg;
}

}  // namespace sim
}  // namespace aigp
