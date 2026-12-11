// The simulator's quadcopter from first principles (docs/architecture/simulator.md §2-§3): a rigid
// body on four rotors (rigid_body.hpp), each a propeller (rotor.hpp) on a DC motor under a duty ESC
// (motor.hpp), fed by a two-branch pack (battery.hpp), with the airframe's aerodynamics (aero.hpp)
// and the pad and the gates as solids (contact.hpp). The FC is outside: the plant takes the motor
// outputs a Betaflight makes (the hand-written model or the Betaflight simulator), 0..1, idle
// included, which is the ESC's duty.
//
// The state (RK4, one step a call): position, velocity, attitude, body rates, the four rotor speeds,
// the pack's slow branch and the energy it has given. The pack's terminal voltage is solved with
// the motors' currents at each evaluation (the windings' inductance neglected), so a load step sags
// the bus at once.
//
// Rotors in the plant's order, QUADX, body FRD: 0 front-right, 1 rear-right, 2 rear-left,
// 3 front-left. Props in: front-right and rear-left turn counter-clockwise seen from above.
#pragma once

#include <array>
#include <string>
#include <vector>

#include <Eigen/Dense>
#include <Eigen/Geometry>

#include "sim/aero.hpp"
#include "sim/battery.hpp"
#include "sim/contact.hpp"
#include "sim/motor.hpp"
#include "sim/rigid_body.hpp"
#include "sim/rotor.hpp"

namespace aigp {
namespace sim {

// Gollum's numbers by default (§6): which is measured and which an estimate is in the spec.
struct PlantParams {
    Body body;
    double arm_m = 0.17;                 // the centre to a motor
    double rotor_above_cg_m = 0.03;      // the rotor plane over the centre of mass
    Prop prop;
    Motor motor;
    Pack pack;
    Aero aero;
    double avionics_a = 1.0;             // the Jetson, the FC, the camera
    double rho = 1.18;
    double rotor_height_on_pad_m = 0.10; // the rotor plane over the ground, sitting on the pad
    double strike_radius_m = 0.27;       // the prop circle: the body against a gate
};

class Plant {
   public:
    explicit Plant(const PlantParams& prm, std::vector<Gate> gates = {}, GateFrame frame = {});

    // at rest on the pad (z 0) or in the air, level, heading `yaw` (rad); `motors_at_hover`: the
    // rotors at the hover's speed and the pack's slow branch at the hover's current
    void reset(const Eigen::Vector3d& p_ned, double yaw, bool motors_at_hover = false);
    // from any state: a logged one (the short-horizon score), or a test's; the pack keeps its own.
    // `motor_out`, `armed`: what the ESCs are being sent, so the bus reads right until the next step
    void set_state(const BodyState& s, const std::array<double, 4>& omega, const std::array<double, 4>& motor_out = {},
                   bool armed = false);
    // one RK4 step of `dt` s, the motor outputs held over it (rotor order above). Not armed: the
    // ESCs are off and the rotors coast. A struck drone's ESCs stop.
    void step(double dt, const std::array<double, 4>& motor_out, bool armed);

    const PlantParams& params() const { return prm_; }
    const BodyState& body() const { return s_; }
    Eigen::Vector3d rpy() const;                              // ZYX, rad
    Eigen::Vector3d specific_force_body() const;              // what an accelerometer reads, FRD
    const std::array<double, 4>& omega() const { return omega_; }      // rad/s
    const std::array<double, 4>& thrust() const { return thrust_; }    // N
    const std::array<double, 4>& motor_current() const { return i_motor_; }   // A, each winding
    double voltage() const { return v_bus_; }
    double current() const { return i_bus_; }
    double used_mah() const { return used_ah_ * 1000.0; }
    bool on_ground() const { return on_ground_; }
    bool vortex_ring() const { return vortex_ring_; }
    bool struck() const { return !strike_.empty(); }
    const std::string& strike() const { return strike_; }

    // the static hover: each rotor's speed for a quarter of the weight, and the duty that holds it
    // there at the pack's rest voltage (its slow branch settled)
    double hover_omega() const { return omega_hover_; }
    double hover_duty() const;

    // the rotors' hubs (body FRD, at the rotor plane) and spins (+1: about +z body, clockwise seen
    // from above)
    const std::array<Eigen::Vector3d, 4>& hubs() const { return hub_; }
    const std::array<double, 4>& spins() const { return spin_; }

   private:
    using X = Eigen::Matrix<double, 20, 1>;    // p v q(wxyz) w omega[4] v1 e used_ah
    struct Eval {
        X dx;
        Eigen::Vector3d f_body;
        std::array<double, 4> thrust, i_motor;
        double v_bus, i_bus;
        bool vortex_ring;
    };
    Eval eval(const X& x, const std::array<double, 4>& d, bool armed) const;
    double bus_voltage(const std::array<double, 4>& d, const std::array<double, 4>& omega, bool armed, double v1,
                       double e, double r_series) const;
    X pack_state() const;
    void unpack_state(const X& x);
    void take(const Eval& ev);

    PlantParams prm_;
    std::vector<Gate> gates_;
    GateFrame frame_;
    std::array<Eigen::Vector3d, 4> hub_;
    std::array<double, 4> spin_;
    double omega_hover_, adjacent_m_, opposite_m_;
    // state
    BodyState s_;
    std::array<double, 4> omega_{}, thrust_{}, i_motor_{};
    double v1_ = 0.0, e_ = 0.0, used_ah_ = 0.0, v_bus_ = 0.0, i_bus_ = 0.0;
    Eigen::Vector3d f_body_ = Eigen::Vector3d::Zero();
    bool on_ground_ = true, vortex_ring_ = false;
    std::string strike_;
};

}  // namespace sim
}  // namespace aigp
