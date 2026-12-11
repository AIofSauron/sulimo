// The airframe's aerodynamics past the rotors' own thrust and torque (docs/architecture/simulator.md
// §3.4), one consistent level:
//
//   rotor drag   per rotor, -(m / 4) (omega / omega_hover) D v_rotor in the body frame, at the rotor
//                plane: Faessler, Franchi & Scaramuzza 2018 (RA-L) with D = diag(d_x, d_y, d_z)
//                mass-normalised, shared over the rotors by their speed (Kai et al. 2017). It lumps
//                induced drag and blade flapping: there is no separate flapping or translational-
//                lift term. Applied at the rotor plane it makes the flapping moment.
//   k_h          the thrust's gain with horizontal speed, (m / 4) k_h v_h^2 a rotor (Faessler eq. 2)
//   body drag    -1/2 rho C_d A |v| v at the centre of mass
//   ground       Cheeseman & Bennett 1955 per rotor with Sanchez-Cuevas, Heredia & Ollero 2017's
//                neighbour and body terms (Int. J. Aerospace Eng., doi 10.1155/2017/1823056)
#pragma once

#include <Eigen/Dense>

namespace aigp {
namespace sim {

struct Aero {
    double d_x = 0.243, d_y = 0.243, d_z = 0.0;   // 1/s, mass-normalised
    double k_h = 0.009;                           // 1/m
    double body_cda_m2 = 0.025;
    double ground_kb = 2.0;                       // the body's ground-effect coefficient
};

// a rotor's drag (N, body frame) at its own velocity `v_rotor` (body frame)
Eigen::Vector3d rotor_drag(const Aero& a, double mass_kg, double omega_ratio, const Eigen::Vector3d& v_rotor);
// the body's quadratic drag (N, body frame)
Eigen::Vector3d body_drag(const Aero& a, double rho, const Eigen::Vector3d& v_body);
// T_IGE / T_OGE of a rotor of radius `r` at height `h` over the ground; `d` the distance to an
// adjacent rotor, `b` to the opposite one. 1 when out of ground effect; held below h = r / 2
double ground_effect(double r, double h, double d, double b, double kb);

}  // namespace sim
}  // namespace aigp
