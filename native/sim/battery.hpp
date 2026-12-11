// A LiPo pack as a two-branch Thevenin circuit (docs/architecture/simulator.md §3.5):
//
//   V = N_s U_0(E) - R_0 I - v_1,   v_1' = (R_1 I - v_1) / tau_1
//
// U_0(E) is a cell's open-circuit voltage against the energy it has given per amp-hour of its
// capacity, E (Wh/Ah): Bauersfeld, Scaramuzza et al. 2022 (RA-L, "Range, endurance, and optimal
// speed estimates for multicopters", Table I), a0..a3. A pack starts at the E where U_0 is its
// measured resting cell voltage.
#pragma once

namespace aigp {
namespace sim {

struct Pack {
    int cells = 6;
    double capacity_ah = 5.0;
    double cell_v_rest = 4.123;          // run 0090, at rest
    double r0_ohm = 0.061, r1_ohm = 0.035, tau1_s = 12.0;
};

// a cell's open-circuit voltage at `e` Wh/Ah given
double cell_ocv(double e);
// the energy given (Wh/Ah) at which a cell rests at `v`
double energy_at_ocv(double v);

}  // namespace sim
}  // namespace aigp
