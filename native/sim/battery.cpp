// A LiPo pack: see battery.hpp.
#include "sim/battery.hpp"

namespace aigp {
namespace sim {

double cell_ocv(double e) {
    // Bauersfeld 2022, Table I
    return 4.2 - 0.1102178 * e + 0.0103368 * e * e - 4.3778e-4 * e * e * e;
}

double energy_at_ocv(double v) {
    // U_0 falls monotonically over a pack's use (0..~4 Wh/Ah): bisection
    double lo = 0.0, hi = 4.0;
    for (int k = 0; k < 60; ++k) {
        const double mid = 0.5 * (lo + hi);
        (cell_ocv(mid) > v ? lo : hi) = mid;
    }
    return 0.5 * (lo + hi);
}

}  // namespace sim
}  // namespace aigp
