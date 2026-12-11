// minsnap.hpp -- piecewise-polynomial minimum-derivative trajectories through waypoints.
//
// Richter, Bry & Roy, "Polynomial Trajectory Planning for Aggressive Quadrotor Flight in Dense
// Indoor Environments" (ISRR 2013 / STAR 114, 2016), sec. 3.1-3.3: the unconstrained form. The
// decision variables are the derivatives at the knots, not the polynomial coefficients; the
// constrained (coefficient) form fails at 4+ segments of 9th order (their Table 3) and the course
// has ~50. Cost: the integral of the squared r-th derivative (r = 4 snap for position, r = 2 for
// yaw; Mellinger & Kumar 2011 sec. V). Each segment is a polynomial of degree 2r-1 in its local
// time, which is what the unconstrained optimum is anyway: optimal and C^(2r-2) at the knots.
#pragma once

#include <vector>

#include <Eigen/Dense>

namespace traj {

// One axis: segment durations, and per segment 2r coefficients of t^0..t^(2r-1), t local.
struct Poly1D {
    int r = 4;
    std::vector<double> T;
    std::vector<Eigen::VectorXd> c;
    double duration() const;
    double eval(double t, int deriv) const;      // t clamped to [0, duration()]
};

// The waypoint values w (one per knot, M+1 for M = T.size() segments) are fixed where `fixed` says so
// (empty = all; the first and last always are); derivatives 1..r-1 at the first and last knot are
// d_start / d_end (empty = all zero, i.e. at rest); everything else is free and chosen optimally.
Poly1D solve(const std::vector<double>& w, const std::vector<double>& T, int r,
             const std::vector<double>& d_start = {}, const std::vector<double>& d_end = {},
             const std::vector<bool>& fixed = {});

double cost(const Poly1D& p);                    // the integral of the r-th derivative squared

}  // namespace traj
