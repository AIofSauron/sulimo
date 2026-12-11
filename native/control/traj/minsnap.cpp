#include "control/traj/minsnap.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace traj {

namespace {

// n! / (n-k)!: the k-th derivative's coefficient of t^n
double falling(int n, int k) {
    double f = 1.0;
    for (int i = 0; i < k; ++i) f *= n - i;
    return f;
}

// endpoint map: rows 0..r-1 the derivatives at t = 0, rows r..2r-1 at t = T (Richter eq. 7)
Eigen::MatrixXd endpoint_map(int r, double T) {
    const int n = 2 * r;
    Eigen::MatrixXd A = Eigen::MatrixXd::Zero(n, n);
    for (int k = 0; k < r; ++k) {
        A(k, k) = falling(k, k);
        for (int j = k; j < n; ++j) A(r + k, j) = falling(j, k) * std::pow(T, j - k);
    }
    return A;
}

// the cost Hessian: integral over [0, T] of the r-th derivative squared (Richter eq. 5)
Eigen::MatrixXd cost_matrix(int r, double T) {
    const int n = 2 * r;
    Eigen::MatrixXd Q = Eigen::MatrixXd::Zero(n, n);
    for (int i = r; i < n; ++i)
        for (int j = r; j < n; ++j) {
            const int e = i + j - 2 * r + 1;
            Q(i, j) = falling(i, r) * falling(j, r) * std::pow(T, e) / e;
        }
    return Q;
}

}  // namespace

double Poly1D::duration() const {
    double s = 0.0;
    for (double t : T) s += t;
    return s;
}

double Poly1D::eval(double t, int deriv) const {
    t = std::clamp(t, 0.0, duration());
    size_t i = 0;
    while (i + 1 < T.size() && t > T[i]) t -= T[i++];
    double v = 0.0;
    for (int j = deriv; j < c[i].size(); ++j) v += c[i](j) * falling(j, deriv) * std::pow(t, j - deriv);
    return v;
}

Poly1D solve(const std::vector<double>& w, const std::vector<double>& T, int r,
             const std::vector<double>& d_start, const std::vector<double>& d_end, const std::vector<bool>& fixed_w) {
    const int M = static_cast<int>(T.size());
    if (M < 1 || static_cast<int>(w.size()) != M + 1) throw std::invalid_argument("minsnap: need M+1 waypoints for M segments");
    if (!fixed_w.empty() && fixed_w.size() != w.size()) throw std::invalid_argument("minsnap: `fixed` needs one entry per waypoint");
    for (double t : T)
        if (!(t > 0.0)) throw std::invalid_argument("minsnap: segment durations must be positive");
    // the knots' derivatives 0..r-1, knot-major: D[k*r + j]
    const int nD = (M + 1) * r;
    std::vector<bool> fixed(nD, false);
    Eigen::VectorXd D = Eigen::VectorXd::Zero(nD);
    for (int k = 0; k <= M; ++k) {
        fixed[k * r] = fixed_w.empty() || fixed_w[k] || k == 0 || k == M;
        D(k * r) = w[k];
    }
    for (int j = 1; j < r; ++j) {
        fixed[j] = fixed[M * r + j] = true;
        D(j) = d_start.empty() ? 0.0 : d_start.at(j - 1);
        D(M * r + j) = d_end.empty() ? 0.0 : d_end.at(j - 1);
    }

    // J = D^T R D, R assembled from each segment's A^-T Q A^-1 (Richter eq. 10-11, without the
    // permutation: the blocks are added in place)
    Eigen::MatrixXd R = Eigen::MatrixXd::Zero(nD, nD);
    std::vector<Eigen::MatrixXd> Ainv(M);
    for (int i = 0; i < M; ++i) {
        Ainv[i] = endpoint_map(r, T[i]).inverse();
        R.block(i * r, i * r, 2 * r, 2 * r) += Ainv[i].transpose() * cost_matrix(r, T[i]) * Ainv[i];
    }

    // d_P* = -R_PP^-1 R_PF d_F (Richter eq. 13)
    std::vector<int> F, P;
    for (int k = 0; k < nD; ++k) (fixed[k] ? F : P).push_back(k);
    if (!P.empty()) {
        Eigen::MatrixXd Rpp(P.size(), P.size()), Rpf(P.size(), F.size());
        Eigen::VectorXd dF(F.size());
        for (size_t a = 0; a < P.size(); ++a) {
            for (size_t b = 0; b < P.size(); ++b) Rpp(a, b) = R(P[a], P[b]);
            for (size_t b = 0; b < F.size(); ++b) Rpf(a, b) = R(P[a], F[b]);
        }
        for (size_t b = 0; b < F.size(); ++b) dF(b) = D(F[b]);
        const Eigen::VectorXd dP = Rpp.ldlt().solve(-Rpf * dF);
        for (size_t a = 0; a < P.size(); ++a) D(P[a]) = dP(a);
    }

    Poly1D out;
    out.r = r;
    out.T = T;
    for (int i = 0; i < M; ++i) out.c.push_back(Ainv[i] * D.segment(i * r, 2 * r));
    return out;
}

double cost(const Poly1D& p) {
    double J = 0.0;
    for (size_t i = 0; i < p.T.size(); ++i) J += p.c[i].dot(cost_matrix(p.r, p.T[i]) * p.c[i]);
    return J;
}

}  // namespace traj
