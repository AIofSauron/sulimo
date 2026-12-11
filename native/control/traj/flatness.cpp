#include "control/traj/flatness.hpp"

#include <cmath>
#include <stdexcept>

namespace traj {

namespace {

using V3 = Eigen::Vector3d;
using M3 = Eigen::Matrix3d;

M3 hat(const V3& w) {
    M3 m;
    m << 0.0, -w.z(), w.y(), w.z(), 0.0, -w.x(), -w.y(), w.x(), 0.0;
    return m;
}

const M3 C = V3(1.0, -1.0, -1.0).asDiagonal();

}  // namespace

FlatRef flat_ref(const FlatState& x, const V3& Dv, double g, double drag_kq) {
    // into the paper's z-up frame
    const V3 v = C * x.v, a = C * x.a, j = C * x.j, s = C * x.s;
    const double psi = -x.psi, psi_d = -x.psi_d, psi_dd = -x.psi_dd;
    const double dx = Dv.x(), dy = Dv.y(), dz = Dv.z();
    const M3 D = Dv.asDiagonal();
    const V3 zW(0.0, 0.0, 1.0);

    // Optional isotropic quadratic fuselage drag f_q = k_q |v| v (zero when drag_kq == 0: legacy bit-for-bit)
    V3 fq = V3::Zero(), fqd = V3::Zero(), fqdd = V3::Zero();
    if (drag_kq != 0.0) {
        constexpr double eps2 = 1e-12;
        const double v2 = v.squaredNorm() + eps2;
        const double vn = std::sqrt(v2);
        const double va = v.dot(a);
        const double s_dot = va / vn;
        const double s_ddot = ((a.squaredNorm() + v.dot(j)) * v2 - va * va) / (v2 * vn);
        fq = drag_kq * vn * v;
        fqd = drag_kq * (s_dot * v + vn * a);
        fqdd = drag_kq * (s_ddot * v + 2.0 * s_dot * a + vn * j);
    }

    // attitude and thrust: eq. (7)-(14)
    const V3 xC(std::cos(psi), std::sin(psi), 0.0), yC(-std::sin(psi), std::cos(psi), 0.0);
    const V3 alpha = a + g * zW + dx * v + fq, beta = a + g * zW + dy * v + fq;
    const V3 xB = yC.cross(alpha).normalized();
    const V3 yB = beta.cross(xB).normalized();
    const V3 zB = xB.cross(yB);
    if (!xB.allFinite() || !yB.allFinite()) throw std::domain_error("flat_ref: thrust direction singular (free fall or along y_C)");
    M3 R;
    R << xB, yB, zB;
    const double c = zB.dot(a + g * zW + dz * v + fq);

    // body rates: the linear system of eq. (17), (18), (25)
    const double vx = xB.dot(v), vy = yB.dot(v), vz = zB.dot(v);
    const double ycz = yC.cross(zB).norm();
    M3 A;
    V3 b;
    A << 0.0, c - (dz - dx) * vz, -(dx - dy) * vy,
         c + (dy - dz) * vz, 0.0, (dx - dy) * vx,
         0.0, -yC.dot(zB), ycz;
    b << xB.dot(j + fqd) + dx * xB.dot(a), -yB.dot(j + fqd) - dy * yB.dot(a), psi_d * xC.dot(xB);
    const V3 w = A.partialPivLu().solve(b);

    // their rates: eq. (26)-(30)
    const M3 W = hat(w);
    const double c_dot = zB.dot(j + fqd) + w.x() * (dy - dz) * vy + w.y() * (dz - dx) * vx + dz * zB.dot(a);
    const V3 xi = R * (W * W * D + D * W * W + 2.0 * W * D * W.transpose()) * R.transpose() * v
                + 2.0 * R * (W * D + D * W.transpose()) * R.transpose() * a + R * D * R.transpose() * j;
    V3 bd;
    bd << xB.dot(s + fqdd) - 2.0 * c_dot * w.y() - c * w.x() * w.z() + xB.dot(xi),
          -yB.dot(s + fqdd) - 2.0 * c_dot * w.x() + c * w.y() * w.z() - yB.dot(xi),
          psi_dd * xC.dot(xB) + 2.0 * psi_d * w.z() * xC.dot(yB) - 2.0 * psi_d * w.y() * xC.dot(zB)
              - w.x() * w.y() * yC.dot(yB) - w.x() * w.z() * yC.dot(zB);
    const V3 w_dot = A.partialPivLu().solve(bd);

    // back to NED / FRD
    FlatRef out;
    out.R = C * R * C;
    out.c = c;
    out.c_dot = c_dot;
    out.w = C * w;
    out.w_dot = C * w_dot;
    return out;
}

FlatRef flat_ref_continuous(const FlatState& x, const V3& Dv, const M3& R_prev, double g, double drag_kq, double c_min) {
    // Work directly in NED / FRD: c b3 = F = g e3 - a - R D R^T v - k_q |v| v.
    // Transport R_prev by the minimal-angle rotation mapping b3_prev -> b3_new (parallel transport on S^2,
    // zero horizontal-yaw singularity across 90 deg and 180 deg inverted flight).
    V3 fq = V3::Zero(), fqd = V3::Zero();
    if (drag_kq != 0.0) {
        constexpr double eps2 = 1e-12;
        const double v2 = x.v.squaredNorm() + eps2;
        const double vn = std::sqrt(v2);
        fq = drag_kq * vn * x.v;
        fqd = drag_kq * ((x.v.dot(x.a) / vn) * x.v + vn * x.a);
    }
    // Iterate 3 times to converge the small body-frame linear rotor drag R D R^T v
    M3 R = R_prev;
    V3 F = V3::Zero();
    double c = 0.0;
    for (int it = 0; it < 3; ++it) {
        F = g * V3::UnitZ() - x.a - R * Dv.asDiagonal() * R.transpose() * x.v - fq;
        c = F.norm();
        const V3 b3_prev = R_prev.col(2).normalized();
        const V3 b3 = (c > 1e-6) ? V3(F / c) : b3_prev;
        const Eigen::Quaterniond q_align = Eigen::Quaterniond::FromTwoVectors(b3_prev, b3);
        R = q_align.toRotationMatrix() * R_prev;
        // Re-orthonormalize cleanly
        const V3 col2 = R.col(2).normalized();
        const V3 col0 = (R.col(0) - col2 * col2.dot(R.col(0))).normalized();
        R.col(0) = col0;
        R.col(1) = col2.cross(col0);
        R.col(2) = col2;
    }
    const V3 b1 = R.col(0), b2 = R.col(1), b3 = R.col(2);
    const double c_eff = std::max({c, c_min, 1e-6});
    // Differentiate c b3 = g e3 - a - R D R^T v - fq:
    //   c_dot b3 + c (w_y b1 - w_x b2) = -j - fqd - R D R^T a  (ignoring small D*w cross terms at high thrust)
    const V3 F_dot = -x.j - fqd - R * Dv.asDiagonal() * R.transpose() * x.a;
    const double c_dot = b3.dot(F_dot);
    // In FRD: b3_dot = R [w]x e3 = w_y b1 - w_x b2  =>  w_y = b1.dot(F_dot)/c_eff, w_x = -b2.dot(F_dot)/c_eff
    const double wx = -b2.dot(F_dot) / c_eff;
    const double wy = b1.dot(F_dot) / c_eff;
    const double wz = x.psi_d;  // body-z yaw rate directly (zero horizontal projection singularity!)

    FlatRef out;
    out.R = R;
    out.c = c_eff;
    out.c_dot = c_dot;
    out.w = V3(wx, wy, wz);
    out.w_dot = V3::Zero();
    return out;
}

}  // namespace traj
