// numpy-compatible reductions, so the port reproduces the Python reference's floating point
// bit for bit where the order of operations is numpy's, not the obvious one.
//
// Measured against numpy 1.21.5 on Ubuntu 22.04 (the boards' and this laptop's system numpy,
// netlib reference BLAS/LAPACK; flight_client/test_gate_native.py re-checks every one):
//   np.sum / np.mean of a 1-D float64 array  0.0 + pairwise_sum(a)  (8 accumulators, split > 128)
//   ndarray.mean(axis=0) of an (N, 2) array  sequential, row by row
//   np.linalg.norm(v), v @ w (1-D), A @ B     sequential sum of products from 0 (BLAS ddot/dgemm)
//   np.linalg.solve (2x2)                     LAPACK dgetrf2 + dgetrs, reproduced in solve2()
// A different BLAS (OpenBLAS, which fuses multiply-adds) moves these by an ulp or so.
#pragma once
#include <cmath>
#include <cstddef>

namespace npc {

// numpy's pairwise_sum (loops_utils.h.src), n elements, stride in elements.
inline double pairwise_sum(const double* a, std::ptrdiff_t n, std::ptrdiff_t stride = 1) {
    if (n < 8) {
        double res = 0.0;
        for (std::ptrdiff_t i = 0; i < n; i++) res += a[i * stride];
        return res;
    }
    if (n <= 128) {
        double r[8];
        for (int j = 0; j < 8; j++) r[j] = a[j * stride];
        std::ptrdiff_t i = 8;
        for (; i < n - (n % 8); i += 8)
            for (int j = 0; j < 8; j++) r[j] += a[(i + j) * stride];
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i * stride];
        return res;
    }
    std::ptrdiff_t n2 = n / 2;
    n2 -= n2 % 8;
    return pairwise_sum(a, n2, stride) + pairwise_sum(a + n2 * stride, n - n2, stride);
}

// np.sum(a) for a 1-D float64 array: the reduction starts from the identity 0.
inline double np_sum(const double* a, std::ptrdiff_t n, std::ptrdiff_t stride = 1) {
    double acc = 0.0;
    acc += pairwise_sum(a, n, stride);
    return acc;
}

inline double np_mean(const double* a, std::ptrdiff_t n, std::ptrdiff_t stride = 1) {
    return np_sum(a, n, stride) / static_cast<double>(n);
}

// BLAS ddot / numpy matmul inner product: sequential from 0 (netlib; n < 5 exactly this, and
// the 5-unrolled body for n >= 5 is also left to right).
inline double dot2(double a0, double a1, double b0, double b1) {
    double t = 0.0;
    t += a0 * b0;
    t += a1 * b1;
    return t;
}
inline double dot3(const double* a, const double* b) {
    double t = 0.0;
    t += a[0] * b[0];
    t += a[1] * b[1];
    t += a[2] * b[2];
    return t;
}
inline double norm2(double x, double y) { return std::sqrt(dot2(x, y, x, y)); }
inline double norm3(const double* v) { return std::sqrt(dot3(v, v)); }

// netlib ddot for n >= 5 (DO I = M+1, N, 5: DTEMP = DTEMP + x1y1 + ... + x5y5, left to right)
inline double ddot(const double* x, const double* y, std::ptrdiff_t n, std::ptrdiff_t incx = 1,
                   std::ptrdiff_t incy = 1) {
    double t = 0.0;
    if (incx == 1 && incy == 1) {
        std::ptrdiff_t m = n % 5;
        for (std::ptrdiff_t i = 0; i < m; i++) t = t + x[i] * y[i];
        if (n < 5) return t;
        for (std::ptrdiff_t i = m; i < n; i += 5)
            t = t + x[i] * y[i] + x[i + 1] * y[i + 1] + x[i + 2] * y[i + 2] + x[i + 3] * y[i + 3] +
                x[i + 4] * y[i + 4];
        return t;
    }
    for (std::ptrdiff_t i = 0; i < n; i++) t = t + x[i * incx] * y[i * incy];
    return t;
}

// np.linalg.solve for a 2x2 system (LAPACK dgesv: dgetrf2 with the reciprocal scaling of
// the pivot column, then dgetrs' two dtrsm). Returns false on a singular pivot (numpy raises
// LinAlgError). A is row-major.
inline bool solve2(const double A_in[4], const double b_in[2], double x[2]) {
    double a00 = A_in[0], a01 = A_in[1], a10 = A_in[2], a11 = A_in[3];
    double b0 = b_in[0], b1 = b_in[1];
    // dgetrf2, column 1: idamax (first max |.|), swap, scale by 1/pivot
    if (std::fabs(a10) > std::fabs(a00)) {
        std::swap(a00, a10);
        std::swap(a01, a11);
        std::swap(b0, b1);
    }
    if (a00 == 0.0) return false;
    const double sfmin = 2.2250738585072014e-308;   // DLAMCH('S')
    double l;
    if (std::fabs(a00) >= sfmin) l = (1.0 / a00) * a10;
    else l = a10 / a00;
    // A22 := A22 - A21 * A12 (dgemm, alpha -1: temp = -a01; c = c + temp * a)
    double u11 = a11 + (-a01) * l;
    if (u11 == 0.0) return false;
    // dgetrs: L y = b (unit lower), U x = y
    if (b0 != 0.0) b1 = b1 - b0 * l;
    if (b1 != 0.0) {
        b1 = b1 / u11;
        b0 = b0 - b1 * a01;
    }
    if (b0 != 0.0) b0 = b0 / a00;
    x[0] = b0;
    x[1] = b1;
    return true;
}

}  // namespace npc
