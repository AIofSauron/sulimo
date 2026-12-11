// The v3_fast() square solve: see corners_pose_fast.hpp. Every array here is fixed-size (n <= 8 points).
#include "corners_pose_fast.hpp"
#include "corners_pose.hpp"

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <limits>

#include <opencv2/calib3d.hpp>

#include "../detector/npcompat.hpp"

namespace gv2 {

namespace {
std::atomic<bool> g_fast_solve{true};
}  // namespace
void set_v3_fast_solve(bool on) { g_fast_solve.store(on, std::memory_order_relaxed); }
bool v3_fast_solve() { return v3_fast() && g_fast_solve.load(std::memory_order_relaxed); }

namespace pose {
namespace fastsq {

namespace {

const double kNaN = std::numeric_limits<double>::quiet_NaN();

// np.max of a float64 array, NaN propagating (corners_pose.cpp np_max)
inline double np_max(const double* a, int n) {
    if (n <= 0) return kNaN;
    double acc = a[0];
    for (int i = 1; i < n; i++) {
        const double v = a[i];
        if (std::isnan(acc) || std::isnan(v)) acc = kNaN;
        else if (v > acc) acc = v;
    }
    return acc;
}

inline double np_sign(double x) {
    if (x > 0.0) return 1.0;
    if (x < 0.0) return -1.0;
    if (x == 0.0) return 0.0;
    return kNaN;
}

// cv::undistortPoints(uv, out, K, dist) with its default criteria (5 iterations): distorted pixels -> normalised
void undistort(const CamModel& m, const cv::Point2d& p, double& x, double& y) {
    const double* k = m.k;
    const double ifx = 1.0 / m.fx, ify = 1.0 / m.fy;
    x = (p.x - m.cx) * ifx;
    y = (p.y - m.cy) * ify;
    const double x0 = x, y0 = y;
    for (int j = 0; j < 5; j++) {
        const double r2 = x * x + y * y;
        const double icdist = (1 + ((k[7] * r2 + k[6]) * r2 + k[5]) * r2) / (1 + ((k[4] * r2 + k[1]) * r2 + k[0]) * r2);
        if (icdist < 0) {
            x = x0;
            y = y0;
            break;
        }
        const double deltaX = 2 * k[2] * x * y + k[3] * (r2 + 2 * x * x);
        const double deltaY = k[2] * (r2 + 2 * y * y) + 2 * k[3] * x * y;
        x = (x0 - deltaX) * icdist;
        y = (y0 - deltaY) * icdist;
    }
}

// One point through cvProjectPoints2's model. With `J` (2x3, row-major) also d(u, v)/d(camera-frame point).
inline void project_pc(const CamModel& m, const double P[3], double uv[2], double* J) {
    const double* k = m.k;
    const double z = P[2] != 0.0 ? 1.0 / P[2] : 1.0;   // cvProjectPoints2: `z = z ? 1./z : 1`
    const double x = P[0] * z, y = P[1] * z;
    const double r2 = x * x + y * y, r4 = r2 * r2, r6 = r4 * r2;
    const double a1 = 2 * x * y, a2 = r2 + 2 * x * x, a3 = r2 + 2 * y * y;
    const double cdist = 1 + k[0] * r2 + k[1] * r4 + k[4] * r6;
    const double icdist2 = 1.0 / (1 + k[5] * r2 + k[6] * r4 + k[7] * r6);
    const double D = cdist * icdist2;
    const double xd = x * cdist * icdist2 + k[2] * a1 + k[3] * a2;   // cvProjectPoints2's order
    const double yd = y * cdist * icdist2 + k[2] * a3 + k[3] * a1;
    uv[0] = xd * m.fx + m.cx;
    uv[1] = yd * m.fy + m.cy;
    if (J == nullptr) return;
    // dD/dr2
    const double dc = k[0] + 2 * k[1] * r2 + 3 * k[4] * r4;
    const double di = -icdist2 * icdist2 * (k[5] + 2 * k[6] * r2 + 3 * k[7] * r4);
    const double dD = dc * icdist2 + cdist * di;
    const double dxx = D + 2 * x * x * dD + 2 * k[2] * y + 6 * k[3] * x;
    const double dxy = 2 * x * y * dD + 2 * k[2] * x + 2 * k[3] * y;
    const double dyx = 2 * x * y * dD + 2 * k[2] * x + 2 * k[3] * y;
    const double dyy = D + 2 * y * y * dD + 6 * k[2] * y + 2 * k[3] * x;
    // d(x, y)/dP = [[z, 0, -x z], [0, z, -y z]]
    const double fx = m.fx, fy = m.fy;
    J[0] = fx * dxx * z;
    J[1] = fx * dxy * z;
    J[2] = fx * (-(dxx * x + dxy * y) * z);
    J[3] = fy * dyx * z;
    J[4] = fy * dyy * z;
    J[5] = fy * (-(dyx * x + dyy * y) * z);
}

inline void rot_apply(const double R[9], const double X[3], double out[3]) {
    out[0] = R[0] * X[0] + R[1] * X[1] + R[2] * X[2];
    out[1] = R[3] * X[0] + R[4] * X[1] + R[5] * X[2];
    out[2] = R[6] * X[0] + R[7] * X[1] + R[8] * X[2];
}

// sum of squared pixel residuals under (r, t); NaN propagates
double sumsq(const CamModel& m, const double (*obj)[3], const double (*uv)[2], int n, const double r[3], const double t[3]) {
    double R[9];
    rodrigues(r, R);
    double s = 0.0;
    for (int i = 0; i < n; i++) {
        double P[3], q[2];
        rot_apply(R, obj[i], P);
        P[0] += t[0];
        P[1] += t[1];
        P[2] += t[2];
        project_pc(m, P, q, nullptr);
        const double ex = q[0] - uv[i][0], ey = q[1] - uv[i][1];
        s += ex * ex + ey * ey;
    }
    return s;
}

// J^T J (6x6, full) and J^T e at (r, t); returns the sum of squares
double normal_eq(const CamModel& m, const double (*obj)[3], const double (*uv)[2], int n, const double r[3],
                 const double t[3], double A[36], double g[6]) {
    double R[9];
    rodrigues(r, R);
    // the left Jacobian of SO(3) at r: d(R(r) X)/dr = -[R X]x Jl(r)
    double Jl[9];
    const double th2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
    const double th = std::sqrt(th2);
    double a, b;
    if (th < 1e-5) {
        a = 0.5 - th2 / 24.0;
        b = 1.0 / 6.0 - th2 / 120.0;
    } else {
        a = (1.0 - std::cos(th)) / th2;
        b = (th - std::sin(th)) / (th2 * th);
    }
    {
        const double K[9] = {0, -r[2], r[1], r[2], 0, -r[0], -r[1], r[0], 0};
        double K2[9];
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                K2[i * 3 + j] = K[i * 3 + 0] * K[0 * 3 + j] + K[i * 3 + 1] * K[1 * 3 + j] + K[i * 3 + 2] * K[2 * 3 + j];
        for (int i = 0; i < 9; i++) Jl[i] = (i % 4 == 0 ? 1.0 : 0.0) + a * K[i] + b * K2[i];
    }
    for (int i = 0; i < 36; i++) A[i] = 0.0;
    for (int i = 0; i < 6; i++) g[i] = 0.0;
    double s = 0.0;
    for (int p = 0; p < n; p++) {
        double X[3], q[2], Jp[6];
        rot_apply(R, obj[p], X);
        // -[X]x
        const double Sx[9] = {0, X[2], -X[1], -X[2], 0, X[0], X[1], -X[0], 0};
        double M[9];
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                M[i * 3 + j] = Sx[i * 3 + 0] * Jl[0 * 3 + j] + Sx[i * 3 + 1] * Jl[1 * 3 + j] + Sx[i * 3 + 2] * Jl[2 * 3 + j];
        const double P[3] = {X[0] + t[0], X[1] + t[1], X[2] + t[2]};
        project_pc(m, P, q, Jp);
        const double e[2] = {q[0] - uv[p][0], q[1] - uv[p][1]};
        s += e[0] * e[0] + e[1] * e[1];
        for (int row = 0; row < 2; row++) {
            const double* jp = Jp + 3 * row;
            double Jr[6];
            for (int j = 0; j < 3; j++) Jr[j] = jp[0] * M[0 * 3 + j] + jp[1] * M[1 * 3 + j] + jp[2] * M[2 * 3 + j];
            Jr[3] = jp[0];
            Jr[4] = jp[1];
            Jr[5] = jp[2];
            for (int i = 0; i < 6; i++) {
                g[i] += Jr[i] * e[row];
                for (int j = i; j < 6; j++) A[i * 6 + j] += Jr[i] * Jr[j];
            }
        }
    }
    for (int i = 0; i < 6; i++)
        for (int j = 0; j < i; j++) A[i * 6 + j] = A[j * 6 + i];
    return s;
}

// A x = b for a symmetric positive definite 6x6 (Cholesky); false when it is not
bool solve6(const double A[36], const double b[6], double x[6]) {
    double L[36] = {0};
    for (int i = 0; i < 6; i++) {
        for (int j = 0; j <= i; j++) {
            double s = A[i * 6 + j];
            for (int k = 0; k < j; k++) s -= L[i * 6 + k] * L[j * 6 + k];
            if (i == j) {
                if (!(s > 0.0)) return false;
                L[i * 6 + i] = std::sqrt(s);
            } else {
                L[i * 6 + j] = s / L[j * 6 + j];
            }
        }
    }
    double y[6];
    for (int i = 0; i < 6; i++) {
        double s = b[i];
        for (int k = 0; k < i; k++) s -= L[i * 6 + k] * y[k];
        y[i] = s / L[i * 6 + i];
    }
    for (int i = 5; i >= 0; i--) {
        double s = y[i];
        for (int k = i + 1; k < 6; k++) s -= L[k * 6 + i] * x[k];
        x[i] = s / L[i * 6 + i];
    }
    return true;
}

// CvLevMarq::step: param = prev - (JtJ with its diagonal x (1 + lambda))^-1 JtErr
bool lm_step(const double A[36], const double g[6], int lambda_lg10, const double prev[6], double x[6]) {
    const double lambda = std::exp(lambda_lg10 * std::log(10.0));
    double N[36];
    for (int i = 0; i < 36; i++) N[i] = A[i];
    for (int i = 0; i < 6; i++) N[i * 6 + i] *= 1.0 + lambda;
    double d[6];
    if (!solve6(N, g, d)) return false;
    for (int i = 0; i < 6; i++) x[i] = prev[i] - d[i];
    return true;
}

// IPPE's rotateVec2ZAxis, transposed: the rotation taking +Z to the unit vector along (p, q, 1)
void rot_z_to(double p, double q, double Rv[9]) {
    double ax = p, ay = q, az = 1.0;
    const double nrm = std::sqrt(ax * ax + ay * ay + az * az);
    ax /= nrm;
    ay /= nrm;
    az /= nrm;
    const double c = az;
    double Ra[9];
    if (std::fabs(1.0 + c) < FLT_EPSILON) {
        const double z[9] = {1, 0, 0, 0, 1, 0, 0, 0, -1};
        for (int i = 0; i < 9; i++) Ra[i] = z[i];
    } else {
        const double d = 1.0 / (1.0 + c);
        const double ax2 = ax * ax, ay2 = ay * ay, axay = ax * ay;
        Ra[0] = -ax2 * d + 1.0;
        Ra[1] = -axay * d;
        Ra[2] = -ax;
        Ra[3] = -axay * d;
        Ra[4] = -ay2 * d + 1.0;
        Ra[5] = -ay;
        Ra[6] = ax;
        Ra[7] = ay;
        Ra[8] = 1.0 - (ax2 + ay2) * d;
    }
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) Rv[i * 3 + j] = Ra[j * 3 + i];
}

// IPPE's computeTranslation: the least-squares t for rotation R on the normalised points
bool ippe_translation(const double (*obj)[3], const double (*m)[2], int n, const double R[9], double t[3]) {
    double A02 = 0, A12 = 0, A22 = 0, b0 = 0, b1 = 0, b2 = 0;
    for (int i = 0; i < n; i++) {
        const double x = obj[i][0], y = obj[i][1];
        const double rx = R[0] * x + R[1] * y, ry = R[3] * x + R[4] * y, rz = R[6] * x + R[7] * y;
        const double a2 = -m[i][0], c2 = -m[i][1];
        A02 += a2;
        A12 += c2;
        A22 += a2 * a2 + c2 * c2;
        const double bx = -a2 * rz - rx, by = -c2 * rz - ry;
        b0 += bx;
        b1 += by;
        b2 += a2 * bx + c2 * by;
    }
    const double A00 = n, A11 = n;
    // the inverse of [[A00, 0, A02], [0, A11, A12], [A02, A12, A22]]
    const double det = A00 * (A11 * A22 - A12 * A12) - A02 * (A11 * A02);
    if (!(std::fabs(det) > 0.0) || !std::isfinite(det)) return false;
    const double id = 1.0 / det;
    const double i00 = (A11 * A22 - A12 * A12) * id, i01 = (A02 * A12) * id, i02 = (-A11 * A02) * id;
    const double i11 = (A00 * A22 - A02 * A02) * id, i12 = (-A00 * A12) * id, i22 = (A00 * A11) * id;
    t[0] = i00 * b0 + i01 * b1 + i02 * b2;
    t[1] = i01 * b0 + i11 * b1 + i12 * b2;
    t[2] = i02 * b0 + i12 * b1 + i22 * b2;
    return true;
}

// sum of squared normalised-image residuals (IPPE's evalReprojError, up to a monotone map)
double ippe_err(const double (*obj)[3], const double (*m)[2], int n, const double R[9], const double t[3]) {
    double s = 0.0;
    for (int i = 0; i < n; i++) {
        double P[3];
        rot_apply(R, obj[i], P);
        const double z = P[2] + t[2];
        const double ex = (P[0] + t[0]) / z - m[i][0], ey = (P[1] + t[1]) / z - m[i][1];
        s += ex * ex + ey * ey;
    }
    return s;
}

// The homography of the canonical square (TL, TR, BR, BL at (-h, h), (h, h), (h, -h), (-h, -h)) onto the normalised
// points `m`, H[8] = 1 (IPPE's homographyFromSquarePoints; the exact 4-point homography is unique): unit square (s, t) ->
// quad (Heckbert), composed with (x, y) -> (s, t) = (x / 2h + 1/2, -y / 2h + 1/2). False when it does not exist.
bool square_homography(const double (*m)[2], double h, double H[9]) {
    const double x0 = m[0][0], y0 = m[0][1], x1 = m[1][0], y1 = m[1][1], x2 = m[2][0], y2 = m[2][1], x3 = m[3][0],
                 y3 = m[3][1];
    const double sx = x0 - x1 + x2 - x3, sy = y0 - y1 + y2 - y3;
    const double dx1 = x1 - x2, dx2 = x3 - x2, dy1 = y1 - y2, dy2 = y3 - y2;
    const double den = dx1 * dy2 - dx2 * dy1;
    if (!(std::fabs(den) > 0.0)) return false;
    const double g = (sx * dy2 - dx2 * sy) / den, hh = (dx1 * sy - sx * dy1) / den;
    const double Ms[9] = {x1 - x0 + g * x1, x3 - x0 + hh * x3, x0, y1 - y0 + g * y1, y3 - y0 + hh * y3, y0, g, hh, 1.0};
    const double i2h = 1.0 / (2.0 * h);
    const double S[9] = {i2h, 0, 0.5, 0, -i2h, 0.5, 0, 0, 1};
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) H[i * 3 + j] = Ms[i * 3 + 0] * S[0 * 3 + j] + Ms[i * 3 + 1] * S[1 * 3 + j] + Ms[i * 3 + 2] * S[2 * 3 + j];
    if (!(std::fabs(H[8]) > 0.0)) return false;
    for (int i = 0; i < 9; i++) H[i] /= H[8];
    return std::isfinite(H[0] + H[1] + H[2] + H[3] + H[4] + H[5] + H[6] + H[7]);
}

// IPPE::PoseSolver::solveSquare on normalised points `m` of the canonical square of half-side h. Returns the twins
// ordered as solvePnPGeneric returns them (lower residual first); 0 when IPPE refuses (OpenCV throws there).
int ippe_square(const double (*m)[2], double h, const double (*obj)[3], double R1[9], double t1[3], double R2[9],
                double t2[3]) {
    double H[9];
    if (!square_homography(m, h, H)) return 0;
    // solveCanonicalForm: the Jacobian of H at the origin and the origin's image (p, q)
    const double j00 = H[0] - H[6] * H[2], j01 = H[1] - H[7] * H[2];
    const double j10 = H[3] - H[6] * H[5], j11 = H[4] - H[7] * H[5];
    const double p = H[2], q = H[5];
    // computeRotations
    double Rv[9];
    rot_z_to(p, q, Rv);
    const double b00 = Rv[0] - p * Rv[6], b01 = Rv[1] - p * Rv[7];
    const double b10 = Rv[3] - q * Rv[6], b11 = Rv[4] - q * Rv[7];
    const double dtinv = 1.0 / (b00 * b11 - b01 * b10);
    const double bi00 = dtinv * b11, bi01 = -dtinv * b01, bi10 = -dtinv * b10, bi11 = dtinv * b00;
    const double a00 = bi00 * j00 + bi01 * j10, a01 = bi00 * j01 + bi01 * j11;
    const double a10 = bi10 * j00 + bi11 * j10, a11 = bi10 * j01 + bi11 * j11;
    const double ata00 = a00 * a00 + a01 * a01, ata01 = a00 * a10 + a01 * a11, ata11 = a10 * a10 + a11 * a11;
    const double gamma2 =
        0.5 * (ata00 + ata11 + std::sqrt((ata00 - ata11) * (ata00 - ata11) + 4.0 * ata01 * ata01));
    if (!(gamma2 >= 0.0)) return 0;
    const double gamma = std::sqrt(gamma2);
    if (!(std::fabs(gamma) >= FLT_EPSILON)) return 0;
    const double rt00 = a00 / gamma, rt01 = a01 / gamma, rt10 = a10 / gamma, rt11 = a11 / gamma;
    const double b0 = std::sqrt(-rt00 * rt00 - rt10 * rt10 + 1);
    double b1 = std::sqrt(-rt01 * rt01 - rt11 * rt11 + 1);
    const double sp = (-rt00 * rt01 - rt10 * rt11);
    if (sp < 0) b1 = -b1;
    // Rtilde's columns (rt00, rt10, +-b0), (rt01, rt11, +-b1), and their cross product; R = Rv Rtilde
    const double sgn[2] = {1.0, -1.0};
    double* Rs[2] = {R1, R2};
    for (int s = 0; s < 2; s++) {
        const double c0[3] = {rt00, rt10, sgn[s] * b0}, c1[3] = {rt01, rt11, sgn[s] * b1};
        const double c2[3] = {c0[1] * c1[2] - c0[2] * c1[1], c0[2] * c1[0] - c0[0] * c1[2], c0[0] * c1[1] - c0[1] * c1[0]};
        double* R = Rs[s];
        for (int i = 0; i < 3; i++) {
            R[i * 3 + 0] = Rv[i * 3 + 0] * c0[0] + Rv[i * 3 + 1] * c0[1] + Rv[i * 3 + 2] * c0[2];
            R[i * 3 + 1] = Rv[i * 3 + 0] * c1[0] + Rv[i * 3 + 1] * c1[1] + Rv[i * 3 + 2] * c1[2];
            R[i * 3 + 2] = Rv[i * 3 + 0] * c2[0] + Rv[i * 3 + 1] * c2[1] + Rv[i * 3 + 2] * c2[2];
        }
    }
    if (!ippe_translation(obj, m, 4, R1, t1) || !ippe_translation(obj, m, 4, R2, t2)) return 0;
    // sortPosesByReprojError: the lower residual first
    const double e1 = ippe_err(obj, m, 4, R1, t1), e2 = ippe_err(obj, m, 4, R2, t2);
    if (!(e1 <= e2)) {
        for (int i = 0; i < 9; i++) std::swap(R1[i], R2[i]);
        for (int i = 0; i < 3; i++) std::swap(t1[i], t2[i]);
    }
    return 2;
}

// cvFindExtrinsicCameraParams2's planar initialisation from the object-plane -> normalised-image homography (H[8] = 1):
// h1, h2 normalised, t = 2 h3 / (|h1| + |h2|), R the rotation nearest [h1 h2 h1 x h2] (cvRodrigues2 takes it by SVD; the
// polar iteration R <- (R + R^-T) / 2 converges to the same orthogonal factor)
bool homography_pose(const double H[9], double R[9], double t[3]) {
    const double n1 = std::max(std::sqrt(H[0] * H[0] + H[3] * H[3] + H[6] * H[6]), DBL_EPSILON);
    const double n2 = std::max(std::sqrt(H[1] * H[1] + H[4] * H[4] + H[7] * H[7]), DBL_EPSILON);
    const double h1[3] = {H[0] / n1, H[3] / n1, H[6] / n1};
    const double h2[3] = {H[1] / n2, H[4] / n2, H[7] / n2};
    const double s = 2.0 / std::max(n1 + n2, DBL_EPSILON);
    t[0] = H[2] * s;
    t[1] = H[5] * s;
    t[2] = H[8] * s;
    const double h3[3] = {h1[1] * h2[2] - h1[2] * h2[1], h1[2] * h2[0] - h1[0] * h2[2], h1[0] * h2[1] - h1[1] * h2[0]};
    double M[9] = {h1[0], h2[0], h3[0], h1[1], h2[1], h3[1], h1[2], h2[2], h3[2]};
    for (int it = 0; it < 30; it++) {
        // M^-T = cof(M) / det(M)
        const double C[9] = {M[4] * M[8] - M[5] * M[7], M[5] * M[6] - M[3] * M[8], M[3] * M[7] - M[4] * M[6],
                             M[2] * M[7] - M[1] * M[8], M[0] * M[8] - M[2] * M[6], M[1] * M[6] - M[0] * M[7],
                             M[1] * M[5] - M[2] * M[4], M[2] * M[3] - M[0] * M[5], M[0] * M[4] - M[1] * M[3]};
        const double det = M[0] * C[0] + M[1] * C[1] + M[2] * C[2];
        if (!(std::fabs(det) > 1e-300) || !std::isfinite(det)) return false;
        double d = 0.0;
        for (int i = 0; i < 9; i++) {
            const double v = 0.5 * (M[i] + C[i] / det);
            d += (v - M[i]) * (v - M[i]);
            M[i] = v;
        }
        if (d < 1e-30) break;
    }
    for (int i = 0; i < 9; i++) R[i] = M[i];
    return std::isfinite(t[0] + t[1] + t[2]);
}

}  // namespace

void undistort_point(const CamModel& m, double u, double v, double& x, double& y) {
    undistort(m, cv::Point2d(u, v), x, y);
}

// ==========================================================================================
bool cam_model(const Cam& cam, CamModel& m) {
    m.fx = cam.K(0, 0);
    m.fy = cam.K(1, 1);
    m.cx = cam.K(0, 2);
    m.cy = cam.K(1, 2);
    for (int i = 0; i < 8; i++) m.k[i] = 0.0;
    if (cam.dist.empty()) return true;
    const int n = static_cast<int>(cam.dist.total() * static_cast<size_t>(cam.dist.channels()));
    if (!(n == 4 || n == 5 || n == 8)) return false;
    if (cam.dist.depth() == CV_64F && cam.dist.isContinuous()) {
        const double* d = cam.dist.ptr<double>();
        for (int i = 0; i < n; i++) m.k[i] = d[i];
    } else {
        cv::Mat d;
        cam.dist.convertTo(d, CV_64F);
        d = d.reshape(1, 1);
        for (int i = 0; i < n; i++) m.k[i] = d.at<double>(0, i);
    }
    return true;
}

void rodrigues(const double r[3], double R[9]) {
    const double th = std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
    if (th < DBL_EPSILON) {
        for (int i = 0; i < 9; i++) R[i] = (i % 4 == 0) ? 1.0 : 0.0;
        return;
    }
    const double c = std::cos(th), s = std::sin(th), c1 = 1.0 - c, it = 1.0 / th;
    const double x = r[0] * it, y = r[1] * it, z = r[2] * it;
    R[0] = c + c1 * x * x;
    R[1] = c1 * x * y - s * z;
    R[2] = c1 * x * z + s * y;
    R[3] = c1 * x * y + s * z;
    R[4] = c + c1 * y * y;
    R[5] = c1 * y * z - s * x;
    R[6] = c1 * x * z - s * y;
    R[7] = c1 * y * z + s * x;
    R[8] = c + c1 * z * z;
}

void rodrigues_inv(const double R[9], double r[3]) {
    double rx = R[7] - R[5], ry = R[2] - R[6], rz = R[3] - R[1];
    const double s = std::sqrt((rx * rx + ry * ry + rz * rz) * 0.25);
    double c = (R[0] + R[4] + R[8] - 1) * 0.5;
    c = c > 1. ? 1. : c < -1. ? -1. : c;
    double theta = std::acos(c);
    if (s < 1e-5) {
        if (c > 0) {
            rx = ry = rz = 0;
        } else {
            double t = (R[0] + 1) * 0.5;
            rx = std::sqrt(std::max(t, 0.));
            t = (R[4] + 1) * 0.5;
            ry = std::sqrt(std::max(t, 0.)) * (R[1] < 0 ? -1. : 1.);
            t = (R[8] + 1) * 0.5;
            rz = std::sqrt(std::max(t, 0.)) * (R[2] < 0 ? -1. : 1.);
            if (std::fabs(rx) < std::fabs(ry) && std::fabs(rx) < std::fabs(rz) && (R[5] > 0) != (ry * rz > 0)) rz = -rz;
            theta /= std::sqrt(rx * rx + ry * ry + rz * rz);
            rx *= theta;
            ry *= theta;
            rz *= theta;
        }
    } else {
        const double vth = (1 / (2 * s)) * theta;
        rx *= vth;
        ry *= vth;
        rz *= vth;
    }
    r[0] = rx;
    r[1] = ry;
    r[2] = rz;
}

void project(const CamModel& m, const double (*obj)[3], int n, const double r[3], const double t[3], double (*out)[2]) {
    double R[9];
    rodrigues(r, R);
    for (int i = 0; i < n; i++) {
        double P[3];
        rot_apply(R, obj[i], P);
        P[0] += t[0];
        P[1] += t[1];
        P[2] += t[2];
        project_pc(m, P, out[i], nullptr);
    }
}

bool lm_refine(const CamModel& m, const double (*obj)[3], const double (*uv)[2], int n, double r[3], double t[3]) {
    double x[6] = {r[0], r[1], r[2], t[0], t[1], t[2]}, prev[6], A[36], g[6];
    int lambda_lg10 = -3, iters = 0;
    double prev_err = normal_eq(m, obj, uv, n, x, x + 3, A, g);
    for (int i = 0; i < 6; i++) prev[i] = x[i];
    if (!lm_step(A, g, lambda_lg10, prev, x)) return false;
    for (;;) {
        const double err = sumsq(m, obj, uv, n, x, x + 3);
        if (err > prev_err) {
            if (++lambda_lg10 <= 16) {
                if (!lm_step(A, g, lambda_lg10, prev, x)) {
                    for (int i = 0; i < 6; i++) x[i] = prev[i];
                    break;
                }
                continue;
            }
        }
        lambda_lg10 = std::max(lambda_lg10 - 1, -16);
        double dn = 0.0, pn = 0.0;
        for (int i = 0; i < 6; i++) {
            dn += (x[i] - prev[i]) * (x[i] - prev[i]);
            pn += prev[i] * prev[i];
        }
        if (++iters >= 20 || std::sqrt(dn) / (std::sqrt(pn) + DBL_EPSILON) < FLT_EPSILON) break;
        prev_err = err;
        normal_eq(m, obj, uv, n, x, x + 3, A, g);
        for (int i = 0; i < 6; i++) prev[i] = x[i];
        if (!lm_step(A, g, lambda_lg10, prev, x)) break;   // x == prev: the pose stays where it converged
    }
    for (int i = 0; i < 3; i++) {
        r[i] = x[i];
        t[i] = x[i + 3];
    }
    return true;
}

namespace {
double max_resid(const CamModel& m, const double (*obj)[3], const double (*uv)[2], int n, const double r[3],
                 const double t[3]) {
    double pr[8][2], res[8];
    project(m, obj, n, r, t, pr);
    for (int i = 0; i < n; i++) res[i] = npc::norm2(pr[i][0] - uv[i][0], pr[i][1] - uv[i][1]);
    return np_max(res, n);
}
}  // namespace

int polish(const CamModel& m, const double (*obj)[3], const double (*uv)[2], int n, double r[3], double t[3],
           int max_passes) {
    double err = max_resid(m, obj, uv, n, r, t);
    int passes = 0;
    for (int pass = 0; pass < max_passes; pass++) {
        const double before = err;
        double rk[3] = {r[0], r[1], r[2]}, tk[3] = {t[0], t[1], t[2]};
        passes++;
        if (!lm_refine(m, obj, uv, n, rk, tk)) break;
        const double after = max_resid(m, obj, uv, n, rk, tk);
        if (!(std::isfinite(after) && after < before)) break;
        for (int i = 0; i < 3; i++) {
            r[i] = rk[i];
            t[i] = tk[i];
        }
        err = after;
        if (!(after < before * 0.9)) break;
    }
    return passes;
}

SubsetSolution make_solution(const CamModel& m, const double (*obj)[3], const double (*uv)[2], int n, const double r[3],
                             const double t[3]) {
    SubsetSolution s;
    s.rvec = cv::Vec3d(r[0], r[1], r[2]);
    s.tvec = cv::Vec3d(t[0], t[1], t[2]);
    double R[9];
    rodrigues(r, R);
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) s.R(i, j) = R[i * 3 + j];
    const cv::Vec3d normal(R[2], R[5], R[8]);
    s.normal_cam = normal;
    double pr[8][2], res[8], sq[8];
    project(m, obj, n, r, t, pr);
    for (int i = 0; i < n; i++) res[i] = npc::norm2(pr[i][0] - uv[i][0], pr[i][1] - uv[i][1]);
    s.residuals_px.fill(kNaN);
    s.range_m = npc::norm3(t);
    s.reproj_max_px = np_max(res, n);
    for (int i = 0; i < n; i++) sq[i] = res[i] * res[i];
    s.rms_px = std::sqrt(npc::np_mean(sq, n));
    s.n_pts = n;
    s.used_mask = std::array<bool, 8>{};
    s.facing = np_sign(-npc::dot3(normal.val, t));
    return s;
}

bool solve_square(const cv::Point2d uv4[4], double size_m, const Cam& cam, double fallback_px,
                  std::vector<SubsetSolution>& sols) {
    CamModel m;
    if (!cam_model(cam, m)) return false;
    sols.clear();
    for (int i = 0; i < 4; i++)
        if (!(std::isfinite(uv4[i].x) && std::isfinite(uv4[i].y))) return true;
    const double h = size_m / 2.0;
    const double obj[4][3] = {{-h, +h, 0.0}, {+h, +h, 0.0}, {+h, -h, 0.0}, {-h, -h, 0.0}};
    const double uv[4][2] = {{uv4[0].x, uv4[0].y}, {uv4[1].x, uv4[1].y}, {uv4[2].x, uv4[2].y}, {uv4[3].x, uv4[3].y}};
    sols.reserve(3);
    double mn[4][2];   // the normalised (undistorted) corners, shared by IPPE and the rescue's initialisation
    {
        double R[2][9], t[2][3], rv[2][3];
        int ok;
        {
            ProfTimer _pt(PV_SQ_IPPE);
            pc_add(PC_IPPE, 1);
            for (int i = 0; i < 4; i++) undistort(m, uv4[i], mn[i][0], mn[i][1]);
            ok = ippe_square(mn, h, obj, R[0], t[0], R[1], t[1]);
            for (int k = 0; k < ok; k++) rodrigues_inv(R[k], rv[k]);
        }
        for (int k = 0; k < ok; k++) {
            int np;
            {
                ProfTimer _pp(PV_SQ_POLISH);
                np = polish(m, obj, uv, 4, rv[k], t[k], 4);
            }
            pc_add(PC_SOLVEPNP, np);
            pc_add(PC_SQ_POLISHPASS, np);
            ProfTimer _pm(PV_SQ_MKSOL);
            const SubsetSolution s = make_solution(m, obj, uv, 4, rv[k], t[k]);
            if (std::isfinite(s.reproj_max_px)) sols.push_back(s);
        }
    }
    std::stable_sort(sols.begin(), sols.end(), [](const SubsetSolution& a, const SubsetSolution& b) {
        return a.reproj_max_px < b.reproj_max_px;
    });
    if (sols.empty() || sols[0].reproj_max_px > fallback_px) {
        // The rescue: cv::solvePnP(SOLVEPNP_ITERATIVE) from scratch is cvFindExtrinsicCameraParams2's planar
        // initialisation (the object plane's homography onto the normalised corners, decomposed) and its LM, then the
        // polish. The homography is the exact 4-point one IPPE used. Where it does not exist OpenCV's own call seeds it.
        ProfTimer _pf(PV_SQ_FALLBACK);
        pc_add(PC_SQ_FALLBACK, 1);
        double H[9], R0[9], rv[3], tv[3];
        bool ok2 = false;
        pc_add(PC_SOLVEPNP, 1);
        if (square_homography(mn, h, H) && homography_pose(H, R0, tv)) {
            rodrigues_inv(R0, rv);
            ok2 = lm_refine(m, obj, uv, 4, rv, tv);
        } else {
            const std::vector<cv::Point3d> objv = obj_square(size_m);
            const Pts2d uvv(uv4, uv4 + 4);
            cv::Mat rvm, tvm;
            try {
                ok2 = cv::solvePnP(objv, uvv, cam.K, cam.dist, rvm, tvm, false, cv::SOLVEPNP_ITERATIVE);
            } catch (const cv::Exception&) {
                ok2 = false;
            }
            if (ok2 && rvm.total() >= 3 && tvm.total() >= 3) {
                cv::Mat rd, td;
                rvm.convertTo(rd, CV_64F);
                tvm.convertTo(td, CV_64F);
                for (int i = 0; i < 3; i++) {
                    rv[i] = rd.at<double>(i);
                    tv[i] = td.at<double>(i);
                }
            } else {
                ok2 = false;
            }
        }
        if (ok2) {
            const int np = polish(m, obj, uv, 4, rv, tv, 4);
            pc_add(PC_SOLVEPNP, np);
            pc_add(PC_SQ_POLISHPASS, np);
            const SubsetSolution s = make_solution(m, obj, uv, 4, rv, tv);
            if (std::isfinite(s.reproj_max_px) && (sols.empty() || s.reproj_max_px < sols[0].reproj_max_px)) {
                sols.push_back(s);
                std::stable_sort(sols.begin(), sols.end(), [](const SubsetSolution& a, const SubsetSolution& b) {
                    return a.reproj_max_px < b.reproj_max_px;
                });
            }
        }
    }
    return true;
}

}  // namespace fastsq
}  // namespace pose
}  // namespace gv2
