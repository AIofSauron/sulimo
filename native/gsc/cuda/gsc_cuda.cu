// gsc_cuda.cu -- the GSC core's CUDA kernels (gsc_cu.hpp): MSAC supports, LM refines, E2f print registrations.
// Built by native/build.sh gsc when nvcc is present (-arch from --cuda-archs, default "87 89": the Orin NX and this laptop).
//
// Numerics. Device code never fuses where a result must be bit-exact: the print registrations use __fadd_rn / __fmul_rn (so the float32
// sums are numpy's pairwise sums exactly as gsc_print.cpp computes them) whatever -fmad says. The supports and refines are FP32 with
// a-priori error bounds (supports) or margin-certified decisions (refines), so contraction there only tightens the arithmetic.
// FP64 is used for: the refine's pose state and its 6 x 6 solve (thread 0 only), the polish mode's residual numerators (X - m Z, the
// one cancellation FP32 cannot resolve), and the print pixels whose FP32 texel index is within its error bound of a cell edge.
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "gsc_cu.hpp"

namespace gsc {
namespace cu {

namespace {

constexpr int NT = 256;                      // threads per block (supports, refines, print registrations)
constexpr float U32 = 5.9604645e-8f;         // 2^-24
constexpr double HO_D = 2.69875 / 2, HI_D = 1.4986 / 2;
constexpr double CHI2_D = 9.2103;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("gsc cuda: ") + what + ": " + cudaGetErrorString(e));
}

// ------------------------------------------------------------------------------------------------ context: one device, one stream
struct Ctx {
    bool ok = false;
    std::string why, info;
    cudaStream_t stream = nullptr;
};

Ctx& ctx() {
    static Ctx c;
    static std::once_flag once;
    std::call_once(once, [] {
        int n = 0;
        cudaError_t e = cudaGetDeviceCount(&n);
        if (e != cudaSuccess || n == 0) {
            c.why = std::string("no CUDA device: ") + (e != cudaSuccess ? cudaGetErrorString(e) : "count 0");
            cudaGetLastError();
            return;
        }
        // blocking sync: a waiting host thread sleeps (no busy-wait); refused when the context already exists (e.g. TensorRT made it)
        cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);
        cudaGetLastError();
        e = cudaSetDevice(0);
        if (e == cudaSuccess) e = cudaFree(nullptr);
        if (e == cudaSuccess) e = cudaStreamCreateWithFlags(&c.stream, cudaStreamNonBlocking);
        if (e != cudaSuccess) {
            c.why = std::string("CUDA init: ") + cudaGetErrorString(e);
            cudaGetLastError();
            return;
        }
        cudaDeviceProp p;
        cudaGetDeviceProperties(&p, 0);
        char b[320];
        std::snprintf(b, sizeof b, "%.200s sm_%d%d, %d SMs, %.0f MB", p.name, p.major, p.minor, p.multiProcessorCount, p.totalGlobalMem / 1048576.0);
        c.info = b;
        c.ok = true;
    });
    return c;
}

// ------------------------------------------------------------------------------------------------ the batcher's workspace
struct DBuf {
    char* d = nullptr;
    size_t cap = 0;
    void ensure(size_t n) {
        if (n <= cap) return;
        if (d) cudaFree(d);
        cap = std::max(n, cap + cap / 2);
        ck(cudaMalloc(&d, cap), "cudaMalloc");
    }
};
struct HBuf {
    char* h = nullptr;
    size_t cap = 0;
    void ensure(size_t n) {
        if (n <= cap) return;
        if (h) cudaFreeHost(h);
        cap = std::max(n, cap + cap / 2);
        ck(cudaMallocHost(&h, cap), "cudaMallocHost");
    }
};

inline size_t al(size_t x) { return (x + 255) & ~size_t(255); }

struct ProbDev {
    const double* Pd;       // 3n
    const float* Pf;        // 3n
    const double* md;       // 2n
    const float* mf;        // 2n
    const float* dmf;       // 2n: m - mb (FP64, then rounded): the recentred frame's ray offsets
    const float* Ss;        // 4n
    const float* Lc;        // 3n: the FP64 Cholesky of Ss (l00, l10, l11), rounded
    const double* Ssd;      // 4n
    const uint8_t* c01;     // n: c0 | c1 << 2 | 16 when Ss has no Cholesky (not symmetric / not positive definite)
    int n;
    float floorf_;
    double floord;
    double mb0, mb1;        // the problem's mean ray (FP64)
};

struct BlkMap {              // one block of a batched launch: its problem, its job, and (refines) the LM parameters
    int prob, job, iters;
    float c2;
};

struct WS {
    DBuf work_d, tex_d;
    HBuf work_h;
    uint64_t tex_key = 0;
    int tex_w = 0, tex_h = 0;
    cudaEvent_t ev = nullptr;
    WS() {}
    void event() {
        if (!ev) ck(cudaEventCreateWithFlags(&ev, cudaEventBlockingSync | cudaEventDisableTiming), "cudaEventCreate");
    }
    void wait() {
        event();
        ck(cudaEventRecord(ev, ctx().stream), "cudaEventRecord");
        ck(cudaEventSynchronize(ev), "cudaEventSynchronize");
    }
};

WS& ws() {
    static WS w;                     // the batcher's (only the round's leader touches it); never freed
    return w;
}

Ctx& need() {
    Ctx& c = ctx();
    if (!c.ok) throw std::runtime_error("gsc cuda: " + c.why);
    return c;
}

// ------------------------------------------------------------------------------------------------ block reductions
template <int N>
__device__ inline void block_sum(float (&v)[N], float* sh) {     // sh: (NT / 32) * N floats; the result in sh[0..N)
    for (int o = 16; o > 0; o >>= 1)
#pragma unroll
        for (int i = 0; i < N; ++i) v[i] += __shfl_down_sync(0xffffffffu, v[i], o);
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    __syncthreads();
    if (lane == 0)
#pragma unroll
        for (int i = 0; i < N; ++i) sh[wid * N + i] = v[i];
    __syncthreads();
    if (threadIdx.x < N) {
        float s = 0.0f;
        for (int w = 0; w < NT / 32; ++w) s += sh[w * N + threadIdx.x];
        v[0] = s;
    }
    __syncthreads();
    if (threadIdx.x < N) sh[threadIdx.x] = v[0];
    __syncthreads();
}

__device__ inline double block_sum_d(double v, double* sh) {     // sh: NT / 32 doubles; result returned to every thread
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    __syncthreads();
    if (lane == 0) sh[wid] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        double s = 0.0;
        for (int w = 0; w < NT / 32; ++w) s += sh[w];
        sh[0] = s;
    }
    __syncthreads();
    const double r = sh[0];
    __syncthreads();
    return r;
}

template <int N>
__device__ inline void block_sum_dn(double (&v)[N], double* sh, double* out) {   // sh: (NT / 32) * N doubles; out: N doubles (shared)
    for (int o = 16; o > 0; o >>= 1)
#pragma unroll
        for (int i = 0; i < N; ++i) v[i] += __shfl_down_sync(0xffffffffu, v[i], o);
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    __syncthreads();
    if (lane == 0)
#pragma unroll
        for (int i = 0; i < N; ++i) sh[wid * N + i] = v[i];
    __syncthreads();
    if (threadIdx.x < N) {
        double s = 0.0;
        for (int w = 0; w < NT / 32; ++w) s += sh[w * N + threadIdx.x];
        out[threadIdx.x] = s;
    }
    __syncthreads();
}

__device__ inline int block_or(int v, int* sh) {
    v = __reduce_or_sync(0xffffffffu, v);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    int r = 0;
    for (int w = 0; w < NT / 32; ++w) r |= sh[w];
    __syncthreads();
    return r;
}

// ------------------------------------------------------------------------------------------------ the recentred FP32 frame
// X - m Z is the residual's one cancellation (|t| ~ 10 m against a residual ~ 1e-3 of it). With the problem's mean ray mb (FP64),
// X - mb0 Z = A0 . p + b0 with A0 = R_0 - mb0 R_2, b0 = t0 - mb0 t2 formed in FP64 and rounded once, and X - m0 Z = (X - mb0 Z) - dm0 Z
// with dm0 = m0 - mb0 small: FP32 then carries |p|-sized terms instead of |t|-sized ones.
struct Frame {
    float A0[3], A1[3], R2[3], b0, b1, t2;
    float R[9];
};

__device__ inline void make_frame(const ProbDev& P, const double* Rd, const double* td, Frame& F) {
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        F.A0[i] = static_cast<float>(Rd[i] - P.mb0 * Rd[6 + i]);
        F.A1[i] = static_cast<float>(Rd[3 + i] - P.mb1 * Rd[6 + i]);
        F.R2[i] = static_cast<float>(Rd[6 + i]);
    }
    F.b0 = static_cast<float>(td[0] - P.mb0 * td[2]);
    F.b1 = static_cast<float>(td[1] - P.mb1 * td[2]);
    F.t2 = static_cast<float>(td[2]);
#pragma unroll
    for (int i = 0; i < 9; ++i) F.R[i] = static_cast<float>(Rd[i]);
}

// Problem::eval's d2 of one cell in FP64, operation for operation (so bit for bit the CPU's: +, -, *, / are correctly rounded and
// nothing is fused)
__device__ inline double cell_d2_exact(const ProbDev& P, int q, const double* R, const double* t) {
    const double p0 = P.Pd[3 * q], p1 = P.Pd[3 * q + 1], p2 = P.Pd[3 * q + 2];
    const double X = __dadd_rn(__dadd_rn(__dadd_rn(__dmul_rn(R[0], p0), __dmul_rn(R[1], p1)), __dmul_rn(R[2], p2)), t[0]);
    const double Y = __dadd_rn(__dadd_rn(__dadd_rn(__dmul_rn(R[3], p0), __dmul_rn(R[4], p1)), __dmul_rn(R[5], p2)), t[1]);
    const double Z = __dadd_rn(__dadd_rn(__dadd_rn(__dmul_rn(R[6], p0), __dmul_rn(R[7], p1)), __dmul_rn(R[8], p2)), t[2]);
    const bool bad = Z < 0.1;
    const double Zs = bad ? 1.0 : Z;
    const double x = __ddiv_rn(X, Zs), y = __ddiv_rn(Y, Zs);
    const double r0 = __dsub_rn(x, P.md[2 * q]), r1 = __dsub_rn(y, P.md[2 * q + 1]);
    const int k0 = P.c01[q] & 3, k1 = (P.c01[q] >> 2) & 3;
    const double a00 = __ddiv_rn(__dsub_rn(R[k0], __dmul_rn(x, R[6 + k0])), Zs);
    const double a01 = __ddiv_rn(__dsub_rn(R[k1], __dmul_rn(x, R[6 + k1])), Zs);
    const double a10 = __ddiv_rn(__dsub_rn(R[3 + k0], __dmul_rn(y, R[6 + k0])), Zs);
    const double a11 = __ddiv_rn(__dsub_rn(R[3 + k1], __dmul_rn(y, R[6 + k1])), Zs);
    const double* s = &P.Ssd[4 * q];
    const double b00 = __dadd_rn(__dmul_rn(a00, s[0]), __dmul_rn(a01, s[2])), b01 = __dadd_rn(__dmul_rn(a00, s[1]), __dmul_rn(a01, s[3]));
    const double b10 = __dadd_rn(__dmul_rn(a10, s[0]), __dmul_rn(a11, s[2])), b11 = __dadd_rn(__dmul_rn(a10, s[1]), __dmul_rn(a11, s[3]));
    double S00 = __dadd_rn(__dmul_rn(b00, a00), __dmul_rn(b01, a01)), S01 = __dadd_rn(__dmul_rn(b00, a10), __dmul_rn(b01, a11));
    double S10 = __dadd_rn(__dmul_rn(b10, a00), __dmul_rn(b11, a01)), S11 = __dadd_rn(__dmul_rn(b10, a10), __dmul_rn(b11, a11));
    S00 = __dadd_rn(S00, P.floord);
    S11 = __dadd_rn(S11, P.floord);
    const double det = __dsub_rn(__dmul_rn(S00, S11), __dmul_rn(S01, S10));
    const double w00 = __ddiv_rn(S11, det), w01 = __ddiv_rn(-S01, det), w10 = __ddiv_rn(-S10, det), w11 = __ddiv_rn(S00, det);
    const double dd = __dadd_rn(__dmul_rn(r0, __dadd_rn(__dmul_rn(w00, r0), __dmul_rn(w01, r1))),
                                __dmul_rn(r1, __dadd_rn(__dmul_rn(w10, r0), __dmul_rn(w11, r1))));
    return bad ? 1e6 : dd;
}

// the same d2 in FP64 with two divisions (1 / Z and 1 / det: the adjugate form of r^T S^-1 r) instead of the CPU's nine: equal to the
// CPU's up to a few ulp x cond(S), which is all the polish's cost needs (its accept decisions are not bit-replicas anyway)
__device__ inline double cell_d2_fast(const ProbDev& P, int q, const double* R, const double* t) {
    const double p0 = P.Pd[3 * q], p1 = P.Pd[3 * q + 1], p2 = P.Pd[3 * q + 2];
    const double X = R[0] * p0 + R[1] * p1 + R[2] * p2 + t[0];
    const double Y = R[3] * p0 + R[4] * p1 + R[5] * p2 + t[1];
    const double Z = R[6] * p0 + R[7] * p1 + R[8] * p2 + t[2];
    if (Z < 0.1) return 1e6;
    const double iZ = 1.0 / Z;
    const double x = X * iZ, y = Y * iZ;
    const double r0 = x - P.md[2 * q], r1 = y - P.md[2 * q + 1];
    const int k0 = P.c01[q] & 3, k1 = (P.c01[q] >> 2) & 3;
    const double a00 = (R[k0] - x * R[6 + k0]) * iZ, a01 = (R[k1] - x * R[6 + k1]) * iZ;
    const double a10 = (R[3 + k0] - y * R[6 + k0]) * iZ, a11 = (R[3 + k1] - y * R[6 + k1]) * iZ;
    const double* s = &P.Ssd[4 * q];
    const double b00 = a00 * s[0] + a01 * s[2], b01 = a00 * s[1] + a01 * s[3];
    const double b10 = a10 * s[0] + a11 * s[2], b11 = a10 * s[1] + a11 * s[3];
    const double S00 = b00 * a00 + b01 * a01 + P.floord, S01 = b00 * a10 + b01 * a11;
    const double S10 = b10 * a00 + b11 * a01, S11 = b10 * a10 + b11 * a11 + P.floord;
    const double det = S00 * S11 - S01 * S10;
    return (r0 * (S11 * r0 - S01 * r1) + r1 * (S00 * r1 - S10 * r0)) / det;
}

// ------------------------------------------------------------------------------------------------ MSAC supports
// one cell's support term with a bound e_term on |term - the CPU's term|. The residual numerators X - m Z in FP64 (the one cancellation:
// FP32 cannot carry a 1e-3 residual of a 10 m vector to the accuracy the support order needs), the rest FP32 in a cancellation-free form
// of the CPU's d2 = r^T (A Ss A^T + f I)^-1 r: with Ss = Lc Lc^T (FP64 Cholesky at upload) and C = A Lc,
//   d2 = (|adj(C) r|^2 + f |r|^2) / (det(C)^2 + f |C|_F^2 + f^2)        (every term non-negative)
// When a decision is inside the bound (depth at 0.1 m, d2 at the chi2 threshold) or the cell has no Cholesky, the CPU's own FP64 value.
__device__ inline double cell_term_sup(const ProbDev& P, int q, const double* Rd, const double* td, const float* R, float& e_term,
                                       int& nexact) {
    const float CHI2 = static_cast<float>(CHI2_D);
    const double p0 = P.Pd[3 * q], p1 = P.Pd[3 * q + 1], p2 = P.Pd[3 * q + 2];
    const double Zd = Rd[6] * p0 + Rd[7] * p1 + Rd[8] * p2 + td[2];
    // |Zd - the CPU's Z| <= 4 u64 (|R2 . p| + |t2|): far inside 1e-9 of 0.1
    const bool near = fabs(Zd - 0.1) <= 1e-9 * (1.0 + fabs(td[2]));
    if (!near && Zd < 0.1) {                   // surely behind: d2 = 1e6, the term exactly 0
        e_term = 0.0f;
        return 0.0;
    }
    const uint8_t cq = P.c01[q];
    if (!near && !(cq & 16)) {
        const double nxd = Rd[0] * p0 + Rd[1] * p1 + Rd[2] * p2 + td[0] - P.md[2 * q] * Zd;
        const double nyd = Rd[3] * p0 + Rd[4] * p1 + Rd[5] * p2 + td[1] - P.md[2 * q + 1] * Zd;
        const float Z = static_cast<float>(Zd);
        const float r0 = static_cast<float>(nxd) / Z, r1 = static_cast<float>(nyd) / Z;
        // FP64 numerators to ~1e-15 relative of |t| (negligible), then two FP32 roundings and a division
        const float er0 = 4 * U32 * fabsf(r0) + 1e-14f * static_cast<float>(fabs(td[0]) + 2.0) / Z;
        const float er1 = 4 * U32 * fabsf(r1) + 1e-14f * static_cast<float>(fabs(td[1]) + 2.0) / Z;
        const float m0 = P.mf[2 * q], m1 = P.mf[2 * q + 1];
        const float x = m0 + r0, y = m1 + r1;
        const float ex = er0 + 3 * U32 * (fabsf(m0) + fabsf(x)), ey = er1 + 3 * U32 * (fabsf(m1) + fabsf(y));
        const float iZ = 1.0f / Z;
        const int k0 = cq & 3, k1 = (cq >> 2) & 3;
        const float a00 = (R[k0] - x * R[6 + k0]) * iZ, a01 = (R[k1] - x * R[6 + k1]) * iZ;
        const float a10 = (R[3 + k0] - y * R[6 + k0]) * iZ, a11 = (R[3 + k1] - y * R[6 + k1]) * iZ;
        // A's entries: R cast (u), the product and difference (2u), x's error, the division (2u) and Z's cast (u)
        const float e00 = (4 * U32 * (fabsf(R[k0]) + fabsf(x * R[6 + k0])) + fabsf(R[6 + k0]) * ex) * iZ + 3 * U32 * fabsf(a00);
        const float e01 = (4 * U32 * (fabsf(R[k1]) + fabsf(x * R[6 + k1])) + fabsf(R[6 + k1]) * ex) * iZ + 3 * U32 * fabsf(a01);
        const float e10 = (4 * U32 * (fabsf(R[3 + k0]) + fabsf(y * R[6 + k0])) + fabsf(R[6 + k0]) * ey) * iZ + 3 * U32 * fabsf(a10);
        const float e11 = (4 * U32 * (fabsf(R[3 + k1]) + fabsf(y * R[6 + k1])) + fabsf(R[6 + k1]) * ey) * iZ + 3 * U32 * fabsf(a11);
        const float l00 = P.Lc[3 * q], l10 = P.Lc[3 * q + 1], l11 = P.Lc[3 * q + 2];      // cast from FP64: u each
        const float c00 = a00 * l00 + a01 * l10, c01 = a01 * l11, c10 = a10 * l00 + a11 * l10, c11 = a11 * l11;
        const float al00 = fabsf(l00), al10 = fabsf(l10), al11 = fabsf(l11);
        const float ec00 = e00 * al00 + e01 * al10 + 4 * U32 * (fabsf(a00 * l00) + fabsf(a01 * l10));
        const float ec01 = e01 * al11 + 3 * U32 * fabsf(a01 * l11);
        const float ec10 = e10 * al00 + e11 * al10 + 4 * U32 * (fabsf(a10 * l00) + fabsf(a11 * l10));
        const float ec11 = e11 * al11 + 3 * U32 * fabsf(a11 * l11);
        const float f = P.floorf_;
        const float u0 = c11 * r0 - c01 * r1, u1 = c00 * r1 - c10 * r0;
        const float ar0 = fabsf(r0), ar1 = fabsf(r1);
        const float eu0 = fabsf(c11) * er0 + fabsf(c01) * er1 + ar0 * ec11 + ar1 * ec01 + 3 * U32 * (fabsf(c11 * r0) + fabsf(c01 * r1));
        const float eu1 = fabsf(c00) * er1 + fabsf(c10) * er0 + ar1 * ec00 + ar0 * ec10 + 3 * U32 * (fabsf(c00 * r1) + fabsf(c10 * r0));
        const float rr = r0 * r0 + r1 * r1;
        const float N = u0 * u0 + u1 * u1 + f * rr;
        const float eN = 2 * (fabsf(u0) * eu0 + fabsf(u1) * eu1) + eu0 * eu0 + eu1 * eu1 + 2 * f * (ar0 * er0 + ar1 * er1) + 6 * U32 * N;
        const float dC = c00 * c11 - c01 * c10;
        const float edC = fabsf(c00) * ec11 + fabsf(c11) * ec00 + fabsf(c01) * ec10 + fabsf(c10) * ec01 + ec00 * ec11 + ec01 * ec10 +
                          3 * U32 * (fabsf(c00 * c11) + fabsf(c01 * c10));
        const float cF = c00 * c00 + c01 * c01 + c10 * c10 + c11 * c11;
        const float det = dC * dC + f * cF + f * f;
        const float edet = 2 * fabsf(dC) * edC + edC * edC +
                           2 * f * (fabsf(c00) * ec00 + fabsf(c01) * ec01 + fabsf(c10) * ec10 + fabsf(c11) * ec11) + 8 * U32 * det;
        if (det > 4 * edet && cF < 1e7f * f) {          // cond(S) <= 1e7: the CPU's FP64 inverse is good to 1e-9
            const float dd = N / det;
            // the CPU's FP64 naive inverse (and the FP64 Cholesky) to ~1e-16 x cond(S) <= 1e-8 relative here; a factor 2 of safety
            const float e = 2.0f * ((eN + dd * edet) / (det - edet) + 3 * U32 * dd) + 1e-8f * dd;
            if (isfinite(dd) && isfinite(e) && fabsf(dd - CHI2) > e) {
                const float term = 1.0f - dd / CHI2;
                if (term > 0.0f) {
                    e_term = e / CHI2 + 6 * U32;
                    return static_cast<double>(term);
                }
                e_term = 0.0f;
                return 0.0;
            }
        }
    }
    ++nexact;
    e_term = 0.0f;
    const double dd = cell_d2_exact(P, q, Rd, td);
    const double v = __dsub_rn(1.0, __ddiv_rn(dd, CHI2_D));
    return isnan(v) ? v : (v > 0.0 ? v : 0.0);
}

__global__ void k_supports(const ProbDev* Ps, const BlkMap* bm, const double* R9, const double* t3, double* sup, float* err, uint8_t* flag,
                           unsigned long long* nexj) {
    __shared__ double shd[NT / 32];
    __shared__ float shf[NT / 32];
    const int h = blockIdx.x;
    const BlkMap mp = bm[h];
    const ProbDev P = Ps[mp.prob];
    unsigned long long* nex = nexj + mp.job;
    double Rd[9], td[3];
    float R[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        Rd[i] = R9[9 * h + i];
        R[i] = static_cast<float>(Rd[i]);
    }
#pragma unroll
    for (int i = 0; i < 3; ++i) td[i] = t3[3 * h + i];
    double acc = 0.0;
    float ea[1] = {0.0f};
    int ne = 0;
    for (int q = threadIdx.x; q < P.n; q += NT) {
        float e;
        acc += cell_term_sup(P, q, Rd, td, R, e, ne);
        ea[0] += e;
    }
    if (ne) atomicAdd(nex, static_cast<unsigned long long>(ne));
    acc = block_sum_d(acc, shd);
    block_sum<1>(ea, shf);
    if (threadIdx.x == 0) {
        sup[h] = acc;
        // the FP32 sum of the per-cell bounds rounded up; the FP64 sums (here and the CPU's pairwise one) to 1e-9 of the value. A sum of
        // terms all exactly 0 is the CPU's exactly: bound 0
        const bool zero = acc == 0.0 && shf[0] == 0.0f;
        err[h] = zero ? 0.0f : shf[0] * (1.0f + 1e-4f) + static_cast<float>(1e-9 * fabs(acc)) + 1e-12f;
        flag[h] = static_cast<uint8_t>(isfinite(acc) ? 0 : F_NONFINITE);
    }
}

// ------------------------------------------------------------------------------------------------ LM refines
// one cell of Problem::eval at (R, t): MODE 0 all FP32; MODE 1 the residual numerators X - m Z in FP64 (from the FP64 pose), the rest FP32
template <int MODE>
__device__ inline float cell_eval(const ProbDev& P, int q, const Frame& F, const double* Rd, const double* td, float& r0,
                                  float& r1, float* Wq, float* Xc, int& fl) {
    float X, Y, Z;
    bool bad;
    float x, y;
    if (MODE == 0) {
        const float p0 = P.Pf[3 * q], p1 = P.Pf[3 * q + 1], p2 = P.Pf[3 * q + 2];
        Z = F.R2[0] * p0 + F.R2[1] * p1 + F.R2[2] * p2 + F.t2;
        const float Xp = F.A0[0] * p0 + F.A0[1] * p1 + F.A0[2] * p2 + F.b0;      // X - mb0 Z
        const float Yp = F.A1[0] * p0 + F.A1[1] * p1 + F.A1[2] * p2 + F.b1;
        if (fabsf(Z - 0.1f) <= 1e-4f * (1.0f + fabsf(F.t2))) fl |= F_NEAR_BAD;
        bad = Z < 0.1f;
        X = Xp + static_cast<float>(P.mb0) * Z;
        Y = Yp + static_cast<float>(P.mb1) * Z;
        if (!bad) {
            r0 = (Xp - P.dmf[2 * q] * Z) / Z;
            r1 = (Yp - P.dmf[2 * q + 1] * Z) / Z;
            x = P.mf[2 * q] + r0;
            y = P.mf[2 * q + 1] + r1;
        } else {
            x = X;
            y = Y;
            r0 = x - P.mf[2 * q];
            r1 = y - P.mf[2 * q + 1];
        }
    } else {
        const double p0 = P.Pd[3 * q], p1 = P.Pd[3 * q + 1], p2 = P.Pd[3 * q + 2];
        const double Xd = Rd[0] * p0 + Rd[1] * p1 + Rd[2] * p2 + td[0];
        const double Yd = Rd[3] * p0 + Rd[4] * p1 + Rd[5] * p2 + td[1];
        const double Zd = Rd[6] * p0 + Rd[7] * p1 + Rd[8] * p2 + td[2];
        if (fabs(Zd - 0.1) <= 1e-4 * (1.0 + fabs(td[2]))) fl |= F_NEAR_BAD;
        bad = Zd < 0.1;
        const double Zsd = bad ? 1.0 : Zd;
        const float Zsf = static_cast<float>(Zsd);
        r0 = static_cast<float>(Xd - P.md[2 * q] * Zsd) / Zsf;
        r1 = static_cast<float>(Yd - P.md[2 * q + 1] * Zsd) / Zsf;
        X = static_cast<float>(Xd);
        Y = static_cast<float>(Yd);
        Z = static_cast<float>(Zd);
        x = X / Zsf;
        y = Y / Zsf;
    }
    const float Zs = bad ? 1.0f : Z;
    const int k0 = P.c01[q] & 3, k1 = (P.c01[q] >> 2) & 3;
    const float* R = F.R;
    const float a00 = (R[k0] - x * R[6 + k0]) / Zs, a01 = (R[k1] - x * R[6 + k1]) / Zs;
    const float a10 = (R[3 + k0] - y * R[6 + k0]) / Zs, a11 = (R[3 + k1] - y * R[6 + k1]) / Zs;
    const float* s = &P.Ss[4 * q];
    const float b00 = a00 * s[0] + a01 * s[2], b01 = a00 * s[1] + a01 * s[3];
    const float b10 = a10 * s[0] + a11 * s[2], b11 = a10 * s[1] + a11 * s[3];
    const float S00 = b00 * a00 + b01 * a01 + P.floorf_, S01 = b00 * a10 + b01 * a11;
    const float S10 = b10 * a00 + b11 * a01, S11 = b10 * a10 + b11 * a11 + P.floorf_;
    const float det = S00 * S11 - S01 * S10;
    const float w00 = S11 / det, w01 = -S01 / det, w10 = -S10 / det, w11 = S00 / det;
    float dd = r0 * (w00 * r0 + w01 * r1) + r1 * (w10 * r0 + w11 * r1);
    if (!isfinite(dd)) fl |= F_NONFINITE;
    if (bad) dd = 1e6f;
    if (Wq) {
        Wq[0] = w00; Wq[1] = w01; Wq[2] = w10; Wq[3] = w11;
        Xc[0] = X; Xc[1] = Y; Xc[2] = Z;
    }
    return dd;
}

// the Cauchy cost at (R, t): MODE 0 FP32 terms and sum; MODE 1 (the polish, where step-accept decisions are inside the FP32 margin) the
// FP64 d2 per cell (cell_d2_fast: the CPU's to a few ulp x cond(S)) and FP64 terms, summed in FP64 -- the CPU's cost at that pose to
// ~1e-14 relative, so the polish resolves cost changes FP32 terms cannot
template <int MODE>
__device__ double cost_eval(const ProbDev& P, const double* Rd, const double* td, float c2, double* shd, int& fl) {
    double acc = 0.0;
    if (MODE == 0) {
        Frame F;
        make_frame(P, Rd, td, F);
        float accf = 0.0f;
        for (int q = threadIdx.x; q < P.n; q += NT) {
            float r0, r1;
            const float dd = cell_eval<0>(P, q, F, Rd, td, r0, r1, nullptr, nullptr, fl);
            accf += c2 * log1pf(dd / c2);
        }
        acc = accf;
    } else {
        const double c2d = static_cast<double>(c2);
        for (int q = threadIdx.x; q < P.n; q += NT) {
            const double p0 = P.Pd[3 * q], p1 = P.Pd[3 * q + 1], p2 = P.Pd[3 * q + 2];
            const double Zd = Rd[6] * p0 + Rd[7] * p1 + Rd[8] * p2 + td[2];
            if (fabs(Zd - 0.1) <= 1e-4 * (1.0 + fabs(td[2]))) fl |= F_NEAR_BAD;
            const double dd = cell_d2_fast(P, q, Rd, td);
            if (!isfinite(dd)) fl |= F_NONFINITE;
            acc += c2d * log1p(dd / c2d);
        }
    }
    return block_sum_d(acc, shd);
}

// H (21 upper entries, row-major i <= j) and g (6) at (R, t), FP32 (MODE 1: residuals from the FP64 numerators)
template <int MODE>
__device__ void weighted_eval(const ProbDev& P, const double* Rd, const double* td, float c2, float* shf, double* shg, double* gout, int& fl) {
    Frame F;
    make_frame(P, Rd, td, F);
    float v[27];
    double gd[6];
#pragma unroll
    for (int i = 0; i < 27; ++i) v[i] = 0.0f;
#pragma unroll
    for (int i = 0; i < 6; ++i) gd[i] = 0.0;
    for (int q = threadIdx.x; q < P.n; q += NT) {
        float r0, r1, Wq[4], Xc[3];
        const float dd = cell_eval<MODE>(P, q, F, Rd, td, r0, r1, Wq, Xc, fl);
        const float w = 1.0f / (1.0f + dd / c2);
        // gsc_solver's jac(): the RAW Z
        const float X = Xc[0], Y = Xc[1], Z = Xc[2];
        const float xr = X / Z, yr = Y / Z;
        const float n00 = 1.0f / Z, n02 = -xr / Z, n11 = 1.0f / Z, n12 = -yr / Z;
        const float J0[6] = {n02 * Y, n00 * Z - n02 * X, -n00 * Y, n00, 0.0f, n02};
        const float J1[6] = {-n11 * Z + n12 * Y, -n12 * X, n11 * X, 0.0f, n11, n12};
        float JW0[6], JW1[6];
#pragma unroll
        for (int i = 0; i < 6; ++i) {
            JW0[i] = (J0[i] * Wq[0] + J1[i] * Wq[2]) * w;
            JW1[i] = (J0[i] * Wq[1] + J1[i] * Wq[3]) * w;
        }
        int k = 0;
#pragma unroll
        for (int i = 0; i < 6; ++i)
#pragma unroll
            for (int j = i; j < 6; ++j) v[k++] += JW0[i] * J0[j] + JW1[i] * J1[j];
#pragma unroll
        for (int i = 0; i < 6; ++i) {
            if (MODE == 0) v[21 + i] += JW0[i] * r0 + JW1[i] * r1;
            else gd[i] += static_cast<double>(JW0[i]) * r0 + static_cast<double>(JW1[i]) * r1;
        }
    }
    for (int i = 0; i < 27; ++i)
        if (!isfinite(v[i])) fl |= F_NONFINITE;
    for (int i = 0; i < 6; ++i)
        if (!isfinite(gd[i])) fl |= F_NONFINITE;
    block_sum<27>(v, shf);
    if (MODE == 0) {
        if (threadIdx.x < 6) gout[threadIdx.x] = static_cast<double>(shf[21 + threadIdx.x]);
        __syncthreads();
    } else {
        block_sum_dn<6>(gd, shg, gout);
    }
}

__device__ inline void so3_exp_d(const double* w, double* Rk) {
    const double th = sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
    if (th < 1e-12) {
        for (int i = 0; i < 9; ++i) Rk[i] = (i % 4 == 0) ? 1.0 : 0.0;
        return;
    }
    const double k0 = w[0] / th, k1 = w[1] / th, k2 = w[2] / th;
    const double K[9] = {0, -k2, k1, k2, 0, -k0, -k1, k0, 0};
    double K2[9];
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) K2[3 * a + b] = K[3 * a] * K[b] + K[3 * a + 1] * K[3 + b] + K[3 * a + 2] * K[6 + b];
    const double s = sin(th), c = 1.0 - cos(th);
    for (int i = 0; i < 9; ++i) Rk[i] = ((i % 4 == 0) ? 1.0 : 0.0) + s * K[i] + c * K2[i];
}

// (H + lam (diag H + 1e-12)) step = -g, partial pivoting in FP64 (thread 0)
__device__ inline bool solve6(const float* Hu, const double* g, double lam, double* step) {
    double A[6][7];
    int k = 0;
    for (int i = 0; i < 6; ++i)
        for (int j = i; j < 6; ++j) {
            A[i][j] = A[j][i] = Hu[k];
            ++k;
        }
    double dmax = 0.0;
    for (int i = 0; i < 6; ++i) {
        const double d = A[i][i];
        A[i][i] = d + lam * (d + 1e-12);
        A[i][6] = -g[i];
        dmax = fmax(dmax, fabs(A[i][i]));
    }
    bool tiny = false;
    for (int c = 0; c < 6; ++c) {
        int p = c;
        for (int r = c + 1; r < 6; ++r)
            if (fabs(A[r][c]) > fabs(A[p][c])) p = r;
        if (p != c)
            for (int j = c; j < 7; ++j) {
                const double tmp = A[c][j];
                A[c][j] = A[p][j];
                A[p][j] = tmp;
            }
        if (!(fabs(A[c][c]) > 1e-13 * dmax)) {
            tiny = true;
            if (A[c][c] == 0.0) A[c][c] = 1e-300;
        }
        for (int r = c + 1; r < 6; ++r) {
            const double f = A[r][c] / A[c][c];
            for (int j = c; j < 7; ++j) A[r][j] -= f * A[c][j];
        }
    }
    for (int i = 5; i >= 0; --i) {
        double s = A[i][6];
        for (int j = i + 1; j < 6; ++j) s -= A[i][j] * step[j];
        step[i] = s / A[i][i];
    }
    return tiny;
}

struct RefState {
    double R[9], t[3], R1[9], t1[3];
    double lam, cnow, c1, stepn, lastacc;
    int mode, improved, done, sw;
};

__global__ void k_refines(const ProbDev* Ps, const BlkMap* bm, const double* R9, const double* t3, RefRes* out) {
    __shared__ RefState S;
    __shared__ float shf[(NT / 32) * 27];
    __shared__ double shd[NT / 32];
    __shared__ int shi[NT / 32];
    __shared__ double shg[(NT / 32) * 6];
    __shared__ double gv[6];
    const int b = blockIdx.x;
    const BlkMap mp = bm[b];
    const ProbDev P = Ps[mp.prob];
    const int iters = mp.iters;
    const float c2 = mp.c2;
    if (threadIdx.x == 0) {
        for (int i = 0; i < 9; ++i) S.R[i] = R9[9 * b + i];
        for (int i = 0; i < 3; ++i) S.t[i] = t3[3 * b + i];
        S.lam = 1e-3;
        S.mode = 0;
        S.lastacc = 0.0;
        S.stepn = 0.0;
    }
    __syncthreads();
    int fl = 0;
    double c = cost_eval<0>(P, S.R, S.t, c2, shd, fl);
    if (threadIdx.x == 0) S.cnow = c;
    __syncthreads();
    int it_done = 0, polish = 0, stop = STOP_MAXIT, tiny = 0;
    for (int it = 0; it < iters; ++it) {
        ++it_done;
        if (S.mode == 0) weighted_eval<0>(P, S.R, S.t, c2, shf, shg, gv, fl);
        else weighted_eval<1>(P, S.R, S.t, c2, shf, shg, gv, fl);
        // shf[0..21) H upper, shf[21..27) g
        if (threadIdx.x == 0) S.improved = 0;
        __syncthreads();
        for (int k = 0; k < 6; ++k) {
            if (threadIdx.x == 0) {
                double st[6];
                tiny |= solve6(shf, gv, S.lam, st) ? 1 : 0;       // st = A^-1 (-g) = the CPU's -lu_solve(A, g)
                double Rk[9];
                so3_exp_d(st, Rk);
                for (int a = 0; a < 3; ++a) {
                    for (int bb = 0; bb < 3; ++bb)
                        S.R1[3 * a + bb] = Rk[3 * a] * S.R[bb] + Rk[3 * a + 1] * S.R[3 + bb] + Rk[3 * a + 2] * S.R[6 + bb];
                    S.t1[a] = Rk[3 * a] * S.t[0] + Rk[3 * a + 1] * S.t[1] + Rk[3 * a + 2] * S.t[2] + st[3 + a];
                }
                S.stepn = sqrt(st[0] * st[0] + st[1] * st[1] + st[2] * st[2] + st[3] * st[3] + st[4] * st[4] + st[5] * st[5]);
            }
            __syncthreads();
            if (S.mode == 0) c = cost_eval<0>(P, S.R1, S.t1, c2, shd, fl);
            else c = cost_eval<1>(P, S.R1, S.t1, c2, shd, fl);
            if (threadIdx.x == 0) {
                S.c1 = c;
                S.sw = 0;
                // an FP32 decision is taken only with a clear margin; otherwise this and every later decision in the polish mode
                if (S.mode == 0 && fabs(S.c1 - S.cnow) <= 3e-4 * (fabs(S.cnow) + fabs(S.c1)) + 1e-3) {
                    S.mode = 1;
                    S.sw = 1;
                }
            }
            __syncthreads();
            if (S.sw) {
                const double a = cost_eval<1>(P, S.R, S.t, c2, shd, fl);
                const double bq = cost_eval<1>(P, S.R1, S.t1, c2, shd, fl);
                if (threadIdx.x == 0) {
                    S.cnow = a;
                    S.c1 = bq;
                }
                __syncthreads();
            }
            if (threadIdx.x == 0) {
                if (S.c1 <= S.cnow) {
                    for (int i = 0; i < 9; ++i) S.R[i] = S.R1[i];
                    for (int i = 0; i < 3; ++i) S.t[i] = S.t1[i];
                    S.cnow = S.c1;
                    S.lam = fmax(S.lam / 3, 1e-7);
                    S.improved = 1;
                    S.lastacc = S.stepn;
                } else {
                    S.lam *= 10;
                }
            }
            __syncthreads();
            if (S.improved) break;
        }
        if (S.mode == 1) ++polish;
        if (threadIdx.x == 0) S.done = (!S.improved || S.stepn < 1e-7) ? 1 : 0;
        __syncthreads();
        if (S.done) {
            stop = S.improved ? STOP_STEP : STOP_NOIMP;
            break;
        }
    }
    fl = block_or(fl, shi);
    if (threadIdx.x == 0) {
        RefRes& o = out[b];
        for (int i = 0; i < 9; ++i) o.R[i] = S.R[i];
        for (int i = 0; i < 3; ++i) o.t[i] = S.t[i];
        o.iters = it_done;
        o.polish = polish;
        o.stop = stop;
        o.flags = fl | (tiny ? F_TINY_PIVOT : 0) | (isfinite(S.cnow) ? 0 : F_NONFINITE);
        o.last_step = static_cast<float>(S.stepn);
        o.last_acc = static_cast<float>(S.lastacc);
    }
}

// ------------------------------------------------------------------------------------------------ print registrations
struct PrSearch {
    int n, off, plan;
    float saa;
};

// numpy's FLOAT_pairwise_sum leaf (gsc_print.cpp pairwise_f for n <= 128), bit for bit
__device__ inline float pw_leaf(const float* a, int n) {
    if (n < 8) {
        float s = 0.0f;
        for (int q = 0; q < n; ++q) s = __fadd_rn(s, a[q]);
        return s;
    }
    float r[8];
#pragma unroll
    for (int q = 0; q < 8; ++q) r[q] = a[q];
    int q = 8;
    for (; q < n - (n % 8); q += 8)
#pragma unroll
        for (int k = 0; k < 8; ++k) r[k] = __fadd_rn(r[k], a[q + k]);
    float res = __fadd_rn(__fadd_rn(__fadd_rn(r[0], r[1]), __fadd_rn(r[2], r[3])), __fadd_rn(__fadd_rn(r[4], r[5]), __fadd_rn(r[6], r[7])));
    for (; q < n; ++q) res = __fadd_rn(res, a[q]);
    return res;
}

// sum_f(a, n) for n <= 8192: 0 + pairwise_f(a, n). plan: [nleaf, (off, len) x nleaf, ntok, tok...]; tok >= 0 pushes leaf tok, -1 adds
// the top two (left + right). lsum: shared scratch of >= 64 floats.
__device__ float sum_f_plan(const float* a, const int* plan, float* lsum) {
    const int nl = plan[0];
    if (threadIdx.x < nl) lsum[threadIdx.x] = pw_leaf(a + plan[1 + 2 * threadIdx.x], plan[2 + 2 * threadIdx.x]);
    __syncthreads();
    __shared__ float res;
    if (threadIdx.x == 0) {
        float st[16];
        int sp = 0;
        const int* tk = plan + 1 + 2 * nl;
        const int nt = tk[0];
        for (int i = 1; i <= nt; ++i) {
            if (tk[i] >= 0) {
                st[sp++] = lsum[tk[i]];
            } else {
                const float r = st[--sp];
                const float l = st[--sp];
                st[sp++] = __fadd_rn(l, r);
            }
        }
        res = __fadd_rn(0.0f, sp > 0 ? st[0] : 0.0f);
    }
    __syncthreads();
    const float r = res;
    __syncthreads();
    return r;
}

__device__ inline float tex_at(const float* tex, int tw, int th, long u, long v) {
    u = u < 0 ? 0 : (u > tw - 1 ? tw - 1 : u);
    v = v < 0 ? 0 : (v > th - 1 ? th - 1 : v);
    return tex[v * tw + u];
}

// gsc_print.cpp pred() of ((xsd - ox), (ysd - oy)): FP32 with an error bound, FP64 when a decision is inside it
__device__ inline float pred_px(const float* tex, int tw, int th, double mpp, float mppf, float xf, float yf, double xd, double yd, double ox,
                                double oy, float oxf, float oyf, int& nfp64) {
    const float HOF = static_cast<float>(HO_D), HIF = static_cast<float>(HI_D);
    if (isnan(xf) || isnan(yf)) return 0.0f;                 // NaN in, NaN in FP64 too: not ok
    const float x = xf - oxf, y = yf - oyf;
    bool sure = isfinite(x) && isfinite(y);
    if (sure) {
        const float ex = 4 * U32 * (fabsf(xf) + fabsf(oxf)) + 2 * U32 * fabsf(x) + 1e-30f;
        const float ey = 4 * U32 * (fabsf(yf) + fabsf(oyf)) + 2 * U32 * fabsf(y) + 1e-30f;
        const float ax = fabsf(x), ay = fabsf(y);
        const float e2x = ex + 2 * U32 * HOF, e2y = ey + 2 * U32 * HOF;
        sure = fabsf(ax - HOF) > e2x && fabsf(ay - HOF) > e2y && fabsf(ax - HIF) > e2x && fabsf(ay - HIF) > e2y;
        if (sure) {
            const bool ok = (ax <= HOF) && (ay <= HOF) && !((ax < HIF) && (ay < HIF));
            if (!ok) return 0.0f;
            const float qx = (x + HOF) / mppf, qy = (y + HOF) / mppf;
            const float eqx = (ex + 3 * U32 * (ax + HOF)) / mppf + 4 * U32 * fabsf(qx);
            const float eqy = (ey + 3 * U32 * (ay + HOF)) / mppf + 4 * U32 * fabsf(qy);
            const float fx = floorf(qx), fy = floorf(qy);
            if (qx - fx > eqx && fx + 1.0f - qx > eqx && qy - fy > eqy && fy + 1.0f - qy > eqy)
                return tex_at(tex, tw, th, static_cast<long>(fx), static_cast<long>(fy));
        }
    } else if (isinf(xf) || isinf(yf)) {
        // an infinite coordinate (|xsd| beyond float) is outside the ring in FP64 as well, unless the other is NaN (handled above)
        return 0.0f;
    }
    // FP64, exactly as the CPU
    ++nfp64;
    const double X = __dsub_rn(xd, ox), Y = __dsub_rn(yd, oy);
    if (!(isfinite(X) && isfinite(Y))) return 0.0f;
    const double ax = fabs(X), ay = fabs(Y);
    if (!((ax <= HO_D) && (ay <= HO_D) && !((ax < HI_D) && (ay < HI_D)))) return 0.0f;
    const long u = static_cast<long>(__ddiv_rn(__dadd_rn(X, HO_D), mpp)), v = static_cast<long>(__ddiv_rn(__dadd_rn(Y, HO_D), mpp));
    return tex_at(tex, tw, th, u, v);
}

__global__ void k_print(const float* tex, int tw, int th, double mpp, const PrSearch* S, const int* plans, const float* A, const float* xsf,
                        const float* ysf, const double* xsd, const double* ysd, const double* grid, int ng, double* score,
                        unsigned long long* nfp) {
    extern __shared__ float sh[];
    __shared__ float lsum[64];
    const int reg = blockIdx.x, s = reg / (ng * ng), r = reg % (ng * ng), ix = r / ng, iy = r % ng;
    const PrSearch se = S[s];
    const int n = se.n;
    float* pb = sh;
    float* tt = sh + n;
    const double ox = grid[ix], oy = grid[iy];
    const float oxf = static_cast<float>(ox), oyf = static_cast<float>(oy), mppf = static_cast<float>(mpp);
    int nf = 0;
    for (int k = threadIdx.x; k < n; k += NT) {
        const int g = se.off + k;
        pb[k] = pred_px(tex, tw, th, mpp, mppf, xsf[g], ysf[g], xsd[g], ysd[g], ox, oy, oxf, oyf, nf);
    }
    if (nf) atomicAdd(nfp, static_cast<unsigned long long>(nf));
    __syncthreads();
    const int* plan = plans + se.plan;
    const float mb = __fdiv_rn(sum_f_plan(pb, plan, lsum), static_cast<float>(n));
    for (int k = threadIdx.x; k < n; k += NT) {
        const float bb = __fsub_rn(pb[k], mb);
        pb[k] = bb;
        tt[k] = __fmul_rn(bb, bb);
    }
    __syncthreads();
    const float sbb = sum_f_plan(tt, plan, lsum);
    const float prod = __fmul_rn(se.saa, sbb);
    const double den = __dsqrt_rn(static_cast<double>(prod));
    for (int k = threadIdx.x; k < n; k += NT) tt[k] = __fmul_rn(A[se.off + k], pb[k]);
    __syncthreads();
    const float sab = sum_f_plan(tt, plan, lsum);
    if (threadIdx.x == 0) score[reg] = den > 1e-12 ? __ddiv_rn(static_cast<double>(sab), den) : 0.0;
}

// the pairwise_f recursion of n as a plan (leaves in order; post-order combine tokens)
void plan_rec(int off, int n, std::vector<int>& leaves, std::vector<int>& tok) {
    if (n <= 128) {
        tok.push_back(static_cast<int>(leaves.size() / 2));
        leaves.push_back(off);
        leaves.push_back(n);
        return;
    }
    int n2 = n / 2;
    n2 -= n2 % 8;
    plan_rec(off, n2, leaves, tok);
    plan_rec(off + n2, n - n2, leaves, tok);
    tok.push_back(-1);
}

}  // namespace

// ------------------------------------------------------------------------------------------------ the interface
bool compiled() { return true; }

bool device_ok(std::string* why) {
    Ctx& c = ctx();
    if (why) *why = c.ok ? c.info : c.why;
    return c.ok;
}

std::string device_info() { return ctx().ok ? ctx().info : ctx().why; }

namespace {
// ------------------------------------------------------------------------------------------------ the batcher
// Every entry point (supports, refines, print_regs) is a job. Jobs from all threads (the chain's groups and E2h items run in a thread
// pool) queue; one caller at a time leads a round: it takes every queued job, packs all their problems and inputs into one pinned
// buffer, does ONE host-to-device copy, launches one k_supports over all supports jobs' hypotheses and one k_refines over all
// refines jobs' starts (each block reads its own problem), one k_print per print job, ONE device-to-host copy and ONE blocking-sync
// event wait, then hands every job its results. Callers whose jobs arrive while a round runs are served together in the next one, so
// concurrent groups share launches instead of queueing on the one stream. Results do not depend on the batching (blocks are
// independent), so the outputs are the same as one launch per call.
enum JobKind { J_SUP = 0, J_REF = 1, J_PRINT = 2 };

struct Job {
    JobKind kind;
    ProbHost pb{};
    int n = 0;                         // hypotheses / starts
    const double* R9 = nullptr;
    const double* t3 = nullptr;
    int iters = 0;
    double c2 = 0;
    double* sup = nullptr;
    float* err = nullptr;
    uint8_t* flag = nullptr;
    long long* n_exact = nullptr;
    RefRes* out = nullptr;
    // print
    const PrintTex* T = nullptr;
    int ns = 0, ng = 0;
    const int *pn = nullptr, *poff = nullptr;
    const float *A = nullptr, *saa = nullptr;
    const double *xsd = nullptr, *ysd = nullptr, *grid = nullptr;
    double* score = nullptr;
    long long* n_px_fp64 = nullptr;
    // filled by the leader
    bool done = false;
    std::exception_ptr ex;
    size_t oProb = 0, oIn = 0, oOut = 0, oCnt = 0;   // offsets in the round's buffer
    int first = 0;                     // first block / hypothesis of this job in its launch
    int pidx = -1;                     // problem index
    std::vector<int> plans;            // print
    std::vector<PrSearch> srch;
    int npx = 0, nmax = 0;
};

struct Batcher {
    std::mutex m;
    std::condition_variable cv;
    std::deque<Job*> q;
    bool busy = false;
    int active = 0;                    // threads inside a participant() stretch
    long long rounds = 0, jobs = 0;
    long long gather_us = -1;
};

std::atomic<long long> g_gather_us{0};      // set_gather_us (gsc::Options::cuda_gather_us, was GSC_CUDA_GATHER_US)

long long gather_us() { return g_gather_us.load(); }

Batcher& batcher() {
    static Batcher b;
    return b;
}

size_t prob_bytes(int n) {
    const size_t N = static_cast<size_t>(n);
    return al(24 * N) + al(16 * N) + al(32 * N) + al(12 * N) + al(8 * N) + al(8 * N) + al(16 * N) + al(12 * N) + al(N);
}

// one problem into the round's host buffer at h + off; P gets the device pointers (d + off ...)
void pack_problem(const ProbHost& pb, char* hb, char* db, size_t off, ProbDev& P) {
    const int n = pb.n;
    const size_t N = static_cast<size_t>(n);
    const size_t oPd = off, oMd = oPd + al(24 * N), oSd = oMd + al(16 * N), oPf = oSd + al(32 * N), oMf = oPf + al(12 * N),
                 oDm = oMf + al(8 * N), oSs = oDm + al(8 * N), oL = oSs + al(16 * N), oC = oL + al(12 * N);
    std::memcpy(hb + oPd, pb.P, 24 * N);
    std::memcpy(hb + oMd, pb.m, 16 * N);
    std::memcpy(hb + oSd, pb.Ss, 32 * N);
    float* Pf = reinterpret_cast<float*>(hb + oPf);
    float* Mf = reinterpret_cast<float*>(hb + oMf);
    float* Dm = reinterpret_cast<float*>(hb + oDm);
    float* Sf = reinterpret_cast<float*>(hb + oSs);
    float* Lf = reinterpret_cast<float*>(hb + oL);
    uint8_t* C = reinterpret_cast<uint8_t*>(hb + oC);
    double mb0 = 0.0, mb1 = 0.0;
    for (int q = 0; q < n; ++q) {
        mb0 += pb.m[2 * q];
        mb1 += pb.m[2 * q + 1];
    }
    if (n > 0) {
        mb0 /= n;
        mb1 /= n;
    }
    for (int q = 0; q < 3 * n; ++q) Pf[q] = static_cast<float>(pb.P[q]);
    for (int q = 0; q < n; ++q) {
        Mf[2 * q] = static_cast<float>(pb.m[2 * q]);
        Mf[2 * q + 1] = static_cast<float>(pb.m[2 * q + 1]);
        Dm[2 * q] = static_cast<float>(pb.m[2 * q] - mb0);
        Dm[2 * q + 1] = static_cast<float>(pb.m[2 * q + 1] - mb1);
    }
    for (int q = 0; q < 4 * n; ++q) Sf[q] = static_cast<float>(pb.Ss[q]);
    for (int q = 0; q < n; ++q) {
        const double* S = pb.Ss + 4 * q;
        int bad = !(S[1] == S[2]) || !(S[0] > 0.0);
        double l00 = 0, l10 = 0, l11 = 0;
        if (!bad) {
            l00 = std::sqrt(S[0]);
            l10 = S[2] / l00;
            const double dd = S[3] - l10 * l10;
            bad = !(dd > 0.0);
            if (!bad) l11 = std::sqrt(dd);
        }
        Lf[3 * q] = static_cast<float>(l00);
        Lf[3 * q + 1] = static_cast<float>(l10);
        Lf[3 * q + 2] = static_cast<float>(l11);
        C[q] = static_cast<uint8_t>(pb.c0[q] | (pb.c1[q] << 2) | (bad ? 16 : 0));
    }
    P.Pd = reinterpret_cast<const double*>(db + oPd);
    P.Pf = reinterpret_cast<const float*>(db + oPf);
    P.md = reinterpret_cast<const double*>(db + oMd);
    P.mf = reinterpret_cast<const float*>(db + oMf);
    P.dmf = reinterpret_cast<const float*>(db + oDm);
    P.Ss = reinterpret_cast<const float*>(db + oSs);
    P.Ssd = reinterpret_cast<const double*>(db + oSd);
    P.Lc = reinterpret_cast<const float*>(db + oL);
    P.c01 = reinterpret_cast<const uint8_t*>(db + oC);
    P.n = n;
    P.floorf_ = static_cast<float>(pb.floor);
    P.floord = pb.floor;
    P.mb0 = mb0;
    P.mb1 = mb1;
}

void print_prepare(Job& j) {
    j.npx = 0;
    j.nmax = 0;
    for (int s = 0; s < j.ns; ++s) {
        j.npx = std::max(j.npx, j.poff[s] + j.pn[s]);
        j.nmax = std::max(j.nmax, j.pn[s]);
    }
    j.srch.resize(j.ns);
    for (int s = 0; s < j.ns; ++s) {
        std::vector<int> lv, tk;
        plan_rec(0, j.pn[s], lv, tk);
        if (lv.size() / 2 > 64) throw std::runtime_error("gsc cuda: print search of more than 64 pairwise leaves");
        j.srch[s] = PrSearch{j.pn[s], j.poff[s], static_cast<int>(j.plans.size()), j.saa[s]};
        j.plans.push_back(static_cast<int>(lv.size() / 2));
        j.plans.insert(j.plans.end(), lv.begin(), lv.end());
        j.plans.push_back(static_cast<int>(tk.size()));
        j.plans.insert(j.plans.end(), tk.begin(), tk.end());
    }
    if (2 * 4 * size_t(j.nmax) > 48 * 1024) throw std::runtime_error("gsc cuda: print search larger than the shared-memory block");
}

// one round: every job in js, one H2D, the launches, one D2H, one sync
void run_round(std::vector<Job*>& js) {
    Ctx& c = need();
    WS& w = ws();
    // layout: [inputs: problems, ProbDev[], BlkMap sup[], BlkMap ref[], per-job inputs][outputs: per-job outputs, counters]
    std::vector<Job*> sup, ref, pr;
    for (Job* j : js) {
        if (j->kind == J_SUP) sup.push_back(j);
        else if (j->kind == J_REF) ref.push_back(j);
        else pr.push_back(j);
    }
    size_t o = 0;
    std::vector<ProbDev> probs;
    for (Job* j : js) {
        if (j->kind == J_PRINT) continue;
        j->pidx = static_cast<int>(probs.size());
        probs.emplace_back();
        j->oProb = o;
        o += prob_bytes(j->pb.n);
    }
    const size_t oPs = o;
    o = al(o + sizeof(ProbDev) * probs.size());
    int nsb = 0, nrb = 0;
    for (Job* j : sup) {
        j->first = nsb;
        nsb += j->n;
    }
    for (Job* j : ref) {
        j->first = nrb;
        nrb += j->n;
    }
    const size_t oBs = o;
    o = al(o + sizeof(BlkMap) * size_t(nsb));
    const size_t oBr = o;
    o = al(o + sizeof(BlkMap) * size_t(nrb));
    const size_t oRs = o;                       // all supports hypotheses, then all refine starts (R9, t3)
    o = al(o + 72 * size_t(nsb));
    const size_t oTs = o;
    o = al(o + 24 * size_t(nsb));
    const size_t oRr = o;
    o = al(o + 72 * size_t(nrb));
    const size_t oTr = o;
    o = al(o + 24 * size_t(nrb));
    for (Job* j : pr) {
        j->oIn = o;
        const size_t np = size_t(j->npx);
        o = al(o + sizeof(PrSearch) * size_t(j->ns));
        o = al(o + 4 * j->plans.size());
        o = al(o + 4 * np);      // A
        o = al(o + 4 * np);      // xf
        o = al(o + 4 * np);      // yf
        o = al(o + 8 * np);      // xd
        o = al(o + 8 * np);      // yd
        o = al(o + 8 * size_t(j->ng));
    }
    const size_t oOut = o;                      // outputs (and the counters, zeroed by the H2D)
    const size_t oSup = o;
    o = al(o + 8 * size_t(nsb));
    const size_t oErr = o;
    o = al(o + 4 * size_t(nsb));
    const size_t oFl = o;
    o = al(o + size_t(nsb));
    const size_t oNex = o;
    o = al(o + 8 * sup.size());
    const size_t oRo = o;
    o = al(o + sizeof(RefRes) * size_t(nrb));
    for (Job* j : pr) {
        j->oOut = o;
        o = al(o + 8 * size_t(j->ns) * j->ng * j->ng);
        j->oCnt = o;
        o = al(o + 8);
    }
    const size_t tot = o;
    w.work_h.ensure(tot);
    w.work_d.ensure(tot);
    char* h = w.work_h.h;
    char* d = w.work_d.d;
    for (Job* j : js)
        if (j->kind != J_PRINT) pack_problem(j->pb, h, d, j->oProb, probs[j->pidx]);
    std::memcpy(h + oPs, probs.data(), sizeof(ProbDev) * probs.size());
    BlkMap* bs = reinterpret_cast<BlkMap*>(h + oBs);
    for (size_t k = 0; k < sup.size(); ++k) {
        Job* j = sup[k];
        for (int i = 0; i < j->n; ++i) bs[j->first + i] = BlkMap{j->pidx, static_cast<int>(k), 0, 0.0f};
        std::memcpy(h + oRs + 72 * size_t(j->first), j->R9, 72 * size_t(j->n));
        std::memcpy(h + oTs + 24 * size_t(j->first), j->t3, 24 * size_t(j->n));
    }
    BlkMap* br = reinterpret_cast<BlkMap*>(h + oBr);
    for (Job* j : ref) {
        for (int i = 0; i < j->n; ++i) br[j->first + i] = BlkMap{j->pidx, 0, j->iters, static_cast<float>(j->c2)};
        std::memcpy(h + oRr + 72 * size_t(j->first), j->R9, 72 * size_t(j->n));
        std::memcpy(h + oTr + 24 * size_t(j->first), j->t3, 24 * size_t(j->n));
    }
    for (Job* j : pr) {
        size_t q = j->oIn;
        const size_t np = size_t(j->npx);
        std::memcpy(h + q, j->srch.data(), sizeof(PrSearch) * size_t(j->ns));
        q = al(q + sizeof(PrSearch) * size_t(j->ns));
        std::memcpy(h + q, j->plans.data(), 4 * j->plans.size());
        q = al(q + 4 * j->plans.size());
        std::memcpy(h + q, j->A, 4 * np);
        q = al(q + 4 * np);
        float* xf = reinterpret_cast<float*>(h + q);
        q = al(q + 4 * np);
        float* yf = reinterpret_cast<float*>(h + q);
        q = al(q + 4 * np);
        for (size_t k = 0; k < np; ++k) {
            xf[k] = static_cast<float>(j->xsd[k]);
            yf[k] = static_cast<float>(j->ysd[k]);
        }
        std::memcpy(h + q, j->xsd, 8 * np);
        q = al(q + 8 * np);
        std::memcpy(h + q, j->ysd, 8 * np);
        q = al(q + 8 * np);
        std::memcpy(h + q, j->grid, 8 * size_t(j->ng));
        std::memset(h + j->oCnt, 0, 8);
    }
    std::memset(h + oNex, 0, 8 * sup.size());
    // the print template (once per key)
    for (Job* j : pr) {
        const PrintTex& T = *j->T;
        if (w.tex_key != T.key || w.tex_w != T.w || w.tex_h != T.h || !w.tex_d.d) {
            w.tex_d.ensure(4 * size_t(T.w) * T.h);
            ck(cudaMemcpyAsync(w.tex_d.d, T.tex, 4 * size_t(T.w) * T.h, cudaMemcpyHostToDevice, c.stream), "upload template");
            w.tex_key = T.key;
            w.tex_w = T.w;
            w.tex_h = T.h;
        }
    }
    ck(cudaMemcpyAsync(d, h, oOut, cudaMemcpyHostToDevice, c.stream), "upload round");
    if (!pr.empty()) {       // the print counters live in the output region
        for (Job* j : pr) ck(cudaMemcpyAsync(d + j->oCnt, h + j->oCnt, 8, cudaMemcpyHostToDevice, c.stream), "upload print counter");
    }
    if (!sup.empty()) ck(cudaMemcpyAsync(d + oNex, h + oNex, 8 * sup.size(), cudaMemcpyHostToDevice, c.stream), "upload counters");
    const ProbDev* Ps = reinterpret_cast<const ProbDev*>(d + oPs);
    if (nsb > 0) {
        k_supports<<<nsb, NT, 0, c.stream>>>(Ps, reinterpret_cast<const BlkMap*>(d + oBs), reinterpret_cast<const double*>(d + oRs),
                                             reinterpret_cast<const double*>(d + oTs), reinterpret_cast<double*>(d + oSup),
                                             reinterpret_cast<float*>(d + oErr), reinterpret_cast<uint8_t*>(d + oFl),
                                             reinterpret_cast<unsigned long long*>(d + oNex));
        ck(cudaGetLastError(), "k_supports");
    }
    if (nrb > 0) {
        k_refines<<<nrb, NT, 0, c.stream>>>(Ps, reinterpret_cast<const BlkMap*>(d + oBr), reinterpret_cast<const double*>(d + oRr),
                                            reinterpret_cast<const double*>(d + oTr), reinterpret_cast<RefRes*>(d + oRo));
        ck(cudaGetLastError(), "k_refines");
    }
    for (Job* j : pr) {
        size_t q = j->oIn;
        const size_t np = size_t(j->npx);
        const PrSearch* S = reinterpret_cast<const PrSearch*>(d + q);
        q = al(q + sizeof(PrSearch) * size_t(j->ns));
        const int* plans = reinterpret_cast<const int*>(d + q);
        q = al(q + 4 * j->plans.size());
        const float* A = reinterpret_cast<const float*>(d + q);
        q = al(q + 4 * np);
        const float* xf = reinterpret_cast<const float*>(d + q);
        q = al(q + 4 * np);
        const float* yf = reinterpret_cast<const float*>(d + q);
        q = al(q + 4 * np);
        const double* xd = reinterpret_cast<const double*>(d + q);
        q = al(q + 8 * np);
        const double* yd = reinterpret_cast<const double*>(d + q);
        q = al(q + 8 * np);
        const double* grid = reinterpret_cast<const double*>(d + q);
        const int nreg = j->ns * j->ng * j->ng;
        k_print<<<nreg, NT, 2 * 4 * size_t(j->nmax), c.stream>>>(reinterpret_cast<const float*>(w.tex_d.d), j->T->w, j->T->h, j->T->mpp, S, plans,
                                                                 A, xf, yf, xd, yd, grid, j->ng, reinterpret_cast<double*>(d + j->oOut),
                                                                 reinterpret_cast<unsigned long long*>(d + j->oCnt));
        ck(cudaGetLastError(), "k_print");
    }
    ck(cudaMemcpyAsync(h + oOut, d + oOut, tot - oOut, cudaMemcpyDeviceToHost, c.stream), "download round");
    w.wait();
    for (size_t k = 0; k < sup.size(); ++k) {
        Job* j = sup[k];
        std::memcpy(j->sup, h + oSup + 8 * size_t(j->first), 8 * size_t(j->n));
        std::memcpy(j->err, h + oErr + 4 * size_t(j->first), 4 * size_t(j->n));
        std::memcpy(j->flag, h + oFl + size_t(j->first), size_t(j->n));
        if (j->n_exact) {
            unsigned long long ne;
            std::memcpy(&ne, h + oNex + 8 * k, 8);
            *j->n_exact += static_cast<long long>(ne);
        }
    }
    for (Job* j : ref) std::memcpy(j->out, h + oRo + sizeof(RefRes) * size_t(j->first), sizeof(RefRes) * size_t(j->n));
    for (Job* j : pr) {
        std::memcpy(j->score, h + j->oOut, 8 * size_t(j->ns) * j->ng * j->ng);
        unsigned long long nf;
        std::memcpy(&nf, h + j->oCnt, 8);
        if (j->n_px_fp64) *j->n_px_fp64 += static_cast<long long>(nf);
    }
}

void submit(Job& job) {
    need();
    Batcher& B = batcher();
    std::unique_lock<std::mutex> lk(B.m);
    B.q.push_back(&job);
    B.cv.notify_all();
    while (!job.done) {
        if (!B.busy) {
            B.busy = true;
            const long long gu = gather_us();
            if (gu > 0) {
                const auto dl = std::chrono::steady_clock::now() + std::chrono::microseconds(gu);
                while (static_cast<int>(B.q.size()) < B.active && B.cv.wait_until(lk, dl) != std::cv_status::timeout) {
                }
            }
            std::vector<Job*> js(B.q.begin(), B.q.end());
            B.q.clear();
            lk.unlock();
            std::exception_ptr ex;
            try {
                run_round(js);
            } catch (...) {
                ex = std::current_exception();
            }
            lk.lock();
            for (Job* j : js) {
                j->ex = ex;
                j->done = true;
            }
            ++B.rounds;
            B.jobs += static_cast<long long>(js.size());
            B.busy = false;
            B.cv.notify_all();
        } else {
            B.cv.wait(lk);
        }
    }
    lk.unlock();
    if (job.ex) std::rethrow_exception(job.ex);
}

}  // namespace

void participant(bool enter) {
    static thread_local int depth = 0;
    Batcher& B = batcher();
    if (enter) {
        if (depth++ > 0) return;
    } else {
        if (--depth > 0) return;
    }
    std::lock_guard<std::mutex> lk(B.m);
    B.active += enter ? 1 : -1;
    B.cv.notify_all();
}

void batch_counts(long long* rounds, long long* jobs) {
    Batcher& B = batcher();
    std::lock_guard<std::mutex> lk(B.m);
    if (rounds) *rounds = B.rounds;
    if (jobs) *jobs = B.jobs;
}

void supports(const ProbHost& pb, int nh, const double* R9, const double* t3, double* sup, float* err, uint8_t* flag, long long* n_exact) {
    if (nh <= 0) return;
    Job j;
    j.kind = J_SUP;
    j.pb = pb;
    j.n = nh;
    j.R9 = R9;
    j.t3 = t3;
    j.sup = sup;
    j.err = err;
    j.flag = flag;
    j.n_exact = n_exact;
    submit(j);
}

void refines(const ProbHost& pb, int nr, const double* R9, const double* t3, int iters, double c2, RefRes* out) {
    if (nr <= 0) return;
    Job j;
    j.kind = J_REF;
    j.pb = pb;
    j.n = nr;
    j.R9 = R9;
    j.t3 = t3;
    j.iters = iters;
    j.c2 = c2;
    j.out = out;
    submit(j);
}

void print_regs(const PrintTex& T, int ns, const int* n, const int* off, const float* A, const float* saa, const double* xsd,
                const double* ysd, int ng, const double* grid, double* score, long long* n_px_fp64) {
    if (ns <= 0) return;
    Job j;
    j.kind = J_PRINT;
    j.T = &T;
    j.ns = ns;
    j.pn = n;
    j.poff = off;
    j.A = A;
    j.saa = saa;
    j.xsd = xsd;
    j.ysd = ysd;
    j.ng = ng;
    j.grid = grid;
    j.score = score;
    j.n_px_fp64 = n_px_fp64;
    print_prepare(j);            // its own errors (a search too large) stay this caller's, not the round's
    submit(j);
}

void set_gather_us(long long us) { g_gather_us.store(us); }

}  // namespace cu
}  // namespace gsc
