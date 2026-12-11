// gsc_cu.hpp -- the GSC core's CUDA kernels behind a plain-type interface ("GPU proposes, CPU certifies"). No Eigen, no CUDA types: the
// g++ side (native/gsc/gsc_cuda_path.cpp) converts the core's Problems and poses, nvcc compiles gsc_cuda.cu, and gsc_cuda_stub.cpp is the
// same interface where there is no nvcc (compiled() false, every call throws).
//
// What the GPU computes and what the CPU does with it (gsc_cuda_path.cpp):
//   supports     the MSAC support of every RANSAC hypothesis on its problem, FP32, each with an a-priori error bound; the CPU recomputes in
//                FP64 every hypothesis whose interval overlaps another's, so numpy's argsort order is the FP64 order exactly
//   refines      Cauchy IRLS / LM refines from given starts, one block each: FP32 iterations with every step-accept decision certified by
//                a margin, FP64-residual polish iterations once a margin is unclear; the pose is used only for discrete decisions (with
//                a pose bound); every refine whose result is kept / published is recomputed on the CPU exactly as the CPU path does
//   print_regs   the E2f print scorer's registrations (one block each): float32 sums in numpy's pairwise order (bit-exact), texel
//                indices in FP32 with an error bound and FP64 for the pixels inside it -- the scores are the CPU path's bit for bit
// One stream (process-wide); calls from any thread are batched into rounds (see batch_counts); blocking-sync events (no busy-waiting).
#pragma once

#include <cstdint>
#include <string>

namespace gsc {
namespace cu {

bool compiled();                       // built with nvcc (gsc_cuda.cu) rather than the stub
bool device_ok(std::string* why);      // a usable CUDA device (the first call initializes the context)
std::string device_info();

// the batcher (gsc_cuda.cu): calls from all threads are served in rounds -- one host-to-device copy, one launch per kernel kind
// (per print job), one device-to-host copy and one sync per round; rounds and jobs so far (process-wide)
void batch_counts(long long* rounds, long long* jobs);
// a thread entering (true) / leaving (false) a stretch in which it submits GPU jobs back to back. A round's leader gathers: it waits
// (up to gather_us: set_gather_us, default 0 = no wait) until every such thread has a job queued, so concurrent groups share a
// round. Only the timing of rounds changes, never a result.
void participant(bool enter);
void set_gather_us(long long us);      // the batcher leader's wait for the other participants (gsc::Options::cuda_gather_us, default 0)

struct ProbHost {                      // one Problem's cells (gsc.hpp Problem layout)
    int n = 0;
    const double* P = nullptr;         // 3n object points
    const double* m = nullptr;         // 2n normalized rays
    const double* Ss = nullptr;        // 4n coordinate covariance (row-major 2 x 2)
    const uint8_t* c0 = nullptr;       // n: the two columns of R the cell's tangent basis picks
    const uint8_t* c1 = nullptr;
    double floor = 0.0;
};

// flags (supports and refines)
constexpr int F_NEAR_BAD = 1;          // a cell's depth within the error bound of the 0.1 m 'behind' threshold
constexpr int F_NONFINITE = 2;         // a non-finite value (the CPU's NaN / inf path is not reproduced)
constexpr int F_TINY_PIVOT = 4;        // the damped system had a (relatively) tiny LU pivot (the CPU may raise LinAlgError)

// MSAC: sup[h] with |sup - support_of (FP64)| <= err[h] unless flag[h] != 0 (FP32 cell terms, cells inside their bound in the CPU's FP64;
// n_exact counts those). R9: row-major rotations, t3: translations.
void supports(const ProbHost& pb, int nh, const double* R9, const double* t3, double* sup, float* err, uint8_t* flag, long long* n_exact);

// LM refines
constexpr int STOP_STEP = 0, STOP_NOIMP = 1, STOP_MAXIT = 2;
struct RefRes {
    double R[9];                       // row-major
    double t[3];
    int iters = 0;                     // outer iterations (as Sol::iters)
    int polish = 0;                    // of which in the FP64-residual polish mode
    int stop = 0;                      // STOP_*
    int flags = 0;                     // F_*
    float last_step = 0;               // |step| of the last iteration
    float last_acc = 0;                // |step| of the last accepted step
};
void refines(const ProbHost& pb, int nr, const double* R9, const double* t3, int iters, double c2, RefRes* out);

// E2f print registrations. One search s: n[s] pixels at off[s] in A / xsd / ysd (the centred picture side A = a - mean(a) and its
// saa[s] = sum(A * A), both as the CPU computes them; xsd = xs - dx, ysd = ys - dy in FP64); every (ox, oy) of grid x grid is one
// registration: score[s * ng * ng + ix * ng + iy] = corr_c(A, pred((xsd - grid[ix]), (ysd - grid[iy]))) as gsc_print.cpp computes it.
struct PrintTex {                      // the template (uploaded once per key)
    const float* tex = nullptr;
    int w = 0, h = 0;
    double mpp = 0;
    uint64_t key = 0;
};
void print_regs(const PrintTex& T, int nsearch, const int* n, const int* off, const float* A, const float* saa, const double* xsd,
                const double* ysd, int ng, const double* grid, double* score, long long* n_px_fp64);

}  // namespace cu
}  // namespace gsc
