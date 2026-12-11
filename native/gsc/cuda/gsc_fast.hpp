// gsc_fast.hpp -- the GSC core's real-time GPU path (2026-11-09): plain FP32 kernels, no certification, no FP64 on the device.
//   ippe_supports  one thread per RANSAC draw: the 4-point planar homography and IPPE's two poses (Collins & Bartoli), then one block per
//                  pose: its MSAC support
//   refines        one block per Cauchy IRLS / LM refine, a bounded iteration count; the perturbation is about the GATE's origin (R <- exp(w) R,
//                  t <- t + dt: well conditioned in FP32), the final information H returned in that parameterization (the caller maps
//                  it to the camera-origin one the decision layer reads)
//   print_regs     one block per E2f print registration: the correlation of the picture's print channel with the template shifted
// Every call runs on the calling thread's own CUDA stream: one H2D, its launches, one D2H, one stream sync. No Eigen, no CUDA types:
// nvcc compiles gsc_fast.cu; gsc_fast_stub.cpp is the same interface without nvcc (compiled() false, every call throws).
#pragma once

#include <cstdint>
#include <string>

namespace gsc {
namespace fast {

bool compiled();
bool device_ok(std::string* why);

struct Prob {                          // one Problem's cells, FP32 (gsc.hpp Problem layout)
    int n = 0;
    const float* P = nullptr;          // 3n object points
    const float* m = nullptr;          // 2n normalized rays
    const float* Ss = nullptr;         // 4n coordinate covariance (row-major 2 x 2)
    const uint8_t* c0 = nullptr;       // n: the two columns of R the cell's tangent basis picks
    const uint8_t* c1 = nullptr;
    float floor = 0.0f;
};

// Preemptive supports (Nister 2003, 'Preemptive RANSAC'): every pose scored on every stride-th cell first, the full support only for
// the best `top` of those. Used when stride > 1 (lowered until >= kPreMinCells cells are scored), top > 0 and there are more than
// `top` poses (and <= kPreMaxHyp).
struct Preempt {
    int stride = 0;
    int top = 0;
};
constexpr int kPreMinCells = 64;
constexpr int kPreMaxHyp = 4096;
constexpr int kPrintMinPx = 256;        // a preemptive registration reads at least this many of its search's pixels          // k_top's shared memory: 8 bytes a pose, rounded up to a power of two

// IPPE of each 4-cell pick (object x, y with z = 0; z0 = the mean P.z of the pick moves t along R's normal, as gsc_solver.ransac does),
// then each pose's MSAC support on all cells. Outputs 2 slots a pick: R9 (row-major), t3, ok (0: degenerate / non-finite), sup.
// With pre (preemptive): sup is the full support where full[h] = 1 and the subset's estimate (scaled to n cells) elsewhere.
void ippe_supports(const Prob& pb, int npick, const int* picks4, float* R9, float* t3, uint8_t* ok, float* sup, const Preempt* pre = nullptr,
                   uint8_t* full = nullptr);

// MSAC supports of nh given poses
void supports(const Prob& pb, int nh, const float* R9, const float* t3, float* sup);

constexpr int F_SINGULAR = 1;          // the damped 6 x 6 system was not positive definite (the CPU's LinAlgError)
constexpr int F_NONFINITE = 2;
struct RefOut {
    float R[9];                        // row-major
    float t[3];
    float cost = 0, support = 0;
    int n_in = 0, iters = 0, flags = 0;
    float Hc[36];                      // information at the end, gate-origin parameterization (w, dt): row-major 6 x 6
};
// nr refines from (R9[i], t3[i]); d2 (nr x n, may be null): every cell's Mahalanobis d2 at the end
void refines(const Prob& pb, int nr, const float* R9, const float* t3, int iters, float c2, RefOut* out, float* d2);

// ippe_supports (the same outputs), then on the device the refine candidates and their refines, in ONE round trip (2026-11-10):
// the fully supported poses (the preemptive top, or every pose without preemption; at most kCandPool) by support (ties to the lower
// slot), each distinct (10 cm / 3 deg, FP32) from every earlier candidate, at most cmax. cand[0..cmax): the candidates' slots, then
// -1, or -2 where the pool ran out with subset-estimated poses left; out[j], d2 (cmax x n): the refine of candidate j (as refines()
// from (R9, t3)[cand[j]]). The caller checks the candidates against its own (exact order and FP64 distances, every kept pose) and
// refines its own where a start differs. Returns false (and does nothing) where the pool would exceed kCandPool or cmax kMaxCand.
constexpr int kCandPool = 64;          // k_cands: one warp, two poses a lane
constexpr int kMaxCand = 32;
bool solve_round(const Prob& pb, int npick, const int* picks4, float* R9, float* t3, uint8_t* ok, float* sup, const Preempt* pre,
                 uint8_t* full, int cmax, int iters, float c2, int* cand, RefOut* out, float* d2);

struct PrintTex {
    const float* tex = nullptr;
    int w = 0, h = 0;
    float mpp = 0;
    uint64_t key = 0;                  // uploaded once per key (per thread)
};
// ns searches; search s: n[s] pixels at off[s] in A (centred picture side), xsd / ysd (face-plane coordinates minus the alias shift);
// score[s * ng * ng + ix * ng + iy] = corr(A, template at (xsd - grid[ix], ysd - grid[iy]))
// With pre (preemptive: pre.stride > 1, pre.top < ng * ng): every shift is first correlated on every stride-th pixel, the full
// correlation only for each search's best `top` of those; score is the full correlation where full = 1, the estimate elsewhere.
void print_regs(const PrintTex& T, int ns, const int* n, const int* off, const float* A, const float* xsd, const float* ysd, int ng,
                const float* grid, float* score, const Preempt* pre = nullptr, uint8_t* full = nullptr);

struct Stats {                         // process-wide, since the last reset
    long long calls = 0, launches = 0, syncs = 0, bytes_h2d = 0, bytes_d2h = 0;
    long long ns_ippe = 0, ns_sup = 0, ns_ref = 0, ns_print = 0;     // wall, submit to sync
    long long gns_ippe = 0, gns_sup = 0, gns_ref = 0, gns_print = 0; // the kernels alone (CUDA events after the H2D, after the last launch)
    long long n_pick = 0, n_hyp = 0, n_ref = 0, n_ref_iter = 0, n_reg = 0;
    long long c_ippe = 0, c_sup = 0, c_ref = 0, c_print = 0;           // calls of each kind (blocks a launch = n_* / c_*)
    long long mx_hyp = 0, mx_ref = 0, mx_reg = 0;                       // the largest grid of k_sup, k_refine, k_print
    long long n_sup_full = 0;                                           // full supports computed (n_hyp without preemption)
    long long cells_sup = 0, cells_pre = 0;                             // cell evaluations: full supports, preemptive subsets
    long long px_reg = 0, px_pre = 0;                                   // pixel evaluations: full registrations, preemptive ones
    long long c_solve = 0;                                              // solve_round calls (each also counts as one c_ippe, one c_ref)
    long long gns_cand = 0;                                             // solve_round: the candidates kernel (inside gns_ref)
};
Stats stats();
void reset_stats();

// run-time switches (gsc::set_options, gsc_options.hpp; environment variables until 2026-11-11)
void set_ref_sub(int stride, int last);     // the refine's subset phase (default 1, 2: off)
// The process's green context (diagnostics only, 2026-11-11): set_green_sms(N) (N > 0; 0: off, the default) asks for ONE CUDA green
// context of N SMs for the whole process (an Orin-like SM count on a big GPU), from the caller's parameter (gsc::Options::green_sms:
// gsc_node / ml_gsc_node gsc_green_sms:=, mode_probe / ml_gsc_bench --gsc-green-sms); call it before any CUDA work. green_bind() makes
// it current on the calling thread (false, and nothing done, when off); every thread that does CUDA work calls it first. The solver's
// own threads do (at their stream's creation), so the nets and the solver share the one context. green_sm_count(): its SMs (0 when off
// or not made yet). Asking again with another N once the context is made is an error.
void set_green_sms(int n);
bool green_bind();
int green_sm_count();

}  // namespace fast
}  // namespace gsc
