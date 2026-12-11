// gsc_fastpath.hpp -- the core's real-time path (2026-11-09), CPU side: the switch and the stages that use native/gsc/cuda/gsc_fast.hpp.
//
// With the switch on (set_fast(true), and a usable device), the core's numerics change; its stages and decisions do not:
//   solve        the RANSAC draws as before (numpy's, from the chain's seeds); each draw's IPPE poses and their MSAC supports on the
//                GPU (FP32, one call; preemptive by default: every pose scored on 1/8 of the cells, the full support for the best 64 of
//                those, Options::fast_preempt = stride, top; a stride <= 1: every pose's full support); then the refines of the best-supported starts that are mutually distinct (at most 1 + 2 n_refine,
//                one GPU call) and the CPU path's serial loop over them (distinct starts, distinct results, <= n_refine solutions,
//                <= 2 n_refine tries). The CPU loop asked for each refine in turn; here a candidate whose start lies within 10 cm / 3 deg of
//                an EARLIER candidate's start is not refined (the CPU loop would refine it if that earlier one moved away).
//                set_fast_solve1(true) (opt-in, 2026-11-10; node param gsc_fast_solve1): a preemptive solve's poses, supports, candidates and refines in ONE GPU
//                call (fast::solve_round: the candidates picked on the device too); the host still computes its own candidates and
//                refines those in a second call wherever a start differs, so the output is the two-call path's.
//                set_fast_ncand(k) (opt-in, changes the output; node param gsc_fast_ncand): at most k candidates (7 passes the bar).
//   refine      one GPU call (FP32 LM, gate-origin perturbation, <= iters iterations); refine_many: many starts in one call
//   E2g / E2h    the reference refine and the IPPE twins in one call, every E2h seed in one call; c_frame by the direct
//                autocorrelation (the FFT's result, without the FFT)
//   E2f print    every registration of a hypothesis in one GPU call (FP32 sums, one pass); preemptive by default: every shift
//                correlated on 1/4 of the pixels, the full correlation for each search's best 16 shifts, each search's maximum
//                taken over those (Options::fast_print_pre = stride, top; a stride <= 1: every shift's full correlation)
// No result is recomputed on the CPU and nothing is certified: accuracy is judged on the chain's output (tools/amodal_corners/gsc/rt).
#pragma once

#include <vector>

#include "cuda/gsc_fast.hpp"
#include "gsc.hpp"

namespace gsc {

bool fast_compiled();
bool fast_active();
bool set_fast(bool on);            // returns fast_active()
// the two opt-in solver switches (lever 3; set before the first solve, process-wide; no environment variable):
void set_fast_solve1(bool on);     // one GPU call a preemptive solve (bit-identical); default off
void set_fast_ncand(int k);        // at most k refine candidates a solve (changes the output); k <= 0: off (1 + 2 n_refine), the default
bool fast_solve1();
int fast_ncand();                  // the cap in force, 0 = off

// the GPU refines (fast_active) or the CPU's refine of each start; lin[i] = 1 where the CPU raised LinAlgError (never on the GPU)
std::vector<Sol> refine_many(const Problem& pb, const std::vector<Mat3>& R0, const std::vector<Vec3>& t0, std::vector<uint8_t>* lin,
                             int iters = 25, double c2 = 9.0);
Sol refine_fast(const Problem& pb, const Mat3& R0, const Vec3& t0, int iters, double c2);
SolveOut solve_fast(const Problem& pb, const std::vector<std::array<int, 4>>* picks, Rng* rng, int n_draw, int n_refine);

// gsc_solver.ransac's draws without the IPPE (the same RNG calls in the same order)
std::vector<std::array<int, 4>> ransac_picks(const Problem& pb, Rng* rng, int n_draw);

// resid_corr_inflation by the direct autocorrelation over the lags inside max_lag + 0.5 cells (the same sums as the FFT path)
double resid_corr_direct(const Net& net, const Problem& pb, const Mat3& R, const Vec3& t, int max_lag = 16);

// the GPU path's counts (gsc_fast.hpp Stats), as a flat list for the bindings
struct FastCounts {
    long long calls, launches, syncs, bytes_h2d, bytes_d2h, ns_ippe, ns_sup, ns_ref, ns_print, n_pick, n_hyp, n_ref, n_ref_iter, n_reg;
    long long gns_ippe, gns_sup, gns_ref, gns_print;
    long long c_ippe, c_sup, c_ref, c_print, mx_hyp, mx_ref, mx_reg;
    long long n_sup_full, cells_sup, cells_pre, px_reg, px_pre;
    // preemptive solves; with Options::fast_preempt_check also every pose's full support, and the solves whose refine candidates
    // differ (the sequence, the first one)
    long long pre_solves, pre_check, pre_miss_seq, pre_miss_first;
    // print: with Options::fast_print_check every shift's full correlation too: the searches checked, those whose maximum moved
    long long prp_check, prp_miss;
    // solves in one round trip (fast::solve_round), and those whose device candidates differed from the host's (refined again)
    long long c_solve, solve_miss, gns_cand;
};
// the print preemption's configuration (Options::fast_print_pre), and its check's counts
fast::Preempt print_preempt_cfg();
void note_print_check(long long searches, long long moved);
FastCounts fast_counts();
void fast_reset_counts();

}  // namespace gsc
