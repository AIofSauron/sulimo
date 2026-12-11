// gsc_cuda.hpp -- the core's CUDA path, CPU side ("GPU proposes, CPU certifies"): the run-time switch, the GPU wrappers in the core's types,
// the certified decisions and the work counters. The kernels are native/gsc/cuda (gsc_cu.hpp); a build without nvcc links the stub and
// cuda_active() is always false, so the CPU path is the only path.
//
// The contract: with the switch on, every output of the core is the CPU path's, bit for bit.
//   - MSAC: FP32 supports with an error bound each; every hypothesis whose interval overlaps another's (or that the GPU flags) is
//     recomputed in FP64 on the CPU, so numpy's argsort of the supports is the FP64 one (a comparison sort decided by the same comparisons).
//   - refines: a GPU result is a proposal used only for discrete decisions (distinct / duplicate), each taken with the GPU pose's error
//     radius (cuda_pose_radius); a decision inside the radius recomputes the refine on the CPU. Every refine whose result is kept or
//     published (stage-1 solutions, E2h seeded alternatives) is recomputed on the CPU exactly as the CPU path computes it.
//   - print registrations: bit-exact on the GPU (gsc_cu.hpp).
// Everything else (IPPE, the joint and E2g refines, c_frame, rings, R0', the decisions) runs on the CPU as before.
#pragma once

#include <atomic>
#include <string>
#include <vector>

#include "gsc.hpp"

namespace gsc {

bool cuda_compiled();
bool cuda_device_ok(std::string* why);
bool cuda_active();                 // switched on (set_cuda(true); off by default) and a usable device
bool set_cuda(bool on);             // returns cuda_active()
bool cuda_check();                  // Options::cuda_check (gsc_options.hpp): also compute the CPU's values and record the GPU's distance to them (stats only)

struct CudaStats {
    std::atomic<long long> launches{0}, gpu_ns{0};
    std::atomic<long long> sup_launch{0}, sup_ns{0}, ref_launch{0}, ref_ns{0}, pr_launch{0}, pr_ns{0};   // per kernel (wall, launch to sync)
    std::atomic<long long> sup_n{0}, sup_cpu{0}, sup_flag{0};                     // hypotheses; recomputed on the CPU; of which GPU-flagged
    std::atomic<long long> sup_cells{0}, sup_cells_fp64{0};                       // cell terms; of which in FP64 on the GPU
    std::atomic<long long> ref_gpu{0}, ref_uncert{0}, ref_wide{0};                // GPU refines; not certified; certified with the wide radius
    std::atomic<long long> ref_cpu_out{0}, ref_cpu_dec{0}, ref_cpu_nogpu{0};      // CPU refines: kept / published; for a decision; never on the GPU
    std::atomic<long long> s1_gpu{0}, s1_cpu{0}, e2h_gpu{0}, e2h_cpu{0};          // per stage
    std::atomic<long long> dec_n{0}, dec_unsure{0};                               // certified pose decisions; inside the radius
    std::atomic<long long> print_reg{0}, print_px{0}, print_px_fp64{0};           // registrations, pixel evaluations, of which in FP64
    std::atomic<long long> chk_ref{0}, chk_ref_viol{0}, chk_sup{0}, chk_sup_viol{0};
    std::atomic<long long> chk_rot_ppm{0}, chk_t_ppm{0}, chk_sup_ppm{0};         // max (GPU - CPU) / radius x 1e6
    std::atomic<long long> polish_iters{0}, gpu_iters{0};
    std::atomic<long long> rounds0{0}, jobs0{0};                                   // the batcher's counts at the last reset
    void reset();
};
CudaStats& cuda_stats();

// the error radius of a certified GPU refine against the CPU's refine from the same start (rotation rad, translation m)
// a stretch of GPU submissions (cu::participant): the batcher's leader may wait for the threads inside one to submit
int cuda_wave();          // stage-1 speculation per GPU wave (Options::cuda_wave, default 16): rounds vs GPU work, never a result

struct CudaSection {
    bool on = false;
    CudaSection();
    ~CudaSection() { leave(); }
    void leave();
};

void cuda_pose_radius(const Vec3& t, double& er, double& et, bool wide);

struct GRef {                       // a GPU refine as the CPU's decisions see it
    bool have = false, cert = false;
    Mat3 R = Mat3::Identity();
    Vec3 t = Vec3::Zero();
    double er = 0, et = 0;          // error radius (0: an exact CPU result)
    int iters = 0, polish = 0, stop = 0, flags = 0;
    double last_step = 0, last_acc = 0;
};

// MSAC supports of (Rs, ts) on pb, certified: every value exactly the CPU's support_of, or an FP32 value whose interval overlaps no other
// hypothesis' (sup), exact[h] = 1 where the CPU computed it. Throws on a CUDA failure.
void cuda_supports_certified(const Problem& pb, const std::vector<Mat3>& Rs, const std::vector<Vec3>& ts, std::vector<double>& sup,
                             std::vector<uint8_t>& exact);
// diagnostics: the raw GPU supports (FP32 value, bound, flag) of nh row-major poses
void cuda_supports_raw(const Problem& pb, int nh, const double* R9, const double* t3, std::vector<double>& sup, std::vector<double>& err,
                       std::vector<uint8_t>& flag);
// GPU refines from (R0[i], t0[i]) on pb; certified per the flags and convergence (GRef::cert)
std::vector<GRef> cuda_refines(const Problem& pb, const std::vector<Mat3>& R0, const std::vector<Vec3>& t0, int iters = 25, double c2 = 9.0);
// CHECK mode: the GPU result against the CPU's (records the distance / radius; never changes a result)
void cuda_check_refine(const GRef& g, const Sol& cpu);

// tri-state decisions on poses with error radii: 1 / 0, or -1 when the radii straddle a threshold
int distinct_cert(const Mat3& R1, const Vec3& t1, double er1, double et1, const Mat3& R2, const Vec3& t2, double er2, double et2);     // pose_dist
int distinct_ev_cert(const Mat3& R1, const Vec3& t1, double er1, double et1, const Mat3& R2, const Vec3& t2, double er2, double et2);  // ev_dist

// shared with the CPU path (gsc_solver.cpp)
void pose_dist_deg(const Mat3& R1, const Vec3& t1, const Mat3& R2, const Vec3& t2, double& dc, double& da);
void solve_finish(SolveOut& o);     // best / s2 / runner / margin of a solve whose refines and sols are final
SolveOut solve_cuda(const Problem& pb, const std::vector<std::array<int, 4>>* picks, Rng* rng, int n_draw, int n_refine);

}  // namespace gsc
