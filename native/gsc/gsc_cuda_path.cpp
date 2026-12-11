// gsc_cuda_path.cpp -- the CUDA path's CPU side: the switch, the stats, the certified supports and refines, the certified pose decisions
// (gsc_cuda.hpp). The stage-specific orchestration sits beside each CPU stage: solve_cuda in gsc_solver.cpp, the E2h seeds in
// gsc_evidence.cpp, the print registrations in gsc_print.cpp.
#include <algorithm>
#include <chrono>
#include <map>
#include <string>
#include <cmath>
#include <cstdlib>
#include <mutex>
#include <numeric>
#include <stdexcept>

#include "cuda/gsc_cu.hpp"
#include "gsc_cuda.hpp"
#include "gsc_ev.hpp"
#include "gsc_options.hpp"

namespace gsc {

namespace {

std::atomic<int> g_on{0};           // off until set_cuda(true)

long long now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void atomic_max(std::atomic<long long>& a, long long v) {
    long long c = a.load(std::memory_order_relaxed);
    while (v > c && !a.compare_exchange_weak(c, v, std::memory_order_relaxed)) {
    }
}

cu::ProbHost host_of(const Problem& pb) {
    cu::ProbHost h;
    h.n = pb.n;
    h.P = pb.P.data();
    h.m = pb.m.data();
    h.Ss = pb.Ss.data();
    h.c0 = pb.c0.data();
    h.c1 = pb.c1.data();
    h.floor = pb.floor;
    return h;
}

void pack(const std::vector<Mat3>& Rs, const std::vector<Vec3>& ts, std::vector<double>& R9, std::vector<double>& t3) {
    const size_t n = Rs.size();
    R9.resize(9 * n);
    t3.resize(3 * n);
    for (size_t h = 0; h < n; ++h) {
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) R9[9 * h + 3 * a + b] = Rs[h](a, b);
        for (int a = 0; a < 3; ++a) t3[3 * h + a] = ts[h][a];
    }
}

// a rotation's angle (rad) from R1 R2^T, for the CHECK distances
double rot_angle(const Mat3& R1, const Mat3& R2) {
    const double tr = (R1 * R2.transpose()).trace();
    return std::acos(std::max(-1.0, std::min(1.0, (tr - 1) / 2)));
}

int threshold3(double dc, double da, double ec, double ea) {
    if (dc > 0.10 + ec || da > 3.0 + ea) return 1;
    if (dc <= 0.10 - ec && da <= 3.0 - ea) return 0;
    return -1;
}

}  // namespace

// ------------------------------------------------------------------------------------------------ switch
bool cuda_compiled() { return cu::compiled(); }

bool cuda_device_ok(std::string* why) {
    if (!cu::compiled()) {
        if (why) *why = "built without CUDA";
        return false;
    }
    return cu::device_ok(why);
}

bool cuda_active() {
    return g_on.load(std::memory_order_relaxed) == 1;
}

bool set_cuda(bool on) {
    g_on.store(on && cuda_device_ok(nullptr) ? 1 : 0, std::memory_order_relaxed);
    return cuda_active();
}

bool cuda_check() {
    return options().cuda_check;
}

void CudaStats::reset() {
    for (auto* a : {&launches, &gpu_ns, &sup_launch, &sup_ns, &ref_launch, &ref_ns, &pr_launch, &pr_ns, &sup_n, &sup_cpu, &sup_flag, &sup_cells, &sup_cells_fp64, &ref_gpu, &ref_uncert, &ref_wide, &ref_cpu_out, &ref_cpu_dec, &ref_cpu_nogpu, &s1_gpu,
                    &s1_cpu, &e2h_gpu, &e2h_cpu, &dec_n, &dec_unsure, &print_reg, &print_px, &print_px_fp64, &chk_ref, &chk_ref_viol, &chk_sup,
                    &chk_sup_viol, &chk_rot_ppm, &chk_t_ppm, &chk_sup_ppm, &polish_iters, &gpu_iters})
        a->store(0);
    long long r = 0, j = 0;
    if (cu::compiled()) cu::batch_counts(&r, &j);
    rounds0.store(r);
    jobs0.store(j);
}

CudaStats& cuda_stats() {
    static CudaStats s;
    return s;
}

CudaSection::CudaSection() {
    if (cu::compiled()) {
        cu::participant(true);
        on = true;
    }
}

void CudaSection::leave() {
    if (on) cu::participant(false);
    on = false;
}

int cuda_wave() {
    return options().cuda_wave;
}

// ------------------------------------------------------------------------------------------------ radii
// The GPU's FP32 / polish trajectory is not the CPU's bit for bit, and LM's endpoint is trajectory-dependent where the cost is flat
// (a far gate's rotation): |step| < 1e-7 is reached under a large damping that the noise-level accept decisions set, so two FP64-
// accurate refines from one start can end ~1e-3 rad apart. The radius is therefore measured, per class of GPU stop, not derived:
//   class A  converged plainly: no maxit stop, <= maxit - 9 iterations, <= 12 polish iterations, and no polish no-improvement stop
//            right after a large step (last accepted |step| > 1e-2)            radius 1e-2 rad, 1e-2 m + 1e-3 |t|
//   class B  the long ones and the no-improvement stops right after a large step: NOT certified. A wide radius (2.5e-2 rad,
//            2e-2 m + 2e-3 |t|) covered class B on the stride-60 set (below) but CHECK on held-out pictures of 0200 and 0127 found
//            class-B refines 2-9 x outside it: these endpoints are not predictable from the GPU's run, so the CPU's own refine decides.
//   maxit stops and flagged refines are not certified either.
// On 2088 stage-1 refines of frodo_0200 (stride 60): class A 1157 within 1.14e-3 rad / 8.2e-4 m (0.114 of its radius), class B 806
// within 4.3e-3 rad / 4.6e-3 m (0.17 / 0.21); maxit 111 reached 2.35 x the class-A radius. CHECK mode (Options::cuda_check) measures it
// on any run; held-out pictures of 0200 and 0127 are in the commit notes. Decisions are at 3 deg / 0.10 m.
void cuda_pose_radius(const Vec3& t, double& er, double& et, bool wide) {
    const double tn = std::sqrt(t[0] * t[0] + t[1] * t[1] + t[2] * t[2]);
    er = wide ? 2.5e-2 : 1e-2;
    et = wide ? 2e-2 + 2e-3 * tn : 1e-2 + 1e-3 * tn;
}

// ------------------------------------------------------------------------------------------------ supports
void cuda_supports_certified(const Problem& pb, const std::vector<Mat3>& Rs, const std::vector<Vec3>& ts, std::vector<double>& sup,
                             std::vector<uint8_t>& exact) {
    const int nh = static_cast<int>(Rs.size());
    sup.assign(nh, 0.0);
    exact.assign(nh, 0);
    if (nh == 0) return;
    std::vector<double> R9, t3;
    pack(Rs, ts, R9, t3);
    std::vector<double> s32(nh);
    std::vector<float> e32(nh);
    std::vector<uint8_t> fl(nh);
    CudaStats& S = cuda_stats();
    const long long t0 = now_ns();
    long long nex = 0;
    cu::supports(host_of(pb), nh, R9.data(), t3.data(), s32.data(), e32.data(), fl.data(), &nex);
    S.sup_cells_fp64 += nex;
    S.sup_cells += static_cast<long long>(nh) * pb.n;
    S.gpu_ns += now_ns() - t0;
    S.sup_ns += now_ns() - t0;
    ++S.launches;
    ++S.sup_launch;
    S.sup_n += nh;
    // classes of bitwise-identical poses (the same 4 cells drawn twice): one value, one interval, one CPU recompute if needed
    std::vector<int> cls(nh);
    {
        std::map<std::string, int> first;
        for (int h = 0; h < nh; ++h) {
            const std::string k(reinterpret_cast<const char*>(&R9[9 * h]), 72);
            const std::string kt(reinterpret_cast<const char*>(&t3[3 * h]), 24);
            cls[h] = first.emplace(k + kt, h).first->second;
        }
    }
    long long ncpu = 0;
    auto run_exact = [&](std::vector<int> L) {           // L: hypotheses to compute (one per class), then copied to the class
        std::vector<int> reps;
        for (int h : L) reps.push_back(cls[h]);     // the class's first hypothesis: the same pose
        std::sort(reps.begin(), reps.end());
        reps.erase(std::unique(reps.begin(), reps.end()), reps.end());
        parallel_for(static_cast<int>(reps.size()), [&](int j) { sup[reps[j]] = pb.support_of(Rs[reps[j]], ts[reps[j]]); });
        ncpu += static_cast<long long>(reps.size());
        for (int r : reps)
            for (int h = 0; h < nh; ++h)
                if (cls[h] == cls[r]) {
                    sup[h] = sup[r];
                    exact[h] = 1;
                }
    };
    std::vector<int> E;
    for (int h = 0; h < nh; ++h) {
        sup[h] = s32[h];
        if (fl[h] || !std::isfinite(s32[h]) || !std::isfinite(e32[h])) {
            E.push_back(h);
            ++S.sup_flag;
        } else if (e32[h] == 0.0f) {
            exact[h] = 1;                                // every term exactly 0: the CPU's sum exactly (0)
        }
    }
    run_exact(E);
    // every hypothesis whose interval [sup - err, sup + err] overlaps that of another class (unless both are exact): FP64 on the CPU. An
    // exact value is a point inside its interval, so making one exact never creates a new overlap: one pass after the flagged ones.
    // Then every comparison numpy's argsort makes is decided as on the FP64 values (ties only between exact values or within a class).
    std::vector<double> lo(nh), hi(nh);
    for (int h = 0; h < nh; ++h) {
        const double e = exact[h] ? 0.0 : static_cast<double>(e32[h]) * (1 + 1e-6);
        lo[h] = sup[h] - e;
        hi[h] = sup[h] + e;
    }
    std::vector<int> ord(nh);
    std::iota(ord.begin(), ord.end(), 0);
    std::sort(ord.begin(), ord.end(), [&](int a, int b) { return lo[a] < lo[b] || (lo[a] == lo[b] && a < b); });
    std::vector<uint8_t> mark(nh, 0);
    for (int i = 0; i < nh; ++i)
        for (int j = i + 1; j < nh && lo[ord[j]] <= hi[ord[i]]; ++j) {
            const int a = ord[i], b = ord[j];
            if (cls[a] == cls[b] || (exact[a] && exact[b])) continue;
            mark[a] = 1;
            mark[b] = 1;
        }
    std::vector<int> E2;
    for (int h = 0; h < nh; ++h)
        if (mark[h] && !exact[h]) E2.push_back(h);
    run_exact(E2);
    S.sup_cpu += ncpu;
    if (cuda_check()) {
        for (int h = 0; h < nh; ++h) {
            if (fl[h]) continue;
            const double x = pb.support_of(Rs[h], ts[h]);
            const double d = std::fabs(s32[h] - x);
            ++S.chk_sup;
            if (d > e32[h]) ++S.chk_sup_viol;
            if (e32[h] > 0) atomic_max(S.chk_sup_ppm, static_cast<long long>(1e6 * d / e32[h]));
        }
    }
}

// ------------------------------------------------------------------------------------------------ refines
std::vector<GRef> cuda_refines(const Problem& pb, const std::vector<Mat3>& R0, const std::vector<Vec3>& t0, int iters, double c2) {
    const int nr = static_cast<int>(R0.size());
    std::vector<GRef> out(nr);
    if (nr == 0) return out;
    std::vector<double> R9, t3;
    pack(R0, t0, R9, t3);
    std::vector<cu::RefRes> rr(nr);
    CudaStats& S = cuda_stats();
    const long long ts0 = now_ns();
    cu::refines(host_of(pb), nr, R9.data(), t3.data(), iters, c2, rr.data());
    S.gpu_ns += now_ns() - ts0;
    S.ref_ns += now_ns() - ts0;
    ++S.launches;
    ++S.ref_launch;
    S.ref_gpu += nr;
    for (int i = 0; i < nr; ++i) {
        const cu::RefRes& r = rr[i];
        GRef& g = out[i];
        g.have = true;
        for (int a = 0; a < 3; ++a) {
            for (int b = 0; b < 3; ++b) g.R(a, b) = r.R[3 * a + b];
            g.t[a] = r.t[a];
        }
        g.iters = r.iters;
        g.polish = r.polish;
        g.stop = r.stop;
        g.flags = r.flags;
        g.last_step = r.last_step;
        g.last_acc = r.last_acc;
        S.polish_iters += r.polish;
        S.gpu_iters += r.iters;
        bool ok = (r.flags & (cu::F_NEAR_BAD | cu::F_NONFINITE | cu::F_TINY_PIVOT)) == 0;
        for (int a = 0; a < 9 && ok; ++a) ok = std::isfinite(r.R[a]);
        for (int a = 0; a < 3 && ok; ++a) ok = std::isfinite(r.t[a]);
        // see cuda_pose_radius: maxit stops uncertified, class B (the long ones, the polish no-improvement stops after a large step) wide
        if (r.stop == cu::STOP_MAXIT) ok = false;
        const bool wide = r.iters > iters - 9 || r.polish > 12 || (r.polish > 0 && r.stop == cu::STOP_NOIMP && !(r.last_acc <= 1e-2f));
        if (ok && wide) {
            ++S.ref_wide;           // counted (class B), then left to the CPU
            ok = false;
        }
        g.cert = ok;
        if (!ok) ++S.ref_uncert;
        cuda_pose_radius(g.t, g.er, g.et, false);
    }
    return out;
}

void cuda_check_refine(const GRef& g, const Sol& cpu) {
    if (!g.have || !g.cert) return;
    CudaStats& S = cuda_stats();
    const double dr = rot_angle(g.R, cpu.R), dt = (g.t - cpu.t).norm();
    ++S.chk_ref;
    if (dr > g.er || dt > g.et) ++S.chk_ref_viol;
    atomic_max(S.chk_rot_ppm, static_cast<long long>(1e6 * dr / g.er));
    atomic_max(S.chk_t_ppm, static_cast<long long>(1e6 * dt / g.et));
}

// ------------------------------------------------------------------------------------------------ certified decisions
int distinct_cert(const Mat3& R1, const Vec3& t1, double er1, double et1, const Mat3& R2, const Vec3& t2, double er2, double et2) {
    double dc, da;
    pose_dist_deg(R1, t1, R2, t2, dc, da);
    if (er1 == 0 && et1 == 0 && er2 == 0 && et2 == 0) return (dc > 0.10 || da > 3.0) ? 1 : 0;
    ++cuda_stats().dec_n;
    // dc is 1-Lipschitz in each translation; the rotation angle between R1 and R2 is 1-Lipschitz in each rotation (rad); 1e-9 of slack
    // for the formulas' own rounding (acos at 3 deg is well conditioned)
    const int r = threshold3(dc, da, et1 + et2 + 1e-9, (er1 + er2) * (180.0 / M_PI) + 1e-9);
    if (r < 0) ++cuda_stats().dec_unsure;
    return r;
}

int distinct_ev_cert(const Mat3& R1, const Vec3& t1, double er1, double et1, const Mat3& R2, const Vec3& t2, double er2, double et2) {
    double dc, da;
    ev_dist(R1, t1, R2, t2, dc, da);
    if (er1 == 0 && et1 == 0 && er2 == 0 && et2 == 0) return (dc > 0.10 || da > 3.0) ? 1 : 0;
    ++cuda_stats().dec_n;
    const int r = threshold3(dc, da, et1 + et2 + 1e-9, (er1 + er2) * (180.0 / M_PI) + 1e-9);
    if (r < 0) ++cuda_stats().dec_unsure;
    return r;
}

}  // namespace gsc

namespace gsc {
void cuda_supports_raw(const Problem& pb, int nh, const double* R9, const double* t3, std::vector<double>& sup, std::vector<double>& err,
                       std::vector<uint8_t>& flag) {
    std::vector<double> s(nh);
    std::vector<float> e(nh);
    flag.assign(nh, 0);
    cu::supports(host_of(pb), nh, R9, t3, s.data(), e.data(), flag.data(), nullptr);
    sup.assign(s.begin(), s.end());
    err.assign(e.begin(), e.end());
}
}  // namespace gsc
