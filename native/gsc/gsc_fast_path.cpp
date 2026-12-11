// gsc_fast_path.cpp -- the core's real-time path, CPU side (gsc_fastpath.hpp): the switch, the FP32 GPU solve / refines, the direct c_frame.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>

#include "cuda/gsc_fast.hpp"
#include "gsc_cuda.hpp"
#include "gsc_fastpath.hpp"
#include "gsc_options.hpp"

namespace gsc {

namespace {

std::atomic<int> g_fast{0};      // off until set_fast(true)
std::atomic<long long> g_pre_solves{0}, g_pre_check{0}, g_pre_miss_seq{0}, g_pre_miss_first{0}, g_prp_check{0}, g_prp_miss{0};
std::atomic<long long> g_solve_miss{0};

// options().fast_preempt: stride, top (default 8, 64; was GSC_FAST_PREEMPT); a stride <= 1: every pose's full support
fast::Preempt preempt_cfg() {
    const StrideTop o = options().fast_preempt;
    fast::Preempt c;
    c.stride = o.stride;
    c.top = o.top;
    return c;
}

}  // namespace

// options().fast_print_pre: stride, top (default 4, 16; was GSC_FAST_PRINT_PRE); a stride <= 1: every shift's full correlation
fast::Preempt print_preempt_cfg() {
    const StrideTop o = options().fast_print_pre;
    fast::Preempt c;
    c.stride = o.stride;
    c.top = o.top;
    return c;
}
void note_print_check(long long searches, long long moved) {
    g_prp_check += searches;
    g_prp_miss += moved;
}

namespace {

// the problem as FP32 arrays (one conversion a call: n <= 1500 cells)
struct FProb {
    std::vector<float> P, m, Ss;
    fast::Prob p;
    explicit FProb(const Problem& pb) : P(pb.P.begin(), pb.P.end()), m(pb.m.begin(), pb.m.end()), Ss(pb.Ss.begin(), pb.Ss.end()) {
        p.n = pb.n;
        p.P = P.data();
        p.m = m.data();
        p.Ss = Ss.data();
        p.c0 = pb.c0.data();
        p.c1 = pb.c1.data();
        p.floor = static_cast<float>(pb.floor);
    }
};

bool distinct_pose(const Mat3& R1, const Vec3& t1, const Mat3& R2, const Vec3& t2) {
    double dc, da;
    pose_dist_deg(R1, t1, R2, t2, dc, da);
    return dc > 0.10 || da > 3.0;
}

// the nearest rotation (polar factor) of an FP32-accurate matrix: two Newton steps R <- (R + R^-T) / 2
Mat3 orthonormal(Mat3 R) {
    for (int k = 0; k < 2; ++k) R = 0.5 * (R + R.inverse().transpose());
    return R;
}

Sol sol_of(const fast::RefOut& r, const float* d2, int n) {
    Sol s;
    Mat3 R;
    for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) R(a, b) = r.R[3 * a + b];
    s.R = orthonormal(R);
    s.t = Vec3(r.t[0], r.t[1], r.t[2]);
    // the information in the camera-origin parameterization the decision layer reads: [w; dt_gate] = M [w; dt_cam], M = [I 0; -[t]x I]
    Mat6 Hc;
    for (int a = 0; a < 6; ++a)
        for (int b = 0; b < 6; ++b) Hc(a, b) = r.Hc[6 * a + b];
    Mat6 M = Mat6::Identity();
    const Vec3& t = s.t;
    Mat3 tx;
    tx << 0, -t[2], t[1], t[2], 0, -t[0], -t[1], t[0], 0;
    M.block<3, 3>(3, 0) = -tx;
    s.H = M.transpose() * Hc * M;
    s.cost = r.cost;
    s.support = r.support;
    s.n_in = r.n_in;
    s.iters = r.iters;
    if (d2) s.d2.assign(d2, d2 + n);
    return s;
}

// the GPU refines' outputs as Sols, and the counts refine_many keeps (out: nr Sols; lin may be null)
void sols_of(const Problem& pb, const fast::RefOut* ro, const float* d2, int nr, std::vector<Sol>& out, std::vector<uint8_t>* lin) {
    for (int i = 0; i < nr; ++i) {
        out[i] = sol_of(ro[i], &d2[static_cast<size_t>(i) * pb.n], pb.n);
        if (pb.cnt) cnt_add(pb.cnt->lm_iter, ro[i].iters);
        if (lin && (ro[i].flags & fast::F_NONFINITE)) (*lin)[i] = 1;
    }
}

// set_fast_solve1(true) (opt-in, bit-identical; lever 3, fourth cut): a preemptive solve's draws, candidates and refines in ONE GPU call
// (fast::solve_round). Off (the default): two calls, as before. On the Orin model it saves about what its candidates kernel costs
// (perception-60fps-25w.md); the board decides. Set by the nodes' gsc_fast_solve1 parameter / the tools' flags.
std::atomic<bool> g_solve1{false};
bool solve1_on() { return g_solve1.load(std::memory_order_relaxed); }

// set_fast_ncand(k) (opt-in, changes the output: judged on the bar): at most k refine candidates a solve (default 1 + 2 n_refine = 13).
// The serial loop then has fewer tries (it reads past 7 on most solves: lever 3, first cut). Set by the nodes' gsc_fast_ncand parameter.
std::atomic<int> g_ncand{0};
int ncand_cap() {
    const int k = g_ncand.load(std::memory_order_relaxed);
    return k >= 1 ? k : std::numeric_limits<int>::max();
}

}  // namespace

bool fast_compiled() { return fast::compiled(); }

void set_fast_solve1(bool on) { g_solve1.store(on, std::memory_order_relaxed); }
void set_fast_ncand(int k) { g_ncand.store(k >= 1 ? k : 0, std::memory_order_relaxed); }
bool fast_solve1() { return solve1_on(); }
int fast_ncand() { return g_ncand.load(std::memory_order_relaxed); }

bool fast_active() {
    return g_fast.load(std::memory_order_relaxed) == 1;
}

bool set_fast(bool on) {
    g_fast.store(on && fast::compiled() && fast::device_ok(nullptr) ? 1 : 0, std::memory_order_relaxed);
    return fast_active();
}

FastCounts fast_counts() {
    const fast::Stats s = fast::stats();
    return FastCounts{s.calls, s.launches, s.syncs, s.bytes_h2d, s.bytes_d2h, s.ns_ippe, s.ns_sup, s.ns_ref, s.ns_print,
                      s.n_pick, s.n_hyp, s.n_ref, s.n_ref_iter, s.n_reg, s.gns_ippe, s.gns_sup, s.gns_ref, s.gns_print,
                      s.c_ippe, s.c_sup, s.c_ref, s.c_print, s.mx_hyp, s.mx_ref, s.mx_reg, s.n_sup_full, s.cells_sup, s.cells_pre, s.px_reg, s.px_pre,
                      g_pre_solves.load(), g_pre_check.load(), g_pre_miss_seq.load(), g_pre_miss_first.load(), g_prp_check.load(),
                      g_prp_miss.load(), s.c_solve, g_solve_miss.load(), s.gns_cand};
}
void fast_reset_counts() {
    fast::reset_stats();
    for (auto* a : {&g_pre_solves, &g_pre_check, &g_pre_miss_seq, &g_pre_miss_first, &g_prp_check, &g_prp_miss, &g_solve_miss}) a->store(0);
}

std::vector<Sol> refine_many(const Problem& pb, const std::vector<Mat3>& R0, const std::vector<Vec3>& t0, std::vector<uint8_t>* lin, int iters,
                             double c2) {
    const int nr = static_cast<int>(R0.size());
    std::vector<Sol> out(nr);
    if (lin) lin->assign(nr, 0);
    if (nr == 0) return out;
    if (!fast_active()) {
        parallel_for(nr, [&](int i) {
            try {
                out[i] = refine(pb, R0[i], t0[i], iters, c2);
            } catch (const std::runtime_error&) {
                if (lin) (*lin)[i] = 1;
            }
        });
        return out;
    }
    if (pb.cnt) cnt_add(pb.cnt->refine, nr);
    const FProb fp(pb);
    std::vector<float> R9(9 * nr), t3(3 * nr), d2(static_cast<size_t>(nr) * pb.n);
    for (int i = 0; i < nr; ++i) {
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) R9[9 * i + 3 * a + b] = static_cast<float>(R0[i](a, b));
        for (int a = 0; a < 3; ++a) t3[3 * i + a] = static_cast<float>(t0[i][a]);
    }
    std::vector<fast::RefOut> ro(nr);
    fast::refines(fp.p, nr, R9.data(), t3.data(), iters, static_cast<float>(c2), ro.data(), d2.data());
    sols_of(pb, ro.data(), d2.data(), nr, out, lin);
    return out;
}

Sol refine_fast(const Problem& pb, const Mat3& R0, const Vec3& t0, int iters, double c2) {
    std::vector<uint8_t> lin;
    std::vector<Sol> s = refine_many(pb, {R0}, {t0}, &lin, iters, c2);
    if (lin[0]) throw std::runtime_error("LinAlgError: non-finite refine (GPU)");
    return s[0];
}

SolveOut solve_fast(const Problem& pb, const std::vector<std::array<int, 4>>* picks, Rng* rng, int n_draw, int n_refine) {
    SolveOut o;
    o.n_all = pb.n_all;
    if (pb.n < 8) return o;
    long long tc0 = thread_cpu_ns();
    int nface = 0;
    for (int q = 0; q < pb.n; ++q) nface += pb.face[q];
    if (nface < 4) return o;
    std::vector<std::array<int, 4>> own;
    if (!picks) {
        own = ransac_picks(pb, rng, n_draw);
        picks = &own;
    }
    const int np_ = static_cast<int>(picks->size());
    if (np_ == 0) return o;
    const FProb fp(pb);
    std::vector<int> pk(4 * np_);
    for (int i = 0; i < np_; ++i)
        for (int k = 0; k < 4; ++k) pk[4 * i + k] = (*picks)[i][k];
    std::vector<float> R9(18 * np_), t3(6 * np_), sup(2 * np_);
    std::vector<uint8_t> ok(2 * np_), full(2 * np_, 1);
    const fast::Preempt pre = preempt_cfg();
    // one round trip: the draws' poses and supports, the candidates and their refines (the device's candidates are checked below)
    const int cmax = std::min(1 + 2 * n_refine, ncand_cap());
    constexpr int kIters = 25;              // refine_many's defaults
    constexpr double kC2 = 9.0;
    bool one = solve1_on() && cmax <= fast::kMaxCand;
    std::vector<int> dcand;
    std::vector<fast::RefOut> dro;
    std::vector<float> dd2;
    if (one) {
        dcand.resize(cmax);
        dro.resize(cmax);
        dd2.resize(static_cast<size_t>(cmax) * pb.n);
        one = fast::solve_round(fp.p, np_, pk.data(), R9.data(), t3.data(), ok.data(), sup.data(), &pre, full.data(), cmax, kIters,
                                static_cast<float>(kC2), dcand.data(), dro.data(), dd2.data());
    }
    if (!one) fast::ippe_supports(fp.p, np_, pk.data(), R9.data(), t3.data(), ok.data(), sup.data(), &pre, full.data());
    if (pb.cnt) {
        cnt_add(pb.cnt->ippe, np_);
        pb.cnt->ns_hyp += thread_cpu_ns() - tc0;
    }
    std::vector<uint8_t> fl;            // per kept pose: its sup is the full support
    std::vector<int> slot;              // per kept pose: its slot in the GPU arrays
    for (int h = 0; h < 2 * np_; ++h) {
        if (!ok[h]) continue;
        Mat3 R;
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) R(a, b) = R9[9 * h + 3 * a + b];
        o.Rs.push_back(R);
        o.ts.push_back(Vec3(t3[3 * h], t3[3 * h + 1], t3[3 * h + 2]));
        o.sup.push_back(sup[h]);
        fl.push_back(full[h]);
        slot.push_back(h);
    }
    const int nh = static_cast<int>(o.Rs.size());
    if (nh == 0) return o;
    o.n_hyp = nh;
    tc0 = thread_cpu_ns();
    // the order: by support, the fully supported poses first (preemptive: the others carry the subset's estimate)
    auto order_of = [&](const std::vector<double>& sp, const std::vector<uint8_t>& f) {
        std::vector<double> key(nh);
        for (int h = 0; h < nh; ++h) key[h] = -sp[h];
        std::vector<int> ord = np_argsort(key);
        std::stable_partition(ord.begin(), ord.end(), [&](int k) { return f[k] != 0; });
        return ord;
    };
    o.order = order_of(o.sup, fl);
    // the candidates: the best-supported starts, each distinct from every earlier candidate's start
    auto cands_of = [&](const std::vector<int>& ord) {
        std::vector<int> cd;
        for (int qi = 0; qi < nh && static_cast<int>(cd.size()) < cmax; ++qi) {
            const int k = ord[qi];
            bool d = true;
            for (int c : cd)
                if (!distinct_pose(o.Rs[k], o.ts[k], o.Rs[c], o.ts[c])) { d = false; break; }
            if (d) cd.push_back(k);
        }
        return cd;
    };
    std::vector<int> cand = cands_of(o.order);
    const bool preempted = std::find(fl.begin(), fl.end(), 0) != fl.end();
    if (preempted) {
        ++g_pre_solves;
        if (options().fast_preempt_check) {      // diagnostics: every pose's full support, the candidates they give
            std::vector<float> R9b(18 * np_), t3b(6 * np_), supb(2 * np_);
            std::vector<uint8_t> okb(2 * np_);
            fast::ippe_supports(fp.p, np_, pk.data(), R9b.data(), t3b.data(), okb.data(), supb.data());
            std::vector<double> sb(nh);
            for (int h = 0; h < nh; ++h) sb[h] = supb[slot[h]];
            const std::vector<int> cb = cands_of(order_of(sb, std::vector<uint8_t>(nh, 1)));
            ++g_pre_check;
            if (cb != cand) ++g_pre_miss_seq;
            if (cb.empty() != cand.empty() || (!cb.empty() && cb[0] != cand[0])) ++g_pre_miss_first;
        }
    }
    // the device's candidates are used where they are the host's starts, bit for bit, in the same order (a refine depends only on its
    // start); else (a tie in support ordered otherwise, a distance at a threshold in FP32) the host's are refined in a second call
    const int nc = static_cast<int>(cand.size());
    bool same = one;
    if (one) {
        int nd = 0;
        while (nd < cmax && dcand[nd] >= 0) ++nd;
        same = nd == nc;
        for (int j = 0; same && j < nc; ++j) {
            const int hd = dcand[j], hh = slot[cand[j]];
            same = std::memcmp(&R9[9 * hd], &R9[9 * hh], sizeof(float) * 9) == 0 && std::memcmp(&t3[3 * hd], &t3[3 * hh], sizeof(float) * 3) == 0;
        }
        if (!same) ++g_solve_miss;
    }
    std::vector<Sol> rs0;
    if (same) {
        rs0.resize(nc);
        if (pb.cnt) cnt_add(pb.cnt->refine, nc);
        sols_of(pb, dro.data(), dd2.data(), nc, rs0, nullptr);
    } else {
        std::vector<Mat3> R0;
        std::vector<Vec3> t0;
        for (int k : cand) {
            R0.push_back(o.Rs[k]);
            t0.push_back(o.ts[k]);
        }
        rs0 = refine_many(pb, R0, t0, nullptr, kIters, kC2);
    }
    {                               // a non-finite refine (never seen; a guard) is dropped
        std::vector<int> c2;
        std::vector<Sol> r2;
        for (size_t j = 0; j < cand.size(); ++j)
            if (std::isfinite(rs0[j].cost)) {
                c2.push_back(cand[j]);
                r2.push_back(std::move(rs0[j]));
            }
        cand.swap(c2);
        rs0.swap(r2);
    }
    if (cand.empty()) return o;
    std::vector<Sol>& rs = rs0;
    // the CPU path's serial loop over the candidates
    o.refines.push_back({cand[0], true, std::move(rs[0])});
    o.sols.push_back(0);
    int tries = 0;
    for (size_t j = 1; j < cand.size(); ++j) {
        if (static_cast<int>(o.sols.size()) >= n_refine || tries >= 2 * n_refine) break;
        const int k = cand[j];
        bool all_d = true;
        for (int s : o.sols)
            if (!distinct_pose(o.Rs[k], o.ts[k], o.refines[s].sol.R, o.refines[s].sol.t)) { all_d = false; break; }
        if (!all_d) continue;
        ++tries;
        bool kept = true;
        for (int s : o.sols)
            if (!distinct_pose(rs[j].R, rs[j].t, o.refines[s].sol.R, o.refines[s].sol.t)) { kept = false; break; }
        o.refines.push_back({k, kept, std::move(rs[j])});
        if (kept) o.sols.push_back(static_cast<int>(o.refines.size()) - 1);
    }
    if (pb.cnt) pb.cnt->ns_refine += thread_cpu_ns() - tc0;
    solve_finish(o);
    return o;
}

double resid_corr_direct(const Net& net, const Problem& pb, const Mat3& R, const Vec3& t, int max_lag) {
    const int n = pb.n;
    std::vector<double> d2(n), r(2 * n), Wi(4 * n), Xc(3 * n);
    pb.eval(R, t, d2.data(), r.data(), Wi.data(), Xc.data());
    // the whitened residual e = L^T r of every inlier (resid_corr_inflation's Cholesky), on the cell grid
    std::vector<double> F0(GH * GW, 0.0), F1(GH * GW, 0.0);
    std::vector<uint8_t> M(GH * GW, 0);
    std::vector<int> cj, ci;
    int nin = 0;
    for (int q = 0; q < n; ++q) {
        if (!(d2[q] < CHI2_2_99)) continue;
        ++nin;
        const double w00 = Wi[4 * q] + 1e-30, w10 = Wi[4 * q + 2], w11 = Wi[4 * q + 3] + 1e-30;
        const double l00 = std::sqrt(w00), l10 = w10 * (1.0 / l00), l11 = std::sqrt(w11 - l10 * l10);
        const int c = pb.idx[q], j = net.js[c], i = net.is[c];
        F0[j * GW + i] = l00 * r[2 * q] + l10 * r[2 * q + 1];
        F1[j * GW + i] = l11 * r[2 * q + 1];
        if (!M[j * GW + i]) {
            M[j * GW + i] = 1;
            cj.push_back(j);
            ci.push_back(i);
        }
    }
    if (nin < 20) return std::numeric_limits<double>::quiet_NaN();
    double s0 = 0.0;
    for (size_t k = 0; k < cj.size(); ++k) {
        const int q = cj[k] * GW + ci[k];
        s0 += F0[q] * F0[q] + F1[q] * F1[q];
    }
    const double nn = static_cast<double>(nin), var0 = s0 / nn;
    std::vector<double> va(max_lag + 1, 0.0), vm(max_lag + 1, 0.0);
    const int L = max_lag + 1;
    for (int dj = 0; dj <= L; ++dj)
        for (int di = -L; di <= L; ++di) {
            if (dj == 0 && di <= 0) continue;          // the half plane; (-dj, -di) gives the same sums
            const double RR = std::hypot(static_cast<double>(dj), static_cast<double>(di));
            int lag = -1;
            for (int l = 1; l <= max_lag; ++l)
                if (RR > l - 0.5 && RR <= l + 0.5) { lag = l; break; }
            if (lag < 0) continue;
            double a = 0.0, m = 0.0;
            for (size_t k = 0; k < cj.size(); ++k) {
                const int j2 = cj[k] + dj, i2 = ci[k] + di;
                if (j2 < 0 || j2 >= GH || i2 < 0 || i2 >= GW) continue;
                const int q2 = j2 * GW + i2;
                if (!M[q2]) continue;
                const int q = cj[k] * GW + ci[k];
                a += F0[q] * F0[q2] + F1[q] * F1[q2];
                m += 1.0;
            }
            va[lag] += 2.0 * a;
            vm[lag] += 2.0 * m;
        }
    double c = 1.0;
    for (int lag = 1; lag <= max_lag; ++lag) {
        const double npair = vm[lag];
        if (npair < 1) continue;
        const double rho = (va[lag] / npair) / var0;
        if (rho < 0.02) break;
        c += rho * npair / nn;
    }
    return c;
}

}  // namespace gsc
