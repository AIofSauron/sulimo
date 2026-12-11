// gsc_stage1.cpp -- one picture of gsc_eval_e2c.py's stage 1 (E2C_VOTE_FILTER=1): keep, net, centre-vote groups, the single-panel solve
// h0 of every group, and for a stack group the 9t / 9b hypotheses (ring cover of the other member, the vote filter, the joint re-refine).
// The stack-vs-single kind is an input (offline: the label majority; flight: the map and the filter's pose).
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

#include "gsc.hpp"

namespace gsc {

namespace {

const double DBINS[8] = {0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50};
const char* EDGES[8] = {"top-o", "top-i", "right-o", "right-i", "bottom-o", "bottom-i", "left-o", "left-i"};

uint64_t mix64(uint64_t a, uint64_t b) {     // splitmix-style combination for the flight RNG seeds
    uint64_t z = a ^ (b + 0x9e3779b97f4a7c15ULL + (a << 6) + (a >> 2));
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

Hyp ser(const SolveOut& o) {
    Hyp h;
    if (!o.ok) return h;
    const Sol& b = o.refines[o.sols[o.ibest]].sol;
    h.ok = true;
    h.R = round_R(b.R);
    h.t = round_t(b.t);
    h.H = b.H;
    h.s2 = o.s2;
    h.support = b.support;
    h.n_in = b.n_in;
    h.n_all = o.n_all;
    h.margin = o.margin;
    h.cost = b.cost;
    h.n_hyp = o.n_hyp;
    for (int s = 0; s < static_cast<int>(o.sols.size()); ++s) {
        if (s == o.ibest) continue;
        const Sol& q = o.refines[o.sols[s]].sol;
        h.alts.push_back({round_R(q.R), round_t(q.t), q.support, q.cost});
    }
    return h;
}

}  // namespace

std::vector<std::vector<int>> group_votes(const Net& net, const Camera& cam, int min_cells) {
    const int n = net.n;
    std::vector<double> u(n), v(n), ld(n);
    for (int q = 0; q < n; ++q) {
        u[q] = (STRIDE * net.is[q] + 1.5) + net.ctr[3 * q] * 64.0;
        v[q] = (STRIDE * net.js[q] + 1.5) + net.ctr[3 * q + 1] * 64.0;
        ld[q] = net.ctr[3 * q + 2];
    }
    std::vector<uint8_t> left(n, 1);
    std::vector<std::vector<int>> groups;
    std::vector<long long> key(n);
    for (int q = 0; q < n; ++q)
        key[q] = static_cast<long long>(std::floor(u[q] / 16)) * 100003LL + static_cast<long long>(std::floor(v[q] / 16));
    while (true) {
        std::vector<int> idx;
        for (int q = 0; q < n; ++q)
            if (left[q]) idx.push_back(q);
        if (static_cast<int>(idx.size()) < min_cells) break;
        // np.unique(key, return_counts=True); vals[np.argmax(cnt)]: the smallest key among the most frequent
        std::vector<long long> ks;
        ks.reserve(idx.size());
        for (int q : idx) ks.push_back(key[q]);
        std::sort(ks.begin(), ks.end());
        long long best = ks[0];
        long cbest = 0;
        for (size_t a = 0; a < ks.size();) {
            size_t b = a;
            while (b < ks.size() && ks[b] == ks[a]) ++b;
            if (static_cast<long>(b - a) > cbest) { cbest = static_cast<long>(b - a); best = ks[a]; }
            a = b;
        }
        std::vector<int> sel;
        std::vector<double> su, sv, sl;
        for (int q : idx)
            if (key[q] == best) { sel.push_back(q); su.push_back(u[q]); sv.push_back(v[q]); sl.push_back(ld[q]); }
        const double cu = median_of(su), cv = median_of(sv), cl = median_of(sl);
        const double size = cam.f * 2.7 / std::exp(std::min(4.0, std::max(-2.0, cl)));
        const double r = std::min(120.0, std::max(16.0, 0.2 * size));
        std::vector<int> mem;
        for (int q = 0; q < n; ++q)
            if (left[q] && std::hypot(u[q] - cu, v[q] - cv) <= r && std::fabs(ld[q] - cl) <= 0.3) mem.push_back(q);
        if (static_cast<int>(mem.size()) < min_cells) {
            for (int q : sel) left[q] = 0;
            continue;
        }
        for (int q : mem) left[q] = 0;
        groups.push_back(std::move(mem));
    }
    return groups;
}

Picture::Picture(const Camera& cam, const CellsIn& c) : cam_(cam) {
    const long long t0 = thread_cpu_ns();
    std::vector<uint8_t> gm(GH * GW), inner(GH * GW, 0);
    for (int q = 0; q < GH * GW; ++q) gm[q] = c.seg[q] == 1 || c.seg[q] == 2;
    for (int j = 0; j < GH; ++j)
        for (int i = 0; i < GW; ++i) {
            const int q = j * GW + i;
            inner[q] = gm[q] && j > 0 && gm[q - GW] && j < GH - 1 && gm[q + GW] && i > 0 && gm[q - 1] && i < GW - 1 && gm[q + 1];
        }
    for (int q = 0; q < c.n; ++q)
        if (c.pgate[q] >= P_GATE && inner[c.j[q] * GW + c.i[q]]) keep_.push_back(q);
    Net& N = net_;
    const int n = N.n = static_cast<int>(keep_.size());
    N.js.resize(n); N.is.resize(n); N.m.resize(2 * n); N.surf.resize(n); N.bar.resize(n); N.bars.resize(n); N.mem.resize(n);
    N.s.resize(2 * n); N.Ss.resize(4 * n); N.ctr.resize(3 * n);
    for (int q = 0; q < n; ++q) {
        const int k = keep_[q];
        N.js[q] = c.j[k];
        N.is[q] = c.i[k];
        const double* g = cam.n(c.j[k], c.i[k]);
        N.m[2 * q] = g[0];
        N.m[2 * q + 1] = g[1];
        const int b = c.bar[k];
        N.bar[q] = b;
        const int sf = b <= 4 ? 0 : b - 3;
        N.surf[q] = sf;
        N.bars[q] = sf == 0 ? b : 5 + (sf - 2) % 4;
        const double* pm = &c.pmem[3 * k];
        N.mem[q] = (pm[1] > pm[0]) ? ((pm[2] > pm[1]) ? 2 : 1) : ((pm[2] > pm[0]) ? 2 : 0);
        N.s[2 * q] = c.xy[2 * k];
        N.s[2 * q + 1] = c.xy[2 * k + 1];
        // gsc_eval.cov_from_L
        const double l11 = std::exp(c.L[3 * k]), l22 = std::exp(c.L[3 * k + 1]), l21 = c.L[3 * k + 2];
        const double a = l11 * l11, bb = l11 * l21, d = l21 * l21 + l22 * l22;
        const double det = a * d - bb * bb;
        N.Ss[4 * q] = d / det;
        N.Ss[4 * q + 1] = -bb / det;
        N.Ss[4 * q + 2] = -bb / det;
        N.Ss[4 * q + 3] = a / det;
        for (int e = 0; e < 3; ++e) N.ctr[3 * q + e] = c.ctr[3 * k + e];
    }
    cellmap_.assign(GH * GW, -1);
    for (int q = 0; q < n; ++q) cellmap_[N.js[q] * GW + N.is[q]] = q;
    bg_.resize(GH * GW);
    seg_.assign(c.seg, c.seg + GH * GW);
    for (int q = 0; q < GH * GW; ++q) bg_[q] = c.seg[q] == 0;
    groups_ = group_votes(N, cam);
    prep_ns_ = thread_cpu_ns() - t0;
}

GroupOut Picture::solve_group(int g, bool stack, const double T9[3], const Draws* draws, uint64_t seed, int reps) const {
    GroupOut best;
    for (int r = 0; r < std::max(1, reps); ++r) {
        GroupOut o;
        const long long t0 = thread_cpu_ns();
        try {
            solve_group_once(g, stack, T9, draws, seed, o);
        } catch (const std::exception& e) {
            o.error = e.what();
        }
        o.cpu_ns = thread_cpu_ns() - t0;
        if (r == 0 || o.cpu_ns < best.cpu_ns) {
            const long long keep_ns = o.cpu_ns;
            best = std::move(o);
            best.cpu_ns = keep_ns;
        }
    }
    return best;
}

void Picture::solve_group_once(int g, bool stack, const double T9[3], const Draws* draws, uint64_t seed, GroupOut& out) const {
    const Net& N = net_;
    const std::vector<int>& idx = groups_.at(g);
    const int ng = static_cast<int>(idx.size());
    out.group = g;
    out.stack = stack;
    for (int a = 0; a < 3; ++a) out.T9[a] = T9[a];
    Rng rng(draws && draws->seeded ? draws->seed_e2c : mix64(seed, static_cast<uint64_t>(idx[0])));
    const bool inj = draws && draws->have;
    // ---------------------------------------------------------------- subsample + the single-panel solve h0
    if (inj) {
        out.sub = draws->sub;
    } else {
        std::vector<int> bars(ng);
        for (int q = 0; q < ng; ++q) bars[q] = N.bars[idx[q]];
        out.sub = subsample(bars, rng);
    }
    std::vector<int> gidx;
    for (int q : out.sub) gidx.push_back(idx.at(q));
    std::vector<std::array<double, 3>> zero(gidx.size(), {0.0, 0.0, 0.0});
    Problem pb(N, gidx, zero);
    pb.cnt = &out.cnt;
    out.trace = solve(pb, inj ? &draws->picks : nullptr, inj ? nullptr : &rng);
    out.h0 = ser(out.trace);
    out.n_cells = ng;
    out.n_sub = static_cast<int>(gidx.size());
    // edges, n_face, ray, cell_m
    std::vector<double> ex, ey, mx, my;
    for (int q : idx) {
        mx.push_back(N.m[2 * q]);
        my.push_back(N.m[2 * q + 1]);
        if (N.surf[q] == 0) { ex.push_back(N.s[2 * q]); ey.push_back(N.s[2 * q + 1]); }
    }
    out.n_face = static_cast<int>(ex.size());
    for (int e = 0; e < 8; ++e) out.edges[EDGES[e]] = std::vector<int>(8, 0);
    for (size_t q = 0; q < ex.size(); ++q) {
        const double x = ex[q], y = ey[q];
        const bool inner_x = std::fabs(x) < HI - 0.05, inner_y = std::fabs(y) < HI - 0.05;
        const double d[8] = {std::fabs(y + HO), inner_x ? std::fabs(y + HI) : 9.0, std::fabs(x - HO), inner_y ? std::fabs(x - HI) : 9.0,
                             std::fabs(y - HO), inner_x ? std::fabs(y - HI) : 9.0, std::fabs(x + HO), inner_y ? std::fabs(x + HI) : 9.0};
        for (int e = 0; e < 8; ++e)
            for (int b = 0; b < 8; ++b)
                if (d[e] <= DBINS[b]) out.edges[EDGES[e]][b]++;
    }
    out.ray[0] = median_of(mx);
    out.ray[1] = median_of(my);
    out.ray[2] = 1.0;
    if (out.h0.ok) {
        const Vec3& t = out.h0.t;
        out.has_cell_m = true;
        out.cell_m = std::sqrt(t[0] * t[0] + t[1] * t[1] + t[2] * t[2]) * STRIDE / cam_.f;
    }
    if (!stack) return;
    // ---------------------------------------------------------------- stack group: H = 9t / 9b
    for (int q : idx) out.n_mem_net[N.mem[q]]++;
    for (int q : idx) {
        if (N.surf[q] != 0) continue;
        const double yy = N.s[2 * q + 1];
        const bool bot = yy > HO - SEAM_BAND, top = yy < -(HO - SEAM_BAND);
        out.n_seam_bot += bot;
        out.n_seam_top += top;
        out.v9t += bot && N.mem[q] == UPPER;
        out.v9b += top && N.mem[q] == LOWER;
    }
    std::vector<uint8_t> ingroup(N.n, 0);
    for (int q : idx) ingroup[q] = 1;
    for (const char* Hn : {"9t", "9b"}) {
        const std::string H(Hn);
        if (!out.h0.ok) continue;            // hyps[H] = None
        // other member's offset in the group's own frame: 9t -> 9b at -T9; 9b -> 9t at +T9
        const double sg = H == "9t" ? -1.0 : 1.0;
        const Vec3 off_oth(sg * T9[0], sg * T9[1], sg * T9[2]);
        Problem pown(N, idx, std::vector<std::array<double, 3>>(ng, {0.0, 0.0, 0.0}));
        pown.cnt = &out.cnt;
        Mat3 R = out.h0.R;
        Vec3 t = out.h0.t;
        Hyp h = out.h0;
        bool joint = false;
        std::vector<uint8_t> cover;
        std::vector<int> oc;
        int n_raw = 0;
        double sup_o = 0.0;
        for (int rnd = 0; rnd < 2; ++rnd) {
            const Vec3 t_oth = R * off_oth + t;
            cover = ring_cover(cam_, R, t_oth);
            oc.clear();
            for (int q = 0; q < GH * GW; ++q)
                if (cover[q] && cellmap_[q] >= 0 && !ingroup[cellmap_[q]]) oc.push_back(cellmap_[q]);
            n_raw = static_cast<int>(oc.size());
            if (!oc.empty()) {        // other_votes (E2f): the vote must point at the other member's centre, nearer than at the own one
                const Vec3 t_own = R * Vec3(0.0, 0.0, 0.0) + t;
                std::vector<int> kept;
                if (!(t_oth[2] < 0.2)) {
                    double po[2], ps[2];
                    const double to[3] = {t_oth[0], t_oth[1], t_oth[2]}, tw[3] = {t_own[0], t_own[1], t_own[2]};
                    cam_.project(to, po);
                    const bool own_front = t_own[2] > 0.2;
                    if (own_front) cam_.project(tw, ps);
                    const double size = cam_.f * 2.7 / t_oth[2];
                    const double rr = std::min(120.0, std::max(16.0, 0.2 * size));
                    const double lt = std::log(t_oth[2]);
                    for (int q : oc) {
                        const double u = (STRIDE * N.is[q] + 1.5) + N.ctr[3 * q] * 64.0;
                        const double v = (STRIDE * N.js[q] + 1.5) + N.ctr[3 * q + 1] * 64.0;
                        const double d_o = std::hypot(u - po[0], v - po[1]);
                        const double d_s = own_front ? std::hypot(u - ps[0], v - ps[1]) : std::numeric_limits<double>::infinity();
                        if (d_o <= rr && d_o < d_s && std::fabs(N.ctr[3 * q + 2] - lt) <= 0.3) kept.push_back(q);
                    }
                }
                oc = kept;
            }
            sup_o = 0.0;
            if (!oc.empty()) {
                Problem po(N, oc, std::vector<std::array<double, 3>>(oc.size(), {off_oth[0], off_oth[1], off_oth[2]}));
                po.cnt = &out.cnt;
                sup_o = po.support_of(R, t);
            }
            out.ocs.push_back({H, rnd, n_raw, oc, sup_o});
            if (rnd == 1 || sup_o < JOINT_MIN) break;
            std::vector<int> cat(idx);
            cat.insert(cat.end(), oc.begin(), oc.end());
            std::vector<int> jsub;
            if (inj) {
                auto it = draws->jsub.find(H);
                if (it == draws->jsub.end()) throw std::runtime_error("injected draws: no joint subsample for " + H);
                jsub = it->second;
            } else {
                Rng rng2(draws && draws->seeded ? (H == "9t" ? draws->seed_j9t : draws->seed_j9b)
                                                : mix64(mix64(seed, static_cast<uint64_t>(idx[0])), H == "9t" ? 1 : 2));
                std::vector<int> bars;
                for (int q : cat) bars.push_back(N.bars[q]);
                jsub = subsample(bars, rng2);
            }
            out.jsubs[H] = jsub;
            std::vector<int> jidx;
            std::vector<std::array<double, 3>> joff;
            for (int q : jsub) {
                const int c = cat.at(q);
                jidx.push_back(c);
                if (ingroup[c]) joff.push_back({0.0, 0.0, 0.0});
                else joff.push_back({off_oth[0], off_oth[1], off_oth[2]});
            }
            Problem pj(N, jidx, joff);
            pj.cnt = &out.cnt;
            Sol sj = refine(pj, R, t);
            const double med = median_of(sj.d2) / MED_CHI2_2;
            const double s2 = std::isnan(med) ? 1.0 : std::max(1.0, med);
            R = sj.R;
            t = sj.t;
            h.R = round_R(R);
            h.t = round_t(t);
            h.H = sj.H;
            h.s2 = s2;
            h.n_in = sj.n_in;
            h.n_all = pj.n_all;
            h.joint = true;
            h.joint_support = sj.support;
            h.joint_n = static_cast<int>(jidx.size());
            out.joints[H] = RefineRec{-1, true, std::move(sj)};
            joint = true;
        }
        StackScore sc;
        for (int j = 2; j < GH - 2; ++j)
            for (int i = 2; i < GW - 2; ++i) {
                const int q = j * GW + i;
                if (!cover[q]) continue;
                sc.n_pred++;
                if (bg_[q]) sc.n_absent++;
            }
        sc.sup_own = pown.support_of(R, t);
        sc.sup_other = sup_o;
        sc.n_other_cells = static_cast<int>(oc.size());
        sc.n_other_raw = n_raw;
        sc.joint = joint;
        sc.score = sc.sup_own + sup_o - sc.n_absent;
        out.hyps[H] = h;
        out.scores[H] = sc;
    }
}

}  // namespace gsc
