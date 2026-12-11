// net_refine.cpp -- see net_refine.hpp. The study it reproduces: tools/fullres_refine_study.py (branch work/fullres-refine-2026-11-21,
// refine_instance and foreign_scores), with the tap's own pixel constants (the study's foreign rule ran on the 1920 frame: its pixel
// floors are halved here, its fractions of the side are kept).
#include "net_refine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>

#include <opencv2/calib3d.hpp>

#include "corners_internal.hpp"
#include "corners_pose.hpp"

namespace gv2 {

namespace {

const double kNaN = std::numeric_limits<double>::quiet_NaN();
const float kNaNf = std::numeric_limits<float>::quiet_NaN();

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

bool fin(const cv::Point2d& p) { return std::isfinite(p.x) && std::isfinite(p.y); }

// ---- a convex polygon as half-planes n . p <= c (n unit, outward): its row spans, offset by `off` (> 0 dilates, < 0 erodes; a
// dilation's corners are mitred, the strips the rule reads lie 20 % of an edge away from every corner)
struct Convex {
    int n = 0;
    double nx[4], ny[4], c[4];
    bool ok = false;
    // the x span [lo, hi] of row y; false: empty
    bool span(double y, double off, double& lo, double& hi) const {
        lo = -1e18, hi = 1e18;
        for (int i = 0; i < n; i++) {
            const double a = nx[i], r = c[i] + off - ny[i] * y;
            if (std::fabs(a) < 1e-12) {
                if (r < 0.0) return false;
                continue;
            }
            if (a > 0.0) hi = std::min(hi, r / a);
            else lo = std::max(lo, r / a);
        }
        return lo <= hi;
    }
};

Convex convex_of(const cv::Point2d q[4]) {
    Convex P;
    cv::Point2d cen(0, 0);
    for (int i = 0; i < 4; i++) cen += q[i] * 0.25;
    for (int i = 0; i < 4; i++) {
        const cv::Point2d a = q[i], b = q[(i + 1) % 4];
        const cv::Point2d d = b - a;
        const double L = std::hypot(d.x, d.y);
        if (!(L > 1e-9)) continue;
        double nx = d.y / L, ny = -d.x / L;
        if (nx * (cen.x - a.x) + ny * (cen.y - a.y) > 0.0) nx = -nx, ny = -ny;   // outward
        P.nx[P.n] = nx;
        P.ny[P.n] = ny;
        P.c[P.n] = nx * a.x + ny * a.y;
        P.n++;
    }
    P.ok = P.n >= 3;
    return P;
}

double area4(const cv::Point2d q[4]) {
    double s = 0.0;
    for (int i = 0; i < 4; i++) s += q[i].x * q[(i + 1) % 4].y - q[(i + 1) % 4].x * q[i].y;
    return 0.5 * std::fabs(s);
}

inline int dom_at(const cv::Mat& img, int x, int y) {
    const unsigned char* p = img.ptr<unsigned char>(y) + 3 * x;
    const int mx = p[0] > p[1] ? p[0] : p[1];
    return static_cast<int>(p[2]) - mx;
}

// the integer pixel range [x0, x1] of the span [lo, hi] (pixel centres), clipped to [cx0, cx1]
inline bool px_range(double lo, double hi, int cx0, int cx1, int& x0, int& x1) {
    x0 = std::max(cx0, static_cast<int>(std::ceil(lo)));
    x1 = std::min(cx1, static_cast<int>(std::floor(hi)));
    return x0 <= x1;
}

}  // namespace

NetRefineCorners::NetRefineCorners() {
    for (int k = 0; k < 8; k++) {
        uv[static_cast<size_t>(k)] = cv::Point2d(kNaN, kNaN);
        raw[static_cast<size_t>(k)] = cv::Point2d(kNaN, kNaN);
        flag[static_cast<size_t>(k)] = NetCorner::Absent;
        foreign[static_cast<size_t>(k)] = kNaNf;
        shift[static_cast<size_t>(k)] = kNaNf;
    }
}

NetRefiner::NetRefiner(const Cam& cam, const CornerConfig& cfg, const NetRefineConfig& rc) : cam_(cam), cfg_(cfg), rc_(rc) {}

// ---------------------------------------------------------------------------------------------------------------- foreign_shares
std::array<float, 8> NetRefiner::foreign_shares(const cv::Mat& img, const std::array<cv::Point2d, 8>& uv8, double k) {
    std::array<float, 8> out;
    out.fill(kNaNf);
    if (img.empty() || img.type() != CV_8UC3 || !(k > 0.0 && k < 1.0)) return out;
    bool io = true, ii = true;
    for (int i = 0; i < 4; i++) {
        ii = ii && fin(uv8[static_cast<size_t>(i)]);
        io = io && fin(uv8[static_cast<size_t>(4 + i)]);
    }
    cv::Point2d Qo[4], Qi[4];
    auto scaled = [](const cv::Point2d* q, double s, cv::Point2d* o) {
        cv::Point2d c(0, 0);
        for (int i = 0; i < 4; i++) c += q[i] * 0.25;
        for (int i = 0; i < 4; i++) o[i] = c + (q[i] - c) * s;
    };
    cv::Point2d qi[4], qo[4];
    for (int i = 0; i < 4; i++) qi[i] = uv8[static_cast<size_t>(i)], qo[i] = uv8[static_cast<size_t>(4 + i)];
    if (io) {
        for (int i = 0; i < 4; i++) Qo[i] = qo[i];
        if (ii) for (int i = 0; i < 4; i++) Qi[i] = qi[i];
        else scaled(qo, k, Qi);
    } else if (ii) {
        for (int i = 0; i < 4; i++) Qi[i] = qi[i];
        scaled(qi, 1.0 / k, Qo);
    } else {
        return out;
    }
    const int W = img.cols, H = img.rows;
    double side = 0.0;
    for (int i = 0; i < 4; i++) side += 0.25 * std::hypot(Qo[(i + 1) % 4].x - Qo[i].x, Qo[(i + 1) % 4].y - Qo[i].y);
    if (!(side > 0.0)) return out;
    // the study's ROI (the outer square's box + 0.3 side + 30 px at 1920: 15 px here), clipped to the frame
    const double pad = 0.3 * side + 15.0;
    double bx0 = 1e18, by0 = 1e18, bx1 = -1e18, by1 = -1e18;
    for (int i = 0; i < 4; i++) {
        bx0 = std::min(bx0, Qo[i].x), bx1 = std::max(bx1, Qo[i].x);
        by0 = std::min(by0, Qo[i].y), by1 = std::max(by1, Qo[i].y);
    }
    const int rx0 = static_cast<int>(std::max(0.0, std::floor(bx0 - pad))), ry0 = static_cast<int>(std::max(0.0, std::floor(by0 - pad)));
    const int rx1 = static_cast<int>(std::min(static_cast<double>(W), std::ceil(bx1 + pad))) - 1;
    const int ry1 = static_cast<int>(std::min(static_cast<double>(H), std::ceil(by1 + pad))) - 1;
    if (rx1 - rx0 + 1 < 8 || ry1 - ry0 + 1 < 8) return out;
    const Convex Co = convex_of(Qo), Ci = convex_of(Qi);
    if (!Co.ok || !Ci.ok) return out;
    const double m = std::max(2.0, 0.015 * side);       // the ring's dilation for the detection's own error (4 px / 1.5 % at 1920)
    // ---- the ring's red plateau: the median dominance of the eroded ring (an integer histogram: R - max(G, B) is in -255..255),
    // sampled on a grid fine enough for ~16k samples
    const double core_area = std::max(0.0, area4(Qo) - area4(Qi));
    const int st = std::max(1, static_cast<int>(std::floor(std::sqrt(core_area / 16384.0))));
    int hist[511] = {0};
    long n_core = 0;
    for (int y = ry0; y <= ry1; y += st) {
        double a0, a1;
        if (!Co.span(y, -m, a0, a1)) continue;
        double b0, b1;
        const bool hole = Ci.span(y, m, b0, b1);
        int x0, x1;
        if (!px_range(a0, a1, rx0, rx1, x0, x1)) continue;
        for (int x = x0; x <= x1; x += st) {
            if (hole && x >= b0 && x <= b1) continue;
            hist[dom_at(img, x, y) + 255]++;
            n_core++;
        }
    }
    if (n_core * st * st < 50) return out;              // too little ring (200 px at 1920)
    auto rank = [&](long r) {
        long s = 0;
        for (int v = 0; v < 511; v++) {
            s += hist[v];
            if (s > r) return v - 255;
        }
        return 255;
    };
    const double level = (n_core % 2) ? rank(n_core / 2) : 0.5 * (rank(n_core / 2 - 1) + rank(n_core / 2));
    if (level < 25.0) return out;
    const double red_bar = 0.5 * level;                 // red: dom > half the plateau
    const double G = 0.6 * cx::_RING_FRAC * side;       // the strips' half-width across the edge
    // ---- each square's four edge strips (a corner's two strips are the strips of its two edges: 20-80 % of an edge is the same
    // rectangle from either end), the foreign share of each
    const cv::Point2d* Q[2] = {Qi, Qo};
    for (int sq = 0; sq < 2; sq++) {
        double share[4];
        for (int e = 0; e < 4; e++) {
            share[e] = kNaN;
            const cv::Point2d a = Q[sq][e], b = Q[sq][(e + 1) % 4];
            const cv::Point2d d = b - a;
            const double L = std::hypot(d.x, d.y);
            if (L < 10.0) continue;                     // (20 px at 1920)
            const cv::Point2d u = d / L, n(-u.y, u.x);
            const cv::Point2d p0 = a + 0.2 * d, p1 = a + 0.8 * d;
            const cv::Point2d rect[4] = {p0 + G * n, p1 + G * n, p1 - G * n, p0 - G * n};
            const Convex S = convex_of(rect);
            if (!S.ok) continue;
            double sy0 = 1e18, sy1 = -1e18;
            for (const cv::Point2d& p : rect) sy0 = std::min(sy0, p.y), sy1 = std::max(sy1, p.y);
            const double strip_area = 0.6 * L * 2.0 * G;
            const int ss = std::max(1, static_cast<int>(std::floor(std::sqrt(strip_area / 8192.0))));
            long tot = 0, bad = 0;
            for (int y = std::max(ry0, static_cast<int>(std::ceil(sy0))); y <= std::min(ry1, static_cast<int>(std::floor(sy1))); y += ss) {
                double s0, s1;
                if (!S.span(y, 0.0, s0, s1)) continue;
                int x0, x1;
                if (!px_range(s0, s1, rx0, rx1, x0, x1)) continue;
                double d0, d1, e0, e1;
                const bool in_o = Co.span(y, m, d0, d1);        // the ring dilated: inside the outer square + m ...
                const bool in_i = Ci.span(y, -m, e0, e1);       // ... and not inside the inner one eroded by m
                for (int x = x0; x <= x1; x += ss) {
                    tot++;
                    const bool expected = in_o && x >= d0 && x <= d1 && !(in_i && x >= e0 && x <= e1);
                    if (!expected && dom_at(img, x, y) > red_bar) bad++;
                }
            }
            if (tot * ss * ss < 12) continue;           // (50 px at 1920)
            share[e] = static_cast<double>(bad) / static_cast<double>(tot);
        }
        for (int j = 0; j < 4; j++) {
            if (!fin(uv8[static_cast<size_t>(4 * sq + j)])) continue;
            double worst = 0.0;
            const double s_next = share[j], s_prev = share[(j + 3) % 4];
            if (std::isfinite(s_next)) worst = std::max(worst, s_next);
            if (std::isfinite(s_prev)) worst = std::max(worst, s_prev);
            out[static_cast<size_t>(4 * sq + j)] = static_cast<float>(worst);
        }
    }
    return out;
}

// ---------------------------------------------------------------------------------------------------------------- frame
void NetRefiner::frame(const cv::Mat& img, std::vector<NetRefineCorners>& inst, NetRefineStats& st) const {
    using namespace gv2::cx;
    st = NetRefineStats();
    const double t0 = now_ms();
    const double k = cfg_.inner_m / cfg_.outer_m;
    // ---- the squares to refine and their corners
    struct Sq {
        size_t i = 0;
        int base = 0;
        bool red_inside = false;
        cv::Point2d quad[4];
        cv::Point2d dirs[4];
        double lens[4] = {0, 0, 0, 0};
        double limit = 0.0, bbox[4] = {0, 0, 0, 0}, side = 0.0;
        cv::Rect crop;
        bool want[4] = {false, false, false, false};
        std::unique_ptr<RefinePlan> plan;
    };
    std::vector<Sq> sqs;
    for (size_t i = 0; i < inst.size(); i++) {
        NetRefineCorners& c = inst[i];
        c.raw = c.uv;
        for (int s = 0; s < 8; s++) {
            c.flag[static_cast<size_t>(s)] = fin(c.uv[static_cast<size_t>(s)]) ? NetCorner::Raw : NetCorner::Absent;
            c.foreign[static_cast<size_t>(s)] = kNaNf;
            c.shift[static_cast<size_t>(s)] = kNaNf;
        }
        // the range cap: the apparent range of the detection from its own corners, a pinhole's similar triangles: the depth from the
        // square's side (the larger mean of its two pairs of opposite edges: neither the roll nor a yaw or a pitch foreshortening
        // shrinks it), then along the ray through the square's centre. The outer square, or the opening / k without three outer corners.
        if (rc_.max_range_m > 0.0) {
            double range = -1.0;
            for (int t = 1; t >= 0 && range < 0.0; t--) {
                const cv::Point2d* q = &c.uv[static_cast<size_t>(4 * t)];
                int nf = 0;
                cv::Point2d cen(0.0, 0.0);
                for (int j = 0; j < 4; j++)
                    if (fin(q[j])) nf++, cen += q[j];
                if (nf < 3) continue;
                cen *= 1.0 / nf;
                double pair[2] = {0.0, 0.0};
                int npair[2] = {0, 0};
                for (int j = 0; j < 4; j++) {
                    const cv::Point2d& p0 = q[j];
                    const cv::Point2d& p1 = q[(j + 1) % 4];
                    if (!fin(p0) || !fin(p1)) continue;
                    pair[j % 2] += std::hypot(p1.x - p0.x, p1.y - p0.y), npair[j % 2]++;
                }
                double side = 0.0;
                for (int e = 0; e < 2; e++)
                    if (npair[e]) side = std::max(side, pair[e] / npair[e]);
                if (!(side > 0.0)) continue;
                const double fx = cam_.K(0, 0), fy = cam_.K(1, 1);
                const double z = fx * (t == 1 ? cfg_.outer_m : cfg_.inner_m) / side;
                const double rx = (cen.x - cam_.K(0, 2)) / fx, ry = (cen.y - cam_.K(1, 2)) / fy;
                range = z * std::sqrt(1.0 + rx * rx + ry * ry);
            }
            if (range > rc_.max_range_m) {
                for (int s = 0; s < 8; s++)
                    if (fin(c.uv[static_cast<size_t>(s)])) c.flag[static_cast<size_t>(s)] = NetCorner::Far;
                st.far++;
                continue;
            }
        }
        c.foreign = foreign_shares(img, c.uv, k);
        for (int t = 0; t < 2; t++) {
            Sq q;
            q.i = i;
            q.base = t == 0 ? 0 : 4;
            q.red_inside = t == 1;                      // the outer square's red is inside it, the opening's outside
            int nf = 0;
            double bx0 = 1e18, by0 = 1e18, bx1 = -1e18, by1 = -1e18;
            for (int j = 0; j < 4; j++) {
                q.quad[j] = c.uv[static_cast<size_t>(q.base + j)];
                if (!fin(q.quad[j])) continue;
                nf++;
                bx0 = std::min(bx0, q.quad[j].x), bx1 = std::max(bx1, q.quad[j].x);
                by0 = std::min(by0, q.quad[j].y), by1 = std::max(by1, q.quad[j].y);
            }
            if (nf < 3) continue;
            q.bbox[0] = bx0, q.bbox[1] = by0, q.bbox[2] = bx1 - bx0, q.bbox[3] = by1 - by0;
            q.side = std::max(q.bbox[2], q.bbox[3]);
            if (!RefineCtx::crop_of(img.cols, img.rows, cfg_, q.bbox, q.side, q.crop)) continue;
            square_edges(q.quad, q.dirs, q.lens);
            double sum = 0.0;
            int ng = 0;
            for (int j = 0; j < 4; j++)
                if (std::isfinite(q.lens[j])) sum += q.lens[j], ng++;
            if (ng == 0) continue;
            q.limit = std::max(8.0, cfg_.refine_max_shift_frac * (sum / ng));     // refine_quad's shift bar
            bool any = false;
            for (int j = 0; j < 4; j++) {
                const int jp = (j + 3) % 4;
                const size_t s = static_cast<size_t>(q.base + j);
                if (!(fin(q.quad[j]) && is_finite(q.dirs[j]) && is_finite(q.dirs[jp]) && std::isfinite(q.lens[j]) &&
                      std::isfinite(q.lens[jp])))
                    continue;                           // a neighbour missing: not attempted, 'r'
                st.attempted++;
                if (c.foreign[s] >= rc_.foreign_bar) {  // NaN (untestable) never fires
                    c.flag[s] = NetCorner::Foreign;
                    st.foreign++;
                    continue;
                }
                q.want[j] = true;
                any = true;
            }
            if (any) sqs.push_back(std::move(q));
        }
    }
    const double t1 = now_ms();
    st.ms_foreign = t1 - t0;
    // ---- the plans: each wanted corner's two edges as gpu::EdgeJob (CornerExtractor::plan_refine's set-up, without a mask)
    std::vector<RefinePlan*> plans;
    if (rc_.gpu && !sqs.empty()) {
        for (Sq& q : sqs) {
            q.plan.reset(new RefinePlan);
            const cv::Point2d lo(q.crop.x, q.crop.y), hi(q.crop.x + q.crop.width - 1.0, q.crop.y + q.crop.height - 1.0);
            for (int j = 0; j < 4; j++) {
                if (!q.want[j]) continue;
                const int jp = (j + 3) % 4;
                RefinePlan::Item it;
                it.r = RefineCtx::Req{q.quad[j], q.dirs[j], q.dirs[jp], q.lens[j], q.lens[jp], q.red_inside};
                cv::Point2d dirs[2], nrm[2];
                double arms[2];
                it.prep_ok = RefineCtx::measure_in(cv::Mat(), it.r, dirs, nrm, arms);
                bool gpu_ok = true;
                if (it.prep_ok) {
                    for (int e = 0; e < 2; e++) {
                        it.geom_ok[e] = edge_geom(false, lo, hi, it.r.c, dirs[e], nrm[e], arms[e], cfg_, 0, it.g[e]);
                        if (!it.geom_ok[e]) continue;
                        gpu::EdgeJob J;
                        if (!edge_job(it.g[e], it.r.c, q.crop, cfg_, J)) {
                            gpu_ok = false;
                            break;
                        }
                        it.job[e] = static_cast<int>(q.plan->jobs.size());
                        q.plan->jobs.push_back(J);
                    }
                }
                if (!gpu_ok) continue;                  // not the kernel's: the CPU measures it (RefineCtx::measure)
                q.plan->items.push_back(std::move(it));
            }
            st.gpu_edges += static_cast<int>(q.plan->jobs.size());
            plans.push_back(q.plan.get());
        }
    }
    const double t2 = now_ms();
    st.ms_plan = t2 - t1;
    if (!plans.empty() && !CornerExtractor::measure_plans(img, plans)) st.gpu_failed = true;   // nothing measured: the CPU does it
    const double t3 = now_ms();
    st.ms_gpu = t3 - t2;
    // ---- each corner: RefineCtx::corner (the GPU's passes, then the line fits and the join), the shift bar, the half pixel
    for (Sq& q : sqs) {
        NetRefineCorners& c = inst[q.i];
        RefineCtx ctx(img, cam_, cfg_, cv::Mat(), q.bbox, q.side, cv::Mat(), true);
        if (!ctx.ok) continue;
        if (q.plan && q.plan->measured && ctx.gpu_able()) ctx.plan = q.plan.get();
        for (int j = 0; j < 4; j++) {
            if (!q.want[j]) continue;
            const int jp = (j + 3) % 4;
            const size_t s = static_cast<size_t>(q.base + j);
            cv::Point2d p;
            Line2 lines[2];
            if (!ctx.corner(q.quad[j], q.dirs[j], q.dirs[jp], q.lens[j], q.lens[jp], q.red_inside, p, lines)) {
                c.flag[s] = NetCorner::NoEdge;
                st.no_edge++;
                continue;
            }
            const double sh = std::hypot(p.x - q.quad[j].x, p.y - q.quad[j].y);
            c.shift[s] = static_cast<float>(sh);
            if (!std::isfinite(sh) || sh > q.limit) {
                c.flag[s] = NetCorner::Shift;
                st.shift++;
                continue;
            }
            c.uv[s] = cv::Point2d(p.x + rc_.tap_offset_px, p.y + rc_.tap_offset_px);
            c.flag[s] = NetCorner::Refined;
            st.refined++;
        }
    }
    const double t4 = now_ms();
    st.ms_finish = t4 - t3;
    st.ms_total = t4 - t0;
}

// ---------------------------------------------------------------------------------------------------------------- weighted_refit
bool NetRefiner::weighted_refit(const std::array<cv::Point2f, 8>& uv8, const std::array<double, 8>& w8, double inner_m, double outer_m,
                                const Cam& cam, SubsetSolution& sol) {
    const std::vector<cv::Point3d> obj8 = pose::obj_gate8(inner_m, outer_m);
    std::vector<cv::Point3d> obj;
    Pts2d uv;
    std::vector<double> sw;
    for (size_t k = 0; k < 8; k++) {
        if (!sol.used_mask[k]) continue;
        if (!(std::isfinite(uv8[k].x) && std::isfinite(uv8[k].y) && std::isfinite(w8[k]) && w8[k] > 0.0)) return false;
        obj.push_back(obj8[k]);
        uv.push_back(cv::Point2d(uv8[k].x, uv8[k].y));
        sw.push_back(std::sqrt(w8[k]));
    }
    const int n = static_cast<int>(obj.size());
    if (n < 4) return false;
    cv::Vec3d rv = sol.rvec, tv = sol.tvec;
    auto cost = [&](const cv::Vec3d& r, const cv::Vec3d& t, std::vector<cv::Point2d>& proj) {
        cv::projectPoints(obj, r, t, cam.K, cam.dist, proj);
        double c = 0.0;
        for (int i = 0; i < n; i++) {
            const double ex = proj[static_cast<size_t>(i)].x - uv[static_cast<size_t>(i)].x;
            const double ey = proj[static_cast<size_t>(i)].y - uv[static_cast<size_t>(i)].y;
            c += sw[static_cast<size_t>(i)] * sw[static_cast<size_t>(i)] * (ex * ex + ey * ey);
        }
        return c;
    };
    std::vector<cv::Point2d> proj;
    double c0 = cost(rv, tv, proj);
    if (!std::isfinite(c0)) return false;
    double lambda = 1e-3;
    bool moved = false;
    for (int it = 0; it < 20; it++) {
        cv::Mat J;
        cv::projectPoints(obj, rv, tv, cam.K, cam.dist, proj, J);   // 2n x (3 + 3 + ...): drot, dt first
        cv::Matx66d A = cv::Matx66d::zeros();
        cv::Vec6d g(0, 0, 0, 0, 0, 0);
        for (int i = 0; i < n; i++) {
            const double w = sw[static_cast<size_t>(i)] * sw[static_cast<size_t>(i)];
            const double e[2] = {proj[static_cast<size_t>(i)].x - uv[static_cast<size_t>(i)].x, proj[static_cast<size_t>(i)].y - uv[static_cast<size_t>(i)].y};
            for (int r = 0; r < 2; r++) {
                const double* jr = J.ptr<double>(2 * i + r);
                for (int a = 0; a < 6; a++) {
                    g[a] += w * jr[a] * e[r];
                    for (int b = 0; b < 6; b++) A(a, b) += w * jr[a] * jr[b];
                }
            }
        }
        bool stepped = false;
        for (int tries = 0; tries < 8 && !stepped; tries++) {
            cv::Matx66d Al = A;
            for (int a = 0; a < 6; a++) Al(a, a) += lambda * std::max(A(a, a), 1e-12);
            cv::Vec6d dx;
            if (!cv::solve(Al, -g, dx, cv::DECOMP_CHOLESKY)) {
                lambda *= 10.0;
                continue;
            }
            const cv::Vec3d r1(rv[0] + dx[0], rv[1] + dx[1], rv[2] + dx[2]), t1(tv[0] + dx[3], tv[1] + dx[4], tv[2] + dx[5]);
            std::vector<cv::Point2d> p1;
            const double c1 = cost(r1, t1, p1);
            if (std::isfinite(c1) && c1 < c0) {
                const double rel = (c0 - c1) / std::max(c0, 1e-300);
                rv = r1, tv = t1, c0 = c1;
                lambda = std::max(lambda * 0.1, 1e-9);
                stepped = moved = true;
                if (rel < 1e-12) it = 1000;
            } else {
                lambda *= 10.0;
            }
        }
        if (!stepped) break;
    }
    if (!moved || !(tv[2] > 0.0)) return false;
    const bool grav = sol.gravity;
    const std::array<bool, 8> mask = sol.used_mask;
    sol = pose::make_solution(obj, uv, rv, tv, cam, &mask);
    sol.gravity = grav;
    return true;
}

}  // namespace gv2
