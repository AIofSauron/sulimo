// flight_client/gate_corners_v2.py :454-541, :1335-1434, :1466-1854, :1871-1944 --
// THE ORCHESTRATION: the three coarse quads, their refinement-then-ranking, the line method,
// the per-corner refinement, the concentric derivation, and the subset PnP as QA.
//
// CORNERS ARE THE PRODUCT (py module docstring): nothing here deletes a corner it has
// measured. The square-level tests only choose BETWEEN coarse quads, the refiner is per
// corner, and the subset PnP only demotes (vis 2 -> 1).
//
// The PnP layer is corners_pose.hpp (gv2::pose::) and is NOT re-implemented here.
#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include <opencv2/imgproc.hpp>

#include "../detector/npcompat.hpp"
#include "corners_internal.hpp"
#include "threads_v2.hpp"
#include "corners_pose.hpp"

namespace gv2 {
namespace cx {

namespace {

const double kNaN = std::numeric_limits<double>::quiet_NaN();

// py: the edge bucket order used in every reason string
const char* const kEdgeNames[4] = {"top", "right", "bottom", "left"};
// tag indices: 0 = "inner", 1 = "outer" (the order _refine_all walks them in)
enum { kInner = 0, kOuter = 1 };
const char* const kTagNames[2] = {"inner", "outer"};

inline double norm_d(const cv::Point2d& a, const cv::Point2d& b) {
    return npc::norm2(a.x - b.x, a.y - b.y);
}

// py `_as_pts` (:1466) followed by the float32 -> float64 promotion every caller does.
void as_pts(const Pts2f& in, Pts2d& out) {
    out.clear();
    out.reserve(in.size());
    for (size_t i = 0; i < in.size(); i++)
        out.push_back(cv::Point2d(static_cast<double>(in[i].x), static_cast<double>(in[i].y)));
}

}  // namespace

// ==========================================================================================
// py _pick_tl_tr_br_bl (:461): TL smallest (u+v), BR largest, TR largest (u-v), BL smallest.
// ==========================================================================================
bool pick_tl_tr_br_bl(const Pts2d& p, cv::Point2d out[4]) {
    const size_t n = p.size();
    if (n == 0) return false;
    size_t i_smin = 0, i_smax = 0, i_dmin = 0, i_dmax = 0;
    double smin = p[0].x + p[0].y, smax = smin;
    double dmin = p[0].x - p[0].y, dmax = dmin;
    for (size_t i = 1; i < n; i++) {
        const double s = p[i].x + p[i].y;
        const double d = p[i].x - p[i].y;
        if (s < smin) {                     // np.argmin / np.argmax keep the FIRST extremum
            smin = s;
            i_smin = i;
        }
        if (s > smax) {
            smax = s;
            i_smax = i;
        }
        if (d < dmin) {
            dmin = d;
            i_dmin = i;
        }
        if (d > dmax) {
            dmax = d;
            i_dmax = i;
        }
    }
    const size_t idx[4] = {i_smin, i_dmax, i_smax, i_dmin};
    for (int a = 0; a < 4; a++)             // py: `if len(set(idx)) != 4: return None`
        for (int b = a + 1; b < 4; b++)
            if (idx[a] == idx[b]) return false;
    for (int a = 0; a < 4; a++) out[a] = p[idx[a]];
    return true;
}

// ==========================================================================================
// py _quad_from_contour (:483) / _hull_extreme_quad (:471) / _quad_candidates (:502)
// ==========================================================================================
namespace {

// py :483 -- hull, the widening epsilon ladder, a CONVEX 4-gon, then the TL,TR,BR,BL order.
// `hull_io` is the caller's cache of cv::convexHull(contour): the "extremes" candidate needs
// the hull of the SAME contour, so it is computed once. `have_hull` says whether it is filled.
bool quad_from_contour(const std::vector<cv::Point2f>& contour, double min_area,
                       std::vector<cv::Point2f>& hull_io, bool& have_hull, cv::Point2d out[4]) {
    const double area = cv::contourArea(contour);
    if (area < min_area) return false;
    const double peri = cv::arcLength(contour, true);
    if (peri <= 0) return false;
    std::vector<cv::Point2f>& hull = hull_io;
    std::vector<cv::Point2f> approx;
    if (!have_hull) {
        cv::convexHull(contour, hull);
        have_hull = true;
    }
    static const double fracs[6] = {0.02, 0.03, 0.05, 0.08, 0.12, 0.18};
    Pts2d q4(4);
    for (int i = 0; i < 6; i++) {
        cv::approxPolyDP(hull, approx, fracs[i] * peri, true);
        if (approx.size() == 4 && cv::isContourConvex(approx)) {
            for (int k = 0; k < 4; k++)
                q4[static_cast<size_t>(k)] = cv::Point2d(static_cast<double>(approx[k].x),
                                                         static_cast<double>(approx[k].y));
            if (pick_tl_tr_br_bl(q4, out)) return true;
        }
    }
    return false;
}

}  // namespace

// py _quad_candidates (:502). THREE, and the third matters: approxPolyDP is right whenever
// the shape really is a quadrilateral, minAreaRect keeps a bitten corner, and the hull's
// extremes still bracket a rounded ring. Nothing here decides which case it is in -- the PnP
// residual does (py :515).
void quad_candidates(const Pts2d& pts, double min_area, std::vector<QuadCand>& out) {
    out.clear();
    std::vector<cv::Point2f> cont;                       // py: `np.asarray(pts, np.float32)`
    cont.reserve(pts.size());
    for (size_t i = 0; i < pts.size(); i++)
        cont.push_back(cv::Point2f(static_cast<float>(pts[i].x), static_cast<float>(pts[i].y)));

    // py :519-529 -- `add(q, tag)`
    auto add = [&out](const cv::Point2d q[4], const char* tag) {
        for (int i = 0; i < 4; i++)
            if (!is_finite(q[i])) return;                // py: `np.all(np.isfinite(q))`
        for (size_t s = 0; s < out.size(); s++) {
            double mx = 0.0;
            for (int i = 0; i < 4; i++) {
                mx = std::max(mx, std::fabs(out[s].q[i].x - q[i].x));
                mx = std::max(mx, std::fabs(out[s].q[i].y - q[i].y));
            }
            if (mx < 0.5) return;
        }
        QuadCand c;
        c.tag = tag;
        for (int i = 0; i < 4; i++) c.q[i] = q[i];
        out.push_back(c);
    };

    cv::Point2d q[4];
    std::vector<cv::Point2f> hull;                       // computed at most ONCE per contour
    bool have_hull = false;
    if (quad_from_contour(cont, min_area, hull, have_hull, q)) add(q, "approx");
    try {                                                // py :532-536
        cv::RotatedRect rr = cv::minAreaRect(cont);
        cv::Mat box;
        cv::boxPoints(rr, box);                          // 4x2 CV_32F
        Pts2d bp(4);
        for (int i = 0; i < 4; i++)
            bp[static_cast<size_t>(i)] =
                cv::Point2d(static_cast<double>(box.at<float>(i, 0)),
                            static_cast<double>(box.at<float>(i, 1)));
        if (pick_tl_tr_br_bl(bp, q)) add(q, "minrect");
    } catch (const cv::Exception&) {
    }
    try {                                                // py :537-540
        if (!have_hull) {                                // only when the ladder above bailed
            cv::convexHull(cont, hull);                  // out before reaching convexHull
            have_hull = true;
        }
        if (hull.size() >= 4) {                          // py _hull_extreme_quad's `len(p) < 4`
            Pts2d hp;
            hp.reserve(hull.size());
            for (size_t i = 0; i < hull.size(); i++)
                hp.push_back(cv::Point2d(static_cast<double>(hull[i].x),
                                         static_cast<double>(hull[i].y)));
            if (pick_tl_tr_br_bl(hp, q)) add(q, "extremes");
        }
    } catch (const cv::Exception&) {
    }
}

// ==========================================================================================
// py _near_border (:1422) / _inside_frame (:1430)
// ==========================================================================================
bool near_border(const Pts2d& p, double w, double h, double margin) {
    if (p.empty()) return true;
    for (size_t i = 0; i < p.size(); i++)
        if (p[i].x < margin || p[i].y < margin || p[i].x > w - 1 - margin ||
            p[i].y > h - 1 - margin)
            return true;
    return false;
}

bool inside_frame(const cv::Point2d& p, double w, double h, double margin) {
    return margin <= p.x && p.x <= w - 1 - margin && margin <= p.y && p.y <= h - 1 - margin;
}

// ==========================================================================================
// py _refine_quad (:1335): every corner of one coarse quad onto the image's own edges. A
// corner the image cannot confirm keeps its coarse value -- the quad is never discarded whole.
// ==========================================================================================
// (2026-11-21) the corners refine_quad(ctx, quad, red_inside, ...) asks ctx for, in its order (RefineCtx::prefetch)
void refine_quad_reqs(const cv::Point2d quad[4], bool red_inside, std::vector<RefineCtx::Req>& out) {
    cv::Point2d dirs[4];
    double lens[4];
    square_edges(quad, dirs, lens);
    bool any = false;
    for (int i = 0; i < 4; i++) any = any || std::isfinite(lens[i]);
    if (!any) return;                                    // refine_quad's ngood == 0
    for (int j = 0; j < 4; j++) {
        const int jp = (j + 3) % 4;
        if (!(is_finite(dirs[j]) && is_finite(dirs[jp]))) continue;
        out.push_back(RefineCtx::Req{quad[j], dirs[j], dirs[jp], lens[j], lens[jp], red_inside});
    }
}

void refine_quad(const RefineCtx* ctx, const cv::Point2d quad[4], bool red_inside,
                 const CornerConfig& cfg, cv::Point2d out[4], bool mask[4], double& max_shift) {
    for (int i = 0; i < 4; i++) {
        out[i] = quad[i];
        mask[i] = false;
    }
    max_shift = kNaN;
    if (ctx == nullptr || !ctx->ok) return;
    cv::Point2d dirs[4];
    double lens[4];
    square_edges(quad, dirs, lens);
    double good[4];
    int ngood = 0;
    for (int i = 0; i < 4; i++)
        if (std::isfinite(lens[i])) good[ngood++] = lens[i];
    if (ngood == 0) return;                              // py :1350
    const double limit =
        std::max(8.0, cfg.refine_max_shift_frac * npc::np_mean(good, ngood));
    if (ctx->pool != nullptr) {
        // (2026-11-21) the four corners are independent (each from this quad alone): measured on the pool first
        // (RefineCtx::prefetch: the same values, the first of any sharing a memo key as the loop below would measure it)
        std::vector<RefineCtx::Req> reqs;
        refine_quad_reqs(quad, red_inside, reqs);
        ctx->prefetch(reqs);
    }
    double worst = 0.0;
    bool any = false;
    for (int j = 0; j < 4; j++) {
        const int jp = (j + 3) % 4;                      // py: `(j - 1) % 4`
        if (!(is_finite(dirs[j]) && is_finite(dirs[jp]))) continue;
        cv::Point2d p;
        Line2 lines[2];
        if (!ctx->corner(quad[j], dirs[j], dirs[jp], lens[j], lens[jp], red_inside, p, lines))
            continue;
        const double shift = norm_d(p, quad[j]);
        if (!std::isfinite(shift) || shift > limit) continue;
        out[j] = p;
        mask[j] = true;
        any = true;
        if (shift > worst) worst = shift;                // py: `worst = max(worst, shift)`
    }
    max_shift = any ? worst : kNaN;
}

// ==========================================================================================
// py _rank_quad_candidates (:1371): the three coarse quads -> the one the IMAGE supports,
// ALREADY REFINED. A ballooned minAreaRect fits IPPE_SQUARE at ~0 px whatever the blob looks
// like, so the sort key is (corners NOT confirmed, residual) and ties go to the seeder's own
// order, which prefers the polygon fit.
// ==========================================================================================
QuadPick::QuadPick() {
    for (int i = 0; i < 4; i++) {
        q[i] = cv::Point2d(kNaN, kNaN);
        rmask[i] = false;
    }
}

bool rank_quad_candidates(const std::vector<QuadCand>& cands, double size_m, const Cam& cam,
                          const RefineCtx* ctx, bool red_inside, const CornerConfig& cfg,
                          const SpeedConfig& speed, QuadPick& out) {
    ProfTimer _ptr(PV_COR_RANK);
    struct Scored {
        int n_unconf;
        double reproj;
        int rank;
        const char* name;
        cv::Point2d q[4];
        bool rmask[4];
        bool solved;
        std::vector<SubsetSolution> sols;
    };
    // One quad, refined exactly as the loop below refines it.
    const auto refine_one = [&](size_t rank) {
        Scored s;
        s.rank = static_cast<int>(rank);
        s.name = cands[rank].tag;
        s.solved = false;
        double sh = 0.0;
        if (ctx != nullptr && cfg.refine) {
            ProfTimer _pt(PV_COR_REFQ);
            refine_quad(ctx, cands[rank].q, red_inside, cfg, s.q, s.rmask, sh);
        } else {
            for (int i = 0; i < 4; i++) {
                s.q[i] = cands[rank].q[i];
                s.rmask[i] = false;
            }
        }
        (void)sh;                                        // py: `_sh` is discarded
        int conf = 0;
        for (int i = 0; i < 4; i++) conf += s.rmask[i] ? 1 : 0;
        s.n_unconf = 4 - conf;
        s.reproj = 0.0;
        return s;
    };
    // Every quad must be REFINED, because n_unconf -- the first key -- is a property of the
    // refinement. The SOLVE is what costs (IPPE + up to 15 polished solvePnP), and a quad
    // whose n_unconf is not the minimum of the solved set can neither be `best` (the key is
    // lexicographic, so a larger n_unconf loses whatever its residual) nor enter the tie set
    // (which tests `n_unconf != best.n_unconf -> continue`). So the quads are grouped by
    // n_unconf and only the lowest group is solved; the next group is reached only when EVERY
    // quad of the one above came back with no solutions (the py's `sols.empty() -> continue`,
    // which is exactly what keeps such a quad out of `scored`). Within a group the walk stays
    // in rank order, so `best` (first strict minimum of reproj) and the tie pick (lowest rank)
    // see the same sequence they saw before.
    std::vector<Scored> refined;
    refined.reserve(cands.size());

    // APPROXIMATION, off by default (SpeedConfig::rank_early_accept): the rank-0 quad is the
    // polygon fit, the seeder's own best guess. When the refiner confirms all four of its
    // corners on the image AND its IPPE residual is inside cfg.trusted_reproj_px, the other
    // coarse quads are neither refined nor solved. Not exact: a later quad could still have
    // won the 1.25x tie on rank order -- but only among quads that are ALSO 4/4 confirmed,
    // and the tie-break prefers the lower rank, which this quad already is; what it can lose
    // is a lower-residual 4/4 quad that would have beaten it on `reproj`.
    if (speed.rank_early_accept && !cands.empty()) {
        refined.push_back(refine_one(0));
        Scored& s0 = refined[0];
        if (s0.n_unconf == 0) {
            pc_add(PC_SQ_RANK, 1);
            { ProfTimer _pt(PV_COR_SOLVESQ); s0.sols = pose::solve_square(s0.q, size_m, cam); }
            s0.solved = true;                            // never solved twice
            if (!s0.sols.empty() && s0.sols[0].reproj_max_px <= cfg.trusted_reproj_px) {
                out.name = s0.name;
                for (int i = 0; i < 4; i++) {
                    out.q[i] = s0.q[i];
                    out.rmask[i] = s0.rmask[i];
                }
                out.reproj = s0.sols[0].reproj_max_px;
                out.sols = std::move(s0.sols);
                return true;
            }
        }
    }
    // (2026-11-21) every corner the loop below refines, measured on the pool first (RefineCtx::prefetch: the same values)
    if (ctx != nullptr && cfg.refine && ctx->pool != nullptr && refined.size() < cands.size()) {
        std::vector<RefineCtx::Req> reqs;
        for (size_t rank = refined.size(); rank < cands.size(); rank++) refine_quad_reqs(cands[rank].q, red_inside, reqs);
        ctx->prefetch(reqs);
    }
    for (size_t rank = refined.size(); rank < cands.size(); rank++)
        refined.push_back(refine_one(rank));

    std::vector<Scored> scored;
    scored.reserve(refined.size());
    bool level_seen = false;                             // (counters only) a lower level had quads
    for (int level = 0; level <= 4 && scored.empty(); level++) {
        bool any_here = false;
        for (size_t i = 0; i < refined.size(); i++) {    // rank order within the level
            Scored& s = refined[i];
            if (s.n_unconf != level) continue;
            any_here = true;
            if (!s.solved) {
                pc_add(PC_SQ_RANK, 1);
                if (level_seen) pc_add(PC_SQ_LATE, 1);
                { ProfTimer _pt(PV_COR_SOLVESQ); s.sols = pose::solve_square(s.q, size_m, cam); }
                s.solved = true;
            }
            if (s.sols.empty()) continue;                // py :1405-1406
            s.reproj = s.sols[0].reproj_max_px;
            scored.push_back(std::move(s));
        }
        level_seen = level_seen || any_here;
    }
    if (scored.empty()) return false;
    // py :1411 -- `min(scored, key=lambda x: (x[0], x[1]))`; Python's min keeps the FIRST
    // minimum and tuple comparison is lexicographic (a NaN residual never compares less).
    size_t best = 0;
    for (size_t i = 1; i < scored.size(); i++) {
        const bool less = (scored[i].n_unconf < scored[best].n_unconf) ||
                          (scored[i].n_unconf == scored[best].n_unconf &&
                           scored[i].reproj < scored[best].reproj);
        if (less) best = i;
    }
    const double tol = std::max(0.5, 1.25 * scored[best].reproj);
    size_t pick = best;
    bool have_tied = false;
    for (size_t i = 0; i < scored.size(); i++) {         // py :1413-1414
        if (scored[i].n_unconf != scored[best].n_unconf) continue;
        if (!(scored[i].reproj <= tol)) continue;
        if (!have_tied || scored[i].rank < scored[pick].rank) {
            have_tied = true;
            pick = i;
        }
    }
    out.name = scored[pick].name;
    for (int i = 0; i < 4; i++) {
        out.q[i] = scored[pick].q[i];
        out.rmask[i] = scored[pick].rmask[i];
    }
    out.sols = std::move(scored[pick].sols);
    out.reproj = scored[pick].reproj;
    return true;
}

// ==========================================================================================
// py _refine_all (:1871): refine every present corner the quad ranking has not already
// confirmed. Each corner is its own call, which is what lets a square down to two corners, or
// one filled in from the concentric square, still be confirmed (D-84/D-96).
// ==========================================================================================
void refine_all(const RefineCtx& ctx, std::array<cv::Point2f, 8>& uv8, std::array<int, 8>& vis8,
                std::array<std::string, 8>& src8, std::vector<std::string>& reasons,
                const CornerConfig& cfg, double side_outer, const cv::Point2d line_dirs[2][4],
                bool skip_outer) {
    const int* slots_of[2] = {INNER_IDX, OUTER_IDX};
    cv::Point2d geom_d[2][4];
    double geom_l[2][4];
    for (int t = 0; t < 2; t++) {                        // py :1884, inner then outer
        cv::Point2d q[4];
        for (int i = 0; i < 4; i++) {
            const int s = slots_of[t][i];
            q[i] = cv::Point2d(static_cast<double>(uv8[static_cast<size_t>(s)].x),
                               static_cast<double>(uv8[static_cast<size_t>(s)].y));
        }
        square_edges(q, geom_d[t], geom_l[t]);
        for (int i = 0; i < 4; i++)                      // py :1888-1891 -- a fitted edge with
            if (!is_finite(geom_d[t][i]) && is_finite(line_dirs[t][i]))   // no corner still
                geom_d[t][i] = line_dirs[t][i];                           // has a direction
    }
    cv::Point2d fill_d[2][4];
    double fill_l[2][4];
    for (int t = 0; t < 2; t++) {                        // py :1894-1899
        const int other = (t == kInner) ? kOuter : kInner;
        const double scale = (t == kInner) ? _CONCENTRIC_K : 1.0 / _CONCENTRIC_K;
        const double fb = side_outer * ((t == kInner) ? _CONCENTRIC_K : 1.0);
        for (int i = 0; i < 4; i++) {
            fill_d[t][i] = geom_d[t][i];
            fill_l[t][i] = geom_l[t][i];
        }
        fill_edges(fill_d[t], fill_l[t], geom_d[other], geom_l[other], scale, fb);
    }
    for (int t = 0; t < 2; t++) {                        // py :1901, inner (red OUTSIDE) first
        if (skip_outer && t == kOuter) continue;         // the complete path owns them
        const bool red_inside = (t == kOuter);
        cv::Point2d* dirs = fill_d[t];
        double* lens = fill_l[t];
        double good[4];
        int ngood = 0;
        for (int i = 0; i < 4; i++)
            if (std::isfinite(lens[i])) good[ngood++] = lens[i];
        const double side = ngood ? npc::np_mean(good, ngood) : side_outer;
        const double limit = std::max(8.0, cfg.refine_max_shift_frac * side);
        for (int j = 0; j < 4; j++) {
            const size_t k = static_cast<size_t>(slots_of[t][j]);
            if (vis8[k] != 1 || !is_finite(uv8[k])) continue;   // absent, or already vis 2
            const int jp = (j + 3) % 4;
            if (!(is_finite(dirs[j]) && is_finite(dirs[jp]))) {
                reasons.push_back(
                    fmt("%s: no edge directions available -> not refined, vis 1", kSlotNames[k]));
                continue;
            }
            const cv::Point2d c(static_cast<double>(uv8[k].x), static_cast<double>(uv8[k].y));
            cv::Point2d p;
            Line2 lines[2];
            if (!ctx.corner(c, dirs[j], dirs[jp], lens[j], lens[jp], red_inside, p, lines)) {
                reasons.push_back(
                    fmt("%s: edges not measurable -> coarse kept, vis 1", kSlotNames[k]));
                continue;
            }
            const double moved = norm_d(p, c);
            if (!std::isfinite(moved) || moved > limit) {
                reasons.push_back(fmt("%s: refinement moved %.2f px > the %.1f px limit "
                                      "-> coarse kept, vis 1",
                                      kSlotNames[k], moved, limit));
                continue;
            }
            uv8[k] = cv::Point2f(static_cast<float>(p.x), static_cast<float>(p.y));
            vis8[k] = 2;
            const std::string& sk = src8[k];
            if (!(sk.size() >= 8 && sk.compare(sk.size() - 8, 8, "+refined") == 0))
                src8[k] = sk + "+refined";
            reasons.push_back(
                fmt("%s: edge-refined, moved %.2f px -> vis 2", kSlotNames[k], moved));
            if (!inside_frame(p, ctx.w, ctx.h, cfg.border_margin_px))
                reasons.push_back(fmt("%s: FLAG within %.0f px of the frame edge after "
                                      "refinement (kept)",
                                      kSlotNames[k], cfg.border_margin_px));
            // py :1939-1943 -- the fitted lines say which way the edges run NOW; keep the sign
            const int e_i[2] = {j, jp};
            const cv::Point2d prior[2] = {dirs[j], dirs[jp]};
            for (int q = 0; q < 2; q++) {
                cv::Point2d fd = lines[q].d;
                if (npc::dot2(fd.x, fd.y, prior[q].x, prior[q].y) < 0.0)
                    fd = cv::Point2d(-fd.x, -fd.y);
                dirs[e_i[q]] = fd;
            }
        }
    }
}

}  // namespace cx

// ==========================================================================================
// py extract_corners (:1473) -- the public entry point, gv2::CornerExtractor
// ==========================================================================================
CornerExtractor::CornerExtractor(const Cam& cam, const CornerConfig& cfg)
    : cam_(cam), cfg_(cfg) {}

GateCorners CornerExtractor::extract_corners(const cv::Mat& img_bgr,
                                             const GateCandidate& cand,
                                             const cv::Mat& dom_frame,
                                             const aigp::Upright* up, const cx::RefinePlan* plan) const {
    using namespace gv2::cx;
    const CornerConfig& cfg = cfg_;
    const double h_img = static_cast<double>(img_bgr.rows);
    const double w_img = static_cast<double>(img_bgr.cols);
    const Cam& cam = cam_;

    const double _t_prep = prof_on ? prof_clock() : 0.0;
    GateCorners gc;                                      // uv8 = NaN, vis8 = 0, src8 = "none"
    std::array<cv::Point2f, 8>& uv8 = gc.uv8;
    std::array<int, 8>& vis8 = gc.vis8;
    std::array<std::string, 8>& src8 = gc.src8;
    std::vector<std::string>& reasons = gc.reasons;
    const double margin = cfg.border_margin_px;

    const cv::Mat& mask = cand.mask;
    Pts2d outer_all, outer_free_raw, outer_free, hole_all, hole_free;
    as_pts(cand.outer_all_pts, outer_all);
    as_pts(cand.outer_pts, outer_free_raw);
    const bool has_outer_all = !outer_all.empty();       // py `_as_pts` -> None when empty
    for (size_t i = 0; i < outer_free_raw.size(); i++) { // py :1496-1499
        const cv::Point2d& p = outer_free_raw[i];
        if (p.x >= margin && p.y >= margin && p.x <= w_img - 1 - margin &&
            p.y <= h_img - 1 - margin)
            outer_free.push_back(p);
    }
    bool has_hole_all = false;
    if (cand.hole_pts.has_value()) {
        as_pts(*cand.hole_pts, hole_all);
        has_hole_all = !hole_all.empty();
    }
    if (has_hole_all) {                                  // py :1501-1505
        for (size_t i = 0; i < hole_all.size(); i++) {
            const cv::Point2d& p = hole_all[i];
            if (p.x >= margin && p.y >= margin && p.x <= w_img - 1 - margin &&
                p.y <= h_img - 1 - margin)
                hole_free.push_back(p);
        }
    } else {
        hole_all.clear();
    }

    // py :1509-1526 -- bbox is (x0, y0, x1, y1) with the max EXCLUSIVE; NOT (x, y, w, h).
    const double bx = static_cast<double>(cand.bbox[0]);
    const double by = static_cast<double>(cand.bbox[1]);
    const double bw = static_cast<double>(cand.bbox[2]) - bx;
    const double bh = static_cast<double>(cand.bbox[3]) - by;
    const cv::Point2d bbox_centre(bx + 0.5 * bw, by + 0.5 * bh);
    cv::Point2d centre;
    if (has_hole_all) {
        centre = mean_axis0(hole_all);
    } else {
        // py :1531-1540 -- the ring's own centre of mass beats the bbox centre once the blob
        // is clipped or still carries a neighbour.
        centre = bbox_centre;
        if (!mask.empty()) {
            // The candidate mask is a full-frame canvas of zeros with the component's pixels
            // painted inside its bbox (segment_v2 _make_candidate), and `cand.bbox` IS the
            // bounding box of those pixels. A binary moment is an exact integer sum over the
            // non-zero pixels, so the moments of the bbox crop shifted by the crop origin are
            // the same doubles the full-frame call returns:
            //     m00 = m00_c, m10 = m10_c + x0 * m00_c, m01 = m01_c + y0 * m00_c.
            const cv::Rect roi =
                cv::Rect(cand.bbox[0], cand.bbox[1], cand.bbox[2] - cand.bbox[0],
                         cand.bbox[3] - cand.bbox[1]) &
                cv::Rect(0, 0, mask.cols, mask.rows);
            if (roi.width > 0 && roi.height > 0) {
                const cv::Moments m = cv::moments(mask(roi), true);
                if (m.m00 > 0) {
                    const double m10 = m.m10 + static_cast<double>(roi.x) * m.m00;
                    const double m01 = m.m01 + static_cast<double>(roi.y) * m.m00;
                    centre = cv::Point2d(m10 / m.m00, m01 / m.m00);
                }
            } else {
                const cv::Moments m = cv::moments(mask, true);
                if (m.m00 > 0) centre = cv::Point2d(m.m10 / m.m00, m.m01 / m.m00);
            }
        }
    }

    double side_outer = cand.est_outer_side_px;
    if (!(side_outer > 0)) side_outer = std::max(bw, bh);
    const bool merged_junk = cand.merged_junk;

    // py :1547-1551 -- OUTER first, then INNER
    struct Square {
        int tag;
        const int* slots;
        double size_m;
        const Pts2d* pts_all;
        bool has_all;
        const Pts2d* pts_free;
        double side_px;
    };
    const Square squares[2] = {
        {kOuter, OUTER_IDX, cfg.outer_m, &outer_all, has_outer_all, &outer_free, side_outer},
        {kInner, INNER_IDX, cfg.inner_m, &hole_all, has_hole_all, &hole_free,
         side_outer * _CONCENTRIC_K}};

    // ---------------- 0. the COMPLETE-BLOB path (corners_complete.cpp) --------------------
    // A whole single gate frame is what v1's regime 1 assumes, and on one v1 is the better
    // detector: its outer quad, its DET_EDGE_REFINE and its 4-point IPPE fit. The test is
    // geometric (contour clear of the frame edge, nothing merged or split off, one opening
    // whose area is the concentric square's share of the quad, the ring full, the quad a
    // square frame's) and the quad it needs is v1's own, so both are computed here, once.
    bool complete = false;
    cv::Point2d v1q[4];
    bool v1q_refined = false;
    if (cfg.complete_blob_path && has_outer_all && outer_all.size() >= 8) {
        std::string why;
        if (!v1_outer_quad(outer_all, cam, cfg, v1q))
            why = "no convex 4-gon on the outer contour";
        else
            complete = complete_blob(cand, outer_all, outer_free, v1q, cfg, w_img, h_img, why);
        reasons.push_back(fmt("complete-blob test: %s -> %s", why.c_str(),
                              complete ? "the classical outer quad, if the image will refine it"
                                       : "v2's own paths"));
        // v1's regime 1 REFINES the quad onto the image's own edges when it can
        // (DET_EDGE_REFINE) and KEEPS THE COARSE QUAD when it cannot -- `if refined is not
        // None`, gate_detector.py:4917. Both halves are v1, so the complete path takes both.
        // MEASURED (0130, 200 frames at step 6, 198 selected blobs): the four sides are
        // measurable on 60 and not on 138.
        //
        // The first build of this path did keep the coarse quad and regressed hard
        // (FLOOR 3413 -> 3634, POISON-N 158 -> 540) -- but that build had NO seam test, so it
        // was feeding v1's quad half-gates whose outline was a third seam (0122 f184: 17.4 px
        // of IPPE residual, 7.76 m against the whole blob's 8.20 m). With
        // complete_free_boundary_min in place the coarse quad is only ever taken on a whole
        // outline, which is v1's own case. Section 3 of stage1_contour_quad.md has both.
        if (complete) {
            cv::Point2d rq[4];
            if (cfg.refine && v1_refine_quad_edges(img_bgr, cam, v1q, rq)) {
                // The refine is also the METER for the mask's erosion (corners_complete.cpp):
                // record what it just moved, per side, before v1q becomes the refined quad.
                double dmeas[4], mean_side = 0.0;
                if (measure_edge_bias(v1q, rq, dmeas, mean_side) && mean_side > 1.0) {
                    const double kk = cfg.outer_m > 0.0 ? cfg.inner_m / cfg.outer_m : 0.555;
                    const double ring_w = 0.5 * (1.0 - kk) * mean_side;
                    const double cap = cfg.complete_debias_max_ring_frac * ring_w;
                    for (int k = 0; k < 4; k++)
                        if (std::fabs(dmeas[k]) <= cap)   // bigger than that is not an erosion
                            bias_.add(k, dmeas[k], mean_side, cfg.complete_debias_alpha);
                    if (cfg.complete_debias_path)      // the meter's own log, off with it
                    reasons.push_back(fmt("edge-bias meter: side %.1f px, this blob moved "
                                          "[%.2f %.2f %.2f %.2f] px = [%.4f %.4f %.4f %.4f] "
                                          "of side; session [%.2f %.2f %.2f %.2f] px "
                                          "[%.4f %.4f %.4f %.4f] n=%d",
                                          mean_side, dmeas[0], dmeas[1], dmeas[2], dmeas[3],
                                          dmeas[0] / mean_side, dmeas[1] / mean_side,
                                          dmeas[2] / mean_side, dmeas[3] / mean_side,
                                          bias_.px[0], bias_.px[1], bias_.px[2], bias_.px[3],
                                          bias_.frac[0], bias_.frac[1], bias_.frac[2],
                                          bias_.frac[3], bias_.n[0]));
                }
                double moved = 0.0;
                for (int k = 0; k < 4; k++) {
                    moved = std::max(moved, norm_d(rq[k], v1q[k]));
                    v1q[k] = rq[k];
                }
                v1q_refined = true;
                reasons.push_back(fmt("outer: the classical edge refinement moved the quad "
                                      "%.2f px -> all four corners confirmed", moved));
            } else if (cfg.complete_debias_path &&
                       bias_.ready(cfg.complete_debias_min_n) &&
                       debias_quad(v1q, bias_, cfg, reasons)) {
                // The refiner could not measure THIS blob's edges, but the erosion it would
                // have measured is the same threshold on the same mask that the blobs it
                // COULD measure went through. Apply that, and say so: the corners stay
                // vis 1 (nothing on this blob's own image confirmed them).
                v1q_refined = false;
            } else {
                // v1 keeps the coarse quad here (`if refined is not None`,
                // gate_detector.py:4917) and v2 does NOT, because it measurably loses:
                // allowing it costs +213 FLOOR frames in the 120-250 px bucket against
                // v2's own three ranked, per-corner-refined quads, for -43 POISON
                // (stage1_contour_quad.md section 3). The bare approxPolyDP quad is the
                // MASK's boundary; v1 only gets away with it because it has nothing better.
                complete = false;
                reasons.push_back("outer: the classical edge refinement found fewer than four "
                                  "measurable sides -> v2's own paths after all");
            }
        }
    }

    std::vector<SubsetSolution> sq_sols[2];              // [kInner], [kOuter]
    cv::Point2d line_dirs[2][4];
    for (int t = 0; t < 2; t++)
        for (int i = 0; i < 4; i++) line_dirs[t][i] = cv::Point2d(kNaN, kNaN);
    LineInfo outer_line_info;
    bool have_outer_line_info = false;

    // py :1556 -- the context (and its one red-dominance crop) is built ONLY when refining
    const double bbox4[4] = {bx, by, bw, bh};
    std::unique_ptr<RefineCtx> ctx;
    if (cfg.refine) { ProfTimer _pt(PV_COR_CTX);
        ctx.reset(new RefineCtx(img_bgr, cam, cfg, mask, bbox4, side_outer, dom_frame)); }
    if (ctx) ctx->refine_samples = speed_.refine_samples;   // SpeedConfig knob, 0 = the py
    if (ctx) ctx->pool = pool_.get();                      // RefineCtx::prefetch's (null: none)
    if (ctx && plan && plan->measured && ctx->gpu_able()) ctx->plan = plan;   // v3_gpu_refine
    const RefineCtx* ctxp = ctx.get();
    if (cfg.refine && !ctx->ok)
        reasons.push_back("refine: crop too small, no refinement this candidate");

    if (prof_on) prof[PV_COR_PREP] += prof_clock() - _t_prep;
    const double _t_sq = prof_on ? prof_clock() : 0.0;
    // ---------------- 1. coarse corners, per square ---------------------------------------
    // (2026-11-21) The two squares are independent: each writes its own four slots, its own sq_sols / line_dirs entry and
    // its own reasons (appended outer then inner, as the serial loop appends them); `complete` and outer_line_info are the
    // OUTER square's alone, and the refiner's memo is kept per red_inside (RefineCtx::memo_), the one thing they share. So
    // with a pool the inner square runs beside the outer one -- the same corners, solutions and reasons.
    std::vector<std::string> sq_reasons[2];
    const auto square = [&](int si) {
        std::vector<std::string>& reasons = sq_reasons[si];
        const Square& sq = squares[si];
        const char* tag = kTagNames[sq.tag];
        if (!sq.has_all || sq.pts_all->size() < 8) {     // py :1563
            reasons.push_back(fmt("%s: no usable boundary (%d pts) -> no coarse corners", tag,
                                  sq.has_all ? static_cast<int>(sq.pts_all->size()) : 0));
            return;
        }
        const bool clipped = near_border(*sq.pts_all, w_img, h_img, margin);
        bool cut[4];
        cut_sides(*sq.pts_all, w_img, h_img, margin, sq.side_px, cut);
        if (cut[0] || cut[1] || cut[2] || cut[3]) {
            std::vector<std::string> names;
            for (int e = 0; e < 4; e++)
                if (cut[e]) names.push_back(kEdgeNames[e]);
            reasons.push_back(fmt("%s: cut by the frame on %s -> those sides have no edge "
                                  "and their corners stay absent",
                                  tag, py_list_repr(names).c_str()));
        }
        const bool forced = (sq.tag == kOuter && merged_junk);
        bool filled = false;
        // The complete-blob path owns the OUTER square: v1's quad, already edge-refined.
        // Its IPPE pair still goes through pose::solve_square, so pick_twin can resolve the
        // twofold ambiguity against the inner square the loop below measures.
        if (complete && sq.tag == kOuter) {
            std::vector<SubsetSolution> sols;
            pc_add(PC_SQ_COMPLETE, 1);
            { ProfTimer _pt(PV_COR_SOLVESQ); sols = pose::solve_square(v1q, sq.size_m, cam); }
            if (sols.empty()) {
                complete = false;                        // v2's own paths take it after all
                reasons.push_back("outer: the classical quad failed PnP -> v2's own paths");
            } else {
                for (int k = 0; k < 4; k++) {
                    const size_t s = static_cast<size_t>(sq.slots[k]);
                    uv8[s] = cv::Point2f(static_cast<float>(v1q[k].x),
                                         static_cast<float>(v1q[k].y));
                    vis8[s] = v1q_refined ? 2 : 1;
                    src8[s] = v1q_refined ? "quad+refined" : "quad";
                }
                sq_sols[kOuter] = sols;
                filled = true;
                reasons.push_back(fmt("outer: whole ring -> the classical contour quad, "
                                      "%d/4 corners confirmed on the image and %.2f px "
                                      "IPPE residual",
                                      v1q_refined ? 4 : 0, sols[0].reproj_max_px));
            }
        }
        if (!filled && !clipped && !forced) {
            std::vector<QuadCand> cands;
            if (plan && plan->has_quads[si]) {
                cands = plan->quads[si];                 // plan_refine's: the same call on the same points
            } else {
                ProfTimer _pt(PV_COR_QUADS);
                quad_candidates(*sq.pts_all, cfg.min_quad_area_px, cands);
            }
            QuadPick best;
            if (rank_quad_candidates(cands, sq.size_m, cam, ctxp, sq.tag == kOuter, cfg,
                                     speed_, best)) {
                int nconf = 0;
                for (int k = 0; k < 4; k++) {
                    const size_t s = static_cast<size_t>(sq.slots[k]);
                    uv8[s] = cv::Point2f(static_cast<float>(best.q[k].x),
                                         static_cast<float>(best.q[k].y));
                    vis8[s] = best.rmask[k] ? 2 : 1;
                    src8[s] = best.rmask[k] ? "quad+refined" : "quad";
                    nconf += best.rmask[k] ? 1 : 0;
                }
                sq_sols[sq.tag] = best.sols;
                filled = true;
                reasons.push_back(fmt("%s: unclipped, %d quad candidate(s), '%s' won with "
                                      "%d/4 corners confirmed on the image and %.2f px "
                                      "IPPE residual",
                                      tag, static_cast<int>(cands.size()), best.name, nconf,
                                      best.reproj));
                if (nconf < 4) {
                    std::vector<std::string> names;
                    for (int k = 0; k < 4; k++)
                        if (!best.rmask[k]) names.push_back(kSlotNames[sq.slots[k]]);
                    reasons.push_back(fmt("%s: %s not confirmed by the refiner -> kept "
                                          "coarse, vis 1",
                                          tag, py_list_repr(names).c_str()));
                }
            } else {
                reasons.push_back(fmt("%s: unclipped but all %d quad candidate(s) failed "
                                      "PnP -> line method",
                                      tag, static_cast<int>(cands.size())));
            }
        } else if (!filled) {
            const std::string why =
                forced ? std::string("merged_junk")
                       : fmt("boundary within %.0f px of a frame edge", margin);
            reasons.push_back(fmt("%s: %s -> line method", tag, why.c_str()));
        }
        if (!filled) {
            LineInfo info;
            { ProfTimer _pt(PV_COR_LINES);
              line_corners(*sq.pts_free, centre, cam, cfg, 0.5 * sq.side_px, w_img, h_img, cut,
                           info); }
            for (int i = 0; i < 4; i++) line_dirs[sq.tag][i] = info.dirs[i];
            std::vector<std::string> got;
            for (int k = 0; k < 4; k++) {
                if (!info.has_corner[k]) continue;
                const size_t s = static_cast<size_t>(sq.slots[k]);
                uv8[s] = cv::Point2f(static_cast<float>(info.corner[k].x),
                                     static_cast<float>(info.corner[k].y));
                vis8[s] = 1;
                src8[s] = "line";
                got.push_back(kSlotNames[s]);
            }
            std::vector<std::string> ed;
            for (size_t e = 0; e < info.edges.size(); e++)
                ed.push_back(kEdgeNames[info.edges[e]]);
            const std::string got_s =
                got.empty() ? std::string("no corner") : py_list_repr(got);
            reasons.push_back(fmt("%s line: %d run(s), %d segment(s), edges %s -> %s", tag,
                                  info.n_runs, info.n_segs, py_list_repr(ed).c_str(),
                                  got_s.c_str()));
            for (size_t i = 0; i < info.why.size(); i++)
                reasons.push_back(fmt("%s line: %s", tag, info.why[i].c_str()));
            if (got.size() == 4) {
                cv::Point2d uv4[4];
                for (int k = 0; k < 4; k++) {
                    const size_t s = static_cast<size_t>(sq.slots[k]);
                    uv4[k] = cv::Point2d(static_cast<double>(uv8[s].x),
                                         static_cast<double>(uv8[s].y));
                }
                pc_add(PC_SQ_LINE, 1);
                sq_sols[sq.tag] = pose::solve_square(uv4, sq.size_m, cam);
            }
            if (sq.tag == kOuter) {
                outer_line_info = info;
                have_outer_line_info = true;
            }
        }
    };
    if (pool_ && pool_->threads() > 1)
        pool_->run(2, square);
    else
        for (int si = 0; si < 2; si++) square(si);
    for (int si = 0; si < 2; si++) reasons.insert(reasons.end(), sq_reasons[si].begin(), sq_reasons[si].end());

    if (prof_on) prof[PV_COR_SQLOOP] += prof_clock() - _t_sq;
    // ------- 1b. the opening off the outer contour, when it has no own (py :1635) ----------
    // A clipped ring is ONE contour around both squares, so the opening still has a boundary
    // although findContours gives it no child. Taken only when at least two buckets really
    // did hold two rails a ring's thickness apart.
    if (!has_hole_all && have_outer_line_info && outer_line_info.two_rails >= 2) {
        std::vector<std::string> got_in;
        for (int k = 0; k < 4; k++) {
            const size_t s = static_cast<size_t>(INNER_IDX[k]);
            if (vis8[s] != 0 || !outer_line_info.has_corner_inner[k]) continue;
            uv8[s] = cv::Point2f(static_cast<float>(outer_line_info.corner_inner[k].x),
                                 static_cast<float>(outer_line_info.corner_inner[k].y));
            vis8[s] = 1;
            src8[s] = "line";
            got_in.push_back(kSlotNames[s]);
        }
        const std::string got_s =
            got_in.empty() ? std::string("no corner") : py_list_repr(got_in);
        reasons.push_back(fmt("inner: no hole contour, but the outer contour holds a second "
                              "rail on %d edge(s) -> %s",
                              outer_line_info.two_rails, got_s.c_str()));
        if (got_in.size() == 4) {
            cv::Point2d uv4[4];
            for (int k = 0; k < 4; k++) {
                const size_t s = static_cast<size_t>(INNER_IDX[k]);
                uv4[k] = cv::Point2d(static_cast<double>(uv8[s].x),
                                     static_cast<double>(uv8[s].y));
            }
            pc_add(PC_SQ_LINE, 1);
            sq_sols[kInner] = pose::solve_square(uv4, cfg.inner_m, cam);
        }
    }

    // The complete path's twin pick (step 4) must be made against MEASURED inner corners:
    // the derivation below can overwrite an unconfirmed inner corner with the outer pose's
    // own projection, and picking the twin that produced them would be circular.
    std::array<cv::Point2f, 8> uv8_measured = uv8;

    // ---------------- 1c. the square-pair consistency rule (corners_complete.cpp) ---------
    {
        std::string why;
        const int bad = demote_inconsistent_square(uv8, vis8, src8, sq_sols[kInner],
                                                   sq_sols[kOuter], cfg, complete, why);
        if (bad >= 0) {
            sq_sols[bad].clear();                // its IPPE pair described a quad we no
                                                 // longer stand behind
            reasons.push_back(fmt("squares: %s", why.c_str()));
        }
    }

    // ---------------- 2. derive the missing square (py :1653) -----------------------------
    if (cfg.derive_missing_square) {
        ProfTimer _ptd(PV_COR_DERIVE);
        struct Derive {
            int tag_m;
            const int* slots_m;
            double size_m;
            int tag_s;
        };
        const Derive ds[2] = {{kOuter, OUTER_IDX, cfg.outer_m, kInner},
                              {kInner, INNER_IDX, cfg.inner_m, kOuter}};
        for (int di = 0; di < 2; di++) {
            const Derive& dv = ds[di];
            bool any_missing = false, any_unconf = false;
            for (int k = 0; k < 4; k++) {
                const size_t s = static_cast<size_t>(dv.slots_m[k]);
                if (vis8[s] == 0) any_missing = true;
                // an UNCONFIRMED corner is a candidate for the override below
                const std::string& sk = src8[s];
                const bool refined =
                    sk.size() >= 8 && sk.compare(sk.size() - 8, 8, "+refined") == 0;
                if (vis8[s] == 1 && !refined) any_unconf = true;
            }
            if ((!any_missing && !any_unconf) || sq_sols[dv.tag_s].empty()) continue;
            const std::vector<cv::Point3d> obj_m = pose::obj_square(dv.size_m);
            std::pair<std::optional<SubsetSolution>, std::string> tw =
                pose::pick_twin(sq_sols[dv.tag_s], uv8, dv.slots_m, obj_m, cam);
            if (!tw.first.has_value()) continue;
            const SubsetSolution& sol = *tw.first;
            Pts2d proj;
            pose::project(obj_m, sol.rvec, sol.tvec, cam, proj);
            std::vector<std::string> done, off, over;
            // py :1691 -- guarded on the SOURCE square being fully confirmed and its own fit
            // trustworthy, so a poor pose cannot overwrite measurements.
            const int* src_slots = (dv.tag_s == kInner) ? INNER_IDX : OUTER_IDX;
            bool src_conf = true;
            for (int k = 0; k < 4; k++)
                if (vis8[static_cast<size_t>(src_slots[k])] != 2) src_conf = false;
            if (src_conf && sol.reproj_max_px <= cfg.trusted_reproj_px) {
                const double side_m =
                    side_outer * ((dv.tag_m == kInner) ? _CONCENTRIC_K : 1.0);
                const double far = std::max(3.0, 0.02 * std::max(1.0, side_m));
                for (int k = 0; k < 4; k++) {
                    const size_t s = static_cast<size_t>(dv.slots_m[k]);
                    const std::string& sk = src8[s];
                    const bool refined =
                        sk.size() >= 8 && sk.compare(sk.size() - 8, 8, "+refined") == 0;
                    if (vis8[s] != 1 || refined) continue;
                    const double dd = npc::norm2(static_cast<double>(uv8[s].x) - proj[k].x,
                                                 static_cast<double>(uv8[s].y) - proj[k].y);
                    if (dd <= far) continue;
                    if (!inside_frame(proj[k], w_img, h_img, margin)) continue;
                    uv8[s] = cv::Point2f(static_cast<float>(proj[k].x),
                                         static_cast<float>(proj[k].y));
                    src8[s] = "derived";
                    over.push_back(kSlotNames[s]);
                }
            }
            for (int k = 0; k < 4; k++) {
                const size_t s = static_cast<size_t>(dv.slots_m[k]);
                if (vis8[s] != 0) continue;              // never overwrite a measurement
                if (inside_frame(proj[k], w_img, h_img, margin)) {
                    uv8[s] = cv::Point2f(static_cast<float>(proj[k].x),
                                         static_cast<float>(proj[k].y));
                    vis8[s] = 1;
                    src8[s] = "derived";
                    done.push_back(kSlotNames[s]);
                } else {
                    off.push_back(kSlotNames[s]);
                }
            }
            const std::string done_s =
                done.empty() ? std::string("nothing") : py_list_repr(done);
            std::string tail_off, tail_over;
            if (!off.empty())
                tail_off = fmt("; %s project off frame -> absent", py_list_repr(off).c_str());
            if (!over.empty())
                tail_over = fmt("; %s were unconfirmed and disagreed with the model -> "
                                "overruled by it",
                                py_list_repr(over).c_str());
            reasons.push_back(fmt("%s: derived %s through the %s pose (%s)%s%s",
                                  kTagNames[dv.tag_m], done_s.c_str(), kTagNames[dv.tag_s],
                                  tw.second.c_str(), tail_off.c_str(), tail_over.c_str()));
        }
    }

    // ---------------- 3. per-corner edge refinement ---------------------------------------
    if (cfg.refine && ctx && ctx->ok) { ProfTimer _pt(PV_COR_REFALL);
        // On the complete path the OUTER square is v1's and its IPPE pair was solved from
        // exactly those four corners; letting the per-corner refiner move them would leave
        // uv8 and sq_sols[kOuter] describing different quads. The inner square is refined
        // as always.
        refine_all(*ctx, uv8, vis8, src8, reasons, cfg, side_outer, line_dirs, complete); }

    // ---------------- 4. subset PnP as QA, then leave-one-out (py :1726) -------------------
    ProfTimer _pts(PV_COR_SUBSET);
    std::optional<SubsetSolution> pose_out;
    std::vector<int> demoted;
    bool trusted = false;
    gc.pose_in_sq[kInner] = sq_sols[kInner];
    gc.pose_in_sq[kOuter] = sq_sols[kOuter];
    gc.pose_in_measured = uv8_measured;
    gc.pose_in_complete = complete;
    pose_stage(uv8, vis8, src8, reasons, sq_sols, uv8_measured, complete, pose_out, trusted, demoted, up);

    gc.pose = pose_out;
    gc.pose_trusted = trusted;
    gc.demoted = demoted;
    gc.cand = cand;
    return gc;
}


void RefinePlanFree::operator()(cx::RefinePlan* p) const { delete p; }

// (2026-11-21, v3_gpu_refine) What extract_corners' square loop will hand rank_quad_candidates, made from the same points by the
// same calls: per square that reaches the quad ranking (a boundary of 8 points or more, not near the frame's border, the outer
// not merged junk), its coarse quads (quad_candidates) and every corner of every one of them (refine_quad_reqs), each with the
// set-up of its two edges as RefineCtx::measure would make it (measure_in, edge_geom) and their GPU jobs. A superset: the
// complete-blob path may own the outer square, and rank_early_accept may stop after the first quad; a planned corner nobody
// asks for costs the GPU a warp and nothing else.
RefinePlanPtr CornerExtractor::plan_refine(const cv::Mat& img_bgr, const GateCandidate& cand) const {
    using namespace gv2::cx;
    const CornerConfig& cfg = cfg_;
    if (!cfg.refine || cfg.refine_chroma || cfg.refine_linear || img_bgr.empty()) return RefinePlanPtr();
    const double h_img = static_cast<double>(img_bgr.rows);
    const double w_img = static_cast<double>(img_bgr.cols);
    const double margin = cfg.border_margin_px;
    Pts2d outer_all, hole_all;
    as_pts(cand.outer_all_pts, outer_all);
    const bool has_outer_all = !outer_all.empty();
    bool has_hole_all = false;
    if (cand.hole_pts.has_value()) {
        as_pts(*cand.hole_pts, hole_all);
        has_hole_all = !hole_all.empty();
    }
    // extract_corners' bbox and outer side, and RefineCtx's crop of them
    const double bx = static_cast<double>(cand.bbox[0]);
    const double by = static_cast<double>(cand.bbox[1]);
    const double bw = static_cast<double>(cand.bbox[2]) - bx;
    const double bh = static_cast<double>(cand.bbox[3]) - by;
    double side_outer = cand.est_outer_side_px;
    if (!(side_outer > 0)) side_outer = std::max(bw, bh);
    const double bbox4[4] = {bx, by, bw, bh};
    cv::Rect crop;
    if (!RefineCtx::crop_of(img_bgr.cols, img_bgr.rows, cfg, bbox4, side_outer, crop)) return RefinePlanPtr();
    const cv::Point2d lo(crop.x, crop.y);
    const cv::Point2d hi(crop.x + crop.width - 1.0, crop.y + crop.height - 1.0);
    RefinePlanPtr plan(new RefinePlan);
    struct Sq {
        const Pts2d* pts;
        bool has;
        bool red_inside;
    };
    const Sq sqs[2] = {{&outer_all, has_outer_all, true}, {&hole_all, has_hole_all, false}};   // squares[0] outer, [1] inner
    std::vector<RefineCtx::Req> reqs;
    for (int si = 0; si < 2; si++) {
        const Sq& sq = sqs[si];
        if (!sq.has || sq.pts->size() < 8) continue;                     // "no usable boundary"
        if (near_border(*sq.pts, w_img, h_img, margin)) continue;        // clipped: the line method
        if (si == 0 && cand.merged_junk) continue;                       // forced: the line method
        {
            ProfTimer _pq(PV_COR_QUADS);
            quad_candidates(*sq.pts, cfg.min_quad_area_px, plan->quads[si]);
        }
        plan->has_quads[si] = true;
        reqs.clear();
        for (const QuadCand& q : plan->quads[si]) refine_quad_reqs(q.q, sq.red_inside, reqs);
        for (const RefineCtx::Req& r : reqs) {
            // RefineCtx::valid_req (ok is the crop above)
            if (!(is_finite(r.c) && is_finite(r.d_next) && is_finite(r.d_prev) && std::isfinite(r.arm_next) &&
                  std::isfinite(r.arm_prev)))
                continue;
            if (plan->find(r) >= 0) continue;
            RefinePlan::Item it;
            it.r = r;
            cv::Point2d dirs[2], nrm[2];
            double arms[2];
            it.prep_ok = RefineCtx::measure_in(cand.mask, r, dirs, nrm, arms);
            bool gpu_ok = true;
            if (it.prep_ok) {
                for (int e = 0; e < 2; e++) {
                    it.geom_ok[e] = edge_geom(false, lo, hi, r.c, dirs[e], nrm[e], arms[e], cfg, speed_.refine_samples, it.g[e]);
                    if (!it.geom_ok[e]) continue;
                    gpu::EdgeJob J;
                    if (!edge_job(it.g[e], r.c, crop, cfg, J)) {
                        gpu_ok = false;
                        break;
                    }
                    it.job[e] = static_cast<int>(plan->jobs.size());
                    plan->jobs.push_back(J);
                }
            }
            if (!gpu_ok) {   // not the GPU's: the CPU measures it (its jobs, if any, are simply never read)
                it.job[0] = it.job[1] = -1;
                continue;
            }
            plan->items.push_back(std::move(it));
        }
    }
    if (!plan->has_quads[0] && !plan->has_quads[1]) return RefinePlanPtr();
    return plan;
}

bool CornerExtractor::measure_plans(const cv::Mat& img_bgr, const std::vector<cx::RefinePlan*>& plans) {
    std::vector<const gpu::EdgeJob*> jobs;
    std::vector<int> counts;
    std::vector<gpu::EdgeRes*> res;
    for (cx::RefinePlan* p : plans) {
        if (p == nullptr) continue;
        p->res.assign(p->jobs.size(), gpu::EdgeRes());
        if (p->jobs.empty()) continue;
        jobs.push_back(p->jobs.data());
        counts.push_back(static_cast<int>(p->jobs.size()));
        res.push_back(p->res.data());
    }
    if (!jobs.empty() && !gpu::refine_edges(img_bgr, cx::remap_bilin_table(), jobs.data(), counts.data(), res.data(),
                                            static_cast<int>(jobs.size())))
        return false;
    for (cx::RefinePlan* p : plans)
        if (p != nullptr) {
            p->measured = true;
            pc_add(PC_GPU_EDGES, static_cast<double>(p->jobs.size()));
        }
    return true;
}

// Step 4 of extract_corners, moved out unchanged (the block between `ProfTimer _pts` and
// `gc.pose = pose_out`) so it can run on corners that came from elsewhere:
// tools/learned/eval/pose_stage.py, through NativeV2.pose_stage (gate_v2_native.cpp).
// sq_sols[kInner], sq_sols[kOuter]: each square's IPPE pair, as extract_corners built them.
void CornerExtractor::pose_stage(std::array<cv::Point2f, 8>& uv8, std::array<int, 8>& vis8,
                                 const std::array<std::string, 8>& src8,
                                 std::vector<std::string>& reasons,
                                 const std::vector<SubsetSolution>* sq_sols,
                                 const std::array<cv::Point2f, 8>& uv8_measured, bool complete,
                                 std::optional<SubsetSolution>& pose_out, bool& trusted,
                                 std::vector<int>& demoted, const aigp::Upright* up,
                                 bool occluded, const aigp::Upright* up_fit) const {
    using namespace gv2::cx;
    const CornerConfig& cfg = cfg_;
    const Cam& cam = cam_;
    std::array<bool, 8> present{}, independent{}, confirmed{}, fit_mask{};
    int n_present = 0, n_indep = 0;
    for (size_t k = 0; k < 8; k++) {
        present[k] = (vis8[k] >= 1) && is_finite(uv8[k]);
        // py :1742 -- A POSE MUST NOT BE FITTED TO ITS OWN OUTPUT. 'derived+refined' is NOT
        // in this class: the refiner relocated it onto the image's own crossings.
        independent[k] = present[k] && (src8[k] != "derived");
        n_present += present[k] ? 1 : 0;
        n_indep += independent[k] ? 1 : 0;
    }
    const bool circular = (n_present > 0) && (n_indep < 4);
    fit_mask = circular ? present : independent;
    if (circular) {
        reasons.push_back(fmt("pose: only %d of %d corner(s) are independent of the "
                              "concentric model -> the fit cannot be trusted",
                              n_indep, n_present));
    } else if (n_indep < n_present) {
        reasons.push_back(fmt("pose: %d unrefined derived corner(s) held out of the fit "
                              "(they are model output, not measurements)",
                              n_present - n_indep));
    }
    // THE COMPLETE-BLOB PATH's fit: v1's four outer corners and nothing else. The inner
    // corners stay measured, stay in uv8 and still resolve the IPPE twin through pick_twin,
    // but they may not enter the fit: the mask's hole boundary is not the gate's inner edge,
    // and the 6-12 px bias that follows is exactly what pushes an 8-point fit past the
    // trusted_reproj_px bar on a gate whose range is right (summary.md §6,
    // nested_candidate_mechanism.md). A 4-point square fit cannot fail that bar.
    if (complete && !circular && !sq_sols[kOuter].empty()) {
        bool all_outer = true;
        for (int k = 0; k < 4; k++)
            if (!fit_mask[static_cast<size_t>(OUTER_IDX[k])]) all_outer = false;
        // AND the inner square must be independently MEASURED. Not for the fit -- it is held
        // out of that -- but for the NORMAL: a 4-point planar square's normal is twofold
        // ambiguous under IPPE and only a second depth cue in the same plane breaks it
        // (corners_complete.cpp orient_from_two_depths). With no measured inner square there
        // is no second cue, so this blob may not have v1's 4-point fit at all; v2's own
        // 8-point machinery takes it, exactly as on origin/main.
        bool all_inner = true;
        if (cfg.complete_two_depth_normal)
            for (int k = 0; k < 4; k++)
                if (!independent[static_cast<size_t>(INNER_IDX[k])]) all_inner = false;
        if (!all_outer || !all_inner) {
            complete = false;
            if (all_outer)
                reasons.push_back("pose: whole ring, but the inner square is not "
                                  "independently measured -> no second depth cue to break "
                                  "the outer square's twofold normal, so v2's own 8-point "
                                  "fit takes it");
        } else {
            int dropped = 0;
            std::array<bool, 8> only_outer{};
            for (size_t k = 0; k < 8; k++) {
                const bool is_outer = (k >= 4);
                if (fit_mask[k] && !is_outer) dropped++;
                only_outer[k] = is_outer && fit_mask[k];
            }
            if (dropped > 0)
                reasons.push_back(fmt("pose: whole ring -> the classical 4-point fit on the "
                                      "outer square; %d measured inner corner(s) held out of "
                                      "it (the mask's hole boundary is not the gate's inner "
                                      "edge, and its bias may not push a right answer past "
                                      "the %.1f px bar)",
                                      dropped, cfg.trusted_reproj_px));
            fit_mask = only_outer;
        }
    }
    // py :1754 -- THE REFINER'S VERDICT IS EVIDENCE: the fit prefers the confirmed corners
    // whenever four of them exist.
    int n_fit = 0, n_conf_fit = 0;
    std::array<bool, 8> conf_fit{};
    for (size_t k = 0; k < 8; k++) {
        confirmed[k] = present[k] && (vis8[k] == 2);
        conf_fit[k] = fit_mask[k] && confirmed[k];
        n_fit += fit_mask[k] ? 1 : 0;
        n_conf_fit += conf_fit[k] ? 1 : 0;
    }
    const bool conf_only = (n_conf_fit >= 4) && (n_conf_fit < n_fit);
    if (conf_only) {
        reasons.push_back(fmt("pose: %d refiner-confirmed corner(s) available -> the %d "
                              "unconfirmed one(s) are held out of the fit",
                              n_conf_fit, n_fit - n_conf_fit));
        fit_mask = conf_fit;
        n_fit = n_conf_fit;
    }
    std::set<int> idx;
    for (int k = 0; k < 8; k++)
        if (fit_mask[static_cast<size_t>(k)]) idx.insert(k);
    const SubsetSolution* init = nullptr;
    if (!sq_sols[kOuter].empty()) init = &sq_sols[kOuter][0];
    else if (!sq_sols[kInner].empty()) init = &sq_sols[kInner][0];

    const std::set<int> outer_set(OUTER_IDX, OUTER_IDX + 4);
    const std::set<int> inner_set(INNER_IDX, INNER_IDX + 4);
    // CornerConfig::occlusion_fit: an instance with a corner held out as hidden behind a nearer ring is fitted on the corners
    // that remain by the upright prior (a vertical plane, yaw only), whose residual at gravity_reproj_px is the consistency
    // test. A free 8-point PnP absorbs one wrong corner through tilt and yaw at 1-1.6 px; the prior cannot.
    const bool occ_fit = cfg.occlusion_fit && occluded && up_fit != nullptr && idx.size() >= 4;
    bool occ_ok = false;
    if (occ_fit) {
        std::optional<SubsetSolution> gp = pose::gravity_pose(uv8, fit_mask, cfg.inner_m, cfg.outer_m, cam, up_fit->down_cv);
        if (!gp.has_value()) {
            reasons.push_back(fmt("occlusion fit: no unambiguous upright solution from %d admitted corner(s) -> no pose",
                                  static_cast<int>(idx.size())));
        } else if (!(gp->reproj_max_px <= cfg.gravity_reproj_px && gp->facing > 0)) {
            reasons.push_back(fmt("occlusion fit: %d admitted corner(s), %.2f px max (bar %.2f), facing %+d -> inconsistent, "
                                  "no pose", gp->n_pts, gp->reproj_max_px, cfg.gravity_reproj_px, static_cast<int>(gp->facing)));
        } else {
            pose_out = gp;
            occ_ok = true;
            reasons.push_back(fmt("occlusion fit: %d admitted corner(s) and the vertical, %.2f px max, %.3f m, "
                                  "normal (%.2f, %.2f, %.2f)", pose_out->n_pts, pose_out->reproj_max_px, pose_out->range_m,
                                  pose_out->normal_cam[0], pose_out->normal_cam[1], pose_out->normal_cam[2]));
        }
    } else if (idx.size() < 4) {
        reasons.push_back(fmt("pose: %d corner(s) < 4 -> no pose, corners kept",
                              static_cast<int>(idx.size())));
    } else if (idx == outer_set && !sq_sols[kOuter].empty()) {
        std::pair<std::optional<SubsetSolution>, std::string> tw =
            pose::pick_twin(sq_sols[kOuter], complete ? uv8_measured : uv8, INNER_IDX,
                            pose::obj_square(cfg.inner_m), cam);
        pose_out = pose::relabel(tw.first, fit_mask);
        if (pose_out.has_value())
            reasons.push_back(fmt("pose: only the outer square -> its own IPPE solution "
                                  "(%s), %.2f px, %.3f m",
                                  tw.second.c_str(), pose_out->reproj_max_px,
                                  pose_out->range_m));
        // THE NORMAL COMES FROM BOTH SQUARES. The range and the residual above are the outer
        // square's -- v1's refined quad, the 4-point fit that cannot fail the residual bar --
        // but its ORIENTATION is a coin toss between two IPPE twins, so it is re-solved over
        // all eight measured corners and only the rotation is taken. Unavailable (a corner
        // is not a measurement, the solve failed, the ranges disagree) means this blob should
        // not have been on the complete path at all, and the complete override above already
        // refuses it; the guard here is the second half of the same rule.
        if (complete && pose_out.has_value())
            orient_from_two_depths(uv8_measured, independent, cfg, cam, *pose_out, reasons);
    } else if (idx == inner_set && !sq_sols[kInner].empty()) {
        std::pair<std::optional<SubsetSolution>, std::string> tw =
            pose::pick_twin(sq_sols[kInner], uv8, OUTER_IDX, pose::obj_square(cfg.outer_m), cam);
        pose_out = pose::relabel(tw.first, fit_mask);
        if (pose_out.has_value())
            reasons.push_back(fmt("pose: only the inner square -> its own IPPE solution "
                                  "(%s), %.2f px, %.3f m",
                                  tw.second.c_str(), pose_out->reproj_max_px,
                                  pose_out->range_m));
    } else {
        std::pair<std::optional<SubsetSolution>, std::vector<int>> lo =
            pose::leave_one_out(uv8, fit_mask, cfg, cam, speed_, init);
        pose_out = lo.first;
        demoted = lo.second;
        if (!pose_out.has_value()) {
            reasons.push_back(fmt("pose: subset PnP over %d corner(s) failed or is "
                                  "degenerate -> no pose, corners kept",
                                  static_cast<int>(idx.size())));
        } else {
            reasons.push_back(
                fmt("pose: subset PnP over %d of %d corner(s), %.2f px max, %.3f m, "
                    "normal (%.2f, %.2f, %.2f)",
                    pose_out->n_pts, static_cast<int>(idx.size()), pose_out->reproj_max_px,
                    pose_out->range_m, pose_out->normal_cam[0], pose_out->normal_cam[1],
                    pose_out->normal_cam[2]));
        }
    }
    // DET_V3_GRAVITY_POSE (gate_corners_v2.extract_corners): where no pose was found, three or more refiner-confirmed
    // corners and the frame's vertical give one (gate_gravity_pose.py), accepted at gravity_reproj_px and facing.
    bool gravity_ok = false;
    if (!occ_fit && !pose_out.has_value() && cfg.gravity_pose && up != nullptr) {
        std::array<bool, 8> gmask{};
        int n_g = 0;
        for (size_t k = 0; k < 8; k++) {
            gmask[k] = fit_mask[k] && confirmed[k];
            n_g += gmask[k] ? 1 : 0;
        }
        if (n_g >= 3) {
            std::optional<SubsetSolution> gp =
                pose::gravity_pose(uv8, gmask, cfg.inner_m, cfg.outer_m, cam, up->down_cv);
            if (!gp.has_value()) {
                reasons.push_back(fmt("gravity pose: no unambiguous solution from %d confirmed corner(s)", n_g));
            } else if (!(gp->reproj_max_px <= cfg.gravity_reproj_px && gp->facing > 0)) {
                reasons.push_back(fmt("gravity pose: %d corner(s), %.2f px max (bar %.2f), facing %+d -> refused",
                                      gp->n_pts, gp->reproj_max_px, cfg.gravity_reproj_px, static_cast<int>(gp->facing)));
            } else {
                pose_out = gp;
                gravity_ok = true;
                reasons.push_back(fmt("gravity pose: %d confirmed corner(s) and the vertical, %.2f px max, %.3f m, "
                                      "normal (%.2f, %.2f, %.2f)",
                                      pose_out->n_pts, pose_out->reproj_max_px, pose_out->range_m,
                                      pose_out->normal_cam[0], pose_out->normal_cam[1], pose_out->normal_cam[2]));
            }
        }
    }
    // DET_V3_GRAVITY_DROP_ONE (gate_corners_v2.extract_corners, the block after the gravity pose): four or more
    // refiner-confirmed corners whose own pose is not trustable -- one of them is wrong -- take the gravity pose of
    // the ONE one-corner-fewer subset that fits the bar, when the corner it leaves out is an outlier under it.
    if (!occ_fit && !gravity_ok && cfg.gravity_drop_one && up != nullptr) {
        std::array<bool, 8> gmask{};
        int n_g = 0;
        for (size_t k = 0; k < 8; k++) {
            gmask[k] = fit_mask[k] && confirmed[k];
            n_g += gmask[k] ? 1 : 0;
        }
        bool trustable = false;
        if (pose_out.has_value()) {
            const double nc0[3] = {pose_out->normal_cam[0], pose_out->normal_cam[1], pose_out->normal_cam[2]};
            int n_ind = 0;
            for (size_t k = 0; k < 8; k++)
                if (pose_out->used_mask[k] && independent[k]) n_ind++;
            trustable = (pose_out->reproj_max_px <= cfg.trusted_reproj_px) && (pose_out->n_pts >= 4) &&
                        (n_ind >= 4) && (aigp::tilt_cv(nc0, up) <= cfg.max_normal_tilt_z);
        }
        if (n_g >= 4 && !trustable) {
            pose::DropOne d1 = pose::gravity_drop_one(uv8, gmask, cfg.inner_m, cfg.outer_m, cam, up->down_cv,
                                                      cfg.gravity_reproj_px, cfg.gravity_drop_factor);
            if (!d1.sol.has_value()) {
                std::string why;
                if (d1.n_pass != 1)
                    why = fmt("%d subset(s) fit the bar (one is needed: none means no three corners agree, more that "
                              "no corner is the odd one out)", d1.n_pass);
                else
                    why = fmt("the left-out %s is only %.1f px off (< %.1f): not an outlier",
                              kSlotNames[static_cast<size_t>(d1.k)], d1.off_px,
                              cfg.gravity_drop_factor * cfg.gravity_reproj_px);
                reasons.push_back(fmt("gravity drop-one: %s -> refused", why.c_str()));
            } else {
                pose_out = d1.sol;
                pose_out->gravity = true;
                gravity_ok = true;
                demoted = {d1.k};
                reasons.push_back(fmt("gravity drop-one: leaves out %s, %.1f px off the pose of the other %d; %d "
                                      "corner(s) and the vertical, %.2f px max, %.3f m, normal (%.2f, %.2f, %.2f)",
                                      kSlotNames[static_cast<size_t>(d1.k)], d1.off_px, n_g - 1, pose_out->n_pts,
                                      pose_out->reproj_max_px, pose_out->range_m, pose_out->normal_cam[0],
                                      pose_out->normal_cam[1], pose_out->normal_cam[2]));
            }
        }
    }
    // py :1809 -- an unconfirmed corner the fit HAD to include may not demote the confirmed
    int n_unconf_in_fit = 0;
    for (size_t k = 0; k < 8; k++)
        if (fit_mask[k] && !confirmed[k]) n_unconf_in_fit++;
    if (!demoted.empty() && !conf_only && n_unconf_in_fit > 0) {
        std::vector<int> keep;
        std::vector<std::string> blamed;
        for (size_t i = 0; i < demoted.size(); i++) {
            const size_t s = static_cast<size_t>(demoted[i]);
            if (!confirmed[s]) keep.push_back(demoted[i]);
            else blamed.push_back(kSlotNames[s]);
        }
        if (keep.size() < demoted.size())
            reasons.push_back(fmt("pose: the fit had to include %d unconfirmed corner(s), "
                                  "so it may not demote the confirmed %s -- the blame lies "
                                  "with the unconfirmed",
                                  n_unconf_in_fit, py_list_repr(blamed).c_str()));
        demoted = keep;
    }
    for (size_t i = 0; i < demoted.size(); i++) {
        const size_t s = static_cast<size_t>(demoted[i]);
        if (vis8[s] == 2) vis8[s] = 1;
        reasons.push_back(fmt("%s: DEMOTED by the leave-one-out PnP check (> %.1f px); "
                              "kept at vis %d",
                              kSlotNames[s], cfg.demote_reproj_px, vis8[s]));
    }

    trusted = false;
    if (pose_out.has_value()) {
        // py :1827 -- the gate plane is vertical, so its normal is horizontal; in the OpenCV
        // camera frame (+y DOWN) the Y component is the tilt out of horizontal.
        // --gate-upright level (upright.hpp): against the world's vertical at the frame's capture
        const double nc[3] = {pose_out->normal_cam[0], pose_out->normal_cam[1], pose_out->normal_cam[2]};
        const double tilt = aigp::tilt_cv(nc, up);
        int n_indep_used = 0;
        for (size_t k = 0; k < 8; k++)
            if (pose_out->used_mask[k] && independent[k]) n_indep_used++;
        trusted = (pose_out->reproj_max_px <= cfg.trusted_reproj_px) && (pose_out->n_pts >= 4) &&
                  (n_indep_used >= 4) && (tilt <= cfg.max_normal_tilt_z);
        if (occ_ok) {
            // the upright prior's own residual was the test; the normal is horizontal by construction; four independent
            // admitted corners are the trust count, as for any fit
            trusted = (n_indep_used >= 4) && (pose_out->n_pts >= 4);
        } else if (gravity_ok) {
            // three independent confirmed corners and the vertical leave two redundant equations; the bar was applied
            // when the pose was accepted, and the normal is horizontal by construction
            trusted = (n_indep_used >= 3);
        } else if (n_indep_used < 4) {
            reasons.push_back(fmt("pose NOT trusted: only %d of its %d point(s) are "
                                  "independent of the concentric model",
                                  n_indep_used, pose_out->n_pts));
        }
        if (!trusted)
            reasons.push_back(fmt(up ? "pose NOT trusted: reproj %.2f px (bar %.2f), n=%d, "
                                       "|normal_cam.down| %.3f (bar %.2f)"
                                     : "pose NOT trusted: reproj %.2f px (bar %.2f), n=%d, "
                                       "|normal_cam.y| %.3f (bar %.2f)",
                                  pose_out->reproj_max_px, cfg.trusted_reproj_px,
                                  pose_out->n_pts, tilt, cfg.max_normal_tilt_z));
    }
    int n_any = 0, n_conf = 0;
    for (size_t k = 0; k < 8; k++) {
        if (vis8[k] >= 1) n_any++;
        if (vis8[k] == 2) n_conf++;
    }
    reasons.push_back(fmt("result: %d corner(s), %d confirmed, pose %s, trusted %s", n_any,
                          n_conf, pose_out.has_value() ? "yes" : "no",
                          trusted ? "True" : "False"));

}

}  // namespace gv2
