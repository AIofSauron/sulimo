// flight_client/gate_verdict_v2.py -> gv2::Judge: "is this detection a GATE?".
//
// The Python stays the reference. Two things here are compared against it byte for byte, so
// neither may be tidied: the RULE ORDER in judge() (every early return is a different label)
// and the reason strings, which are built with the Python's own format strings through fmt()
// and appended in the Python's order.
//
// Three numerics need care; each is commented where it happens:
//   * np.round(...).astype(np.int32) before cv2.fillConvexPoly rounds HALF TO EVEN (npy_rint),
//     which is std::rint under the default rounding mode -- NOT std::round.
//   * float(dom[mask].mean()) reduces a FLOAT32 array: numpy accumulates in float32 with the
//     pairwise order, divides in float64 and rounds the quotient BACK to float32 before
//     float() widens it. ../detector/npcompat.hpp holds the float64 twin of that sum.
//   * the gate's metres and the concentric ratio are gate_verdict_v2 MODULE constants
//     (py :91-93), not VerdictConfig fields, so they are constants here too.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include <opencv2/imgproc.hpp>

#include "gate_v2_core.hpp"
#include "threads_v2.hpp"

namespace gv2 {
namespace {

const double kNaN = std::numeric_limits<double>::quiet_NaN();

// py gate_verdict_v2:91 -- module constants, NOT thresholds (nothing overrides them).
const double kINNER_M = 1.4986;
const double kOUTER_M = 2.69875;
const double kCONCENTRIC_K = kINNER_M / kOUTER_M;   // 0.5552941, D-14

// py np.round(x).astype(np.int32). numpy rounds HALF TO EVEN; std::round would round half
// away from zero and move a polygon edge by a pixel on every .5 coordinate.
inline int np_round_i32(double v) { return static_cast<int>(std::rint(v)); }

// numpy's pairwise_sum for FLOAT32 (core/src/umath/loops.c.src, PW_BLOCKSIZE = 128). Same
// shape as npc::pairwise_sum but it must accumulate in float: `dom` is float32 and numpy's
// mean of a float32 array reduces in float32.
float pairwise_sum_f32(const float* a, std::ptrdiff_t n) {
    if (n < 8) {
        float res = 0.0f;
        for (std::ptrdiff_t i = 0; i < n; i++) res += a[i];
        return res;
    }
    if (n <= 128) {
        float r[8];
        for (int j = 0; j < 8; j++) r[j] = a[j];
        std::ptrdiff_t i = 8;
        for (; i < n - (n % 8); i += 8)
            for (int j = 0; j < 8; j++) r[j] += a[i + j];
        float res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i];
        return res;
    }
    std::ptrdiff_t n2 = n / 2;
    n2 -= n2 % 8;
    return pairwise_sum_f32(a, n2) + pairwise_sum_f32(a + n2, n - n2);
}

// py float(dom[mask].mean()) with dom float32. numpy 1.21's _methods._mean does
//     ret = umr_sum(arr, dtype=float32); ret = ret.dtype.type(ret / rcount)
// with rcount an np.intp, so float32 / intp promotes to float64 and the quotient is rounded
// back to float32 before float() widens it. That double rounding is reproduced literally.
double np_mean_f32(const float* a, std::ptrdiff_t n) {
    const float s = pairwise_sum_f32(a, n);
    const double q = static_cast<double>(s) / static_cast<double>(n);
    return static_cast<double>(static_cast<float>(q));
}

// py gate_verdict_v2._pose_impossible (:401). Returns the reason in `why`, as the Python
// returns a string or None. The ONLY thing that takes a resolved opening away.
bool pose_impossible(const Features& f, const VerdictConfig& cfg, std::string& why) {
    if (!f.has_pose) return false;
    if (std::isfinite(f.reproj_px) && f.reproj_px > cfg.pose_credible_reproj_px) return false;
    const double r = f.range_m;
    if (std::isfinite(r)) {
        if (r < cfg.min_range_m) {
            why = fmt("range_impossible:%.2fm<%.2f", r, cfg.min_range_m);
            return true;
        }
        if (r > cfg.max_range_m) {
            why = fmt("range_impossible:%.0fm>%.0f", r, cfg.max_range_m);
            return true;
        }
    }
    if (cfg.require_facing && std::isfinite(f.facing) && f.facing < 0) {
        why = "facing_away";
        return true;
    }
    return false;
}

// NOTE (2026-09-19): the Python's _airframe (py :423) is NOT ported. The drone's own
// airframe is never visible in the camera image on any drone, so the rule had no subject:
// the two blobs it was measured on (0044/98 at 531,262 px, 0044/4670 at 142,455 px) are the
// red take-off pad on the floor. What a huge hole-less red mass welded to the bottom border
// actually is, in flight, is a gate at 1-2 m whose opening has left the frame -- the
// fly-through case -- and the rule rejected 11 of those across five sessions and both
// drones. Such a blob now falls through to the ordinary hole-less rules below.

// ROUND 10. "Is the ring a ring?" -- a COVERAGE of the annulus by the mask, not a mean
// dominance level. See VerdictConfig::ring_red_frac_test for the measured scale law the 0.60
// bound comes from. Falls back to the mean-level test when the fraction is not measurable.
//
// These sit here, above _score, because ONE RING LAW must answer for every site that asks
// whether the ring is a ring -- the four verdict-gating branches of judge(), the
// `but_shape_is_the_only_complaint` rescue, and _score's `red_ring_dark_hole` bonus. Leaving
// any of them on the mean would keep an illumination-dependent answer in the same file as a
// scale- and light-invariant one, which is how the two drift apart.
bool ring_is_red(const Features& f, const VerdictConfig& cfg) {
    if (cfg.ring_red_frac_test && std::isfinite(f.ring_red_frac))
        return f.ring_red_frac >= cfg.ring_red_frac_min;
    return std::isfinite(f.red_ring) && f.red_ring >= cfg.red_ring_min;
}
bool ring_not_red(const Features& f, const VerdictConfig& cfg) {
    if (cfg.ring_red_frac_test && std::isfinite(f.ring_red_frac))
        return f.ring_red_frac < cfg.ring_red_frac_min;
    return std::isfinite(f.red_ring) && f.red_ring < cfg.red_ring_min;
}
std::string ring_not_red_why(const Features& f, const VerdictConfig& cfg) {
    if (cfg.ring_red_frac_test && std::isfinite(f.ring_red_frac) && cfg.ring_red_rel > 0.0)
        return fmt("ring_not_red:%.2f<%.2f of the annulus is red at bar %.1f (a whole gate is "
                   "0.87 at every scale)", f.ring_red_frac, cfg.ring_red_frac_min, f.ring_red_bar);
    if (cfg.ring_red_frac_test && std::isfinite(f.ring_red_frac))
        return fmt("ring_not_red:%.2f<%.2f of the annulus is mask-red (a whole gate is 0.87 at "
                   "every scale)", f.ring_red_frac, cfg.ring_red_frac_min);
    return fmt("ring_not_red:%.0f<%.0f", f.red_ring, cfg.red_ring_min);
}

// py gate_verdict_v2._score (:432) -> (score, got). Positive evidence only; never a corner
// count. The weights are the Python's flat partition of 1.0 over six signs.
double score_of(const Features& f, const VerdictConfig& cfg, std::vector<std::string>& got) {
    double s = 0.0;
    got.clear();
    got.reserve(7);
    if (f.opening_ok.has_value() && *f.opening_ok) {          // py: f["opening_ok"] is True
        s += 0.30;
        got.push_back("opening");
    }
    if (f.has_hole && cfg.hole_frac_good_lo <= f.hole_frac &&
        f.hole_frac <= cfg.hole_frac_good_hi) {
        s += 0.15;
        got.push_back("hole_size");
    }
    const double rh = f.has_hole ? kNaN : f.red_hole;     // round 5: see the note in judge()
    const double rm = f.has_hole ? kNaN : f.red_margin;
    // round 10: the ring half of this sign is the fraction law, like every other ring test.
    // The margin half stays a mean -- it is red_ring MINUS red_hole, a contrast between two
    // regions, which is a different question from "is the ring a ring".
    if (std::isfinite(rm) && rm >= cfg.red_margin_gate && ring_is_red(f, cfg)) {
        s += 0.20;
        got.push_back("red_ring_dark_hole");
    } else if (std::isfinite(rh) && rh >= cfg.red_hole_junk) {
        s -= 0.20;
        got.push_back("red_inside_hole");
    }
    if (std::isfinite(f.ring_fill) && cfg.ring_fill_lo <= f.ring_fill &&
        f.ring_fill <= cfg.ring_fill_hi) {
        s += 0.15;
        got.push_back("ring_fill");
    }
    if (f.has_pose && std::isfinite(f.reproj_px) && f.reproj_px <= cfg.reproj_trusted_px &&
        f.n_pts >= cfg.n_pts_trusted) {
        s += 0.10;
        got.push_back("pose");
    }
    if (std::isfinite(f.range_rel) && f.range_rel <= cfg.range_rel_gate) {
        s += 0.10;
        got.push_back("range_agrees");
    }
    if (std::isfinite(f.aspect) && f.aspect > cfg.aspect_evidence && !f.has_hole) {
        s -= 0.10;
        got.push_back("thin_no_hole");
    }
    return std::min(1.0, std::max(0.0, s));
}

// py gate_verdict_v2._n_finite_corners (:610). Used ONCE, as "this blob produced corners at
// all" for the clipped-near-gate rule -- never as gate-likeness.
int n_finite_corners(const GateCorners& gc) {
    const std::array<bool, 8> ok = finite8(gc.uv8);
    int n = 0;
    for (size_t i = 0; i < 8; i++)
        if (ok[i]) n++;
    return n;
}

Verdict verdict_of(const char* label, double score, std::vector<std::string> reasons) {
    Verdict v;
    v.label = label;
    v.score = score;
    v.reasons = std::move(reasons);
    return v;
}

// py `["a", "b"] + why`
void append_all(std::vector<std::string>& dst, const std::vector<std::string>& src) {
    dst.insert(dst.end(), src.begin(), src.end());
}

}  // namespace

// ==========================================================================
// Judge
// ==========================================================================

// py features()/judge() take K and fall back to _default_K(), which imports camera_model at
// most once. Here K is ALWAYS the caller's -- flight_client/gate_v2_native.py (or PipelineV2)
// hands in the same camera_model matrix at construction -- so _default_K() collapses to "use
// the K we were given" and nothing in this file reads a calibration. K is used only for fx
// (py _fx_of).
Judge::Judge(const cv::Matx33d& K, const VerdictConfig& cfg) : K_(K), cfg_(cfg) {}

// py gate_verdict_v2.features (:279). Every number judge() reads; NaN = not measurable.
Features Judge::features_(const GateCorners& gc, const cv::Mat& img_bgr,
                         const cv::Mat& dom_in) const {
    const VerdictConfig& cfg = cfg_;
    const GateCandidate& c = gc.cand;   // py: c = getattr(gc, "cand", None); always present here
    Features f;                         // the dict's NaN/None defaults (helpers_v2.cpp)

    const double area = c.area_px;                  // py _num(getattr(c, "area_px", nan))
    double hole_area = c.hole_area_px;              // py _num(getattr(c, "hole_area_px", 0.0), 0.0)
    if (!std::isfinite(hole_area)) hole_area = 0.0;
    const bool has_hole_pts = c.hole_pts.has_value() && !c.hole_pts->empty();
    f.area_px = area;
    f.hole_area_px = hole_area;
    f.has_hole = has_hole_pts || hole_area > 0.0;
    const double filled = (std::isfinite(area) ? area : 0.0) + hole_area;
    f.hole_frac = (filled > 0.0) ? (hole_area / filled) : 0.0;

    // py _bbox(c) (:255): the candidate's bbox is (x1, y1, x2, y2) with x2/y2 EXCLUSIVE, and
    // this is the ONE place it becomes (x, y, w, h). It cannot fail here (four ints), so the
    // Python's `bb is None` branch (bbox None, aspect NaN) is unreachable.
    {
        const double x1 = static_cast<double>(c.bbox[0]);
        const double y1 = static_cast<double>(c.bbox[1]);
        const double w = static_cast<double>(c.bbox[2]) - x1;
        const double h = static_cast<double>(c.bbox[3]) - y1;
        f.has_bbox = true;
        f.bbox[0] = x1;
        f.bbox[1] = y1;
        f.bbox[2] = w;
        f.bbox[3] = h;
        f.aspect = std::max(w, h) / std::max(1.0, std::min(w, h));
    }

    f.clipped = c.clipped;
    f.opening_ok = c.opening_ok;                    // tri-state, as the Python's None/True/False
    f.merged_junk = c.merged_junk;
    f.touches_bottom = c.touches.bottom;            // py touches.get("bottom", False)
    f.est_side_px = c.est_outer_side_px;

    // ---- pose (py :315) --------------------------------------------------
    f.has_pose = gc.pose.has_value();
    if (gc.pose.has_value()) {
        f.range_m = gc.pose->range_m;
        f.reproj_px = gc.pose->reproj_max_px;
        f.n_pts = gc.pose->n_pts;
        f.facing = gc.pose->facing;
    } else {
        f.range_m = kNaN;
        f.reproj_px = kNaN;
        f.n_pts = 0;
        f.facing = kNaN;
    }
    f.pose_trusted = gc.pose_trusted;

    // ---- range implied by apparent size (py :324) ------------------------
    const double fx = K_(0, 0);                     // py _fx_of(K), then _fx_of(_default_K())
    const double side = f.est_side_px;
    if (std::isfinite(side) && side > 0.0)
        f.size_range_m = fx * kOUTER_M / side;
    else
        f.size_range_m = kNaN;
    if (std::isfinite(f.size_range_m) && std::isfinite(f.range_m) && f.size_range_m > 0.0)
        f.range_rel = std::fabs(f.range_m - f.size_range_m) / f.size_range_m;
    else
        f.range_rel = kNaN;

    // ---- the two image statistics (py :338) ------------------------------
    // uv8 is float32 (gate_corners_v2:1484); the Python widens it with np.asarray(uv8, float)
    // before any arithmetic here, so the quads are float64 in this function too.
    cv::Point2d outer[4], inner[4];
    bool have_outer = true, have_inner = true;
    for (size_t i = 0; i < 4; i++) {
        if (!is_finite(gc.uv8[i + 4])) have_outer = false;
        if (!is_finite(gc.uv8[i])) have_inner = false;
    }
    const bool outer_raw = have_outer, inner_raw = have_inner;
    if (outer_raw)
        for (size_t i = 0; i < 4; i++) outer[i] = cv::Point2d(gc.uv8[i + 4].x, gc.uv8[i + 4].y);
    if (inner_raw)
        for (size_t i = 0; i < 4; i++) inner[i] = cv::Point2d(gc.uv8[i].x, gc.uv8[i].y);
    if (outer_raw && !inner_raw) {
        shrink_quad(outer, kCONCENTRIC_K, inner);               // D-14
        have_inner = true;
    }
    if (!outer_raw && inner_raw) {
        shrink_quad(inner, 1.0 / kCONCENTRIC_K, outer);
        have_outer = true;
    }

    if (have_outer) {
        const double ao = quad_area(outer);
        // py `_quad_area(inner) or 0.0`: a missing or non-finite quad is None there, so 0.0.
        double ai = have_inner ? quad_area(inner) : 0.0;
        if (!std::isfinite(ai)) ai = 0.0;
        if (std::isfinite(ao) && ao - ai > 1.0 && std::isfinite(area))
            f.ring_fill = area / (ao - ai);

        if (!img_bgr.empty()) {                     // py: `if img_bgr is not None`
            cv::Mat dom = dom_in;
            if (dom.empty()) dom = red_dominance_f32(img_bgr);   // py: `if dom is None`
            const int Hh = dom.rows, Ww = dom.cols;              // py h, w = dom.shape[:2]
            cv::Point po[4], pi[4];
            for (size_t i = 0; i < 4; i++)
                po[i] = cv::Point(np_round_i32(outer[i].x), np_round_i32(outer[i].y));
            if (have_inner)
                for (size_t i = 0; i < 4; i++)
                    pi[i] = cv::Point(np_round_i32(inner[i].x), np_round_i32(inner[i].y));

            // py: ring = (mo > 0) & (mi == 0); hole = mi > 0; then dom[ring].mean().
            // Both masks are zero outside the rounded polygons, so scanning their common
            // bounding box visits exactly the pixels the boolean index gathers, in the same
            // row-major order. Nothing else about the reduction changes.
            int rx0 = Ww, ry0 = Hh, rx1 = -1, ry1 = -1;
            for (size_t i = 0; i < 4; i++) {
                rx0 = std::min(rx0, po[i].x);
                ry0 = std::min(ry0, po[i].y);
                rx1 = std::max(rx1, po[i].x);
                ry1 = std::max(ry1, po[i].y);
                if (have_inner) {
                    rx0 = std::min(rx0, pi[i].x);
                    ry0 = std::min(ry0, pi[i].y);
                    rx1 = std::max(rx1, pi[i].x);
                    ry1 = std::max(ry1, pi[i].y);
                }
            }
            rx0 = std::max(0, rx0);
            ry0 = std::max(0, ry0);
            rx1 = std::min(Ww - 1, rx1);
            ry1 = std::min(Hh - 1, ry1);

            // mo/mi were FULL-FRAME cv::Mat::zeros(Hh, Ww) canvases (two 518 KB memsets at
            // 960), scanned only within [rx0,rx1] x [ry0,ry1]; make them bbox-local instead.
            // cv::fillConvexPoly rasterizes a canvas by intersecting the polygon's edges
            // (fixed-point crossings from the integer vertices) with each row's column range,
            // clipped to the canvas: shifting every vertex by the same integer (-rx0, -ry0)
            // shifts every edge crossing by that same integer, and a local canvas sized
            // exactly [0, rx1-rx0] x [0, ry1-ry0] clips to precisely the frame-clamped bbox --
            // the identical pixel set the old scan window read off the full-frame canvas.
            // Verified empirically, not just argued: a standalone check (g++ 11.4 / OpenCV
            // 4.5.4, WSL Ubuntu-22.04) compared the full-frame-canvas-then-crop pixel set
            // against this local-canvas one, pixel for pixel, over 9508 random quads --
            // in-frame, partly off-frame, entirely off-frame (empty window), degenerate /
            // collinear / duplicate-point, huge coordinates (|coord| up to 1e6, the kind a
            // runaway solvePnP corner could produce), and non-convex -- 0 mismatches, so no
            // fallback to the full-frame path is needed for any of those cases.
            const bool has_window = rx1 >= rx0 && ry1 >= ry0;
            const int lw = has_window ? (rx1 - rx0 + 1) : 0;
            const int lh = has_window ? (ry1 - ry0 + 1) : 0;
            cv::Mat mo = cv::Mat::zeros(lh, lw, CV_8U);
            cv::Mat mi = cv::Mat::zeros(lh, lw, CV_8U);
            if (has_window) {
                cv::Point po_l[4];
                for (size_t i = 0; i < 4; i++) po_l[i] = cv::Point(po[i].x - rx0, po[i].y - ry0);
                cv::fillConvexPoly(mo, po_l, 4, cv::Scalar(1));
                if (have_inner) {
                    cv::Point pi_l[4];
                    for (size_t i = 0; i < 4; i++)
                        pi_l[i] = cv::Point(pi[i].x - rx0, pi[i].y - ry0);
                    cv::fillConvexPoly(mi, pi_l, 4, cv::Scalar(1));
                }
            }

            std::ptrdiff_t n_ring = 0, n_hole = 0;
            for (int yy = ry0; yy <= ry1; yy++) {
                const unsigned char* mop = mo.ptr<unsigned char>(yy - ry0);
                const unsigned char* mip = mi.ptr<unsigned char>(yy - ry0);
                for (int xx = rx0; xx <= rx1; xx++) {
                    const int lx = xx - rx0;
                    if (mip[lx] > 0)
                        n_hole++;
                    else if (mop[lx] > 0)
                        n_ring++;
                }
            }
            const std::ptrdiff_t min_px = static_cast<std::ptrdiff_t>(cfg.red_sample_min_px);
            // the gathered float32 pixels, row-major -- what numpy's dom[ring] / dom[hole] is
            std::vector<float> buf;
            if (n_ring >= min_px) {
                buf.resize(static_cast<size_t>(n_ring));
                size_t j = 0;
                for (int yy = ry0; yy <= ry1; yy++) {
                    const unsigned char* mop = mo.ptr<unsigned char>(yy - ry0);
                    const unsigned char* mip = mi.ptr<unsigned char>(yy - ry0);
                    const float* dp = dom.ptr<float>(yy);
                    for (int xx = rx0; xx <= rx1; xx++) {
                        const int lx = xx - rx0;
                        if (mip[lx] == 0 && mop[lx] > 0) buf[j++] = dp[xx];
                    }
                }
                f.red_ring = np_mean_f32(buf.data(), n_ring);
                // ROUND 10: the same pixels, asked the MASK's own per-pixel question.
                std::ptrdiff_t n_red = 0;
                double bar = cfg_.ring_red_dom >= 0.0 ? cfg_.ring_red_dom : cfg_.ext_bg_red_dom;
                // ring_red_rel > 0 (Brian's f631e22 rule, faithfully): the bar is a share of this ring's own brightness,
                // the mean of max(B, G, R) over the same pixels, with a floor.
                if (cfg.ring_red_rel > 0.0 && img_bgr.type() == CV_8UC3 && img_bgr.rows == Hh && img_bgr.cols == Ww) {
                    double lum = 0.0;
                    for (int yy = ry0; yy <= ry1; yy++) {
                        const unsigned char* mop = mo.ptr<unsigned char>(yy - ry0);
                        const unsigned char* mip = mi.ptr<unsigned char>(yy - ry0);
                        const cv::Vec3b* ip = img_bgr.ptr<cv::Vec3b>(yy);
                        for (int xx = rx0; xx <= rx1; xx++) {
                            const int lx = xx - rx0;
                            if (mip[lx] == 0 && mop[lx] > 0)
                                lum += std::max(ip[xx][0], std::max(ip[xx][1], ip[xx][2]));
                        }
                    }
                    lum /= static_cast<double>(n_ring);
                    bar = std::max(cfg.ring_red_rel * lum, cfg.ring_red_rel_floor);
                }
                f.ring_red_bar = bar;
                const float ring_dom = static_cast<float>(bar);
                for (std::ptrdiff_t t = 0; t < n_ring; t++)
                    if (buf[static_cast<size_t>(t)] >= ring_dom)
                        n_red++;
                f.ring_red_frac = static_cast<double>(n_red) / static_cast<double>(n_ring);
            }
            if (n_hole >= min_px) {
                buf.clear();
                buf.resize(static_cast<size_t>(n_hole));
                size_t j = 0;
                for (int yy = ry0; yy <= ry1; yy++) {
                    const unsigned char* mip = mi.ptr<unsigned char>(yy - ry0);
                    const float* dp = dom.ptr<float>(yy);
                    for (int xx = rx0; xx <= rx1; xx++) {
                        const int lx = xx - rx0;
                        if (mip[lx] > 0) buf[j++] = dp[xx];
                    }
                }
                f.red_hole = np_mean_f32(buf.data(), n_hole);
            }
        }
    }
    f.red_margin = f.red_ring - f.red_hole;    // py :376, unconditional (NaN propagates)
    return f;
}

// py gate_verdict_v2.judge (:466). THE RULE ORDER IS THE MODULE: every branch below is a
// different label, and the reasons are what the parity check compares.
Features Judge::features(const GateCorners& gc, const cv::Mat& img_bgr,
                         const cv::Mat& dom_in) const {
    ProfTimer _pt(PV_VER_FEAT);
    return features_(gc, img_bgr, dom_in);
}

// ROUND 6 -- IS THIS THING STANDING IN SPACE, OR PRINTED ON SOMETHING RED?
// Counts the sides of the candidate's OUTER quad whose immediately-exterior band is not
// background. See VerdictConfig::ext_bg_test for why the count of sides, and not any level,
// is the discriminator. `observable` returns the number of sides whose band is at least half
// in frame; a side outside the image is neither free nor blocked.
// ExtBgRing::contains: inside the outer quad widened by tol_px and NOT inside the inner quad
// narrowed by tol_px (each edge's inward normal taken toward its quad's centroid, so either
// winding works).
static bool in_quad_offset(const std::array<cv::Point2f, 4>& q, float x, float y, double off) {
    cv::Point2f c(0.f, 0.f);
    for (int i = 0; i < 4; i++) c += q[static_cast<size_t>(i)];
    c *= 0.25f;
    for (int i = 0; i < 4; i++) {
        const cv::Point2f a = q[static_cast<size_t>(i)], b = q[static_cast<size_t>((i + 1) % 4)];
        double nx = b.y - a.y, ny = -(b.x - a.x);
        const double nn = std::sqrt(nx * nx + ny * ny);
        if (!(nn > 1e-9)) return false;
        nx /= nn; ny /= nn;
        if (nx * (c.x - a.x) + ny * (c.y - a.y) < 0.0) { nx = -nx; ny = -ny; }   // inward
        if (nx * (x - a.x) + ny * (y - a.y) < -off) return false;
    }
    return true;
}

bool ExtBgRing::contains(float x, float y) const {
    return in_quad_offset(outer, x, y, tol_px) && !in_quad_offset(inner, x, y, -tol_px);
}

static int exterior_blocked_sides(const GateCorners& gc, const cv::Mat& dom,
                                  const VerdictConfig& cfg, int* observable,
                                  const std::vector<ExtBgRing>* behind = nullptr,
                                  int* through = nullptr) {
    if (observable) *observable = 0;
    if (through) *through = 0;
    if (dom.empty() || dom.type() != CV_32F) return 0;
    cv::Point2f q[4];
    for (int i = 0; i < 4; i++) {
        q[i] = gc.uv8[static_cast<size_t>(4 + i)];      // D-01: slots 4..7 are the OUTER quad
        if (!std::isfinite(q[i].x) || !std::isfinite(q[i].y)) return 0;
    }
    cv::Point2f c(0.f, 0.f);
    double side = 0.0;
    for (int i = 0; i < 4; i++) {
        c += q[i];
        side += cv::norm(cv::Point2d(q[(i + 1) % 4].x - q[i].x, q[(i + 1) % 4].y - q[i].y));
    }
    c *= 0.25f;
    side *= 0.25;
    const double bar = cfg.ext_bg_bar_frac * side;      // the gate's own 0.600075 m, in px
    if (!(bar > 0.0)) return 0;

    const int W = dom.cols, H = dom.rows;
    const int kAlong = 24, kOut = 8;
    int blocked = 0, obs = 0;
    for (int i = 0; i < 4; i++) {
        const cv::Point2f a = q[i], b = q[(i + 1) % 4];
        const cv::Point2f e = b - a;
        cv::Point2f n(e.y, -e.x);
        const double ne = std::sqrt(static_cast<double>(n.x) * n.x + static_cast<double>(n.y) * n.y);
        if (!(ne > 1e-6)) continue;
        n.x = static_cast<float>(n.x / ne);
        n.y = static_cast<float>(n.y / ne);
        const cv::Point2f mid((a.x + b.x) * 0.5f, (a.y + b.y) * 0.5f);
        if (static_cast<double>(n.x) * (mid.x - c.x) + static_cast<double>(n.y) * (mid.y - c.y) < 0.0) {
            n.x = -n.x;
            n.y = -n.y;
        }
        int in = 0, red = 0, tot = 0;
        int rays_in = 0, rays_red = 0;                  // ext_bg_ray_frac: rays at least half in frame / red through
        for (int ti = 0; ti < kAlong; ti++) {
            const double t = 0.15 + 0.70 * ti / (kAlong - 1.0);   // ends trimmed: the corners
            const cv::Point2f p0(a.x + e.x * static_cast<float>(t), a.y + e.y * static_cast<float>(t));
            int r_in = 0, r_red = 0;
            for (int di = 0; di < kOut; di++) {
                const double d = cfg.ext_bg_lo_bar +
                                 (cfg.ext_bg_hi_bar - cfg.ext_bg_lo_bar) * di / (kOut - 1.0);
                const int x = static_cast<int>(std::lround(p0.x + n.x * static_cast<float>(d * bar)));
                const int y = static_cast<int>(std::lround(p0.y + n.y * static_cast<float>(d * bar)));
                tot++;
                if (x < 0 || y < 0 || x >= W || y >= H) continue;
                in++;
                r_in++;
                if (dom.at<float>(y, x) > static_cast<float>(cfg.ext_bg_red_dom)) {
                    bool far = false;                   // ext_bg_behind: red of a ring behind = background
                    if (behind)
                        for (const ExtBgRing& rg : *behind)
                            if (rg.contains(static_cast<float>(x), static_cast<float>(y))) { far = true; break; }
                    if (!far) { red++; r_red++; }
                }
            }
            if (r_in * 2 >= kOut) {
                rays_in++;
                if (r_red == r_in) rays_red++;
            }
        }
        if (in * 2 < tot) continue;                     // clipped side: unknown, not blocked
        obs++;
        bool blk = static_cast<double>(in - red) / static_cast<double>(in) < cfg.ext_bg_free_frac;
        // ext_bg_ray_frac (gate_v2_core.hpp): blocked only where the red runs through the band
        if (blk && cfg.ext_bg_ray_frac > 0.0)
            blk = rays_in > 0 && static_cast<double>(rays_red) >= cfg.ext_bg_ray_frac * static_cast<double>(rays_in);
        if (blk) blocked++;
        // ext_bg_behind_through: a side still blocked after the rings behind are discounted whose
        // unexplained red runs through the band on >= ext_bg_behind_through_frac of its rays
        if (blk && through && rays_in > 0 &&
            static_cast<double>(rays_red) >= cfg.ext_bg_behind_through_frac * static_cast<double>(rays_in))
            (*through)++;
    }
    if (observable) *observable = obs;
    return blocked;
}

Verdict Judge::judge(const GateCorners& gc, const cv::Mat& img_bgr, const cv::Mat& dom) const {
    return judge_behind(gc, img_bgr, dom, nullptr);
}

Verdict Judge::judge_behind(const GateCorners& gc, const cv::Mat& img_bgr, const cv::Mat& dom,
                            const std::vector<ExtBgRing>* behind) const {
    const VerdictConfig& cfg = cfg_;
    const Features f = features(gc, img_bgr, dom);
    // ROUND 5 -- WHAT IS BEHIND AN OPENING IS NOT EVIDENCE ABOUT THE GATE.
    // A gate is an OPAQUE frame. Whatever stands behind its opening -- a second gate, a red
    // banner, the red take-off pad, a person in a red shirt -- is seen THROUGH it, and its colour
    // says nothing whatever about whether this thing is a gate. The colour-share tests inside the
    // opening (`red_hole`, `red_margin`, and the connected-component `hole_clear` coverage) were
    // therefore asking a question with no answer, and on the pad they answered it wrongly: gate 2
    // fills gate 1's opening at 8 m and gate 1 was called obstructed on 71 of 77 frames.
    //
    // The replacement is not a looser share, it is a different question, and segmentation has
    // already answered it: a candidate whose opening was FOUND AS AN ENCLOSED NON-RED HOLE
    // CONCENTRIC WITH THE RING (`hole_pts` non-empty, `opening_ok` true) is hollow BY
    // CONSTRUCTION -- the hole exists in the mask because those pixels are not red, and it passed
    // the concentricity and annulus-fill tests to be admitted. No colour share can add to that,
    // so none is applied. A candidate WITHOUT a segmentation hole (clipped, free-boundary, a
    // frame-cut opening) keeps the tests that ask whether the RING is a ring -- `red_ring` here,
    // and the ring/opening geometry (hole_frac, ring_fill, the (1-k)/2 relative thickness) and
    // the size-versus-range consistency elsewhere, which are what actually reject the red pad and
    // the banners.

    // ---------------------------------------------------------------- rejects
    std::string bad;
    if (pose_impossible(f, cfg, bad)) return verdict_of(kREJECT, 0.0, {bad});

    if (std::isfinite(f.est_side_px) && f.est_side_px < cfg.min_est_side_px)
        return verdict_of(kREJECT, 0.0,
                          {fmt("sliver:est_side=%.0fpx<%.0f", f.est_side_px, cfg.min_est_side_px)});

    // ROUND 6: a gate is a ring STANDING IN SPACE (VerdictConfig::ext_bg_test).
    if (cfg.ext_bg_test && !dom.empty()) {
        int obs = 0;
        int thr = 0;
        const int blocked = exterior_blocked_sides(gc, dom, cfg, &obs, behind, &thr);
        if (obs >= cfg.ext_bg_min_observable && blocked > cfg.ext_bg_max_blocked)
            return verdict_of(kREJECT, 0.0,
                              {fmt("printed_on_red:red_outside_%d_of_%d_sides", blocked, obs)});
        // ext_bg_behind_through (VerdictConfig): with the rings behind discounted, the one side the
        // rule allows may not be red THROUGH the band -- that is a field or a NEARER object over the
        // candidate's edge, never a ring at its depth or behind it
        if (behind && cfg.ext_bg_behind_through && obs >= cfg.ext_bg_min_observable && thr > 0)
            return verdict_of(kREJECT, 0.0,
                              {fmt("printed_on_red:red_through_%d_of_%d_sides", thr, obs)});
    }

    // (the Python's airframe reject stood here, py :489; see the NOTE at the top of this file
    //  where _airframe would have been ported -- it is deliberately absent.)

    if (!f.has_hole && !f.clipped) {
        std::vector<std::string> hard;      // every sign EXCEPT the aspect one
        hard.reserve(4);
        if (std::isfinite(f.red_hole) && f.red_hole >= cfg.red_hole_junk)
            hard.push_back(fmt("solid_red:red_hole=%.0f>=%.0f", f.red_hole, cfg.red_hole_junk));
        if (ring_not_red(f, cfg))
            hard.push_back(ring_not_red_why(f, cfg));
        if (std::isfinite(f.reproj_px) && f.reproj_px > cfg.reproj_reject_px)
            hard.push_back(fmt("no_hole_reproj=%.1fpx>%.1f", f.reproj_px, cfg.reproj_reject_px));
        if (std::isfinite(f.range_rel) && f.range_rel > cfg.range_rel_reject)
            hard.push_back(fmt("no_hole_range_disagree=%.0f%%", 100.0 * f.range_rel));
        const bool thin = std::isfinite(f.aspect) && f.aspect > cfg.aspect_no_hole;
        std::vector<std::string> why = hard;          // py: why = list(hard)
        if (thin) why.push_back(fmt("no_hole_aspect=%.2f>%.2f", f.aspect, cfg.aspect_no_hole));
        if (!why.empty()) {
            std::vector<std::string> unused_got;
            const double s = score_of(f, cfg, unused_got);   // py: s, _ = _score(f, cfg)
            // ... unless the ring IS red and its middle is NOT. An edge-on gate whose opening
            // the segmenter could not cut is still a gate, and NOTHING here may delete one.
            if (std::isfinite(f.red_margin) && f.red_margin >= cfg.red_margin_gate) {
                std::vector<std::string> rs;
                rs.push_back("no_hole");
                rs.push_back(fmt("but_red_ring_dark_middle:margin=%.0f", f.red_margin));
                append_all(rs, why);
                return verdict_of(kUNCERTAIN, s, rs);
            }
            // ... and the same for a big red thing in open frame: two gates the segmenter did
            // not split, not a sign.
            if (std::isfinite(f.area_px) && f.area_px >= cfg.big_no_hole_uncertain_area_px &&
                ring_is_red(f, cfg)) {
                std::vector<std::string> rs;
                rs.push_back("no_hole");
                rs.push_back(fmt("but_big_and_red:area=%.0f", f.area_px));
                append_all(rs, why);
                return verdict_of(kUNCERTAIN, s, rs);
            }
            // ... and when SHAPE is the only complaint: a far gate seen edge-on is thin, and
            // 'reject' is kept the moment aspect is joined by any other sign.
            if (hard.empty() && thin && ring_is_red(f, cfg)) {
                std::vector<std::string> rs;
                rs.push_back("no_hole");
                rs.push_back("but_shape_is_the_only_complaint");
                append_all(rs, why);
                return verdict_of(kUNCERTAIN, s, rs);
            }
            std::vector<std::string> rs;
            rs.push_back("no_hole");
            append_all(rs, why);
            return verdict_of(kREJECT, s, rs);
        }
    }

    std::vector<std::string> got;
    const double score = score_of(f, cfg, got);

    // ---------------------------------------------------------------- accepts
    // 1. a resolved opening is proof.
    if (f.opening_ok.has_value() && *f.opening_ok) {
        // round 5: a resolved opening IS the hollow evidence; what shows through it is not
        // evidence about this gate, so the share inside it is not asked of a candidate whose
        // opening segmentation actually found.
        if (!f.has_hole && std::isfinite(f.red_hole) && f.red_hole >= cfg.red_hole_junk)
            return verdict_of(kUNCERTAIN, score,
                              {"opening_ok", fmt("but_red_inside_hole=%.0f", f.red_hole)});
        if (std::isfinite(f.aspect) && f.aspect > cfg.aspect_with_hole_max)
            return verdict_of(kUNCERTAIN, score,
                              {"opening_ok", fmt("but_sliver_aspect=%.1f>%.1f", f.aspect,
                                                 cfg.aspect_with_hole_max)});
        if (!(cfg.hole_frac_lo <= f.hole_frac && f.hole_frac <= cfg.hole_frac_hi))
            return verdict_of(kUNCERTAIN, score,
                              {"opening_ok", fmt("but_hole_frac=%.2f outside [%.2f,%.2f]",
                                                 f.hole_frac, cfg.hole_frac_lo, cfg.hole_frac_hi)});
        // ... and only for an UNCLIPPED blob: a near gate running off the border fits its
        // outer square on points that are not there, so its ring_fill is meaningless.
        if (!f.clipped && std::isfinite(f.ring_fill) && f.ring_fill > cfg.ring_fill_absurd &&
            std::isfinite(f.range_rel) && f.range_rel > cfg.range_rel_absurd)
            return verdict_of(
                kUNCERTAIN, score,
                {"opening_ok",
                 fmt("but_geometry_inconsistent:ring_fill=%.2f,range_disagree=%.0f%%",
                     f.ring_fill, 100.0 * f.range_rel)});
        std::vector<std::string> rs;
        rs.push_back("opening_ok");
        append_all(rs, got);
        return verdict_of(kGATE, std::max(score, cfg.score_gate), rs);
    }

    // 2. a trusted pose that agrees with the apparent size is proof -- the far gate whose
    //    opening was never resolvable.
    if (f.has_pose && std::isfinite(f.reproj_px) && f.reproj_px <= cfg.reproj_trusted_px &&
        f.n_pts >= cfg.n_pts_trusted && std::isfinite(f.range_rel) &&
        f.range_rel <= cfg.range_rel_gate &&
        !(!f.has_hole && std::isfinite(f.red_hole) && f.red_hole > cfg.red_hole_max) &&
        !ring_not_red(f, cfg) &&
        // with no frame there are no red statistics, and range-vs-size is close to
        // tautological, so the rule then needs the hole to carry it alone.
        (f.has_hole || std::isfinite(f.red_ring)) && std::isfinite(f.aspect) &&
        f.aspect <= cfg.aspect_evidence) {
        std::vector<std::string> rs;
        rs.push_back(fmt("pose_trusted_and_size_agrees:reproj=%.1fpx,n=%d,disagree=%.0f%%",
                         f.reproj_px, f.n_pts, 100.0 * f.range_rel));
        append_all(rs, got);
        return verdict_of(kGATE, std::max(score, cfg.score_gate), rs);
    }

    // 3. a big clipped blob with corners is a near gate cut by the border. No red-hole veto:
    //    when the gate fills the frame the derived inner square lands on the panel and reads
    //    +106/+139. The Python justified this by the airframe being already gone above; with
    //    that rule dropped, the ring's own redness is the only guard left -- and it is the
    //    only one there ever was, since the airframe is never in the image. A hole-less
    //    bottom-border mass now reaches here, which is the point: it is the near gate.
    if (f.clipped && std::isfinite(f.area_px) && f.area_px >= cfg.clipped_gate_min_area_px &&
        n_finite_corners(gc) >= cfg.clipped_gate_min_corners &&
        !ring_not_red(f, cfg)) {
        std::vector<std::string> rs;
        rs.push_back(fmt("clipped_near_gate:area=%.0f", f.area_px));
        append_all(rs, got);
        return verdict_of(kGATE, std::max(score, cfg.score_gate), rs);
    }

    // ----------------------------------------------------------- the residue
    if (score >= cfg.score_gate) {
        std::vector<std::string> rs;
        rs.push_back("evidence");
        append_all(rs, got);
        return verdict_of(kGATE, score, rs);
    }
    if (score <= cfg.score_reject) {
        // A blob big enough to be a near gate and cut by the border is the one case where NO
        // evidence is expected; absence of evidence there is not evidence of junk.
        if (!(f.clipped && std::isfinite(f.area_px) &&
              f.area_px >= cfg.clipped_gate_min_area_px)) {
            std::vector<std::string> rs;
            rs.push_back("no_evidence");
            append_all(rs, got);
            return verdict_of(kREJECT, score, rs);
        }
        std::vector<std::string> rs;
        rs.push_back("big_clipped_no_evidence");
        append_all(rs, got);
        return verdict_of(kUNCERTAIN, score, rs);
    }
    std::vector<std::string> rs;
    rs.push_back("weak_evidence");
    append_all(rs, got);
    return verdict_of(kUNCERTAIN, score, rs);
}

// py gate_verdict_v2.judge_all (:622). Every detection in ONE frame. `dom` is computed ONCE
// for the frame, as the Python does, and handed to every judge() call.
//
// The Python's second pass -- "name the airframe", which re-featured every blob without an
// image to mark the LARGEST hole-less bottom-border one -- is NOT ported, for the reason in
// the NOTE at the top of this file: there is no airframe in the image to name. judge_all is
// therefore exactly judge() per detection, and no verdict depends on the other detections.
std::vector<Verdict> Judge::judge_all(const std::vector<GateCorners>& gcs,
                                      const cv::Mat& img_bgr, const cv::Mat& dom_in, WorkPool* pool) const {
    ProfTimer t(PV_VERDICT);
    cv::Mat dom = dom_in;
    if (!img_bgr.empty() && dom.empty()) { ProfTimer _pt(PV_VER_DOM); dom = red_dominance_f32(img_bgr); }

    std::vector<Verdict> out;
    if (pool != nullptr && pool->threads() > 1 && gcs.size() > 1) {
        out.resize(gcs.size());
        pool->run(static_cast<int>(gcs.size()), [&](int i) {
            out[static_cast<size_t>(i)] = judge(gcs[static_cast<size_t>(i)], img_bgr, dom);
        });
    } else {
        out.reserve(gcs.size());
        for (size_t i = 0; i < gcs.size(); i++) out.push_back(judge(gcs[i], img_bgr, dom));
    }
    if (cfg_.ext_bg_behind && !dom.empty()) ext_bg_behind_pass(gcs, img_bgr, dom, out);
    return out;
}

// det-fargate, VerdictConfig::ext_bg_behind: the frame-level second look at the candidates the
// first pass refused `printed_on_red`. The rings of the frame's OTHER instances that stand
// behind the candidate (pose, all eight corners, range >= the candidate's + ext_bg_behind_dz_m)
// are handed to judge_behind, whose side test counts red on them as background. Rings are taken
// from the instances as they are, whatever their own verdicts (no circularity: a gate behind a
// gate is itself often bordered); a candidate with no ring behind it is not re-judged.
const char* const kEXT_BG_BEHIND = "ext_bg_behind";

bool ext_bg_ring_of(const std::array<cv::Point2f, 8>& uv8, double bar_frac, double lo_bar, ExtBgRing& r) {
    double side = 0.0;
    for (int i = 0; i < 4; i++) {
        const cv::Point2f a = uv8[static_cast<size_t>(i)], o = uv8[static_cast<size_t>(4 + i)];
        if (!std::isfinite(a.x) || !std::isfinite(a.y) || !std::isfinite(o.x) || !std::isfinite(o.y)) return false;
        r.inner[static_cast<size_t>(i)] = a;
        r.outer[static_cast<size_t>(i)] = o;
    }
    for (int i = 0; i < 4; i++)
        side += cv::norm(cv::Point2d(r.outer[static_cast<size_t>((i + 1) % 4)].x - r.outer[static_cast<size_t>(i)].x,
                                     r.outer[static_cast<size_t>((i + 1) % 4)].y - r.outer[static_cast<size_t>(i)].y));
    side *= 0.25;
    r.tol_px = lo_bar * bar_frac * side;
    return side > 0.0;
}

static bool ring_of(const GateCorners& g, double bar_frac, double lo_bar, ExtBgRing& r) {
    return ext_bg_ring_of(g.uv8, bar_frac, lo_bar, r);
}

void Judge::ext_bg_behind_pass(const std::vector<GateCorners>& gcs, const cv::Mat& img_bgr,
                               const cv::Mat& dom, std::vector<Verdict>& out) const {
    const VerdictConfig& cfg = cfg_;
    for (size_t i = 0; i < gcs.size(); i++) {
        const Verdict& v = out[i];
        if (v.label != kREJECT || v.reasons.empty() || v.reasons[0].rfind("printed_on_red", 0) != 0) continue;
        if (!gcs[i].pose || !(gcs[i].pose->range_m > 0.0) || !std::isfinite(gcs[i].pose->range_m)) continue;
        const double need = gcs[i].pose->range_m + cfg.ext_bg_behind_dz_m;
        std::vector<ExtBgRing> rings;
        for (size_t j = 0; j < gcs.size(); j++) {
            if (j == i || !gcs[j].pose || !std::isfinite(gcs[j].pose->range_m) || gcs[j].pose->range_m < need) continue;
            ExtBgRing r;
            if (ring_of(gcs[j], cfg.ext_bg_bar_frac, cfg.ext_bg_lo_bar, r)) rings.push_back(r);
        }
        if (rings.empty()) continue;
        Verdict w = judge_behind(gcs[i], img_bgr, dom, &rings);
        // a candidate the rings freed carries kEXT_BG_BEHIND as its FIRST reason (read only on a
        // non-reject verdict: gate_net.aux_asked keeps such a sighting from taking the frame's
        // fallback away, and the tools find the freed rows by it)
        if (w.label != kREJECT) w.reasons.insert(w.reasons.begin(), kEXT_BG_BEHIND);
        out[i] = w;
    }
}

}  // namespace gv2
