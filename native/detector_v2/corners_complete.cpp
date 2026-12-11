// THE COMPLETE-BLOB PATH -- v2's corner stage reproduces the classical detector's regime 1
// BY CONSTRUCTION on the blobs the classical detector can do.
//
// v1 (gate_detector._observe_impl regime 1, native/detector/observe.cpp:920-963) fits ONE
// thing on an unclipped ring: the outer contour's approxPolyDP quad, moved onto the image's
// own half-contrast edges by refine_quad_edges (DET_EDGE_REFINE) -- four whole-side TLS line
// fits over the middle 60 % of each side, intersected -- and then IPPE_SQUARE on those four
// corners with the 2.69875 m model. It is 7-14 px p90 of corner jitter and 0-0.26/s of
// flicker (tools/replay/reports/v1v2/summary.md §4), and it never fails the 3 px trust bar,
// because a 4-point square fit has no residual to fail it with.
//
// v2's own machinery -- three coarse quads ranked by the per-corner refiner, free-boundary
// line corners, cut buckets, the split of merged blobs, nested candidates, the 8-point subset
// PnP -- exists for the cases v1 CANNOT do (clipped, merged, partly occluded) and it stays
// exactly as it was. It is only WRONG where v1 is right: on a whole ring the inner corners
// carry a 6-12 px bias (the mask's hole boundary is not the gate's inner edge), the 8-point
// fit inherits it, and its MAX residual goes past the 3 px bar -- `pose_untrusted n=8
// reproj_max>3`, 789 of the pooled 3420 FLOOR frames, the pad's gate 1 among them
// (nested_candidate_mechanism.md; v2's 8.24 m is RIGHT and never trusted).
//
// So: when the blob IS a whole single gate frame -- and that is a geometric question, asked
// here of the contour and the two areas, never of a session or a gate id -- the outer square
// is measured v1's way and the pose is v1's 4-point fit. The inner square is still measured
// by v2 (it disambiguates the IPPE twin through pose::pick_twin, which is where v2 beats v1
// on the normal) but it is held OUT of the fit, so it can never push a right answer past the
// trust bar.
//
// Conventions as the rest of native/detector_v2: g++ only, C++17, OpenCV 4.5-4.8, no Python,
// deterministic. A "py:" / "v1:" comment quotes the line being reproduced.
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

#include "../detector/gate_core.hpp"
#include "../detector/npcompat.hpp"
#include "corners_internal.hpp"
#include "corners_pose.hpp"

namespace gv2 {

// ==========================================================================================
// gv2::blob_is_whole -- the cheap half of the completeness test, askable before any pixel of
// the corner stage has run. The expensive half (the quad, its aspect, the ring fill) needs a
// contour fit; this is the part that only needs what the segmenter already measured, and it
// is what pipeline_v2.cpp uses to keep a whole blob out of the range prune and the candidate
// cap. Necessary, not sufficient: a candidate that passes here still has to pass
// complete_blob() to be given v1's path.
// ==========================================================================================
bool blob_is_whole(const GateCandidate& cand, double free_min) {
    if (cand.clipped || cand.merged_junk || cand.nested_in.has_value()) return false;
    const size_t all = cand.outer_all_pts.size();
    if (all < 8) return false;
    return static_cast<double>(cand.outer_pts.size()) >= free_min * static_cast<double>(all);
}

namespace cx {

namespace {

const double kNaNc = std::numeric_limits<double>::quiet_NaN();

inline double norm_d(const cv::Point2d& a, const cv::Point2d& b) {
    return std::sqrt((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y));
}

// v1's DET_EDGE_REFINE sample grids, built once: gate_detector._EDGE_REFINE_* as
// gate_native.py hands them to the C++ (`er_ts = np.linspace(0.2, 0.8, 24)`,
// `er_offs = np.arange(-8, 8 + 1e-6, 0.5)`, `er_n_in = max(2, round(0.5 * 8 / 0.5))`).
struct ErGrids {
    std::vector<double> ts, offs;
    int n_in;
    ErGrids() {
        np_linspace(0.2, 0.8, 24, ts);
        np_arange(-8.0, 8.0 + 1e-6, 0.5, offs);
        n_in = std::max(2, py_round_int(0.5 * 8.0 / 0.5));
    }
};

const ErGrids& er_grids() {
    static const ErGrids g;
    return g;
}

// The gn::Config fields gn::Core::quad_corners_from_contour and ::refine_quad_edges actually
// read: the camera (FX/FY/CX/CY/K/dist/dist_active/IMG_W/IMG_H, through undistort_px and
// redistort_px) and the er_* block. Everything else keeps its gn::Config default, which
// neither of those two functions looks at. This is mask_v2.cpp's `config_from` pattern: the
// classical code is REUSED, never re-derived, so the two paths cannot drift.
gn::Config v1_config_from(const Cam& cam) {
    gn::Config g;
    g.FX = cam.K(0, 0);
    g.FY = cam.K(1, 1);
    g.CX = cam.K(0, 2);
    g.CY = cam.K(1, 2);
    g.IMG_W = cam.w;
    g.IMG_H = cam.h;
    g.K = cv::Mat(3, 3, CV_64F);
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 3; c++) g.K.at<double>(r, c) = cam.K(r, c);
    g.dist_active = cam.has_dist();
    if (g.dist_active) g.dist = cam.dist;
    const ErGrids& e = er_grids();
    g.er_ts = e.ts;
    g.er_offs = e.offs;
    g.er_n_in = e.n_in;
    return g;
}

// |a x b| of the quad (TL, TR, BR, BL) by the shoelace formula, always positive.
double quad_area(const cv::Point2d q[4]) {
    double s = 0.0;
    for (int i = 0; i < 4; i++) {
        const cv::Point2d& a = q[i];
        const cv::Point2d& b = q[(i + 1) % 4];
        s += a.x * b.y - b.x * a.y;
    }
    return 0.5 * std::fabs(s);
}

}  // namespace


// ==========================================================================================
// THE SQUARE-PAIR CONSISTENCY RULE (item 3 of the second failing-frame review).
//
// The two squares of one gate are CONCENTRIC and their apparent sizes are locked: whatever
// the range and whatever the viewing angle, one homography maps both, so
//     mean_side(inner) / (mean_side(outer) * k) == 1,   k = inner_m / outer_m.
// It is the same invariant the ring-fill test uses, applied to the two measured quads
// instead of to the pixels, and it is the only statement that can be made about a PAIR of
// quads without knowing the range.
//
// When it is violated the two quads are not one gate's two squares, and v2 keeps both anyway
// because "corners are the product" forbids deleting a measured square. That is what the
// review sees as TWO OVERLAPPING QUADS and as the teal box ballooning past the gate:
//   * 0128 f750 (near gate, 488x394): the outer `minrect` quad fits at 44.8 px IPPE residual
//     and spans the gate PLUS the adjacent gate's bar, the inner quad fits at 0.99 px, and
//     the ratio reads 0.440 against k = 0.555 -- the outer quad is 26 % too big. The pose
//     rides the inner square (4.59 m) while the drawn outer box is the ballooned one.
//   * 0127 f810 (split blob): outer 'extremes' at 23.85 px beside inner 'minrect' at
//     0.35 px, ratio 0.288 against 0.555.
// The extractor already KNOWS: `outer: derived nothing through the inner pose (agrees with 4
// measured corner(s) at 53.98 px)`. It just has no rule that acts on it.
//
// The rule: when both squares are fully measured and the ratio is more than
// `square_pair_tol` off 1, the WORSE square (fewer refiner-confirmed corners, then higher
// IPPE residual) is demoted to vis 1 with its "+refined" mark removed. NOTHING IS DELETED --
// the corners stay in uv8 and stay reported; they merely become eligible for the concentric
// derivation two steps later, which replaces them with the good square's own projection.
// `keep_outer` is the complete-blob path, where the outer square is v1's contour quad and is
// authoritative by construction, so only the inner square may lose.
// Returns -1 (nothing), 0 (inner demoted) or 1 (outer demoted).
// ==========================================================================================
int demote_inconsistent_square(std::array<cv::Point2f, 8>& uv8, std::array<int, 8>& vis8,
                               std::array<std::string, 8>& src8,
                               const std::vector<SubsetSolution>& sols_inner,
                               const std::vector<SubsetSolution>& sols_outer,
                               const CornerConfig& cfg, bool keep_outer, std::string& why) {
    if (!(cfg.square_pair_tol > 0.0)) return -1;
    const int* idx[2] = {INNER_IDX, OUTER_IDX};
    double side[2] = {0.0, 0.0};
    int conf[2] = {0, 0};
    for (int t = 0; t < 2; t++) {
        cv::Point2d q[4];
        for (int i = 0; i < 4; i++) {
            const size_t s = static_cast<size_t>(idx[t][i]);
            // measured only: a derived corner is model output and proves nothing about a
            // disagreement with the model.
            if (vis8[s] < 1 || !is_finite(uv8[s]) || src8[s].compare(0, 7, "derived") == 0)
                return -1;
            q[i] = cv::Point2d(static_cast<double>(uv8[s].x), static_cast<double>(uv8[s].y));
            conf[t] += (vis8[s] == 2) ? 1 : 0;
        }
        double sum = 0.0;
        for (int i = 0; i < 4; i++)
            sum += npc::norm2(q[(i + 1) % 4].x - q[i].x, q[(i + 1) % 4].y - q[i].y);
        side[t] = 0.25 * sum;
    }
    if (!(side[0] > 0.0) || !(side[1] > 0.0)) return -1;
    const double k = cfg.inner_m / cfg.outer_m;
    const double c = side[0] / (side[1] * k);
    if (std::fabs(c - 1.0) <= cfg.square_pair_tol) return -1;
    const double ri = sols_inner.empty() ? std::numeric_limits<double>::infinity()
                                         : sols_inner[0].reproj_max_px;
    const double ro = sols_outer.empty() ? std::numeric_limits<double>::infinity()
                                         : sols_outer[0].reproj_max_px;
    int bad;                                     // 0 = inner, 1 = outer
    if (keep_outer) bad = 0;
    else if (conf[0] != conf[1]) bad = (conf[0] < conf[1]) ? 0 : 1;
    else bad = (ri > ro) ? 0 : 1;
    for (int i = 0; i < 4; i++) {
        const size_t s = static_cast<size_t>(idx[bad][i]);
        vis8[s] = 1;
        const std::string& sk = src8[s];
        if (sk.size() >= 8 && sk.compare(sk.size() - 8, 8, "+refined") == 0)
            src8[s] = sk.substr(0, sk.size() - 8);
    }
    why = fmt("the two squares are %.2f of the gate's own ratio (bar %.2f): inner %.0f px "
              "%d/4 confirmed at %.2f px, outer %.0f px %d/4 at %.2f px -> the %s square is "
              "not this gate's, demoted to vis 1 for the concentric model to replace",
              c, cfg.square_pair_tol, side[0], conf[0], ri, side[1], conf[1], ro,
              bad == 0 ? "inner" : "outer");
    return bad;
}

// ==========================================================================================
// The blob-completeness test -- GEOMETRY ONLY.
//
// "Complete" means: this contour is the whole outer border of ONE square gate frame, with
// nothing of it cut away and nothing of anything else joined to it. That is what v1's
// regime 1 assumes (`det.contour is not None and not det.clipped`), and it is the only thing
// that makes v1's 4-point fit right.
//
//   1. NOT CUT BY THE FRAME.  No point of the outer boundary is within `border_margin_px`
//      of a frame edge -- the BOUNDARY, never the bbox, so a blob whose bbox grazes the
//      border but whose outline does not is still whole. This is v2's own `near_border`,
//      the same test the square loop uses to send a square to the line method, and it is
//      v1's `not det.clipped`, sharpened.
//      AND no SEAM: `complete_free_boundary_min` of the outline must survive the
//      segmenter's own free-boundary filter (`outer_pts` over `outer_all_pts`), which drops
//      border points and the cut where this candidate was carved out of a bigger component.
//      MEASURED, and this is not a formality: on the pad's gate 1 (0122 f184) 13 % of the
//      outline is seam, and v1's quad on that contour reads 17.4 px of IPPE residual and
//      7.76 m where the whole blob reads 8.20 m. A seam-cut blob is not v1's case.
//   2. NOT MERGED, NOT SEEN THROUGH ANOTHER GATE.  `merged_junk`: the segmenter kept a
//      neighbour attached to this blob. `nested_in`: this blob sits inside another
//      candidate's opening, so part of its outline is that gate's bar -- an occlusion
//      boundary, which carries no seam and which no measurement of this blob alone can
//      find (nested_candidate_mechanism.md §2). Both are v2's territory, not v1's.
//   3. (The segmenter's own `opening_ok` is NOT asked. It is a verdict about whether the
//      opening is RESOLVABLE, and on the pad's gate 1 it reads false or unresolved on 34 of
//      81 frames of the 0125 liftoff window while the blob is plainly a ring. Test 5 asks
//      the same question of the pixels directly and does not need the verdict.)
//   4. THE QUAD IS A SQUARE FRAME'S QUAD.  Convex, and its longest side no more than
//      `complete_max_aspect` times its shortest -- v1's own `_GATE_MAX_ASPECT` question,
//      asked of the fitted quad instead of the axis-aligned bbox.
//   5. THE RING IS FULL, AND IS A GATE'S RING.  A square gate frame of outer side s has
//      s^2 (1 - k^2) of pixels in it, k = inner/outer = concentric_k: the ring fraction is
//      pure gate geometry, and a homography scales the blob and its quad alike, so
//          A_pixels / ((1 - k^2) * A_quad)
//      is 1 for a whole gate at ANY range and ANY viewing angle. It is well under 1 for a
//      pair of gates bridged into one blob (the quad spans the space between them, which has
//      no pixels) and well over 1 for a solid panel with a hole in it. The bar is
//      `complete_ring_fill_tol` either side of 1.
//      NOTE this is the MODELLED ring, not the measured opening: a gate seen through this
//      one eats part of the opening (the pad's gate 1: the admitted hole is half its true
//      area) without touching a single pixel of this gate's ring, and that must not make a
//      whole gate "incomplete". The measured hole is reported, never tested.
//
// Every bar is a dimensionless RATIO. Nothing here is in pixels, in metres, or per session.
// ==========================================================================================
bool complete_blob(const GateCandidate& cand, const Pts2d& outer_all, const Pts2d& outer_free,
                   const cv::Point2d quad[4], const CornerConfig& cfg, double w_img,
                   double h_img, std::string& why) {
    if (!cfg.complete_blob_path) {
        why = "the complete-blob path is off";
        return false;
    }
    if (outer_all.empty()) {
        why = "no outer boundary";
        return false;
    }
    // 4 first: 5's ratio is against the quad's area, and a degenerate quad has none.
    std::vector<cv::Point2f> qf(4);
    for (int i = 0; i < 4; i++)
        qf[static_cast<size_t>(i)] =
            cv::Point2f(static_cast<float>(quad[i].x), static_cast<float>(quad[i].y));
    double lo = std::numeric_limits<double>::infinity(), hi = 0.0;
    for (int i = 0; i < 4; i++) {
        const double L = npc::norm2(quad[(i + 1) % 4].x - quad[i].x,
                                    quad[(i + 1) % 4].y - quad[i].y);
        lo = std::min(lo, L);
        hi = std::max(hi, L);
    }
    const double aq = quad_area(quad);
    if (!(lo > 0.0) || !(aq > 0.0) || !cv::isContourConvex(qf)) {
        why = "the fitted quad is degenerate or not convex";
        return false;
    }
    const double k2 = _CONCENTRIC_K * _CONCENTRIC_K;
    const double free_frac =
        static_cast<double>(outer_free.size()) / static_cast<double>(outer_all.size());
    const double aspect = hi / lo;
    const double fill = cand.area_px / ((1.0 - k2) * aq);
    const double hole_frac = cand.hole_area_px / aq;
    const char* op = !cand.opening_ok.has_value() ? "unresolved"
                                                  : (*cand.opening_ok ? "yes" : "no");
    const std::string num =
        fmt("boundary %.3f free, sides %.2f:1, ring fill %.2f, opening %s (%.3f of the quad, "
            "the concentric square is %.3f)",
            free_frac, aspect, fill, op, hole_frac, k2);

    if (near_border(outer_all, w_img, h_img, cfg.border_margin_px)) {
        why = fmt("%s -- the outer boundary reaches the frame edge", num.c_str());
        return false;
    }
    if (!(free_frac >= cfg.complete_free_boundary_min)) {
        why = fmt("%s -- part of the outline is a seam, not this blob's own edge (bar %.2f)",
                  num.c_str(), cfg.complete_free_boundary_min);
        return false;
    }
    if (cand.nested_in.has_value() || cand.merged_junk) {
        why = fmt("%s -- %s", num.c_str(),
                  cand.merged_junk ? "the blob still carries a neighbour"
                                   : "seen through another gate's opening");
        return false;
    }
    if (!(aspect <= cfg.complete_max_aspect)) {
        why = fmt("%s -- the quad is not a square frame's (bar %.2f)", num.c_str(),
                  cfg.complete_max_aspect);
        return false;
    }
    if (!(std::fabs(fill - 1.0) <= cfg.complete_ring_fill_tol)) {
        why = fmt("%s -- the pixels do not fill a gate's ring (tol %.2f)", num.c_str(),
                  cfg.complete_ring_fill_tol);
        return false;
    }
    why = fmt("whole ring: %s", num.c_str());
    return true;
}

// ==========================================================================================
// v1's outer quad: gn::Core::quad_corners_from_contour on the blob's own outer contour.
// The classical code itself, linked into this module (native/build.sh adds
// native/detector/observe.cpp beside detect.cpp), not a second copy of it here.
//
// Note this is the SAME function v2's `quad_from_contour` ports (hull -> the 0.02..0.18
// epsilon ladder -> a convex 4-gon -> TL,TR,BR,BL); what differs on the complete path is
// that its answer is the only candidate, not one of three ranked by the per-corner refiner.
// ==========================================================================================
bool v1_outer_quad(const Pts2d& outer_all, const Cam& cam, const CornerConfig& cfg,
                   cv::Point2d out[4]) {
    if (outer_all.size() < 4) return false;
    // v1 is handed `det.contour`, a cv::findContours contour: INTEGER pixel coordinates
    // (CV_32SC2), and its hull/approxPolyDP work on those. The segmenter's `outer_all_pts`
    // are the same contour points (plus the bbox origin) widened to float, so the round trip
    // is exact and the two detectors see byte-for-byte the same polygon.
    std::vector<cv::Point> cont;
    cont.reserve(outer_all.size());
    for (size_t i = 0; i < outer_all.size(); i++)
        cont.push_back(cv::Point(py_round_int(outer_all[i].x), py_round_int(outer_all[i].y)));
    const gn::Core core(v1_config_from(cam));
    double q[8];
    if (!core.quad_corners_from_contour(cv::Mat(cont), cfg.min_quad_area_px, q)) return false;
    for (int i = 0; i < 4; i++) out[i] = cv::Point2d(q[2 * i], q[2 * i + 1]);
    return true;
}

// ==========================================================================================
// v1's DET_EDGE_REFINE: gn::Core::refine_quad_edges(img, coarse, red_inside=true).
//
// Four TLS line fits, one per side, each over 24 profiles across the middle 60 % of the side,
// intersected pairwise -- the corner is where the two SIDES cross, so each corner is averaged
// over ~48 sub-pixel edge crossings. v2's own refiner works per corner over the two arms next
// to it, which is what lets it refine a 2-corner square, and is also why its corners move
// more frame to frame (16-45 px p90 against v1's 7-14).
//
// Whole-quad, all four corners or none: `false` leaves the coarse quad standing, exactly as
// v1's `if refined is not None` does.
// ==========================================================================================
bool v1_refine_quad_edges(const cv::Mat& img_bgr, const Cam& cam, const cv::Point2d coarse[4],
                          cv::Point2d out[4]) {
    if (img_bgr.empty()) return false;
    const gn::Core core(v1_config_from(cam));
    double c[8], r[8];
    for (int i = 0; i < 4; i++) {
        c[2 * i] = coarse[i].x;
        c[2 * i + 1] = coarse[i].y;
    }
    if (!core.refine_quad_edges(img_bgr, c, /*red_inside=*/true, r)) return false;
    for (int i = 0; i < 4; i++) {
        if (!std::isfinite(r[2 * i]) || !std::isfinite(r[2 * i + 1])) return false;
        out[i] = cv::Point2d(r[2 * i], r[2 * i + 1]);
    }
    return true;
}


// ==========================================================================================
// THE MASK'S EROSION -- measured by the refiner, applied where the refiner cannot measure.
//
// refine_quad_edges moves the contour quad from the MASK's boundary onto the IMAGE's own
// half-contrast edges. That move is not noise and it is not zero-mean: the segmentation
// threshold cuts inside the ring's true outline, so the contour quad is systematically SMALL
// and the IPPE range systematically SHORT -- 2.5 px per edge on a 60 px side is 8 % of range,
// which is exactly the far-blob residue (stage1_contour_quad.md section 8.1). DET_EDGE_REFINE
// is the cure and it is also the METER: every successful refine is one measurement of the
// erosion, in the same frame, on the same mask, through the same threshold.
//
// So a blob the refiner cannot measure -- too few pixels across the ring, too little contrast
// for 24 profiles over the middle 60 % of four sides -- is not left with the raw mask
// boundary (which measurably loses: +213 FLOOR, section 3) and is not left out either. It
// gets the erosion the OTHER blobs in this session measured. Nothing here is a constant: with
// no successful refine in the session there is no correction, and the bar on how big an
// erosion may be is a fraction of the ring's own width, not a number of pixels.
// ==========================================================================================
bool measure_edge_bias(const cv::Point2d coarse[4], const cv::Point2d refined[4], double d[4],
                       double& mean_side_px) {
    cv::Point2d c(0.0, 0.0);
    for (int i = 0; i < 4; i++) c += coarse[i];
    c *= 0.25;
    double sum_side = 0.0;
    for (int k = 0; k < 4; k++) {
        const cv::Point2d& p0 = coarse[k];
        const cv::Point2d& p1 = coarse[(k + 1) % 4];
        const cv::Point2d t = p1 - p0;
        const double L = std::sqrt(t.x * t.x + t.y * t.y);
        if (!(L > 1e-6)) return false;
        sum_side += L;
        // outward unit normal of this side (away from the quad's own centre)
        cv::Point2d n(-t.y / L, t.x / L);
        const cv::Point2d mid = 0.5 * (p0 + p1);
        if ((mid.x - c.x) * n.x + (mid.y - c.y) * n.y < 0.0) n = -n;
        const cv::Point2d midr = 0.5 * (refined[k] + refined[(k + 1) % 4]);
        d[k] = (midr.x - mid.x) * n.x + (midr.y - mid.y) * n.y;
        if (!std::isfinite(d[k])) return false;
    }
    mean_side_px = 0.25 * sum_side;
    return true;
}

bool offset_quad(const cv::Point2d in[4], const double d[4], cv::Point2d out[4]) {
    cv::Point2d c(0.0, 0.0);
    for (int i = 0; i < 4; i++) c += in[i];
    c *= 0.25;
    cv::Point2d a[4], b[4];                       // side k runs a[k] -> b[k], already moved
    for (int k = 0; k < 4; k++) {
        const cv::Point2d& p0 = in[k];
        const cv::Point2d& p1 = in[(k + 1) % 4];
        const cv::Point2d t = p1 - p0;
        const double L = std::sqrt(t.x * t.x + t.y * t.y);
        if (!(L > 1e-6)) return false;
        cv::Point2d n(-t.y / L, t.x / L);
        const cv::Point2d mid = 0.5 * (p0 + p1);
        if ((mid.x - c.x) * n.x + (mid.y - c.y) * n.y < 0.0) n = -n;
        a[k] = p0 + d[k] * n;
        b[k] = p1 + d[k] * n;
    }
    // corner j is where side j-1 meets side j (both already offset)
    for (int j = 0; j < 4; j++) {
        const int k0 = (j + 3) % 4, k1 = j;
        const cv::Point2d r = b[k0] - a[k0], s = b[k1] - a[k1];
        const double den = r.x * s.y - r.y * s.x;
        if (std::fabs(den) < 1e-9) return false;    // consecutive sides parallel
        const cv::Point2d w = a[k1] - a[k0];
        const double u = (w.x * s.y - w.y * s.x) / den;
        out[j] = a[k0] + u * r;
        if (!std::isfinite(out[j].x) || !std::isfinite(out[j].y)) return false;
    }
    return true;
}

bool debias_quad(cv::Point2d q[4], const EdgeBias& bias, const CornerConfig& cfg,
                 std::vector<std::string>& reasons) {
    double sum = 0.0;
    for (int k = 0; k < 4; k++) sum += norm_d(q[k], q[(k + 1) % 4]);
    const double mean_side = 0.25 * sum;
    if (!(mean_side > 1.0)) return false;
    const double kk = cfg.outer_m > 0.0 ? cfg.inner_m / cfg.outer_m : 0.555;
    const double ring_w = 0.5 * (1.0 - kk) * mean_side;     // the ring's own width, in px
    const double cap = cfg.complete_debias_max_ring_frac * ring_w;
    // PIXELS, not a fraction of the side. Both mechanisms were carried in EdgeBias and the
    // data picks this one: the residue reads 6-8 % short at a 60-120 px side, which is
    // 2-3 px per edge -- the SAME absolute offset the refiner measures on the 300-500 px
    // near blobs, where 2-3 px is under 1 % and invisible. A threshold on a blurred channel
    // moves the boundary by a distance set by the blur and the gradient, not by how far away
    // the object is; approxPolyDP's chord truncation (the fractional term) is second order.
    double d[4];
    double big = 0.0;
    for (int k = 0; k < 4; k++) {
        d[k] = std::max(-cap, std::min(cap, bias.px[k]));
        big = std::max(big, std::fabs(d[k]));
    }
    // Under 2 % of the ring's width there is nothing to correct, and then this is v1's RAW
    // mask quad, which is measured to lose against v2's own ranked quads (+213 FLOOR in the
    // 120-250 px bucket, stage1_contour_quad.md section 3). Hand it back.
    if (!(big >= 0.02 * ring_w)) return false;
    cv::Point2d out[4];
    if (!offset_quad(q, d, out)) return false;
    double moved = 0.0;
    for (int k = 0; k < 4; k++) {
        moved = std::max(moved, norm_d(out[k], q[k]));
        q[k] = out[k];
    }
    reasons.push_back(fmt("outer: the image will not support the classical edge refinement "
                          "(side %.1f px) -> the quad is moved out by the erosion this "
                          "session's refined blobs measured, [%.2f %.2f %.2f %.2f] px of a "
                          "%.1f px ring, corners moved %.2f px; the corners stay unconfirmed",
                          mean_side, d[0], d[1], d[2], d[3], ring_w, moved));
    return true;
}

// ==========================================================================================
// THE NORMAL NEEDS TWO DEPTHS.
//
// SOLVEPNP_IPPE_SQUARE on ONE planar square returns TWO poses whose four corners project to
// the same four pixels; they differ by a reflection of the plane through the viewing ray, so
// their normals differ by twice the tilt and NO residual can tell them apart. v2's own path
// never had this problem: it fits both concentric squares at once, and two squares of known
// different SIZE in one plane fix the plane's tilt the way a single square cannot. The
// complete-blob path gave that up to get v1's range, and paid for it -- the pad-window normal
// test went 22 -> 74 of ~2060 trusted poses.
//
// This takes it back without giving up the range. The 4-point outer fit keeps the
// translation, the range and the residual that earn its trust; the orientation is re-solved
// over all EIGHT measured corners (`pose::obj_gate8`, inner first -- D-01) and only the
// rotation is adopted. `pick_twin` already chose a twin against the inner square, so this
// usually confirms it to a fraction of a degree; where it does not, the two-depth answer is
// the one with the evidence.
//
// Availability is a precondition, not a fallback: every one of the eight corners must be an
// independent MEASUREMENT (`src8 != "derived"` -- a corner the concentric model produced is
// the pose's own output and carries no new depth), and the 8-point fit's range must agree
// with the 4-point fit's. When it is not available the caller does not publish a normal at
// all, which is why extract_corners refuses the complete path outright unless the inner
// square is measured.
// ==========================================================================================
bool orient_from_two_depths(const std::array<cv::Point2f, 8>& uv8m,
                            const std::array<bool, 8>& independent, const CornerConfig& cfg,
                            const Cam& cam, SubsetSolution& pose,
                            std::vector<std::string>& reasons) {
    if (!cfg.complete_two_depth_normal) return false;
    Pts2d pts8;
    pts8.reserve(8);
    for (int k = 0; k < 8; k++) {
        const size_t u = static_cast<size_t>(k);
        if (!independent[u] || !std::isfinite(uv8m[u].x) || !std::isfinite(uv8m[u].y))
            return false;
        pts8.push_back(cv::Point2d(uv8m[u].x, uv8m[u].y));
    }
    const std::vector<cv::Point3d> obj8 = pose::obj_gate8(cfg.inner_m, cfg.outer_m);
    const std::optional<pose::PointsFit> f = pose::solve_points(obj8, pts8, cam, &pose);
    if (!f.has_value()) return false;
    const double r8 = cv::norm(f->tvec), r4 = pose.range_m;
    if (!(r8 > 0.0) || !(r4 > 0.0)) return false;
    // Not the same gate if the two fits' ranges disagree: relative, so the same bar at 3 m
    // and at 30 m.
    if (std::fabs(r8 / r4 - 1.0) > cfg.complete_normal_range_tol) {
        reasons.push_back(fmt("normal: the 8-point two-depth fit reads %.3f m against the "
                              "outer square's %.3f m (bar %.0f %%) -> not the same gate, the "
                              "outer square's own normal stands",
                              r8, r4, 100.0 * cfg.complete_normal_range_tol));
        return false;
    }
    cv::Mat rv = (cv::Mat_<double>(3, 1) << f->rvec[0], f->rvec[1], f->rvec[2]), Rm;
    cv::Rodrigues(rv, Rm);
    cv::Matx33d R8;
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 3; c++) R8(r, c) = Rm.at<double>(r, c);
    const cv::Vec3d n8(R8(0, 2), R8(1, 2), R8(2, 2));     // py _make_solution: R[:, 2]
    const cv::Vec3d n4 = pose.normal_cam;
    // The consumer flips the normal toward the camera, so the two are compared up to sign.
    const double c = std::min(1.0, std::fabs(n8.dot(n4)) /
                                       std::max(1e-12, cv::norm(n8) * cv::norm(n4)));
    const double deg = std::acos(c) * 180.0 / CV_PI;
    pose.rvec = f->rvec;
    pose.R = R8;
    pose.normal_cam = n8;
    reasons.push_back(fmt("normal: a 4-point square's normal is twofold-ambiguous, so the "
                          "orientation is re-solved over both squares (8 measured corners, "
                          "%.3f m against the outer square's %.3f m) -- it moved %.1f deg; "
                          "the range and its %.2f px residual stay the outer square's",
                          r8, r4, deg, pose.reproj_max_px));
    return true;
}

}  // namespace cx
}  // namespace gv2
