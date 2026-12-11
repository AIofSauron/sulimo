// flight_client/gate_localize_filter_v2.py -> gv2::LocalizeFilter and its three free
// helpers: which v2 detections are good enough to LOCALIZE from.
//
// Nothing here deletes a detection; update() only marks it (usable, reason), and the parity
// check compares those pairs byte for byte -- so, as in verdict_v2.cpp, the test ORDER and
// the format strings are the module and may not be tidied.
//
// LOC_MAX_RANGE_M is a parameter on the PYTHON side only (params.yaml); here it has already
// become LocalizeConfig::range_max_m, which flight_client/gate_v2_native.py fills from the
// Python dataclass. Nothing in this file reads an environment variable.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include <opencv2/imgproc.hpp>

#include "gate_v2_core.hpp"

namespace gv2 {
namespace {

const double kNaN = std::numeric_limits<double>::quiet_NaN();

// py gate_localize_filter_v2._side_px (:137) writes these two out as literals rather than
// reading cfg.outer_m / cfg.inner_m, so they stay literals here: overriding the config must
// not change _side_px, exactly as it does not in the Python.
const double kSIDE_INNER_M = 1.4986;
const double kSIDE_OUTER_M = 2.69875;

// py np.round(x).astype(np.int32): numpy rounds HALF TO EVEN (npy_rint), which is std::rint
// under the default rounding mode -- NOT std::round.
inline int np_round_i32(double v) { return static_cast<int>(std::rint(v)); }

// py int((np.asarray(gc.vis8) == 2).sum()) -- corners the refiner confirmed on two edges.
int n_confirmed(const GateCorners& gc) {
    int n = 0;
    for (size_t i = 0; i < 8; i++)
        if (gc.vis8[i] == 2) n++;
    return n;
}

// py passes_static calls `gv2.features(gc, img_bgr, K, None, dom=dom)` -- cfg=None, i.e. a
// DEFAULT VerdictConfig, NOT the caller's. red_sample_min_px is the only VerdictConfig field
// features() reads, so when the caller's Judge carries the default value its own features()
// is used; otherwise a throwaway Judge with a default config does it, carrying the SAME K
// (Judge::K()), so every field features() returns is the Python's -- fx included.
Features features_py_default_cfg(const Judge& judge, const GateCorners& gc,
                                 const cv::Mat& img_bgr, const cv::Mat& dom) {
    const VerdictConfig def;
    if (judge.cfg().red_sample_min_px == def.red_sample_min_px)
        return judge.features(gc, img_bgr, dom);
    const Judge fallback(judge.K(), def);
    return fallback.features(gc, img_bgr, dom);
}

}  // namespace

// py corner_bbox (:118): (x1, y1, x2, y2) of the finite corners, falling back to the
// candidate's blob extent when fewer than two corners exist. The blob extent can be much
// wider than the gate (a barrier merged into the ring); the corners are the gate.
std::array<double, 4> corner_bbox(const GateCorners& gc) {
    const std::array<bool, 8> ok = finite8(gc.uv8);
    int n = 0;
    for (size_t i = 0; i < 8; i++)
        if (ok[i]) n++;
    std::array<double, 4> bb;
    if (n >= 2) {
        // py p[:, 0].min() etc. on the float32 corners, then float(): min/max are exact, so
        // taking them on the widened values is the same number.
        double x0 = 0.0, y0 = 0.0, x1 = 0.0, y1 = 0.0;
        bool first = true;
        for (size_t i = 0; i < 8; i++) {
            if (!ok[i]) continue;
            const double x = static_cast<double>(gc.uv8[i].x);
            const double y = static_cast<double>(gc.uv8[i].y);
            if (first) {
                x0 = x1 = x;
                y0 = y1 = y;
                first = false;
            } else {
                x0 = std::min(x0, x);
                y0 = std::min(y0, y);
                x1 = std::max(x1, x);
                y1 = std::max(y1, y);
            }
        }
        bb[0] = x0;
        bb[1] = y0;
        bb[2] = x1;
        bb[3] = y1;
        return bb;
    }
    // py: tuple(float(x) for x in gc.cand.bbox) -- (x1, y1, x2, y2), x2/y2 EXCLUSIVE.
    for (size_t i = 0; i < 4; i++) bb[i] = static_cast<double>(gc.cand.bbox[i]);
    return bb;
}

// py _side_px (:130): the LONGEST edge of the outer square when all four corners are present,
// else of the inner scaled to outer. Longest, not mean: on an askew gate the foreshortened
// edges shrink while the edge nearest the image plane still reads the true apparent size.
//
// uv8 is FLOAT32 (gate_corners_v2:1484) and this function, unlike features(), never widens
// it: the differences, np.linalg.norm (BLAS sdot then sqrt) and np.max all happen in float32,
// and only the result is widened before the scale multiply. Reproduced literally.
double side_px(const GateCorners& gc) {
    const std::array<bool, 8> ok = finite8(gc.uv8);
    static const int idx[2][4] = {{4, 5, 6, 7}, {0, 1, 2, 3}};
    const double scale[2] = {1.0, kSIDE_OUTER_M / kSIDE_INNER_M};
    for (int t = 0; t < 2; t++) {
        bool all_ok = true;
        for (int j = 0; j < 4; j++)
            if (!ok[static_cast<size_t>(idx[t][j])]) all_ok = false;
        if (!all_ok) continue;
        float best = 0.0f;
        for (int i = 0; i < 4; i++) {
            const cv::Point2f& a = gc.uv8[static_cast<size_t>(idx[t][i])];
            const cv::Point2f& b = gc.uv8[static_cast<size_t>(idx[t][(i + 1) % 4])];
            const float dx = b.x - a.x, dy = b.y - a.y;
            float s = 0.0f;            // sdot, sequential from 0 (n = 2, netlib's tail loop)
            s += dx * dx;
            s += dy * dy;
            const float e = std::sqrt(s);
            if (i == 0 || e > best) best = e;      // np.max over the four float32 lengths
        }
        return static_cast<double>(best) * scale[t];
    }
    return kNaN;
}

// py _hole_clear_coverage (:145): the largest connected NON-red region inside the (shrunk)
// inner quad, as a share of the quad's area. NaN when the inner quad is not fully present.
// This is the hollow-gate test: an empty opening is one region (~1.0); another gate seen
// through the opening is an island in it and the surround stays connected (~0.9); a bar or
// barrier across the opening splits it (~0.5); a solid red panel leaves nothing (~0).
double hole_clear_coverage(const GateCorners& gc, const cv::Mat& dom, double shrink,
                           double red_dom) {
    ProfTimer _pt(PV_FIL_HOLE);
    const std::array<bool, 8> ok = finite8(gc.uv8);
    for (size_t i = 0; i < 4; i++)
        if (!ok[i]) return kNaN;                   // py: `if not _finite(uv)[:4].all()`
    if (dom.empty()) return kNaN;                  // the Python would raise; the callers
                                                   // only reach here with a frame in hand
    // py: q = uv[:4].astype(np.float64); c = q.mean(axis=0); q = c + shrink * (q - c).
    // That is _shrink_quad written out, so helpers_v2.cpp's port of it is reused.
    cv::Point2d q0[4], q[4];
    for (size_t i = 0; i < 4; i++) q0[i] = cv::Point2d(gc.uv8[i].x, gc.uv8[i].y);
    shrink_quad(q0, shrink, q);

    const int H = dom.rows, W = dom.cols;
    double minx = q[0].x, miny = q[0].y, maxx = q[0].x, maxy = q[0].y;
    for (size_t i = 1; i < 4; i++) {
        minx = std::min(minx, q[i].x);
        miny = std::min(miny, q[i].y);
        maxx = std::max(maxx, q[i].x);
        maxy = std::max(maxy, q[i].y);
    }
    // py: np.floor/np.ceil then .astype(int), then max(0, .) and min(W/H, . + 1). The clamps
    // are applied in double here so an absurd (but finite) quad cannot overflow the int
    // conversion; for any coordinate a camera can produce the two give the same value.
    const int x1 = static_cast<int>(std::max(0.0, std::floor(minx)));
    const int y1 = static_cast<int>(std::max(0.0, std::floor(miny)));
    const int x2 = static_cast<int>(std::min(static_cast<double>(W), std::ceil(maxx) + 1.0));
    const int y2 = static_cast<int>(std::min(static_cast<double>(H), std::ceil(maxy) + 1.0));
    if (x2 - x1 < 2 || y2 - y1 < 2) return kNaN;

    cv::Mat m = cv::Mat::zeros(y2 - y1, x2 - x1, CV_8U);
    cv::Point pts[4];
    for (size_t i = 0; i < 4; i++)
        pts[i] = cv::Point(np_round_i32(q[i].x - x1), np_round_i32(q[i].y - y1));
    cv::fillConvexPoly(m, pts, 4, cv::Scalar(1));
    const int n = cv::countNonZero(m);    // py int(m.sum()); m holds only 0 and 1
    if (n < 16) return kNaN;

    // py: clear = ((dom[y1:y2, x1:x2] <= red_dom) & (m > 0)).astype(np.uint8). numpy compares
    // a float32 array against a Python float by casting the SCALAR to float32 (value-based
    // casting), so the bound is rounded to float32 before the comparison.
    const float rd = static_cast<float>(red_dom);
    cv::Mat clear(m.rows, m.cols, CV_8U);
    for (int r = 0; r < m.rows; r++) {
        const float* dp = dom.ptr<float>(y1 + r) + x1;
        const unsigned char* mp = m.ptr<unsigned char>(r);
        unsigned char* cp = clear.ptr<unsigned char>(r);
        for (int c = 0; c < m.cols; c++) cp[c] = (dp[c] <= rd && mp[c] > 0) ? 1 : 0;
    }
    cv::Mat labels, stats, centroids;
    pc_add(PC_CCPASS, 1);
    const int k = cv::connectedComponentsWithStats(clear, labels, stats, centroids, 4);
    if (k <= 1) return 0.0;
    int best = stats.at<int>(1, cv::CC_STAT_AREA);        // py stats[1:, CC_STAT_AREA].max()
    int best_lab = 1;
    for (int i = 2; i < k; i++)
        if (stats.at<int>(i, cv::CC_STAT_AREA) > best) {
            best = stats.at<int>(i, cv::CC_STAT_AREA);
            best_lab = i;
        }
    // D-112 revisited (round 2). A gate standing in the opening is an "island" only while it
    // is small and clear of the rim. A far gate that nearly fills the opening and TOUCHES its
    // edge cuts the non-red surround into two pieces, and the largest reads 0.43-0.60 -- a
    // bar signature. What still separates them is physical: an OPAQUE FRAME ENCLOSES CLEAR
    // SPACE between its rim and anything seen through it, so a non-red region that never
    // reaches the rim is evidence FOR a gate. A bar or a barrier leaves only pieces that all
    // reach the rim. Every non-red component that does not touch the rim is therefore counted
    // with the largest one. Empty opening 1.0, bar ~0.5, panel ~0: all unchanged. No new
    // threshold.
    cv::Mat rim;
    cv::erode(m, rim, cv::Mat(), cv::Point(-1, -1), 1, cv::BORDER_CONSTANT, cv::Scalar(0));
    cv::subtract(m, rim, rim);
    std::vector<unsigned char> on_rim(static_cast<size_t>(k), 0);
    for (int r = 0; r < m.rows; r++) {
        const unsigned char* rp = rim.ptr<unsigned char>(r);
        const int* lp = labels.ptr<int>(r);
        for (int c = 0; c < m.cols; c++)
            if (rp[c] && lp[c] > 0) on_rim[static_cast<size_t>(lp[c])] = 1;
    }
    double kept = static_cast<double>(best);
    for (int i = 1; i < k; i++)
        if (i != best_lab && !on_rim[static_cast<size_t>(i)])
            kept += static_cast<double>(stats.at<int>(i, cv::CC_STAT_AREA));
    return kept / static_cast<double>(n);
}

// ROUND 10 -- "is the ring a ring?" asked as a COVERAGE, not as a mean level. The same pair of
// helpers as verdict_v2.cpp, against this file's own LocalizeConfig::ring_red_frac_min, so the
// quick-look and the replays answer the ring question the same way the flight path does. Falls
// back to the mean-level test when the annulus is not measurable (n_ring < red_sample_min_px,
// where red_ring is NaN too, so the two guards coincide).
bool ring_not_red(const Features& f, const LocalizeConfig& cfg) {
    if (cfg.ring_red_frac_test && std::isfinite(f.ring_red_frac))
        return f.ring_red_frac < cfg.ring_red_frac_min;
    return std::isfinite(f.red_ring) && f.red_ring < cfg.ring_red_min;
}
std::string ring_not_red_why(const Features& f, const LocalizeConfig& cfg) {
    if (cfg.ring_red_frac_test && std::isfinite(f.ring_red_frac))
        return fmt("ring_not_red frac=%.2f<%.2f of the annulus is mask-red", f.ring_red_frac,
                   cfg.ring_red_frac_min);
    return fmt("ring_not_red red_ring=%.0f", f.red_ring);
}

// py _size_range_angular (anygap). Longest edge by subtended angle, of the outer square when
// all four corners are present, else of the inner with the inner side length; side / (2 tan(a/2)).
double size_range_angular(const GateCorners& gc, const Cam& cam, double outer_m) {
    const std::array<bool, 8> ok = finite8(gc.uv8);
    static const int idx[2][4] = {{4, 5, 6, 7}, {0, 1, 2, 3}};
    const double side_m[2] = {outer_m, outer_m * kSIDE_INNER_M / kSIDE_OUTER_M};
    const cv::Matx33d Ki = cam.K.inv();
    for (int t = 0; t < 2; t++) {
        bool all_ok = true;
        for (int j = 0; j < 4; j++)
            if (!ok[static_cast<size_t>(idx[t][j])]) all_ok = false;
        if (!all_ok) continue;
        Pts2d in(4), p;
        for (int j = 0; j < 4; j++) {
            const cv::Point2f& q = gc.uv8[static_cast<size_t>(idx[t][j])];
            in[static_cast<size_t>(j)] = cv::Point2d(q.x, q.y);
        }
        cam.undistort(in, p);
        cv::Vec3d ray[4];
        for (int j = 0; j < 4; j++) {
            const cv::Point2d& q = p[static_cast<size_t>(j)];
            if (!std::isfinite(q.x) || !std::isfinite(q.y)) return kNaN;
            cv::Vec3d v = Ki * cv::Vec3d(q.x, q.y, 1.0);
            ray[j] = v / cv::norm(v);
        }
        double a = 0.0;
        for (int j = 0; j < 4; j++)
            a = std::max(a, std::acos(std::max(-1.0, std::min(1.0, ray[j].dot(ray[(j + 1) % 4])))));
        return a > 0.0 ? side_m[t] / (2.0 * std::tan(0.5 * a)) : kNaN;
    }
    return kNaN;
}

// py passes_static (:178). The per-detection test, in the Python's order. An empty `img_bgr`
// is the Python's `img_bgr is None`: the colour tests are skipped entirely.
std::pair<bool, std::string> passes_static(const GateCorners& gc, const std::string& label,
                                           double fx, const LocalizeConfig& cfg,
                                           const cv::Mat& img_bgr, const cv::Mat& dom,
                                           const Judge& judge, const aigp::Upright* up,
                                           const Cam* size_angular) {
    if (cfg.require_verdict_gate && label != kGATE)
        return std::make_pair(false, fmt("verdict=%s", label.c_str()));
    if (!gc.pose.has_value()) return std::make_pair(false, std::string("no_pose"));
    const SubsetSolution& pose = *gc.pose;

    const int n_pts = pose.n_pts;
    const double side = side_px(gc);
    // py calls the confirmed-corner count twice under two names (n_conf_fit for the bar, n_conf
    // for the confirmed-count gate below); `gc` is untouched in between, so it is one count.
    const int n_conf = n_confirmed(gc);
    // a 4-point fit whose four corners were all refiner-confirmed is as good a measurement as
    // a 6-point fit: same 3 px bar. The 4 is the Python's own literal, not cfg.min_confirmed.
    double bar = (n_pts >= cfg.multi_fit_pts || n_conf >= 4) ? cfg.multi_fit_px
                                                             : cfg.max_reproj_px;
    if (std::isfinite(side)) bar = std::max(bar, cfg.reproj_side_frac * side);
    const int min_pts = pose.gravity ? 3 : 4;       // DET_V3_GRAVITY_POSE: three corners and the vertical are a fit
    if (pose.reproj_max_px > bar || n_pts < min_pts)
        return std::make_pair(
            false, fmt("pose_untrusted reproj=%.1f n=%d bar=%.1f", pose.reproj_max_px, n_pts, bar));

    // py: nrm = np.asarray(pose.normal_cam, float); `nrm.shape == (3,)` always holds for a
    // cv::Vec3d, so only the bound is left.
    {   // --gate-upright (upright.hpp): |n.y| with no upright, as flown; else against the frame's vertical
        const double nc[3] = {pose.normal_cam[0], pose.normal_cam[1], pose.normal_cam[2]};
        const double tl = aigp::tilt_cv(nc, up);
        if (tl > cfg.max_normal_tilt) return std::make_pair(false, fmt("normal_tilt %.2f", tl));
    }
    if (pose.facing <= 0) return std::make_pair(false, std::string("facing_away"));

    const bool strong = n_pts >= cfg.strong_fit_pts && pose.reproj_max_px <= cfg.strong_fit_px;
    if (n_conf < cfg.min_confirmed && !strong)
        return std::make_pair(false, fmt("confirmed=%d", n_conf));

    const double r = pose.range_m;
    if (!(cfg.range_min_m <= r && r <= cfg.range_max_m))
        return std::make_pair(false, fmt("range=%.1f", r));
    if (std::isfinite(side) && side > 0.0) {
        double r_size = fx * cfg.outer_m / side;
        if (size_angular) {   // anygap DET_V2_SIZE_ANGULAR: the angular form where it is defined
            const double ra = size_range_angular(gc, *size_angular, cfg.outer_m);
            if (std::isfinite(ra)) r_size = ra;
        }
        if (std::fabs(r_size - r) > cfg.size_agree_frac * r)
            return std::make_pair(false,
                                  fmt("size_range_disagree %.1f vs %.1f", r_size, r));
    }

    // DET_V3_FILTER_COLOUR_GUARD_FIX: py `colour_tests_active(cfg)` (gate_localize_filter_v2:210)
    const bool colour_active = !cfg.colour_guard_fix ||
        (cfg.hole_red_max < 1e5 || cfg.ring_red_min > -1e5 || cfg.red_margin_min > -1e5 ||
         cfg.hole_clear_min > 0.0);
    if (!img_bgr.empty() && colour_active) {     // py: `if img_bgr is not None` (and the fix)
        cv::Mat d = dom;
        if (d.empty()) d = red_dominance_f32(img_bgr);       // py: `if dom is None`
        const Features f = features_py_default_cfg(judge, gc, img_bgr, d);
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
        // the segmentation hole itself is the evidence: only an admitted opening (enclosed,
        // non-red, concentric, annulus-filled) ever becomes `hole_pts`. `opening_ok` is a
        // separate RESOLVABILITY flag and may be None on a perfectly hollow gate.
        const bool seg_hole = gc.cand.hole_pts.has_value() && !gc.cand.hole_pts->empty();
        const double rh = seg_hole ? kNaN : f.red_hole;
        const double rr = f.red_ring;
        const double rm = seg_hole ? kNaN : f.red_margin;
        if (!(std::isfinite(rr)   /* round 5: the RING only; rh/rm are not asked of a segmentation hole */))
            return std::make_pair(false, std::string("no_colour_stats"));
        if (rh > cfg.hole_red_max)
            return std::make_pair(false, fmt("centre_not_clear red_hole=%.0f", rh));
        if (ring_not_red(f, cfg)) return std::make_pair(false, ring_not_red_why(f, cfg));
        if (rm < cfg.red_margin_min) return std::make_pair(false, fmt("red_margin=%.0f", rm));
        const double cover = seg_hole ? kNaN : hole_clear_coverage(gc, d, cfg.hole_shrink, cfg.red_px_dom);
        if (std::isfinite(cover) && cover < cfg.hole_clear_min)
            return std::make_pair(false, fmt("centre_obstructed clear=%.2f", cover));
    }
    return std::make_pair(true, std::string("ok"));
}

// ==========================================================================
// LocalizeFilter -- stateful: update() once per frame, in order.
// ==========================================================================

LocalizeFilter::LocalizeFilter(const LocalizeConfig& cfg) : cfg_(cfg) {}

// py LocalizeFilter.update (:251) -> [(usable, reason)] aligned with `gcs`.
std::vector<std::pair<bool, std::string>> LocalizeFilter::update(
    int k, const std::vector<GateCorners>& gcs, const std::vector<std::string>& labels, double fx,
    const cv::Mat& img_bgr, const Judge& judge, const cv::Mat& dom_in, const aigp::Upright* up) {
    const LocalizeConfig& cfg = cfg_;

    // py: self.tracks = [t for t in self.tracks if k - t.hits[-1] < cfg.window]. A track
    // always carries at least one hit (it gets one in the frame that created it), so the
    // empty case the Python would raise on cannot arise.
    {
        std::vector<Track> kept;
        kept.reserve(tracks_.size());
        for (size_t i = 0; i < tracks_.size(); i++) {
            const Track& t = tracks_[i];
            if (!t.hits.empty() && k - t.hits.back() < cfg.window) kept.push_back(tracks_[i]);
        }
        tracks_.swap(kept);
    }

    // py: dom is computed ONCE per frame and handed to every passes_static.
    cv::Mat dom = dom_in;   // the frame's, when PipelineV2 already has it; else computed here
    if (!img_bgr.empty() && !gcs.empty() && dom.empty()) { ProfTimer _pt(PV_FIL_DOM); dom = red_dominance_f32(img_bgr); }

    // py: `for gc, v in zip(gcs, verdicts)` -- zip stops at the shorter of the two.
    const size_t n = std::min(gcs.size(), labels.size());
    std::vector<std::pair<bool, std::string>> out;
    out.reserve(n);
    for (size_t i = 0; i < n; i++) {
        const GateCorners& gc = gcs[i];
        std::pair<bool, std::string> st;
        { ProfTimer _pt(PV_FIL_STATIC);
          st = passes_static(gc, labels[i], fx, cfg, img_bgr, dom, judge, up, ang_on_ ? &ang_cam_ : nullptr); }
        if (!st.first) {
            // SpeedConfig::far_bearing_only (gate_v2_core.hpp set_far_bearing_only): rename
            // the refusal, never reverse it. Two cases mean "only the RANGE is unusable":
            // a far_bearing_only emit (the corners were deliberately never extracted), and a
            // real fit whose only failure is being past range_max_m. Both are still
            // (false, ...) -- the filter's job is localization and neither can localize --
            // but tools/replay/v2_quicklook.py draws "bearing_only" as a grey bearing box
            // rather than a range rejection. With the flag off this branch never runs and
            // the pairs are the Python's byte for byte.
            if (far_bearing_) {
                const bool tagged = !gc.reasons.empty() && gc.reasons[0] == kFAR_BEARING;
                const bool only_far = st.second.compare(0, 6, "range=") == 0 &&
                                      gc.pose.has_value() && gc.pose->range_m > cfg.range_max_m;
                if (tagged || only_far) st.second = "bearing_only";
            }
            out.push_back(st);
            continue;
        }
        const std::array<double, 4> bb = corner_bbox(gc);
        const double cx = 0.5 * (bb[0] + bb[2]), cy = 0.5 * (bb[1] + bb[3]);
        const double size = std::max(bb[2] - bb[0], bb[3] - bb[1]);
        const double r = gc.pose->range_m;    // pose is present: passes_static demands it

        // py LocalizeFilter._match (:241) -- the nearest track whose centre is within
        // match_frac of the larger size and whose range agrees within range_ratio. Inlined
        // because the header declares no _match; ties keep the FIRST track, as `d < best_d`.
        int best = -1;
        double best_d = 0.0;
        for (size_t ti = 0; ti < tracks_.size(); ti++) {
            const Track& t = tracks_[ti];
            const double d = std::hypot(cx - t.cx, cy - t.cy);
            const double rr = r / std::max(t.range_m, 1e-6);
            if (d <= cfg.match_frac * std::max(size, t.size) &&
                (1.0 / cfg.range_ratio) <= rr && rr <= cfg.range_ratio) {
                if (best < 0 || d < best_d) {
                    best = static_cast<int>(ti);
                    best_d = d;
                }
            }
        }
        if (best < 0) {                       // py: t = _Track(cx, cy, size, r); tracks.append
            Track nt;
            nt.cx = cx;
            nt.cy = cy;
            nt.size = size;
            nt.range_m = r;
            tracks_.push_back(nt);
            best = static_cast<int>(tracks_.size()) - 1;
        }
        Track& t = tracks_[static_cast<size_t>(best)];
        if (t.hits.empty() || t.hits.back() != k) t.hits.push_back(k);
        t.cx = cx;
        t.cy = cy;
        t.size = size;
        t.range_m = r;
        int recent = 0;                       // py: [h for h in t.hits if k - h < cfg.window]
        for (size_t hi = 0; hi < t.hits.size(); hi++)
            if (k - t.hits[hi] < cfg.window) recent++;
        if (recent >= cfg.min_hits)
            out.push_back(std::make_pair(true, fmt("ok hits=%d", recent)));
        else
            out.push_back(std::make_pair(false, fmt("persistence hits=%d", recent)));
    }
    if (cfg.dedup) out = dedup(gcs, out);
    return out;
}

// py LocalizeFilter._dedup (:285): keep one passing detection per image-space gate, the one
// with the lower reprojection; the rest are marked "duplicate" (map_fusion.py does the same
// after association, here it is done before, in image space).
std::vector<std::pair<bool, std::string>> LocalizeFilter::dedup(
    const std::vector<GateCorners>& gcs, std::vector<std::pair<bool, std::string>> out) const {
    const size_t n = std::min(out.size(), gcs.size());   // out is built from zip(gcs, verdicts)
    std::vector<size_t> keep;
    keep.reserve(n);
    for (size_t i = 0; i < n; i++)
        if (out[i].first) keep.push_back(i);
    // py: keep.sort(key=lambda i: float(gcs[i].pose.reproj_max_px)). Python's sort is STABLE,
    // so equal reprojections keep their detection order -- std::sort is not, std::stable_sort
    // is. Every kept index passed passes_static, so its pose is present.
    std::stable_sort(keep.begin(), keep.end(), [&gcs](size_t a, size_t b) {
        const double ra = gcs[a].pose.has_value() ? gcs[a].pose->reproj_max_px
                                                  : std::numeric_limits<double>::infinity();
        const double rb = gcs[b].pose.has_value() ? gcs[b].pose->reproj_max_px
                                                  : std::numeric_limits<double>::infinity();
        return ra < rb;
    });

    std::vector<std::array<double, 3>> taken;   // (cx, cy, size) of the ones already kept
    taken.reserve(keep.size());
    for (size_t ki = 0; ki < keep.size(); ki++) {
        const size_t i = keep[ki];
        const std::array<double, 4> bb = corner_bbox(gcs[i]);
        const double cx = 0.5 * (bb[0] + bb[2]), cy = 0.5 * (bb[1] + bb[3]);
        const double sz = std::max(bb[2] - bb[0], bb[3] - bb[1]);
        bool dup = false;
        for (size_t ti = 0; ti < taken.size(); ti++) {
            if (std::hypot(cx - taken[ti][0], cy - taken[ti][1]) <=
                cfg_.match_frac * std::max(sz, taken[ti][2])) {
                dup = true;
                break;
            }
        }
        if (dup) {
            out[i] = std::make_pair(false, std::string("duplicate"));
        } else {
            std::array<double, 3> t;
            t[0] = cx;
            t[1] = cy;
            t[2] = sz;
            taken.push_back(t);
        }
    }
    return out;
}

}  // namespace gv2
