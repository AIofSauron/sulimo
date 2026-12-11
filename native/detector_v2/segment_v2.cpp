// Corner-centric gate segmentation: flight_client/gate_segment_v2.py, function for function.
//
// One BGR frame -> every labelable gate in it, LARGEST AREA FIRST. The Python is the
// reference: the same OpenCV calls with the same flags in the same order, the same iteration
// order, the same comparison directions, and the same float32/float64 split. numpy reduction
// orders come from ../detector/npcompat.hpp. Where a comment says "py:" it quotes the line
// being reproduced and "py :N" is a line number in gate_segment_v2.py.
//
// GateCandidate::trace is compared BYTE FOR BYTE against the Python's by the parity check, so
// every format string and every value fed to one is transcribed exactly.
//
// Conventions as native/detector/*: g++ only, C++17, OpenCV 4.5-4.8, no Python, single
// threaded, deterministic.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <opencv2/imgproc.hpp>

#include "../detector/npcompat.hpp"
#include "cuda/mask_cuda.hpp"
#include "gate_v2_core.hpp"
#include "runs_v2.hpp"
#include "threads_v2.hpp"

namespace gv2 {
// v3_gpu_comps (cuda/mask_cuda.hpp hyst_seg): the GPU's components of the last masks hysteresis_mask made on this thread, for
// segment_from_mask (defined at contours_from_comps below)
bool strong_traced(const cv::Mat& strong);
void gpu_comps_put(gpu::MaskComps& mask_comps, gpu::MaskComps& strong_comps);

namespace {

const int kIntMax = std::numeric_limits<int>::max();

// PV_SC_WALL: the steady clock across segment_from_mask (its loops run on the pool, so the
// caller's CPU time is not its cost). A no-op unless prof_on.
struct SegWallTimer {
    bool on;
    std::chrono::steady_clock::time_point t0;
    SegWallTimer() : on(prof_on) {
        if (on) t0 = std::chrono::steady_clock::now();
    }
    ~SegWallTimer() {
        if (on) prof[PV_SC_WALL] += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
};

// A ProfTimer that can be stopped before its scope ends (the sub-stages of segment_from_mask
// share their locals with what follows them). A no-op unless prof_on.
struct ProfLap {
    int stage;
    double t0 = 0.0;
    bool on;
    explicit ProfLap(int s) : stage(s), on(prof_on) {
        if (on) t0 = prof_clock();
    }
    void stop() {
        if (on) prof[stage] += prof_clock() - t0;
        on = false;
    }
    ~ProfLap() { stop(); }
};

// ---------------------------------------------------------------------------
// small utilities
// ---------------------------------------------------------------------------

// Python's "%" formatting for the trace/reason strings. Sized exactly, so nothing truncates.
#if defined(__GNUC__)
__attribute__((format(printf, 1, 2)))
#endif
std::string sfmt(const char* f, ...) {
    va_list ap, ap2;
    va_start(ap, f);
    va_copy(ap2, ap);
    const int n = std::vsnprintf(nullptr, 0, f, ap);
    va_end(ap);
    std::string s;
    if (n > 0) {
        s.resize(static_cast<size_t>(n));
        std::vsnprintf(&s[0], static_cast<size_t>(n) + 1, f, ap2);
    }
    va_end(ap2);
    return s;
}

// "%s" of a Python bool, and of a Python bool-or-None.
inline const char* bool_str(bool b) { return b ? "True" : "False"; }
inline const char* opt_bool_str(const std::optional<bool>& v) {
    return !v.has_value() ? "None" : (*v ? "True" : "False");
}

inline std::array<int, 4> bbox4(int a, int b, int c, int d) {
    std::array<int, 4> r = {{a, b, c, d}};
    return r;
}

// Python's round() / np.round(): half to even (the default FE rounding mode).
inline long py_round(double x) { return static_cast<long>(std::nearbyint(x)); }

// int(max(v, lo)) / int(min(v, hi)) with the clamp applied first, as the Python writes it.
// A value outside [lo, hi] can only make the caller's "< 2" size guard fire, which it does
// either way, so clamping here is both faithful and overflow-proof.
inline int clamp_i(double v, int lo, int hi) {
    if (!(v > static_cast<double>(lo))) return lo;     // also catches NaN
    if (v >= static_cast<double>(hi)) return hi;
    return static_cast<int>(v);
}

// py _fill(shape, poly, origin) :338 -- a zeroed canvas with `poly` filled, offset by origin.
// `poly` is n (x, y) float64 pairs; the points are ROUNDED half-to-even, as np.round does.
void fill_poly(int rows, int cols, const double* poly, int n, int ox, int oy, cv::Mat& out) {
    out.create(rows, cols, CV_8U);
    out.setTo(cv::Scalar(0));
    std::vector<std::vector<cv::Point> > vv(1);
    std::vector<cv::Point>& p = vv[0];
    p.resize(static_cast<size_t>(n));
    for (int i = 0; i < n; i++) {
        p[static_cast<size_t>(i)].x =
            static_cast<int>(py_round(poly[2 * i] - static_cast<double>(ox)));
        p[static_cast<size_t>(i)].y =
            static_cast<int>(py_round(poly[2 * i + 1] - static_cast<double>(oy)));
    }
    cv::fillPoly(out, vv, cv::Scalar(255));
}

// fill_poly's points: `poly` ROUNDED half-to-even, relative to (ox, oy).
inline void poly_pts(const double* poly, int n, int ox, int oy, cv::Point* p) {
    for (int i = 0; i < n; i++) {
        p[i].x = static_cast<int>(py_round(poly[2 * i] - static_cast<double>(ox)));
        p[i].y = static_cast<int>(py_round(poly[2 * i + 1] - static_cast<double>(oy)));
    }
}

// COUNTING RASTERS (2026-11-16). The ring / band / halo tests below ask two numbers of a
// polygon F drawn on a bbox canvas: countNonZero(F) and countNonZero(red & F). They used to
// allocate and zero one canvas per polygon and run bitwise_not / bitwise_and / countNonZero
// passes over the whole canvas; these give the same two integers from ONE per-thread canvas
// that is all zero between calls: F is drawn with the same cv::fillPoly on the same rounded
// points, and only its vertices' bounding box (+1 px; fillPoly writes nothing outside it) is
// read and zeroed again. `red` is the mask over the same canvas extent.
cv::Mat zero_canvas(int H, int W) {
    static thread_local cv::Mat buf;
    if (buf.rows < H || buf.cols < W)
        buf = cv::Mat::zeros(std::max(H, buf.rows), std::max(W, buf.cols), CV_8U);
    return buf(cv::Rect(0, 0, W, H));
}

// count, and zero again, the canvas over the points' bbox
void scan_reset(cv::Mat& canvas, const cv::Mat& red, const cv::Point* p, int n, int& n_in,
                int& n_hit) {
    int x0 = p[0].x, x1 = p[0].x, y0 = p[0].y, y1 = p[0].y;
    for (int i = 1; i < n; i++) {
        x0 = std::min(x0, p[i].x); x1 = std::max(x1, p[i].x);
        y0 = std::min(y0, p[i].y); y1 = std::max(y1, p[i].y);
    }
    x0 = std::max(x0 - 1, 0);
    y0 = std::max(y0 - 1, 0);
    x1 = std::min(x1 + 1, canvas.cols - 1);
    y1 = std::min(y1 + 1, canvas.rows - 1);
    int a = 0, b = 0;
    for (int y = y0; y <= y1; y++) {
        uint8_t* c = canvas.ptr<uint8_t>(y);
        const uint8_t* r = red.ptr<uint8_t>(y);
        for (int x = x0; x <= x1; x++) {
            if (!c[x]) continue;
            a++;
            b += r[x] != 0;
            c[x] = 0;
        }
    }
    n_in = a;
    n_hit = b;
}

// F = fill_poly(poly): countNonZero(F), countNonZero(red & F)
void poly_counts(cv::Mat& canvas, const cv::Mat& red, const double poly[8], int ox, int oy,
                 int& n_in, int& n_hit) {
    cv::Point p[4];
    poly_pts(poly, 4, ox, oy, p);
    const cv::Point* pp = p;
    const int np = 4;
    cv::fillPoly(canvas, &pp, &np, 1, cv::Scalar(255));
    scan_reset(canvas, red, p, 4, n_in, n_hit);
}

// F = fill_poly(hi) & ~fill_poly(lo): drawn as hi then lo in 0 on the same canvas, which leaves
// exactly the pixels of hi that lo does not cover (fillPoly's pixel set does not depend on what
// the canvas holds); lo's pixels outside hi were 0 and stay 0.
void band_counts(cv::Mat& canvas, const cv::Mat& red, const double hi[8], const double lo[8],
                 int ox, int oy, int& n_in, int& n_hit) {
    cv::Point ph[4], pl[4];
    poly_pts(hi, 4, ox, oy, ph);
    poly_pts(lo, 4, ox, oy, pl);
    const cv::Point* pp = ph;
    const int np = 4;
    cv::fillPoly(canvas, &pp, &np, 1, cv::Scalar(255));
    pp = pl;
    cv::fillPoly(canvas, &pp, &np, 1, cv::Scalar(0));
    scan_reset(canvas, red, ph, 4, n_in, n_hit);
}

// ---------------------------------------------------------------------------
// quad geometry (py :272-372)
// ---------------------------------------------------------------------------

// The sum/difference rule shared by gate_detector._order_quad_tl_tr_br_bl (:1483, which
// ORDERS four points) and _hull_extreme_quad (:272, which SELECTS four out of many): TL has
// the smallest x+y, TR the largest x-y, BR the largest x+y, BL the smallest x-y. numpy's
// argmin/argmax take the FIRST extreme. False when one vertex wins twice (both functions'
// own guard).
bool extreme_quad(const double* xy, int n, double out[8]) {
    if (n < 4) return false;
    int i_min_s = 0, i_max_s = 0, i_min_d = 0, i_max_d = 0;
    double min_s = xy[0] + xy[1], max_s = min_s;
    double min_d = xy[0] - xy[1], max_d = min_d;
    for (int i = 1; i < n; i++) {
        const double s = xy[2 * i] + xy[2 * i + 1];
        const double d = xy[2 * i] - xy[2 * i + 1];
        if (s < min_s) { min_s = s; i_min_s = i; }
        if (s > max_s) { max_s = s; i_max_s = i; }
        if (d < min_d) { min_d = d; i_min_d = i; }
        if (d > max_d) { max_d = d; i_max_d = i; }
    }
    const int idx[4] = {i_min_s, i_max_d, i_max_s, i_min_d};
    for (int i = 0; i < 4; i++)
        for (int j = i + 1; j < 4; j++)
            if (idx[i] == idx[j]) return false;
    for (int i = 0; i < 4; i++) {
        out[2 * i] = xy[2 * idx[i]];
        out[2 * i + 1] = xy[2 * idx[i] + 1];
    }
    return true;
}

// py gate_detector.quad_corners_from_contour (:1499). native/detector/observe.cpp is NOT in
// this module's build, so it is ported here; cross-checked line for line against that file's
// gn::Core::quad_corners_from_contour (observe.cpp:260), which is the same code.
bool quad_corners_from_contour(const std::vector<cv::Point>& contour, double min_area,
                               double q[8]) {
    const double area = cv::contourArea(contour);
    if (area < min_area) return false;
    const double peri = cv::arcLength(contour, true);
    if (peri <= 0) return false;
    std::vector<cv::Point> hull, approx;
    cv::convexHull(contour, hull);
    static const double fracs[6] = {0.02, 0.03, 0.05, 0.08, 0.12, 0.18};
    for (int f = 0; f < 6; f++) {
        cv::approxPolyDP(hull, approx, fracs[f] * peri, true);
        if (approx.size() == 4 && cv::isContourConvex(approx)) {
            double p[8];
            for (int i = 0; i < 4; i++) {
                p[2 * i] = static_cast<double>(approx[static_cast<size_t>(i)].x);
                p[2 * i + 1] = static_cast<double>(approx[static_cast<size_t>(i)].y);
            }
            if (extreme_quad(p, 4, q)) return true;
        }
    }
    return false;
}

// py _fit_quad(contour) :285 -- quad_corners_from_contour(min_area=0.0), and the convex
// hull's four extreme points when that declines.
bool fit_quad(const std::vector<cv::Point>& contour, double q[8]) {
    if (quad_corners_from_contour(contour, 0.0, q)) return true;
    std::vector<cv::Point> hull;
    cv::convexHull(contour, hull);
    std::vector<double> xy(hull.size() * 2);
    for (size_t i = 0; i < hull.size(); i++) {
        xy[2 * i] = static_cast<double>(hull[i].x);
        xy[2 * i + 1] = static_cast<double>(hull[i].y);
    }
    return extreme_quad(xy.data(), static_cast<int>(hull.size()), q);
}

// py: np.array([[x, y], [x+w-1, y], [x+w-1, y+h-1], [x, y+h-1]], float64) -- the fallback
// quad of a hole's bounding rectangle (:299, :472, :812).
void rect_quad(const cv::Rect& r, double q[8]) {
    const double x0 = static_cast<double>(r.x), y0 = static_cast<double>(r.y);
    const double x1 = static_cast<double>(r.x + r.width - 1);
    const double y1 = static_cast<double>(r.y + r.height - 1);
    q[0] = x0; q[1] = y0;
    q[2] = x1; q[3] = y0;
    q[4] = x1; q[5] = y1;
    q[6] = x0; q[7] = y1;
}

// py: q.mean(axis=0) of a (4, 2) float64 array -- numpy reduces axis 0 row by row, so the
// accumulation starts at row 0 and runs in order (npcompat.hpp).
void quad_centroid(const double q[8], double c[2]) {
    c[0] = q[0];
    c[1] = q[1];
    for (int i = 1; i < 4; i++) {
        c[0] += q[2 * i];
        c[1] += q[2 * i + 1];
    }
    c[0] /= 4.0;
    c[1] /= 4.0;
}

// out = c + (q - c) * s
void quad_scale(const double q[8], const double c[2], double s, double out[8]) {
    for (int i = 0; i < 4; i++) {
        out[2 * i] = c[0] + (q[2 * i] - c[0]) * s;
        out[2 * i + 1] = c[1] + (q[2 * i + 1] - c[1]) * s;
    }
}

// out = c + (q - c) / k -- a DIVISION, not a multiply by 1/k (py :306, :477, :817).
void quad_div(const double q[8], const double c[2], double k, double out[8]) {
    for (int i = 0; i < 4; i++) {
        out[2 * i] = c[0] + (q[2 * i] - c[0]) / k;
        out[2 * i + 1] = c[1] + (q[2 * i + 1] - c[1]) / k;
    }
}

void quad_sides(const double q[8], double s[4]) {
    for (int i = 0; i < 4; i++) {
        const int j = (i + 1) % 4;                      // py np.roll(p, -1, axis=0) - p
        s[i] = std::hypot(q[2 * j] - q[2 * i], q[2 * j + 1] - q[2 * i + 1]);
    }
}

// py _side_ratio(quad) :307 -- min/max of the four side lengths.
double side_ratio(const double q[8]) {
    double s[4];
    quad_sides(q, s);
    double lo = s[0], hi = s[0];
    for (int i = 1; i < 4; i++) {
        if (s[i] < lo) lo = s[i];
        if (s[i] > hi) hi = s[i];
    }
    return hi > 0 ? lo / hi : 0.0;
}

// py _mean_side(quad) :315
double mean_side(const double q[8]) {
    double s[4];
    quad_sides(q, s);
    return npc::np_mean(s, 4);
}

// py _centre_off_frac(hole_rect, ring_rect) :320
void centre_off_frac(const cv::Rect& hole, const cv::Rect& ring, double& dx, double& dy) {
    dx = std::fabs((static_cast<double>(hole.x) + static_cast<double>(hole.width) / 2.0) -
                   (static_cast<double>(ring.x) + static_cast<double>(ring.width) / 2.0)) /
         std::max(static_cast<double>(ring.width), 1.0);
    dy = std::fabs((static_cast<double>(hole.y) + static_cast<double>(hole.height) / 2.0) -
                   (static_cast<double>(ring.y) + static_cast<double>(ring.height) / 2.0)) /
         std::max(static_cast<double>(ring.height), 1.0);
}

// py _rect_strictly_inside(inner, outer, margin=1) :494; both rects are xywh.
bool rect_strictly_inside(const cv::Rect& inner, const cv::Rect& outer, int margin) {
    return (inner.x - outer.x >= margin && inner.y - outer.y >= margin &&
            (outer.x + outer.width) - (inner.x + inner.width) >= margin &&
            (outer.y + outer.height) - (inner.y + inner.height) >= margin);
}

// cv::contourArea(contours[j]) is a pure function of contour j's points, read for the same
// hole contours once while building `hole_rects` (segment_gates) and again here for every
// hole of its parent component: memoized per contour index so each hole's area is the exact
// same double, computed once. `area_cache[j] < 0` means "not yet computed" (contourArea is
// never negative, so 0 is a valid cached value and -1 is never mistaken for one).
inline double contour_area_cached(std::vector<double>& area_cache,
                                  const std::vector<std::vector<cv::Point> >& contours, int j) {
    double& a = area_cache[static_cast<size_t>(j)];
    // an EMPTY contour: a hole of a component v3_gpu_comps did not trace (contours_from_comps), too small to matter
    if (a < 0.0) a = contours[static_cast<size_t>(j)].empty() ? 0.0 : cv::contourArea(contours[static_cast<size_t>(j)]);
    return a;
}

// py _holes_of(contours, hierarchy, i) :330 -- (area, index) of every child of external
// contour i, largest first. Python's list.sort is stable, so ties keep the chain order.
std::vector<std::pair<double, int> > holes_of(
    const std::vector<std::vector<cv::Point> >& contours, const std::vector<cv::Vec4i>& hier,
    int i, std::vector<double>& area_cache) {
    std::vector<std::pair<double, int> > out;
    for (int j = hier[static_cast<size_t>(i)][2]; j != -1; j = hier[static_cast<size_t>(j)][0])
        out.push_back(std::make_pair(contour_area_cached(area_cache, contours, j), j));
    std::stable_sort(out.begin(), out.end(),
                     [](const std::pair<double, int>& a, const std::pair<double, int>& b) {
                         return a.first > b.first;
                     });
    return out;
}

// py _free_flags(pts, img_w, img_h, margin) :350 -- points far enough from EVERY frame edge
// to be real border. (The Python compares a float32 array against a Python float;
// border_margin_px is an int, so both sides are exact in either width and evaluating this in
// double changes no answer.)
inline bool free_flag(const cv::Point2f& p, int img_w, int img_h, double margin) {
    return (static_cast<double>(p.x) > margin && static_cast<double>(p.y) > margin &&
            static_cast<double>(p.x) < static_cast<double>(img_w) - 1.0 - margin &&
            static_cast<double>(p.y) < static_cast<double>(img_h) - 1.0 - margin);
}

// py _dist_to_quad_perimeter(pts, quad) :358 -- distance from each point to the closed
// polyline through `quad`, all in float64. The inner reductions are numpy's `.sum(axis=2)`
// over two elements, which is a plain left-to-right sum from 0.0.
void dist_to_quad_perimeter(const Pts2f& pts, const double quad[8], double* out) {
    for (size_t i = 0; i < pts.size(); i++) {
        const double px = static_cast<double>(pts[i].x), py = static_cast<double>(pts[i].y);
        double best = 0.0;
        for (int e = 0; e < 4; e++) {
            const int e2 = (e + 1) % 4;
            const double ax = quad[2 * e], ay = quad[2 * e + 1];
            const double abx = quad[2 * e2] - ax, aby = quad[2 * e2 + 1] - ay;
            double denom = 0.0;
            denom += abx * abx;
            denom += aby * aby;
            if (denom == 0.0) denom = 1.0;                  // py denom[denom == 0] = 1.0
            double num = 0.0;
            num += (px - ax) * abx;
            num += (py - ay) * aby;
            double t = num / denom;
            if (t < 0.0) t = 0.0;
            else if (t > 1.0) t = 1.0;                      // py np.clip(..., 0.0, 1.0)
            const double ex = px - (ax + t * abx), ey = py - (ay + t * aby);
            double sq = 0.0;
            sq += ex * ex;
            sq += ey * ey;
            const double d = std::sqrt(sq);
            if (e == 0 || d < best) best = d;               // py .min(axis=1)
        }
        out[i] = best;
    }
}

// ---------------------------------------------------------------------------
// openings (py _hole_is_opening :377 / _nested_gap_red :441 / _classify_holes :502)
// ---------------------------------------------------------------------------

// One entry of the Python's `openings` list of dicts.
struct Opening {
    int j = -1;                            // contour index; -1 for a frame-cut opening
    double area = 0.0;
    std::vector<cv::Point> contour;        // image coordinates
    cv::Rect rect;
    bool centred = false;
    std::string why;
    bool cut = false;
    bool nested = false;
};

// py _hole_is_opening's (fill, halo, ok)
struct HoleTest {
    double fill = 0.0;
    double halo = 1.0;
    bool ok = false;
};

// py _hole_is_opening(hole_contour, mask, cfg) :377 -- is this hole a gate's OPENING, or
// printing on a panel? The hole's quad is scaled by 1/k about its centroid to predict the
// outer border; the annulus fill and the four halo bands are read off the mask.
HoleTest hole_is_opening(const std::vector<cv::Point>& hc, const cv::Mat& mask,
                         const SegmentConfig& cfg) {
    HoleTest r;
    double q[8];
    if (!fit_quad(hc, q)) rect_quad(cv::boundingRect(hc), q);
    if (side_ratio(q) < cfg.min_aspect) return r;          // py: return 0.0, 1.0, False
    double c[2];
    quad_centroid(q, c);
    double outer[8];
    quad_div(q, c, cfg.concentric_k, outer);
    const double s0 = 1.0 + cfg.opening_halo_start;
    double halo_in[8], halo_out[8];
    quad_scale(outer, c, s0, halo_in);
    quad_scale(outer, c, s0 + cfg.opening_halo_width, halo_out);
    const int h_img = mask.rows, w_img = mask.cols;
    double mnx = halo_out[0], mxx = halo_out[0], mny = halo_out[1], mxy = halo_out[1];
    for (int i = 1; i < 4; i++) {
        mnx = std::min(mnx, halo_out[2 * i]);
        mxx = std::max(mxx, halo_out[2 * i]);
        mny = std::min(mny, halo_out[2 * i + 1]);
        mxy = std::max(mxy, halo_out[2 * i + 1]);
    }
    const int x0 = clamp_i(std::floor(mnx), 0, w_img);
    const int y0 = clamp_i(std::floor(mny), 0, h_img);
    const int x1 = clamp_i(std::ceil(mxx) + 1.0, 0, w_img);
    const int y1 = clamp_i(std::ceil(mxy) + 1.0, 0, h_img);
    if (x1 - x0 < 2 || y1 - y0 < 2) return r;
    const int H = y1 - y0, W = x1 - x0;
    // py annulus = fill(outer) & ~fill(q); red = mask[y0:y1, x0:x1] > 0 (COUNTING RASTERS)
    const cv::Mat red = mask(cv::Rect(x0, y0, W, H));
    cv::Mat canvas = zero_canvas(H, W);
    int n_a = 0, n_ah = 0;
    band_counts(canvas, red, outer, q, x0, y0, n_a, n_ah);
    if (n_a < 16) return r;
    r.fill = static_cast<double>(n_ah) / static_cast<double>(n_a);
    double sides[4];
    int n_sides = 0;
    for (int e = 0; e < 4; e++) {
        const int e2 = (e + 1) % 4;
        // py band = [halo_in[e], halo_in[e+1], halo_out[e+1], halo_out[e]]
        const double band[8] = {halo_in[2 * e],   halo_in[2 * e + 1],
                                halo_in[2 * e2],  halo_in[2 * e2 + 1],
                                halo_out[2 * e2], halo_out[2 * e2 + 1],
                                halo_out[2 * e],  halo_out[2 * e + 1]};
        int nb = 0, nbh = 0;
        poly_counts(canvas, red, band, x0, y0, nb, nbh);
        if (nb < 16) continue;
        sides[n_sides++] = static_cast<double>(nbh) / static_cast<double>(nb);
    }
    if (n_sides == 0) return r;                            // py: return fill, 1.0, False
    int n_free = 0;
    for (int i = 0; i < n_sides; i++)
        if (sides[i] <= cfg.opening_halo_max_red) n_free++;
    const int need = std::max(1, static_cast<int>(std::ceil(0.5 * static_cast<double>(n_sides))));
    r.ok = (r.fill >= cfg.opening_annulus_min_fill) && (n_free >= need);
    r.halo = npc::np_mean(sides, n_sides);
    return r;
}

// py _nested_gap_red(hole_contour, mask, cfg) :441 -- the red fraction in the band just
// OUTSIDE this hole's predicted outer square (D-79: a nested ring shows background there).
double nested_gap_red(const std::vector<cv::Point>& hc, const cv::Mat& mask,
                      const SegmentConfig& cfg) {
    double q[8];
    if (!fit_quad(hc, q)) rect_quad(cv::boundingRect(hc), q);
    double c[2];
    quad_centroid(q, c);
    double outer[8], lo[8], hi[8];
    quad_div(q, c, cfg.concentric_k, outer);
    quad_scale(outer, c, cfg.nested_gap_start, lo);
    quad_scale(outer, c, cfg.nested_gap_end, hi);
    const int h_img = mask.rows, w_img = mask.cols;
    double mnx = hi[0], mxx = hi[0], mny = hi[1], mxy = hi[1];
    for (int i = 1; i < 4; i++) {
        mnx = std::min(mnx, hi[2 * i]);
        mxx = std::max(mxx, hi[2 * i]);
        mny = std::min(mny, hi[2 * i + 1]);
        mxy = std::max(mxy, hi[2 * i + 1]);
    }
    const int x0 = clamp_i(std::floor(mnx), 0, w_img);
    const int y0 = clamp_i(std::floor(mny), 0, h_img);
    const int x1 = clamp_i(std::ceil(mxx) + 1.0, 0, w_img);
    const int y1 = clamp_i(std::ceil(mxy) + 1.0, 0, h_img);
    if (x1 - x0 < 2 || y1 - y0 < 2) return 1.0;
    const int H = y1 - y0, W = x1 - x0;
    // py band = fill(hi) & ~fill(lo) (COUNTING RASTERS)
    cv::Mat canvas = zero_canvas(H, W);
    int n = 0, n_hit = 0;
    band_counts(canvas, mask(cv::Rect(x0, y0, W, H)), hi, lo, x0, y0, n, n_hit);
    if (n < 32) return 1.0;
    return static_cast<double>(n_hit) / static_cast<double>(n);
}

// ---------------------------------------------------------------------------
// the upgrade of tools/replay/reports/xsession_2026-09-19 (proposal 4).
// C++ ONLY: the Python v2 modules are a frozen reference and have none of this.
// ---------------------------------------------------------------------------

// The band [lo, hi] x `quad` about its own centroid, clipped to the image. Returns false
// when the band leaves too little of the frame to measure. `whole` is the red fraction over
// the band; `sides` the fraction over each of its four edge strips, in the quad's own order,
// with a NEGATIVE entry where that strip is too small to read. Same machinery as
// _nested_gap_red (fill_poly + countNonZero on a bbox ROI), one call instead of two.
bool annulus_red(const double quad[8], const cv::Mat& mask, double lo, double hi,
                 double* whole, double sides[4]) {
    double c[2];
    quad_centroid(quad, c);
    double a[8], b[8];
    quad_scale(quad, c, lo, a);
    quad_scale(quad, c, hi, b);
    const int h_img = mask.rows, w_img = mask.cols;
    double mnx = b[0], mxx = b[0], mny = b[1], mxy = b[1];
    for (int i = 1; i < 4; i++) {
        mnx = std::min(mnx, b[2 * i]);
        mxx = std::max(mxx, b[2 * i]);
        mny = std::min(mny, b[2 * i + 1]);
        mxy = std::max(mxy, b[2 * i + 1]);
    }
    const int x0 = clamp_i(std::floor(mnx), 0, w_img);
    const int y0 = clamp_i(std::floor(mny), 0, h_img);
    const int x1 = clamp_i(std::ceil(mxx) + 1.0, 0, w_img);
    const int y1 = clamp_i(std::ceil(mxy) + 1.0, 0, h_img);
    if (x1 - x0 < 2 || y1 - y0 < 2) return false;
    const int H = y1 - y0, W = x1 - x0;
    const cv::Mat red = mask(cv::Rect(x0, y0, W, H));
    // band = fill(b) & ~fill(a) (COUNTING RASTERS)
    cv::Mat canvas = zero_canvas(H, W);
    int n = 0, n_hit = 0;
    band_counts(canvas, red, b, a, x0, y0, n, n_hit);
    if (n < 32) return false;
    if (whole != nullptr) *whole = static_cast<double>(n_hit) / static_cast<double>(n);
    if (sides != nullptr) {
        for (int e = 0; e < 4; e++) {
            const int e2 = (e + 1) % 4;
            const double strip[8] = {a[2 * e],   a[2 * e + 1],  a[2 * e2], a[2 * e2 + 1],
                                     b[2 * e2],  b[2 * e2 + 1], b[2 * e],  b[2 * e + 1]};
            int ns = 0, nsh = 0;
            poly_counts(canvas, red, strip, x0, y0, ns, nsh);
            if (ns < 16) {
                sides[e] = -1.0;
                continue;
            }
            sides[e] = static_cast<double>(nsh) / static_cast<double>(ns);
        }
    }
    return true;
}

// PROPOSAL 4. Is this hole-less blob printing on a gate's panel rather than a gate? A gate
// standing in the world has background around it on at least one side; a printed dot has
// the panel, on all four, in both bands. `worst` is the smaller of the two bands' worst
// sides, for the trace. A side too small to read counts as NOT red, so the test fails
// closed -- the candidate survives.
bool panel_print_red(const std::vector<cv::Point>& contour, const cv::Mat& mask,
                     const SegmentConfig& cfg, double& worst) {
    worst = 0.0;
    double q[8];
    if (!fit_quad(contour, q)) rect_quad(cv::boundingRect(contour), q);
    // The outer band must lie WHOLLY inside the image, for the same reason a clipped
    // candidate is exempt: a side that runs off the frame is not evidence either way, and
    // the test would fail closed on it anyway. Checking it first is also what keeps the
    // cost negative -- without it a 500 px blob makes every fill_poly below a full-frame
    // one (measured: +19 % ms/frame over the whole 8-session set). It bounds the rule to
    // blobs under 1/panel_print_band2_end of the frame's short side, which is ~240 px at
    // 1080 and ~120 px at the board's 960 tap: the same rule either way, since everything
    // it reads is a multiple of the blob's own square.
    {
        double c[8];
        double cen[2];
        quad_centroid(q, cen);
        quad_scale(q, cen, cfg.panel_print_band2_end, c);
        for (int i = 0; i < 4; i++)
            if (c[2 * i] < 0.0 || c[2 * i + 1] < 0.0 ||
                c[2 * i] > static_cast<double>(mask.cols - 1) ||
                c[2 * i + 1] > static_cast<double>(mask.rows - 1))
                return false;
    }
    const double lo[2] = {cfg.panel_print_band1_start, cfg.panel_print_band2_start};
    const double hi[2] = {cfg.panel_print_band1_end, cfg.panel_print_band2_end};
    double w = 1.0;
    for (int b = 0; b < 2; b++) {
        double sides[4];
        if (!annulus_red(q, mask, lo[b], hi[b], nullptr, sides)) return false;
        for (int e = 0; e < 4; e++) {
            const double v = sides[e] < 0.0 ? 0.0 : sides[e];   // unreadable side: not red
            if (v < w) w = v;
        }
        if (w < cfg.panel_print_min_side_red) {
            worst = w;
            return false;
        }
    }
    worst = w;
    return true;
}

// --- round 2 helpers -------------------------------------------------------------------
// The opening a component of this size MUST have, if it is a gate: a square of side
// concentric_k x its outer side, concentric with its bbox (gate_v2_core.hpp).
inline double predicted_opening_side(const cv::Rect& rect, const SegmentConfig& cfg) {
    return cfg.concentric_k * static_cast<double>(std::max(rect.width, rect.height));
}
// |a/b - 1| <= band_tol, the repo's existing "agrees with the predicted size" test.
inline bool within_band(double a, double b, const SegmentConfig& cfg) {
    return b > 0.0 && std::abs(a / b - 1.0) <= cfg.band_tol;
}
inline double rect_aspect(const cv::Rect& r) {
    return static_cast<double>(std::max(r.width, r.height)) /
           static_cast<double>(std::max(1, std::min(r.width, r.height)));
}

inline bool square_ish(const cv::Rect& r, const SegmentConfig& cfg) {
    const double lo = std::max(1, std::min(r.width, r.height));
    const double hi = std::max(r.width, r.height);
    return (hi / lo - 1.0) <= cfg.band_tol;
}

// py _classify_holes(contours, holes, rect, mask, filled, cfg, clipped) :502 -- every hole of
// one component that is an OPENING (D-76), largest first. Primary rule BIG AND CENTRED; a
// hole that is not centred goes to the halo test, and then to the nested test (D-79).
// (2026-11-21) Each hole is decided from its own contour and the mask alone, so with a `pool` the holes are decided on it and
// kept in hole order: the same openings, the same order.
std::vector<Opening> classify_holes(const std::vector<std::vector<cv::Point> >& contours,
                                    const std::vector<std::pair<double, int> >& holes,
                                    const cv::Rect& rect, const cv::Mat& mask, double filled,
                                    const SegmentConfig& cfg, bool clipped, WorkPool* pool = nullptr) {
    double tol = cfg.opening_centre_tol;
    if (clipped) tol *= cfg.clipped_centre_tol_mult;
    const double prim_min = cfg.opening_min_frac * filled;
    const double sec_min = cfg.secondary_opening_min_frac * filled;
    std::vector<Opening> res(holes.size());
    std::vector<char> kept(holes.size(), 0);
    const auto one = [&](int ti) {
        const size_t t = static_cast<size_t>(ti);
        const double a = holes[t].first;
        const int j = holes[t].second;
        if (a < std::min(prim_min, sec_min)) return;
        const std::vector<cv::Point>& hc = contours[static_cast<size_t>(j)];
        const cv::Rect hrect = cv::boundingRect(hc);
        double dx = 0.0, dy = 0.0;
        centre_off_frac(hrect, rect, dx, dy);
        const bool centred = (a >= prim_min) && (std::max(dx, dy) <= tol);
        std::string why = "centred";
        bool nested = false;
        if (!centred) {
            const HoleTest ht = hole_is_opening(hc, mask, cfg);
            if (ht.ok) {
                why = sfmt("halo fill=%.2f halo=%.2f", ht.fill, ht.halo);
            } else {
                // Not printing necessarily -- the halo test cannot see a gate standing BEHIND
                // this one. Ask instead for TWO witnesses: red around the hole, and background
                // outside that ring (py :578-595).
                const double gap = nested_gap_red(hc, mask, cfg);
                if (ht.fill < cfg.opening_annulus_min_fill || gap > cfg.nested_gap_max_red)
                    return;
                nested = true;
                why = sfmt("nested: ring fill %.2f, background gap %.2f (the halo test refused "
                           "it at %.2f -- the near gate's ring is in its halo)",
                           ht.fill, gap, ht.halo);
            }
        }
        Opening& o = res[t];
        o.j = j;
        o.area = a;
        o.contour = hc;
        o.rect = hrect;
        o.centred = centred;
        o.why = why;
        o.cut = false;
        o.nested = nested;
        kept[t] = 1;
    };
    if (pool != nullptr && pool->threads() > 1 && holes.size() > 1)
        pool->run(static_cast<int>(holes.size()), one);
    else
        for (size_t t = 0; t < holes.size(); t++) one(static_cast<int>(t));
    std::vector<Opening> out;
    out.reserve(holes.size());
    for (size_t t = 0; t < holes.size(); t++)
        if (kept[t]) out.push_back(std::move(res[t]));
    return out;
}

// py _cut_openings(contour, rect, filled, cfg, img_w, img_h) :608 -- the openings the FRAME
// cut out of a clipped ring that encloses no hole. The component is drawn on a canvas one
// pixel larger than its bbox and the pad row/column is painted on every side where the bbox
// reaches the image border, so a frame-cut opening becomes an enclosed hole.
std::vector<Opening> cut_openings(const std::vector<cv::Point>& contour, const cv::Rect& rect,
                                  double filled, const SegmentConfig& cfg, int img_w,
                                  int img_h) {
    const int x = rect.x, y = rect.y, w = rect.width, h = rect.height;
    const double m = static_cast<double>(cfg.border_margin_px);
    const int W = w + 2, H = h + 2;
    cv::Mat own = cv::Mat::zeros(H, W, CV_8U);
    std::vector<std::vector<cv::Point> > one(1, contour);
    cv::drawContours(own, one, -1, cv::Scalar(255), cv::FILLED, cv::LINE_8, cv::noArray(),
                     kIntMax, cv::Point(-(x - 1), -(y - 1)));
    bool padded = false;
    if (static_cast<double>(x) <= m) { own.col(0).setTo(cv::Scalar(255)); padded = true; }
    if (static_cast<double>(y) <= m) { own.row(0).setTo(cv::Scalar(255)); padded = true; }
    if (static_cast<double>(x + w) >= static_cast<double>(img_w) - 1.0 - m) {
        own.col(W - 1).setTo(cv::Scalar(255));
        padded = true;
    }
    if (static_cast<double>(y + h) >= static_cast<double>(img_h) - 1.0 - m) {
        own.row(H - 1).setTo(cv::Scalar(255));
        padded = true;
    }
    std::vector<Opening> out;
    if (!padded) return out;
    std::vector<std::vector<cv::Point> > cs;
    std::vector<cv::Vec4i> hier;
    cv::findContours(own, cs, hier, cv::RETR_CCOMP, cv::CHAIN_APPROX_NONE);
    if (cs.empty()) return out;                            // py: if hier is None: return []
    const double floor_a = cfg.opening_min_frac * filled;
    for (size_t i = 0; i < cs.size(); i++) {
        if (hier[i][3] == -1) continue;
        const double a = cv::contourArea(cs[i]);
        if (a < floor_a) continue;
        const cv::Rect hb = cv::boundingRect(cs[i]);
        if (!(hb.x <= 0 || hb.y <= 0 || hb.x + hb.width >= W || hb.y + hb.height >= H)) continue;
        std::vector<cv::Point> pts(cs[i].size());
        for (size_t t = 0; t < pts.size(); t++) {
            const int px = cs[i][t].x + (x - 1), py = cs[i][t].y + (y - 1);
            pts[t].x = std::min(std::max(px, 0), img_w - 1);
            pts[t].y = std::min(std::max(py, 0), img_h - 1);
        }
        Opening o;
        o.j = -1;
        o.area = a;
        o.rect = cv::boundingRect(pts);                    // of the CLAMPED points
        o.contour = pts;
        o.centred = false;
        o.why = "cut_by_frame";
        o.cut = true;
        o.nested = false;
        out.push_back(o);
    }
    std::stable_sort(out.begin(), out.end(),
                     [](const Opening& a, const Opening& b) { return a.area > b.area; });
    return out;
}

// py _predicted_outer(opening, cfg) :806 -- the outer square a gate with this opening would
// have (D-14 concentricity), and its mean side.
void predicted_outer(const Opening& o, const SegmentConfig& cfg, double outer[8],
                     double& mside) {
    double q[8];
    if (!fit_quad(o.contour, q) || side_ratio(q) < cfg.min_aspect) rect_quad(o.rect, q);
    double c[2];
    quad_centroid(q, c);
    quad_div(q, c, cfg.concentric_k, outer);
    mside = mean_side(outer);
}

// ---------------------------------------------------------------------------
// split (py _split_component :633 -- D-81a)
// ---------------------------------------------------------------------------

// std::hypot(float, float) as glibc computes it (2.35 and later, x86-64 and aarch64: the sum of the squares in double, its sqrt
// rounded once to float), so split_component can inline it (a call per pixel and opening was most of the stage: 2026-11-18, ~1.3 ms
// laptop on 0200's slowest tenth of frames). Checked once per process against std::hypot on the stage's own kind of operands
// (ratios of integers) and on random ones; any mismatch keeps std::hypot. The same floats either way.
bool hypotf_is_double_sqrt() {
    static const bool ok = [] {
        const auto same = [](float a, float b) {
            return std::hypot(a, b) == static_cast<float>(std::sqrt(static_cast<double>(a) * a + static_cast<double>(b) * b));
        };
        for (int n = 1; n <= 64; n++)
            for (int k = 0; k <= 4 * n; k++)
                for (int m = 0; m <= 8; m++)
                    if (!same(static_cast<float>(k) / static_cast<float>(n), static_cast<float>(m) / 3.0f)) return false;
        uint32_t st = 0x9e3779b9u;
        for (int i = 0; i < 200000; i++) {
            st = st * 1664525u + 1013904223u;
            const float a = static_cast<float>(st >> 8) * (1.0f / 65536.0f);   // [0, 256)
            st = st * 1664525u + 1013904223u;
            const float b = static_cast<float>(st >> 8) * (1.0f / 1048576.0f); // [0, 16)
            if (!same(a, b) || !same(b, a)) return false;
        }
        return true;
    }();
    return ok;
}

// Partition a merged component's ring pixels among its openings: each pixel goes to the
// opening it is nearest in units of THAT opening's own size. Everything here is float32, as
// the Python is (np.arange(..., np.float32) and np.hypot on float32 operands); the strict
// `<` gives the first opening a tie.
//
// (2026-11-21) The same labels, faster -- the chroma arm's merged blobs (one 600 x 400 bbox with ~20 openings on 0200 f729) made
// this one component's split 6-12 ms of the laptop's critical path, while the pool's other threads had nothing left to do:
//  - row by row, all openings at a time, the rows in bands on `pool` (each row reads only its own pixels, so any banding gives
//    the same labels);
//  - a pixel's best squared distance (double) kept, its best float being float(sqrt(s)): that is monotone in s, so an opening
//    whose s is not below the best cannot be strictly nearer and needs no sqrt. One with a smaller s is compared as before, by
//    the two floats, and takes the pixel only when its float is strictly smaller (the first opening keeps a tie, as before);
//    the first opening takes every pixel (its float is below the +inf the serial loop starts from) with no sqrt at all;
//  - a pixel outside `comp` gets -1 in the same pass (py label[~comp] = -1) instead of being overwritten afterwards.
cv::Mat split_component(const cv::Mat& comp, const cv::Rect& rect,
                        const std::vector<Opening>& openings, WorkPool* pool) {
    const int w = rect.width, h = rect.height;
    const int n_op = static_cast<int>(openings.size());
    // CV_16S (-1: not the component's), so a share is one SIMD compare away (n_op is a handful; > 32767 openings cannot occur)
    CV_Assert(n_op <= 32767);
    if (n_op == 0) return cv::Mat(h, w, CV_16S, cv::Scalar(-1));
    cv::Mat label(h, w, CV_16S);                           // every pixel written below
    std::vector<float> ddx(static_cast<size_t>(n_op) * static_cast<size_t>(w)), ddy(static_cast<size_t>(n_op) * static_cast<size_t>(h));
    for (int idx = 0; idx < n_op; idx++) {
        const int hx = openings[static_cast<size_t>(idx)].rect.x - rect.x, hy = openings[static_cast<size_t>(idx)].rect.y - rect.y;
        const int hw = openings[static_cast<size_t>(idx)].rect.width, hh = openings[static_cast<size_t>(idx)].rect.height;
        const float dw = static_cast<float>(std::max(static_cast<double>(hw), 1.0));
        const float dh = static_cast<float>(std::max(static_cast<double>(hh), 1.0));
        float* dx = ddx.data() + static_cast<size_t>(idx) * static_cast<size_t>(w);
        float* dy = ddy.data() + static_cast<size_t>(idx) * static_cast<size_t>(h);
        for (int c = 0; c < w; c++) {
            const float xs = static_cast<float>(c);
            float v = std::max(static_cast<float>(hx) - xs,
                               xs - static_cast<float>(hx + hw - 1));
            if (!(v > 0.0f)) v = 0.0f;                     // py np.maximum(..., 0)
            dx[c] = v / dw;
        }
        for (int r = 0; r < h; r++) {
            const float ys = static_cast<float>(r);
            float v = std::max(static_cast<float>(hy) - ys,
                               ys - static_cast<float>(hy + hh - 1));
            if (!(v > 0.0f)) v = 0.0f;
            dy[r] = v / dh;
        }
    }
    const bool fast = hypotf_is_double_sqrt();
    std::vector<double> ddx2(fast ? ddx.size() : 0);
    for (size_t k = 0; k < ddx2.size(); k++) ddx2[k] = static_cast<double>(ddx[k]) * ddx[k];
    const auto rows = [&](int r0, int r1) {
        std::vector<double> bs(static_cast<size_t>(w));
        std::vector<float> bp(fast ? 0 : static_cast<size_t>(w));
        for (int r = r0; r < r1; r++) {
            int16_t* lp = label.ptr<int16_t>(r);
            const uint8_t* cp = comp.ptr<uint8_t>(r);
            if (fast) {
                // the first opening takes every pixel (its float is below the +inf it is compared with); only its s is kept,
                // the holder's float being float(sqrt(bs)) whenever a later opening's s is below it
                const double dy0 = static_cast<double>(ddy[static_cast<size_t>(r)]);
                const double dy20 = dy0 * dy0;
                const double* x20 = ddx2.data();
                for (int c = 0; c < w; c++) {
                    bs[static_cast<size_t>(c)] = x20[c] + dy20;
                    lp[c] = cp[c] ? static_cast<int16_t>(0) : static_cast<int16_t>(-1);
                }
                for (int idx = 1; idx < n_op; idx++) {
                    const double dyf = static_cast<double>(ddy[static_cast<size_t>(idx) * static_cast<size_t>(h) + static_cast<size_t>(r)]);
                    const double dy2 = dyf * dyf;
                    const double* x2 = ddx2.data() + static_cast<size_t>(idx) * static_cast<size_t>(w);
                    for (int c = 0; c < w; c++) {
                        const double sq = x2[c] + dy2;
                        if (!cp[c] || !(sq < bs[static_cast<size_t>(c)])) continue;   // not nearer, whatever its float
                        // std::hypot(ddx[c], dy) and the holder's, the same floats
                        if (static_cast<float>(std::sqrt(sq)) < static_cast<float>(std::sqrt(bs[static_cast<size_t>(c)]))) {
                            bs[static_cast<size_t>(c)] = sq;
                            lp[c] = static_cast<int16_t>(idx);
                        }
                    }
                }
                continue;
            }
            std::fill(bp.begin(), bp.end(), std::numeric_limits<float>::infinity());
            for (int c = 0; c < w; c++) lp[c] = -1;
            for (int idx = 0; idx < n_op; idx++) {
                const float dyf = ddy[static_cast<size_t>(idx) * static_cast<size_t>(h) + static_cast<size_t>(r)];
                const float* dx = ddx.data() + static_cast<size_t>(idx) * static_cast<size_t>(w);
                for (int c = 0; c < w; c++) {
                    if (!cp[c]) continue;
                    const float d = std::hypot(dx[c], dyf);
                    if (d < bp[static_cast<size_t>(c)]) {
                        bp[static_cast<size_t>(c)] = d;
                        lp[c] = static_cast<int16_t>(idx);
                    }
                }
            }
        }
    };
    // bands of >= ~64k pixel-openings each, at most 4 per thread
    const long work = static_cast<long>(w) * h * std::max(n_op, 1);
    const int nt = pool != nullptr ? pool->threads() : 1;
    int nb = static_cast<int>(std::min<long>(static_cast<long>(4) * nt, work / 65536));
    nb = std::max(1, std::min(nb, h));
    if (nb == 1 || nt <= 1) {
        rows(0, h);
    } else {
        pool->run(nb, [&](int b) { rows(static_cast<int>(static_cast<long>(h) * b / nb), static_cast<int>(static_cast<long>(h) * (b + 1) / nb)); });
    }
    return label;
}

// ---------------------------------------------------------------------------
// candidate construction (py :700-848)
// ---------------------------------------------------------------------------

// py _solidity(contour) :690 -- area / convex-hull area.
double solidity(const std::vector<cv::Point>& contour) {
    const double a = cv::contourArea(contour);
    std::vector<cv::Point> hull;
    cv::convexHull(contour, hull);
    const double hA = cv::contourArea(hull);
    return hA > 0 ? a / hA : 1.0;
}

// py _is_signage(contour, w, h, cfg) :706 -- signage is LONG **and** CONVEX.
bool is_signage(const std::vector<cv::Point>& contour, int w, int h, const SegmentConfig& cfg,
                double& aspect, double& sol) {
    aspect = static_cast<double>(std::max(w, h)) /
             static_cast<double>(std::max(std::min(w, h), 1));
    sol = solidity(contour);
    return aspect > cfg.signage_aspect_no_hole && sol >= cfg.signage_min_solidity;
}

// py _remainder_parts(seam, cfg) :718 -- the connected pieces of what a band-limit cut away,
// big enough to be gates, largest first.
struct Remainder {
    cv::Mat mask;        // bbox-local 0/255
    cv::Rect rect;       // bbox-local (x, y, w, h)
    std::string note;
};

std::vector<Remainder> remainder_parts(const cv::Mat& seam, const SegmentConfig& cfg) {
    std::vector<Remainder> res;
    if (seam.empty() || cv::countNonZero(seam) == 0) return res;
    cv::Mat lab, st, cen;
    const int n = cv::connectedComponentsWithStats(seam, lab, st, cen, 8, CV_32S);
    struct Row {
        int area;
        int k;
        cv::Rect r;
    };
    std::vector<Row> rows;
    for (int k = 1; k < n; k++) {
        const int area = st.at<int>(k, cv::CC_STAT_AREA);
        if (static_cast<double>(area) < cfg.min_area_px) continue;
        Row row;
        row.area = area;
        row.k = k;
        row.r = cv::Rect(st.at<int>(k, cv::CC_STAT_LEFT), st.at<int>(k, cv::CC_STAT_TOP),
                         st.at<int>(k, cv::CC_STAT_WIDTH), st.at<int>(k, cv::CC_STAT_HEIGHT));
        rows.push_back(row);
    }
    std::stable_sort(rows.begin(), rows.end(),
                     [](const Row& a, const Row& b) { return a.area > b.area; });
    res.reserve(rows.size());
    for (size_t j = 0; j < rows.size(); j++) {
        Remainder rm;
        // py (lab == k): zero outside the piece's own box (its stats box: label k has no pixel outside it)
        rm.mask = cv::Mat::zeros(seam.rows, seam.cols, CV_8U);
        const cv::Rect& rb = rows[j].r;
        for (int r = rb.y; r < rb.y + rb.height; r++) {
            const int* lp = lab.ptr<int>(r);
            uint8_t* mp = rm.mask.ptr<uint8_t>(r);
            for (int c = rb.x; c < rb.x + rb.width; c++) mp[c] = (lp[c] == rows[j].k) ? 255 : 0;
        }
        rm.rect = rows[j].r;
        rm.note = sfmt("band-limit remainder %d/%d of component: %d px the predicted square "
                       "did not explain, kept as its own candidate",
                       static_cast<int>(j) + 1, static_cast<int>(rows.size()), rows[j].area);
        res.push_back(rm);
    }
    return res;
}

// ---- the candidates' full-frame masks, recycled (2026-11-17) ----
// GateCandidate::mask is a full-frame canvas of zeros with the candidate's pixels inside its bbox (make_candidate below), and
// its readers (corners_extract, xray_v3, helpers_v2, the Python binding's copy) read it anywhere in the frame, so it stays
// that. What a frame paid for it was a fresh allocation and a full-frame memset per candidate (PV_SC_MKMASK: 20-47 of them on a
// frame the chroma arm segments, ~0.6-1.1 ms of the main thread on the laptop). CanvasAllocator keeps the canvases instead: a
// released canvas has only the rectangle make_candidate painted zeroed again (canvas_mark records it in a header before the
// pixels) and goes on a free list, from which the next candidate's canvas comes ALREADY ZERO. The bytes every reader sees are
// the same; only the memset of the untouched frame goes. The contract: nothing writes a candidate's mask but make_candidate
// (every reader takes it const; a write elsewhere would have to be marked too). The list holds at most kCanvasKeep canvases.
namespace {
constexpr size_t kCanvasHdr = 64;             // the header (the painted rectangle), keeping the pixels 64-byte aligned
constexpr size_t kCanvasKeep = 96;            // canvases kept for reuse (a frame's candidates alive at once, with margin)
struct CanvasHdr {
    int x0, y0, x1, y1;                       // the rectangle painted since the canvas was zero (x1 <= x0: none)
    size_t step;                              // its row step
};
class CanvasAllocator : public cv::MatAllocator {
public:
    cv::UMatData* allocate(int dims, const int* sizes, int type, void* data0, size_t* step, cv::AccessFlag,
                           cv::UMatUsageFlags) const override {
        size_t total = CV_ELEM_SIZE(type);           // OpenCV's StdMatAllocator::allocate
        for (int i = dims - 1; i >= 0; i--) {
            if (step) {
                if (data0 && step[i] != 0x7fffffff) {   // CV_AUTOSTEP (core_c.h)
                    CV_Assert(total <= step[i]);
                    total = step[i];
                } else {
                    step[i] = total;
                }
            }
            total *= static_cast<size_t>(sizes[i]);
        }
        cv::UMatData* u = new cv::UMatData(this);
        u->size = total;
        if (data0) {
            u->data = u->origdata = static_cast<uchar*>(data0);
            u->flags |= cv::UMatData::USER_ALLOCATED;
            return u;
        }
        uchar* base = take(total);
        if (!base) {
            base = static_cast<uchar*>(cv::fastMalloc(total + kCanvasHdr));
            std::memset(base + kCanvasHdr, 0, total);
        }
        CanvasHdr* h = reinterpret_cast<CanvasHdr*>(base);
        h->x0 = h->y0 = h->x1 = h->y1 = 0;
        h->step = dims >= 2 && step ? step[0] : total;
        u->origdata = base;
        u->data = base + kCanvasHdr;
        return u;
    }
    bool allocate(cv::UMatData* u, cv::AccessFlag, cv::UMatUsageFlags) const override { return u != nullptr; }
    void deallocate(cv::UMatData* u) const override {
        if (!u) return;
        CV_Assert(u->urefcount == 0 && u->refcount == 0);
        if (!(u->flags & cv::UMatData::USER_ALLOCATED)) {
            uchar* base = u->origdata;
            const CanvasHdr* h = reinterpret_cast<const CanvasHdr*>(base);
            for (int y = h->y0; y < h->y1 && h->x1 > h->x0; y++)   // back to all zero
                std::memset(base + kCanvasHdr + static_cast<size_t>(y) * h->step + h->x0, 0, static_cast<size_t>(h->x1 - h->x0));
            give(base, u->size);
        }
        delete u;
    }
    // canvas_mark: the rectangle `r` of `m` (a canvas of this allocator) is about to be painted
    static bool mark(const cv::Mat& m, const cv::Rect& r) {
        if (!m.u || m.u->currAllocator != &instance() || (m.u->flags & cv::UMatData::USER_ALLOCATED)) return false;
        CanvasHdr* h = reinterpret_cast<CanvasHdr*>(m.u->origdata);
        const int x0 = static_cast<int>((m.data - m.u->data) % static_cast<std::ptrdiff_t>(h->step)) + r.x;
        const int y0 = static_cast<int>((m.data - m.u->data) / static_cast<std::ptrdiff_t>(h->step)) + r.y;
        const int x1 = x0 + r.width, y1 = y0 + r.height;
        if (h->x1 <= h->x0) {
            h->x0 = x0, h->y0 = y0, h->x1 = x1, h->y1 = y1;
        } else {
            h->x0 = std::min(h->x0, x0), h->y0 = std::min(h->y0, y0), h->x1 = std::max(h->x1, x1), h->y1 = std::max(h->y1, y1);
        }
        return true;
    }
    static CanvasAllocator& instance() {
        static CanvasAllocator* a = new CanvasAllocator();   // never destroyed: canvases may outlive static destruction order
        return *a;
    }

private:
    uchar* take(size_t total) const {
        std::lock_guard<std::mutex> lk(mtx_);
        for (size_t i = free_.size(); i-- > 0;)
            if (free_[i].second == total) {
                uchar* b = free_[i].first;
                free_[i] = free_.back();
                free_.pop_back();
                return b;
            }
        return nullptr;
    }
    void give(uchar* base, size_t total) const {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (free_.size() < kCanvasKeep) {
                free_.emplace_back(base, total);
                return;
            }
        }
        cv::fastFree(base);
    }
    mutable std::mutex mtx_;
    mutable std::vector<std::pair<uchar*, size_t> > free_;
};

// an all-zero rows x cols CV_8U canvas (CanvasAllocator)
cv::Mat canvas_zeros(int rows, int cols) {
    cv::Mat m;
    m.allocator = &CanvasAllocator::instance();
    m.create(rows, cols, CV_8U);
    return m;
}
}  // namespace

// py _make_candidate(part, rect, opening, cfg, img_w, img_h, split_from, seam, trace) :745.
// `part` is the bbox-local 0/255 pixel set, `seam` an optional bbox-local set belonging to a
// SIBLING part -- boundary points touching those are the split seam and are withheld from
// `outer_pts` exactly as border points are (D-81a). False is the Python's None.
bool make_candidate(const cv::Mat& part, const cv::Rect& rect, const Opening* opening,
                    const SegmentConfig& cfg, int img_w, int img_h,
                    const std::optional<int>& split_from, const cv::Mat& seam,
                    std::vector<std::string> trace, GateCandidate& out) {
    ProfTimer _pm(PV_SC_MAKE);
    pc_add(PC_SC_MAKE, 1);
    const int x = rect.x, y = rect.y, w = rect.width, h = rect.height;
    // (2026-11-21) everything below reads `part` inside its own pixels' box `pb` (py: ys, xs = np.nonzero(part)), so it is read
    // there only: the count, the contour trace (findContours with pb's offset: the same points, in the same order, as on the
    // whole of `part` -- outside pb it is all zero) and the copy into the mask (whose canvas is zero outside it anyway). A
    // part much smaller than its parent's box (a share, a carved or band-limited piece) costs its own area, not the parent's.
    const cv::Rect pb = cv::boundingRect(part);
    if (pb.area() <= 0) return false;                      // py: an empty part
    const cv::Mat part_pb = part(pb);
    const int n = cv::countNonZero(part_pb);
    if (n <= 0) return false;
    std::vector<std::vector<cv::Point> > cs;
    { ProfTimer _pc(PV_SC_MKCONT);
      cv::findContours(part_pb, cs, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE, pb.tl()); }
    if (cs.empty()) return false;
    size_t bi = 0;                                         // py max(cs, key=cv2.contourArea)
    double ba = cv::contourArea(cs[0]);
    for (size_t t = 1; t < cs.size(); t++) {
        const double a = cv::contourArea(cs[t]);
        if (a > ba) {
            ba = a;
            bi = t;
        }
    }
    const std::vector<cv::Point>& c = cs[bi];
    const size_t npts = c.size();
    Pts2f outer_all(npts);
    for (size_t t = 0; t < npts; t++)                      // py c + np.array([[x, y]], f32)
        outer_all[t] = cv::Point2f(static_cast<float>(c[t].x) + static_cast<float>(x),
                                   static_cast<float>(c[t].y) + static_cast<float>(y));

    const double m = static_cast<double>(cfg.border_margin_px);
    std::vector<unsigned char> freef(npts);
    for (size_t t = 0; t < npts; t++)
        freef[t] = free_flag(outer_all[t], img_w, img_h, m) ? 1 : 0;
    if (!seam.empty()) {
        ProfTimer _ps(PV_SC_MKSEAM);
        // py near_other = cv2.dilate(seam, ones(3, 3)) read at the outer points: (2026-11-21) read as the 3 x 3 neighbourhood
        // of each point in `seam` itself (the dilate's border adds nothing outside the image), not the whole bbox dilated.
        // An all-zero seam drops no point, as before.
        const auto near_other = [&seam, w, h](int iy, int ix) {
            for (int yy = std::max(iy - 1, 0); yy <= std::min(iy + 1, h - 1); yy++) {
                const uint8_t* sp = seam.ptr<uint8_t>(yy);
                for (int xx = std::max(ix - 1, 0); xx <= std::min(ix + 1, w - 1); xx++)
                    if (sp[xx]) return true;
            }
            return false;
        };
        int n_on = 0;
        for (size_t t = 0; t < npts; t++) {
            int ix = static_cast<int>(outer_all[t].x) - x;     // py astype(int32) - x, clipped
            int iy = static_cast<int>(outer_all[t].y) - y;
            ix = std::min(std::max(ix, 0), w - 1);
            iy = std::min(std::max(iy, 0), h - 1);
            if (near_other(iy, ix)) {
                freef[t] = 0;
                n_on++;
            }
        }
        if (n_on > 0) {
            trace.push_back(sfmt("seam: %d/%d outer points dropped", n_on,
                                 static_cast<int>(npts)));
            out.carved = true;      // a PART of a component, not a component
        }
    }
    out.outer_pts.clear();
    out.outer_pts.reserve(npts);
    for (size_t t = 0; t < npts; t++)
        if (freef[t]) out.outer_pts.push_back(outer_all[t]);

    // py: ys, xs = np.nonzero(part); bbox = (xs.min()+x, ys.min()+y, xs.max()+x+1, ys.max()+y+1)
    out.bbox[0] = pb.x + x;
    out.bbox[1] = pb.y + y;
    out.bbox[2] = pb.x + pb.width + x;
    out.bbox[3] = pb.y + pb.height + y;

    // `touches` is about THIS gate's PIXELS, so it is read off the pixel bbox (py :786-789).
    out.touches.left = static_cast<double>(out.bbox[0]) <= m;
    out.touches.right =
        static_cast<double>(out.bbox[2] - 1) >= static_cast<double>(img_w) - 1.0 - m;
    out.touches.top = static_cast<double>(out.bbox[1]) <= m;
    out.touches.bottom =
        static_cast<double>(out.bbox[3] - 1) >= static_cast<double>(img_h) - 1.0 - m;
    out.clipped = out.touches.any();

    out.hole_pts.reset();
    out.hole_area_px = 0.0;
    out.est_outer_side_px =
        static_cast<double>(std::max(out.bbox[2] - out.bbox[0], out.bbox[3] - out.bbox[1]));
    if (opening != nullptr) {
        Pts2f hp(opening->contour.size());
        for (size_t t = 0; t < hp.size(); t++)
            hp[t] = cv::Point2f(static_cast<float>(opening->contour[t].x),
                                static_cast<float>(opening->contour[t].y));
        out.hole_pts = std::move(hp);
        out.hole_area_px = opening->area;
        out.est_outer_side_px =
            static_cast<double>(std::max(opening->rect.width, opening->rect.height)) /
            cfg.concentric_k;
    }

    {
        ProfTimer _pk(PV_SC_MKMASK);
        out.mask = canvas_zeros(img_h, img_w);          // all zero (CanvasAllocator), as cv::Mat::zeros
        const cv::Rect at(x + pb.x, y + pb.y, pb.width, pb.height);   // part's own pixels; the rest of rect stays zero
        CanvasAllocator::mark(out.mask, at);
        cv::Mat roi = out.mask(at);
        part_pb.copyTo(roi);
    }

    out.cid = -1;
    out.outer_all_pts = std::move(outer_all);
    out.area_px = static_cast<double>(n);
    out.opening_ok.reset();
    out.split_from = split_from;
    out.merged_junk = false;
    out.nested_in.reset();
    out.trace = std::move(trace);
    return true;
}

// py _resolve_opening_ok(cand, has_opening, cfg) :830 -- D-76 read as a THREE-valued answer.
std::optional<bool> resolve_opening_ok(const GateCandidate& cand, bool has_opening,
                                       const SegmentConfig& cfg) {
    if (has_opening) return std::optional<bool>(true);
    if (cand.clipped || cand.est_outer_side_px < cfg.opening_resolvable_side_px)
        return std::optional<bool>();
    return std::optional<bool>(false);
}

// ---------------------------------------------------------------------------
// hysteresis_mask's pixelwise head (py :188-200), fused
// ---------------------------------------------------------------------------

// py :188-200, the pixelwise head of hysteresis_mask, written out OpenCV call by OpenCV call:
//   b, g, r = split(img_bgr); dom8 = subtract(r, max(g, b))
//   weak = (dom8 > dom_margin-1) & (r > min_r-1)
//   chroma = addWeighted(dom8, 100.0, r, -num, 0.0, dtype=CV_16S) >= 0
//   weak3 = (weak & chroma) | strong
// This is the reference the fused pass below is checked against, and the fallback for the
// (never hit by any configured hyst_chroma_min) case hyst_fusable declines.
void hyst_weak3_ref(const cv::Mat& strong, const cv::Mat& img_bgr, int dom_margin, int min_r,
                    int num, cv::Mat& weak3) {
    cv::Mat ch[3];
    cv::split(img_bgr, ch);
    cv::Mat mx, dom8;
    cv::max(ch[1], ch[0], mx);
    cv::subtract(ch[2], mx, dom8);
    cv::Mat c1, c2, weak;
    cv::compare(dom8, static_cast<double>(dom_margin - 1), c1, cv::CMP_GT);
    cv::compare(ch[2], static_cast<double>(min_r - 1), c2, cv::CMP_GT);
    cv::bitwise_and(c1, c2, weak);
    cv::Mat chroma, c3;
    cv::addWeighted(dom8, 100.0, ch[2], -static_cast<double>(num), 0.0, chroma, CV_16S);
    cv::compare(chroma, 0.0, c3, cv::CMP_GE);
    cv::Mat weak2;
    cv::bitwise_and(weak, c3, weak2);
    cv::bitwise_or(weak2, strong, weak3);
}

// When the fused pass below is provably bit-identical to hyst_weak3_ref. `num` bounds the
// only step that is not exact by construction: cv::addWeighted with dtype=CV_16S on two
// CV_8U inputs runs in float32 (its work depth is max(CV_8U, CV_8U, CV_32F) = CV_32F), so
// 100*dom8 - num*r is exact only while every term stays inside float32's 24-bit mantissa.
// dom8 and r are at most 255, so |num| <= 65000 leaves 255*65000 = 16 575 000 < 2^24 with
// room to spare; the (exact) result lies in [-16 575 000, 25 500], which the CV_16S store
// saturates to [-32768, 32767] -- but the SIGN test `chroma >= 0` survives that saturation
// either way (a value that saturates negative was already negative; one that fits was
// untouched), so the integer test `100*dom8 - num*r >= 0` is exact for |num| <= 65000.
// The default hyst_chroma_min = 0.10 gives num = 10.
bool hyst_fusable(const cv::Mat& strong, const cv::Mat& img_bgr, int num) {
    return img_bgr.type() == CV_8UC3 && strong.type() == CV_8UC1 &&
           strong.size() == img_bgr.size() && num >= -65000 && num <= 65000;
}

// The fused pass: one byte pass over the BGR pixels and the strong mask, in place of 10
// full-frame OpenCV calls and 10 allocations (split x3, max, subtract, compare x2, and,
// addWeighted, compare, and, or). Every step reproduces its OpenCV original bit for bit:
//   dom8 = saturate_u8(r - max(g, b))  -- cv::subtract on CV_8U saturates at 0 (it cannot
//                                          overflow past 255 since r <= 255)
//   weak && chroma, per hyst_fusable's bound on num
//   weak3 = 255 if (weak && chroma) else strong  -- strong is 0/255 throughout this codebase
//           (never any other value), so `sp[x] != 0` stands in for cv::bitwise_or of two
//           255-valued masks (bitwise_or(0/255, 0/255) is 255 iff either operand is 255).
void hyst_weak3_fused(const cv::Mat& strong, const cv::Mat& img_bgr, int dom_margin, int min_r,
                      int num, cv::Mat& weak3, WorkPool* pool) {
    const int rows = img_bgr.rows, cols = img_bgr.cols;
    weak3.create(rows, cols, CV_8U);
    const int dom_thr = dom_margin - 1;      // dom8 >  dom_thr
    const int r_thr = min_r - 1;             // r    >  r_thr
    auto band = [&](int y0, int y1) {
        for (int y = y0; y < y1; y++) {
            const unsigned char* src = img_bgr.ptr<unsigned char>(y);
            const unsigned char* sp = strong.ptr<unsigned char>(y);
            unsigned char* dp = weak3.ptr<unsigned char>(y);
            for (int x = 0; x < cols; x++) {
                const int b = src[3 * x], g = src[3 * x + 1], r = src[3 * x + 2];
                const int mx = b > g ? b : g;
                const int dom8 = r > mx ? (r - mx) : 0;
                const bool w = (dom8 > dom_thr) && (r > r_thr) && (100 * dom8 - num * r >= 0);
                dp[x] = (w || sp[x] != 0) ? 255 : 0;
            }
        }
    };
    // Row bands on the pool (threads_v2.hpp): per-pixel, so identical to the serial pass.
    if (pool && pool->threads() > 1) pool->rows(rows, 64, band);
    else band(0, rows);
}

// DET_V3_SEG_CHROMA (SegmentConfig::chroma_shade): OR the shaded-ring chromaticity test into
// the weak mask (gate_v2_core.hpp has the law). Per pixel, on tone-linearised channels.
struct ChromaLaw {
    const float* lut;
    float rmin, tanh_, k2, a, b2, s3;
    explicit ChromaLaw(const SegmentConfig& cfg)
        : lut(tone_lut_v3()), rmin(static_cast<float>(cfg.chroma_r_min)),
          tanh_(static_cast<float>(std::tan(cfg.chroma_hue_deg * CV_PI / 180.0))),
          k2(static_cast<float>(cfg.chroma_noise_k * cfg.chroma_noise_k)),
          a(static_cast<float>(cfg.chroma_noise_a)), b2(static_cast<float>(2.0 * cfg.chroma_noise_b)),
          s3(std::sqrt(3.0f)) {}
    bool operator()(const uint8_t* p) const {
        const float B = lut[p[0]], G = lut[p[1]], R = lut[p[2]];
        const float M = G > B ? G : B;
        const float d = R - M;
        if (d <= 0.0f) return false;
        if (d * d < k2 * (a * R + a * M + b2)) return false;           // under the noise
        if (R < rmin * (R + G + B)) return false;                      // chromaticity r
        const float hx = 2.0f * R - G - B, hy = s3 * (G - B);          // hue: atan2(hy, hx)
        return hx > 0.0f && std::fabs(hy) <= tanh_ * hx;               // |hue| <= chroma_hue_deg
    }
};

void add_shaded_chroma(const cv::Mat& img_bgr, const SegmentConfig& cfg, cv::Mat& weak3) {
    const ChromaLaw law(cfg);
    for (int y = 0; y < img_bgr.rows; y++) {
        const uint8_t* p = img_bgr.ptr<uint8_t>(y);
        uint8_t* w = weak3.ptr<uint8_t>(y);
        for (int x = 0; x < img_bgr.cols; x++)
            if (!w[x] && law(p + 3 * x)) w[x] = 255;
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// hysteresis_mask (py :188)
// ---------------------------------------------------------------------------

// Grow the shipping mask into a weaker red test by connectivity (D-81c): every 8-connected
// component of the weak mask containing at least one strong pixel is kept whole, every
// component with none is dropped; a component owing more than 1 - hyst_low_fill of its pixels
// to the weak test gets a lowfill_close_px close of its own pixels.
cv::Mat Segmenter::hysteresis_mask(const cv::Mat& strong, const cv::Mat& img_bgr,
                                   const cv::Mat& chroma_new) const {
    ProfTimer _pt(PV_SEG_HYST);
    const ProfWall _pw(PV_W_HYST);
    const SegmentConfig& cfg = cfg_;
    // py: b, g, r = cv2.split(img_bgr); dom8 = cv2.subtract(r, cv2.max(g, b))
    //     weak = (dom8 > hyst_dom_margin - 1) & (r > hyst_min_r - 1)
    //     num = int(round(100.0 * hyst_chroma_min)); the chromaticity test dom >= c R taken as
    //     the integer 100 dom - num R >= 0 in int16 (cv2.addWeighted with dtype=CV_16S)
    //     weak3 = (weak & chroma) | strong
    // Fused into one byte pass (hyst_weak3_fused); hyst_weak3_ref is the OpenCV-call-by-call
    // form it is checked against and the exact fallback outside hyst_fusable's bound on num.
    const int num = static_cast<int>(py_round(100.0 * cfg.hyst_chroma_min));
    cv::Mat weak3, weakc;
    std::optional<ProfTimer> t_pix(std::in_place, PV_HYST_PIX);
    // The GPU (cuda/mask_cuda.hpp hyst_weakc: the fused head + the 5x5 close in one launch
    // sequence, integer-exact) when built, present and allowed and the fused law applies;
    // otherwise the CPU below. Same bytes either way.
    const bool fusable = hyst_fusable(strong, img_bgr, num);
    bool on_gpu = false;
    // the GPU wait's wall time, charged to PV_HYST_WAIT (profiling only)
    const auto gpu_wait = [] {
        double w = 0.0;
        if (prof_on.load(std::memory_order_relaxed)) gpu::kernel_time(nullptr, nullptr, &w);
        return w;
    };
    double wait0 = gpu_wait();
    const auto charge_wait = [&] {
        if (!prof_on.load(std::memory_order_relaxed)) return;
        const double w = gpu_wait();
        prof[PV_HYST_WAIT] += 1e-3 * (w - wait0);   // prof is in seconds
        wait0 = w;
    };
    if (fusable && v3_gpu_comps()) {
        // v3_gpu_comps(): the whole grow on the GPU in the weak mask's own launch (cuda/mask_cuda.hpp hyst_seg) -- the bytes of the
        // v3_fast() branch below -- with the components segment_from_mask traces this mask's and the strong mask's contours from.
        // The chroma arm's changed-only mask is filtered again by add_chroma_ before it is segmented: no components for it.
        gpu::HystSegParams hp;
        hp.dom_margin = cfg.hyst_dom_margin;
        hp.min_r = cfg.hyst_min_r;
        hp.num = num;
        hp.close_k = cfg.lowfill_close_px;
        hp.min_area_px = cfg.min_area_px;
        hp.low_fill = cfg.hyst_low_fill;
        cv::Mat cn;
        if (cfg.chroma_shade)
            cn = chroma_new.empty() ? v3_chroma_new(img_bgr, strong, cfg, pool_.get()) : chroma_new;
        const bool want_mask = chroma_new.empty() || !cfg.chroma_changed_only;
        const bool want_strong = cfg.strong_restore && !strong_traced(strong);
        cv::Mat out;
        bool empty = false;
        gpu::MaskComps mc, sc;
        const bool done = gpu::hyst_seg(strong, img_bgr, hp, cfg.chroma_shade ? &cn : nullptr, want_mask, want_strong, out, empty,
                                        &mc, &sc);
        charge_wait();
        if (done) {
            pc_add(PC_CCPASS, 1);
            pc_add(PC_MASKPX, static_cast<double>(strong.total()));
            if (empty) {
                mc.key = strong;                             // py: return strong (the same array); its components are none
                out = strong;
            }
            gpu_comps_put(mc, sc);
            return out;
        }
    }
    if (fusable && dense_gpu()) {
        if (!cfg.chroma_shade) {
            on_gpu = gpu::hyst_weakc(strong, img_bgr, cfg.hyst_dom_margin, cfg.hyst_min_r, num, weakc);
        } else {
            // DET_V3_SEG_CHROMA: weak3 | chroma_new, closed. With no chroma_new given, v3_chroma_new's own (the
            // CPU's add_shaded_chroma adds exactly its pixels to weak3: v3_chroma_new's comment)
            const cv::Mat cn = chroma_new.empty() ? v3_chroma_new(img_bgr, strong, cfg, pool_.get()) : chroma_new;
            on_gpu = gpu::hyst_weakc_or(strong, img_bgr, cfg.hyst_dom_margin, cfg.hyst_min_r, num, cn, weakc);
        }
        charge_wait();
    }
    if (!on_gpu) {
        if (fusable)
            hyst_weak3_fused(strong, img_bgr, cfg.hyst_dom_margin, cfg.hyst_min_r, num, weak3, pool_.get());
        else
            hyst_weak3_ref(strong, img_bgr, cfg.hyst_dom_margin, cfg.hyst_min_r, num, weak3);
        if (cfg.chroma_shade) {                                          // DET_V3_SEG_CHROMA
            if (!chroma_new.empty()) cv::bitwise_or(weak3, chroma_new, weak3);
            else add_shaded_chroma(img_bgr, cfg, weak3);
        }
        // py: cv2.morphologyEx(weak, MORPH_CLOSE, np.ones((5, 5), np.uint8)) -- this kernel is
        // the module's own, not gate_detector._K5 (they happen to be the same 5x5 of ones).
        cv::morphologyEx(weak3, weakc, cv::MORPH_CLOSE, cv::Mat::ones(5, 5, CV_8U));
    }
    t_pix.reset();
    ProfTimer t_cc(PV_HYST_CC);
    pc_add(PC_CCPASS, 1);
    pc_add(PC_MASKPX, static_cast<double>(strong.total()));
    if (v3_fast()) {
        // v3_fast(): the same keep / drop / low-fill close on weakc's 8-connected RUNS (runs_v2.hpp) instead of a full-frame label
        // image. Every answer below is a set question (which components hold a strong pixel, their areas and boxes), so the bytes
        // are the label path's own (test_v3_runs); only the cost differs.
        thread_local MaskRuns wr;
        mask_runs8(weakc, wr);
        if (wr.n == 0) return strong;                        // py: return strong (the same array)
        std::vector<long> ns(static_cast<size_t>(wr.n), 0);
        for (const MaskRuns::Run& r : wr.runs) ns[static_cast<size_t>(r.comp)] += count_nonzero_span(strong, r.y, r.x0, r.x1);
        cv::Mat out = weakc.clone();
        for (const MaskRuns::Run& r : wr.runs)
            if (ns[static_cast<size_t>(r.comp)] == 0) std::memset(out.ptr<uint8_t>(r.y) + r.x0, 0, static_cast<size_t>(r.x1 - r.x0 + 1));
        const int k = cfg.lowfill_close_px;
        if (k >= 3) {
            const int H = strong.rows, W = strong.cols;
            const cv::Mat ker = cv::Mat::ones(k, k, CV_8U);
            std::vector<int> todo;
            for (int c = 0; c < wr.n; c++) {
                const long area = wr.area[static_cast<size_t>(c)], n_s = ns[static_cast<size_t>(c)];
                if (n_s == 0 || static_cast<double>(area) < cfg.min_area_px ||
                    static_cast<double>(n_s) >= cfg.hyst_low_fill * static_cast<double>(area))
                    continue;
                todo.push_back(c);
            }
            if (!todo.empty()) {
                // each low-fill component's runs, grouped (raster order kept within a component)
                std::vector<std::vector<int> > mine(static_cast<size_t>(wr.n));
                std::vector<char> want(static_cast<size_t>(wr.n), 0);
                for (int c : todo) want[static_cast<size_t>(c)] = 1;
                for (size_t i = 0; i < wr.runs.size(); i++)
                    if (want[static_cast<size_t>(wr.runs[i].comp)]) mine[static_cast<size_t>(wr.runs[i].comp)].push_back(static_cast<int>(i));
                for (int c : todo) {
                    const int x = wr.left[static_cast<size_t>(c)], y = wr.top[static_cast<size_t>(c)];
                    const int w = wr.right[static_cast<size_t>(c)] - x + 1, h = wr.bottom[static_cast<size_t>(c)] - y + 1;
                    const int x0 = std::max(x - k, 0), y0 = std::max(y - k, 0);
                    const int x1 = std::min(x + w + k, W), y1 = std::min(y + h + k, H);
                    cv::Mat own = cv::Mat::zeros(y1 - y0, x1 - x0, CV_8U);   // py (lab[...] == i) * 255
                    for (int i : mine[static_cast<size_t>(c)]) {
                        const MaskRuns::Run& r = wr.runs[static_cast<size_t>(i)];
                        std::memset(own.ptr<uint8_t>(r.y - y0) + (r.x0 - x0), 255, static_cast<size_t>(r.x1 - r.x0 + 1));
                    }
                    cv::Mat closed;
                    cv::morphologyEx(own, closed, cv::MORPH_CLOSE, ker);
                    cv::Mat dst = out(cv::Rect(x0, y0, x1 - x0, y1 - y0));
                    cv::bitwise_or(dst, closed, dst);
                }
            }
        }
        return out;
    }

    cv::Mat lab, st, cen;
    const int n = cv::connectedComponentsWithStats(weakc, lab, st, cen, 8, CV_32S);
    if (n <= 1) return strong;                             // py: return strong (the same array)

    const int H = strong.rows, W = strong.cols;
    // py: keep[np.unique(lab[strong_on])] = True; keep[0] = False
    //     n_strong = np.bincount(lab[strong_on], minlength=n)
    // Folded into ONE pass over strong/lab/weakc: n_strong is tallied and `out` is seeded
    // with weakc's own bytes at the same time, replacing the separate `weakc.clone()` that
    // used to run after `keep`/`drop` were known. On the common (HOTPATH) path below this
    // copy is exactly what was needed; on the rare drop.size() > 64 path every byte of it is
    // overwritten by the keep[lab] pass, so the extra copy there costs time, never wrongness.
    std::vector<int> n_strong(static_cast<size_t>(n), 0);
    cv::Mat out(H, W, CV_8U);
    auto tally = [&](int r0, int r1, std::vector<int>& ns) {
        for (int r = r0; r < r1; r++) {
            const uint8_t* sp = strong.ptr<uint8_t>(r);
            const int* lp = lab.ptr<int>(r);
            const uint8_t* wp = weakc.ptr<uint8_t>(r);
            uint8_t* op = out.ptr<uint8_t>(r);
            for (int c = 0; c < W; c++) {
                if (sp[c]) ns[static_cast<size_t>(lp[c])]++;
                op[c] = wp[c];                             // py weakc.clone(), fused in here
            }
        }
    };
    if (pool_ && pool_->threads() > 1 && H >= 128) {
        // Row bands (threads_v2.hpp): one histogram per band, summed afterwards -- integer
        // counts, so the total is the serial one whatever the band order; `out` rows are
        // disjoint per band.
        const int nb = pool_->threads();
        std::vector<std::vector<int> > part(static_cast<size_t>(nb),
                                            std::vector<int>(static_cast<size_t>(n), 0));
        const int per = (H + nb - 1) / nb;
        pool_->run(nb, [&](int b) {
            const int r0 = b * per, r1 = std::min(H, r0 + per);
            if (r0 < r1) tally(r0, r1, part[static_cast<size_t>(b)]);
        });
        for (int b = 0; b < nb; b++)
            for (int i = 0; i < n; i++)
                n_strong[static_cast<size_t>(i)] += part[static_cast<size_t>(b)][static_cast<size_t>(i)];
    } else {
        tally(0, H, n_strong);
    }
    std::vector<unsigned char> keep(static_cast<size_t>(n), 0);
    for (int i = 1; i < n; i++)
        keep[static_cast<size_t>(i)] = n_strong[static_cast<size_t>(i)] > 0 ? 1 : 0;
    std::vector<int> drop;
    for (int i = 1; i < n; i++)
        if (!keep[static_cast<size_t>(i)]) drop.push_back(i);

    if (drop.size() <= 64) {
        // HOTPATH (py :237): weak-only components are few and small, so they are erased inside
        // their own bounding rectangles instead of remapping the whole label image. `out`
        // already holds weakc's bytes from the fused pass above.
        for (size_t t = 0; t < drop.size(); t++) {
            const int i = drop[t];
            const int x = st.at<int>(i, cv::CC_STAT_LEFT), y = st.at<int>(i, cv::CC_STAT_TOP);
            const int w = st.at<int>(i, cv::CC_STAT_WIDTH),
                      h = st.at<int>(i, cv::CC_STAT_HEIGHT);
            for (int r = y; r < y + h; r++) {
                const int* lp = lab.ptr<int>(r);
                uint8_t* op = out.ptr<uint8_t>(r);
                for (int c = x; c < x + w; c++)
                    if (lp[c] == i) op[c] = 0;
            }
        }
    } else {
        for (int r = 0; r < H; r++) {                       // py np.where(keep[lab], 255, 0)
            const int* lp = lab.ptr<int>(r);
            uint8_t* op = out.ptr<uint8_t>(r);
            for (int c = 0; c < W; c++)
                op[c] = keep[static_cast<size_t>(lp[c])] ? 255 : 0;
        }
    }

    const int k = cfg.lowfill_close_px;
    if (k >= 3) {
        const cv::Mat ker = cv::Mat::ones(k, k, CV_8U);
        for (int i = 1; i < n; i++) {
            if (!keep[static_cast<size_t>(i)]) continue;
            const int area = st.at<int>(i, cv::CC_STAT_AREA);
            if (static_cast<double>(area) < cfg.min_area_px ||
                static_cast<double>(n_strong[static_cast<size_t>(i)]) >=
                    cfg.hyst_low_fill * static_cast<double>(area))
                continue;
            const int x = st.at<int>(i, cv::CC_STAT_LEFT), y = st.at<int>(i, cv::CC_STAT_TOP);
            const int w = st.at<int>(i, cv::CC_STAT_WIDTH),
                      h = st.at<int>(i, cv::CC_STAT_HEIGHT);
            const int x0 = std::max(x - k, 0), y0 = std::max(y - k, 0);
            const int x1 = std::min(x + w + k, W), y1 = std::min(y + h + k, H);
            cv::Mat own(y1 - y0, x1 - x0, CV_8U);          // py (lab[...] == i) * 255
            for (int r = y0; r < y1; r++) {
                const int* lp = lab.ptr<int>(r);
                uint8_t* op = own.ptr<uint8_t>(r - y0);
                for (int c = x0; c < x1; c++) op[c - x0] = (lp[c] == i) ? 255 : 0;
            }
            cv::Mat closed;
            cv::morphologyEx(own, closed, cv::MORPH_CLOSE, ker);
            cv::Mat dst = out(cv::Rect(x0, y0, x1 - x0, y1 - y0));
            cv::bitwise_or(dst, closed, dst);
        }
    }
    return out;
}

bool Segmenter::chroma_changed_gpu(const cv::Mat& strong, const cv::Mat& img_bgr, const cv::Mat& mask0, cv::Mat& keep,
                                   bool& same) const {
    same = false;
    const SegmentConfig& cfg = cfg_;
    // hysteresis_mask's GPU-components branch with v3_chroma_new's pixels as its chroma (chroma_shade), then add_chroma_'s filter
    if (!cfg.chroma_shade || !cfg.chroma_changed_only || !v3_gpu_comps()) return false;
    const int num = static_cast<int>(py_round(100.0 * cfg.hyst_chroma_min));
    if (!hyst_fusable(strong, img_bgr, num) || mask0.type() != CV_8UC1 || mask0.size() != strong.size()) return false;
    ProfTimer _pt(PV_SEG_HYST);
    const ProfWall _pw(PV_W_HYST);
    double w0 = 0.0;
    if (prof_on.load(std::memory_order_relaxed)) gpu::kernel_time(nullptr, nullptr, &w0);
    gpu::HystSegParams hp;
    hp.dom_margin = cfg.hyst_dom_margin;
    hp.min_r = cfg.hyst_min_r;
    hp.num = num;
    hp.close_k = cfg.lowfill_close_px;
    hp.min_area_px = cfg.min_area_px;
    hp.low_fill = cfg.hyst_low_fill;
    gpu::ChromaParams cp;
    v3_chroma_params(cfg, cp);
    const bool want_strong = cfg.strong_restore && !strong_traced(strong);
    gpu::MaskComps mc, sc;
    const bool done = gpu::chroma_seg(strong, img_bgr, hp, cp, mask0, want_strong, keep, same, nullptr, &sc);
    if (prof_on.load(std::memory_order_relaxed)) {
        double w1 = 0.0;
        gpu::kernel_time(nullptr, nullptr, &w1);
        prof[PV_HYST_WAIT] += 1e-3 * (w1 - w0);   // prof is in seconds
    }
    if (!done) return false;
    pc_add(PC_CCPASS, 1);                          // hysteresis_mask's counts
    pc_add(PC_MASKPX, static_cast<double>(strong.total()));
    if (!same) gpu_comps_put(mc, sc);
    return true;
}

bool Segmenter::chroma_changed_gpu_launch(const cv::Mat& strong, const cv::Mat& img_bgr, const cv::Mat& mask0) const {
    const SegmentConfig& cfg = cfg_;
    if (!cfg.chroma_shade || !cfg.chroma_changed_only || !v3_gpu_comps()) return false;
    const int num = static_cast<int>(py_round(100.0 * cfg.hyst_chroma_min));
    if (!hyst_fusable(strong, img_bgr, num) || mask0.type() != CV_8UC1 || mask0.size() != strong.size()) return false;
    gpu::HystSegParams hp;
    hp.dom_margin = cfg.hyst_dom_margin;
    hp.min_r = cfg.hyst_min_r;
    hp.num = num;
    hp.close_k = cfg.lowfill_close_px;
    hp.min_area_px = cfg.min_area_px;
    hp.low_fill = cfg.hyst_low_fill;
    gpu::ChromaParams cp;
    v3_chroma_params(cfg, cp);
    // chroma_changed_gpu's want_strong. Before the flown segmentation the flown hysteresis' GPU records of the strong mask stand for
    // the trace the segmentation then makes into this frame's SegFrameScope (strong_traced either way); only when those records
    // overflowed does this ask for records the chroma segmentation will not need (the scope has the trace by then): the same bytes
    const bool want_strong = cfg.strong_restore && !strong_traced(strong);
    return gpu::chroma_seg_launch(strong, img_bgr, hp, cp, mask0, want_strong, false);
}

bool Segmenter::chroma_changed_gpu_collect(const cv::Mat& strong, cv::Mat& keep, bool& same) const {
    same = false;
    ProfTimer _pt(PV_SEG_HYST);
    const ProfWall _pw(PV_W_HYST);
    double w0 = 0.0;
    if (prof_on.load(std::memory_order_relaxed)) gpu::kernel_time(nullptr, nullptr, &w0);
    gpu::MaskComps mc, sc;
    const bool done = gpu::chroma_seg_collect(keep, same, nullptr, &sc);
    if (prof_on.load(std::memory_order_relaxed)) {
        double w1 = 0.0;
        gpu::kernel_time(nullptr, nullptr, &w1);
        prof[PV_HYST_WAIT] += 1e-3 * (w1 - w0);   // prof is in seconds
    }
    if (!done) return false;
    pc_add(PC_CCPASS, 1);                          // hysteresis_mask's counts
    pc_add(PC_MASKPX, static_cast<double>(strong.total()));
    if (!same) gpu_comps_put(mc, sc);
    return true;
}

// ---------------------------------------------------------------------------
// the STACKED DOUBLE GATE (SegmentConfig::stacked_pair_split), read off the OPENINGS
// ---------------------------------------------------------------------------
// The whole argument is in gate_v2_core.hpp at the flag. In one line: two gate frames
// standing one directly on the other put two SQUARE openings in the same columns, one outer
// side apart, with nothing but their shared bars between them -- so the openings the
// segmenter has already classified for this component say where the pair is and where it
// parts, and the cut goes through the middle of that red band, not the middle of the bbox.
//
// No aspect is tested and no pixel constant is introduced: (a) is an overlap, (b) is the
// repo's own `square_ish`, (c) is the repo's own `within_band`, (d) is the annulus fraction
// bound the verdict uses. A single gate seen edge-on has ONE opening and never reaches here.

// One pairing, and the cut it implies. `a` is the TOP opening, `b` the BOTTOM one.
struct StackedPair {
    int a = -1, b = -1;
    int y_cut = 0;             // IMAGE row: the middle of the red band between the openings
    double band_red = 0.0;     // the measured share of that band that is this component's
    double dy = 0.0, side_a = 0.0, side_b = 0.0;
};

// Is this component a stacked pair, and where does it part? `comp` is the component's own
// 0/255 pixels, bbox-local to `rect` (the same array the candidates are built from), so the
// band test asks about THIS component's bars and not about any red thing that happens to lie
// between the two openings. `openings` must already be the kept (non-nested) list.
bool find_stacked_pair(const std::vector<Opening>& openings, const cv::Rect& rect,
                       const cv::Mat& comp, const SegmentConfig& cfg, StackedPair& out) {
    // (0) THE PREFILTER. Taller than wide, at least two openings. Nothing is decided here.
    if (rect.height <= rect.width || openings.size() < 2) return false;
    bool found = false;
    double best_area = 0.0;
    for (size_t ia = 0; ia < openings.size(); ia++) {
        for (size_t ib = 0; ib < openings.size(); ib++) {
            if (ia == ib) continue;
            if (openings[ia].nested || openings[ib].nested) continue;
            const cv::Rect A = openings[ia].rect, B = openings[ib].rect;
            // A strictly ABOVE B, with clear rows between them: that gap is the band.
            const int y0 = A.y + A.height, y1 = B.y;
            if (y1 <= y0) continue;
            // (a) the horizontal centres overlap: each opening's centre inside the other's
            //     x range. Two frames on one stand are in the same columns whatever the
            //     viewpoint; two gates at different depths beside each other are not.
            const double cax = A.x + 0.5 * A.width, cbx = B.x + 0.5 * B.width;
            if (cax < B.x || cax > B.x + B.width) continue;
            if (cbx < A.x || cbx > A.x + A.width) continue;
            // (b) each opening is square within band_tol -- the repo's own test. A partial
            //     view of an opening (something red carved out of it) is not square, and is
            //     not evidence about where a gate's centre is.
            if (!square_ish(A, cfg) || !square_ish(B, cfg)) continue;
            // (c) the vertical centre separation IS one outer side, as EACH opening's own
            //     size implies it (opening side / concentric_k). Both must agree, within the
            //     same band_tol the one-opening merge and the band limit use.
            const double dy = (B.y + 0.5 * B.height) - (A.y + 0.5 * A.height);
            const double sa = static_cast<double>(std::max(A.width, A.height)) / cfg.concentric_k;
            const double sb = static_cast<double>(std::max(B.width, B.height)) / cfg.concentric_k;
            if (!within_band(dy, sa, cfg) || !within_band(dy, sb, cfg)) continue;
            // (d) THE BAND. The rows between the two openings, over the columns they share,
            //     are the two frames' shared bars: solid red. Two separate gates that merely
            //     overlap in the image at different depths show BACKGROUND there, and that is
            //     what this refuses. The bound is VerdictConfig::ring_red_frac_min's law.
            const int bx0 = std::max(std::max(A.x, B.x), rect.x);
            const int bx1 = std::min(std::min(A.x + A.width, B.x + B.width),
                                     rect.x + rect.width);
            const int by0 = std::max(y0, rect.y), by1 = std::min(y1, rect.y + rect.height);
            if (bx1 - bx0 < 2 || by1 - by0 < 1) continue;
            const cv::Rect band(bx0 - rect.x, by0 - rect.y, bx1 - bx0, by1 - by0);
            const double n = static_cast<double>(band.width) * static_cast<double>(band.height);
            const double red = static_cast<double>(cv::countNonZero(comp(band))) / n;
            if (red < cfg.stacked_band_red_min) continue;
            // The best pairing of a component with more than two openings is the one with the
            // most opening area behind it: the two biggest holes that satisfy every test.
            const double area = openings[ia].area + openings[ib].area;
            if (found && area <= best_area) continue;
            found = true;
            best_area = area;
            out.a = static_cast<int>(ia);
            out.b = static_cast<int>(ib);
            out.y_cut = static_cast<int>(py_round(0.5 * (static_cast<double>(y0) +
                                                         static_cast<double>(y1))));
            out.band_red = red;
            out.dy = dy;
            out.side_a = sa;
            out.side_b = sb;
        }
    }
    return found;
}

// Replace the component by its two halves, cut at the middle of the red band, each carrying
// ITS OWN opening. WHOLE candidates: no `split_from`, no seam, so nothing downstream discounts
// them -- each IS a whole gate, and the strong restore, `blob_is_whole` and the verdict must
// all see one. Either half failing to build leaves the parent untouched: a split is only ever
// a better description of the image, never a worse one.
bool emit_stacked_pair(const cv::Mat& comp, const cv::Rect& rect,
                       const std::vector<Opening>& openings, const StackedPair& sp,
                       const SegmentConfig& cfg, int img_w, int img_h,
                       const std::vector<std::string>& base, const char* origin,
                       GateCandidate made[2]) {
    const int cut = sp.y_cut - rect.y;                     // bbox-local row
    if (cut <= 0 || cut >= rect.height) return false;
    const Opening& oa = openings[static_cast<size_t>(sp.a)];
    const Opening& ob = openings[static_cast<size_t>(sp.b)];
    cv::Mat half[2] = {comp.clone(), comp.clone()};
    half[0].rowRange(cut, rect.height).setTo(cv::Scalar(0));   // TOP keeps rows < cut
    half[1].rowRange(0, cut).setTo(cv::Scalar(0));             // BOTTOM keeps rows >= cut
    const Opening* op[2] = {&oa, &ob};
    const double side[2] = {sp.side_a, sp.side_b};
    for (int k = 0; k < 2; k++) {
        if (static_cast<double>(cv::countNonZero(half[k])) < cfg.min_area_px) return false;
        std::vector<std::string> tr(base);
        tr.push_back(sfmt("%s: STACKED PAIR. Two square openings %dx%d and %dx%d share their "
                          "columns, their centres are %.1f px apart and each one's own size "
                          "calls for an outer side of %.1f / %.1f px (within band_tol %.2f), "
                          "and the %d rows between them are %.2f of this component's own "
                          "pixels (>= %.2f) -- two frames that TOUCH, not two gates at "
                          "different depths",
                          origin, oa.rect.width, oa.rect.height, ob.rect.width, ob.rect.height,
                          sp.dy, sp.side_a, sp.side_b, cfg.band_tol,
                          ob.rect.y - (oa.rect.y + oa.rect.height), sp.band_red,
                          cfg.stacked_band_red_min));
        tr.push_back(sfmt("stacked pair: cut at row %d, the MIDDLE OF THE RED BAND (the bbox "
                          "midpoint is row %d); this is the %s gate, WHOLE, with its own %dx%d "
                          "opening, so its outer side is that opening / %g = %.1f px",
                          sp.y_cut, rect.y + rect.height / 2, k == 0 ? "TOP" : "BOTTOM",
                          op[k]->rect.width, op[k]->rect.height, cfg.concentric_k, side[k]));
        if (!make_candidate(half[k], rect, op[k], cfg, img_w, img_h, std::optional<int>(),
                            cv::Mat(), tr, made[k]))
            return false;
        made[k].opening_ok = resolve_opening_ok(made[k], true, cfg);
        made[k].stacked_half = true;         // exempt from the candidate cap (pipeline_v2.cpp)
        made[k].trace.push_back(sfmt("opening_ok=%s (est_side=%.1f px)",
                                     opt_bool_str(made[k].opening_ok),
                                     made[k].est_outer_side_px));
    }
    pc_add(PC_STACKSPLIT, 1);
    return true;
}

// ---------------------------------------------------------------------------
// the STACKED DOUBLE GATE, second reading: the RED ROW PROFILE
// ---------------------------------------------------------------------------
// The whole argument is in gate_v2_core.hpp under SegmentConfig::stacked_pair_split. In one
// line: the rule above needs the mask to ENCLOSE both openings, and at 0134_auto f1530 it
// does not -- each gate's left bar is missing, so neither opening is a closed hole and one
// 12x10 scrap is all `classify_holes` admits -- while the component's ROW PROFILE still
// shows the pair plainly: three red bands (top bar, the two shared bars, bottom bar)
// separated by two low valleys that are the two openings. A single gate, however
// foreshortened, shows two bands and one valley.
//
// No pixel constant is introduced: the band/valley line is `stacked_band_red_min` (the
// annulus fraction law the rule above uses), and every length is compared with
// `within_band` against a length this same component measures.

struct StackedRows {
    int v0a = 0, v0b = 0, v1a = 0, v1b = 0;   // bbox-local, INCLUSIVE, the two valleys
    int y_cut = 0;                            // IMAGE row: the middle of the middle band
    double h0 = 0.0, h1 = 0.0;                // the two valley heights = the two openings
    double mid = 0.0;                         // the middle band, the two frames' shared bars
    double outer = 0.0;                       // the outer side they imply, opening / k
};

// Is this component a stacked pair by its row profile, and where does it part? `comp` is the
// component's own 0/255 pixels, bbox-local to `rect`, so the profile is about THIS component
// and not about any red thing that overlaps its bbox.
bool find_stacked_rows(const cv::Rect& rect, const cv::Mat& comp, const SegmentConfig& cfg,
                       StackedRows& out) {
    const int W = rect.width, H = rect.height;
    if (W < 2 || H <= W || comp.rows != H || comp.cols != W) return false;
    // (0) AT LEAST TWO GATES TALL FOR ITS WIDTH. A yaw only ever foreshortens the width, so
    //     this component's outer side is at least W and a stacked pair is at least 2W tall;
    //     the slack is `within_band`'s own, band_tol.
    if (static_cast<double>(H) < 2.0 * static_cast<double>(W) * (1.0 - cfg.band_tol))
        return false;

    std::vector<double> prof(static_cast<size_t>(H));
    for (int r = 0; r < H; r++)
        prof[static_cast<size_t>(r)] =
            static_cast<double>(cv::countNonZero(comp.row(r))) / static_cast<double>(W);

    // (1) THE VALLEY RUNS. A BAND row is at least `stacked_band_red_min` of the width -- a
    //     shared bar spans the whole of it. A VALLEY row is anything less: across an opening
    //     only the two side bars are red, (1 - k) = 0.44 of the width, and less still when
    //     one of them is missing from the mask (which is the case this reading exists for).
    //     A run counts only if it is as long as the opening ONE GATE OF THE PAIR implies,
    //     so mask speckle inside a bar cannot pose as an opening.
    //
    //     THE SCALE IS THE HEIGHT, NOT THE WIDTH (0044_manual_fuck_wifi f1770). A pair is
    //     TWO OUTER SIDES tall, so one gate's outer side is H/2 -- and a yaw foreshortens
    //     the width, never the height, so H/2 is the one measurement of this object that
    //     does not shrink with the viewpoint. Sizing the run from the WIDTH is what lost
    //     f1770: the 70x129 component's two valleys measure 30 and 28 rows against the
    //     29.2 px a 70 px width implies, so the SECOND opening was one pixel too short to
    //     count, one run was left, and the pair was never seen. Against H/2 = 64.5 the
    //     same rule asks for 26.9 and both valleys clear it.
    const double gate_side = 0.5 * static_cast<double>(H);
    const double open_min = cfg.concentric_k * gate_side * (1.0 - cfg.band_tol);
    std::vector<std::pair<int, int> > runs;
    int r0 = -1;
    for (int r = 0; r <= H; r++) {
        const bool valley = (r < H) && (prof[static_cast<size_t>(r)] < cfg.stacked_band_red_min);
        if (valley) {
            if (r0 < 0) r0 = r;
        } else if (r0 >= 0) {
            if (static_cast<double>(r - r0) >= open_min)
                runs.push_back(std::make_pair(r0, r - 1));
            r0 = -1;
        }
    }
    if (runs.size() != 2) return false;        // one = a single gate; three or more is not this
    const int a0 = runs[0].first, b0 = runs[0].second;
    const int a1 = runs[1].first, b1 = runs[1].second;
    const double h0 = static_cast<double>(b0 - a0 + 1), h1 = static_cast<double>(b1 - a1 + 1);

    // (2) the two openings agree with each other.
    if (!within_band(h0, h1, cfg)) return false;
    // (3) each one, read as ONE gate's opening, makes the component exactly TWO GATES tall.
    //     This is the test the width cannot make on its own: at f1530 the valleys measure 42
    //     and 38 px against the 34 px a 62 px width implies, because the width is
    //     foreshortened by the yaw and the height is not.
    if (!within_band(2.0 * h0 / cfg.concentric_k, static_cast<double>(H), cfg)) return false;
    if (!within_band(2.0 * h1 / cfg.concentric_k, static_cast<double>(H), cfg)) return false;
    // (4) THE MIDDLE BAND: every row between the two valleys is a band row, and it is as
    //     thick as the two frames' shared bars, (1 - k) x the outer side the valleys imply.
    //     (The opening centres are one outer side apart -- a 1.4986 m opening in a 2.69875 m
    //     frame -- so the gap between the openings IS outer - opening = (1 - k) x outer, two
    //     bars and not one.)
    const double mid = static_cast<double>(a1 - b0 - 1);
    if (mid < 1.0) return false;
    for (int r = b0 + 1; r < a1; r++)
        if (prof[static_cast<size_t>(r)] < cfg.stacked_band_red_min) return false;
    // Predicted from H/2 and not from the valleys, for the reason (1) is: the mask's
    // hysteresis grow FATTENS every red band and eats into the openings from both sides,
    // so the valleys under-measure the opening and the band over-measures the bars, and
    // the two errors are in opposite directions. f1770: mid = 34 rows against the 23.2 px
    // the valleys imply -- 1.47x, refused -- and against the 28.7 px H/2 implies, 1.19x,
    // which is what the object is. The component's own height is the only length here
    // that neither the grow nor the yaw moves.
    if (!within_band(mid, (1.0 - cfg.concentric_k) * gate_side, cfg)) return false;
    const double outer = gate_side;
    // (5) THREE BANDS, not two: red above the first valley and below the second. Existence
    //     only -- at f1530 the top bar survives over 8 rows of the 15 px it should be, and
    //     demanding its full height is the brittleness this reading is here to remove.
    bool above = false, below = false;
    for (int r = 0; r < a0 && !above; r++)
        if (prof[static_cast<size_t>(r)] >= cfg.stacked_band_red_min) above = true;
    for (int r = b1 + 1; r < H && !below; r++)
        if (prof[static_cast<size_t>(r)] >= cfg.stacked_band_red_min) below = true;
    if (!above || !below) return false;

    out.v0a = a0; out.v0b = b0; out.v1a = a1; out.v1b = b1;
    out.h0 = h0; out.h1 = h1; out.mid = mid; out.outer = outer;
    out.y_cut = rect.y + static_cast<int>(py_round(0.5 * (static_cast<double>(b0 + 1) +
                                                          static_cast<double>(a1))));
    return true;
}

// Replace the component by its two halves, cut at the middle of the middle band. WHOLE
// candidates, exactly as the opening rule's halves are, and for the same reason -- each IS a
// whole gate. The one difference: NO OPENING IS CLAIMED. Not having an enclosed one is the
// premise of this reading, so each half is built the way every other opening-less candidate
// is, and the outer side it reports is the one its OWN valley measures.
bool emit_stacked_rows(const cv::Mat& comp, const cv::Rect& rect, const StackedRows& sr,
                       const SegmentConfig& cfg, int img_w, int img_h,
                       const std::vector<std::string>& base, const char* origin,
                       GateCandidate made[2]) {
    const int cut = sr.y_cut - rect.y;                     // bbox-local row
    if (cut <= 0 || cut >= rect.height) return false;
    cv::Mat half[2] = {comp.clone(), comp.clone()};
    half[0].rowRange(cut, rect.height).setTo(cv::Scalar(0));   // TOP keeps rows < cut
    half[1].rowRange(0, cut).setTo(cv::Scalar(0));             // BOTTOM keeps rows >= cut
    const double side[2] = {sr.h0 / cfg.concentric_k, sr.h1 / cfg.concentric_k};
    const int va[2] = {sr.v0a, sr.v1a}, vb[2] = {sr.v0b, sr.v1b};
    for (int k = 0; k < 2; k++) {
        if (static_cast<double>(cv::countNonZero(half[k])) < cfg.min_area_px) return false;
        std::vector<std::string> tr(base);
        tr.push_back(sfmt("%s: STACKED PAIR by the RED ROW PROFILE (no opening of this "
                          "component is enclosed, so the openings could not be paired). Its "
                          "%dx%d bbox is at least two gates tall for its width, and the "
                          "profile is THREE red bands (>= %.2f of the width) around TWO "
                          "valleys of %.0f and %.0f rows -- each one an opening that makes "
                          "the component 2 x %.1f / %.1f px tall against its own %d, within "
                          "band_tol %.2f -- with a %.0f row band between them against the "
                          "%.1f px the two frames' shared bars must be",
                          origin, rect.width, rect.height, cfg.stacked_band_red_min,
                          sr.h0, sr.h1, sr.h0 / cfg.concentric_k, sr.h1 / cfg.concentric_k,
                          rect.height, cfg.band_tol, sr.mid,
                          (1.0 - cfg.concentric_k) * sr.outer));
        tr.push_back(sfmt("stacked pair: cut at row %d, the MIDDLE OF THE MIDDLE BAND (the "
                          "bbox midpoint is row %d); this is the %s gate, WHOLE, and its "
                          "outer side is its own valley (rows %d-%d of the bbox) / %g = "
                          "%.1f px -- no opening is claimed",
                          sr.y_cut, rect.y + rect.height / 2, k == 0 ? "TOP" : "BOTTOM",
                          va[k], vb[k], cfg.concentric_k, side[k]));
        if (!make_candidate(half[k], rect, nullptr, cfg, img_w, img_h, std::optional<int>(),
                            cv::Mat(), tr, made[k]))
            return false;
        made[k].est_outer_side_px = side[k];
        made[k].opening_ok = resolve_opening_ok(made[k], false, cfg);
        made[k].stacked_half = true;         // exempt from the candidate cap (pipeline_v2.cpp)
        made[k].trace.push_back(sfmt("opening_ok=%s (est_side=%.1f px, from the valley)",
                                     opt_bool_str(made[k].opening_ok),
                                     made[k].est_outer_side_px));
    }
    pc_add(PC_STACKSPLIT, 1);
    pc_add(PC_STACKROWS, 1);
    return true;
}

// ---------------------------------------------------------------------------
// the strong mask's contours, traced once per frame (SegFrameScope, gate_v2_core.hpp)
// ---------------------------------------------------------------------------
// The strong restore contours the STRONG mask; a frame's segmentation passes (the flown
// pass, the chroma arm's, the union's) all restore against the same one, so each paid the
// same full-frame findContours. While a SegFrameScope is alive on this thread the first pass
// traces it and the later ones reuse the result. The key is the mask's buffer, extent and
// step: within one scope (one frame) the strong mask is the same, unchanging, buffer, and the
// scope holds a header to it so the buffer cannot be freed and another allocated at its
// address. Without a scope every call traces its own, as before.
// One top-level component of a contour pass, as the per-component loops take it.
struct CompTop {
    int i;                 // the top-level contour
    double filled;         // its contourArea
    cv::Rect rect;         // its boundingRect
};

// One shipping-mask component's strong restore (restore_strong_components): what it appends, and whether it now represents
// its extent.
struct RestOut {
    std::vector<GateCandidate> cands;
    std::vector<std::pair<std::array<int, 4>, std::string> > rejected;
    bool add = false;
};

struct StrongContours {
    cv::Mat key;                           // a header to the traced mask (keeps it alive)
    bool ready = false;
    // The restores built on these contours by Segmenters sharing restore id `share` (Segmenter::set_restore_share), with or
    // without the rejections (`rej`), by top-level contour `i`. A restore reads only these contours, the strong mask and the
    // config (equal across one id), so a second Segmenter's restore of contour i is this one. Cleared with every new trace.
    struct RestMemo {
        int share;
        bool rej;
        int i;
        RestOut out;
    };
    mutable std::vector<RestMemo> rest;
    std::vector<std::vector<cv::Point> > contours;
    std::vector<cv::Vec4i> hier;
    // v3_gpu_comps: the GPU's components these were traced from and each contour's record (-1: none), for the restore's
    // ring pixels (ring_pixels); empty when traced by findContours
    gpu::MaskComps comps;
    std::vector<int> rec_of;
    bool same(const cv::Mat& m) const {
        return ready && key.data == m.data && key.rows == m.rows && key.cols == m.cols &&
               key.step[0] == m.step[0] && key.type() == m.type();
    }
    // findContours on `m` (OpenCV >= 3.2 does not modify its input; it copies it into its own
    // padded buffer, so no clone is needed for that)
    void trace(const cv::Mat& m) {
        ProfTimer _prc(PV_SC_RSTCONT);
        contours.clear();
        hier.clear();
        cv::findContours(m, contours, hier, cv::RETR_CCOMP, cv::CHAIN_APPROX_NONE);
        comps = gpu::MaskComps();
        rec_of.clear();
        rest.clear();
        key = m;
        ready = true;
    }
    // the same, traced from the GPU's components (contours_from_comps)
    void set(const cv::Mat& m, std::vector<std::vector<cv::Point> >&& cs, std::vector<cv::Vec4i>&& hi,
             const gpu::MaskComps& mc, std::vector<int>&& ro) {
        contours = std::move(cs);
        hier = std::move(hi);
        comps = mc;
        rec_of = std::move(ro);
        rest.clear();
        key = m;
        ready = true;
    }
};
static thread_local StrongContours* t_strong_scope = nullptr;

// ---------------------------------------------------------------------------
// the contours from the GPU's components (v3_gpu_comps; cuda/mask_cuda.hpp hyst_seg)
// ---------------------------------------------------------------------------
// cv::findContours(mask, RETR_CCOMP, CHAIN_APPROX_NONE) traces each 8-connected component on its own: its outer border is found
// at its first pixel in raster order and followed through its own pixels, each hole border at the first raster pixel the scan
// reaches it from, through its own pixels -- every pixel a border follow visits or marks is the component's own or a background
// neighbour of it, never another component's (two set pixels that touch are one component). So the contours of a component are
// the contours of the component ALONE, and the crop of its bbox holding only its pixels traces to the same points, in the same
// order, from the same start, offset by the crop's origin. The whole-mask call lists them depth first along its tree: the
// components (RETR_CCOMP: every outer border is top level, a component inside another's hole too) in the REVERSE of the order
// they were found -- each new one is linked in at the head (cvInsertNodeIntoTree) -- i.e. by first pixel, last first; each
// followed by its holes, likewise linked at the head of its own list, which the crop's trace lists the same way. With every
// component's hole count (the GPU's Euler numbers) that fixes every index, so `contours` and `hier` are the whole-mask call's,
// entry for entry -- except that a component too small for the per-component loop to keep (no crop: (w-1) (h-1) < min_area_px)
// is not traced: its contour and its holes' stay EMPTY (no stage reads them: the per-component loop rejects it on its GPU box,
// `small_rect`, as it would on its contourArea, and none of its holes can reach min_area_px). test_v3_gpu_comps checks all of it
// against the whole-mask call on random and adversarial masks.
thread_local gpu::MaskComps t_mask_comps, t_strong_comps;
// the last strong mask's records on this thread, kept past the segment_from_mask that traces them (strong_comps_of)
thread_local gpu::MaskComps t_strong_recs;

inline bool comps_same(const gpu::MaskComps& mc, const cv::Mat& m) {
    return mc.ok() && !m.empty() && mc.key.data == m.data && mc.key.rows == m.rows && mc.key.cols == m.cols &&
           mc.key.step[0] == m.step[0] && mc.key.type() == m.type();
}

bool strong_traced(const cv::Mat& strong) {
    return (t_strong_scope != nullptr && t_strong_scope->same(strong)) || comps_same(t_strong_comps, strong);
}

void gpu_comps_put(gpu::MaskComps& mask_comps, gpu::MaskComps& strong_comps) {
    // !ok(): none. Each is cleared again by the segment_from_mask that uses it, so an entry lives from one hysteresis_mask to its
    // segmentation and its key (a header) keeps the mask's buffer from being reused for another mask meanwhile.
    t_mask_comps = mask_comps;
    t_strong_comps = strong_comps;
    if (strong_comps.ok()) t_strong_recs = strong_comps;
}

const gpu::MaskComps* strong_comps_of(const cv::Mat& strong) {
    return comps_same(t_strong_recs, strong) ? &t_strong_recs : nullptr;
}

struct CropTrace {
    std::vector<std::vector<cv::Point> > cs;
    std::vector<cv::Vec4i> hi;
};

// A top-level component's own ring pixels in its bbox `rect` (0 / 255): the fill of its outer contour i with its holes'
// fills punched out, ANDed with `mask` -- the per-component loop's and the strong restore's `own`. v3_gpu_comps
// (2026-11-21): when the GPU's crop of this component is at hand (record rec_of[i] of mc, the same box), the crop -- the
// component's pixels alone -- with the holes' fills punched out: the outer fill ANDed with the mask is the component's
// pixels plus what lies in its holes, and the holes' fills take back exactly that and the holes' own border pixels, so the
// same set, without the full-bbox fill and AND (test_v3_gpu_comps SegmenterIsTheCpuBranch).
cv::Mat ring_pixels(const std::vector<std::vector<cv::Point> >& contours, int i, const std::vector<std::pair<double, int> >& holes,
                    const cv::Rect& rect, const cv::Mat& mask, const gpu::MaskComps& mc, const std::vector<int>& rec_of) {
    const int x = rect.x, y = rect.y, w = rect.width, h = rect.height;
    const int rk = rec_of.empty() ? -1 : rec_of[static_cast<size_t>(i)];
    const gpu::CompRec* const rr = (rk >= 0 && mc.ok()) ? mc.at(rk) : nullptr;
    const bool from_crop = rr != nullptr && rr->crop >= 0 && rr->x == x && rr->y == y && rr->w == w && rr->h == h;
    cv::Mat own;
    if (from_crop) {
        // the crop's bytes are 0 / 1: 0 / 255 as the fill's
        cv::compare(cv::Mat(h, w, CV_8U, const_cast<uchar*>(mc.crops.ptr<uchar>(0) + rr->crop), gpu::crop_step(w)), 0, own,
                    cv::CMP_NE);
    } else {
        own = cv::Mat::zeros(h, w, CV_8U);
        cv::drawContours(own, contours, i, cv::Scalar(255), cv::FILLED, cv::LINE_8, cv::noArray(), kIntMax, cv::Point(-x, -y));
    }
    if (!holes.empty()) {
        std::vector<std::vector<cv::Point> > hcs;
        hcs.reserve(holes.size());
        for (size_t t = 0; t < holes.size(); t++) hcs.push_back(contours[static_cast<size_t>(holes[t].second)]);
        cv::drawContours(own, hcs, -1, cv::Scalar(0), cv::FILLED, cv::LINE_8, cv::noArray(), kIntMax, cv::Point(-x, -y));
    }
    if (!from_crop) cv::bitwise_and(own, mask(rect), own);      // py comp = own & mask[rect]
    return own;
}

// record k's crop traced (image coordinates)
void trace_comp(const gpu::MaskComps& mc, int k, CropTrace& t) {
    const gpu::CompRec& r = *mc.at(k);
    const cv::Mat crop(r.h, r.w, CV_8U, const_cast<uchar*>(mc.crops.ptr<uchar>(0) + r.crop), gpu::crop_step(r.w));
    cv::findContours(crop, t.cs, t.hi, cv::RETR_CCOMP, cv::CHAIN_APPROX_NONE, cv::Point(r.x, r.y));
}

// the records in the whole-mask call's order: by first pixel, last first
std::vector<int> comps_order(const gpu::MaskComps& mc) {
    std::vector<int> o(static_cast<size_t>(mc.n));
    for (int k = 0; k < mc.n; k++) o[static_cast<size_t>(k)] = k;
    std::sort(o.begin(), o.end(), [&mc](int a, int b) { return mc.at(a)->root > mc.at(b)->root; });
    return o;
}

// `contours` / `hier` as above from the traced crops (`tr`, by record); `small_rect`: the box of each untraced component, at its
// index. False when a crop's trace is not the component the GPU described (one outer border, its hole count): the caller traces
// the whole mask instead.
bool contours_from_comps(const gpu::MaskComps& mc, const std::vector<int>& order, std::vector<CropTrace>& tr,
                         std::vector<std::vector<cv::Point> >& contours, std::vector<cv::Vec4i>& hier,
                         std::vector<cv::Rect>& small_rect, std::vector<int>* rec_of = nullptr) {
    size_t total = 0;
    for (int k = 0; k < mc.n; k++) total += 1 + static_cast<size_t>(std::max(mc.at(k)->holes, 0));
    contours.assign(total, std::vector<cv::Point>());
    hier.assign(total, cv::Vec4i(-1, -1, -1, -1));
    small_rect.assign(total, cv::Rect());
    if (rec_of) rec_of->assign(total, -1);
    int b = 0, prev_top = -1;
    for (int k : order) {
        const gpu::CompRec& r = *mc.at(k);
        if (r.holes < 0) return false;
        if (rec_of) (*rec_of)[static_cast<size_t>(b)] = k;
        if (prev_top >= 0) hier[static_cast<size_t>(prev_top)][0] = b;
        hier[static_cast<size_t>(b)][1] = prev_top;
        prev_top = b;
        hier[static_cast<size_t>(b)][2] = r.holes > 0 ? b + 1 : -1;
        const int h0 = b + 1, h1 = b + 1 + r.holes;
        if (r.crop >= 0) {
            CropTrace& t = tr[static_cast<size_t>(k)];
            int outer = -1;
            for (size_t i = 0; i < t.hi.size(); i++)
                if (t.hi[i][3] < 0) {
                    if (outer >= 0) return false;
                    outer = static_cast<int>(i);
                }
            if (outer < 0 || static_cast<int>(t.cs.size()) != 1 + r.holes) return false;
            contours[static_cast<size_t>(b)] = std::move(t.cs[static_cast<size_t>(outer)]);
            int q = h0;
            for (int j = t.hi[static_cast<size_t>(outer)][2]; j >= 0; j = t.hi[static_cast<size_t>(j)][0]) {
                if (q >= h1) return false;
                contours[static_cast<size_t>(q)] = std::move(t.cs[static_cast<size_t>(j)]);
                q++;
            }
            if (q != h1) return false;
        } else {
            small_rect[static_cast<size_t>(b)] = cv::Rect(r.x, r.y, r.w, r.h);
        }
        for (int q = h0; q < h1; q++)
            hier[static_cast<size_t>(q)] = cv::Vec4i(q + 1 < h1 ? q + 1 : -1, q > h0 ? q - 1 : -1, -1, b);
        b = h1;
    }
    return true;
}

// The GPU's components of `mask` (gm) and of `strong` (gs), each null when not to be used: every crop traced on the pool, the
// biggest first, then assembled. Each output is filled only when its whole assembly succeeded (the bool).
void contours_from_gpu(const gpu::MaskComps* gm, const gpu::MaskComps* gs, WorkPool* pool,
                       std::vector<std::vector<cv::Point> >& mc, std::vector<cv::Vec4i>& mh, std::vector<cv::Rect>& mr,
                       bool& m_ok, std::vector<std::vector<cv::Point> >& sc, std::vector<cv::Vec4i>& sh, bool& s_ok,
                       std::vector<int>* m_rec_of = nullptr, std::vector<int>* s_rec_of = nullptr) {
    m_ok = s_ok = false;
    std::vector<CropTrace> tm(gm ? static_cast<size_t>(gm->n) : 0), ts(gs ? static_cast<size_t>(gs->n) : 0);
    struct Task {
        int which, k;
        long size;
    };
    std::vector<Task> tasks;
    for (int w = 0; w < 2; w++) {
        const gpu::MaskComps* g = w == 0 ? gm : gs;
        if (!g) continue;
        for (int k = 0; k < g->n; k++)
            if (g->at(k)->crop >= 0) tasks.push_back(Task{w, k, static_cast<long>(g->at(k)->w) * g->at(k)->h});
    }
    std::stable_sort(tasks.begin(), tasks.end(), [](const Task& a, const Task& b) { return a.size > b.size; });
    const auto run = [&](int i) {
        const Task& t = tasks[static_cast<size_t>(i)];
        ProfTimer _pt(t.which == 0 ? PV_SEG_CONTOURS : PV_SC_RSTCONT);
        if (t.which == 0) trace_comp(*gm, t.k, tm[static_cast<size_t>(t.k)]);
        else trace_comp(*gs, t.k, ts[static_cast<size_t>(t.k)]);
    };
    const int n = static_cast<int>(tasks.size());
    if (pool != nullptr && pool->threads() > 1 && n > 1) pool->run(n, run);
    else for (int i = 0; i < n; i++) run(i);
    ProfTimer _pa(PV_SEG_CONTOURS);
    if (gm) m_ok = contours_from_comps(*gm, comps_order(*gm), tm, mc, mh, mr, m_rec_of);
    if (gs) {
        std::vector<cv::Rect> unused;
        s_ok = contours_from_comps(*gs, comps_order(*gs), ts, sc, sh, unused, s_rec_of);
    }
}

// ---------------------------------------------------------------------------
// the hysteresis grow is MONOTONE in candidates (SegmentConfig::strong_restore)
// ---------------------------------------------------------------------------
// The rule, and why it is a statement about the gate and not about these logs, is written
// out at SegmentConfig::strong_restore in gate_v2_core.hpp. In one line: every connected
// component of the SHIPPING red mask that is big enough to be a gate must leave the
// segmenter represented by a candidate at its own extent; the grow may add candidates, it
// may never take one away.
//
// A restored component is treated EXACTLY as a top-level component of the grown mask with
// the same shape would be: its holes classified by the same classify_holes, the same
// signage and panel-printing kills, the same resolve_opening_ok. One deliberate exception:
// it is not carved, not band-limited and not split. Those three stages are what lost it,
// and re-running them on the object they lost would lose it again. A nested opening is
// likewise only ignored, never acted on -- the restored blob is the shipping mask object,
// whole.
//
// Cost: one findContours over the shipping mask (the mask the classical detector contours
// anyway) plus, for the few components no candidate already has, the ring-and-holes work one
// component costs. The representation test is bbox-only and runs first, so a frame where the
// grow merged nothing pays the contour pass and nothing else.
void restore_strong_components(const cv::Mat& strong, const StrongContours& sc,
                               const SegmentConfig& cfg, int img_w,
                               int img_h, double border_margin,
                               const std::vector<cv::Rect>& split_parents,
                               std::vector<GateCandidate>& cands,
                               std::vector<std::pair<std::array<int, 4>, std::string> >& rejected,
                               bool want_rej, WorkPool* pool, int share) {
    const double m = border_margin;
    // The bboxes that can REPRESENT a shipping component: a candidate at its extent that is
    // itself WHOLE. A candidate the grow own splits produced is a part of something, and a
    // part does not measure the whole it was cut from -- v2 range is read off the
    // candidate own outer side, so a candidate spanning four fifths of a blob reads a range
    // a fifth too far and the blob is lost exactly as if it were never segmented. "Whole" is
    // the corner stage own test (gv2::blob_is_whole) with the frame-clipping leg left out:
    // clipping is a fact about the image border, not about being carved, and a clipped
    // shipping component restores to an equally clipped candidate, so it would duplicate.
    std::vector<cv::Rect> have;
    have.reserve(cands.size() + split_parents.size());
    for (size_t t = 0; t < cands.size(); t++) {
        const GateCandidate& c = cands[t];
        if (c.carved || c.merged_junk || c.split_from.has_value()) continue;
        have.push_back(cv::Rect(c.bbox[0], c.bbox[1], c.bbox[2] - c.bbox[0],
                                c.bbox[3] - c.bbox[1]));
    }
    // ONE EXCEPTION, and it is the opposite of a lost blob: a STACKED DOUBLE GATE the main
    // loop deliberately replaced by its two whole halves. Each half covers half of it, so its
    // IoU with the parent is ~0.5 and no candidate represents the parent at its own
    // extent -- but the parent is two gates and must not come back, so its extent counts
    // as represented here (gate_v2_core.hpp SegmentConfig::stacked_pair_split).
    for (size_t t = 0; t < split_parents.size(); t++) have.push_back(split_parents[t]);

    // the strong mask's contours, traced by the caller (StrongContours: once per frame)
    const std::vector<std::vector<cv::Point> >& contours = sc.contours;
    const std::vector<cv::Vec4i>& hier = sc.hier;
    const int n_contours = static_cast<int>(contours.size());
    if (n_contours == 0) return;
    std::vector<double> hole_area_cache(static_cast<size_t>(n_contours), -1.0);

    // Already represented? One blob at one extent: IoU of the bboxes, against have[from, end).
    // Bbox-only, so the common case (the grow changed nothing that matters) costs nothing more.
    const auto represented = [&](const cv::Rect& rect, size_t from) {
        for (size_t t = from; t < have.size(); t++) {
            const cv::Rect& b = have[t];
            const int ix = std::max(0, std::min(rect.x + rect.width, b.x + b.width) -
                                           std::max(rect.x, b.x));
            const int iy = std::max(0, std::min(rect.y + rect.height, b.y + b.height) -
                                           std::max(rect.y, b.y));
            const double inter = static_cast<double>(ix) * static_cast<double>(iy);
            const double uni = static_cast<double>(rect.width) * static_cast<double>(rect.height) +
                               static_cast<double>(b.width) * static_cast<double>(b.height) - inter;
            if (uni > 0.0 && inter / uni > cfg.strong_restore_iou) return true;
        }
        return false;
    };
    // The components not represented by what the main loop made, in contour order.
    std::vector<CompTop> todo;
    for (int i = 0; i < n_contours; i++) {
        if (hier[static_cast<size_t>(i)][3] != -1) continue;    // a hole, not a component
        const std::vector<cv::Point>& c = contours[static_cast<size_t>(i)];
        if (c.empty()) continue;            // v3_gpu_comps: too small to trace (contours_from_comps), so too small to restore
        const double filled = cv::contourArea(c);
        const cv::Rect rect = cv::boundingRect(c);
        if (filled < cfg.min_area_px || rect.width < 2 || rect.height < 2) continue;
        if (represented(rect, 0)) continue;
        todo.push_back(CompTop{i, filled, rect});
    }
    if (todo.empty()) return;
    // holes_of reads (and, when unfilled, writes) the area cache: filled first, so the
    // components below can run on the pool
    for (size_t t = 0; t < todo.size(); t++)
        holes_of(contours, hier, todo[t].i, hole_area_cache);

    // One component's restore. Everything here reads the strong mask and this component's
    // contours alone; `have` is only GROWN by a restore (out.add), which the merge applies.
    const auto body = [&](const CompTop& top, RestOut& out) {
        std::vector<GateCandidate>& cands = out.cands;
        std::vector<std::pair<std::array<int, 4>, std::string> >& rejected = out.rejected;
        const int i = top.i;
        const std::vector<cv::Point>& c = contours[static_cast<size_t>(i)];
        const double filled = top.filled;
        const cv::Rect rect = top.rect;
        const int x = rect.x, y = rect.y, w = rect.width, h = rect.height;
        pc_add(PC_SC_RESTORE, 1);

        // This component own ring pixels, exactly as the main loop builds them (from its GPU crop when it has one).
        const std::vector<std::pair<double, int> > holes =
            holes_of(contours, hier, i, hole_area_cache);
        cv::Mat own = ring_pixels(contours, i, holes, rect, strong, sc.comps, sc.rec_of);   // comp = own & strong[rect]
        cv::Mat comp = own;
        if (static_cast<double>(cv::countNonZero(comp)) < cfg.min_area_px) return;

        const bool clipped =
            (static_cast<double>(x) <= m || static_cast<double>(y) <= m ||
             static_cast<double>(x + w - 1) >= static_cast<double>(img_w) - 1.0 - m ||
             static_cast<double>(y + h - 1) >= static_cast<double>(img_h) - 1.0 - m);
        const double aspect = static_cast<double>(std::max(w, h)) /
                              static_cast<double>(std::max(std::min(w, h), 1));

        std::vector<Opening> openings =
            classify_holes(contours, holes, rect, strong, filled, cfg, clipped, pool);
        // A nested opening says another gate is visible through this one. On the grown mask
        // that is a reason to CARVE; here it is only a reason not to call the hole this
        // component own opening. The component itself stays whole.
        std::vector<Opening> kept;
        for (size_t t = 0; t < openings.size(); t++)
            if (!openings[t].nested) kept.push_back(openings[t]);
        openings = kept;

        std::vector<std::string> tr;
        tr.push_back(sfmt("strong-restore: the shipping mask has this component whole "
                          "(%dx%d, filled=%.0f, aspect=%.2f, %d opening(s)) and the grown "
                          "mask has no candidate at its extent",
                          w, h, filled, aspect, static_cast<int>(openings.size())));

        if (openings.empty()) {
            double asp2 = 0.0, sol2 = 0.0;
            const bool sign = is_signage(c, w, h, cfg, asp2, sol2);
            if (!clipped && sign) {
                if (want_rej) rejected.push_back(std::make_pair(
                    bbox4(x, y, x + w, y + h),
                    sfmt("strong-restore signage: no hole, unclipped, aspect %.2f > %.2f AND "
                         "solidity %.2f >= %.2f",
                         asp2, cfg.signage_aspect_no_hole, sol2, cfg.signage_min_solidity)));
                return;
            }
            double print_red = 0.0;
            if (cfg.panel_print_kill && !clipped && panel_print_red(c, strong, cfg, print_red)) {
                if (want_rej) rejected.push_back(std::make_pair(
                    bbox4(x, y, x + w, y + h),
                    sfmt("strong-restore panel printing: worst side %.2f >= %.2f", print_red,
                         cfg.panel_print_min_side_red)));
                return;
            }
        } else if (aspect > cfg.max_aspect_with_hole) {
            if (want_rej) rejected.push_back(std::make_pair(
                bbox4(x, y, x + w, y + h),
                sfmt("strong-restore aspect %.2f > %.2f with %d opening(s)", aspect,
                     cfg.max_aspect_with_hole, static_cast<int>(openings.size()))));
            return;
        }

        // The shipping mask can hold a stacked double gate whole where the grow lost it, and
        // a blob that is two gates must not be restored as one: the same rule, on the same
        // evidence, decided on this mask (gate_v2_core.hpp SegmentConfig::stacked_pair_split).
        if (cfg.stacked_pair_split) {
            StackedPair sp;
            GateCandidate made[2];
            const bool paired = find_stacked_pair(openings, rect, comp, cfg, sp);
            if (paired && emit_stacked_pair(comp, rect, openings, sp, cfg, img_w, img_h, tr,
                                            "strong-restore", made)) {
                for (int k = 0; k < 2; k++) cands.push_back(std::move(made[k]));
                out.add = true;
                return;
            }
            // and the ROW PROFILE when the openings could not be paired, for the reason it
            // is consulted in the main loop: the shipping mask loses a side bar as readily
            // as the grown one does (0134_auto f1530 loses it in both).
            StackedRows sr;
            if (!paired && find_stacked_rows(rect, comp, cfg, sr) &&
                emit_stacked_rows(comp, rect, sr, cfg, img_w, img_h, tr, "strong-restore",
                                  made)) {
                for (int k = 0; k < 2; k++) cands.push_back(std::move(made[k]));
                out.add = true;
                return;
            }
        }

        const Opening* op = openings.empty() ? nullptr : &openings[0];
        GateCandidate cand;
        if (!make_candidate(comp, rect, op, cfg, img_w, img_h, std::optional<int>(), cv::Mat(),
                            tr, cand))
            return;
        cand.opening_ok = resolve_opening_ok(cand, op != nullptr, cfg);
        cand.trace.push_back(sfmt("opening_ok=%s (est_side=%.1f px)",
                                  opt_bool_str(cand.opening_ok), cand.est_outer_side_px));
        cands.push_back(std::move(cand));
        out.add = true;                // so two strong components cannot restore each other
    };
    const size_t n0 = have.size();
    const auto merge = [&](const RestOut& o, const cv::Rect& rect) {
        for (size_t t = 0; t < o.rejected.size(); t++) rejected.push_back(o.rejected[t]);
        for (size_t t = 0; t < o.cands.size(); t++) cands.push_back(o.cands[t]);
        if (o.add) have.push_back(rect);
    };
    // A restore of contour i another Segmenter of this share already built this frame (StrongContours::rest): the same
    // RestOut, since body reads only the strong mask, these contours and the (equal) config.
    const auto memo = [&](int i) -> const RestOut* {
        if (share <= 0) return nullptr;
        for (const StrongContours::RestMemo& e : sc.rest)
            if (e.share == share && e.rej == want_rej && e.i == i) return &e.out;
        return nullptr;
    };
    const auto keep = [&](int i, RestOut&& o) {
        if (share > 0) sc.rest.push_back(StrongContours::RestMemo{share, want_rej, i, std::move(o)});
    };
    if (pool == nullptr || pool->threads() < 2 || todo.size() < 2) {
        // serial: a component a restore earlier in this loop now represents is not built at all
        for (size_t t = 0; t < todo.size(); t++) {
            if (represented(todo[t].rect, n0)) continue;
            if (const RestOut* c = memo(todo[t].i)) {
                merge(*c, todo[t].rect);
                continue;
            }
            RestOut o;
            body(todo[t], o);
            merge(o, todo[t].rect);
            keep(todo[t].i, std::move(o));
        }
        return;
    }
    // On the pool: every component is built, then merged in contour order, and one that a
    // restore merged before it now represents (IoU with a rect added since the loop's start)
    // is dropped -- exactly the components, candidates and rejections the serial loop gives.
    // (The PC_SC_RESTORE / PC_STACKSPLIT counters then also count such a dropped build.)
    // A component already built by this share (memo) is not built again.
    std::vector<RestOut> outs(todo.size());
    std::vector<const RestOut*> done(todo.size(), nullptr);
    std::vector<int> order;
    for (size_t t = 0; t < todo.size(); t++) {
        done[t] = memo(todo[t].i);
        if (done[t] == nullptr) order.push_back(static_cast<int>(t));
    }
    std::stable_sort(order.begin(), order.end(), [&todo](int u, int v) {
        return static_cast<long>(todo[static_cast<size_t>(u)].rect.area()) >
               static_cast<long>(todo[static_cast<size_t>(v)].rect.area());
    });
    const auto build = [&](int k) {
        const size_t t = static_cast<size_t>(order[static_cast<size_t>(k)]);
        body(todo[t], outs[t]);
    };
    if (order.size() > 1) pool->run(static_cast<int>(order.size()), build);
    else if (order.size() == 1) build(0);
    for (size_t t = 0; t < todo.size(); t++) {
        if (represented(todo[t].rect, n0)) continue;
        merge(done[t] != nullptr ? *done[t] : outs[t], todo[t].rect);
    }
    // the memo pointers (done) are not used past here
    for (size_t k = 0; k < order.size(); k++) {
        const size_t t = static_cast<size_t>(order[k]);
        keep(todo[t].i, std::move(outs[t]));
    }
}

// ---------------------------------------------------------------------------
// entry point (py segment_gates :1135)
// ---------------------------------------------------------------------------

SegFrameScope::SegFrameScope() : sc_(new StrongContours), prev_(t_strong_scope) {
    t_strong_scope = sc_.get();
}
SegFrameScope::~SegFrameScope() { t_strong_scope = prev_; }

namespace {

// What the serial loop appended for one component, in the order it appended it; candidate
// indices in comp_cands / nest_links are LOCAL to `cands` and are offset at the merge.
struct CompOut {
    std::vector<std::pair<std::array<int, 4>, std::string> > rejected;
    std::vector<GateCandidate> cands;
    std::vector<cv::Rect> split_parents;
    std::map<int, std::vector<int> > comp_cands;
    std::vector<std::pair<int, int> > nest_links;
};

// body(work[k], outs[work[k].i]) for every k: on the pool when it has threads to give and
// there are two components or more, else inline in contour order. The pool claims tasks off
// one shared counter (threads_v2.cpp), so a worker the OS has not scheduled never holds the
// caller up; the biggest components (bbox area) are handed out first so the longest one
// does not start last. The order components RUN in changes nothing: each writes only its
// own CompOut, and the caller merges them in contour order.
template <class Body>
void run_components(WorkPool* pool, const std::vector<CompTop>& work, std::vector<CompOut>& outs,
                    const Body& body) {
    const int n = static_cast<int>(work.size());
    if (pool == nullptr || pool->threads() < 2 || n < 2) {
        for (int k = 0; k < n; k++) body(work[static_cast<size_t>(k)], outs[static_cast<size_t>(work[static_cast<size_t>(k)].i)]);
        return;
    }
    std::vector<int> order(static_cast<size_t>(n));
    for (int k = 0; k < n; k++) order[static_cast<size_t>(k)] = k;
    std::stable_sort(order.begin(), order.end(), [&work](int a, int b) {
        return static_cast<long>(work[static_cast<size_t>(a)].rect.area()) >
               static_cast<long>(work[static_cast<size_t>(b)].rect.area());
    });
    pool->run(n, [&](int k) {
        const CompTop& t = work[static_cast<size_t>(order[static_cast<size_t>(k)])];
        body(t, outs[static_cast<size_t>(t.i)]);
    });
}

}  // namespace

Segmenter::Segmenter(const MaskConfig& mc, const SegmentConfig& sc) : red_(mc), cfg_(sc) {}

std::vector<GateCandidate> Segmenter::segment_gates(const cv::Mat& img_bgr,
                                                    SegmentDebug* debug,
                                                    const cv::Mat& strong_in,
                                                    cv::Mat* strong_out,
                                                    cv::Mat* mask_out) const {
    // py gd._red_gate_mask(img_bgr) -- or the classical detector's, handed in by the board
    const cv::Mat strong = strong_in.empty() ? red_.compute(img_bgr) : strong_in;
    if (strong_out) *strong_out = strong;          // a header copy, for the classical's turn
    const cv::Mat mask = hysteresis_mask(strong, img_bgr);
    if (mask_out) *mask_out = mask;
    return segment_from_mask(img_bgr, debug, strong, mask);
}

std::vector<GateCandidate> Segmenter::segment_from_mask(const cv::Mat& img_bgr, SegmentDebug* debug,
                                                        const cv::Mat& strong,
                                                        const cv::Mat& mask) const {
    return segment_from_mask(img_bgr, debug, strong, mask, nullptr);
}

std::vector<int> Segmenter::comp_jobs_order(const CompJobs& jobs) {
    std::vector<int> o(static_cast<size_t>(std::max(jobs.n, 0)));
    std::vector<long> sz(o.size());
    for (int k = 0; k < jobs.n; k++) {
        o[static_cast<size_t>(k)] = k;
        sz[static_cast<size_t>(k)] = jobs.size(k);
    }
    std::stable_sort(o.begin(), o.end(), [&sz](int a, int b) { return sz[static_cast<size_t>(a)] > sz[static_cast<size_t>(b)]; });
    return o;
}

std::vector<GateCandidate> Segmenter::segment_from_mask(const cv::Mat& img_bgr, SegmentDebug* debug,
                                                        const cv::Mat& strong, const cv::Mat& mask,
                                                        const std::function<void(const CompJobs&)>* hook) const {
    ProfTimer _ptot(PV_SC_TOTAL);
    const SegWallTimer _pwall;
    pc_add(PC_SC_CALLS, 1);
    const SegmentConfig& cfg = cfg_;
    const int img_h = img_bgr.rows, img_w = img_bgr.cols;
    const double m = static_cast<double>(cfg.border_margin_px);

    std::vector<std::pair<std::array<int, 4>, std::string> > rejected;
    // The rejections are read only through `debug`: not formatted at all without one.
    const bool want_rej = debug != nullptr;
    std::vector<GateCandidate> cands;
    // Components the main loop replaced by the two halves of a stacked double gate: their
    // extent is covered on purpose and the strong restore must not bring the pair back whole.
    std::vector<cv::Rect> split_parents;
    // The Python holds object references across the final sort; C++ holds indices into
    // `cands`, remapped through the sort permutation at the end.
    std::map<int, std::vector<int> > comp_cands;           // contour index -> candidate indices
    std::vector<std::pair<int, int> > nest_links;          // (candidate index, enclosing contour)
    std::vector<std::pair<cv::Rect, int> > hole_rects;

    std::vector<std::vector<cv::Point> > contours;
    std::vector<cv::Vec4i> hier;
    // The strong restore's contours: this frame's (SegFrameScope), or traced here. A fresh
    // trace runs BESIDE this mask's own findContours on the pool -- the two are independent
    // full-frame passes of about the same cost.
    StrongContours sc_local;
    StrongContours* sc = nullptr;
    if (cfg.strong_restore) {
        sc = (t_strong_scope != nullptr) ? t_strong_scope : &sc_local;
        if (!sc->same(strong)) sc->ready = false;
    }
    bool trace_strong = sc != nullptr && !sc->ready;
    // v3_gpu_comps: the boxes of the components traced from the GPU's records but too small to trace (contours_from_comps)
    std::vector<cv::Rect> small_rect;
    bool mask_traced = false;
    // v3_gpu_comps: the GPU's components of `mask` the contours were traced from, and each top-level contour's record (-1: none),
    // for the per-component loop's ring pixels (ring_pixels)
    gpu::MaskComps own_src;
    std::vector<int> rec_of;
    {
        const ProfWall _pwt(PV_W_SCTRACE);
        const auto trace_mask = [&]() {
            ProfTimer _pt(PV_SEG_CONTOURS);
            cv::findContours(mask, contours, hier, cv::RETR_CCOMP, cv::CHAIN_APPROX_NONE);
        };
        WorkPool* pool = pool_.get();
        if (v3_gpu_comps()) {
            // the GPU's components of this mask and (not yet traced) of the strong mask, where hysteresis_mask made them
            const bool gm = comps_same(t_mask_comps, mask);
            const bool gs = trace_strong && comps_same(t_strong_comps, strong);
            if (gm || gs) {
                std::vector<std::vector<cv::Point> > scs;
                std::vector<cv::Vec4i> shi;
                std::vector<int> srec;
                bool s_ok = false;
                contours_from_gpu(gm ? &t_mask_comps : nullptr, gs ? &t_strong_comps : nullptr, pool, contours, hier,
                                  small_rect, mask_traced, scs, shi, s_ok, &rec_of, &srec);
                const gpu::MaskComps strong_src = gs ? t_strong_comps : gpu::MaskComps();
                if (gm && mask_traced) own_src = t_mask_comps;
                if (gm) t_mask_comps = gpu::MaskComps();
                if (gs) t_strong_comps = gpu::MaskComps();
                if (!mask_traced) {
                    contours.clear();
                    hier.clear();
                    small_rect.clear();
                    rec_of.clear();
                }
                if (s_ok) {
                    sc->set(strong, std::move(scs), std::move(shi), strong_src, std::move(srec));
                    trace_strong = false;
                }
            }
        }
        if (mask_traced) {
            if (trace_strong) sc->trace(strong);
        } else if (trace_strong && pool != nullptr && pool->threads() > 1) {
            pool->run(2, [&](int k) {
                if (k == 0) sc->trace(strong);
                else trace_mask();
            });
        } else {
            if (trace_strong) sc->trace(strong);
            trace_mask();
        }
    }
    const int n_contours = static_cast<int>(contours.size());
    pc_add(PC_SC_CONTOURS, n_contours);
    // Shared with holes_of below: each hole contour's area is wanted here (to filter
    // hole_rects) and again inside holes_of (to rank and filter its parent's holes) -- one
    // cache serves both so contourArea runs once per hole contour, not twice.
    std::vector<double> hole_area_cache(static_cast<size_t>(n_contours), -1.0);
    if (n_contours > 0) {                                  // py: if hier is not None
        // Every hole big enough to hold a gate, with the component that owns it (py :1160).
        ProfLap _lhr(PV_SC_POST);
        for (int i = 0; i < n_contours; i++) {
            if (hier[static_cast<size_t>(i)][3] != -1) continue;
            for (int j = hier[static_cast<size_t>(i)][2]; j != -1;
                 j = hier[static_cast<size_t>(j)][0])
                if (contour_area_cached(hole_area_cache, contours, j) >= cfg.min_area_px)
                    hole_rects.push_back(std::make_pair(
                        cv::boundingRect(contours[static_cast<size_t>(j)]), i));
        }

        _lhr.stop();
        ProfTimer _ptc(PV_SEG_COMPS);
        // ---- THE PER-COMPONENT LOOP, on the pool (2026-11-16) ---------------------------------
        // Each top-level component is decided from its own pixels, the mask, `contours`, `hier`
        // and `hole_rects` alone: nothing one component decides is read by another. So each one
        // writes its OWN CompOut, and the outputs are merged afterwards IN CONTOUR ORDER -- the
        // order the serial loop appended them in -- so the candidates, comp_cands, nest_links,
        // split_parents and the rejections are the same bytes on one thread or on several.
        // hole_area_cache is complete here (the loop above reached every child of every
        // top-level contour, and RETR_CCOMP has no deeper level), so holes_of only reads it.
        std::vector<CompOut> outs(static_cast<size_t>(n_contours));
        std::vector<CompTop> work;
        for (int i = 0; i < n_contours; i++) {
            if (hier[static_cast<size_t>(i)][3] != -1) continue;   // a hole, done with its parent
            const std::vector<cv::Point>& c = contours[static_cast<size_t>(i)];
            // v3_gpu_comps: an untraced component (contours_from_comps) has its GPU box and is below min_area_px by it
            const bool untraced = c.empty() && !small_rect.empty();
            const double filled = untraced ? 0.0 : cv::contourArea(c);
            const cv::Rect rect = untraced ? small_rect[static_cast<size_t>(i)] : cv::boundingRect(c);
            const int x = rect.x, y = rect.y, w = rect.width, h = rect.height;
            if (filled < cfg.min_area_px || w < 2 || h < 2) {
                if (want_rej)
                    outs[static_cast<size_t>(i)].rejected.push_back(std::make_pair(
                        bbox4(x, y, x + w, y + h), sfmt("filled_area<%g", cfg.min_area_px)));
                continue;
            }
            work.push_back(CompTop{i, filled, rect});
        }
        const auto body = [&](const CompTop& top, CompOut& out) {
            // the serial loop's accumulators, this component's own share of them
            std::vector<std::pair<std::array<int, 4>, std::string> >& rejected = out.rejected;
            std::vector<GateCandidate>& cands = out.cands;
            std::vector<cv::Rect>& split_parents = out.split_parents;
            std::map<int, std::vector<int> >& comp_cands = out.comp_cands;
            std::vector<std::pair<int, int> >& nest_links = out.nest_links;
            const int i = top.i;
            const std::vector<cv::Point>& c = contours[static_cast<size_t>(i)];
            const double filled = top.filled;
            const cv::Rect rect = top.rect;
            const int x = rect.x, y = rect.y, w = rect.width, h = rect.height;

            // This component's own ring pixels: the external contour filled, its holes punched
            // back out, intersected with the mask (py :1184-1190).
            pc_add(PC_SC_COMPS, 1);
            ProfLap _lown(PV_SC_OWN);
            const std::vector<std::pair<double, int> > holes =
                holes_of(contours, hier, i, hole_area_cache);
            cv::Mat own = ring_pixels(contours, i, holes, rect, mask, own_src, rec_of);
            cv::Mat comp = own;
            int area_px = cv::countNonZero(comp);
            _lown.stop();
            if (static_cast<double>(area_px) < cfg.min_area_px) {
                if (want_rej) rejected.push_back(std::make_pair(bbox4(x, y, x + w, y + h),
                                                  sfmt("ring_area<%g", cfg.min_area_px)));
                return;
            }

            const bool clipped =
                (static_cast<double>(x) <= m || static_cast<double>(y) <= m ||
                 static_cast<double>(x + w - 1) >= static_cast<double>(img_w) - 1.0 - m ||
                 static_cast<double>(y + h - 1) >= static_cast<double>(img_h) - 1.0 - m);
            const double aspect = static_cast<double>(std::max(w, h)) /
                                  static_cast<double>(std::max(std::min(w, h), 1));

            // Is this whole component a gate seen through another's opening? (py :1206)
            std::optional<int> inside_of;
            for (size_t t = 0; t < hole_rects.size(); t++)
                if (hole_rects[t].second != i &&
                    rect_strictly_inside(rect, hole_rects[t].first, 1)) {
                    inside_of = hole_rects[t].second;
                    break;
                }

            std::vector<Opening> openings;
            { ProfTimer _pto(PV_SEG_OPENINGS);
              openings = classify_holes(contours, holes, rect, mask, filled, cfg, clipped, pool_.get()); }

            // ---- ONE-OPENING RULE (gate_v2_core.hpp SegmentConfig::one_opening_merge) --
            // A gate has exactly one opening. Two admitted openings whose bbox UNION is a
            // square of the side this component own outer size predicts, while neither is
            // square on its own, are one opening cut in two by a bridge -- a far gate bar or
            // a stand crossing it. Merging them here keeps split_component from cutting THIS
            // gate ring in half (0125 f486/f521).
            if (cfg.one_opening_merge && openings.size() >= 2) {
                const double po = predicted_opening_side(rect, cfg);
                // ROUND 8a: an opening is COMPLETE ON ITS OWN when it is square and its side is
                // the one this component's outer size predicts. Only openings that are not
                // complete may be joined -- so two merged gates, each with a complete opening,
                // still split, and a bridge that cuts one opening into two square halves is
                // repaired. `one_opening_merge_partial` off restores the round-2 test, which
                // asked only whether the piece was square.
                const auto incomplete = [&](const Opening& o) {
                    if (!cfg.one_opening_merge_partial) return !square_ish(o.rect, cfg);
                    return !(square_ish(o.rect, cfg) &&
                             within_band(static_cast<double>(std::max(o.rect.width,
                                                                      o.rect.height)), po, cfg));
                };
                bool merged = true;
                while (merged && openings.size() >= 2) {
                    merged = false;
                    for (size_t ia = 0; ia < openings.size() && !merged; ia++) {
                        if (openings[ia].nested || !incomplete(openings[ia])) continue;
                        for (size_t ib = ia + 1; ib < openings.size() && !merged; ib++) {
                            if (openings[ib].nested || !incomplete(openings[ib]))
                                continue;
                            const cv::Rect u = openings[ia].rect | openings[ib].rect;
                            if (!square_ish(u, cfg)) continue;
                            if (!within_band(static_cast<double>(std::max(u.width, u.height)),
                                             po, cfg))
                                continue;
                            Opening m;
                            m.j = openings[ia].j;
                            m.area = openings[ia].area + openings[ib].area;
                            m.contour = openings[ia].contour;
                            m.contour.insert(m.contour.end(), openings[ib].contour.begin(),
                                             openings[ib].contour.end());
                            m.rect = u;
                            m.centred = true;
                            m.cut = openings[ia].cut || openings[ib].cut;
                            m.nested = false;
                            m.why = sfmt("one opening cut in two: %dx%d + %dx%d -> %dx%d, "
                                         "which is the square %g x the component outer size "
                                         "predicts (%.0f px)",
                                         openings[ia].rect.width, openings[ia].rect.height,
                                         openings[ib].rect.width, openings[ib].rect.height,
                                         u.width, u.height, cfg.concentric_k, po);
                            openings.erase(openings.begin() + static_cast<long>(ib));
                            openings[ia] = m;
                            merged = true;
                        }
                    }
                }
            }

            // ---- a CENTRED hole too small to be this gate opening is seen THROUGH it ----
            // classify_holes only reaches the nested witnesses `if (!centred)`, so a far gate
            // near the middle of the near gate opening was admitted as a second opening of it
            // (0125 f486: 134x132 beside gate 1 own 244x142 piece). It faces the same two
            // witnesses as any other nested candidate (D-113); nothing is admitted here that
            // a non-centred hole in the same place would not have been.
            ProfLap _lnest(PV_SC_NEST);
            if (cfg.nested_test_centred && openings.size() >= 2) {
                const double po = predicted_opening_side(rect, cfg);
                for (size_t t = 0; t < openings.size(); t++) {
                    Opening& o = openings[t];
                    if (o.nested || o.cut) continue;
                    const double side = static_cast<double>(std::max(o.rect.width,
                                                                     o.rect.height));
                    if (side >= (1.0 - cfg.band_tol) * po) continue;   // big enough to BE it
                    const HoleTest ht = hole_is_opening(o.contour, mask, cfg);
                    if (ht.ok) continue;
                    const double gap = nested_gap_red(o.contour, mask, cfg);
                    if (ht.fill < cfg.opening_annulus_min_fill ||
                        gap > cfg.nested_gap_max_red)
                        continue;
                    o.nested = true;
                    o.why += sfmt("; too small (%.0f px) to be this component opening "
                                  "(%.0f px predicted) and carries its own ring "
                                  "(fill %.2f, gap %.2f) -> seen THROUGH it",
                                  side, po, ht.fill, gap);
                }
            }

            // An opening lying INSIDE another opening of the same component is a gate seen
            // through that one, whatever the halo said (py :1212-1230).
            for (size_t ia = 0; ia < openings.size(); ia++) {
                if (openings[ia].nested) continue;
                for (size_t ib = 0; ib < openings.size(); ib++) {
                    if (ib == ia) continue;
                    if (openings[ib].area > openings[ia].area &&
                        rect_strictly_inside(openings[ia].rect, openings[ib].rect, 1)) {
                        openings[ia].nested = true;
                        openings[ia].why += "; lies inside a larger opening -> seen through it";
                        break;
                    }
                }
            }

            _lnest.stop();
            // ---- the STACKED DOUBLE GATE, read BEFORE the NESTED CARVE ----------------
            // ORDERING, the second half of the 0044_manual_fuck_wifi f1770 defect. The two
            // openings of that pair are BOTH refused as openings by the halo test (ring fill
            // 0.98, background gap 0.37 and 0.53) and admitted as NESTED gates instead, so
            // `find_stacked_pair` has nothing to pair -- and the carve below then removes
            // each nested gate's predicted outer square from `comp`, leaving 1190 of the
            // component's 8002 ring pixels. The row profile of what is left is one long
            // valley, so the second reading, which runs after the carve, cannot fire either:
            // the evidence it is there to read has already been thrown away.
            //
            // So it is read HERE, on the component's OWN UNCARVED pixels, whenever holes of
            // it are about to be carved -- and only then, so a component with no nested hole
            // reaches the reading below exactly as it did before, with the same `comp`.
            // Nothing about the reading itself is relaxed: a near gate with a far one seen
            // through its opening is roughly square, and condition (0) -- at least two gates
            // tall for its width -- refuses it before anything else is measured.
            if (cfg.stacked_pair_split) {
                ProfTimer _pst(PV_SC_STACK);
                bool any_nested = false;
                int n_hole = 0;
                for (size_t t = 0; t < openings.size(); t++) {
                    n_hole++;
                    if (openings[t].nested) any_nested = true;
                }
                StackedPair sp_pre;
                StackedRows sr_pre;
                GateCandidate made[2];
                if (any_nested && !find_stacked_pair(openings, rect, comp, cfg, sp_pre) &&
                    find_stacked_rows(rect, comp, cfg, sr_pre)) {
                    std::vector<std::string> pre;
                    pre.push_back(sfmt("comp %d: filled=%.0f ring=%d bbox=%dx%d aspect=%.2f "
                                       "clipped=%s",
                                       i, filled, area_px, w, h, aspect, bool_str(clipped)));
                    pre.push_back(sfmt("openings=0 of %d hole(s): the rest were refused as "
                                       "openings and are about to be CARVED OUT as nested "
                                       "gates -- so the row profile is read FIRST, on this "
                                       "component's own uncarved pixels",
                                       n_hole));
                    if (emit_stacked_rows(comp, rect, sr_pre, cfg, img_w, img_h, pre,
                                          sfmt("comp %d", i).c_str(), made)) {
                        for (int k = 0; k < 2; k++) {
                            cands.push_back(std::move(made[k]));
                            comp_cands[i].push_back(static_cast<int>(cands.size()) - 1);
                        }
                        split_parents.push_back(rect);
                        return;
                    }
                }
            }

            // ---- gates seen THROUGH this one's opening (D-79) --------------------------
            // Carved out BEFORE anything else looks at `comp`, so the near gate's own opening
            // test, area and bbox are unaffected (py :1232-1259).
            ProfLap _lcarve(PV_SC_NEST);
            std::vector<Opening> nested_open, kept_open;
            for (size_t t = 0; t < openings.size(); t++) {
                if (openings[t].nested) nested_open.push_back(openings[t]);
                else kept_open.push_back(openings[t]);
            }
            openings = kept_open;
            const int n_nested = static_cast<int>(nested_open.size());
            for (size_t t = 0; t < nested_open.size(); t++) {
                const Opening& o = nested_open[t];
                double pred[8], pred_side = 0.0;
                predicted_outer(o, cfg, pred, pred_side);
                // OCCLUSION CONTACTS (gate_v2_core.hpp nested_occlusion_bearing_only): the
                // sides on which the enclosing opening boundary is closer to this hole than
                // this gate OWN bar width, so the near opaque frame is already inside its
                // ring and that side of it is not observed.
                int occ = 0;
                if (cfg.nested_occlusion_bearing_only) {
                    const double tol = cfg.nested_cut_tol_frac * pred_side;
                    // ROUND 3. The enclosing opening is the KEPT opening this hole overlaps
                    // most, NOT one that strictly contains it. Requiring containment threw
                    // away precisely the cases the test exists for: when the far gate is cut
                    // by the near bar the two boundaries coincide there, so the hole's rect
                    // sits ON -- and after contour rounding often 1-2 px OUTSIDE -- the
                    // enclosing rect, the containment guard fired `continue`, and no contact
                    // was recorded. Measured on 0123 at 1920: every surviving trusted nested
                    // fit had a right-hand gap of 0.00-0.08 of its own bar width, i.e. was in
                    // hard contact, with an inner quad 12-39 % narrow and a -61..+48 deg yaw.
                    // A NEGATIVE gap (the hole overhangs the opening) is contact a fortiori.
                    int best = -1;
                    double best_ov = 0.0;
                    for (size_t u = 0; u < kept_open.size(); u++) {
                        const cv::Rect in = kept_open[u].rect & o.rect;
                        const double ov = static_cast<double>(in.width) *
                                          static_cast<double>(in.height);
                        if (ov > best_ov) { best_ov = ov; best = static_cast<int>(u); }
                    }
                    // at least half of this hole must lie in that opening for it to be the
                    // one this gate is seen through (area, so it is scale-free)
                    const double own = static_cast<double>(o.rect.width) *
                                       static_cast<double>(o.rect.height);
                    if (best >= 0 && own > 0.0 && best_ov >= 0.5 * own) {
                        const cv::Rect& kr = kept_open[static_cast<size_t>(best)].rect;
                        if (static_cast<double>(o.rect.x - kr.x) <= tol) occ |= 1;
                        if (static_cast<double>(o.rect.y - kr.y) <= tol) occ |= 2;
                        if (static_cast<double>(kr.x + kr.width -
                                                (o.rect.x + o.rect.width)) <= tol) occ |= 4;
                        if (static_cast<double>(kr.y + kr.height -
                                                (o.rect.y + o.rect.height)) <= tol) occ |= 8;
                    }
                }
                double cc[2];
                quad_centroid(pred, cc);
                const double grow = 1.0 + 2.0 * cfg.junk_keep_dilate_frac;
                double grown[8];
                quad_scale(pred, cc, grow, grown);
                cv::Mat foot, part, not_foot, seam;
                fill_poly(h, w, grown, 4, x, y, foot);
                cv::bitwise_and(comp, foot, part);
                if (static_cast<double>(cv::countNonZero(part)) < cfg.min_area_px) continue;
                cv::bitwise_not(foot, not_foot);
                cv::bitwise_and(comp, not_foot, seam);
                std::vector<std::string> tr;
                tr.push_back(
                    sfmt("comp %d: a gate seen THROUGH this component's opening", i));
                tr.push_back(o.why);
                tr.push_back(sfmt("nested: predicted outer side %.1f px; its pixels are removed "
                                  "from the enclosing candidate",
                                  pred_side));
                GateCandidate nc;
                if (!make_candidate(part, rect, &o, cfg, img_w, img_h, std::optional<int>(),
                                    seam, tr, nc))
                    continue;
                nc.opening_ok = std::optional<bool>(true);
                nc.occluded_sides = occ;
                if (occ) {
                    static const char* const kSide[4] = {"left", "top", "right", "bottom"};
                    std::string names;
                    for (int b = 0; b < 4; b++)
                        if (occ & (1 << b)) {
                            if (!names.empty()) names += ", ";
                            names += kSide[b];
                        }
                    nc.trace.push_back(sfmt(
                        "occluded: the near frame is within this gate own bar width "
                        "(%.1f px of its %.1f px outer side) of its opening on the %s -- that "
                        "side is not observed, so its yaw is unobservable and it is published "
                        "bearing-only",
                        cfg.nested_cut_tol_frac * pred_side, pred_side, names.c_str()));
                }
                cands.push_back(std::move(nc));
                nest_links.push_back(
                    std::make_pair(static_cast<int>(cands.size()) - 1, i));
                cv::Mat not_part, next_comp;               // py comp = comp & (~part)
                cv::bitwise_not(part, not_part);
                cv::bitwise_and(comp, not_part, next_comp);
                comp = next_comp;
            }
            area_px = cv::countNonZero(comp);
            _lcarve.stop();
            if (n_nested > 0 && static_cast<double>(area_px) < cfg.min_area_px) return;

            bool cut = false;
            if (openings.empty() && clipped) {
                openings = cut_openings(c, rect, filled, cfg, img_w, img_h);
                cut = !openings.empty();
            }

            std::vector<std::string> base;
            base.push_back(sfmt("comp %d: filled=%.0f ring=%d bbox=%dx%d aspect=%.2f clipped=%s",
                                i, filled, area_px, w, h, aspect, bool_str(clipped)));
            {
                std::string s = sfmt("openings=%d", static_cast<int>(openings.size()));
                if (cut) s += " (cut by frame)";
                if (n_nested > 0) s += sfmt(", %d nested gate(s) carved out", n_nested);
                base.push_back(s);
            }
            if (inside_of.has_value())
                base.push_back(sfmt("this component lies inside component %d's opening: a gate "
                                    "seen through another gate, exempt from the signage kill",
                                    *inside_of));

            // ---- the STACKED DOUBLE GATE, read off the RED ROW PROFILE ------------------
            // The fallback for a pair whose openings the mask has not ENCLOSED, so there are
            // not two holes to pair (0134_auto f1530: both gates' left bars are missing and
            // one 12x10 scrap is admitted). Decided HERE, before the no-opening / signage /
            // panel-print kills and before the aspect kill, because a blob two gates tall is
            // exactly what those stages are least able to judge -- and only when the opening
            // rule below cannot fire, so the better evidence always wins
            // (gate_v2_core.hpp SegmentConfig::stacked_pair_split).
            if (cfg.stacked_pair_split) {
                ProfTimer _pst(PV_SC_STACK);
                StackedPair sp_open;
                StackedRows sr;
                GateCandidate made[2];
                if (!find_stacked_pair(openings, rect, comp, cfg, sp_open) &&
                    find_stacked_rows(rect, comp, cfg, sr) &&
                    emit_stacked_rows(comp, rect, sr, cfg, img_w, img_h, base,
                                      sfmt("comp %d", i).c_str(), made)) {
                    for (int k = 0; k < 2; k++) {
                        cands.push_back(std::move(made[k]));
                        comp_cands[i].push_back(static_cast<int>(cands.size()) - 1);
                    }
                    // as the opening rule does: the parent's extent is covered on purpose
                    split_parents.push_back(rect);
                    return;
                }
            }

            // ---- no opening ------------------------------------------------------------
            if (openings.empty()) {
                ProfLap _lkill(PV_SC_KILL);
                double asp2 = 0.0, sol2 = 0.0;
                bool sign = is_signage(c, w, h, cfg, asp2, sol2);
                if (inside_of.has_value()) sign = false;   // an opaque near frame hides its ring
                if (!clipped && sign) {
                    if (want_rej) rejected.push_back(std::make_pair(
                        bbox4(x, y, x + w, y + h),
                        sfmt("signage: no hole, unclipped, aspect %.2f > %.2f AND solidity %.2f "
                             ">= %.2f",
                             asp2, cfg.signage_aspect_no_hole, sol2, cfg.signage_min_solidity)));
                    return;
                }
                // PRINTING ON A PANEL (proposal 4). A gate's opening is a hole in a ring and
                // the ring ends; a checker dot printed on the panel sits on red that runs on
                // in every direction. Killed HERE, before pipeline_v2 pays extract_corners
                // and an IPPE solve for it (31 % of all detections, 2.26 per frame). Only a
                // hole-less candidate is asked -- one with an admitted opening is exempt --
                // and only an unclipped one, because outside a clipped blob there is no
                // image to read.
                double print_red = 0.0;
                if (cfg.panel_print_kill && !clipped &&
                    panel_print_red(c, mask, cfg, print_red)) {
                    if (want_rej) rejected.push_back(std::make_pair(
                        bbox4(x, y, x + w, y + h),
                        sfmt("panel printing: no opening and red on all four sides at %.1f-%.1f "
                             "and %.1f-%.1f x its own square (worst side %.2f >= %.2f)",
                             cfg.panel_print_band1_start, cfg.panel_print_band1_end,
                             cfg.panel_print_band2_start, cfg.panel_print_band2_end, print_red,
                             cfg.panel_print_min_side_red)));
                    return;
                }
                _lkill.stop();
                base.push_back(
                    sfmt("no opening: aspect %.2f, solidity %.2f -> kept", asp2, sol2));
                std::vector<std::string> tr = base;
                tr.push_back("kept without an opening");
                GateCandidate cand;
                if (!make_candidate(comp, rect, nullptr, cfg, img_w, img_h, std::optional<int>(),
                                    cv::Mat(), tr, cand)) {
                    if (want_rej) rejected.push_back(
                        std::make_pair(bbox4(x, y, x + w, y + h), std::string("empty_after_mask")));
                    return;
                }
                cand.opening_ok = resolve_opening_ok(cand, false, cfg);
                cand.trace.push_back(sfmt("opening_ok=%s (est_side=%.1f px)",
                                          opt_bool_str(cand.opening_ok),
                                          cand.est_outer_side_px));
                cands.push_back(std::move(cand));
                comp_cands[i].push_back(static_cast<int>(cands.size()) - 1);
                return;
            }

            // A blob WITH an opening is never aspect-killed below max_aspect_with_hole.
            if (aspect > cfg.max_aspect_with_hole) {
                if (want_rej) rejected.push_back(std::make_pair(
                    bbox4(x, y, x + w, y + h),
                    sfmt("aspect %.2f > %.2f with %d opening(s)", aspect, cfg.max_aspect_with_hole,
                         static_cast<int>(openings.size()))));
                return;
            }

            // ---- the STACKED DOUBLE GATE --------------------------------------------------
            // Before `split_component`, because this IS the two-opening case the geometry has
            // an answer for: two square openings in the same columns, one outer side apart,
            // with the two frames' shared bars between them. split_component would divide the
            // ring by nearest-opening and hand the corner stage two CARVED parts, which the
            // strong restore and the verdict both discount; here each half is a WHOLE gate
            // with its own opening (gate_v2_core.hpp SegmentConfig::stacked_pair_split).
            if (cfg.stacked_pair_split) {
                ProfTimer _pst(PV_SC_STACK);
                StackedPair sp;
                GateCandidate made[2];
                if (find_stacked_pair(openings, rect, comp, cfg, sp) &&
                    emit_stacked_pair(comp, rect, openings, sp, cfg, img_w, img_h, base,
                                      sfmt("comp %d", i).c_str(), made)) {
                    for (int k = 0; k < 2; k++) {
                        cands.push_back(std::move(made[k]));
                        comp_cands[i].push_back(static_cast<int>(cands.size()) - 1);
                    }
                    // The shipping mask has this component whole, and no candidate is at its
                    // extent any more -- deliberately. Say so, or the strong restore puts the
                    // two-gate blob straight back (gate_v2_core.hpp strong_restore).
                    split_parents.push_back(rect);
                    return;
                }
            }

            // ---- two or more openings: one merged component, several gates -------------
            if (openings.size() >= 2) {
                ProfTimer _psp(PV_SC_SPLIT);
                const cv::Mat label = split_component(comp, rect, openings, pool_.get());
                // (2026-11-21) each opening's share is cut and made on its own (it reads `label`, `comp`, `base` and its own
                // opening only), on the pool when there are several; kept by index and appended in opening order, so the
                // candidates, comp_cands and rejections are the serial loop's
                struct Share {
                    bool made = false, small = false;
                    GateCandidate cand;
                };
                std::vector<Share> shares(openings.size());
                // Each share is handed to make_candidate as its own pixels' box grown by 1 px (within the component's box), not
                // the whole box: make_candidate reads its part only where it is set and its seam only in the 3 x 3 neighbourhood
                // of the part's boundary points, so the box with a 1 px margin (or the component's edge, where the whole-box seam
                // was clipped too) gives the same contour, bbox, seam drops and mask -- its contour trace and copies cost its own
                // area, not the blob's. part = (label == idx), seam = comp & (label != idx), as before, by OpenCV's SIMD compares.
                const auto share = [&](int li) {
                    const size_t idx = static_cast<size_t>(li);
                    cv::Mat eq;
                    cv::compare(label, cv::Scalar(li), eq, cv::CMP_EQ);   // py part = (label == idx)
                    const int n_part = cv::countNonZero(eq);
                    if (n_part == 0) return;                       // py: if not part.any()
                    const cv::Rect b = cv::boundingRect(eq);
                    const int sx0 = std::max(b.x - 1, 0), sy0 = std::max(b.y - 1, 0);
                    const int sx1 = std::min(b.x + b.width, w - 1), sy1 = std::min(b.y + b.height, h - 1);
                    const cv::Rect box(sx0, sy0, sx1 - sx0 + 1, sy1 - sy0 + 1);
                    const cv::Rect sub(x + box.x, y + box.y, box.width, box.height);
                    const cv::Mat part = eq(box);
                    cv::Mat ne, seam;
                    cv::compare(label(box), cv::Scalar(li), ne, cv::CMP_NE);
                    cv::bitwise_and(comp(box), ne, seam);          // py seam = comp & (label != idx)
                    std::vector<std::string> tr = base;
                    tr.push_back(sfmt("split %d/%d off component %d (%s)", li + 1,
                                      static_cast<int>(openings.size()), i,
                                      openings[idx].why.c_str()));
                    Share& sh = shares[idx];
                    if (!make_candidate(part, sub, &openings[idx], cfg, img_w, img_h,
                                        std::optional<int>(i), seam, tr, sh.cand))
                        return;
                    sh.made = true;
                    if (sh.cand.area_px < cfg.min_area_px) {
                        sh.small = true;
                        return;
                    }
                    sh.cand.opening_ok = resolve_opening_ok(sh.cand, true, cfg);
                    sh.cand.trace.push_back(sfmt("opening_ok=%s (est_side=%.1f px)",
                                                 opt_bool_str(sh.cand.opening_ok),
                                                 sh.cand.est_outer_side_px));
                };
                WorkPool* const sp_pool = pool_.get();
                if (sp_pool != nullptr && sp_pool->threads() > 1 && static_cast<long>(w) * h >= 65536)
                    sp_pool->run(static_cast<int>(openings.size()), share);
                else
                    for (int li = 0; li < static_cast<int>(openings.size()); li++) share(li);
                for (size_t idx = 0; idx < shares.size(); idx++) {
                    Share& sh = shares[idx];
                    if (!sh.made) continue;
                    if (sh.small) {
                        if (want_rej) rejected.push_back(std::make_pair(
                            bbox4(sh.cand.bbox[0], sh.cand.bbox[1], sh.cand.bbox[2], sh.cand.bbox[3]),
                            std::string("split share < min_area_px")));
                        continue;
                    }
                    cands.push_back(std::move(sh.cand));
                    comp_cands[i].push_back(static_cast<int>(cands.size()) - 1);
                }
                return;
            }

            // ---- exactly one opening: check for junk welded onto the gate ---------------
            const Opening& o = openings[0];
            double pred[8], pred_side = 0.0;
            predicted_outer(o, cfg, pred, pred_side);
            double px0 = pred[0], px1 = pred[0], py0 = pred[1], py1 = pred[1];
            for (int t = 1; t < 4; t++) {
                px0 = std::min(px0, pred[2 * t]);
                px1 = std::max(px1, pred[2 * t]);
                py0 = std::min(py0, pred[2 * t + 1]);
                py1 = std::max(py1, pred[2 * t + 1]);
            }
            const double band = cfg.band_tol * pred_side;
            const double over = std::max(
                std::max(px0 - static_cast<double>(x), py0 - static_cast<double>(y)),
                std::max(static_cast<double>(x + w - 1) - px1,
                         static_cast<double>(y + h - 1) - py1));
            cv::Mat part = comp, seam;
            bool junk = false;
            std::vector<std::string> tr = base;
            tr.push_back(sfmt("predicted outer side %.1f px from opening %dx%d (%s)", pred_side,
                              o.rect.width, o.rect.height, o.why.c_str()));
            if (o.cut) {
                // NEVER band-limit against a frame-cut opening: its quad is fitted to the
                // TRUNCATED region, so the prediction is a fraction of the real gate (py :1313).
                tr.push_back("no band-limit: the opening is cut by the frame, so the predicted "
                             "square is fitted to a truncated quad and underestimates the gate");
            } else if (cfg.partial_opening_no_cut && !square_ish(o.rect, cfg) &&
                       square_ish(rect, cfg)) {
                // ROUND 6 -- THE SAME REASON AS o.cut, A DIFFERENT CUTTER.
                // A gate's opening is a 1.4986 m SQUARE, so its image is square at every
                // viewpoint this detector accepts. An admitted opening whose own bbox is NOT
                // square within band_tol is therefore a PARTIAL view of the hole, and the
                // commonest cause is the one this whole investigation is about: a far gate
                // standing in this gate's opening is RED, so it is not part of the non-red
                // hole and is carved out of it, leaving the fragment beside it as "the
                // opening" (0125 f504: 122x67 of a 117x117 opening). predicted_outer fits a
                // square to the fragment and underestimates the outer side by the same factor.
                //
                // The component itself settles it: it is square within band_tol, i.e. it is
                // ONE GATE'S OUTLINE with nothing welded on -- the union of what the band
                // limit would cut apart is the square the gate's real opening predicts, and
                // neither half alone is. So there is nothing to cut, and cutting would hand
                // the corner stage a top half and a bottom half of one gate.
                tr.push_back(sfmt("no band-limit: opening %dx%d is not square (%.2f > 1+%.2f) "
                                  "while the component %dx%d is (%.2f), so the opening is a "
                                  "partial view of this gate's own hole -- something seen "
                                  "through it was carved out -- and the predicted square "
                                  "underestimates the gate",
                                  o.rect.width, o.rect.height, rect_aspect(o.rect), cfg.band_tol,
                                  rect.width, rect.height, rect_aspect(rect)));
            } else if (over > band && over > cfg.junk_min_excess_px) {
                // MERGED JUNK: the component runs well past the square its own opening
                // predicts. Nothing is deleted; the candidate survives, flagged (py :1317-1345).
                ProfTimer _pj(PV_SC_JUNK);
                const double grow = 1.0 + 2.0 * cfg.junk_keep_dilate_frac;
                double cc[2];
                quad_centroid(pred, cc);
                double keep_poly[8];
                quad_scale(pred, cc, grow, keep_poly);
                cv::Mat keepm, not_keep, part2, seam2;
                fill_poly(h, w, keep_poly, 4, x, y, keepm);
                cv::bitwise_and(comp, keepm, part2);
                cv::bitwise_not(keepm, not_keep);
                cv::bitwise_and(comp, not_keep, seam2);
                part = part2;
                seam = seam2;
                junk = true;
                tr.push_back(sfmt("merged_junk: bbox overhangs prediction by %.1f px (band %.1f "
                                  "px); ring cut to the predicted square x%.2f",
                                  over, band, grow));
            }
            GateCandidate cand;
            if (!make_candidate(part, rect, &o, cfg, img_w, img_h, std::optional<int>(), seam,
                                tr, cand)) {
                if (want_rej) rejected.push_back(std::make_pair(bbox4(x, y, x + w, y + h),
                                                  std::string("empty_after_band_limit")));
                return;
            }
            if (junk) {
                const size_t n_free = cand.outer_pts.size();
                Pts2f kept;
                if (n_free > 0) {
                    std::vector<double> d(n_free);
                    dist_to_quad_perimeter(cand.outer_pts, pred, d.data());
                    kept.reserve(n_free);
                    for (size_t t = 0; t < n_free; t++)
                        if (d[t] <= band) kept.push_back(cand.outer_pts[t]);
                }
                cand.outer_pts = std::move(kept);
                cand.merged_junk = true;
                cand.trace.push_back(sfmt("band-limited outer: %d of %d free points kept",
                                          static_cast<int>(cand.outer_pts.size()),
                                          static_cast<int>(n_free)));
            }
            cand.opening_ok = resolve_opening_ok(cand, true, cfg);
            cand.trace.push_back(sfmt("opening_ok=%s (est_side=%.1f px)",
                                      opt_bool_str(cand.opening_ok), cand.est_outer_side_px));
            cands.push_back(std::move(cand));
            comp_cands[i].push_back(static_cast<int>(cands.size()) - 1);
            if (junk) {
                // THE REMAINDER IS NOT RUBBISH: the discarded material is emitted as its own
                // candidate(s), by the same rules a no-opening component gets (py :1350-1382).
                ProfTimer _pj(PV_SC_JUNK);
                const std::vector<Remainder> parts = remainder_parts(seam, cfg);
                for (size_t t = 0; t < parts.size(); t++) {
                    const int x2 = parts[t].rect.x, y2 = parts[t].rect.y;
                    const int w2 = parts[t].rect.width, h2 = parts[t].rect.height;
                    const bool clip2 =
                        (static_cast<double>(x + x2) <= m || static_cast<double>(y + y2) <= m ||
                         static_cast<double>(x + x2 + w2 - 1) >=
                             static_cast<double>(img_w) - 1.0 - m ||
                         static_cast<double>(y + y2 + h2 - 1) >=
                             static_cast<double>(img_h) - 1.0 - m);
                    std::vector<std::vector<cv::Point> > cs2;
                    // traced inside the piece's own box, offset back: the same points as on the whole mask
                    cv::findContours(parts[t].mask(parts[t].rect), cs2, cv::RETR_EXTERNAL,
                                     cv::CHAIN_APPROX_SIMPLE, parts[t].rect.tl());
                    if (cs2.empty()) continue;
                    size_t bi = 0;
                    double ba = cv::contourArea(cs2[0]);
                    for (size_t u = 1; u < cs2.size(); u++) {
                        const double a2 = cv::contourArea(cs2[u]);
                        if (a2 > ba) {
                            ba = a2;
                            bi = u;
                        }
                    }
                    double asp2 = 0.0, sol2 = 0.0;
                    const bool sign2 = is_signage(cs2[bi], w2, h2, cfg, asp2, sol2);
                    if (!clip2 && sign2) {
                        if (want_rej) rejected.push_back(std::make_pair(
                            bbox4(x + x2, y + y2, x + x2 + w2, y + y2 + h2),
                            sfmt("band-limit remainder: signage aspect %.2f, solidity %.2f", asp2,
                                 sol2)));
                        continue;
                    }
                    std::vector<std::string> tr2 = base;
                    tr2.push_back(parts[t].note);
                    GateCandidate rc;
                    // py seam=part: the gate's own share is the sibling of this remainder.
                    if (!make_candidate(parts[t].mask, rect, nullptr, cfg, img_w, img_h,
                                        std::optional<int>(i), part, tr2, rc))
                        continue;
                    rc.opening_ok = resolve_opening_ok(rc, false, cfg);
                    rc.trace.push_back(sfmt("opening_ok=%s (est_side=%.1f px)",
                                            opt_bool_str(rc.opening_ok), rc.est_outer_side_px));
                    cands.push_back(std::move(rc));
                    comp_cands[i].push_back(static_cast<int>(cands.size()) - 1);
                }
            }
        };
        {
            // the loop's wall, and its longest single component (the pool's critical path)
            const ProfWall _pwc(PV_W_SCCOMPS);
            std::vector<double> cw(prof_on ? static_cast<size_t>(n_contours) : 0, 0.0);
            const auto timed = [&](const CompTop& top, CompOut& out) {
                if (cw.empty()) return body(top, out);
                const auto t0 = std::chrono::steady_clock::now();
                body(top, out);
                cw[static_cast<size_t>(top.i)] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            };
            if (hook != nullptr) {
                CompJobs jobs;
                jobs.n = static_cast<int>(work.size());
                jobs.size = [&work](int k) { return static_cast<long>(work[static_cast<size_t>(k)].rect.area()); };
                jobs.run = [&](int k) {
                    const CompTop& t = work[static_cast<size_t>(k)];
                    timed(t, outs[static_cast<size_t>(t.i)]);
                };
                (*hook)(jobs);
            } else {
                run_components(pool_.get(), work, outs, timed);
            }
            if (!cw.empty()) prof[PV_W_SCMAXC] += *std::max_element(cw.begin(), cw.end());
        }
        for (int i = 0; i < n_contours; i++) {           // the merge, in contour order
            CompOut& o = outs[static_cast<size_t>(i)];
            const int off = static_cast<int>(cands.size());
            for (size_t t = 0; t < o.rejected.size(); t++) rejected.push_back(std::move(o.rejected[t]));
            for (size_t t = 0; t < o.cands.size(); t++) cands.push_back(std::move(o.cands[t]));
            for (std::map<int, std::vector<int> >::const_iterator it = o.comp_cands.begin();
                 it != o.comp_cands.end(); ++it) {
                std::vector<int>& dst = comp_cands[it->first];
                for (size_t t = 0; t < it->second.size(); t++) dst.push_back(it->second[t] + off);
            }
            for (size_t t = 0; t < o.nest_links.size(); t++)
                nest_links.push_back(std::make_pair(o.nest_links[t].first + off, o.nest_links[t].second));
            split_parents.insert(split_parents.end(), o.split_parents.begin(), o.split_parents.end());
        }
    }

    // The grow may ADD a candidate, it may never REMOVE one: the shipping mask own
    // components, where the grown mask has nothing at their extent (gate_v2_core.hpp
    // SegmentConfig::strong_restore). Placed here, after every component of the grown
    // mask has had its say and before the area sort, so a restored candidate takes its
    // place in the one ordering every stage after this depends on.
    if (cfg.strong_restore) {
        ProfTimer _prs(PV_SC_RESTORE);
        const ProfWall _pwr(PV_W_SCREST);
        restore_strong_components(strong, *sc, cfg, img_w, img_h, m, split_parents, cands, rejected,
                                  want_rej, pool_.get(), restore_share_);
    }
    ProfTimer _ppost(PV_SC_POST);

    // A component that is itself nested inside another's opening, but was not carved out of it
    // (RETR_CCOMP already handed it over at level 0), is linked here (py :1385-1395).
    // std::map iterates ascending by contour index, which is the dict's insertion order.
    for (std::map<int, std::vector<int> >::const_iterator it = comp_cands.begin();
         it != comp_cands.end(); ++it) {
        const std::vector<int>& lst = it->second;
        if (lst.empty()) continue;
        const cv::Rect r = cv::boundingRect(contours[static_cast<size_t>(it->first)]);
        std::optional<int> parent;
        for (size_t t = 0; t < hole_rects.size(); t++)
            if (hole_rects[t].second != it->first &&
                rect_strictly_inside(r, hole_rects[t].first, 1)) {
                parent = hole_rects[t].second;
                break;
            }
        if (parent.has_value()) {
            int best = lst[0];                             // py max(...): the FIRST maximum
            for (size_t t = 1; t < lst.size(); t++)
                if (cands[static_cast<size_t>(lst[t])].area_px >
                    cands[static_cast<size_t>(best)].area_px)
                    best = lst[t];
            nest_links.push_back(std::make_pair(best, *parent));
        }
    }

    // py: cands.sort(key=lambda c: -c.area_px) -- Python's sort is STABLE.
    const size_t n_cands = cands.size();
    std::vector<int> order(n_cands);
    for (size_t t = 0; t < n_cands; t++) order[t] = static_cast<int>(t);
    std::stable_sort(order.begin(), order.end(), [&cands](int a, int b) {
        return cands[static_cast<size_t>(a)].area_px > cands[static_cast<size_t>(b)].area_px;
    });
    std::vector<int> newpos(n_cands, 0);                   // old index -> sorted index
    for (size_t p = 0; p < n_cands; p++) newpos[static_cast<size_t>(order[p])] = static_cast<int>(p);
    std::vector<GateCandidate> out;
    out.reserve(n_cands);
    for (size_t p = 0; p < n_cands; p++)
        out.push_back(std::move(cands[static_cast<size_t>(order[p])]));
    for (size_t p = 0; p < n_cands; p++) out[p].cid = static_cast<int>(p);

    // `nested_in` is a cid, so it can only be filled once the cids exist (py :1401-1405).
    for (size_t t = 0; t < nest_links.size(); t++) {
        std::map<int, std::vector<int> >::const_iterator it = comp_cands.find(nest_links[t].second);
        if (it == comp_cands.end() || it->second.empty()) continue;   // py: owners or []
        const std::vector<int>& owners = it->second;
        int best = owners[0];
        for (size_t u = 1; u < owners.size(); u++)
            if (out[static_cast<size_t>(newpos[static_cast<size_t>(owners[u])])].area_px >
                out[static_cast<size_t>(newpos[static_cast<size_t>(best)])].area_px)
                best = owners[u];
        out[static_cast<size_t>(newpos[static_cast<size_t>(nest_links[t].first)])].nested_in =
            out[static_cast<size_t>(newpos[static_cast<size_t>(best)])].cid;
    }

    // Finally the purely geometric reading of the same relation: A is nested in B when A's
    // extent lies inside B's OPENING. Only fills gaps; never overrides a link already made
    // (py :1406-1425).
    std::vector<int> holed;
    for (size_t p = 0; p < n_cands; p++)
        if (out[p].hole_pts.has_value() && !out[p].hole_pts->empty())
            holed.push_back(static_cast<int>(p));

    // ---- ROUND 4: the occlusion test's SECOND call site -------------------------------
    // The rule of gate_v2_core.hpp (nested_occlusion_bearing_only) is a fact about the world
    // -- an opaque near frame hides one side of a gate behind it -- so it cannot depend on
    // whether the two gates happened to merge into one mask component. The nested-emit loop
    // above only sees the merged case; when the far gate is its own top-level component it
    // reaches this geometric pass instead, and until now nothing asked whether it was cut.
    // Measured on 0127 f643: a fit at 16.6 m against an inner-hole alias of 15.1 m, its
    // opening 0.06 of its own bar width from the enclosing opening's edge -- hard contact,
    // published with a trusted pose.
    //
    // This block only SETS occluded_sides; it never creates or changes a nested_in link, so
    // every existing consumer of that field sees exactly what it saw before. Nesting is
    // recognised here by majority overlap (at least half of this candidate's extent inside
    // the opening -- an area ratio, scale free) rather than by strict containment, because a
    // gate in contact with the opening's edge is precisely the one strict containment
    // rejects. The gaps are measured from this gate's OWN opening when it has one, and the
    // bound is its OWN bar width, (1 - concentric_k)/2 of its own predicted outer side.
    if (cfg.nested_occlusion_bearing_only) {
        for (size_t p = 0; p < n_cands; p++) {
            GateCandidate& a = out[p];
            if (a.occluded_sides != 0) continue;              // the emit loop already said so
            const cv::Rect ar(a.bbox[0], a.bbox[1], a.bbox[2] - a.bbox[0],
                              a.bbox[3] - a.bbox[1]);
            const double own = static_cast<double>(ar.width) * static_cast<double>(ar.height);
            if (own <= 0.0) continue;
            // this gate's own opening, when it has one; else its whole extent
            cv::Rect mine = ar;
            if (a.hole_pts.has_value() && !a.hole_pts->empty()) {
                const Pts2f& mp = *a.hole_pts;
                float x1 = mp[0].x, y1 = mp[0].y, x2 = mp[0].x, y2 = mp[0].y;
                for (size_t v = 1; v < mp.size(); v++) {
                    x1 = std::min(x1, mp[v].x); x2 = std::max(x2, mp[v].x);
                    y1 = std::min(y1, mp[v].y); y2 = std::max(y2, mp[v].y);
                }
                mine = cv::Rect(static_cast<int>(x1), static_cast<int>(y1),
                                static_cast<int>(x2 - x1) + 1, static_cast<int>(y2 - y1) + 1);
            }
            const double tol = cfg.nested_cut_tol_frac * a.est_outer_side_px;
            if (!(tol > 0.0)) continue;
            int best = -1;
            double best_ov = 0.0;
            for (size_t u = 0; u < holed.size(); u++) {
                const size_t q = static_cast<size_t>(holed[u]);
                if (q == p) continue;
                if (out[q].area_px <= a.area_px) continue;    // the ENCLOSING gate is nearer
                const Pts2f& hp = *out[q].hole_pts;
                float hx1 = hp[0].x, hy1 = hp[0].y, hx2 = hp[0].x, hy2 = hp[0].y;
                for (size_t v = 1; v < hp.size(); v++) {
                    hx1 = std::min(hx1, hp[v].x); hx2 = std::max(hx2, hp[v].x);
                    hy1 = std::min(hy1, hp[v].y); hy2 = std::max(hy2, hp[v].y);
                }
                const cv::Rect hr(static_cast<int>(hx1), static_cast<int>(hy1),
                                  static_cast<int>(hx2 - hx1) + 1,
                                  static_cast<int>(hy2 - hy1) + 1);
                const cv::Rect in = hr & ar;
                const double ov = static_cast<double>(in.width) * static_cast<double>(in.height);
                if (ov >= 0.5 * own && ov > best_ov) { best_ov = ov; best = static_cast<int>(q); }
            }
            if (best < 0) continue;
            const Pts2f& hp = *out[static_cast<size_t>(best)].hole_pts;
            float hx1 = hp[0].x, hy1 = hp[0].y, hx2 = hp[0].x, hy2 = hp[0].y;
            for (size_t v = 1; v < hp.size(); v++) {
                hx1 = std::min(hx1, hp[v].x); hx2 = std::max(hx2, hp[v].x);
                hy1 = std::min(hy1, hp[v].y); hy2 = std::max(hy2, hp[v].y);
            }
            int occ = 0;
            if (static_cast<double>(mine.x) - static_cast<double>(hx1) <= tol) occ |= 1;
            if (static_cast<double>(mine.y) - static_cast<double>(hy1) <= tol) occ |= 2;
            if (static_cast<double>(hx2) - static_cast<double>(mine.x + mine.width) <= tol)
                occ |= 4;
            if (static_cast<double>(hy2) - static_cast<double>(mine.y + mine.height) <= tol)
                occ |= 8;
            if (!occ) continue;
            a.occluded_sides = occ;
            a.trace.push_back(sfmt(
                "occluded: it stands in candidate %d's opening and its own opening comes "
                "within its own bar width (%.1f px) of that opening's edge -- a side of it is "
                "behind the near frame, so its yaw is unobservable and it is published "
                "bearing-only",
                out[static_cast<size_t>(best)].cid, tol));
        }
    }

    for (size_t p = 0; p < n_cands; p++) {
        GateCandidate& a = out[p];
        if (a.nested_in.has_value()) continue;
        for (size_t u = 0; u < holed.size(); u++) {
            const size_t q = static_cast<size_t>(holed[u]);
            if (q == p) continue;
            const Pts2f& hp = *out[q].hole_pts;
            float hx1 = hp[0].x, hy1 = hp[0].y, hx2 = hp[0].x, hy2 = hp[0].y;
            for (size_t v = 1; v < hp.size(); v++) {
                hx1 = std::min(hx1, hp[v].x);
                hx2 = std::max(hx2, hp[v].x);
                hy1 = std::min(hy1, hp[v].y);
                hy2 = std::max(hy2, hp[v].y);
            }
            const cv::Rect hr(static_cast<int>(hx1), static_cast<int>(hy1),
                              static_cast<int>(hx2 - hx1) + 1, static_cast<int>(hy2 - hy1) + 1);
            const cv::Rect ar(a.bbox[0], a.bbox[1], a.bbox[2] - a.bbox[0],
                              a.bbox[3] - a.bbox[1]);
            if (rect_strictly_inside(ar, hr, 1)) {
                a.nested_in = out[q].cid;
                a.trace.push_back(
                    sfmt("nested_in=%d (its extent lies inside that gate's opening)", out[q].cid));
                break;
            }
        }
    }

    if (debug != nullptr) {
        debug->strong_mask = strong;
        debug->mask = mask;
        cv::connectedComponents(mask, debug->labels, 8, CV_32S);
        debug->rejected = std::move(rejected);
    }
    return out;
}

bool contours_from_gpu_comps(const gpu::MaskComps& mc, WorkPool* pool, std::vector<std::vector<cv::Point> >& contours,
                             std::vector<cv::Vec4i>& hier, std::vector<cv::Rect>& small_rect) {
    bool ok = false, s_ok = false;
    std::vector<std::vector<cv::Point> > sc;
    std::vector<cv::Vec4i> sh;
    contours_from_gpu(&mc, nullptr, pool, contours, hier, small_rect, ok, sc, sh, s_ok);
    return ok;
}

int seg_raster_selfcheck(int n, unsigned seed) {
    // A small LCG, so the cases do not depend on <random>'s distributions between libraries.
    unsigned st = seed * 2654435761u + 1u;
    const auto rnd = [&st](int lo, int hi) {       // [lo, hi]
        st = st * 1664525u + 1013904223u;
        return lo + static_cast<int>((st >> 8) % static_cast<unsigned>(hi - lo + 1));
    };
    int bad = 0;
    for (int k = 0; k < n; k++) {
        const int H = rnd(2, 160), W = rnd(2, 160), ox = rnd(-50, 400), oy = rnd(-50, 400);
        cv::Mat red(H, W, CV_8U);
        const int dens = rnd(0, 100);
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++) red.at<uint8_t>(y, x) = rnd(0, 99) < dens ? 255 : 0;
        // convex, concave, self-crossing, degenerate and off-canvas quads, at sub-pixel and
        // exactly-half (the half-to-even rounding) coordinates
        double hi[8], lo[8];
        for (int i = 0; i < 8; i++) {
            const int span = (i % 2 == 0) ? W : H, org = (i % 2 == 0) ? ox : oy;
            hi[i] = org + rnd(-span / 2, span + span / 2) + 0.5 * rnd(0, 2) + 0.01 * rnd(0, 99);
            lo[i] = org + rnd(-span / 2, span + span / 2) + 0.5 * rnd(0, 2);
        }
        if (rnd(0, 4) == 0)
            for (int i = 0; i < 8; i++) lo[i] = hi[i] + 0.25 * (hi[(i + 2) % 8] - hi[i]);
        cv::Mat f_hi, f_lo, not_lo, band, hit;
        fill_poly(H, W, hi, 4, ox, oy, f_hi);
        fill_poly(H, W, lo, 4, ox, oy, f_lo);
        cv::bitwise_not(f_lo, not_lo);
        cv::bitwise_and(f_hi, not_lo, band);
        cv::bitwise_and(red, band, hit);
        const int ref_b = cv::countNonZero(band), ref_bh = cv::countNonZero(hit);
        cv::bitwise_and(red, f_hi, hit);
        const int ref_p = cv::countNonZero(f_hi), ref_ph = cv::countNonZero(hit);
        cv::Mat canvas = zero_canvas(H, W);
        int nb = -1, nbh = -1, np = -1, nph = -1;
        band_counts(canvas, red, hi, lo, ox, oy, nb, nbh);
        poly_counts(canvas, red, hi, ox, oy, np, nph);
        if (nb != ref_b || nbh != ref_bh || np != ref_p || nph != ref_ph) bad++;
        if (cv::countNonZero(canvas) != 0) bad++;            // left zero for the next call
    }
    return bad;
}

void v3_chroma_params(const SegmentConfig& cfg, gpu::ChromaParams& cp) {
    const ChromaLaw law(cfg);
    cp.dom_margin = cfg.hyst_dom_margin;
    cp.min_r = cfg.hyst_min_r;
    cp.num = static_cast<int>(py_round(100.0 * cfg.hyst_chroma_min));
    cp.rmin = law.rmin;
    cp.tanh_hue = law.tanh_;
    cp.k2 = law.k2;
    cp.a = law.a;
    cp.b2 = law.b2;
    cp.s3 = law.s3;
    cp.lut = law.lut;
}

cv::Mat v3_chroma_new(const cv::Mat& img_bgr, const cv::Mat& strong, const SegmentConfig& cfg,
                      WorkPool* pool, int step) {
    const ChromaLaw law(cfg);
    // the flown weak test (hyst_weak3_ref): a pixel it already passes is not NEW to the mask
    const int num = static_cast<int>(py_round(100.0 * cfg.hyst_chroma_min));
    const int dm = cfg.hyst_dom_margin, mr = cfg.hyst_min_r;
    const int sp = std::max(1, step);
    // v3_cuda: the same test on the GPU (cuda/mask_cuda.hpp chroma_new: the law's floats in the CPU's order, no
    // fused multiply-add, so the same bytes) when built, present and allowed; any refusal runs the CPU below
    if (dense_gpu() && (sp == 1 || sp == 2)) {
        gpu::ChromaParams cp;
        v3_chroma_params(cfg, cp);
        cv::Mat g;
        if (gpu::chroma_new(img_bgr, strong, cp, sp, g)) return g;
    }
    cv::Mat out((img_bgr.rows + sp - 1) / sp, (img_bgr.cols + sp - 1) / sp, CV_8U);
    auto rows = [&](int r0, int r1) {           // output rows
        for (int yo = r0; yo < r1; yo++) {
            const int y = yo * sp;
            const uint8_t* p = img_bgr.ptr<uint8_t>(y);
            const uint8_t* e = strong.ptr<uint8_t>(y);
            uint8_t* o = out.ptr<uint8_t>(yo);
            for (int xo = 0; xo < out.cols; xo++) {
                const int x = xo * sp;
                const uint8_t* q = p + 3 * x;
                const int mx = q[1] > q[0] ? q[1] : q[0];
                uint8_t v = 0;
                // R <= max(G, B) in bytes is R <= max(G, B) after the (non-decreasing) tone LUT:
                // the chroma law's first test fails, and this is most pixels
                if (q[2] > mx && !e[x]) {
                    const int dom8 = q[2] - mx;
                    const bool flown = dom8 > dm - 1 && q[2] > mr - 1 && 100 * dom8 - num * q[2] >= 0;
                    if (!flown && law(q)) v = 255;
                }
                o[xo] = v;
            }
        }
    };
    const int H = out.rows;
    if (pool && pool->threads() > 1 && H >= 128) {
        const int nb = pool->threads(), per = (H + nb - 1) / nb;
        pool->run(nb, [&](int k) { rows(k * per, std::min(H, (k + 1) * per)); });
    } else {
        rows(0, H);
    }
    return out;
}

}  // namespace gv2
