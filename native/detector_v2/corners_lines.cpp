// flight_client/gate_corners_v2.py :548-1027 -- the FREE-BOUNDARY LINE METHOD, plus the two
// line primitives the rest of the module shares (_fit_line_tls, _line_intersect) and the
// numpy/CPython reductions the port needs bit-exactly.
//
// Ordered boundary points -> contiguous runs -> approxPolyDP segments -> TLS lines -> up to
// four edges (outer rail and opening rail) -> adjacent-pair intersections. Lines are fitted in
// the IDEAL image and the intersection is redistorted (D-20).
//
// Every reduction goes through npc:: where numpy's order matters, and each comment cites the
// "py:" line being reproduced.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include <opencv2/imgproc.hpp>

#include "../detector/npcompat.hpp"
#include "corners_internal.hpp"

namespace gv2 {
namespace cx {

namespace {

const double kNaN = std::numeric_limits<double>::quiet_NaN();
const double kInf = std::numeric_limits<double>::infinity();

// math.degrees: CPython multiplies by a PRECOMPUTED 180/pi.
inline double py_degrees(double rad) {
    static const double k = 180.0 / 3.141592653589793115997963468544185161590576171875;
    return rad * k;
}

// np.linalg.norm of a 2-vector difference (BLAS ddot, n=2)
inline double norm_d(const cv::Point2d& a, const cv::Point2d& b) {
    return npc::norm2(a.x - b.x, a.y - b.y);
}

// numpy's `@` for two 1-D 2-vectors (BLAS ddot, n = 2 -> the m = n % 5 loop, left to right)
inline double dot_d(const cv::Point2d& a, const cv::Point2d& b) {
    return npc::dot2(a.x, a.y, b.x, b.y);
}

// LAPACK dlaev2: the eigenvalues (rt1 the larger in absolute value) and the eigenvector
// (cs1, sn1) belonging to rt1, of the symmetric [[a, b], [b, c]]. Reproduced literally from
// the netlib Fortran so that np.linalg.eigh's 2x2 answer comes out bit for bit: for n = 2,
// dsyevd's dsytrd is a no-op (tau = 0), dstedc falls through to dsteqr, and dsteqr's 2x2
// block is exactly one dlaev2 plus one dlasr, then an ascending selection sort.
void dlaev2(double a, double b, double c, double& rt1, double& rt2, double& cs1, double& sn1) {
    const double sm = a + c;
    const double df = a - c;
    const double adf = std::fabs(df);
    const double tb = b + b;
    const double ab = std::fabs(tb);
    double acmx, acmn;
    if (std::fabs(a) > std::fabs(c)) {
        acmx = a;
        acmn = c;
    } else {
        acmx = c;
        acmn = a;
    }
    double rt;
    if (adf > ab) {
        const double q = ab / adf;
        rt = adf * std::sqrt(1.0 + q * q);
    } else if (adf < ab) {
        const double q = adf / ab;
        rt = ab * std::sqrt(1.0 + q * q);
    } else {
        rt = ab * std::sqrt(2.0);
    }
    int sgn1;
    if (sm < 0.0) {
        rt1 = 0.5 * (sm - rt);
        sgn1 = -1;
        rt2 = (acmx / rt1) * acmn - (b / rt1) * b;
    } else if (sm > 0.0) {
        rt1 = 0.5 * (sm + rt);
        sgn1 = 1;
        rt2 = (acmx / rt1) * acmn - (b / rt1) * b;
    } else {
        rt1 = 0.5 * rt;
        rt2 = -0.5 * rt;
        sgn1 = 1;
    }
    int sgn2;
    double cs;
    if (df >= 0.0) {
        cs = df + rt;
        sgn2 = 1;
    } else {
        cs = df - rt;
        sgn2 = -1;
    }
    const double acs = std::fabs(cs);
    if (acs > ab) {
        const double ct = -tb / cs;
        sn1 = 1.0 / std::sqrt(1.0 + ct * ct);
        cs1 = ct * sn1;
    } else {
        if (ab == 0.0) {
            cs1 = 1.0;
            sn1 = 0.0;
        } else {
            const double tn = -cs / tb;
            cs1 = 1.0 / std::sqrt(1.0 + tn * tn);
            sn1 = tn * cs1;
        }
    }
    if (sgn1 == sgn2) {
        const double tn = cs1;
        cs1 = -sn1;
        sn1 = tn;
    }
}

}  // namespace

LineInfo::LineInfo() {
    for (int i = 0; i < 4; i++) {
        has_corner[i] = false;
        has_corner_inner[i] = false;
        corner[i] = cv::Point2d(kNaN, kNaN);
        corner_inner[i] = cv::Point2d(kNaN, kNaN);
        dirs[i] = cv::Point2d(kNaN, kNaN);   // py: np.full((4, 2), np.nan)
    }
}

// ==========================================================================================
// numpy / CPython primitives
// ==========================================================================================

// py `p.mean(axis=0)` of an (N,2) array: sequential, row by row (npcompat.hpp header note).
cv::Point2d mean_axis0(const Pts2d& p) {
    const size_t n = p.size();
    if (n == 0) return cv::Point2d(kNaN, kNaN);
    double sx = 0.0, sy = 0.0;
    for (size_t i = 0; i < n; i++) {
        sx += p[i].x;
        sy += p[i].y;
    }
    const double dn = static_cast<double>(n);
    return cv::Point2d(sx / dn, sy / dn);
}

// py np.median of a 1-D float64 array: np.partition then, for an even count, np.mean of the
// two middles (a 2-element pairwise sum, i.e. (a + b) / 2). NaN anywhere -> NaN, which is
// what numpy's _median_nancheck does after the partition pushes NaN to the end.
double np_median(std::vector<double>& v) {
    const size_t n = v.size();
    if (n == 0) return kNaN;
    for (size_t i = 0; i < n; i++)
        if (std::isnan(v[i])) return kNaN;
    const size_t szh = n / 2;
    if (n % 2 == 1) {
        std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(szh), v.end());
        return v[szh];
    }
    std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(szh), v.end());
    const double b = v[szh];
    // the largest of the lower half is the other middle element
    double a = -kInf;
    for (size_t i = 0; i < szh; i++)
        if (v[i] > a) a = v[i];
    double two[2] = {a, b};
    return npc::np_mean(two, 2);
}

// np_median(v) <= t (2026-11-21), for a t > 0, without the partition where the count of values <= t settles it. The
// median of an odd count is its middle value, <= t exactly when more than half the values are. Of an even count it is
// (a + b) / 2 of the two middle values a <= b (np_median: (0 + a) + b, then / 2): when both are <= t so is it (rounding
// is monotone and fl(2t) = 2t), and when both are > t, a + b >= 2 succ(t) = 2t + ulp(2t), so it is > t. Only a <= t < b
// (exactly half the values <= t) needs the median itself. A NaN anywhere: np_median is NaN, so false.
static bool median_le(std::vector<double>& v, double t) {
    const size_t n = v.size();
    if (n == 0) return false;                                 // np_median: NaN
    size_t le = 0;
    for (size_t i = 0; i < n; i++) {
        if (std::isnan(v[i])) return false;
        le += v[i] <= t ? 1 : 0;
    }
    if (n % 2 == 1) return le >= n / 2 + 1;
    if (le >= n / 2 + 1) return true;
    if (le < n / 2) return false;
    return np_median(v) <= t;
}

// py np.linspace(start, stop, num) with endpoint=True: y[i] = i * step + start, y[-1] = stop.
void np_linspace(double start, double stop, int num, std::vector<double>& out) {
    out.clear();
    if (num <= 0) return;
    out.assign(static_cast<size_t>(num), 0.0);
    if (num == 1) {
        out[0] = start;
        return;
    }
    const double div = static_cast<double>(num - 1);
    const double delta = stop - start;
    const double step = delta / div;
    if (step == 0.0) {   // py: `if any_step_zero: y /= div; y = y * delta`
        for (int i = 0; i < num; i++) out[static_cast<size_t>(i)] = (i / div) * delta + start;
    } else {
        for (int i = 0; i < num; i++) out[static_cast<size_t>(i)] = i * step + start;
    }
    out[static_cast<size_t>(num - 1)] = stop;   // py: `y[-1, ...] = stop`
}

// py np.arange(start, stop, step) for float64. numpy writes out[0] and out[1] itself and then
// DOUBLE_fill takes delta = out[1] - out[0] and writes out[i] = start + i * delta.
void np_arange(double start, double stop, double step, std::vector<double>& out) {
    out.clear();
    if (!(step != 0.0) || !std::isfinite(step)) return;
    const double len_f = std::ceil((stop - start) / step);
    if (!std::isfinite(len_f) || len_f <= 0.0) return;
    const size_t n = static_cast<size_t>(len_f);
    out.resize(n);
    out[0] = start;
    if (n == 1) return;
    out[1] = start + step;
    if (n == 2) return;
    const double delta = out[1] - out[0];
    for (size_t i = 2; i < n; i++) out[i] = start + static_cast<double>(i) * delta;
}

// py int(round(x)): CPython rounds half away from zero and then corrects an exact halfway
// case to even (Objects/floatobject.c, float___round___impl).
int py_round_int(double x) {
    if (!std::isfinite(x)) return 0;
    double rounded = std::round(x);
    if (std::fabs(x - rounded) == 0.5) rounded = 2.0 * std::round(x / 2.0);
    if (rounded > 2.0e9) rounded = 2.0e9;
    if (rounded < -2.0e9) rounded = -2.0e9;
    return static_cast<int>(rounded);
}

// py repr() of a list of str
std::string py_list_repr(const std::vector<std::string>& v) {
    std::string s = "[";
    for (size_t i = 0; i < v.size(); i++) {
        if (i) s += ", ";
        s += '\'';
        s += v[i];
        s += '\'';
    }
    s += ']';
    return s;
}

// py round(x, ndigits) as a memo key. CPython's _Py_double_round is _Py_dg_dtoa in mode 3
// followed by _Py_dg_strtod, i.e. the correctly-rounded decimal with ndigits after the point
// -- which is exactly what a correctly-rounding "%.*f" produces. Keeping the STRING avoids
// comparing the round-tripped doubles; "-0.0" is folded onto "0.0" because Python's tuple
// equality would treat those two keys as equal.
std::string py_round_key(double x, int ndigits) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*f", ndigits, x);
    bool all_zero = true;
    for (const char* q = buf; *q; ++q)
        if (*q != '-' && *q != '.' && *q != '0') {
            all_zero = false;
            break;
        }
    if (all_zero && buf[0] == '-') return std::string(buf + 1);
    return std::string(buf);
}

// ==========================================================================================
// py _fit_line_tls (:548) and _line_intersect (:577)
// ==========================================================================================

// py :562-574. TLS through the 2x2 SCATTER matrix, NOT an SVD of the centred points: the
// answer is the same and the cost is O(N) plus a fixed 2x2 eigh.
bool fit_line_tls(const Pts2d& pts, Line2& out) {
    const size_t n = pts.size();
    if (n < 2) return false;                              // py: `if len(p) < 2: return None`
    const cv::Point2d c = mean_axis0(pts);                // py: `c = p.mean(axis=0)`
    // py: `q.T @ q` -- netlib dgemm accumulates each entry sequentially from zero
    double sxx = 0.0, sxy = 0.0, syy = 0.0;
    for (size_t i = 0; i < n; i++) {
        const double qx = pts[i].x - c.x;
        const double qy = pts[i].y - c.y;
        sxx += qx * qx;
        sxy += qx * qy;
        syy += qy * qy;
    }
    // py: `w, v = np.linalg.eigh(...)` -- ascending eigenvalues; w[1] and v[:, 1] are wanted.
    double rt1, rt2, cs1, sn1;
    dlaev2(sxx, sxy, syy, rt1, rt2, cs1, sn1);
    double w1;
    cv::Point2d d;
    if (rt2 < rt1) {   // dsteqr's ascending sort swapped the two columns
        w1 = rt1;
        d = cv::Point2d(cs1, sn1);
    } else {
        w1 = rt2;
        d = cv::Point2d(-sn1, cs1);
    }
    if (!std::isfinite(w1) || w1 < 1e-18) return false;   // py :568
    const double nn = npc::norm2(d.x, d.y);               // py: `float(np.linalg.norm(d))`
    if (nn < 1e-9) return false;
    out.p = c;
    out.d = cv::Point2d(d.x / nn, d.y / nn);
    return true;
}

// py :577-585
bool line_intersect(const Line2& l1, const Line2& l2, double min_sin, cv::Point2d& out) {
    const double cross = l1.d.x * l2.d.y - l1.d.y * l2.d.x;
    if (!(std::fabs(cross) >= min_sin)) return false;     // py: `if abs(cross) < min_sin`
    const double dpx = l2.p.x - l1.p.x;
    const double dpy = l2.p.y - l1.p.y;
    const double t = (dpx * l2.d.y - dpy * l2.d.x) / cross;
    out = cv::Point2d(l1.p.x + t * l1.d.x, l1.p.y + t * l1.d.y);
    return true;
}

// ==========================================================================================
// py _split_runs (:588)
// ==========================================================================================
void split_runs(const Pts2d& p, double gap_px, std::vector<Pts2d>& out) {
    out.clear();
    const size_t n = p.size();
    if (n < 2) {                                          // py :596-598
        if (n) out.push_back(p);
        return;
    }
    // py: `step = np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1)`; step[i] is i -> i+1
    std::vector<size_t> gaps;
    for (size_t i = 0; i < n; i++) {
        const size_t j = (i + 1) % n;
        if (norm_d(p[j], p[i]) > gap_px) gaps.push_back(i);
    }
    if (gaps.empty()) {                                   // py: a closed, unbroken ring
        out.push_back(p);
        return;
    }
    const size_t ng = gaps.size();
    out.reserve(ng);
    for (size_t g = 0; g < ng; g++) {                     // py: `zip(gaps, np.roll(gaps, -1))`
        const size_t a = gaps[g];
        const size_t b = gaps[(g + 1) % ng];
        const size_t i0 = (a + 1) % n;
        const size_t i1 = b;                              // inclusive
        Pts2d run;
        if (i1 >= i0) {
            run.assign(p.begin() + static_cast<std::ptrdiff_t>(i0),
                       p.begin() + static_cast<std::ptrdiff_t>(i1) + 1);
        } else {
            run.reserve(n - i0 + i1 + 1);
            run.insert(run.end(), p.begin() + static_cast<std::ptrdiff_t>(i0), p.end());
            run.insert(run.end(), p.begin(), p.begin() + static_cast<std::ptrdiff_t>(i1) + 1);
        }
        if (run.size() >= 2) out.push_back(std::move(run));
    }
}

// ==========================================================================================
// py _polyline_segments (:616)
// ==========================================================================================
void polyline_segments(const Pts2d& run, double eps_px, double min_len_px,
                       std::vector<Seg>& out) {
    const size_t n = run.size();
    if (n < static_cast<size_t>(_LINE_MIN_PTS)) return;   // py :624
    // py: `cv2.approxPolyDP(r.astype(np.float32).reshape(-1, 1, 2), eps, False)`
    std::vector<cv::Point2f> f32;
    f32.reserve(n);
    for (size_t i = 0; i < n; i++)
        f32.push_back(cv::Point2f(static_cast<float>(run[i].x), static_cast<float>(run[i].y)));
    std::vector<cv::Point2f> ap;
    cv::approxPolyDP(f32, ap, eps_px, false);
    // py :628-633: match each returned vertex back to its index, scanning forward only.
    std::vector<size_t> idx;
    idx.reserve(ap.size());
    size_t j = 0;
    for (size_t a = 0; a < ap.size(); a++) {
        const double vx = static_cast<double>(ap[a].x);   // float32 -> float64, exact
        const double vy = static_cast<double>(ap[a].y);
        size_t k = j;
        double best = kInf;
        for (size_t i = j; i < n; i++) {                  // np.argmin: the FIRST minimum
            const double dx = run[i].x - vx;
            const double dy = run[i].y - vy;
            const double s = dx * dx + dy * dy;           // (.. ** 2).sum(axis=1)
            if (s < best) {
                best = s;
                k = i;
                if (s == 0.0) break;                      // nothing is below 0: this is the first minimum
            }
        }
        idx.push_back(k);
        j = k;
    }
    // py: `idx = sorted(set(idx))`; the scan above is non-decreasing, so unique is enough.
    idx.erase(std::unique(idx.begin(), idx.end()), idx.end());
    if (idx.size() < 2) return;
    for (size_t s = 0; s + 1 < idx.size(); s++) {
        const size_t a = idx[s], b = idx[s + 1];
        if (b + 1 - a < static_cast<size_t>(_LINE_MIN_PTS)) continue;   // py :639
        Seg seg;
        seg.pts.assign(run.begin() + static_cast<std::ptrdiff_t>(a),
                       run.begin() + static_cast<std::ptrdiff_t>(b) + 1);
        if (norm_d(seg.pts.back(), seg.pts.front()) < min_len_px) continue;   // py :641
        if (!fit_line_tls(seg.pts, seg.ln)) continue;                         // py :643
        out.push_back(std::move(seg));
    }
}

// ==========================================================================================
// py _merge_collinear (:650)
// ==========================================================================================
void merge_collinear(std::vector<Seg>& segs) {
    std::vector<Seg> out;
    out.reserve(segs.size());
    for (size_t i = 0; i < segs.size(); i++) {
        Seg& s = segs[i];
        if (!out.empty()) {
            const cv::Point2d p0 = out.back().ln.p;
            const cv::Point2d d0 = out.back().ln.d;
            // py :656-657
            double c = std::fabs(dot_d(s.ln.d, d0));
            if (c > 1.0) c = 1.0;                         // py: `min(1.0, abs(...))`
            const double ang = py_degrees(std::acos(c));
            const cv::Point2d nrm(d0.y, -d0.x);
            const double off = std::fabs(dot_d(cv::Point2d(s.ln.p.x - p0.x, s.ln.p.y - p0.y),
                                               nrm));
            if (ang < _MERGE_ANG_DEG && off < _MERGE_OFF_PX) {
                Pts2d merged;
                merged.reserve(out.back().pts.size() + s.pts.size());
                merged.insert(merged.end(), out.back().pts.begin(), out.back().pts.end());
                merged.insert(merged.end(), s.pts.begin(), s.pts.end());
                Line2 nl;
                if (fit_line_tls(merged, nl)) {
                    out.back().pts = std::move(merged);
                    out.back().ln = nl;
                    continue;
                }
            }
        }
        out.push_back(std::move(s));
    }
    segs = std::move(out);
}

// ==========================================================================================
// py _dominant_angle (:668)
// ==========================================================================================
double dominant_angle(const std::vector<Seg*>& segs) {
    double acc_re = 0.0, acc_im = 0.0;                    // py: `acc = 0j`
    for (size_t i = 0; i < segs.size(); i++) {
        const Pts2d& p = segs[i]->pts;
        const double w = norm_d(p.back(), p.front());
        const cv::Point2d d = segs[i]->ln.d;
        const double th = std::atan2(d.y, d.x);
        acc_re += w * std::cos(4.0 * th);
        acc_im += w * std::sin(4.0 * th);
    }
    // CPython's abs(complex) is hypot(real, imag)
    if (std::hypot(acc_re, acc_im) < 1e-12) return 0.0;
    return std::atan2(acc_im, acc_re) / 4.0;
}

// ==========================================================================================
// py _assign_edge (:681)
// ==========================================================================================
int assign_edge(const Seg& seg, const cv::Point2d& centre, double phi) {
    const Pts2d& p = seg.pts;
    const cv::Point2d mid(0.5 * (p.front().x + p.back().x), 0.5 * (p.front().y + p.back().y));
    const double c = std::cos(-phi), s = std::sin(-phi);
    // py: `R = [[c, -s], [s, c]]`; `v = R @ (mid - centre)`; `dr = R @ d` (dgemv, per row ddot)
    const cv::Point2d m(mid.x - centre.x, mid.y - centre.y);
    const double vx = npc::dot2(c, -s, m.x, m.y);
    const double vy = npc::dot2(s, c, m.x, m.y);
    const cv::Point2d d = seg.ln.d;
    const double drx = npc::dot2(c, -s, d.x, d.y);
    const double dry = npc::dot2(s, c, d.x, d.y);
    if (std::fabs(drx) >= std::fabs(dry))                 // horizontal in that frame
        return vy < 0.0 ? 0 : 2;                          // y grows DOWN: top / bottom
    return vx > 0.0 ? 1 : 3;                              // right / left
}

// ==========================================================================================
// py _border_dist (:700)
// ==========================================================================================
double border_dist(const Seg& seg, int e, double w_img, double h_img) {
    const Pts2d& q = seg.pts;
    std::vector<double> v;
    v.reserve(q.size());
    for (size_t i = 0; i < q.size(); i++) {
        switch (e) {
            case 0: v.push_back(q[i].y); break;
            case 1: v.push_back((w_img - 1.0) - q[i].x); break;
            case 2: v.push_back((h_img - 1.0) - q[i].y); break;
            default: v.push_back(q[i].x); break;
        }
    }
    return np_median(v);
}

// ==========================================================================================
// py _cut_sides (:707). Run over the UNFILTERED boundary, before the border margin strips it:
// a side is cut when its contact with the frame border spans a quarter of the square.
// ==========================================================================================
void cut_sides(const Pts2d& pts_all, double w_img, double h_img, double margin, double side_px,
               bool out[4]) {
    out[0] = out[1] = out[2] = out[3] = false;
    if (pts_all.empty()) return;
    const double lim = margin + 1.0;
    const double need = std::max(_LINE_MIN_RUN_ABS, 0.25 * side_px);
    for (int e = 0; e < 4; e++) {
        // py :748-751: (side test, axis the span is measured on)
        double mn = kInf, mx = -kInf;
        size_t cnt = 0;
        for (size_t i = 0; i < pts_all.size(); i++) {
            const double x = pts_all[i].x, y = pts_all[i].y;
            bool sel;
            double v;
            switch (e) {
                case 0: sel = (y <= lim); v = x; break;
                case 1: sel = (x >= (w_img - 1.0) - lim); v = y; break;
                case 2: sel = (y >= (h_img - 1.0) - lim); v = x; break;
                default: sel = (x <= lim); v = y; break;
            }
            if (!sel) continue;
            cnt++;
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
        if (cnt >= static_cast<size_t>(_LINE_MIN_PTS) && (mx - mn) >= need) out[e] = true;
    }
}

// ==========================================================================================
// py _fit_edge_from_segments (:759). The LONGEST few runs are each tried as the seed and the
// one with the most agreeing run length wins -- a two-line RANSAC over runs, not points.
// ==========================================================================================
bool fit_edge_from_segments(const std::vector<Seg*>& group, const Cam& cam, Line2& out,
                            int& n_dropped) {
    n_dropped = 0;
    const size_t ng = group.size();
    if (ng == 0) return false;
    // py :775 -- `sorted(group, key=lambda g: -length)`, STABLE, so ties keep the input order.
    std::vector<size_t> order(ng);
    for (size_t i = 0; i < ng; i++) order[i] = i;
    std::vector<double> raw_len(ng);
    for (size_t i = 0; i < ng; i++)
        raw_len[i] = norm_d(group[i]->pts.back(), group[i]->pts.front());
    std::stable_sort(order.begin(), order.end(),
                     [&raw_len](size_t a, size_t b) { return -raw_len[a] < -raw_len[b]; });
    // py :776-778 -- undistort every run's points, refit, and measure lengths in the IDEAL image
    std::vector<Pts2d> und(ng);
    std::vector<Line2> lns(ng);
    std::vector<char> has_ln(ng, 0);
    std::vector<double> length(ng, 0.0);
    for (size_t i = 0; i < ng; i++) {
        cam.undistort(group[order[i]]->pts, und[i]);
        has_ln[i] = fit_line_tls(und[i], lns[i]) ? 1 : 0;
        length[i] = norm_d(und[i].back(), und[i].front());
    }
    const double cos_lim = std::cos(_deg2rad(_EDGE_INLIER_DEG));   // py :779

    double best_tot = 0.0;
    std::vector<size_t> best_keep;
    bool have_best = false;
    std::vector<double> offs;
    const size_t ntry = std::min<size_t>(4, ng);       // py :812
    for (size_t i = 0; i < ntry; i++) {
        if (!has_ln[i]) continue;                      // py: `return -1.0, None` -> falsy keep
        const cv::Point2d p0 = lns[i].p, d0 = lns[i].d;
        const cv::Point2d nrm(d0.y, -d0.x);
        std::vector<size_t> keep;
        double tot = 0.0;
        for (size_t j = 0; j < ng; j++) {
            offs.clear();
            offs.reserve(und[j].size());
            for (size_t q = 0; q < und[j].size(); q++)
                offs.push_back(std::fabs(
                    npc::dot2(und[j][q].x - p0.x, und[j][q].y - p0.y, nrm.x, nrm.y)));
            bool ok = median_le(offs, _EDGE_INLIER_PX);    // np_median(offs) <= _EDGE_INLIER_PX
            if (ok && has_ln[j]) ok = std::fabs(dot_d(lns[j].d, d0)) >= cos_lim;
            if (ok) {
                keep.push_back(j);
                tot += length[j];
            }
        }
        // py :814 -- `if keep and (best is None or tot > best[0])`; strict >, first wins ties
        if (!keep.empty() && (!have_best || tot > best_tot)) {
            have_best = true;
            best_tot = tot;
            best_keep = keep;
        }
    }
    if (!have_best) return false;                      // py :816-817
    Pts2d all;
    size_t total = 0;
    for (size_t k = 0; k < best_keep.size(); k++) total += und[best_keep[k]].size();
    all.reserve(total);
    for (size_t k = 0; k < best_keep.size(); k++) {
        const Pts2d& u = und[best_keep[k]];
        all.insert(all.end(), u.begin(), u.end());     // py: `np.vstack(keep)`
    }
    n_dropped = static_cast<int>(ng - best_keep.size());
    return fit_line_tls(all, out);
}

// ==========================================================================================
// py _corners_from_lines (:996)
// ==========================================================================================
namespace {

struct Pair4 {
    int slot, ea, eb;
};

void corners_from_lines(const bool has_line[4], const Line2 lines[4], const Cam& cam,
                        double cph, double sph, const cv::Point2d& c_ideal, double tol,
                        double w_img, double h_img, const CornerConfig& cfg, LineInfo& info,
                        bool has_out[4], cv::Point2d out[4]) {
    // py :986 -- 0 = top, 1 = right, 2 = bottom, 3 = left
    static const Pair4 pairs[4] = {{_TL, 0, 3}, {_TR, 0, 1}, {_BR, 2, 1}, {_BL, 2, 3}};
    Pts2d one(1), red(1);
    for (int i = 0; i < 4; i++) {
        has_out[i] = false;
        out[i] = cv::Point2d(kNaN, kNaN);
    }
    for (int i = 0; i < 4; i++) {
        const int slot = pairs[i].slot, ea = pairs[i].ea, eb = pairs[i].eb;
        if (!has_line[ea] || !has_line[eb]) continue;
        cv::Point2d q;
        if (!line_intersect(lines[ea], lines[eb], _MIN_SIN, q)) {
            info.why.push_back(fmt("corner %d: its two edges are near-parallel", slot));
            continue;
        }
        one[0] = q;
        cam.redistort(one, red);
        const cv::Point2d d = red[0];
        if (!is_finite(d)) continue;                                   // py :1007
        // py :1010 -- the corner must lie on the side of the centre its name says
        const cv::Point2d m(q.x - c_ideal.x, q.y - c_ideal.y);
        const double vx = npc::dot2(cph, -sph, m.x, m.y);
        const double vy = npc::dot2(sph, cph, m.x, m.y);
        const double want_x = (slot == _TL || slot == _BL) ? -1.0 : 1.0;
        const double want_y = (slot == _TL || slot == _TR) ? -1.0 : 1.0;
        if (vx * want_x < -tol || vy * want_y < -tol) {
            info.why.push_back(
                fmt("corner %d: intersection on the wrong side of the centre", slot));
            continue;
        }
        // py :1022 -- a corner extrapolated off the image is not a pixel anyone can use
        if (!inside_frame(d, w_img, h_img, cfg.border_margin_px)) {
            info.why.push_back(fmt("corner %d: its edges meet off the image (%.0f, %.0f) "
                                   "-> absent",
                                   slot, d.x, d.y));
            continue;
        }
        has_out[slot] = true;
        out[slot] = d;
    }
}

}  // namespace

// ==========================================================================================
// py _line_corners (:822)
// ==========================================================================================
void line_corners(const Pts2d& pts_free, const cv::Point2d& centre, const Cam& cam,
                  const CornerConfig& cfg, double half_side_px, double w_img, double h_img,
                  const bool cut[4], LineInfo& info) {
    if (pts_free.size() < static_cast<size_t>(_LINE_MIN_PTS)) {        // py :835
        info.why.push_back(
            fmt("too few free points (%d)", static_cast<int>(pts_free.size())));
        return;
    }
    std::vector<Pts2d> runs;
    split_runs(pts_free, _GAP_PX, runs);
    info.n_runs = static_cast<int>(runs.size());
    std::vector<Seg> segs;
    std::vector<Seg> one_run;
    for (size_t r = 0; r < runs.size(); r++) {
        one_run.clear();
        polyline_segments(runs[r], cfg.line_eps_px, cfg.line_min_run_px, one_run);
        merge_collinear(one_run);
        for (size_t i = 0; i < one_run.size(); i++) segs.push_back(std::move(one_run[i]));
    }
    info.n_segs = static_cast<int>(segs.size());
    if (segs.empty()) {                                                // py :845
        info.why.push_back(fmt("no straight run >= %.0f px", cfg.line_min_run_px));
        return;
    }
    std::vector<Seg*> all;
    all.reserve(segs.size());
    for (size_t i = 0; i < segs.size(); i++) all.push_back(&segs[i]);
    const double phi = dominant_angle(all);
    std::vector<Seg*> buckets[4];
    for (size_t i = 0; i < segs.size(); i++)
        buckets[assign_edge(segs[i], centre, phi)].push_back(&segs[i]);

    // py :886-914 -- A CUT SIDE HAS NO EDGE, AND IT STOLE THE OPPOSITE SIDE'S.
    for (int e = 0; e < 4; e++) {
        if (!cut[e] || buckets[e].empty()) continue;
        const int opp = (e + 2) % 4;
        const int n = static_cast<int>(buckets[e].size());
        if (cut[opp]) {
            info.why.push_back(fmt("edge %d: cut by the frame, and so is the opposite side "
                                   "-> %d run(s) dropped",
                                   e, n));
        } else {
            // py :895-909 -- only a run ALONG the cut is the cut
            const double near = std::max(_LINE_MIN_RUN_ABS, 0.08 * 2.0 * half_side_px);
            const cv::Point2d par = (e == 0 || e == 2) ? cv::Point2d(1.0, 0.0)
                                                       : cv::Point2d(0.0, 1.0);
            int n_moved = 0;
            for (size_t g = 0; g < buckets[e].size(); g++) {
                Seg* gseg = buckets[e][g];
                const cv::Point2d v(gseg->pts.back().x - gseg->pts.front().x,
                                    gseg->pts.back().y - gseg->pts.front().y);
                const double ln = npc::norm2(v.x, v.y);
                const bool along =
                    ln > 1e-9 &&
                    std::fabs(dot_d(cv::Point2d(v.x / ln, v.y / ln), par)) >= _COS_ALONG;
                if (!(along && border_dist(*gseg, e, w_img, h_img) < near)) {
                    buckets[opp].push_back(gseg);
                    n_moved++;
                }
            }
            info.why.push_back(fmt("edge %d: cut by the frame -> no edge here; %d of %d "
                                   "run(s) moved to edge %d, %d dropped along the cut",
                                   e, n_moved, n, opp, n - n_moved));
        }
        buckets[e].clear();
    }

    const cv::Point2d ux(std::cos(phi), std::sin(phi));      // the square's local +x
    const cv::Point2d uy(-std::sin(phi), std::cos(phi));     // its local +y (y down)
    const cv::Point2d outward[4] = {cv::Point2d(-uy.x, -uy.y), ux, uy,
                                    cv::Point2d(-ux.x, -ux.y)};
    const double band = std::max(4.0, 0.06 * std::max(1.0, 2.0 * half_side_px));
    bool has_line[4] = {false, false, false, false};
    bool has_line_in[4] = {false, false, false, false};
    Line2 lines[4], lines_in[4];
    int n_split = 0;
    std::vector<double> d;
    std::vector<Seg*> grp;
    for (int e = 0; e < 4; e++) {
        const std::vector<Seg*>& group = buckets[e];
        if (group.empty()) continue;
        // py :925 -- signed distance of each run's midpoint along the edge's OUTWARD normal
        d.clear();
        d.reserve(group.size());
        double hi = -kInf;
        for (size_t g = 0; g < group.size(); g++) {
            const Pts2d& p = group[g]->pts;
            const cv::Point2d m(0.5 * (p.front().x + p.back().x) - centre.x,
                                0.5 * (p.front().y + p.back().y) - centre.y);
            const double dd = dot_d(m, outward[e]);
            d.push_back(dd);
            if (dd > hi) hi = dd;                            // py: `float(d.max())`
        }
        grp.clear();
        for (size_t g = 0; g < group.size(); g++)
            if (d[g] >= hi - band) grp.push_back(group[g]);
        int n_drop = 0;
        Line2 ln;
        if (fit_edge_from_segments(grp, cam, ln, n_drop)) {
            has_line[e] = true;
            lines[e] = ln;
        }
        const size_t n_out_grp = grp.size();
        // py :948-958 -- THE SECOND RAIL IS WHERE THE GATE SAYS IT IS: the opening's rail
        // lies _RING_FRAC of the outer side inside the outer rail.
        const double want = hi - _RING_FRAC * std::max(1.0, 2.0 * half_side_px);
        const double tol_in =
            std::max(band, 0.4 * _RING_FRAC * std::max(1.0, 2.0 * half_side_px));
        bool have_near = false;
        double best_key = 0.0, pick = 0.0;
        for (size_t g = 0; g < group.size(); g++) {
            const double key = std::fabs(d[g] - want);
            if (!(key <= tol_in)) continue;
            // py: `min(near)` over (abs(dd - want), dd) tuples -- lexicographic, first minimum
            if (!have_near || key < best_key || (key == best_key && d[g] < pick)) {
                have_near = true;
                best_key = key;
                pick = d[g];
            }
        }
        if (have_near) {
            grp.clear();
            for (size_t g = 0; g < group.size(); g++)
                if (std::fabs(d[g] - pick) <= band) grp.push_back(group[g]);
            if (!grp.empty() && grp.size() < group.size()) {   // distinct from the outer
                n_split++;
                Line2 li;
                int n_ignored = 0;
                if (fit_edge_from_segments(grp, cam, li, n_ignored)) {
                    has_line_in[e] = true;
                    lines_in[e] = li;
                }
                (void)n_ignored;
            }
        }
        if (n_drop || have_near) {
            std::string rail = have_near ? fmt("%.0f px in", hi - pick) : std::string("none");
            info.why.push_back(
                fmt("edge %d: %d run(s), %d off the outer rail, inner rail %s "
                    "(ring thickness %.0f px)",
                    e, static_cast<int>(group.size()),
                    static_cast<int>(group.size() - n_out_grp), rail.c_str(),
                    _RING_FRAC * 2.0 * half_side_px));
        }
    }
    info.two_rails = n_split;
    for (int e = 0; e < 4; e++) {
        if (has_line[e]) info.edges.push_back(e);
        if (has_line_in[e]) info.edges_inner.push_back(e);
    }
    const double cph = std::cos(-phi), sph = std::sin(-phi);
    // py :975-984 -- an edge that yielded no CORNER still says which way it runs; hand the
    // fitted directions back in DISTORTED coordinates, TL->TR, TR->BR, BR->BL, BL->TL.
    {
        const cv::Point2d want_dir[4] = {ux, uy, cv::Point2d(-ux.x, -ux.y),
                                         cv::Point2d(-uy.x, -uy.y)};
        Pts2d src(1), dst(1);
        for (int e = 0; e < 4; e++) {
            if (!has_line[e]) continue;
            const cv::Point2d p0 = lines[e].p, d0 = lines[e].d;
            // py: two SEPARATE one-point redistort calls
            src[0] = cv::Point2d(p0.x - 20.0 * d0.x, p0.y - 20.0 * d0.y);
            cam.redistort(src, dst);
            const cv::Point2d a = dst[0];
            src[0] = cv::Point2d(p0.x + 20.0 * d0.x, p0.y + 20.0 * d0.y);
            cam.redistort(src, dst);
            const cv::Point2d b = dst[0];
            const cv::Point2d v(b.x - a.x, b.y - a.y);
            const double n = npc::norm2(v.x, v.y);
            if (n < 1e-9) continue;
            const cv::Point2d vu(v.x / n, v.y / n);
            info.dirs[e] = (dot_d(vu, want_dir[e]) >= 0.0) ? vu : cv::Point2d(-vu.x, -vu.y);
        }
    }
    Pts2d one(1), cid(1);
    one[0] = centre;
    cam.undistort(one, cid);
    const cv::Point2d c_ideal = cid[0];
    const double tol = 0.45 * std::max(1.0, half_side_px);
    // py :989-992 -- the OUTER rails first, then the opening's; both append to info["why"].
    corners_from_lines(has_line, lines, cam, cph, sph, c_ideal, tol, w_img, h_img, cfg, info,
                       info.has_corner, info.corner);
    corners_from_lines(has_line_in, lines_in, cam, cph, sph, c_ideal, tol, w_img, h_img, cfg,
                       info, info.has_corner_inner, info.corner_inner);
}

}  // namespace cx
}  // namespace gv2
