// xray_v3.cpp -- the V3 "x-ray" arm's two acceptance gates (gate_v2_core.hpp XrConfig, XrEval;
// docs/V3_XRAY.md). C++-only, read only when DET_V3_XR_GATES is on; nothing here is called on
// the default path.
//
// The far gate is a 2.69875 m opaque square frame around a 1.4986 m square opening
// (k = concentric_k = 0.5553). Seen through a nearer gate's opening, one or more of its sides
// can be behind the near frame, so the opening segmentation hands over is TRUNCATED on that
// axis (nested_candidate_mechanism.md section 2: 12-40 % narrow on 0123). The predicted squares
// below are therefore built from the opening's UNCUT dimension -- the longer side of its
// bounding rect, which the near frame does not shorten -- anchored on the sides that are not
// occluded. Everything is a ratio of that side: no pixel constant, the same rule at 1920 and
// at the 960 tap.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

#include "gate_v2_core.hpp"

namespace gv2 {

const char* const kXRAY = "xray_bearing_only";
const char* const kV3CHROMA = "v3-chroma: added by the DET_V3_SEG_CHROMA segmentation";
const char* const kV3CREF = "v3-cref: a flown candidate re-refined on chromaticity (DET_V3_CREF_FALLBACK)";
const char* const kV3UNION = "v3-union: added by a DET_V3_UNION_ARMS segmentation";

namespace {

constexpr double kK = 1.4986 / 2.69875;     // config/gate.yaml concentric_k (corners_internal.hpp)

bool hole_rect(const GateCandidate& c, double r[4]) {
    if (!c.hole_pts.has_value() || c.hole_pts->size() < 3) return false;
    const Pts2f& p = *c.hole_pts;
    double x1 = p[0].x, y1 = p[0].y, x2 = p[0].x, y2 = p[0].y;
    for (size_t i = 1; i < p.size(); i++) {
        x1 = std::min(x1, static_cast<double>(p[i].x));
        x2 = std::max(x2, static_cast<double>(p[i].x));
        y1 = std::min(y1, static_cast<double>(p[i].y));
        y2 = std::max(y2, static_cast<double>(p[i].y));
    }
    // pixel extents (inclusive contour coordinates -> exclusive right/bottom)
    r[0] = x1;
    r[1] = y1;
    r[2] = x2 + 1.0;
    r[3] = y2 + 1.0;
    return r[2] > r[0] && r[3] > r[1];
}

// The model position of corner slot s on a unit OUTER side, centre at the origin, image axes
// (x right, y down): inner 0..3 TL TR BR BL at +-k/2, outer 4..7 at +-1/2.
void model_xy(int s, double& x, double& y) {
    const double h = (s < 4) ? 0.5 * kK : 0.5;
    const int q = s & 3;
    x = (q == 0 || q == 3) ? -h : h;
    y = (q == 0 || q == 1) ? -h : h;
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

}  // namespace

int xr_enclosing(const std::vector<GateCandidate>& cands, size_t i, cv::Rect& encl) {
    encl = cv::Rect();
    const GateCandidate& a = cands[i];
    const cv::Rect ar(a.bbox[0], a.bbox[1], a.bbox[2] - a.bbox[0], a.bbox[3] - a.bbox[1]);
    const double own = static_cast<double>(ar.width) * static_cast<double>(ar.height);
    if (own <= 0.0) return -1;
    int best = -1;
    double best_ov = 0.0;
    for (size_t q = 0; q < cands.size(); q++) {
        if (q == i || cands[q].area_px <= a.area_px) continue;
        double h[4];
        if (!hole_rect(cands[q], h)) continue;
        const cv::Rect hr(static_cast<int>(h[0]), static_cast<int>(h[1]),
                          static_cast<int>(h[2] - h[0]), static_cast<int>(h[3] - h[1]));
        const cv::Rect in = hr & ar;
        const double ov = static_cast<double>(in.width) * static_cast<double>(in.height);
        if (ov >= 0.5 * own && ov > best_ov) {
            best_ov = ov;
            best = static_cast<int>(q);
            encl = hr;
        }
    }
    return best;
}

XrEval xr_evaluate(const GateCorners& gc, const GateCandidate& cand, const cv::Rect& encl,
                   const cv::Mat& parent_mask, const XrConfig& cfg) {
    XrEval e;
    const float nan_f = std::numeric_limits<float>::quiet_NaN();
    e.centre = cv::Point2f(nan_f, nan_f);
    double h[4];
    e.has_opening = hole_rect(cand, h);
    // ---- the predicted rectangles, anchored on the sides that are not occluded. From the
    //      OPENING when segmentation admitted one, else from the candidate's BBOX (the outer
    //      extent; a far gate's opening can be unresolved at its size, and that is not
    //      evidence against it -- the ring around it still is). Each axis keeps its OWN
    //      measured length -- a yawed gate is a narrower rectangle, and squaring it would put
    //      the predicted ring on background -- except an axis cut by the near frame (one of its
    //      two sides occluded), which takes the other axis's length: a frontal-ish square.
    const int occ = cand.occluded_sides;           // 1 left, 2 top, 4 right, 8 bottom
    double r[4];
    if (e.has_opening) {
        for (int i = 0; i < 4; i++) r[i] = h[i];
    } else {
        for (int i = 0; i < 4; i++) r[i] = static_cast<double>(cand.bbox[i]);
    }
    const bool cut_x = ((occ & 1) != 0) != ((occ & 4) != 0);
    const bool cut_y = ((occ & 2) != 0) != ((occ & 8) != 0);
    const double mw = r[2] - r[0], mh = r[3] - r[1];
    double lx = mw, ly = mh;
    if (cut_x && !cut_y) lx = std::max(mw, mh);
    else if (cut_y && !cut_x) ly = std::max(mw, mh);
    else if (cut_x && cut_y) lx = ly = std::max(mw, mh);
    if (!(lx > 0.0 && ly > 0.0)) {
        e.why = "xr gate 1: neither an opening nor a bbox to predict the ring from";
        return e;
    }
    auto place = [](double lo, double hi, bool cut_lo, bool cut_hi, double len, double& a, double& b) {
        if (cut_hi && !cut_lo) { a = lo; b = lo + len; }         // hidden on the high side
        else if (cut_lo && !cut_hi) { b = hi; a = hi - len; }    // hidden on the low side
        else { const double c = 0.5 * (lo + hi); a = c - 0.5 * len; b = c + 0.5 * len; }
    };
    double ax1, ax2, ay1, ay2;
    place(r[0], r[2], (occ & 1) != 0, (occ & 4) != 0, lx, ax1, ax2);
    place(r[1], r[3], (occ & 2) != 0, (occ & 8) != 0, ly, ay1, ay2);
    const double cx = 0.5 * (ax1 + ax2), cy = 0.5 * (ay1 + ay2);
    const double s_in = e.has_opening ? 1.0 : kK;                  // measured rect -> the opening
    const double s_out = e.has_opening ? 1.0 / kK : 1.0;           // measured rect -> the outer
    const double ix1 = cx - 0.5 * s_in * lx, ix2 = cx + 0.5 * s_in * lx;
    const double iy1 = cy - 0.5 * s_in * ly, iy2 = cy + 0.5 * s_in * ly;
    const double ox1 = cx - 0.5 * s_out * lx, ox2 = cx + 0.5 * s_out * lx;
    const double oy1 = cy - 0.5 * s_out * ly, oy2 = cy + 0.5 * s_out * ly;
    const double side = s_out * std::max(lx, ly);  // the predicted outer side (the spread's scale)
    e.side_px = side;

    // ---- gate (1) and the fill: classify every pixel of the predicted ring
    const cv::Mat& m = cand.mask;
    const int W = m.empty() ? 0 : m.cols, H = m.empty() ? 0 : m.rows;
    const bool have_parent = !parent_mask.empty() && parent_mask.cols == W && parent_mask.rows == H;
    const bool have_encl = encl.width > 0 && encl.height > 0;
    long n_ring = 0, n_own = 0, n_explained = 0, n_unexpl = 0;
    const int px1 = static_cast<int>(std::floor(ox1)), px2 = static_cast<int>(std::ceil(ox2));
    const int py1 = static_cast<int>(std::floor(oy1)), py2 = static_cast<int>(std::ceil(oy2));
    for (int y = py1; y < py2; y++) {
        const double yc = y + 0.5;
        if (yc < oy1 || yc >= oy2) continue;
        const bool in_rows = (y >= 0 && y < H);
        const unsigned char* mr = in_rows ? m.ptr<unsigned char>(y) : nullptr;
        const unsigned char* pr = (in_rows && have_parent) ? parent_mask.ptr<unsigned char>(y) : nullptr;
        for (int x = px1; x < px2; x++) {
            const double xc = x + 0.5;
            if (xc < ox1 || xc >= ox2) continue;
            if (xc >= ix1 && xc < ix2 && yc >= iy1 && yc < iy2) continue;   // the opening
            n_ring++;
            if (!in_rows || x < 0 || x >= W) {                              // the image border
                n_explained++;
                continue;
            }
            const bool red = mr[x] != 0 || (pr != nullptr && pr[x] != 0);
            const bool through = !have_encl || encl.contains(cv::Point(x, y));
            if (through) {                     // seen through the near opening: its own ring, or not there
                if (red) n_own++;
                else n_unexpl++;
            } else {                           // behind the near frame: hidden if the frame is there
                if (red) n_explained++;
                else n_unexpl++;
            }
        }
    }
    const long n_missing = n_explained + n_unexpl;
    e.explained = n_missing > 0 ? static_cast<double>(n_explained) / static_cast<double>(n_missing) : 1.0;
    e.fill = n_ring > 0 ? static_cast<double>(n_own) / static_cast<double>(n_ring) : 0.0;
    // Gate (1) as built: the ring must be ACCOUNTED FOR -- seen as this gate's own ring, hidden
    // behind the near frame, or off the image -- over at least explained_min of it, i.e. the
    // missing ring left unexplained is at most 1 - explained_min of the ring. The literal
    // reading, explained / missing >= explained_min, is kept in `explained` and reported, but
    // it refuses a whole ring with a few eroded pixels (missing tiny, none of it explained):
    // on 0185 it passed 7 of the 91 x-ray sightings the map accepted.
    e.accounted = n_ring > 0 ? static_cast<double>(n_own + n_explained) / static_cast<double>(n_ring) : 0.0;
    e.gate1 = n_ring > 0 && e.accounted >= cfg.explained_min;

    // ---- gate (2): the corners
    std::vector<int> meas;
    for (int s = 0; s < 8; s++) {
        const cv::Point2f& p = gc.uv8[static_cast<size_t>(s)];
        if (!(std::isfinite(p.x) && std::isfinite(p.y))) continue;
        const std::string& src = gc.src8[static_cast<size_t>(s)];
        if (src.compare(0, 7, "derived") == 0 || src == "none") continue;
        meas.push_back(s);
        if (gc.vis8[static_cast<size_t>(s)] == 2) e.confirmed++;
    }
    e.n_meas = static_cast<int>(meas.size());
    std::vector<double> ccx, ccy;
    for (size_t a = 0; a < meas.size(); a++)
        for (size_t b = a + 1; b < meas.size(); b++) {
            double max_, may_, mbx, mby;
            model_xy(meas[a], max_, may_);
            model_xy(meas[b], mbx, mby);
            // z = A m + t over the complex plane: A = (za - zb) / (ma - mb), t = za - A ma
            const double zax = gc.uv8[static_cast<size_t>(meas[a])].x, zay = gc.uv8[static_cast<size_t>(meas[a])].y;
            const double zbx = gc.uv8[static_cast<size_t>(meas[b])].x, zby = gc.uv8[static_cast<size_t>(meas[b])].y;
            const double dmx = max_ - mbx, dmy = may_ - mby, dzx = zax - zbx, dzy = zay - zby;
            const double den = dmx * dmx + dmy * dmy;
            if (den <= 0.0) continue;
            const double Ar = (dzx * dmx + dzy * dmy) / den, Ai = (dzy * dmx - dzx * dmy) / den;
            ccx.push_back(zax - (Ar * max_ - Ai * may_));
            ccy.push_back(zay - (Ar * may_ + Ai * max_));
        }
    double spread = std::numeric_limits<double>::infinity();
    if (!ccx.empty()) {
        const double mx = median(ccx), my = median(ccy);
        e.centre = cv::Point2f(static_cast<float>(mx), static_cast<float>(my));
        // the DIAMETER of the pair centres: a max-from-median halves a lone bad corner (the
        // median moves toward it), and 6 corners with 2 of them 0.18 of a side short read 0.088
        double worst = 0.0;
        for (size_t i = 0; i < ccx.size(); i++)
            for (size_t j = i + 1; j < ccx.size(); j++)
                worst = std::max(worst, std::hypot(ccx[i] - ccx[j], ccy[i] - ccy[j]));
        spread = side > 0.0 ? worst / side : std::numeric_limits<double>::infinity();
    }
    e.spread_frac = spread;
    const bool stable = e.n_meas >= 3 && spread <= cfg.centre_tol_frac;
    e.gate2 = e.confirmed >= cfg.min_confirmed && e.fill >= cfg.fill_min && stable;

    char buf[256];
    const char* first = nullptr;
    if (!e.gate1) first = "xr gate 1: ring not accounted for by its own ring, the near frame or the border";
    else if (e.confirmed < cfg.min_confirmed) first = "xr gate 2: too few refiner-confirmed corners";
    else if (e.fill < cfg.fill_min) first = "xr gate 2: own-ring fill too low";
    else if (e.n_meas < 3) first = "xr gate 2: fewer than 3 measured corners, centre stability untestable";
    else if (!stable) first = "xr gate 2: centre unstable under 2-of-N re-derivation";
    std::snprintf(buf, sizeof buf,
                  "%s (accounted %.2f, explained %.2f, fill %.2f, confirmed %d, measured %d, spread %.3f of %.1f px; "
                  "from %s, near opening %s, occluded %d)",
                  first ? first : "xr: pass", e.accounted, e.explained, e.fill, e.confirmed, e.n_meas, e.spread_frac, side,
                  e.has_opening ? "opening" : "bbox", have_encl ? "found" : "none", occ);
    e.why = buf;
    return e;
}

}  // namespace gv2
