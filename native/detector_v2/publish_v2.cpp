// publish_v2.cpp -- see publish_v2.hpp. Each function names the gate_detector.py code it ports
// and keeps its order of operations (Python's left-to-right, numpy's reductions as npcompat.hpp
// measured them).
#include "publish_v2.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>

#include "../detector/npcompat.hpp"

namespace gv2 {

namespace {

constexpr double INF = std::numeric_limits<double>::infinity();

// Python's min(a, b) / max(a, b): the first unless the second is strictly past it
double pmin(double a, double b) { return b < a ? b : a; }
double pmax(double a, double b) { return b > a ? b : a; }

// The classical core with only its camera fields: the back-projection and the camera-to-body
// helpers read nothing else.
gn::Config cam_only(const gn::Config& c) {
    gn::Config k;
    k.FX = c.FX;
    k.FY = c.FY;
    k.CX = c.CX;
    k.CY = c.CY;
    k.IMG_W = c.IMG_W;
    k.IMG_H = c.IMG_H;
    k.FRAME_SCALE = c.FRAME_SCALE;
    k.dist_active = c.dist_active;
    k.dist = c.dist.clone();
    for (int i = 0; i < 8; i++) k.dist8[i] = c.dist8[i];
    k.K = c.K.clone();
    k.tilt_ct = c.tilt_ct;
    k.tilt_st = c.tilt_st;
    k.cam_offset_active = c.cam_offset_active;
    for (int i = 0; i < 3; i++) k.cam_off[i] = c.cam_off[i];
    k.outer_size = c.outer_size;
    return k;
}

// gate_detector.range_sigma_frac(area_px)
double range_sigma_frac(double area_px, const PublishConfig& c) {
    const double edge = std::sqrt(pmax(area_px, 0.0));        // apparent_edge_px
    const double margin = edge - c.apparent_px_floor;
    if (margin <= c.apparent_px_sigma) return INF;
    return c.apparent_px_sigma / margin;
}

}  // namespace

// ------------------------------------------------------------- the box tests -----
double bbox_iou(const double a[4], const double b[4]) {
    const double iw = pmin(a[2], b[2]) - pmax(a[0], b[0]);
    const double ih = pmin(a[3], b[3]) - pmax(a[1], b[1]);
    if (iw <= 0.0 || ih <= 0.0) return 0.0;
    const double inter = iw * ih;
    const double ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
    return ua > 0.0 ? inter / ua : 0.0;
}

double bbox_inside_frac(const double a[4], const double b[4]) {
    const double aa = (a[2] - a[0]) * (a[3] - a[1]);
    if (aa <= 0.0) return 0.0;
    const double iw = pmin(a[2], b[2]) - pmax(a[0], b[0]);
    const double ih = pmin(a[3], b[3]) - pmax(a[1], b[1]);
    if (iw <= 0.0 || ih <= 0.0) return 0.0;
    return iw * ih / aa;
}

// gate_detector.subset_centre, the same sums in the same order
bool subset_centre(const float* uv8, const bool* present, double inner_half, double outer_half, double out[2]) {
    const double sq[4][2] = {{-1.0, -1.0}, {1.0, -1.0}, {1.0, 1.0}, {-1.0, 1.0}};
    double m[8][2], p[8][2];
    int n = 0;
    for (int i = 0; i < 8; i++) {
        if (!present[i]) continue;
        const double h = i < 4 ? inner_half : outer_half;
        m[n][0] = sq[i % 4][0] * h;
        m[n][1] = sq[i % 4][1] * h;
        p[n][0] = static_cast<double>(uv8[2 * i]);
        p[n][1] = static_cast<double>(uv8[2 * i + 1]);
        n++;
    }
    if (n < 2) return false;
    const double fn = static_cast<double>(n);
    double mx = 0.0, my = 0.0, px = 0.0, py = 0.0;
    for (int k = 0; k < n; k++) {
        mx += m[k][0];
        my += m[k][1];
        px += p[k][0];
        py += p[k][1];
    }
    mx = mx / fn;
    my = my / fn;
    px = px / fn;
    py = py / fn;
    double sxx = 0.0, syy = 0.0, sxy = 0.0, sux = 0.0, suy = 0.0, svx = 0.0, svy = 0.0;
    for (int k = 0; k < n; k++) {
        const double a0 = m[k][0] - mx, b0 = m[k][1] - my, u0 = p[k][0] - px, v0 = p[k][1] - py;
        sxx += a0 * a0;
        syy += b0 * b0;
        sxy += a0 * b0;
        sux += u0 * a0;
        suy += u0 * b0;
        svx += v0 * a0;
        svy += v0 * b0;
    }
    const double ss = sxx + syy;
    if (!(ss > 0.0)) return false;
    const double det = sxx * syy - sxy * sxy;
    if (n >= 3 && det > 1e-9 * ss * ss) {          // affine: three corners off one line of the model
        const double a11 = (syy * sux - sxy * suy) / det, a12 = (sxx * suy - sxy * sux) / det;
        const double a21 = (syy * svx - sxy * svy) / det, a22 = (sxx * svy - sxy * svx) / det;
        out[0] = px - (a11 * mx + a12 * my);
        out[1] = py - (a21 * mx + a22 * my);
        return true;
    }
    const double ka = (sux + svy) / ss, kb = (svx - suy) / ss;     // the similarity
    out[0] = px - (ka * mx - kb * my);
    out[1] = py - (kb * mx + ka * my);
    return true;
}

namespace {
// the affine map subset_centre fits (its own sums): ax / ay = the images of the gate's x (horizontal) and y (vertical)
// axes. false where subset_centre would not take the affine (fewer than three corners, or all on one line of the model)
bool subset_affine(const float* uv8, const bool* present, double inner_half, double outer_half, double ax[2], double ay[2]) {
    const double sq[4][2] = {{-1.0, -1.0}, {1.0, -1.0}, {1.0, 1.0}, {-1.0, 1.0}};
    double m[8][2], p[8][2];
    int n = 0;
    for (int i = 0; i < 8; i++) {
        if (!present[i]) continue;
        const double h = i < 4 ? inner_half : outer_half;
        m[n][0] = sq[i % 4][0] * h;
        m[n][1] = sq[i % 4][1] * h;
        p[n][0] = static_cast<double>(uv8[2 * i]);
        p[n][1] = static_cast<double>(uv8[2 * i + 1]);
        n++;
    }
    if (n < 3) return false;
    const double fn = static_cast<double>(n);
    double mx = 0.0, my = 0.0, px = 0.0, py = 0.0;
    for (int k = 0; k < n; k++) {
        mx += m[k][0];
        my += m[k][1];
        px += p[k][0];
        py += p[k][1];
    }
    mx = mx / fn;
    my = my / fn;
    px = px / fn;
    py = py / fn;
    double sxx = 0.0, syy = 0.0, sxy = 0.0, sux = 0.0, suy = 0.0, svx = 0.0, svy = 0.0;
    for (int k = 0; k < n; k++) {
        const double a0 = m[k][0] - mx, b0 = m[k][1] - my, u0 = p[k][0] - px, v0 = p[k][1] - py;
        sxx += a0 * a0;
        syy += b0 * b0;
        sxy += a0 * b0;
        sux += u0 * a0;
        suy += u0 * b0;
        svx += v0 * a0;
        svy += v0 * b0;
    }
    const double ss = sxx + syy;
    if (!(ss > 0.0)) return false;
    const double det = sxx * syy - sxy * sxy;
    if (!(det > 1e-9 * ss * ss)) return false;        // subset_centre's similarity branch: nothing to check
    ax[0] = (syy * sux - sxy * suy) / det;
    ax[1] = (syy * svx - sxy * svy) / det;
    ay[0] = (sxx * suy - sxy * sux) / det;
    ay[1] = (sxx * svy - sxy * svx) / det;
    return true;
}
}  // namespace

double subset_affine_cos(const float* uv8, const bool* present, double inner_half, double outer_half) {
    double a[2], b[2];
    if (!subset_affine(uv8, present, inner_half, outer_half, a, b)) return std::numeric_limits<double>::quiet_NaN();
    const double nx = std::hypot(a[0], a[1]), ny = std::hypot(b[0], b[1]);
    if (!(nx > 0.0) || !(ny > 0.0)) return 1.0;         // an axis collapsed to a point: no square maps there
    return std::fabs(a[0] * b[0] + a[1] * b[1]) / (nx * ny);
}

double subset_affine_stretch(const float* uv8, const bool* present, double inner_half, double outer_half) {
    double a[2], b[2];
    if (!subset_affine(uv8, present, inner_half, outer_half, a, b)) return std::numeric_limits<double>::quiet_NaN();
    const double nx = std::hypot(a[0], a[1]), ny = std::hypot(b[0], b[1]);
    if (!(ny > 0.0)) return std::numeric_limits<double>::infinity();   // the vertical collapsed: no upright square
    return nx / ny;
}

bool ring_span_ok(const std::array<bool, 8>& used_mask) {
    int a = 0, b = 0;
    for (int i = 0; i < 4; i++) {
        a += used_mask[static_cast<size_t>(i)] ? 1 : 0;
        b += used_mask[static_cast<size_t>(i + 4)] ? 1 : 0;
    }
    return std::max(a, b) >= 3;
}

// gate_detector._observation_verified, the DET_CORNERS_V2 branch
bool v2_verified(const V2Obs& o) {
    if (o.far_bearing) return o.verdict != "reject" || (o.verdict_reason && *o.verdict_reason == "no_evidence");
    return o.verdict != "reject" && (o.pose_trusted || o.n_corners >= 2);
}

// ------------------------------------------------------------------ publisher -----
V2Publisher::V2Publisher(const PublishConfig& cfg, const gn::Config& cam, PipelineV2& filt)
    : cfg_(cfg), cam_(cam_only(cam)), filt_(filt), chroma_filter_(filt.filter()), union_filter_(filt.filter()), cref_filter_(filt.filter()) {}

// GateDetector._v2_observation
V2Obs V2Publisher::observation(const GateCorners& g, const V2Verdict& v, const aigp::Upright* up) const {
    V2Obs o;
    const GateCandidate& cand = g.cand;
    bool present[8];
    int n = 0;
    for (int i = 0; i < 8; i++) {
        const float u = g.uv8[static_cast<size_t>(i)].x, w = g.uv8[static_cast<size_t>(i)].y;
        o.uv8[2 * i] = u;
        o.uv8[2 * i + 1] = w;
        o.vis8[i] = g.vis8[static_cast<size_t>(i)];
        present[i] = std::isfinite(u) && std::isfinite(w);
        n += present[i] ? 1 : 0;
    }
    o.n_corners = n;
    for (int i = 0; i < 4; i++) o.bbox[i] = static_cast<double>(cand.bbox[i]);
    o.area_px = cand.area_px;

    // corners_px: the outer square, else the complete inner one, never a mix
    const char* square;
    if (present[4] && present[5] && present[6] && present[7]) {
        for (int i = 0; i < 8; i++) o.corners[i] = static_cast<double>(o.uv8[8 + i]);
        o.has_corners = true;
        square = "+outer";
    } else if (present[0] && present[1] && present[2] && present[3]) {
        for (int i = 0; i < 8; i++) o.corners[i] = static_cast<double>(o.uv8[i]);
        o.has_corners = true;
        square = "+inner";
    } else {
        square = "+mixed";
    }

    // The x-ray arm: its pose, normal and corners are evidence for its gates, never published.
    o.xray = !g.reasons.empty() && g.reasons[0] == kXRAY;
    o.chroma = std::find(g.cand.trace.begin(), g.cand.trace.end(), std::string(kV3CHROMA)) != g.cand.trace.end();
    o.v3union = std::find(g.cand.trace.begin(), g.cand.trace.end(), std::string(kV3UNION)) != g.cand.trace.end();
    o.cref = std::find(g.cand.trace.begin(), g.cand.trace.end(), std::string(kV3CREF)) != g.cand.trace.end();
    if (o.xray) o.has_corners = false;
    const bool has_pose = g.pose.has_value() && !o.xray;
    o.pose_trusted = g.pose_trusted && !o.xray;
    o.gravity = has_pose && g.pose->gravity;
    o.far_bearing = (cfg_.far_bearing && !g.reasons.empty() && g.reasons[0] == kFAR_BEARING) || o.xray;
    o.method = o.xray ? std::string("v2+xray")
             : o.far_bearing ? std::string("v2+farbearing")
                             : std::string("v2+") + (has_pose ? "pnp" : "corners") +
                                   (o.pose_trusted ? "+trusted" : "") + square;
    if (n) {
        // uv8[present].mean(axis=0): float32, the rows added in order, then / n in float32
        float su = 0.0f, sv = 0.0f;
        for (int i = 0; i < 8; i++)
            if (present[i]) {
                su = su + o.uv8[2 * i];
                sv = sv + o.uv8[2 * i + 1];
            }
        const float fn = static_cast<float>(n);
        o.center[0] = static_cast<double>(su / fn);
        o.center[1] = static_cast<double>(sv / fn);
        o.has_center = true;
    }
    if (o.xray) {          // the arm's centre: the opening centroid, or the gates' median centre
        const double cu = static_cast<double>(g.centre_uv.x), cv_ = static_cast<double>(g.centre_uv.y);
        if (std::isfinite(cu) && std::isfinite(cv_)) {
            o.center[0] = cu;
            o.center[1] = cv_;
            o.has_center = true;
        }
    } else if (o.far_bearing && !o.has_center) {
        const double cu = static_cast<double>(g.centre_uv.x), cv_ = static_cast<double>(g.centre_uv.y);
        if (std::isfinite(cu) && std::isfinite(cv_)) {
            o.center[0] = cu;
            o.center[1] = cv_;
            o.has_center = true;
        }
    }

    // DET_V3_SUBSET_CENTRE: a pose-less sighting's bearing IS its centre, and the mean of an incomplete
    // corner set is not the gate's (gate_detector._v2_observation). Off: the mean, as flown.
    if (cfg_.subset_centre && !has_pose && !o.xray && !o.far_bearing && !o.has_corners && n >= 2) {
        double c[2];
        if (subset_centre(o.uv8, present, cfg_.inner_half_m, 0.5 * cfg_.outer_size_m, c)) {
            o.center[0] = c[0];
            o.center[1] = c[1];
            o.has_center = true;
        }
        // DET_V3_SUBSET_CENTRE_MAX_SHEAR: the affine those corners fix must be one a gate can show
        if (cfg_.subset_centre_max_shear > 0.0) {
            const double cs = subset_affine_cos(o.uv8, present, cfg_.inner_half_m, 0.5 * cfg_.outer_size_m);
            if (std::isfinite(cs) && cs > cfg_.subset_centre_max_shear) o.subset_inconsistent = true;
        }
        // DET_V3_SUBSET_CENTRE_MAX_STRETCH: ...nor one that draws the gate's horizontal axis longer than its vertical
        if (cfg_.subset_centre_max_stretch > 0.0) {
            const double st = subset_affine_stretch(o.uv8, present, cfg_.inner_half_m, 0.5 * cfg_.outer_size_m);
            if (!(st <= cfg_.subset_centre_max_stretch) && !std::isnan(st)) o.subset_inconsistent = true;
        }
    }

    if (has_pose) {
        const SubsetSolution& p = *g.pose;
        const double pos_cam[3] = {p.tvec[2], p.tvec[0], p.tvec[1]};        // _cv_cam_to_module_cam
        cam_.camera_pos_to_body(pos_cam, o.pos);
        const double n_cam[3] = {p.normal_cam[2], p.normal_cam[0], p.normal_cam[1]};
        cam_.camera_to_body(n_cam, o.normal);
        o.has_normal = true;
        o.range_m = npc::norm3(o.pos);
        o.az = std::atan2(o.pos[1], o.pos[0]);
        o.el = std::atan2(o.pos[2], o.pos[0]);
        o.reproj = p.rms_px;
        o.reproj_max = p.reproj_max_px;
        o.has_reproj = true;
        const bool normal_ok = aigp::tilt_body(o.normal, up) <= cfg_.max_normal_tilt_z;
        o.range_trusted = o.pose_trusted && o.range_m <= cfg_.reliable_range_m && normal_ok;
        // DET_V2_RING_SPAN: a fit that spans no ring (a 2+2 edge strip) is a bearing
        if (cfg_.ring_span && o.range_trusted && !ring_span_ok(p.used_mask)) o.range_trusted = false;
        if (cfg_.far_bearing && o.range_m > cfg_.far_bearing_window_m) o.range_trusted = false;
        // DET_V2_BEARING_NO_NORMAL: the fit's range refused -> its attitude too; the bearing alone goes out
        if (cfg_.bearing_no_normal && !o.range_trusted) o.has_normal = false;
    } else {
        cam_.backproject_bbox(o.bbox[0], o.bbox[1], o.bbox[2], o.bbox[3], cfg_.outer_size_m, o.range_m, o.az,
                              o.el, o.pos);
        if (o.far_bearing) {
            const double side = cand.est_outer_side_px;
            if (side > 0.0) o.range_m = cfg_.FX * cfg_.outer_size_m / side;
        }
        if (o.has_center) cam_.nf_backproject(o.center, o.range_m, o.az, o.el, o.pos);
        o.range_trusted = false;
    }

    const double frac = range_sigma_frac(o.area_px, cfg_);
    if (std::isfinite(frac) && std::isfinite(o.range_m)) {
        o.range_sigma = frac * o.range_m;
        o.has_sigma = true;
    }
    o.opening_center = o.far_bearing ? (cand.hole_pts.has_value() || (!cand.clipped && !cand.merged_junk))
                                     : n > 0;
    o.opening_verified = cand.opening_ok;
    o.verdict = v.label;
    o.verdict_score = v.score;
    o.verdict_reason = v.reason;
    o.merged_junk = cand.merged_junk;
    o.split_from = cand.split_from;
    o.stacked_half = cand.stacked_half;
    return o;
}

// GateDetector._v2_published: detect_and_observe_v2 -> _v2_localize -> the publish gate -> _v2_cap
PublishResult V2Publisher::publish(const std::vector<GateCorners>& gcs, const std::vector<V2Verdict>& verdicts,
                                   const cv::Mat& img_bgr, double budget_ms, const aigp::Upright* up) {
    using clk = std::chrono::steady_clock;
    PublishResult r;
    const auto t0 = clk::now();

    // detect_and_observe_v2: the pairs largest first (sorted(..., reverse=True) is stable)
    std::vector<size_t> order(gcs.size());
    std::iota(order.begin(), order.end(), size_t(0));
    std::stable_sort(order.begin(), order.end(),
                     [&](size_t a, size_t b) { return gcs[a].cand.area_px > gcs[b].cand.area_px; });
    const bool budget = budget_ms > 0.0;
    const auto t_dead = t0 + std::chrono::duration_cast<clk::duration>(
                                 std::chrono::duration<double, std::milli>(budget ? budget_ms : 0.0));
    for (size_t k = 0; k < order.size(); k++) {
        if (budget && k > 0 && clk::now() > t_dead) {
            r.truncated_at = static_cast<int>(k);
            break;
        }
        const size_t i = order[k];
        V2Verdict v = i < verdicts.size() ? verdicts[i] : V2Verdict{"gate", std::nan(""), std::nullopt};
        V2Obs o = observation(gcs[i], v, up);
        o.gc = i;
        r.all.push_back(std::move(o));
    }
    std::stable_sort(r.all.begin(), r.all.end(), [](const V2Obs& a, const V2Obs& b) { return a.area_px > b.area_px; });

    // _v2_localize: every observation has its GateCorners, so the whole list goes in
    if (cfg_.localize_filter && !r.all.empty()) {
        const int k = filter_k_++;
        try {
            // Two lists: the flown candidates (exactly the list the flown filter always saw) and
            // DET_V3_SEG_CHROMA's (empty with the arm off), each through its own filter.
            // ...and DET_V3_UNION_ARMS' (pass 2; empty with the arm off), through a third.
            // ...and DET_V3_CREF's (pass 3; empty with it off), through a fourth.
            for (int pass = 0; pass < 4; pass++) {
                std::vector<GateCorners> fg;
                std::vector<std::string> labels;
                std::vector<size_t> idx;
                fg.reserve(r.all.size());
                for (size_t q = 0; q < r.all.size(); q++) {
                    const V2Obs& o = r.all[q];
                    const int cat = o.cref ? 3 : o.v3union ? 2 : o.chroma ? 1 : 0;
                    if (cat != pass) continue;
                    idx.push_back(q);
                    fg.push_back(gcs[o.gc]);
                    if (o.xray) {      // the filter sees no pose on an x-ray candidate: its tracks are untouched
                        fg.back().pose.reset();
                        fg.back().pose_trusted = false;
                    }
                    labels.push_back(o.verdict.empty() ? std::string("gate") : o.verdict);
                }
                if (pass >= 1 && fg.empty()) continue;
                LocalizeFilter& lf = pass == 0 ? filt_.filter() : pass == 1 ? chroma_filter_
                                   : pass == 2 ? union_filter_ : cref_filter_;
                const auto res = lf.update(k, fg, labels, cfg_.FX, img_bgr, filt_.judge(),
                                           filt_.frame_dom(img_bgr), up);
                r.filter_ran = true;
                for (size_t j = 0; j < idx.size() && j < res.size(); j++) {
                    V2Obs& o = r.all[idx[j]];
                    o.localize_reason = res[j].second;
                    if (res[j].first || !o.range_trusted) continue;
                    o.range_trusted = false;          // refused: the range and the attitude, not the bearing
                    o.has_normal = false;
                    r.demoted++;
                }
            }
        } catch (const std::exception& e) {
            r.filter_error = e.what();
        }
    }

    // the publish gate
    std::vector<int> cur, xr, ch, un, cr;   // cr: DET_V3_CREF's  // xr: the x-ray arm's, outside the caps (empty with it off);
                                       // ch: DET_V3_SEG_CHROMA's, outside the caps (empty with it off)
                                       // un: DET_V3_UNION_ARMS', outside the caps (empty with it off)
    for (size_t j = 0; j < r.all.size(); j++)
        if ((!cfg_.verified_only || v2_verified(r.all[j])) && !r.all[j].subset_inconsistent)
            (r.all[j].xray ? xr : r.all[j].cref ? cr : r.all[j].v3union ? un : r.all[j].chroma ? ch : cur).push_back(static_cast<int>(j));

    // _v2_cap
    if (!cur.empty()) {
        const size_t n0 = cur.size();
        std::vector<int> ranged;
        for (int j : cur)
            if (r.all[static_cast<size_t>(j)].range_trusted && !r.all[static_cast<size_t>(j)].gravity) ranged.push_back(j);
        if (!ranged.empty() && cfg_.max_bearing != 0) {
            std::vector<int> keep;
            for (int j : cur) {
                const V2Obs& o = r.all[static_cast<size_t>(j)];
                bool drop = false;
                if (!o.range_trusted)
                    for (int b : ranged)
                        if (bbox_iou(o.bbox, r.all[static_cast<size_t>(b)].bbox) > cfg_.merge_iou) {
                            drop = true;
                            break;
                        }
                if (!drop) keep.push_back(j);
            }
            cur.swap(keep);
        }
        if (cfg_.max_bearing >= 0) {
            std::vector<int> kept;
            long n_bear = 0;
            for (int j : cur) {
                const V2Obs& o = r.all[static_cast<size_t>(j)];
                if (!o.range_trusted && !o.stacked_half) {
                    if (n_bear >= cfg_.max_bearing) continue;
                    n_bear++;
                }
                kept.push_back(j);
            }
            cur.swap(kept);
        }
        if (cfg_.max_sightings > 0 && static_cast<long>(cur.size()) > cfg_.max_sightings)
            cur.resize(static_cast<size_t>(cfg_.max_sightings));
        r.capped = static_cast<long>(n0 - cur.size());
    }
    // DET_V3_SEG_CHROMA: a chroma sighting goes out only where no published flown v2 sighting
    // (nor an earlier chroma one) is the SAME blob -- bbox IoU > merge_iou (DET_MERGE_IOU, the
    // flown "same blob" test). A flown FRAGMENT of the gate does not block the whole one.
    // DET_V3_CREF: a flown sighting whose normal is tilted past cref_tilt_sin does not block (below)
    const size_t n_flown = cur.size();
    auto upright = [&](const V2Obs& q) {
        return !q.has_normal || aigp::tilt_body(q.normal, up) <= cfg_.cref_tilt_sin;
    };
    const bool bypass_ch = cfg_.chroma_bypass_tilted && cfg_.cref_tilt_sin > 0.0;
    for (int j : ch) {
        bool hit = false;
        for (size_t q = 0; q < cur.size() && !hit; q++) {
            const V2Obs& o = r.all[static_cast<size_t>(cur[q])];
            hit = bbox_iou(r.all[static_cast<size_t>(j)].bbox, o.bbox) > cfg_.chroma_same_blob_iou &&
                  !(bypass_ch && q < n_flown && !upright(o));
        }
        if (!hit) cur.push_back(j);
    }
    // DET_V3_CREF: a re-refined flown candidate goes out where no published sighting with an UPRIGHT
    // normal (flown, chroma, or an earlier one of these) is the same blob; its own tilted original
    // does not block it
    if (cfg_.cref_tilt_sin > 0.0)
        for (int j : cr) {
            bool hit = false;
            for (size_t q = 0; q < cur.size() && !hit; q++) {
                const V2Obs& o = r.all[static_cast<size_t>(cur[q])];
                hit = bbox_iou(r.all[static_cast<size_t>(j)].bbox, o.bbox) > cfg_.merge_iou && upright(o);
            }
            if (!hit) cur.push_back(j);
        }
    // DET_V3_UNION_ARMS: the same rule, after the chroma ones (gate_detector.observe_all applies the
    // stricter dedup against the classical rows too)
    for (int j : un) {
        bool hit = false;
        for (size_t q = 0; q < cur.size() && !hit; q++)
            hit = bbox_iou(r.all[static_cast<size_t>(j)].bbox, r.all[static_cast<size_t>(cur[q])].bbox) > cfg_.merge_iou;
        if (!hit) cur.push_back(j);
    }
    for (int j : xr) cur.push_back(j);
    r.published = std::move(cur);
    return r;
}

}  // namespace gv2
