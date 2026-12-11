// flight_client/gate_corners_v2.py :1047-1332 -- the PER-CORNER EDGE REFINER (D-84/D-96) and
// the refinement context that carries one red-dominance crop per candidate.
//
// The whole-quad refiner in native/detector/observe.cpp (gate_detector.refine_quad_edges)
// aborts the square when ONE edge cannot be measured. This one cannot: it is one call per
// corner, so a corner whose edges are not measurable simply keeps its coarse value while its
// neighbours are still refined. Lines are fitted in the IDEAL image and the intersection is
// put back in the observed one (D-20).
//
// Dtypes are reproduced where the Python has them: `prof` and everything derived from it is
// FLOAT32, `shift`/`offs`/`ts` are float64, and the one mixed expression
// (shift + offs[j] + f * cfg.ref_step_px) adds a float32 product to a float64 sum.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include <opencv2/imgproc.hpp>

#include "../detector/npcompat.hpp"
#include "corners_internal.hpp"
#include "threads_v2.hpp"

namespace gv2 {
namespace cx {

namespace {

const double kNaN = std::numeric_limits<double>::quiet_NaN();
const double kInf = std::numeric_limits<double>::infinity();

// ---- cv::remap(src, dst, mapx, mapy, INTER_LINEAR, BORDER_REPLICATE) one point at a time (2026-11-21) ----
// edge_crossings' profiles are 32 x 33 samples, two per edge and pass: cv::remap's own cost (the map conversion pass, the
// block set-up, the Mat) was ~5 us of each ~24 us edge on the laptop. OpenCV 4.5's remap of a float image with float maps,
// written out: each map value scaled by INTER_TAB_SIZE (32) and rounded to nearest even (cvRound), its integer part the
// top-left source pixel and its 5 + 5 fraction bits the row of the float bilinear table (initInterTab2D: the outer product of
// (1 - i/32, i/32) in float); a point whose 2 x 2 block lies inside the source sums S00 w0 + S01 w1 + S10 w2 + S11 w3 in that
// order, in float; any other has each of its four coordinates clipped to the source (BORDER_REPLICATE). Built with
// -ffp-contract=off (no fused multiply-add), so the same floats as cv::remap (test_seg_comps RemapPointsAreCvRemap).
struct BilinTab {
    float w[32 * 32][4];
    BilinTab() {
        float t[32][2];
        const float sc = 1.f / 32.f;
        for (int i = 0; i < 32; i++) {
            const float x = static_cast<float>(i) * sc;
            t[i][0] = 1.f - x;
            t[i][1] = x;
        }
        for (int i = 0; i < 32; i++)          // the fraction of y
            for (int j = 0; j < 32; j++)      // of x
                for (int k1 = 0; k1 < 2; k1++)
                    for (int k2 = 0; k2 < 2; k2++) w[i * 32 + j][k1 * 2 + k2] = t[i][k1] * t[j][k2];
    }
};
const BilinTab& bilin_tab() {
    static const BilinTab t;
    return t;
}

}  // namespace

// one cv::remap(INTER_LINEAR, BORDER_REPLICATE) output pixel of the CN-channel float `src` at map point (mx, my)
template <int CN>
inline void remap_point(const cv::Mat& src, float mx, float my, float* out) {
    const int sx = cvRound(mx * 32.f), sy = cvRound(my * 32.f);
    const float* w = bilin_tab().w[(sy & 31) * 32 + (sx & 31)];
    const int x = cv::saturate_cast<short>(sx >> 5), y = cv::saturate_cast<short>(sy >> 5);
    const int W = src.cols, H = src.rows;
    const size_t step = src.step[0] / sizeof(float);
    const float* S0 = src.ptr<float>(0);
    if (static_cast<unsigned>(x) < static_cast<unsigned>(std::max(W - 1, 0)) &&
        static_cast<unsigned>(y) < static_cast<unsigned>(std::max(H - 1, 0))) {
        const float* S = S0 + static_cast<size_t>(y) * step + static_cast<size_t>(x) * CN;
        for (int k = 0; k < CN; k++) out[k] = S[k] * w[0] + S[k + CN] * w[1] + S[step + k] * w[2] + S[step + k + CN] * w[3];
        return;
    }
    const auto clip = [](int v, int b) { return v >= 0 ? (v < b ? v : b - 1) : 0; };
    const int x0 = clip(x, W), x1 = clip(x + 1, W), y0 = clip(y, H), y1 = clip(y + 1, H);
    for (int k = 0; k < CN; k++) {
        const float v0 = S0[static_cast<size_t>(y0) * step + static_cast<size_t>(x0) * CN + k];
        const float v1 = S0[static_cast<size_t>(y0) * step + static_cast<size_t>(x1) * CN + k];
        const float v2 = S0[static_cast<size_t>(y1) * step + static_cast<size_t>(x0) * CN + k];
        const float v3 = S0[static_cast<size_t>(y1) * step + static_cast<size_t>(x1) * CN + k];
        out[k] = v0 * w[0] + v1 * w[1] + v2 * w[2] + v3 * w[3];
    }
}

void remap_points(const cv::Mat& src, const cv::Mat& mapx, const cv::Mat& mapy, cv::Mat& dst) {
    const int cn = src.channels();
    dst.create(mapx.size(), src.type());
    for (int r = 0; r < mapx.rows; r++) {
        const float* mx = mapx.ptr<float>(r);
        const float* my = mapy.ptr<float>(r);
        float* d = dst.ptr<float>(r);
        if (cn == 3)
            for (int c = 0; c < mapx.cols; c++) remap_point<3>(src, mx[c], my[c], d + 3 * c);
        else
            for (int c = 0; c < mapx.cols; c++) remap_point<1>(src, mx[c], my[c], d + c);
    }
}

// ==========================================================================================
// DET_V3_REFINE_LINEAR's tone curve (CornerConfig::refine_linear, docs/V3_XRAY.md 5b).
// lin(y) = beta + (1 - beta) * y^gamma, y = pixel / 255, scaled back to 0..255. The two
// constants are COPIED from tools/learned/augment/sensor.py (`ToneCurve`, `fit_tone`, the "gamma
// + toe" model) on branch learned-detector-blur, commit 31428d0: gamma 1.241, beta 0.0153, fitted
// there on the exposure ladders. Change them there first and copy them here.
// ==========================================================================================
static const double kTONE_GAMMA = 1.241;
static const double kTONE_BETA = 0.0153;

}  // namespace cx

const float* tone_lut_v3() {
    static const std::vector<float> lut = [] {
        std::vector<float> t(256);
        for (int v = 0; v < 256; v++)
            t[static_cast<size_t>(v)] = static_cast<float>(
                255.0 * (cx::kTONE_BETA + (1.0 - cx::kTONE_BETA) * std::pow(v / 255.0, cx::kTONE_GAMMA)));
        return t;
    }();
    return lut.data();
}

namespace cx {

// DET_V3_CREF (CornerConfig::refine_chroma): the crop's tone-linearised R, max(G, B) and R + G + B as
// one CV_32FC3, box-averaged over refine_chroma_box px (symmetric, so an edge does not move; the noise
// floor edge_crossings applies is the averaged one, variance / box^2). edge_crossings takes the
// chromaticity and the crossing from these.
void chroma_planes_f32(const cv::Mat& img_bgr, const CornerConfig& cfg, cv::Mat& out) {
    CV_Assert(img_bgr.type() == CV_8UC3);
    const float* lut = tone_lut_v3();
    const int bx = std::max(1, cfg.refine_chroma_box);
    out.create(img_bgr.rows, img_bgr.cols, CV_32FC3);
    for (int y = 0; y < img_bgr.rows; y++) {
        const uint8_t* p = img_bgr.ptr<uint8_t>(y);
        float* o = out.ptr<float>(y);
        for (int x = 0; x < img_bgr.cols; x++) {
            const float B = lut[p[3 * x]], G = lut[p[3 * x + 1]], R = lut[p[3 * x + 2]];
            o[3 * x] = R;
            o[3 * x + 1] = G > B ? G : B;
            o[3 * x + 2] = R + G + B;
        }
    }
    if (bx > 1) cv::boxFilter(out, out, -1, cv::Size(bx, bx), cv::Point(-1, -1), true, cv::BORDER_REPLICATE);
}

void red_dominance_linear_f32(const cv::Mat& img_bgr, cv::Mat& out) {
    CV_Assert(img_bgr.type() == CV_8UC3);
    const float* lut = tone_lut_v3();
    out.create(img_bgr.rows, img_bgr.cols, CV_32F);
    for (int y = 0; y < img_bgr.rows; y++) {
        const unsigned char* src = img_bgr.ptr<unsigned char>(y);
        float* dst = out.ptr<float>(y);
        for (int x = 0; x < img_bgr.cols; x++) {
            // lin is monotone, so max(lin(g), lin(b)) = lin(max(g, b))
            const unsigned char b = src[3 * x], g = src[3 * x + 1], r = src[3 * x + 2];
            dst[x] = lut[r] - lut[b > g ? b : g];
        }
    }
}

// ==========================================================================================
// py _edge_crossings (:1047): half-contrast crossings of ONE edge leaving `corner` along the
// unit `d`. Two passes; the second re-centres each profile on the first crossing so that both
// plateaus are measured the same distance from the edge.
// ==========================================================================================
bool edge_geom(bool chroma, const cv::Point2d& lo, const cv::Point2d& hi, const cv::Point2d& corner, const cv::Point2d& d,
               const cv::Point2d& n_red, double arm_px, const CornerConfig& cfg, int n_samples, EdgeGeom& g) {
    const double* arm_frac = cfg.refine_arm_frac;
    if (!std::isfinite(arm_px) || arm_px <= 0.0) return false;            // py :1062
    // py :1075 -- the capture window scales with the edge, capped well inside the ring
    // DET_V3_CREF: `dom` is the 3-plane chroma crop (chroma_planes_f32) on the fallback pass
    const double half_w =
        chroma
            // DET_V3_CREF: wide enough to reach an edge the coarse quad missed, bounded by the edge
            ? std::max(cfg.ref_half_w_px, std::min(cfg.refine_chroma_half_w_max, cfg.refine_chroma_arm_frac * arm_px))
            : std::min(cfg.ref_half_w_max, std::max(cfg.ref_half_w_px, cfg.ref_half_w_frac * arm_px));
    const cv::Point2d n_out(-n_red.x, -n_red.y);
    double t_hi = arm_frac[1] * arm_px;
    const double lo_a[2] = {lo.x, lo.y};
    const double hi_a[2] = {hi.x, hi.y};
    const double d_a[2] = {d.x, d.y};
    for (int which = 0; which < 2; which++) {                             // py :1079
        const double sgn = (which == 0) ? 1.0 : -1.0;
        const double end[2] = {corner.x + sgn * half_w * n_out.x,
                               corner.y + sgn * half_w * n_out.y};
        for (int axis = 0; axis < 2; axis++) {
            if (std::fabs(d_a[axis]) < 1e-9) {
                if (end[axis] < lo_a[axis] || end[axis] > hi_a[axis]) return false;
                continue;
            }
            const double bound = (d_a[axis] > 0.0) ? hi_a[axis] : lo_a[axis];
            const double t_exit = (bound - end[axis]) / d_a[axis];
            if (t_exit < t_hi) t_hi = t_exit;                             // py: min(t_hi, ...)
        }
    }
    double t_lo = arm_frac[0] * arm_px;
    if (t_hi - t_lo < cfg.ref_min_arm_px) {
        // py :1088-1104 -- a CLIPPED edge may have only a stub in frame; the corner end is
        // given back, reluctantly, rather than refusing the corner.
        t_lo = cfg.ref_arm_fallback_lo * arm_px;
        if (t_hi - t_lo < cfg.ref_min_arm_px) return false;
    }
    // APPROXIMATION (SpeedConfig::refine_samples > 0): fewer profiles across the SAME
    // t range, so every profile is still np.linspace(t_lo, t_hi, nt) -- the sampled
    // positions move, the crossing test, the contrast bar and the TLS fit do not.
    const int nt = (n_samples > 0) ? n_samples : cfg.ref_samples;
    std::vector<double> ts;
    np_linspace(t_lo, t_hi, nt, ts);
    std::vector<double>& base = g.base;
    base.assign(2 * static_cast<size_t>(nt), 0.0);
    for (int k = 0; k < nt; k++) {
        base[2 * static_cast<size_t>(k)] = corner.x + ts[static_cast<size_t>(k)] * d.x;
        base[2 * static_cast<size_t>(k) + 1] = corner.y + ts[static_cast<size_t>(k)] * d.y;
    }
    const double step = std::max(cfg.ref_step_px, half_w / 16.0);
    std::vector<double>& offs = g.offs;
    np_arange(-half_w, half_w + 1e-6, step, offs);
    const int no = static_cast<int>(offs.size());
    if (no < 2) return false;
    int n_in = std::max(2, py_round_int(0.5 * half_w / step));
    if (n_in > no) n_in = no;
    g.n_out = n_out;
    g.nt = nt;
    g.no = no;
    g.n_in = n_in;
    g.half_w = half_w;
    g.step = step;
    g.chroma = chroma;
    return true;
}

void edge_points(const EdgeGeom& g, const double* shift, const char* valid, Pts2d& out) {
    // py :1143 -- `base[valid] + shift[valid, None] * n_out`
    out.clear();
    out.reserve(static_cast<size_t>(g.nt));
    for (int k = 0; k < g.nt; k++) {
        if (!valid[static_cast<size_t>(k)]) continue;
        const double sh = shift[static_cast<size_t>(k)];
        out.push_back(cv::Point2d(g.base[2 * static_cast<size_t>(k)] + sh * g.n_out.x,
                                  g.base[2 * static_cast<size_t>(k) + 1] + sh * g.n_out.y));
    }
}

bool edge_crossings(const cv::Mat& dom, const cv::Point2d& origin, const cv::Point2d& lo,
                    const cv::Point2d& hi, const cv::Point2d& corner, const cv::Point2d& d,
                    const cv::Point2d& n_red, double arm_px, const CornerConfig& cfg,
                    Pts2d& out, int n_samples) {
    ProfTimer _ptx(PV_REF_XING);
    out.clear();
    const bool chroma = dom.type() == CV_32FC3;
    EdgeGeom g;
    if (!edge_geom(chroma, lo, hi, corner, d, n_red, arm_px, cfg, n_samples, g)) return false;
    const std::vector<double>& base = g.base;
    const std::vector<double>& offs = g.offs;
    const cv::Point2d n_out = g.n_out;
    const int nt = g.nt, no = g.no, n_in = g.n_in;
    const double step = g.step;
    std::vector<double> shift(static_cast<size_t>(nt), 0.0);
    std::vector<char> valid(static_cast<size_t>(nt), 1);
    cv::Mat prof(nt, no, dom.type());
    std::vector<float> tmp(static_cast<size_t>(n_in));
    const float cnb = static_cast<float>(std::max(1, cfg.refine_chroma_box) * std::max(1, cfg.refine_chroma_box));
    const float ck2 = static_cast<float>(cfg.refine_chroma_noise_k * cfg.refine_chroma_noise_k);
    const float ca = static_cast<float>(cfg.refine_chroma_noise_a) / cnb;
    const float cb2 = static_cast<float>(2.0 * cfg.refine_chroma_noise_b) / cnb;
    std::vector<float> sp(static_cast<size_t>(no));
    std::vector<char> found(static_cast<size_t>(nt), 0);
    std::vector<int> jmin(static_cast<size_t>(nt), 0);
    std::vector<float> s0v(static_cast<size_t>(nt), 0.0f);
    std::vector<float> s1v(static_cast<size_t>(nt), 0.0f);

    for (int pass = 0; pass < 2; pass++) {
        // py :1114-1118 -- the profile must lie wholly inside the crop `dom` covers
        // (2026-11-21) the profiles sampled where they are made: no map Mats, no separate remap pass. A profile's points are
        // cx + offs[j] n_out with offs increasing, so in floating point too each coordinate is monotone in j and its min and
        // max are the two ends (the inside test); a NaN shift is never valid whatever the test says. Each point is sampled
        // at the map value the map Mats held (the float of point - origin) by remap_point: cv::remap's floats.
        int n_valid = 0;
        for (int k = 0; k < nt; k++) {
            const double sh = shift[static_cast<size_t>(k)];
            if (!valid[static_cast<size_t>(k)] || !std::isfinite(sh)) {
                valid[static_cast<size_t>(k)] = 0;
                continue;
            }
            const double cx = base[2 * static_cast<size_t>(k)] + sh * n_out.x;
            const double cy = base[2 * static_cast<size_t>(k) + 1] + sh * n_out.y;
            const double x0 = cx + offs[0] * n_out.x, x1 = cx + offs[static_cast<size_t>(no - 1)] * n_out.x;
            const double y0 = cy + offs[0] * n_out.y, y1 = cy + offs[static_cast<size_t>(no - 1)] * n_out.y;
            // NaN anywhere is not inside -- as numpy's min()/max() propagate NaN and NaN >= x is False (std::min does not
            // propagate it, hence the explicit test).
            const bool inside = std::isfinite(x0) && std::isfinite(x1) && std::isfinite(y0) && std::isfinite(y1) &&
                                (std::min(x0, x1) >= lo.x) && (std::min(y0, y1) >= lo.y) && (std::max(x0, x1) <= hi.x) &&
                                (std::max(y0, y1) <= hi.y);
            valid[static_cast<size_t>(k)] = inside ? 1 : 0;
            if (inside) n_valid++;
        }
        if (n_valid < cfg.ref_min_pts) return false;                         // py :1119
        {
            ProfTimer _ptr(PV_REF_REMAP);
            const int cn = dom.channels();
            // py :1121 -- `safe = np.where(valid, pts, corner)`: an invalid profile is sampled at the corner
            float at_corner[3] = {0.f, 0.f, 0.f};
            const float sx = static_cast<float>(corner.x - origin.x), sy = static_cast<float>(corner.y - origin.y);
            if (cn == 3) remap_point<3>(dom, sx, sy, at_corner);
            else remap_point<1>(dom, sx, sy, at_corner);
            for (int k = 0; k < nt; k++) {
                float* pr = prof.ptr<float>(k);
                if (!valid[static_cast<size_t>(k)]) {
                    for (int j = 0; j < no; j++)
                        for (int c = 0; c < cn; c++) pr[j * cn + c] = at_corner[c];
                    continue;
                }
                const double sh = shift[static_cast<size_t>(k)];
                const double cx = base[2 * static_cast<size_t>(k)] + sh * n_out.x;
                const double cy = base[2 * static_cast<size_t>(k) + 1] + sh * n_out.y;
                for (int j = 0; j < no; j++) {
                    const double px = cx + offs[static_cast<size_t>(j)] * n_out.x;
                    const double py = cy + offs[static_cast<size_t>(j)] * n_out.y;
                    const float mx = static_cast<float>(px - origin.x), my = static_cast<float>(py - origin.y);
                    if (cn == 3) remap_point<3>(dom, mx, my, pr + 3 * j);
                    else remap_point<1>(dom, mx, my, pr + j);
                }
            }
        }

        int n_found = 0;
        for (int k = 0; k < nt; k++) {
            float contrast;
            if (!chroma) {
            const float* pr = prof.ptr<float>(k);
            for (int q = 0; q < n_in; q++) tmp[static_cast<size_t>(q)] = pr[q];
            std::sort(tmp.begin(), tmp.end());                            // np.sort, red side
            const float red = 0.5f * (tmp[static_cast<size_t>((n_in - 1) / 2)] +
                                      tmp[static_cast<size_t>(n_in / 2)]);
            for (int q = 0; q < n_in; q++) tmp[static_cast<size_t>(q)] = pr[no - n_in + q];
            std::sort(tmp.begin(), tmp.end());                            // the other side
            const float other = 0.5f * (tmp[static_cast<size_t>((n_in - 1) / 2)] +
                                        tmp[static_cast<size_t>(n_in / 2)]);
            contrast = red - other;
            const float half = 0.5f * (red + other);
            for (int j = 0; j < no; j++) sp[static_cast<size_t>(j)] = pr[j] - half;
            } else {
                // DET_V3_CREF: the planes are (R, max(G, B), R + G + B), linear. The plateaus are judged
                // in chromaticity r = R / S (shadow does not change it), the red one must clear the
                // chroma test's noise floor, and the crossing is where R - t S = 0 with t the r of the
                // 50/50 mix of the two plateaus: R - t S is LINEAR in the mix, so a blurred edge
                // crosses at its middle. (The half-level of r itself is pulled toward the darker side
                // by the ratio: ~2-3 px on a 5 px edge, measured on the synthetic scene.)
                const cv::Vec3f* pr = prof.ptr<cv::Vec3f>(k);
                auto med = [&](int o, int c) {
                    for (int q = 0; q < n_in; q++) tmp[static_cast<size_t>(q)] = pr[o + q][c];
                    std::sort(tmp.begin(), tmp.end());
                    return 0.5f * (tmp[static_cast<size_t>((n_in - 1) / 2)] + tmp[static_cast<size_t>(n_in / 2)]);
                };
                const float Ri = med(0, 0), Mi = med(0, 1), Si = med(0, 2);
                const float Ro = med(no - n_in, 0), So = med(no - n_in, 2);
                const float di = Ri - Mi;
                const bool loud = di > 0.0f && di * di >= ck2 * (ca * Ri + ca * Mi + cb2) && Si > 0.0f && So > 0.0f;
                contrast = loud ? 255.0f * (Ri / Si - Ro / So) : -1.0f;
                const float t = loud ? (Ri + Ro) / (Si + So) : 0.0f;
                for (int j = 0; j < no; j++) sp[static_cast<size_t>(j)] = pr[j][0] - t * pr[j][2];
            }
            // py :1132-1134 -- the crossing NEAREST the profile centre
            int jb = 0;
            double cb = kInf;
            for (int j = 0; j < no - 1; j++) {
                const bool cross =
                    (sp[static_cast<size_t>(j)] > 0.0f) && (sp[static_cast<size_t>(j + 1)] <= 0.0f);
                const double c = cross ? std::fabs(offs[static_cast<size_t>(j)]) : kInf;
                if (c < cb) {                                             // np.argmin: FIRST
                    cb = c;
                    jb = j;
                }
            }
            const bool f = valid[static_cast<size_t>(k)] && std::isfinite(cb) &&
                           (static_cast<double>(contrast) >= cfg.ref_min_contrast);
            found[static_cast<size_t>(k)] = f ? 1 : 0;
            jmin[static_cast<size_t>(k)] = jb;
            s0v[static_cast<size_t>(k)] = sp[static_cast<size_t>(jb)];
            s1v[static_cast<size_t>(k)] = sp[static_cast<size_t>(std::min(jb + 1, no - 1))];
            if (f) n_found++;
        }
        if (n_found < cfg.ref_min_pts) return false;                         // py :1136
        for (int k = 0; k < nt; k++) {
            const float s0 = s0v[static_cast<size_t>(k)];
            const float s1 = s1v[static_cast<size_t>(k)];
            const float den = (s0 - s1 != 0.0f) ? (s0 - s1) : 1.0f;       // py :1140
            const float f = found[static_cast<size_t>(k)] ? (s0 / den) : 0.0f;
            // float32 product. The flown refiner scales the sub-sample fraction by ref_step_px even when the
            // profile's spacing is the larger half_w / 16 (bit-identical to the Python reference, kept);
            // DET_V3_CREF's wide window uses the spacing it sampled at.
            const float fs = f * static_cast<float>(chroma ? step : cfg.ref_step_px);
            shift[static_cast<size_t>(k)] =
                found[static_cast<size_t>(k)]
                    ? ((shift[static_cast<size_t>(k)] + offs[static_cast<size_t>(jmin[
                           static_cast<size_t>(k)])]) +
                       static_cast<double>(fs))
                    : kNaN;
            valid[static_cast<size_t>(k)] = found[static_cast<size_t>(k)];
        }
    }
    edge_points(g, shift.data(), valid.data(), out);
    return true;
}

// ==========================================================================================
// py _fit_edge_line (:1146): TLS through the crossings in the IDEAL image, outliers dropped.
// ==========================================================================================
bool fit_edge_line(const Pts2d& edge_pts, const Cam& cam, const CornerConfig& cfg, Line2& out) {
    ProfTimer _ptf(PV_REF_FIT);
    Pts2d e;
    cam.undistort(edge_pts, e);
    Line2 ln;
    if (!fit_line_tls(e, ln)) return false;
    const cv::Point2d nrm(ln.d.y, -ln.d.x);
    Pts2d kept;
    kept.reserve(e.size());
    for (size_t i = 0; i < e.size(); i++) {
        const double r = std::fabs(npc::dot2(e[i].x - ln.p.x, e[i].y - ln.p.y, nrm.x, nrm.y));
        if (r <= cfg.ref_resid_px) kept.push_back(e[i]);
    }
    if (kept.size() < static_cast<size_t>(cfg.ref_min_pts)) return false;    // py :1156
    if (kept.size() < e.size()) return fit_line_tls(kept, out);           // py :1158-1159
    out = ln;
    return true;
}

// ==========================================================================================
// py _refine_corner_edges (:1163): ONE corner from its two red edges. NEVER aborts a square.
// ==========================================================================================
bool corner_edges_prep(const cv::Point2d& corner_xy, const cv::Point2d edge_dirs[2], const cv::Point2d red_normals[2],
                       const double arm_px[2], cv::Point2d dirs[2], cv::Point2d nrm[2]) {
    if (!is_finite(corner_xy)) return false;                              // py :1174
    dirs[0] = edge_dirs[0];
    dirs[1] = edge_dirs[1];
    nrm[0] = red_normals[0];
    nrm[1] = red_normals[1];
    double nd[2], nn[2];
    for (int i = 0; i < 2; i++) {                                         // py :1179-1183
        nd[i] = npc::norm2(dirs[i].x, dirs[i].y);
        nn[i] = npc::norm2(nrm[i].x, nrm[i].y);
        if (!is_finite(dirs[i]) || !is_finite(nrm[i]) || !std::isfinite(arm_px[i]) ||
            nd[i] < 1e-9 || nn[i] < 1e-9)
            return false;
    }
    for (int i = 0; i < 2; i++) {                                         // py :1184-1185
        dirs[i] = cv::Point2d(dirs[i].x / nd[i], dirs[i].y / nd[i]);
        nrm[i] = cv::Point2d(nrm[i].x / nn[i], nrm[i].y / nn[i]);
    }
    return true;
}

bool corner_edges_join(const Line2 lines[2], const Cam& cam, cv::Point2d& out_xy) {
    cv::Point2d p;
    if (!line_intersect(lines[0], lines[1], _MIN_SIN, p)) return false;
    if (!is_finite(p)) return false;
    Pts2d one(1), red(1);
    one[0] = p;
    cam.redistort(one, red);                                              // py :1199, D-20
    if (!is_finite(red[0])) return false;
    out_xy = red[0];
    return true;
}

bool refine_corner_edges(const cv::Point2d& corner_xy, const cv::Point2d edge_dirs[2],
                         const cv::Point2d red_normals[2], const double arm_px[2],
                         const Cam& cam, const CornerConfig& cfg, const cv::Mat& dom,
                         const cv::Point2d& origin, const cv::Point2d& lo, const cv::Point2d& hi,
                         cv::Point2d& out_xy, Line2 out_lines[2], int n_samples, const cv::Mat* cplanes) {
    cv::Point2d dirs[2], nrm[2];
    if (!corner_edges_prep(corner_xy, edge_dirs, red_normals, arm_px, dirs, nrm)) return false;
    Pts2d pts;
    for (int i = 0; i < 2; i++) {
        const bool ok_d = edge_crossings(dom, origin, lo, hi, corner_xy, dirs[i], nrm[i], arm_px[i], cfg, pts,
                                         n_samples) &&
                          fit_edge_line(pts, cam, cfg, out_lines[i]);
        if (!cplanes) {
            if (!ok_d) return false;
            continue;
        }
        // DET_V3_CREF: the edge measured on chromaticity as well. A shadow across the bar is an edge in
        // R - max(G, B) INSIDE the red (the lit part against the shaded part), so the dominance's
        // crossing can only err toward the red side; the chromaticity's is taken when the dominance has
        // none, or when it lies more than refine_chroma_prefer_px further toward the non-red side.
        Pts2d pc;
        Line2 lc;
        const bool ok_c = edge_crossings(*cplanes, origin, lo, hi, corner_xy, dirs[i], nrm[i], arm_px[i], cfg, pc,
                                         n_samples) &&
                          fit_edge_line(pc, cam, cfg, lc);
        if (!ok_d && !ok_c) return false;
        auto out_off = [&](const Pts2d& q) {   // mean offset along n_out = -n_red
            double s = 0.0;
            for (const cv::Point2d& p : q) s -= (p.x - corner_xy.x) * nrm[i].x + (p.y - corner_xy.y) * nrm[i].y;
            return q.empty() ? 0.0 : s / static_cast<double>(q.size());
        };
        if (!ok_d || (ok_c && out_off(pc) > out_off(pts) + cfg.refine_chroma_prefer_px)) out_lines[i] = lc;
    }
    return corner_edges_join(out_lines, cam, out_xy);
}

// ==========================================================================================
// py _square_edges (:1205)
// ==========================================================================================
void square_edges(const cv::Point2d quad[4], cv::Point2d dirs[4], double lens[4]) {
    for (int i = 0; i < 4; i++) {
        const int j = (i + 1) % 4;                       // py: `np.roll(q, -1, axis=0) - q`
        const double ex = quad[j].x - quad[i].x;
        const double ey = quad[j].y - quad[i].y;
        const double L = npc::norm2(ex, ey);
        const bool bad = !std::isfinite(L) || (L < 1e-9);
        if (bad) {
            dirs[i] = cv::Point2d(kNaN, kNaN);
            lens[i] = kNaN;
        } else {
            dirs[i] = cv::Point2d(ex / L, ey / L);
            lens[i] = L;
        }
    }
}

// ==========================================================================================
// py _fill_edges (:1219): unknown edges from the CONCENTRIC other square, then from the
// candidate's own size estimate.
// ==========================================================================================
void fill_edges(cv::Point2d dirs[4], double lens[4], const cv::Point2d other_dirs[4],
                const double other_lens[4], double scale, double fallback_len) {
    for (int i = 0; i < 4; i++) {
        if (!is_finite(dirs[i])) {
            if (is_finite(other_dirs[i])) {
                dirs[i] = other_dirs[i];
                if (!std::isfinite(lens[i]) && std::isfinite(other_lens[i]))
                    lens[i] = other_lens[i] * scale;
            }
        }
        if (!std::isfinite(lens[i]) && std::isfinite(fallback_len)) lens[i] = fallback_len;
    }
}

// ==========================================================================================
// py _orient_normal (:1237): point `n` at the RING pixels, using the candidate's own mask.
// ==========================================================================================
cv::Point2d orient_normal(const cv::Mat& mask, const cv::Point2d& p, const cv::Point2d& n,
                          double step) {
    if (mask.empty()) return n;                          // py: `if mask is None: return n`
    const int h = mask.rows, w = mask.cols;
    int score[2] = {0, 0};
    for (int si = 0; si < 2; si++) {
        const double sign = (si == 0) ? 1.0 : -1.0;
        int tot = 0;
        for (int ki = 1; ki <= 3; ki++) {
            const double k = static_cast<double>(ki);
            const double qx = p.x + sign * k * step * n.x;
            const double qy = p.y + sign * k * step * n.y;
            if (std::fabs(qx) > 1e9 || std::fabs(qy) > 1e9) continue;
            const int x = py_round_int(qx), y = py_round_int(qy);
            if (x >= 0 && x < w && y >= 0 && y < h && mask.at<unsigned char>(y, x)) tot++;
        }
        score[si] = tot;
    }
    return (score[1] > score[0]) ? cv::Point2d(-n.x, -n.y) : n;           // py :1257-1258
}

// ==========================================================================================
// py _RefineCtx (:1267)
// ==========================================================================================
RefineCtx::RefineCtx(const cv::Mat& img_bgr, const Cam& cam, const CornerConfig& cfg,
                     const cv::Mat& mask, const double bbox[4], double side_outer,
                     const cv::Mat& dom_frame, bool lazy_dom)
    : cam_(cam), cfg_(cfg), mask_(mask) {
    const int h_img = img_bgr.rows, w_img = img_bgr.cols;
    w = w_img;
    h = h_img;
    cv::Rect crop;
    if (!crop_of(w_img, h_img, cfg, bbox, side_outer, crop)) return;     // py :1286
    const int x0 = crop.x, y0 = crop.y, x1 = crop.x + crop.width, y1 = crop.y + crop.height;
    // DET_V3_CREF: the chroma planes beside the flown crop, for the edges it cannot measure
    if (cfg.refine_chroma) chroma_planes_f32(img_bgr(crop), cfg, cpl_);
    if (cfg.refine_linear) {
        // DET_V3_REFINE_LINEAR: the crop's dominance on linearised pixels, never the frame's
        // 8-bit `dom_frame` (that one stays what the mask and the verdict use).
        red_dominance_linear_f32(img_bgr(crop), dom_);
    } else if (lazy_dom && dom_frame.empty()) {
        img_crop_ = img_bgr(crop);                                        // measure() makes the dominance when it needs it
        dom_ready_ = false;
    } else if (!dom_frame.empty() && dom_frame.rows == h_img && dom_frame.cols == w_img &&
        dom_frame.type() == CV_32F) {
        // The per-frame dom's crop. (2026-11-21) A header on the frame's, not a copy: remap_point reads a crop through its own
        // rows, cols and row step, and replicates the border at the CROP's edge whatever lies past it, so it samples a header
        // exactly as it sampled the standalone copy, without the copy.
        dom_ = dom_frame(crop);
    } else {
        red_dominance_f32(img_bgr(crop), dom_);
    }
    origin_ = cv::Point2d(x0, y0);
    lo_ = cv::Point2d(x0, y0);
    hi_ = cv::Point2d(x1 - 1.0, y1 - 1.0);
    ok = true;
}

bool RefineCtx::crop_of(int w_img, int h_img, const CornerConfig& cfg, const double bbox[4], double side_outer,
                        cv::Rect& crop) {
    const double bx = bbox[0], by = bbox[1], bw = bbox[2], bh = bbox[3];
    // py :1281 -- the arms run INWARD; the only outward reach is the profile half-width and
    // the second pass's re-centring, plus room for a ballooned minAreaRect candidate.
    // DET_V3_CREF: room for the wide chroma window past an edge the mask stopped short of
    const double pad = 0.15 * std::max(side_outer, std::max(bw, bh)) + 16.0 +
                       (cfg.refine_chroma ? cfg.refine_chroma_half_w_max : 0.0);
    const int x0 = static_cast<int>(std::max(0.0, std::floor(bx - pad)));
    const int y0 = static_cast<int>(std::max(0.0, std::floor(by - pad)));
    const int x1 = static_cast<int>(std::min(static_cast<double>(w_img), std::ceil(bx + bw + pad)));
    const int y1 = static_cast<int>(std::min(static_cast<double>(h_img), std::ceil(by + bh + pad)));
    if (x1 - x0 < 8 || y1 - y0 < 8) return false;                         // py :1286
    crop = cv::Rect(x0, y0, x1 - x0, y1 - y0);
    return true;
}

// measure()'s normals and refine_corner_edges' checks, before either edge is measured (the same operations as measure())
bool RefineCtx::measure_in(const cv::Mat& mask, const Req& r, cv::Point2d dirs[2], cv::Point2d nrm[2], double arms[2]) {
    const cv::Point2d d_a = r.d_next;
    const cv::Point2d d_b(-r.d_prev.x, -r.d_prev.y);
    cv::Point2d n_a(-r.d_next.y, r.d_next.x);
    cv::Point2d n_b(-r.d_prev.y, r.d_prev.x);
    if (!r.red_inside) {
        n_a = cv::Point2d(-n_a.x, -n_a.y);
        n_b = cv::Point2d(-n_b.x, -n_b.y);
    }
    n_a = orient_normal(mask, cv::Point2d(r.c.x + 0.25 * r.arm_next * d_a.x, r.c.y + 0.25 * r.arm_next * d_a.y), n_a);
    n_b = orient_normal(mask, cv::Point2d(r.c.x + 0.25 * r.arm_prev * d_b.x, r.c.y + 0.25 * r.arm_prev * d_b.y), n_b);
    const cv::Point2d dd[2] = {d_a, d_b};
    const cv::Point2d nn[2] = {n_a, n_b};
    arms[0] = r.arm_next;
    arms[1] = r.arm_prev;
    return corner_edges_prep(r.c, dd, nn, arms, dirs, nrm);
}

namespace {
bool same_bits(double a, double b) { return std::memcmp(&a, &b, sizeof(double)) == 0; }
bool same_req(const RefineCtx::Req& a, const RefineCtx::Req& b) {
    return a.red_inside == b.red_inside && same_bits(a.c.x, b.c.x) && same_bits(a.c.y, b.c.y) &&
           same_bits(a.d_next.x, b.d_next.x) && same_bits(a.d_next.y, b.d_next.y) && same_bits(a.d_prev.x, b.d_prev.x) &&
           same_bits(a.d_prev.y, b.d_prev.y) && same_bits(a.arm_next, b.arm_next) && same_bits(a.arm_prev, b.arm_prev);
}
}  // namespace

int RefinePlan::find(const RefineCtx::Req& r) const {
    for (size_t i = 0; i < items.size(); i++)
        if (same_req(items[i].r, r)) return static_cast<int>(i);
    return -1;
}

const float* remap_bilin_table() { return &bilin_tab().w[0][0]; }

bool edge_job(const EdgeGeom& g, const cv::Point2d& corner, const cv::Rect& crop, const CornerConfig& cfg, gpu::EdgeJob& J) {
    const cv::Point2d origin(crop.x, crop.y);
    // what the kernel holds (a lane per profile, fixed arrays), the 8-bit dominance only, and a corner sample cvRound can take
    if (g.chroma || g.nt < 1 || g.nt > gpu::kEdgeMaxProf || g.no < 2 || g.no > gpu::kEdgeMaxOffs || g.n_in < 1 ||
        g.n_in > gpu::kEdgeMaxIn || g.n_in > g.no || !(std::fabs(corner.x - origin.x) < 1e6) ||
        !(std::fabs(corner.y - origin.y) < 1e6) || crop.width < 1 || crop.height < 1 || crop.x < 0 || crop.y < 0 ||
        crop.x + crop.width > 4096 || crop.y + crop.height > 4096)   // ke_pos' float test holds below 4096 px
        return false;
    for (int k = 0; k < 2 * g.nt; k++) J.base[k] = g.base[static_cast<size_t>(k)];
    for (int k = 0; k < g.no; k++) J.offs[k] = g.offs[static_cast<size_t>(k)];
    J.nx = g.n_out.x;
    J.ny = g.n_out.y;
    J.ox = origin.x;                                   // RefineCtx origin_, lo_, hi_
    J.oy = origin.y;
    J.lox = origin.x;
    J.loy = origin.y;
    J.hix = crop.x + crop.width - 1.0;
    J.hiy = crop.y + crop.height - 1.0;
    J.cx = corner.x;
    J.cy = corner.y;
    J.min_contrast = cfg.ref_min_contrast;
    J.fstep = static_cast<float>(cfg.ref_step_px);
    J.nt = g.nt;
    J.no = g.no;
    J.n_in = g.n_in;
    J.min_pts = cfg.ref_min_pts;
    J.x0 = crop.x;
    J.y0 = crop.y;
    J.cw = crop.width;
    J.ch = crop.height;
    return true;
}

RefineCtx::Memo RefineCtx::measure_or_plan(const Req& r) const {
    const int i = (plan != nullptr && plan->measured) ? plan->find(r) : -1;
    if (i < 0) return measure(r.c, r.d_next, r.d_prev, r.arm_next, r.arm_prev, r.red_inside);
    // the plan's: the GPU's two passes per edge, then edge_crossings' points, the line fits and the join, as measure() does
    // them (refine_corner_edges without chroma planes: the first edge that fails ends it)
    ProfTimer _pt(PV_COR_CORNER);
    pc_add(PC_REFCORNER, 1);
    pc_add(PC_GPU_USED, 1);
    const RefinePlan::Item& it = plan->items[static_cast<size_t>(i)];
    Memo m;
    try {                                                                 // py: `except cv2.error`
        bool ok = it.prep_ok;
        for (int e = 0; e < 2 && ok; e++) {
            const int j = it.job[e];
            if (!it.geom_ok[e] || j < 0 || !plan->res[static_cast<size_t>(j)].ok) {
                ok = false;
                break;
            }
            const gpu::EdgeRes& er = plan->res[static_cast<size_t>(j)];
            char valid[gpu::kEdgeMaxProf];
            for (int k = 0; k < it.g[e].nt; k++) valid[k] = static_cast<char>((er.valid >> k) & 1u);
            Pts2d pts;
            edge_points(it.g[e], er.shift, valid, pts);
            ok = fit_edge_line(pts, cam_, cfg_, m.lines[e]);
        }
        m.ok = ok && corner_edges_join(m.lines, cam_, m.xy);
    } catch (const cv::Exception&) {
        m.ok = false;
    }
    return m;
}

// py _RefineCtx.corner (:1294). `d_next` is the unit direction of the edge LEAVING the corner
// and `d_prev` of the edge ARRIVING at it, both in the TL->TR->BR->BL sense.
bool RefineCtx::valid_req(const cv::Point2d& c, const cv::Point2d& d_next, const cv::Point2d& d_prev, double arm_next,
                          double arm_prev) const {
    if (!ok) return false;
    return is_finite(c) && is_finite(d_next) && is_finite(d_prev) && std::isfinite(arm_next) &&
           std::isfinite(arm_prev);                                       // py :1305
}

std::string RefineCtx::memo_key(const cv::Point2d& c, const cv::Point2d& d_next, const cv::Point2d& d_prev,
                                double arm_next, double arm_prev, bool red_inside) {
    // py :1309-1313 -- the memo key, so a corner two quad candidates agree on is measured once
    std::string key = py_round_key(c.x, 1);
    key += '|';
    key += py_round_key(c.y, 1);
    key += '|';
    key += py_round_key(std::atan2(d_next.y, d_next.x), 3);
    key += '|';
    key += py_round_key(std::atan2(d_prev.y, d_prev.x), 3);
    key += '|';
    key += py_round_key(arm_next, 0);
    key += '|';
    key += py_round_key(arm_prev, 0);
    key += red_inside ? "|1" : "|0";
    return key;
}

RefineCtx::Memo RefineCtx::measure(const cv::Point2d& c, const cv::Point2d& d_next, const cv::Point2d& d_prev,
                                   double arm_next, double arm_prev, bool red_inside) const {
    ProfTimer _pt(PV_COR_CORNER);
    pc_add(PC_REFCORNER, 1);
    const cv::Point2d d_a = d_next;
    const cv::Point2d d_b(-d_prev.x, -d_prev.y);
    // py :1317-1320 -- the interior of a TL,TR,BR,BL quad in y-DOWN coordinates is on the
    // right-hand side of every edge: n_in = (-dy, dx); negate for the opening.
    cv::Point2d n_a(-d_next.y, d_next.x);
    cv::Point2d n_b(-d_prev.y, d_prev.x);
    if (!red_inside) {
        n_a = cv::Point2d(-n_a.x, -n_a.y);
        n_b = cv::Point2d(-n_b.x, -n_b.y);
    }
    n_a = orient_normal(mask_, cv::Point2d(c.x + 0.25 * arm_next * d_a.x,
                                           c.y + 0.25 * arm_next * d_a.y),
                        n_a);
    n_b = orient_normal(mask_, cv::Point2d(c.x + 0.25 * arm_prev * d_b.x,
                                           c.y + 0.25 * arm_prev * d_b.y),
                        n_b);
    const cv::Point2d dirs[2] = {d_a, d_b};
    const cv::Point2d nrm[2] = {n_a, n_b};
    const double arms[2] = {arm_next, arm_prev};
    Memo m;
    if (!dom_ready_) {                                                    // lazy_dom: one thread per context (net_refine.cpp)
        red_dominance_f32(img_crop_, dom_);
        dom_ready_ = true;
    }
    try {                                                                 // py: `except cv2.error`
        m.ok = refine_corner_edges(c, dirs, nrm, arms, cam_, cfg_, dom_, origin_, lo_, hi_,
                                   m.xy, m.lines, refine_samples, cpl_.empty() ? nullptr : &cpl_);
    } catch (const cv::Exception&) {
        m.ok = false;
    }
    return m;
}

bool RefineCtx::corner(const cv::Point2d& c, const cv::Point2d& d_next,
                       const cv::Point2d& d_prev, double arm_next, double arm_prev,
                       bool red_inside, cv::Point2d& out_xy, Line2 out_lines[2]) const {
    if (!valid_req(c, d_next, d_prev, arm_next, arm_prev)) return false;
    const std::string key = memo_key(c, d_next, d_prev, arm_next, arm_prev, red_inside);
    std::unordered_map<std::string, Memo>& memo = memo_[red_inside ? 1 : 0];
    std::unordered_map<std::string, Memo>::iterator it = memo.find(key);
    if (it != memo.end()) {
        if (it->second.pre) it->second.pre = false;   // prefetch()'s: measure() counted it
        else pc_add(PC_REFMEMO, 1);
        if (!it->second.ok) return false;
        out_xy = it->second.xy;
        out_lines[0] = it->second.lines[0];
        out_lines[1] = it->second.lines[1];
        return true;
    }
    const Memo& stored = (memo[key] = measure_or_plan(Req{c, d_next, d_prev, arm_next, arm_prev, red_inside}));
    if (!stored.ok) return false;
    out_xy = stored.xy;
    out_lines[0] = stored.lines[0];
    out_lines[1] = stored.lines[1];
    return true;
}

void RefineCtx::prefetch(const std::vector<Req>& reqs) const {
    if (pool == nullptr || pool->threads() < 2 || !ok || reqs.size() < 2) return;
    std::vector<std::string> keys;
    std::vector<size_t> todo;
    for (size_t i = 0; i < reqs.size(); i++) {
        const Req& r = reqs[i];
        if (!valid_req(r.c, r.d_next, r.d_prev, r.arm_next, r.arm_prev)) continue;
        std::string k = memo_key(r.c, r.d_next, r.d_prev, r.arm_next, r.arm_prev, r.red_inside);
        if (memo_[r.red_inside ? 1 : 0].count(k) || std::find(keys.begin(), keys.end(), k) != keys.end()) continue;
        keys.push_back(std::move(k));
        todo.push_back(i);
    }
    if (todo.size() < 2) return;
    std::vector<Memo> res(todo.size());
    // (v3_gpu_refine) the planned ones finished here from the GPU's passes (a line fit each), the rest measured on the pool
    std::vector<size_t> cpu;
    for (size_t t = 0; t < todo.size(); t++) {
        const Req& r = reqs[todo[t]];
        if (plan != nullptr && plan->measured && plan->find(r) >= 0) res[t] = measure_or_plan(r);
        else cpu.push_back(t);
    }
    if (cpu.size() == 1) {
        const Req& r = reqs[todo[cpu[0]]];
        res[cpu[0]] = measure(r.c, r.d_next, r.d_prev, r.arm_next, r.arm_prev, r.red_inside);
    } else if (!cpu.empty()) {
        pool->run(static_cast<int>(cpu.size()), [&](int q) {
            const size_t t = cpu[static_cast<size_t>(q)];
            const Req& r = reqs[todo[t]];
            res[t] = measure(r.c, r.d_next, r.d_prev, r.arm_next, r.arm_prev, r.red_inside);
        });
    }
    for (size_t t = 0; t < todo.size(); t++) {
        res[t].pre = true;
        memo_[reqs[todo[t]].red_inside ? 1 : 0][keys[t]] = res[t];
    }
}

}  // namespace cx
}  // namespace gv2
