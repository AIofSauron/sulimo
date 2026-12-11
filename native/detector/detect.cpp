// Segmentation and blob extraction: gate_detector._red_gate_mask, _chroma_hysteresis,
// _hsv_contours (gate mode) and GateDetector._detect_hsv.
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <optional>
#include <vector>

#include <opencv2/core/hal/intrin.hpp>
#include <opencv2/imgproc.hpp>

#include "gate_core.hpp"

namespace gn {

const char* const kProfNames[P_N] = {"mask.pixels",  "mask.close",   "mask.cc",      "mask.fill",
                                     "contours",     "regime1",      "chamfer",      "chamfer.dt",
                                     "chamfer.blur", "chamfer.lm",   "inner",        "nf",
                                     "partial_lines", "inner_corners",
                                     "solvepnp", "edge_refine", "chamfer.seed", "chamfer.ippe", "chamfer.final",
                                     "frame_mask", "nf.beam", "pl.free", "pl.cc", "pl.region", "pl.fit", "partial",
                                     "pdim", "pdim.pix", "pdim.close", "pdim.detect", "cdetect",
                                     "n.observe", "n.regime1", "n.chamfer", "n.lm_eval", "n.lm_iter", "n.blur_px",
                                     "n.edge_refine", "n.inner_corners", "n.nf", "n.partial", "n.pdim"};

// _hsv_mask(cv2.cvtColor(img, COLOR_BGR2HSV), _BRIGHT_RED_RANGES) per pixel, without the
// per-frame cvtColor: OpenCV's 8-bit BGR->HSV is integer arithmetic on two division tables
// (color_hsv.simd.hpp, RGB2HSV_b; its SIMD and scalar paths are the same arithmetic), done
// here for the pixels that need it. Checked once per process against cv::cvtColor on a
// lattice of colours; on any difference the per-frame cvtColor is used instead
// (tools and flight_client/test_gate_native.py check all 2^24 colours).
namespace {
struct HsvTables {
    int sdiv[256], hdiv180[256];
    HsvTables() {
        sdiv[0] = hdiv180[0] = 0;
        for (int i = 1; i < 256; i++) {
            sdiv[i] = cv::saturate_cast<int>((255 << 12) / (1. * i));
            hdiv180[i] = cv::saturate_cast<int>((180 << 12) / (6. * i));
        }
    }
};
const HsvTables& hsv_tables() {
    static const HsvTables t;
    return t;
}

inline void hsv8(const HsvTables& T, int b, int g, int r, int& h, int& s, int& v) {
    v = std::max(b, std::max(g, r));
    const int vmin = std::min(b, std::min(g, r));
    const int diff = v - vmin;
    const int vr = v == r ? -1 : 0, vg = v == g ? -1 : 0;
    s = (diff * T.sdiv[v] + (1 << 11)) >> 12;
    int hh = (vr & (g - b)) + (~vr & ((vg & (b - r + 2 * diff)) + ((~vg) & (r - g + 4 * diff))));
    hh = (hh * T.hdiv180[diff] + (1 << 11)) >> 12;
    hh += hh < 0 ? 180 : 0;
    h = cv::saturate_cast<uchar>(hh);
}

// in_ranges(hsv8(b, g, r)), with the hue only worked out when V and S can pass
inline bool bright8(const HsvTables& T, const HsvRange* rg, int nr, int s_min, int b, int g, int r) {
    const int v = std::max(b, std::max(g, r));
    const int vmin = std::min(b, std::min(g, r));
    const int diff = v - vmin;
    const int s = (diff * T.sdiv[v] + (1 << 11)) >> 12;
    if (s < s_min) return false;
    const int vr = v == r ? -1 : 0, vg = v == g ? -1 : 0;
    int hh = (vr & (g - b)) + (~vr & ((vg & (b - r + 2 * diff)) + ((~vg) & (r - g + 4 * diff))));
    hh = (hh * T.hdiv180[diff] + (1 << 11)) >> 12;
    hh += hh < 0 ? 180 : 0;
    const int h = cv::saturate_cast<uchar>(hh);
    for (int k = 0; k < nr; k++)
        if (h >= rg[k].lo[0] && h <= rg[k].hi[0] && s >= rg[k].lo[1] && s <= rg[k].hi[1] && v >= rg[k].lo[2] &&
            v <= rg[k].hi[2])
            return true;
    return false;
}

inline bool in_ranges(const HsvRange* rg, int nr, int h, int s, int v) {
    for (int k = 0; k < nr; k++)
        if (h >= rg[k].lo[0] && h <= rg[k].hi[0] && s >= rg[k].lo[1] && s <= rg[k].hi[1] && v >= rg[k].lo[2] &&
            v <= rg[k].hi[2])
            return true;
    return false;
}

// true when hsv8 is cv::cvtColor(COLOR_BGR2HSV) on every colour of a 3-step lattice (+ 255)
bool hsv8_matches_opencv() {
    static const bool ok = []() {
        std::vector<int> lv;
        for (int i = 0; i < 256; i += 3) lv.push_back(i);
        lv.push_back(255);
        const int n = static_cast<int>(lv.size());
        cv::Mat bgr(n * n, n, CV_8UC3), hsv;
        for (int bi = 0; bi < n; bi++)
            for (int gi = 0; gi < n; gi++) {
                uint8_t* p = bgr.ptr<uint8_t>(bi * n + gi);
                for (int ri = 0; ri < n; ri++) {
                    p[3 * ri] = static_cast<uint8_t>(lv[bi]);
                    p[3 * ri + 1] = static_cast<uint8_t>(lv[gi]);
                    p[3 * ri + 2] = static_cast<uint8_t>(lv[ri]);
                }
            }
        cv::cvtColor(bgr, hsv, cv::COLOR_BGR2HSV);
        const HsvTables& T = hsv_tables();
        for (int y = 0; y < bgr.rows; y++) {
            const uint8_t* p = bgr.ptr<uint8_t>(y);
            const uint8_t* q = hsv.ptr<uint8_t>(y);
            for (int x = 0; x < bgr.cols; x++) {
                int h, s, v;
                hsv8(T, p[3 * x], p[3 * x + 1], p[3 * x + 2], h, s, v);
                if (h != q[3 * x] || s != q[3 * x + 1] || v != q[3 * x + 2]) return false;
            }
        }
        return true;
    }();
    return ok;
}
}  // namespace

bool hsv_formula_active() { return hsv8_matches_opencv(); }

// the formula's H, S, V for a list of colours (for the exhaustive check in the tests)
void hsv_formula(const uint8_t* bgr, uint8_t* hsv, size_t n) {
    const HsvTables& T = hsv_tables();
    for (size_t i = 0; i < n; i++) {
        int h, s, v;
        hsv8(T, bgr[3 * i], bgr[3 * i + 1], bgr[3 * i + 2], h, s, v);
        hsv[3 * i] = static_cast<uint8_t>(h);
        hsv[3 * i + 1] = static_cast<uint8_t>(s);
        hsv[3 * i + 2] = static_cast<uint8_t>(v);
    }
}

// The per-pixel part of _red_gate_mask (the _RED_MASK_FASTPATH branches, fused): the seed
// (before its close) and the permissive set (before its close).
//   py: dom8 = cv2.subtract(r8, cv2.max(g8, b8)); keep = dom8 > margin-1 & r8 > min_r-1
//       bright_raw = _hsv_mask(hsv, _BRIGHT_RED_RANGES)
//       C2SEG: keep &= dom8.astype(f32) >= _RED_CHROMA_MIN * r8.astype(f32); bright = bright_raw & keep
//       seed = keep | bright;  perm = perm_keep | bright_raw [| min(b,g,r) > _BLOWN_MIN-1]
// The pixel pass and the two closes, WITHOUT the chroma hysteresis: `seed_closed` is
// close(seed, k5), `perm_closed` is close(perm, k5) when the hysteresis is on, else left
// empty. red_gate_mask_into is this followed by hysteresis(); the split exists so that the
// GPU path (native/detector_v2/cuda) can replace this stage alone and the self-test can
// compare the two stage outputs pixel by pixel.
void Core::red_gate_mask_stage(const cv::Mat& img, cv::Mat& out, cv::Mat& permc) const {
    CV_Assert(img.type() == CV_8UC3);
    const int H = img.rows, W = img.cols;
    std::optional<ProfTimer> tp(pf(P_MASK_PIXELS));
    const HsvTables& T = hsv_tables();
    const bool formula = hsv8_matches_opencv();
    cv::Mat hsv;
    if (!formula) cv::cvtColor(img, hsv, cv::COLOR_BGR2HSV);
    const int nr = static_cast<int>(cfg.bright_ranges.size());
    const HsvRange* rg = cfg.bright_ranges.data();
    int v_min = 256, s_min = 256;   // no range admits a V (= max(b, g, r)) or an S below these
    for (int k = 0; k < nr; k++) {
        v_min = std::min(v_min, std::max(rg[k].lo[2], 0));
        s_min = std::min(s_min, std::max(rg[k].lo[1], 0));
    }
    const bool hyst = (cfg.c2seg && cfg.c2hyst) || cfg.c2bloom;
    cv::Mat seed(H, W, CV_8U), perm;
    if (hyst) perm.create(H, W, CV_8U);
    const int margin = cfg.red_dom_margin, min_r = cfg.red_dom_min_r;
    const bool c2seg = cfg.c2seg, c2bloom = cfg.c2bloom;
    const int blown = cfg.blown_min;
    // the chroma test (float)dom >= chroma_min * (float)r as an integer threshold per r, made
    // with the same float arithmetic: thr[r] = the least dom that passes (dom <= 255)
    int thr[256];
    {
        const float chroma = static_cast<float>(cfg.chroma_min);
        for (int r = 0; r < 256; r++) {
            int t = 0;
            while (t < 256 && !(static_cast<float>(t) >= chroma * static_cast<float>(r))) t++;
            thr[r] = t;
        }
    }
    // S >= s_min as diff >= dmin[v] (diff = max - min; the same integer S formula, tabulated;
    // 256 = never): with the formula, only bright saturated pixels are candidates
    int dmin[256];
    {
        const HsvTables& Tt = hsv_tables();
        for (int v = 0; v < 256; v++) {
            int d = 0;
            while (d <= v && ((d * Tt.sdiv[v] + (1 << 11)) >> 12) < s_min) d++;
            dmin[v] = d <= v ? d : 256;
        }
        if (!formula)
            for (int v = 0; v < 256; v++) dmin[v] = 0;
    }
    // pass 1 per row, branch-free: seed (C2SEG), keep0, and the pixels whose HSV must be looked
    // at (bright, saturated, not already red-dominant); pass 2: those pixels only
    std::vector<int> cand(W);
    // SIMD screen (OpenCV's universal intrinsics; integers only, so exact): 16 pixels at a time,
    // no red-dominant pixel and no possibly-bright one (V >= v_min and 255*(max-min) >=
    // (s_min-1)*V, a superset of S >= s_min) means seed 0, perm 0; any other block goes through
    // the scalar code below, pixel by pixel.
#if CV_SIMD128
    const bool simd = formula && c2seg && !c2bloom && margin >= 1 && margin <= 255 && min_r >= 1 && min_r <= 255 &&
                      v_min >= 1 && v_min <= 256 && s_min >= 1;
#else
    const bool simd = false;
#endif
    for (int y = 0; y < H; y++) {
        const uint8_t* p = img.ptr<uint8_t>(y);
        const uint8_t* q = formula ? nullptr : hsv.ptr<uint8_t>(y);
        uint8_t* sr = seed.ptr<uint8_t>(y);
        uint8_t* pm = hyst ? perm.ptr<uint8_t>(y) : nullptr;
        int nc = 0;
        auto scalar_px = [&](int x) {
            const int b = p[3 * x], g = p[3 * x + 1], r = p[3 * x + 2];
            const int mx = g > b ? g : b;
            const int dom = r > mx ? r - mx : 0;           // saturating uint8 subtract
            const int v = r > mx ? r : mx;
            const int mn = g < b ? g : b;
            const int diff = v - (r < mn ? r : mn);
            const int keep0 = (dom > margin - 1) & (r > min_r - 1);
            const int sd = c2seg ? (keep0 & (dom >= thr[r])) : keep0;
            sr[x] = static_cast<uint8_t>(-sd);
            if (hyst) pm[x] = static_cast<uint8_t>(-keep0);
            cand[nc] = x;
            nc += (keep0 ^ 1) & (v >= v_min) & (diff >= dmin[v]);
        };
        int x0 = 0;
#if CV_SIMD128
        if (simd) {
            const cv::v_uint8x16 m1 = cv::v_setall_u8(static_cast<uchar>(margin - 1));
            const cv::v_uint8x16 r1 = cv::v_setall_u8(static_cast<uchar>(min_r - 1));
            const cv::v_uint8x16 vm1 = cv::v_setall_u8(static_cast<uchar>(v_min - 1));
            const cv::v_uint16x8 k255 = cv::v_setall_u16(255), ks = cv::v_setall_u16(static_cast<ushort>(s_min - 1));
            const cv::v_uint8x16 z = cv::v_setzero_u8();
            for (; x0 + 16 <= W; x0 += 16) {
                cv::v_uint8x16 b, g, r;
                cv::v_load_deinterleave(p + 3 * x0, b, g, r);
                const cv::v_uint8x16 mx = cv::v_max(g, b), v = cv::v_max(r, mx);
                const cv::v_uint8x16 diff = v - cv::v_min(r, cv::v_min(g, b));
                const cv::v_uint8x16 dom = r - mx;   // saturating
                const cv::v_uint8x16 keep0 = (dom > m1) & (r > r1);
                cv::v_uint16x8 d0, d1, v0, v1;
                cv::v_expand(diff, d0, d1);
                cv::v_expand(v, v0, v1);
                const cv::v_uint8x16 sat = cv::v_pack(cv::v_reinterpret_as_u16(cv::v_mul_wrap(d0, k255) >= cv::v_mul_wrap(v0, ks)),
                                                      cv::v_reinterpret_as_u16(cv::v_mul_wrap(d1, k255) >= cv::v_mul_wrap(v1, ks)));
                const cv::v_uint8x16 maybe = keep0 | ((v > vm1) & sat);
                if (!cv::v_check_any(maybe)) {
                    cv::v_store(sr + x0, z);
                    if (hyst) cv::v_store(pm + x0, z);
                    continue;
                }
                for (int x = x0; x < x0 + 16; x++) scalar_px(x);
            }
        }
#endif
        for (int x = x0; x < W; x++) scalar_px(x);
        for (int k = 0; k < nc; k++) {
            const int x = cand[k];
            const int b = p[3 * x], g = p[3 * x + 1], r = p[3 * x + 2];
            bool br;
            if (formula) br = bright8(T, rg, nr, s_min, b, g, r);
            else br = in_ranges(rg, nr, q[3 * x], q[3 * x + 1], q[3 * x + 2]);
            if (br) {
                if (!c2seg) sr[x] = 255;          // seed = keep | bright_raw
                if (hyst) pm[x] = 255;            // perm = perm_keep | bright_raw
            }
        }
        if (hyst && c2bloom) {
            for (int x = 0; x < W; x++)
                if (!pm[x] && std::min(std::min(p[3 * x], p[3 * x + 1]), p[3 * x + 2]) > blown - 1) pm[x] = 255;
        }
    }
    tp.reset();
    tp.emplace(pf(P_MASK_CLOSE));
    cv::morphologyEx(seed, out, cv::MORPH_CLOSE, cfg.k5);
    if (hyst) cv::morphologyEx(perm, permc, cv::MORPH_CLOSE, cfg.k5);
    else permc.release();
    tp.reset();
}

bool Core::mask_hysteresis_on() const { return (cfg.c2seg && cfg.c2hyst) || cfg.c2bloom; }

void Core::red_gate_mask_into(const cv::Mat& img, cv::Mat& out) const {
    cv::Mat permc;
    red_gate_mask_stage(img, out, permc);
    if (!permc.empty()) hysteresis(out, permc);
}

cv::Mat Core::red_gate_mask(const cv::Mat& img) const {
    cv::Mat out;
    red_gate_mask_into(img, out);
    return out;
}

// _chroma_hysteresis(seed, perm): for each 8-connected seed component, the permissive
// components (8-connected WITHIN the component's squareness envelope) that touch it are
// OR-ed in. A flood fill from the component's pixels over `perm`, confined to the envelope,
// visits exactly the union of those components; the OR is order-free, so neither the label
// numbering nor the loop order matters.
// envelopes above this many pixels are labelled with cv::connectedComponents, smaller ones
// flood-filled (the same set either way; this is only the cheaper of the two)
static const long kFillLabelArea = 12000;

// hysteresis by runs: the same union, with no label image and no per-pixel flood.
// Each seed component (8-connected) is a set of row runs with a bounding box; inside its envelope the permissive
// set is cut into segments (perm's runs clipped to the envelope's columns), and the pixels the flood reaches are
// exactly the segments 8-connected (inside the envelope) to a segment sharing a pixel with the component: a
// pixel-level 8-connected component of perm-within-envelope is a union of segments, and two segments of adjacent
// rows are 8-adjacent iff their column ranges overlap after widening one by a pixel. The big-envelope branch of
// hysteresis_reference takes the same set (the labels of connectedComponents(perm(env), 8) under the component).
namespace {
struct Runs {
    struct R {
        int x0, x1;   // x1 inclusive
    };
    std::vector<R> r;
    std::vector<int> row0;   // row y: [row0[y], row0[y + 1])
};

void mask_runs(const cv::Mat& m, Runs& out) {
    const int W = m.cols, H = m.rows;
    out.r.clear();
    out.row0.assign(H + 1, 0);
    for (int y = 0; y < H; y++) {
        out.row0[y] = static_cast<int>(out.r.size());
        const uint8_t* p = m.ptr<uint8_t>(y);
        int x = 0;
        while (x < W) {
            while (x + 8 <= W) {   // zero words
                uint64_t w;
                std::memcpy(&w, p + x, 8);
                if (w != 0) break;
                x += 8;
            }
            while (x < W && p[x] == 0) x++;
            if (x >= W) break;
            const int x0 = x;
            while (x + 8 <= W) {   // words with no zero byte
                uint64_t w;
                std::memcpy(&w, p + x, 8);
                if (((w - 0x0101010101010101ULL) & ~w & 0x8080808080808080ULL) != 0) break;
                x += 8;
            }
            while (x < W && p[x] != 0) x++;
            out.r.push_back({x0, x - 1});
        }
    }
    out.row0[H] = static_cast<int>(out.r.size());
}
}  // namespace

void Core::hysteresis(cv::Mat& seed, const cv::Mat& perm) const {
    const int H = seed.rows, W = seed.cols;
    if (H == 0 || W == 0) return;
    std::optional<ProfTimer> tc(std::in_place, pf(P_MASK_CC));
    // the seed's runs, 8-connected into components (union-find over the runs of adjacent rows)
    thread_local Runs sr, pr;
    mask_runs(seed, sr);
    const int nr = static_cast<int>(sr.r.size());
    if (nr == 0) return;
    thread_local std::vector<int> par;
    par.resize(nr);
    for (int i = 0; i < nr; i++) par[i] = i;
    auto find = [&](int i) {
        while (par[i] != i) {
            par[i] = par[par[i]];
            i = par[i];
        }
        return i;
    };
    for (int y = 1; y < H; y++) {
        int i = sr.row0[y], j = sr.row0[y - 1];
        const int ie = sr.row0[y + 1], je = sr.row0[y];
        while (i < ie && j < je) {
            const Runs::R &a = sr.r[i], &b = sr.r[j];
            if (a.x0 <= b.x1 + 1 && b.x0 <= a.x1 + 1) {
                const int ra = find(i), rb = find(j);
                if (ra != rb) par[std::max(ra, rb)] = std::min(ra, rb);
            }
            if (a.x1 < b.x1) i++;
            else j++;
        }
    }
    // components: their runs (row order) and boxes
    thread_local std::vector<int> comp, first, cnt, order, rowof;
    comp.assign(nr, -1);
    rowof.resize(nr);
    for (int y = 0; y < H; y++)
        for (int i = sr.row0[y]; i < sr.row0[y + 1]; i++) rowof[i] = y;
    int nc = 0;
    for (int i = 0; i < nr; i++) {
        const int r = find(i);
        comp[i] = r == i ? nc++ : comp[r];
    }
    cnt.assign(nc + 1, 0);
    for (int i = 0; i < nr; i++) cnt[comp[i] + 1]++;
    for (int k = 0; k < nc; k++) cnt[k + 1] += cnt[k];
    first.assign(cnt.begin(), cnt.end());
    order.resize(nr);
    for (int i = 0; i < nr; i++) order[first[comp[i]]++] = i;   // stable: each component's runs in row order
    mask_runs(perm, pr);
    tc.reset();
    ProfTimer tf(pf(P_MASK_FILL));
    // the envelope's segments (perm runs clipped to its columns), per row, and the reached marks
    thread_local std::vector<Runs::R> seg;
    thread_local std::vector<int> srow0, stack;
    thread_local std::vector<char> hit;
    for (int k = 0; k < nc; k++) {
        const int b0 = cnt[k], b1 = cnt[k + 1];
        int x = INT_MAX, xr = -1, y = INT_MAX, yb = -1;
        for (int q = b0; q < b1; q++) {
            const Runs::R& a = sr.r[order[q]];
            x = std::min(x, a.x0);
            xr = std::max(xr, a.x1);
            y = std::min(y, rowof[order[q]]);
            yb = std::max(yb, rowof[order[q]]);
        }
        const int w = xr - x + 1, h = yb - y + 1;
        const int deficit = std::max(w, h) - std::min(w, h);
        const int dx = w < h ? deficit : 0, dy = h < w ? deficit : 0;
        const int r0 = std::max(y - dy, 0), r1 = std::min(y + h + dy, H);
        const int c0 = std::max(x - dx, 0), c1 = std::min(x + w + dx, W);
        seg.clear();
        srow0.assign(r1 - r0 + 1, 0);
        for (int yy = r0; yy < r1; yy++) {
            srow0[yy - r0] = static_cast<int>(seg.size());
            for (int i = pr.row0[yy]; i < pr.row0[yy + 1]; i++) {
                const Runs::R& p = pr.r[i];
                if (p.x1 < c0) continue;
                if (p.x0 >= c1) break;
                seg.push_back({std::max(p.x0, c0), std::min(p.x1, c1 - 1)});
            }
        }
        srow0[r1 - r0] = static_cast<int>(seg.size());
        if (seg.empty()) continue;
        hit.assign(seg.size(), 0);
        stack.clear();
        // the start: segments sharing a pixel with the component (its runs and the segments of a row both ascend)
        for (int q = b0; q < b1; q++) {
            const Runs::R& a = sr.r[order[q]];
            const int yy = rowof[order[q]];
            for (int s = srow0[yy - r0]; s < srow0[yy - r0 + 1]; s++) {
                if (seg[s].x1 < a.x0) continue;
                if (seg[s].x0 > a.x1) break;
                if (!hit[s]) {
                    hit[s] = 1;
                    stack.push_back(s);
                }
            }
        }
        // the flood over segments: 8-adjacent ones in the rows above and below, inside the envelope
        while (!stack.empty()) {
            const int s = stack.back();
            stack.pop_back();
            const Runs::R g = seg[s];
            int yy = r0;
            {
                const auto it = std::upper_bound(srow0.begin(), srow0.end(), s);
                yy = r0 + static_cast<int>(it - srow0.begin()) - 1;
            }
            uint8_t* o = seed.ptr<uint8_t>(yy);
            std::memset(o + g.x0, 255, static_cast<size_t>(g.x1 - g.x0 + 1));
            for (int ny = std::max(yy - 1, r0); ny <= std::min(yy + 1, r1 - 1); ny++) {
                if (ny == yy) continue;
                for (int t = srow0[ny - r0]; t < srow0[ny - r0 + 1]; t++) {
                    if (seg[t].x1 < g.x0 - 1) continue;
                    if (seg[t].x0 > g.x1 + 1) break;
                    if (!hit[t]) {
                        hit[t] = 1;
                        stack.push_back(t);
                    }
                }
            }
        }
    }
}

void Core::hysteresis_reference(cv::Mat& seed, const cv::Mat& perm) const {
    cv::Mat lab, st, cen;
    int n;
    {
        ProfTimer t(pf(P_MASK_CC));
        n = cv::connectedComponentsWithStats(seed, lab, st, cen, 8, CV_32S);
    }
    if (n <= 1) return;
    ProfTimer tf(pf(P_MASK_FILL));
    const int H = seed.rows, W = seed.cols;
    // The labels are taken before anything grows and the fill never reads `seed`, so the
    // union is written in place (Python's `out = seed.copy()` then OR).
    cv::Mat& out = seed;
    // visited marks: one uint32 per pixel, reused across calls (per thread); a component's
    // mark is unique over the buffer's life, so nothing is cleared between components/calls
    thread_local std::vector<uint32_t> stamp_buf;
    thread_local uint32_t stamp_gen = 0;
    const size_t npx = static_cast<size_t>(H) * W;
    if (stamp_buf.size() < npx || stamp_gen > 0xF0000000u - static_cast<uint32_t>(n)) {
        stamp_buf.assign(std::max(npx, stamp_buf.size()), 0u);
        stamp_gen = 0;
    }
    uint32_t* const stamp = stamp_buf.data();
    const uint32_t base = stamp_gen;
    stamp_gen += static_cast<uint32_t>(n);
    std::vector<int> stack;
    stack.reserve(4096);
    for (int i = 1; i < n; i++) {
        const uint32_t mark = base + static_cast<uint32_t>(i);
        const int x = st.at<int>(i, cv::CC_STAT_LEFT), y = st.at<int>(i, cv::CC_STAT_TOP);
        const int w = st.at<int>(i, cv::CC_STAT_WIDTH), h = st.at<int>(i, cv::CC_STAT_HEIGHT);
        const int deficit = std::max(w, h) - std::min(w, h);
        const int dx = w < h ? deficit : 0, dy = h < w ? deficit : 0;
        const int r0 = std::max(y - dy, 0), r1 = std::min(y + h + dy, H);
        const int c0 = std::max(x - dx, 0), c1 = std::min(x + w + dx, W);
        const long env_area = static_cast<long>(r1 - r0) * (c1 - c0);
        if (env_area > kFillLabelArea) {
            // a big envelope: label the permissive set inside it (Python's connectedComponents
            // on the crop) and take every label a pixel of this component sits on
            cv::Mat lab2;
            const cv::Rect env(c0, r0, c1 - c0, r1 - r0);
            const int n2 = cv::connectedComponents(perm(env), lab2, 8, CV_32S);
            if (n2 <= 1) continue;
            std::vector<char> sel(n2, 0);
            bool any = false;
            for (int yy = y; yy < y + h; yy++) {
                const int* lr = lab.ptr<int>(yy);
                const int* l2 = lab2.ptr<int>(yy - r0);
                for (int xx = x; xx < x + w; xx++)
                    if (lr[xx] == i && l2[xx - c0] > 0) {
                        sel[l2[xx - c0]] = 1;
                        any = true;
                    }
            }
            if (!any) continue;
            for (int yy = r0; yy < r1; yy++) {
                const int* l2 = lab2.ptr<int>(yy - r0);
                uint8_t* o = out.ptr<uint8_t>(yy);
                for (int xx = c0; xx < c1; xx++)
                    if (sel[l2[xx - c0]]) o[xx] = 255;
            }
            continue;
        }
        stack.clear();
        for (int yy = y; yy < y + h; yy++) {
            const int* lr = lab.ptr<int>(yy);
            const uint8_t* pr = perm.ptr<uint8_t>(yy);
            uint32_t* sr = stamp + static_cast<size_t>(yy) * W;
            for (int xx = x; xx < x + w; xx++) {
                if (lr[xx] == i && pr[xx] && sr[xx] != mark) {
                    sr[xx] = mark;
                    stack.push_back(yy * W + xx);
                }
            }
        }
        while (!stack.empty()) {
            const int idx = stack.back();
            stack.pop_back();
            const int yy = idx / W, xx = idx - yy * W;
            out.ptr<uint8_t>(yy)[xx] = 255;
            const int ya = std::max(yy - 1, r0), yb = std::min(yy + 1, r1 - 1);
            const int xa = std::max(xx - 1, c0), xb = std::min(xx + 1, c1 - 1);
            for (int ny = ya; ny <= yb; ny++) {
                const uint8_t* pr = perm.ptr<uint8_t>(ny);
                uint32_t* sr = stamp + static_cast<size_t>(ny) * W;
                for (int nx = xa; nx <= xb; nx++) {
                    if (pr[nx] && sr[nx] != mark) {
                        sr[nx] = mark;
                        stack.push_back(ny * W + nx);
                    }
                }
            }
        }
    }
}

// GateDetector._detect_hsv with _hsv_contours(gate mode, with_holes, plausible_*) inlined.
// mask_ready: `mask` is already this frame's _red_gate_mask (a sharer -- e.g. detector_v2's
// segmenter, which calls this same red_gate_mask_into -- computed it first); skip recomputing it.
void Core::detect(const cv::Mat& img, const Inst& inst, cv::Mat& mask, std::vector<DetOut>& out,
                  bool mask_ready) const {
    if (!mask_ready) red_gate_mask_into(img, mask);
    ProfTimer tc(pf(P_CONTOURS));
    const int W = img.cols, H = img.rows;
    std::vector<std::vector<cv::Point>> contours;
    std::vector<cv::Vec4i> hier;
    cv::findContours(mask, contours, hier, cv::RETR_CCOMP, cv::CHAIN_APPROX_NONE);
    struct Blob {
        int i;
        double area;
        cv::Rect r;
    };
    std::vector<Blob> blobs;
    for (int i = 0; i < static_cast<int>(contours.size()); i++) {
        if (hier[i][3] != -1) continue;
        const double area = cv::contourArea(contours[i]);
        if (area < cfg.min_contour_area) continue;
        const cv::Rect r = cv::boundingRect(contours[i]);
        const int x = r.x, y = r.y, w = r.width, h = r.height;
        const bool touches = touches_border(x, y, x + w, y + h, W, H, cfg.border_margin);
        // _plausible_gate_blob((x, y, x+w, y+h), area, min_area, min_dim, max_aspect)
        bool plaus = true;
        if (w <= 0 || h <= 0) plaus = false;
        else if (area < inst.min_gate_area) plaus = false;
        else if (std::min(w, h) < inst.min_gate_dim) plaus = false;
        else if (static_cast<double>(std::max(w, h)) / static_cast<double>(std::min(w, h)) > inst.max_gate_aspect)
            plaus = false;
        if (!plaus && !(touches && area >= cfg.close_min_area)) continue;
        if (area >= cfg.ring_test_min_area) {
            bool has_hole = false;
            for (int j = hier[i][2]; j != -1; j = hier[j][0]) {
                if (cv::contourArea(contours[j]) > cfg.hole_min_frac * area) {
                    has_hole = true;
                    break;
                }
            }
            const double aspect = static_cast<double>(std::max(w, h)) / static_cast<double>(std::max(std::min(w, h), 1));
            const bool near_clipped = area >= cfg.nf_min_area && touches;
            if (!has_hole && aspect > cfg.solid_aspect_limit && !near_clipped) continue;
        }
        blobs.push_back({i, area, r});
    }
    std::stable_sort(blobs.begin(), blobs.end(), [](const Blob& a, const Blob& b) { return a.area > b.area; });
    const double img_area = static_cast<double>(H) * static_cast<double>(W);
    out.clear();
    out.reserve(blobs.size());
    for (const Blob& bl : blobs) {
        if (bl.area > img_area * inst.max_area_frac) continue;
        DetOut d;
        d.x1 = bl.r.x;
        d.y1 = bl.r.y;
        d.x2 = bl.r.x + bl.r.width;
        d.y2 = bl.r.y + bl.r.height;
        d.area = bl.area;
        d.contour = std::move(contours[bl.i]);
        for (int j = hier[bl.i][2]; j != -1; j = hier[j][0]) d.holes.push_back(contours[j]);
        d.clipped = touches_border(d.x1, d.y1, d.x2, d.y2, W, H, cfg.border_margin);
        // _opening_verdict(area, holes, clipped)
        if (!cfg.opening || d.clipped || d.area < cfg.opening_min_area) {
            d.opening_ok = -1;
        } else {
            double biggest = 0.0;
            bool any = false;
            for (const auto& hc : d.holes) {
                const double a = cv::contourArea(hc);
                if (!any || a > biggest) biggest = a;
                any = true;
            }
            d.opening_ok = biggest >= cfg.opening_min_frac * d.area ? 1 : 0;
        }
        out.push_back(std::move(d));
    }
}

}  // namespace gn
