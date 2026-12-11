// The v2 detector's dense stage on the GPU (mask_cuda.hpp): the strong red mask, the
// hysteresis head and red_dominance_f32, each INTEGER-EXACT against the CPU law it ports.
//
// What is reproduced, and from where:
//   * native/detector/detect.cpp:28-34   HsvTables (sdiv / hdiv180), built on the host here
//   * native/detector/detect.cpp:54-70   bright8 -> bright8_dev below
//   * native/detector/detect.cpp:139-270 gn::Core::red_gate_mask_stage: the pixel pass
//                                        (dom / keep0 / seed / perm, thr[r], dmin[v], the
//                                        bright ranges, the c2bloom pass) + the two closes
//   * native/detector_v2/segment_v2.cpp:986-1005 hyst_weak3_fused + its 5x5 ones close
//   * native/detector_v2/mask_v2.cpp:87  red_dominance_f32
// The connected-component work on either side of this stage (gn::Core::hysteresis, the v2
// segmenter's labelling) stays on the CPU and is untouched.
//
// Everything is integer arithmetic, so "the same answer" means BIT-IDENTICAL, and
// selftest_mask_cuda.cpp asserts exactly that, pixel by pixel, against gn::Core.
//
// Built only when GATE_V2_CUDA=1 (native/build.sh); mask_cuda_stub.cpp stands in otherwise.
#include "mask_cuda.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <string>

// detect.cpp:114 -- true when detect.cpp's integer hsv8 reproduces cv::cvtColor on this
// OpenCV build (hsv8_matches_opencv, detect.cpp:81). The CPU only takes its formula fast
// path then; the GPU port below IS that formula, so it must ask the same question.
namespace gn {
bool hsv_formula_active();
}

namespace gv2 {
namespace gpu {
namespace {

// ---------------------------------------------------------------------------
// constant-memory parameter block
// ---------------------------------------------------------------------------

// Everything the pixel pass reads that does not change from pixel to pixel. Uploaded once
// per distinct MaskParams (cached by hash), not per frame.
struct DevTab {
    int sdiv[256];       // detect.cpp:31
    int hdiv180[256];    // detect.cpp:32
    int thr[256];        // detect.cpp:162-170, the chroma threshold per r
    int dmin[256];       // detect.cpp:172-183, the S >= s_min screen per v
    int lo[8][3];        // gn::HsvRange::lo of bright_ranges[k]
    int hi[8][3];
    int nr;              // bright_ranges.size()
    int v_min, s_min;    // detect.cpp:149-153
    int margin, min_r;   // red_dom_margin, red_dom_min_r
    int blown;           // blown_min
};

__constant__ DevTab c_tab;

// ---------------------------------------------------------------------------
// device kernels
// ---------------------------------------------------------------------------

__device__ __forceinline__ int sat_u8_dev(int v) { return v < 0 ? 0 : (v > 255 ? 255 : v); }

// detect.cpp:54-70 bright8: in_ranges(hsv8(b, g, r)), the hue only worked out when V and S
// can pass. Written out operation for operation; every step is integer.
__device__ __forceinline__ bool bright8_dev(int b, int g, int r) {
    const int v = max(b, max(g, r));
    const int vmin = min(b, min(g, r));
    const int diff = v - vmin;
    const int s = (diff * c_tab.sdiv[v] + (1 << 11)) >> 12;
    if (s < c_tab.s_min) return false;
    const int vr = v == r ? -1 : 0, vg = v == g ? -1 : 0;
    int hh = (vr & (g - b)) + (~vr & ((vg & (b - r + 2 * diff)) + ((~vg) & (r - g + 4 * diff))));
    hh = (hh * c_tab.hdiv180[diff] + (1 << 11)) >> 12;
    hh += hh < 0 ? 180 : 0;
    const int h = sat_u8_dev(hh);           // cv::saturate_cast<uchar>(hh)
    for (int k = 0; k < c_tab.nr; k++)
        if (h >= c_tab.lo[k][0] && h <= c_tab.hi[k][0] && s >= c_tab.lo[k][1] &&
            s <= c_tab.hi[k][1] && v >= c_tab.lo[k][2] && v <= c_tab.hi[k][2])
            return true;
    return false;
}

struct PixFlags {
    int c2seg, c2bloom, want_seed, want_perm, want_dom;
};

// detect.cpp:197-263, one thread per pixel. The CPU's two-pass-per-row structure (a cheap
// screen, then the HSV only for the candidates it lets through) is a scalar/SIMD trick; the
// answer it computes is the branch below, which is what the GPU evaluates directly.
__global__ void k_pixel(const unsigned char* __restrict__ src, size_t spitch,
                        unsigned char* __restrict__ seed, unsigned char* __restrict__ perm,
                        size_t mpitch, unsigned char* __restrict__ dom, size_t dpitch, int W,
                        int H, PixFlags f) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    const unsigned char* p = src + static_cast<size_t>(y) * spitch + 3 * static_cast<size_t>(x);
    const int b = p[0], g = p[1], r = p[2];
    const int mx = g > b ? g : b;
    // mask_v2.cpp:87 red_dominance_f32 -- float(int(R) - int(max(B, G))), unsaturated
    if (f.want_dom)
        *reinterpret_cast<float*>(dom + static_cast<size_t>(y) * dpitch + 4 * static_cast<size_t>(x)) =
            static_cast<float>(r - mx);
    if (!f.want_seed && !f.want_perm) return;

    const int d = r > mx ? r - mx : 0;      // saturating uint8 subtract (detect.cpp:206)
    const int v = r > mx ? r : mx;
    const int mn = g < b ? g : b;
    const int diff = v - (r < mn ? r : mn);
    const int keep0 = (d > c_tab.margin - 1) & (r > c_tab.min_r - 1);
    int sd = f.c2seg ? (keep0 & (d >= c_tab.thr[r])) : keep0;
    int pv = keep0;
    // detect.cpp:215 the candidate screen, detect.cpp:248-258 the bright pass
    if (!keep0 && v >= c_tab.v_min && diff >= c_tab.dmin[v] && bright8_dev(b, g, r)) {
        if (!f.c2seg) sd = 1;               // seed = keep | bright_raw
        pv = 1;                             // perm = perm_keep | bright_raw
    }
    // detect.cpp:259-262, only when the hysteresis (hence `perm`) is on
    if (f.want_perm && f.c2bloom && !pv && min(b, min(g, r)) > c_tab.blown - 1) pv = 1;

    if (f.want_seed) seed[static_cast<size_t>(y) * mpitch + x] = static_cast<unsigned char>(sd ? 255 : 0);
    if (f.want_perm) perm[static_cast<size_t>(y) * mpitch + x] = static_cast<unsigned char>(pv ? 255 : 0);
}

// segment_v2.cpp:986-1005 hyst_weak3_fused, one thread per pixel. `extra` (nullable):
// hysteresis_mask's DET_V3_SEG_CHROMA cv::bitwise_or(weak3, chroma_new, weak3), bytewise.
__global__ void k_weak3(const unsigned char* __restrict__ src, size_t spitch,
                        const unsigned char* __restrict__ strong, size_t stpitch,
                        const unsigned char* __restrict__ extra, size_t epitch,
                        unsigned char* __restrict__ dst, size_t dpitch, int W, int H,
                        int dom_thr, int r_thr, int num, unsigned* __restrict__ sbits = nullptr) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (y >= H) return;
    if (sbits) {   // hyst_seg: the strong mask as bits too (blockDim.x == 32: a warp is one 32-pixel word of one row)
        const bool on = x < W && strong[static_cast<size_t>(y) * stpitch + x] != 0;
        const unsigned wv = __ballot_sync(0xffffffffu, on);
        if (threadIdx.x == 0 && x < W) sbits[y * ((W + 31) / 32) + x / 32] = wv;
    }
    if (x >= W) return;
    const unsigned char* p = src + static_cast<size_t>(y) * spitch + 3 * static_cast<size_t>(x);
    const int b = p[0], g = p[1], r = p[2];
    const int mx = b > g ? b : g;
    const int dom8 = r > mx ? (r - mx) : 0;
    const bool w = (dom8 > dom_thr) && (r > r_thr) && (100 * dom8 - num * r >= 0);
    const unsigned char sp = strong[static_cast<size_t>(y) * stpitch + x];
    unsigned char v = (w || sp != 0) ? 255 : 0;
    if (extra) v = static_cast<unsigned char>(v | extra[static_cast<size_t>(y) * epitch + x]);
    dst[static_cast<size_t>(y) * dpitch + x] = v;
}

// tone_lut_v3() (corners_refine.cpp), uploaded when it differs from what is there
__constant__ float c_lut[256];

// segment_v2.cpp ChromaLaw's floats, as the CPU's constructor made them
struct ChromaDev {
    float rmin, tanh_hue, k2, a, b2, s3;
    int dom_thr, r_thr, num, step;
};

// segment_v2.cpp ChromaLaw::operator(): every float operation of the CPU's expression in the
// CPU's order, each rounded on its own (the CPU is built with -ffp-contract=off: no multiply is
// ever fused into an add, and here __fmul_rn / __fadd_rn / __fsub_rn are never contracted
// either), so each intermediate and each comparison is the CPU's bit for bit.
__device__ __forceinline__ bool chroma_law_dev(int b8, int g8, int r8, const ChromaDev& L) {
    const float B = c_lut[b8], G = c_lut[g8], R = c_lut[r8];
    const float M = G > B ? G : B;
    const float d = __fsub_rn(R, M);
    if (d <= 0.0f) return false;
    // d * d < k2 * (a * R + a * M + b2)
    const float noise = __fmul_rn(L.k2, __fadd_rn(__fadd_rn(__fmul_rn(L.a, R), __fmul_rn(L.a, M)), L.b2));
    if (__fmul_rn(d, d) < noise) return false;
    // R < rmin * (R + G + B)
    if (R < __fmul_rn(L.rmin, __fadd_rn(__fadd_rn(R, G), B))) return false;
    // hx = 2 R - G - B, hy = s3 (G - B); hx > 0 && |hy| <= tanh_ hx
    const float hx = __fsub_rn(__fsub_rn(__fmul_rn(2.0f, R), G), B);
    const float hy = __fmul_rn(L.s3, __fsub_rn(G, B));
    return hx > 0.0f && fabsf(hy) <= __fmul_rn(L.tanh_hue, hx);
}

// segment_v2.cpp v3_chroma_new, one thread per OUTPUT pixel (full frame at step 1, every 2nd
// pixel of every 2nd row at step 2).
__global__ void k_chroma_new(const unsigned char* __restrict__ src, size_t spitch,
                             const unsigned char* __restrict__ strong, size_t stpitch,
                             unsigned char* __restrict__ dst, size_t dpitch, int Wo, int Ho, ChromaDev L) {
    const int xo = blockIdx.x * blockDim.x + threadIdx.x;
    const int yo = blockIdx.y * blockDim.y + threadIdx.y;
    if (xo >= Wo || yo >= Ho) return;
    const int x = xo * L.step, y = yo * L.step;
    const unsigned char* q = src + static_cast<size_t>(y) * spitch + 3 * static_cast<size_t>(x);
    const int b = q[0], g = q[1], r = q[2];
    const int mx = g > b ? g : b;
    unsigned char v = 0;
    if (r > mx && !strong[static_cast<size_t>(y) * stpitch + x]) {
        const int dom8 = r - mx;
        const bool flown = dom8 > L.dom_thr && r > L.r_thr && 100 * dom8 - L.num * r >= 0;
        if (!flown && chroma_law_dev(b, g, r, L)) v = 255;
    }
    dst[static_cast<size_t>(yo) * dpitch + xo] = v;
}

// cv::dilate / cv::erode with a general 5x5 kernel, anchor (2, 2), BORDER_CONSTANT with
// morphologyDefaultBorderValue: an out-of-image pixel counts as 0 for a dilate and 255 for
// an erode -- i.e. as the identity of the max / min being accumulated, so it can simply be
// skipped. A kernel cell is "on" when the bit (i*5 + j) of `kmask` is set (row-major).
// OpenCV does NOT reflect the kernel for either operation, and MORPH_CLOSE is dilate then
// erode with the SAME kernel and anchor, which is what launch_close() issues.
__global__ void k_morph5(const unsigned char* __restrict__ src, size_t spitch,
                         unsigned char* __restrict__ dst, size_t dpitch, int W, int H,
                         unsigned int kmask, int dilate) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    unsigned int acc = dilate ? 0u : 255u;
#pragma unroll
    for (int i = 0; i < 5; i++) {
        const int yy = y + i - 2;
        if (yy < 0 || yy >= H) continue;
        const unsigned char* row = src + static_cast<size_t>(yy) * spitch;
#pragma unroll
        for (int j = 0; j < 5; j++) {
            if (!((kmask >> (i * 5 + j)) & 1u)) continue;
            const int xx = x + j - 2;
            if (xx < 0 || xx >= W) continue;
            const unsigned int val = row[xx];
            acc = dilate ? max(acc, val) : min(acc, val);
        }
    }
    dst[static_cast<size_t>(y) * dpitch + x] = static_cast<unsigned char>(acc);
}

// The same operation for the all-ones 5x5 (the only kernel the live path ever uses: py _K5
// and segment_v2's own np.ones((5, 5))), split into a 1x5 then a 5x1 pass. A max (min) over
// the clipped 5x5 window is the max (min) over rows of the max (min) over each clipped row,
// and an out-of-image sample is the identity either way, so the separable form is exact.
__global__ void k_morph1d(const unsigned char* __restrict__ src, size_t spitch,
                          unsigned char* __restrict__ dst, size_t dpitch, int W, int H,
                          int horiz, int dilate, unsigned* __restrict__ bits = nullptr) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (y >= H) return;
    unsigned int acc = dilate ? 0u : 255u;
    if (x < W) {
#pragma unroll
        for (int k = -2; k <= 2; k++) {
            const int xx = horiz ? x + k : x;
            const int yy = horiz ? y : y + k;
            if (xx < 0 || xx >= W || yy < 0 || yy >= H) continue;
            const unsigned int val = src[static_cast<size_t>(yy) * spitch + xx];
            acc = dilate ? max(acc, val) : min(acc, val);
        }
    }
    if (bits) {    // hyst_seg: the result as bits too (blockDim.x == 32: a warp is one 32-pixel word of one row)
        const unsigned wv = __ballot_sync(0xffffffffu, x < W && acc != 0u);
        if (threadIdx.x == 0 && x < W) bits[y * ((W + 31) / 32) + x / 32] = wv;
    }
    if (x >= W) return;
    dst[static_cast<size_t>(y) * dpitch + x] = static_cast<unsigned char>(acc);
}

// ---- the fused passes (2026-11-17): a pixel test and its all-ones 5x5 close in ONE kernel ----
// k_pixel + launch_close's four k_morph1d passes per plane, and k_weak3 + launch_close, each as one kernel over 32 x 32 output
// tiles: the raw plane of the tile and a 4-pixel halo made in shared memory, then the dilate (max) and the erode (min) separably
// there. The same integer answers as the separate passes, pixel for pixel: a max / min over the clipped 5 x 5 window is the max /
// min over the full window when an out-of-image raw pixel reads 0 (the dilate's identity) and an out-of-image dilated pixel reads
// 255 (the erode's), which is how k_morph1d's skipped samples act. What goes: eight (four) launches, the intermediate planes'
// global round trips, and k_pixel's data-dependent __constant__ reads (the per-r / per-v tables serialise across a warp in the
// constant cache; here they are read from shared memory). Ctx::fused (set_fused_kernels) off: the separate passes, as before.
constexpr int kFT = 32, kFHalo = 4, kFR = kFT + 2 * kFHalo, kFD = kFR - 4;   // tile, halo, raw side (40), dilated side (36)

// the shared-memory close of one plane: raw (kFR x kFR, 0 / 255, out-of-image 0) -> e (kFT x kFT, the closed tile). `x0, y0`: the
// tile's first output pixel. h1 / d / h2: scratch (kFR x kFD, kFD x kFD, kFD x kFT).
__device__ __forceinline__ void close5_shared(const unsigned char* raw, unsigned char* h1, unsigned char* d, unsigned char* h2,
                                              unsigned char* e, int x0, int y0, int W, int H, int tid, int nt) {
    for (int i = tid; i < kFR * kFD; i += nt) {             // horizontal max: h1[ry][c] <-> x = x0 - 2 + c
        const int ry = i / kFD, c = i - ry * kFD;
        const unsigned char* r = raw + ry * kFR + c;
        h1[i] = max(max(max(r[0], r[1]), max(r[2], r[3])), r[4]);
    }
    __syncthreads();
    for (int i = tid; i < kFD * kFD; i += nt) {             // vertical max: d[r][c] <-> (x0 - 2 + c, y0 - 2 + r); outside: 255
        const int r = i / kFD, c = i - r * kFD;
        const int x = x0 - 2 + c, y = y0 - 2 + r;
        const unsigned char* q = h1 + r * kFD + c;
        const unsigned char v = max(max(max(q[0], q[kFD]), max(q[2 * kFD], q[3 * kFD])), q[4 * kFD]);
        d[i] = (x < 0 || x >= W || y < 0 || y >= H) ? 255 : v;
    }
    __syncthreads();
    for (int i = tid; i < kFD * kFT; i += nt) {             // horizontal min: h2[r][c] <-> x = x0 + c
        const int r = i / kFT, c = i - r * kFT;
        const unsigned char* q = d + r * kFD + c;
        h2[i] = min(min(min(q[0], q[1]), min(q[2], q[3])), q[4]);
    }
    __syncthreads();
    for (int i = tid; i < kFT * kFT; i += nt) {             // vertical min: e[r][c] <-> (x0 + c, y0 + r)
        const int r = i / kFT, c = i - r * kFT;
        const unsigned char* q = h2 + r * kFT + c;
        e[i] = min(min(min(q[0], q[kFT]), min(q[2 * kFT], q[3 * kFT])), q[4 * kFT]);
    }
    __syncthreads();
}

// bright8_dev with its per-v / per-diff tables from shared memory (the same integers)
__device__ __forceinline__ bool bright8_sh(int b, int g, int r, const int* sdiv, const int* hdiv) {
    const int v = max(b, max(g, r));
    const int vmin = min(b, min(g, r));
    const int diff = v - vmin;
    const int s = (diff * sdiv[v] + (1 << 11)) >> 12;
    if (s < c_tab.s_min) return false;
    const int vr = v == r ? -1 : 0, vg = v == g ? -1 : 0;
    int hh = (vr & (g - b)) + (~vr & ((vg & (b - r + 2 * diff)) + ((~vg) & (r - g + 4 * diff))));
    hh = (hh * hdiv[diff] + (1 << 11)) >> 12;
    hh += hh < 0 ? 180 : 0;
    const int h = sat_u8_dev(hh);           // cv::saturate_cast<uchar>(hh)
    for (int k = 0; k < c_tab.nr; k++)
        if (h >= c_tab.lo[k][0] && h <= c_tab.hi[k][0] && s >= c_tab.lo[k][1] &&
            s <= c_tab.hi[k][1] && v >= c_tab.lo[k][2] && v <= c_tab.hi[k][2])
            return true;
    return false;
}

// k_pixel (seed / perm / dom) + close(seed, ones 5x5) + close(perm, ones 5x5); grid of kFT x kFT tiles, blocks of 32 x 8
__global__ void __launch_bounds__(256) k_mask_fused(const unsigned char* __restrict__ src, size_t spitch,
                                                    unsigned char* __restrict__ seed_out, size_t sp,
                                                    unsigned char* __restrict__ perm_out, size_t pp,
                                                    unsigned char* __restrict__ dom, size_t dpitch, int W, int H, PixFlags f,
                                                    unsigned* __restrict__ seed_bits = nullptr,
                                                    unsigned* __restrict__ perm_bits = nullptr) {
    __shared__ int s_thr[256], s_dmin[256], s_sdiv[256], s_hdiv[256];
    __shared__ unsigned char raw_s[kFR * kFR], raw_p[kFR * kFR];
    __shared__ unsigned char h1[kFR * kFD], dd[kFD * kFD], h2[kFD * kFT], e[kFT * kFT];
    const int tid = threadIdx.y * blockDim.x + threadIdx.x, nt = blockDim.x * blockDim.y;
    const int x0 = blockIdx.x * kFT, y0 = blockIdx.y * kFT;
    for (int i = tid; i < 256; i += nt) {
        s_thr[i] = c_tab.thr[i];
        s_dmin[i] = c_tab.dmin[i];
        s_sdiv[i] = c_tab.sdiv[i];
        s_hdiv[i] = c_tab.hdiv180[i];
    }
    __syncthreads();
    for (int i = tid; i < kFR * kFR; i += nt) {             // the raw planes: k_pixel's law, out-of-image 0
        const int ry = i / kFR, rx = i - ry * kFR;
        const int x = x0 - kFHalo + rx, y = y0 - kFHalo + ry;
        unsigned char sv = 0, pv8 = 0;
        if (x >= 0 && x < W && y >= 0 && y < H) {
            const unsigned char* p = src + static_cast<size_t>(y) * spitch + 3 * static_cast<size_t>(x);
            const int b = p[0], g = p[1], r = p[2];
            const int mx = g > b ? g : b;
            // mask_v2.cpp:87 red_dominance_f32, the tile's own pixels only
            if (f.want_dom && rx >= kFHalo && rx < kFHalo + kFT && ry >= kFHalo && ry < kFHalo + kFT)
                *reinterpret_cast<float*>(dom + static_cast<size_t>(y) * dpitch + 4 * static_cast<size_t>(x)) =
                    static_cast<float>(r - mx);
            const int d = r > mx ? r - mx : 0;
            const int v = r > mx ? r : mx;
            const int mn = g < b ? g : b;
            const int diff = v - (r < mn ? r : mn);
            const int keep0 = (d > c_tab.margin - 1) & (r > c_tab.min_r - 1);
            int sd = f.c2seg ? (keep0 & (d >= s_thr[r])) : keep0;
            int pv = keep0;
            if (!keep0 && v >= c_tab.v_min && diff >= s_dmin[v] && bright8_sh(b, g, r, s_sdiv, s_hdiv)) {
                if (!f.c2seg) sd = 1;
                pv = 1;
            }
            if (f.want_perm && f.c2bloom && !pv && min(b, min(g, r)) > c_tab.blown - 1) pv = 1;
            sv = sd ? 255 : 0;
            pv8 = pv ? 255 : 0;
        }
        raw_s[i] = sv;
        raw_p[i] = pv8;
    }
    __syncthreads();
    for (int plane = 0; plane < 2; plane++) {
        const bool want = plane == 0 ? f.want_seed : f.want_perm;
        if (!want) continue;                                // uniform across the block
        close5_shared(plane == 0 ? raw_s : raw_p, h1, dd, h2, e, x0, y0, W, H, tid, nt);
        unsigned char* out = plane == 0 ? seed_out : perm_out;
        const size_t op = plane == 0 ? sp : pp;
        // the closed plane as BIT PLANE words too (mask_hyst: the GPU chroma hysteresis' inputs); kFT == 32 and nt a multiple of
        // 32, so a warp is one aligned 32-pixel word of one tile row, and every lane takes the same number of turns
        unsigned* const bo = plane == 0 ? seed_bits : perm_bits;
        const int Ww = (W + 31) / 32;
        for (int i = tid; i < kFT * kFT; i += nt) {
            const int r = i / kFT, c = i - r * kFT;
            const int x = x0 + c, y = y0 + r;
            if (x < W && y < H) out[static_cast<size_t>(y) * op + x] = e[i];
            if (bo) {                                       // uniform across the block
                const unsigned bv = __ballot_sync(0xffffffffu, x < W && y < H && e[i] != 0);
                if (c == 0 && y < H) bo[y * Ww + x0 / 32] = bv;
            }
        }
        __syncthreads();
    }
}

// k_weak3 (| extra) + close(ones 5x5) as hyst_seg launches them: the weak mask's bits (WK) and the strong mask's bits (SB) of the
// tile's rows (a warp is one 32-pixel word of one row: blockDim.x == 32 and x0 a multiple of 32). The weak bytes are not written:
// hyst_seg's kernels read the bits only.
__global__ void __launch_bounds__(256) k_weak_fused(const unsigned char* __restrict__ src, size_t spitch,
                                                    const unsigned char* __restrict__ strong, size_t stpitch,
                                                    const unsigned char* __restrict__ extra, size_t epitch, int W, int H,
                                                    int dom_thr, int r_thr, int num, unsigned* __restrict__ wbits,
                                                    unsigned* __restrict__ sbits) {
    __shared__ unsigned char raw[kFR * kFR];
    __shared__ unsigned char h1[kFR * kFD], dd[kFD * kFD], h2[kFD * kFT], e[kFT * kFT];
    const int tid = threadIdx.y * blockDim.x + threadIdx.x, nt = blockDim.x * blockDim.y;
    const int x0 = blockIdx.x * kFT, y0 = blockIdx.y * kFT;
    for (int i = tid; i < kFR * kFR; i += nt) {             // k_weak3's law, out-of-image 0
        const int ry = i / kFR, rx = i - ry * kFR;
        const int x = x0 - kFHalo + rx, y = y0 - kFHalo + ry;
        unsigned char v = 0;
        if (x >= 0 && x < W && y >= 0 && y < H) {
            const unsigned char* p = src + static_cast<size_t>(y) * spitch + 3 * static_cast<size_t>(x);
            const int b = p[0], g = p[1], r = p[2];
            const int mx = b > g ? b : g;
            const int dom8 = r > mx ? (r - mx) : 0;
            const bool w = (dom8 > dom_thr) && (r > r_thr) && (100 * dom8 - num * r >= 0);
            v = (w || strong[static_cast<size_t>(y) * stpitch + x] != 0) ? 255 : 0;
            if (extra) v = static_cast<unsigned char>(v | extra[static_cast<size_t>(y) * epitch + x]);
        }
        raw[i] = v;
    }
    __syncthreads();
    close5_shared(raw, h1, dd, h2, e, x0, y0, W, H, tid, nt);
    const int Ww = (W + 31) / 32;
    const int x = x0 + static_cast<int>(threadIdx.x);
    for (int r = threadIdx.y; r < kFT; r += blockDim.y) {   // one warp a row of the tile
        const int y = y0 + r;
        if (y >= H) break;                                  // uniform across the warp
        const bool won = x < W && e[r * kFT + threadIdx.x] != 0;
        const bool son = x < W && strong[static_cast<size_t>(y) * stpitch + x] != 0;
        const unsigned wv = __ballot_sync(0xffffffffu, won), sv = __ballot_sync(0xffffffffu, son);
        if (threadIdx.x == 0 && x < W) {
            wbits[y * Ww + x / 32] = wv;
            sbits[y * Ww + x / 32] = sv;
        }
    }
}

// V3's segmentation components (hyst_seg): the kernels
#include "comps_cuda.cuh"
// hyst_seg's counter blocks (CC_N ints each): the weak mask's pass, the mask's, the strong mask's, and chroma_seg's changed-only
// filter (its components pass, and at CC_X_* the pixel counts of the grown mask, the strong mask and the base)
constexpr int kCcBlocks = 4;
constexpr int CC_X_OB = 5, CC_X_SB = 6, CC_X_BASE = 7;   // in the fourth block (its pass uses CC_ROOTS and CC_ROOT_OVF only)

// chroma_seg's changed-only test (PipelineV2::add_chroma_): X = OB & ~bits(base), the grown mask's pixels the flown mask lacks,
// and the pixel counts of OB, SB and base summed into cnt[CC_X_OB], cnt[CC_X_SB], cnt[CC_X_BASE] (a block's sums first, then one
// atomic each). blockDim (32, 8): a warp is one 32-pixel word of one row (the bits past W are zero in every plane).
__global__ void __launch_bounds__(256) k_changed_bits(const unsigned* __restrict__ OB, const unsigned* __restrict__ SB,
                                                      const unsigned char* __restrict__ base, size_t bp, int W, int H,
                                                      unsigned* __restrict__ X, int* cnt) {
    __shared__ int s_n[3];
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    if (tid < 3) s_n[tid] = 0;
    __syncthreads();
    const int x = blockIdx.x * 32 + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (y < H) {                                            // uniform across the warp
        const bool on = x < W && base[static_cast<size_t>(y) * bp + x] != 0;
        const unsigned bb = __ballot_sync(0xffffffffu, on);
        if (threadIdx.x == 0 && x < W) {
            const int i = y * ((W + 31) / 32) + x / 32;
            const unsigned ob = OB[i];
            X[i] = ob & ~bb;
            atomicAdd(&s_n[0], __popc(ob));
            atomicAdd(&s_n[1], __popc(SB[i]));
            atomicAdd(&s_n[2], __popc(bb));
        }
    }
    __syncthreads();
    if (tid == 0) {
        if (s_n[0]) atomicAdd(&cnt[CC_X_OB], s_n[0]);
        if (s_n[1]) atomicAdd(&cnt[CC_X_SB], s_n[1]);
        if (s_n[2]) atomicAdd(&cnt[CC_X_BASE], s_n[2]);
    }
}

constexpr int kCompsMarks = 32;  // hyst_seg's launch, timed in parts (set_comps_profile): events after its kernels

// ---------------------------------------------------------------------------
// the strong mask's chroma hysteresis on the GPU (mask_hyst; 2026-11-18): gn::Core::hysteresis (detect.cpp) after the closes
// ---------------------------------------------------------------------------
// The CPU law: for each 8-connected component k of the closed seed, its envelope E_k (its bbox grown along the short side by the
// side difference, both ways, clipped to the image) and the pixels of the closed permissive mask 8-connected to k INSIDE E_k --
// perm's runs clipped to E_k's columns, flooded from the segments that share a pixel with k -- are OR-ed into the seed. The
// seed is a subset of perm (detect.cpp: seed = keep0 [& chroma] or keep0 | bright, perm = keep0 | bright [| blown], then the same
// close, which is monotone), and k is 8-connected inside its own bbox, so every pixel of k lies in ONE component of perm & E_k:
// the flood reaches exactly that component, whichever of k's pixels it starts from -- here k's root (its first pixel).
// So each component is a JOB: the 8-connected components of perm & E_k by union-find over E_k's pixels (a label per pixel in
// a scratch arena, the jobs' envelopes laid end to end: no serial flood), and the pixels whose root is the root of k's first
// pixel OR-ed into one bit plane (atomicOr: the union is order-free). The mask is that plane | the seed. The same set as the
// CPU's, so the same bytes.
constexpr int kShMaxPx = 1 << 22;  // the arena's labels (the jobs' envelopes summed); more: the CPU path for the frame
constexpr int kShTile = 256;       // envelope words a block takes at a time (a thread a 32-pixel word)
constexpr int kShBlocks = 256;     // the grid of the per-pixel passes (grid-stride over the tiles)
constexpr int kShJobInts = 8;      // a job: r0, c0, w, h, arena offset, root (local index), first tile, -
constexpr int CC_SH_OVF = 7;       // in the strong mask's counter block (its pass uses CC_ROOTS / CC_ROOT_OVF): the arena overflowed
constexpr int CC_SH_PX = 4;        // ... the arena's pixels, and the tiles (the hysteresis pass's CC_JOBS / CC_TILES slots unused)
constexpr int CC_SH_TILES = 5;

// one block of 1024 over the seed's components (B): each one's envelope, its arena offset and first tile (block scans)
__global__ void k_sh_jobs(CcBufs B, int* cnt, int W, int H, int* jobs) {
    const int n = min(cnt[CC_ROOTS], B.cap);
    int base_px = 0, base_t = 0;
    for (int i0 = 0; i0 < n; i0 += 1024) {
        const int i = i0 + threadIdx.x;
        int area = 0, tiles = 0, r0 = 0, c0 = 0, w = 0, h = 0, rl = 0;
        if (i < n) {
            const int r = B.roots[i];
            const int x = B.minx[r], y = r / W, bw = B.maxx[r] - x + 1, bh = B.maxy[r] - y + 1;
            const int deficit = max(bw, bh) - min(bw, bh);   // detect.cpp hysteresis: the envelope
            const int dx = bw < bh ? deficit : 0, dy = bh < bw ? deficit : 0;
            r0 = max(y - dy, 0);
            const int r1 = min(y + bh + dy, H);
            c0 = max(x - dx, 0);
            const int c1 = min(x + bw + dx, W);
            w = c1 - c0;
            h = r1 - r0;
            area = w * h;
            tiles = ((((c0 + w - 1) >> 5) - (c0 >> 5) + 1) * h + kShTile - 1) / kShTile;
            rl = (y - r0) * w + (r - y * W - c0);
        }
        int tp = 0, tt = 0;
        const int po = base_px + block_scan_excl(area, &tp);
        const int to = base_t + block_scan_excl(tiles, &tt);
        if (i < n) {
            int* o = jobs + static_cast<size_t>(i) * kShJobInts;
            o[0] = r0;
            o[1] = c0;
            o[2] = w;
            o[3] = h;
            o[4] = po;
            o[5] = rl;
            o[6] = to;
            o[7] = 0;
        }
        base_px += tp;
        base_t += tt;
    }
    if (threadIdx.x == 0) {
        cnt[CC_SH_PX] = base_px;
        cnt[CC_SH_TILES] = base_t;
        if (base_px > kShMaxPx) cnt[CC_SH_OVF] = 1;
    }
}

// a tile's job (the last job whose first tile is at or before it), by binary search in thread 0
__device__ __forceinline__ int sh_job_of(const int* jobs, int n, int t) {
    int lo = 0, hi = n - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (jobs[static_cast<size_t>(mid) * kShJobInts + 6] <= t) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}
// the first pixel (>= c0) of the run of set pixel x of row y: a label points at its run's start from the first pass, so the
// union-find's trees are a link per run, not per pixel
__device__ __forceinline__ int run_start(const unsigned* P, int Ww, int x, int y, int c0) {
    int wx = x >> 5;
    unsigned z = ~P[y * Ww + wx] & ((x & 31) ? ((1u << (x & 31)) - 1u) : 0u);   // clear pixels left of x in its word
    while (!z) {
        if (wx * 32 <= c0) return c0;
        wx--;
        z = ~P[y * Ww + wx];
    }
    return max(wx * 32 + 32 - __clz(z), c0);
}

// On the envelope's words (perm's bits inside E_k's columns and rows; a thread a word, the bits as d_cc_*): pass 0 labels every
// set pixel with its run's first pixel (inside E_k); pass 1 unites each run with the 8-adjacent runs of the row above, one link
// per overlap (d_cc_merge's rule); pass 2 ORs into FB the segments whose root is the root of k's first pixel. Unset pixels are
// never labelled nor read.
template <int PASS>
__global__ void __launch_bounds__(256) k_sh_cc(const unsigned* __restrict__ PB, const int* cnt, const int* __restrict__ jobs, int W,
                                               int* __restrict__ L, unsigned* __restrict__ FB) {
    __shared__ int s_job, s_rr;
    const int Ww = (W + 31) / 32;
    const int n = cnt[CC_ROOTS], tiles = cnt[CC_SH_TILES];
    if (cnt[CC_SH_OVF] || cnt[CC_ROOT_OVF]) return;
    for (int t = blockIdx.x; t < tiles; t += gridDim.x) {
        __syncthreads();
        if (threadIdx.x == 0) {
            s_job = sh_job_of(jobs, n, t);
            if (PASS == 2) {
                const int* j = jobs + static_cast<size_t>(s_job) * kShJobInts;
                s_rr = cc_find(L + j[4], j[5]);
            }
        }
        __syncthreads();
        const int* j = jobs + static_cast<size_t>(s_job) * kShJobInts;
        const int r0 = j[0], c0 = j[1], w = j[2], h = j[3];
        int* const Lj = L + j[4];
        // the job's words: columns c0 >> 5 .. (c0 + w - 1) >> 5 of rows r0 .. r0 + h - 1, a thread a word
        const int wx0 = c0 >> 5, nwx = ((c0 + w - 1) >> 5) - wx0 + 1;
        const int lw = (t - j[6]) * kShTile + threadIdx.x;
        if (lw >= nwx * h) continue;
        const int ly = lw / nwx, wx = wx0 + (lw - ly * nwx), y = r0 + ly, base = wx * 32;
        // the envelope's columns of word wx (and of its neighbours)
        const auto colm = [&](int q) -> unsigned {
            const int lo = max(c0 - 32 * q, 0), hi = min(c0 + w - 32 * q, 32);
            return hi <= lo ? 0u : ((hi == 32 ? 0xffffffffu : ((1u << hi) - 1u)) & ~((1u << lo) - 1u));
        };
        const auto word = [&](int q, int yy) -> unsigned {
            return (q < 0 || q >= Ww || yy < r0 || yy >= r0 + h) ? 0u : (PB[yy * Ww + q] & colm(q));
        };
        const unsigned b = word(wx, y);
        if (!b) continue;
        const int lrow = ly * w - c0;                     // local index of pixel x on this row: lrow + x
        if (PASS == 0) {
            // every set pixel's label: its run's first pixel (a run from the word to the left: that run's start)
            const unsigned lw_ = word(wx - 1, y);
            for (unsigned tt = b; tt;) {
                const int i = __ffs(tt) - 1;
                const unsigned rest = ~(tt >> i);
                const int e = rest ? i + __ffs(rest) - 1 : 32;       // the segment [i, e)
                const unsigned seg = (e - i == 32) ? 0xffffffffu : (((1u << (e - i)) - 1u) << i);
                tt &= ~seg;
                int st = base + i;
                if (i == 0 && (lw_ >> 31)) st = run_start(PB, Ww, base - 1, y, c0);   // PB within the envelope: c0 bounds it
                for (int x = base + i; x < base + e; x++) Lj[lrow + x] = lrow + st;
            }
        } else if (PASS == 1) {
            if (ly == 0) continue;
            const unsigned u = word(wx, y - 1), uw = word(wx - 1, y - 1), ue = word(wx + 1, y - 1);
            const unsigned ul = (u << 1) | (uw >> 31), ur = (u >> 1) | (ue << 31);
            if (!(u | ul | ur)) continue;
            const unsigned bl = (b << 1) | (word(wx - 1, y) >> 31), br = (b >> 1) | (word(wx + 1, y) << 31);
            const unsigned mn = b & u & ~(bl & ul), mnw = b & ~u & ul & ~bl, mne = b & ~u & ur & ~br;   // as d_cc_merge
            for (unsigned tt = mn | mnw | mne; tt; tt &= tt - 1u) {
                const int i = __ffs(tt) - 1;
                const unsigned bit = 1u << i;
                const int p = lrow + base + i, a = p - w;
                if (mn & bit) cc_unite(Lj, p, a);
                if (mnw & bit) cc_unite(Lj, p, a - 1);
                if (mne & bit) cc_unite(Lj, p, a + 1);
            }
        } else {
            // the set pixels whose root is the job root's, a find per segment (a segment's pixels share their run's label)
            unsigned hit = 0u;
            for (unsigned tt = b; tt;) {
                const int i = __ffs(tt) - 1;
                const unsigned rest = ~(tt >> i);
                const int e = rest ? i + __ffs(rest) - 1 : 32;
                const unsigned seg = (e - i == 32) ? 0xffffffffu : (((1u << (e - i)) - 1u) << i);
                tt &= ~seg;
                if (cc_find(Lj, lrow + base + i) == s_rr) hit |= seg;
            }
            if (hit) atomicOr(&FB[y * Ww + wx], hit);
        }
    }
}

// the mask's bytes from its bits: (SB | FB) ? 255 : 0
__global__ void k_bits_bytes(const unsigned* __restrict__ SB, const unsigned* __restrict__ FB, unsigned char* __restrict__ out,
                             size_t op, int W, int H) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    const int i = y * ((W + 31) / 32) + (x >> 5);
    out[static_cast<size_t>(y) * op + x] = (((SB[i] | FB[i]) >> (x & 31)) & 1u) ? 255 : 0;
}

// ---------------------------------------------------------------------------
// host side: buffers, context, tables
// ---------------------------------------------------------------------------

// One frame-sized plane: a device allocation plus (optionally) a pinned host staging buffer,
// copied with one flat cudaMemcpyAsync each way (the discrete-GPU path). In the zero-copy mode
// (Ctx::mapped_io: an integrated GPU, the Jetson) a host-backed plane is instead ONE
// cudaHostAllocMapped allocation whose device alias comes from cudaHostGetDevicePointer: the
// kernels read and write it in place and nothing is copied by the GPU.
struct Plane {
    unsigned char* host = nullptr;
    unsigned char* dev = nullptr;
    size_t pitch = 0;        // device row pitch, bytes (>= 32-byte aligned)
    size_t hpitch = 0;       // host row pitch, bytes
    size_t rowbytes = 0;     // valid bytes per row
    int rows = 0;
    bool mapped = false;     // host and dev are the same allocation
};

// ---- zero-copy cv::Mat (the integrated GPU) ----
// The Orin's CPU and GPU share one DRAM, and a cudaHostAllocMapped buffer is the same memory to
// both (cacheable on the CPU, I/O-coherent for the GPU). An output the kernels write into a
// cv::Mat allocated there needs no copy at all, and an input already there (a mask this module
// returned, fed back in) is read where it is. MappedAllocator is that cv::MatAllocator: buffers
// from cudaHostAlloc(Mapped), the device alias in UMatData::userdata, and a free list by size so
// that each frame's masks take the buffers the previous frame's gave back (no CUDA allocation in
// the steady state). The list never shrinks; it is bounded by the most such Mats alive at once
// (a few frames' masks). A buffer CUDA refuses falls back to ordinary memory (userdata null),
// which the callers then treat as an ordinary Mat (one copy).
class MappedAllocator : public cv::MatAllocator {
public:
    cv::UMatData* allocate(int dims, const int* sizes, int type, void* data0, size_t* step, cv::AccessFlag,
                           cv::UMatUsageFlags) const override {
        size_t total = CV_ELEM_SIZE(type);               // OpenCV's StdMatAllocator::allocate, the memory aside
        for (int i = dims - 1; i >= 0; i--) {
            if (step) {
                if (data0 && step[i] != 0x7fffffff) {      // CV_AUTOSTEP (core_c.h)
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
        void* h = take(total);
        void* d = nullptr;
        if (h && cudaHostGetDevicePointer(&d, h, 0) != cudaSuccess) {
            cudaGetLastError();
            d = nullptr;
        }
        u->handle = h;                                   // non-null: a mapped buffer (back to the free list)
        if (!h) h = cv::fastMalloc(total);
        u->data = u->origdata = static_cast<uchar*>(h);
        u->userdata = d;
        return u;
    }
    bool allocate(cv::UMatData* u, cv::AccessFlag, cv::UMatUsageFlags) const override { return u != nullptr; }
    void deallocate(cv::UMatData* u) const override {
        if (!u) return;
        if (!(u->flags & cv::UMatData::USER_ALLOCATED)) {
            if (u->handle) {
                std::lock_guard<std::mutex> lk(m_);
                free_.emplace(u->size, u->handle);
            } else {
                cv::fastFree(u->origdata);
            }
        }
        delete u;
    }

private:
    void* take(size_t n) const {
        {
            std::lock_guard<std::mutex> lk(m_);
            auto it = free_.find(n);
            if (it != free_.end()) {
                void* p = it->second;
                free_.erase(it);
                return p;
            }
        }
        void* h = nullptr;
        if (cudaHostAlloc(&h, n, cudaHostAllocMapped) != cudaSuccess) {
            cudaGetLastError();
            return nullptr;
        }
        return h;
    }
    mutable std::mutex m_;
    mutable std::multimap<size_t, void*> free_;
};

MappedAllocator* mapped_alloc() {
    static MappedAllocator* a = new MappedAllocator;    // never destroyed: Mats may outlive any static
    return a;
}

// the device address of a Mat this module allocated mapped; nullptr for any other Mat
unsigned char* dev_of(const cv::Mat& m) {
    if (m.empty() || !m.u || m.u->currAllocator != mapped_alloc() || !m.u->userdata) return nullptr;
    return static_cast<unsigned char*>(m.u->userdata) + (m.data - m.u->data);
}

// chroma_seg_launch: a chroma_seg launched and not yet waited for, then (hs_settle) its results; defined below
struct PendingHs;
struct Ctx {
    bool tried = false;
    bool ok = false;
    std::string st = "cuda: not initialised";
    cudaStream_t stream = nullptr;
    bool integrated = false;          // cudaDevAttrIntegrated (and the device can map host memory)
    int io_mode = -1;                 // set_zero_copy: -1 auto (= integrated), 0 off, 1 on
    bool mapped_io = false;           // the zero-copy mode in force
    int W = 0, H = 0;
    Plane img;                        // 3W bytes/row, host-backed (an input frame not already mapped)
    Plane strong, extra;              // W bytes/row, host-backed (the weak passes' inputs, likewise)
    Plane pix_a, pix_b;               // device-only: seed / perm (or weak3) before the close
    Plane t1, t2;                     // device-only morphology scratch
    Plane out_a, out_b, dom, cn1, cn2;    // discrete path: the outputs' device planes + staging
    Plane cnf;                        // device-only: chroma_seg's chroma_new at step 1 (the weak mask's `extra`, never read back)
    Plane base;                       // W bytes/row, host-backed: chroma_seg's `base` (the flown hysteresis' mask)
    unsigned long long tab_hash = 0;
    bool tab_valid = false;
    bool lut_valid = false;
    float lut[256];                   // what c_lut holds when lut_valid
    // the bound frame's image on the device (FrameKey::id; 0: none known) and where it is
    unsigned long long img_id = 0;
    const unsigned char* img_dev = nullptr;
    size_t img_pitch = 0;
    // results of the bound frame computed ahead, in another call's launch (no call, no wait of their own):
    unsigned long long dom_id = 0;    // red_dominance_f32, from the strong mask's launch
    cv::Mat dom_cache;
    unsigned long long half_id = 0;   // chroma_new at step 2, from the flown hysteresis' launch (prefetch_chroma_half)
    cv::Mat half_cache, half_strong;  // the strong mask it was made from (held: its address cannot be reused)
    ChromaParams half_p;
    unsigned long long uploads = 0;   // images staged to the device (image_uploads())
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;   // around each call's kernels (kernel_time)
    cudaEvent_t ev_done = nullptr;    // a call's end; waited on with a BLOCKING sync (wait())
    double kernel_ms = 0.0;
    unsigned long long calls = 0;     // waits (one per call that reached the GPU)
    int repeat = 1;                   // set_kernel_repeat
    double wait_ms = 0.0;             // wall ms in wait() (kernel_time)
    // hyst_seg: the weak mask (device-only), the components' scratch (device; W * H ints each), the counters of its three passes
    // (device) and their copy for the host (mapped)
    Plane wk;
    CcBufs cc;
    CcBufs cc2;                       // the strong mask's components pass (beside the weak mask's)
    int cc_n = 0;                     // pixels the scratch holds
    int* cc_cnt = nullptr;            // kCcBlocks x CC_N
    int* jobs = nullptr;              // cc.cap x kJobInts
    int* meta_h = nullptr;            // mapped, kCcBlocks x CC_N
    int* meta_d = nullptr;
    int* rec_dev[2] = {nullptr, nullptr};           // a discrete GPU's records and crops (CompsOut): the mask's, the strong mask's
    unsigned char* crop_dev[2] = {nullptr, nullptr};
    int crop_dev_n[2] = {0, 0};
    bool fused = true;                // set_fused_kernels: k_mask_fused / k_weak_fused (false: the separate passes, as before)
    // set_comps_profile (diagnostics): an event after each part of hyst_seg's launch, the parts' GPU ms summed
    bool cprof = false;
    cudaEvent_t cev[kCompsMarks] = {};
    const char* cev_label[kCompsMarks] = {};
    int cev_n = 0;                    // events recorded in the current call
    double cprof_ms[kCompsMarks] = {};          // summed per label (a call's parts vary: the strong pass, the mask's pass asked or not)
    const char* cprof_label[kCompsMarks] = {};
    unsigned long long cprof_calls = 0;
    // mask_hyst: the jobs' label arena (kShMaxPx ints, device)
    int* sh_l = nullptr;
    unsigned long long mask_hyst_done = 0;   // mask_hyst_done()
    PendingHs* hs = nullptr;                 // chroma_seg_launch's call (pending or settled), owned
    // refine_edges: the jobs and results (host-backed, rows of one EdgeJob / EdgeRes, grown by doubling) and the bilinear table
    Plane ej, er, bilin;
    bool bilin_ok = false;
    const float* bilin_src = nullptr;
};

Ctx& ctx() {
    static Ctx c;
    return c;
}
std::mutex& mtx() {
    static std::mutex m;
    return m;
}

// Any CUDA error retires the GPU path for the rest of the process: available() goes false,
// status() says what happened, and every entry point falls back to the CPU from then on.
bool fail(cudaError_t e, const char* what) {
    Ctx& c = ctx();
    c.ok = false;
    c.tried = true;
    char buf[256];
    std::snprintf(buf, sizeof(buf), "cuda: failed at %s (%s)", what, cudaGetErrorString(e));
    c.st = buf;
    return false;
}

#define CK(call)                                            \
    do {                                                    \
        const cudaError_t e_ = (call);                      \
        if (e_ != cudaSuccess) return fail(e_, #call);      \
    } while (0)

size_t align_up(size_t v, size_t a) { return (v + a - 1) / a * a; }

void plane_free(Plane& pl) {
    if (pl.mapped) {
        if (pl.host) cudaFreeHost(pl.host);
    } else {
        if (pl.dev) cudaFree(pl.dev);
        if (pl.host) cudaFreeHost(pl.host);
    }
    pl = Plane();
}

// rows x rowbytes, device pitch 32-byte aligned: one whole memory sector per row, so a warp
// of 32 byte-wide lanes reads and writes exactly one aligned sector, and 960- and 1920-wide
// frames (and their 3- and 4-byte-per-pixel planes) need no padding at all, which keeps the
// staging copies flat as well. The pinned host staging buffer is given the SAME pitch, padding
// and all, so that H2D and D2H are one flat cudaMemcpyAsync instead of a strided
// cudaMemcpy2DAsync: measured here (WSL, PCIe), the strided form of the 960x540 image costs
// milliseconds while the flat one costs ~0.2 ms. The padding bytes are never read.
bool plane_alloc(Plane& pl, int rows, size_t rowbytes, bool want_host) {
    const Ctx& c = ctx();
    const bool mapped = c.mapped_io && want_host;
    if (pl.rows == rows && pl.rowbytes == rowbytes && pl.dev && (!want_host || pl.host) && pl.mapped == mapped) return true;
    plane_free(pl);
    const size_t pitch = align_up(rowbytes, 32);
    const size_t bytes = pitch * static_cast<size_t>(rows);
    if (mapped) {
        void* h = nullptr;
        CK(cudaHostAlloc(&h, bytes, cudaHostAllocMapped));
        void* d = nullptr;
        CK(cudaHostGetDevicePointer(&d, h, 0));
        pl.host = static_cast<unsigned char*>(h);
        pl.dev = static_cast<unsigned char*>(d);
        pl.mapped = true;
    } else {
        void* d = nullptr;
        CK(cudaMalloc(&d, bytes));
        pl.dev = static_cast<unsigned char*>(d);
        if (want_host) {
            void* h = nullptr;
            CK(cudaHostAlloc(&h, bytes, cudaHostAllocDefault));
            pl.host = static_cast<unsigned char*>(h);
        }
    }
    pl.pitch = pitch;
    pl.hpitch = pitch;
    pl.rowbytes = rowbytes;
    pl.rows = rows;
    return true;
}

bool plane_upload(Plane& pl) {
    if (pl.mapped) return true;     // zero-copy: the kernels read the host allocation itself
    CK(cudaMemcpyAsync(pl.dev, pl.host, pl.pitch * static_cast<size_t>(pl.rows),
                       cudaMemcpyHostToDevice, ctx().stream));
    return true;
}

bool plane_download(Plane& pl) {
    if (pl.mapped) return true;
    CK(cudaMemcpyAsync(pl.host, pl.dev, pl.pitch * static_cast<size_t>(pl.rows),
                       cudaMemcpyDeviceToHost, ctx().stream));
    return true;
}

void free_all() {
    Ctx& c = ctx();
    for (Plane* p : {&c.img, &c.strong, &c.extra, &c.pix_a, &c.pix_b, &c.t1, &c.t2, &c.out_a, &c.out_b, &c.dom, &c.cn1, &c.cn2,
                     &c.wk, &c.cnf, &c.base, &c.ej, &c.er, &c.bilin})
        plane_free(*p);
    c.bilin_ok = false;
    c.bilin_src = nullptr;
    for (int** p : {&c.cc.L, &c.cc.area, &c.cc.minx, &c.cc.maxx, &c.cc.maxy, &c.cc.aux, &c.cc.roots, &c.cc2.L, &c.cc2.area,
                    &c.cc2.minx, &c.cc2.maxx, &c.cc2.maxy, &c.cc2.aux, &c.cc2.roots, &c.cc_cnt, &c.jobs})
        if (*p) {
            cudaFree(*p);
            *p = nullptr;
        }
    for (unsigned** p : {&c.cc.wk, &c.cc.sb, &c.cc.ob})
        if (*p) {
            cudaFree(*p);
            *p = nullptr;
        }
    c.cc2.wk = c.cc2.sb = c.cc2.ob = nullptr;
    if (c.sh_l) cudaFree(c.sh_l);
    c.sh_l = nullptr;
    for (int s = 0; s < 2; s++) {
        if (c.rec_dev[s]) cudaFree(c.rec_dev[s]);
        if (c.crop_dev[s]) cudaFree(c.crop_dev[s]);
        c.rec_dev[s] = nullptr;
        c.crop_dev[s] = nullptr;
        c.crop_dev_n[s] = 0;
    }
    c.cc_n = 0;
    c.img_id = c.dom_id = c.half_id = 0;
    c.img_dev = nullptr;
    c.dom_cache.release();
    c.half_cache.release();
    c.half_strong.release();
}

// the zero-copy mode from io_mode and the device (a change frees every plane: they are made again in the new mode)
void apply_io() {
    Ctx& c = ctx();
    const bool m = c.io_mode < 0 ? c.integrated : c.io_mode > 0;
    if (m != c.mapped_io) {
        free_all();
        c.mapped_io = m;
    }
}

bool init_locked() {
    Ctx& c = ctx();
    if (c.tried) return c.ok;
    c.tried = true;
    int n = 0;
    cudaError_t e = cudaGetDeviceCount(&n);
    if (e != cudaSuccess || n <= 0) {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "cuda: no device (%s)",
                      e == cudaSuccess ? "count 0" : cudaGetErrorString(e));
        c.st = buf;
        return false;
    }
    cudaSetDeviceFlags(cudaDeviceMapHost);   // best effort; harmless where it is the default
    cudaGetLastError();
    // device 0, without replacing a context the thread already has current (a bench's green context: v3_gsc_bench
    // --gsc-green-sms binds the thread before the first CUDA call, and cudaSetDevice would put the primary one back)
    int cur = -1;
    if (cudaGetDevice(&cur) != cudaSuccess || cur != 0) CK(cudaSetDevice(0));
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    // the detector's stream at the device's HIGHEST priority: V3 is the primary detector, and the
    // repository's convention (docs/architecture/gsc-realtime.md) gives GSC the lowest, so where the
    // two share a GPU the scheduler runs V3's blocks first
    int prio_lo = 0, prio_hi = 0;
    CK(cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi));
    CK(cudaStreamCreateWithPriority(&c.stream, cudaStreamNonBlocking, prio_hi));
    int integ = 0;
    CK(cudaDeviceGetAttribute(&integ, cudaDevAttrIntegrated, 0));
    c.integrated = integ != 0 && prop.canMapHostMemory != 0;
    apply_io();
    CK(cudaEventCreate(&c.ev0));
    CK(cudaEventCreate(&c.ev1));
    CK(cudaEventCreateWithFlags(&c.ev_done, cudaEventBlockingSync | cudaEventDisableTiming));
    int rt = 0, dr = 0;
    cudaRuntimeGetVersion(&rt);
    cudaDriverGetVersion(&dr);
    char buf[512];
    std::snprintf(buf, sizeof(buf), "cuda: %.255s (sm_%d%d%s), runtime %d.%d driver %d.%d",
                  prop.name, prop.major, prop.minor, c.integrated ? ", integrated" : "",
                  rt / 1000, (rt % 1000) / 10, dr / 1000, (dr % 1000) / 10);
    c.st = buf;
    c.ok = true;
    return true;
}

// the frame size: a change frees every plane (and the per-frame results with them)
void ensure_size(int W, int H) {
    Ctx& c = ctx();
    if (c.W != W || c.H != H) {
        free_all();
        c.W = W;
        c.H = H;
    }
}

// detect.cpp:28-34, :149-183 -- the whole constant block for one MaskParams.
void build_tab(const MaskParams& p, DevTab& T) {
    T.sdiv[0] = T.hdiv180[0] = 0;
    for (int i = 1; i < 256; i++) {
        T.sdiv[i] = cv::saturate_cast<int>((255 << 12) / (1. * i));
        T.hdiv180[i] = cv::saturate_cast<int>((180 << 12) / (6. * i));
    }
    const int nr = p.n_ranges < 0 ? 0 : (p.n_ranges > 8 ? 8 : p.n_ranges);
    T.nr = nr;
    int v_min = 256, s_min = 256;        // detect.cpp:149-153
    for (int k = 0; k < nr; k++) {
        for (int j = 0; j < 3; j++) {
            T.lo[k][j] = p.lo[k][j];
            T.hi[k][j] = p.hi[k][j];
        }
        v_min = std::min(v_min, std::max(p.lo[k][2], 0));
        s_min = std::min(s_min, std::max(p.lo[k][1], 0));
    }
    for (int k = nr; k < 8; k++)
        for (int j = 0; j < 3; j++) T.lo[k][j] = T.hi[k][j] = 0;
    T.v_min = v_min;
    T.s_min = s_min;
    T.margin = p.red_dom_margin;
    T.min_r = p.red_dom_min_r;
    T.blown = p.blown_min;
    // detect.cpp:162-170: the chroma test (float)dom >= chroma_min * (float)r as an integer
    // threshold per r, made with the SAME float arithmetic
    {
        const float chroma = static_cast<float>(p.chroma_min);
        for (int r = 0; r < 256; r++) {
            int t = 0;
            while (t < 256 && !(static_cast<float>(t) >= chroma * static_cast<float>(r))) t++;
            T.thr[r] = t;
        }
    }
    // detect.cpp:172-183: S >= s_min as diff >= dmin[v] (256 = never)
    for (int v = 0; v < 256; v++) {
        int d = 0;
        while (d <= v && ((d * T.sdiv[v] + (1 << 11)) >> 12) < s_min) d++;
        T.dmin[v] = d <= v ? d : 256;
    }
}

unsigned long long hash_params(const MaskParams& p) {
    unsigned long long h = 1469598103934665603ULL;
    auto mix = [&h](long long v) {
        h ^= static_cast<unsigned long long>(v);
        h *= 1099511628211ULL;
    };
    mix(p.red_dom_margin);
    mix(p.red_dom_min_r);
    mix(p.c2seg ? 1 : 0);
    mix(p.c2hyst ? 1 : 0);
    mix(p.c2bloom ? 1 : 0);
    unsigned long long bits = 0;
    const double cm = p.chroma_min;
    std::memcpy(&bits, &cm, sizeof(bits));
    mix(static_cast<long long>(bits));
    mix(p.blown_min);
    const int nr = p.n_ranges < 0 ? 0 : (p.n_ranges > 8 ? 8 : p.n_ranges);
    mix(nr);
    for (int k = 0; k < nr; k++)
        for (int j = 0; j < 3; j++) {
            mix(p.lo[k][j]);
            mix(p.hi[k][j]);
        }
    return h;
}

bool ensure_tab(const MaskParams& p) {
    Ctx& c = ctx();
    const unsigned long long h = hash_params(p);
    if (c.tab_valid && c.tab_hash == h) return true;
    DevTab T;
    build_tab(p, T);
    CK(cudaMemcpyToSymbolAsync(c_tab, &T, sizeof(T), 0, cudaMemcpyHostToDevice, c.stream));
    CK(cudaStreamSynchronize(c.stream));     // T is a stack temporary
    c.tab_hash = h;
    c.tab_valid = true;
    return true;
}

unsigned int kmask_of(const unsigned char k5[25]) {
    unsigned int m = 0;
    for (int i = 0; i < 25; i++)
        if (k5[i]) m |= 1u << i;
    return m;
}

dim3 grid_of(int W, int H, dim3 blk) {
    return dim3((W + blk.x - 1) / blk.x, (H + blk.y - 1) / blk.y);
}

// cv::morphologyEx(src, dst, MORPH_CLOSE, k5) = dilate then erode, same kernel, anchor (2,2).
void launch_close(const unsigned char* src, size_t spitch, unsigned char* dst, size_t dpitch, unsigned int kmask,
                  int W, int H, unsigned* bits = nullptr) {   // bits (hyst_seg, the all-ones 5x5 only): the result as a bit plane too
    Ctx& c = ctx();
    const dim3 blk(32, 8);
    const dim3 grd = grid_of(W, H, blk);
    if (kmask == 0x1ffffffu) {           // the all-ones 5x5: separable, four 1-D passes
        k_morph1d<<<grd, blk, 0, c.stream>>>(src, spitch, c.t1.dev, c.t1.pitch, W, H, 1, 1);
        k_morph1d<<<grd, blk, 0, c.stream>>>(c.t1.dev, c.t1.pitch, c.t2.dev, c.t2.pitch, W, H, 0, 1);
        k_morph1d<<<grd, blk, 0, c.stream>>>(c.t2.dev, c.t2.pitch, c.t1.dev, c.t1.pitch, W, H, 1, 0);
        k_morph1d<<<grd, blk, 0, c.stream>>>(c.t1.dev, c.t1.pitch, dst, dpitch, W, H, 0, 0, bits);
    } else {
        k_morph5<<<grd, blk, 0, c.stream>>>(src, spitch, c.t1.dev, c.t1.pitch, W, H, kmask, 1);
        k_morph5<<<grd, blk, 0, c.stream>>>(c.t1.dev, c.t1.pitch, dst, dpitch, W, H, kmask, 0);
    }
}

// A cv::Mat may be non-continuous (a ROI, or a row-padded frame), so the rows go in one at
// a time unless both sides are one flat block.
void stage_in(const cv::Mat& m, Plane& pl, size_t rowbytes) {
    if (m.isContinuous() && pl.hpitch == rowbytes) {
        std::memcpy(pl.host, m.ptr(0), rowbytes * static_cast<size_t>(m.rows));
        return;
    }
    for (int y = 0; y < m.rows; y++)
        std::memcpy(pl.host + static_cast<size_t>(y) * pl.hpitch, m.ptr(y), rowbytes);
}

void stage_out(const Plane& pl, cv::Mat& m, int rows, int cols, int type, size_t rowbytes) {
    m.create(rows, cols, type);
    if (m.isContinuous() && pl.hpitch == rowbytes) {
        std::memcpy(m.ptr(0), pl.host, rowbytes * static_cast<size_t>(rows));
        return;
    }
    for (int y = 0; y < rows; y++)
        std::memcpy(m.ptr(y), pl.host + static_cast<size_t>(y) * pl.hpitch, rowbytes);
}

// The end of a call's work on the stream, waited for by a BLOCKING sync: the waiting thread sleeps instead of spinning,
// so the core is free for the CPU stages running beside it (the classical stage's thread, the pool, GSC's threads on
// the Orin's 8 cores at 25 W). Only this module's waits: the process's other CUDA users keep their own scheduling.
// Every call that reaches the GPU waits exactly once (kernel_time counts them).
bool wait() {
    Ctx& c = ctx();
    CK(cudaEventRecord(c.ev_done, c.stream));
    const auto t0 = std::chrono::steady_clock::now();
    CK(cudaEventSynchronize(c.ev_done));
    c.wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

// the kernels' GPU time of the call just synchronised (kernel_time)
void add_kernel_time() {
    Ctx& c = ctx();
    float ms = 0.0f;
    if (cudaEventElapsedTime(&ms, c.ev0, c.ev1) == cudaSuccess) c.kernel_ms += ms / c.repeat;
    c.calls++;
}

// ---- the frame binding (mask_cuda.hpp bind_frame) and the chroma prefetch ----

thread_local FrameKey t_bound;                 // this thread's bound frame (id 0: none)
std::atomic<unsigned long long> g_next_id{1};
thread_local bool t_pf_on = false;             // prefetch_chroma_half's request on this thread
thread_local ChromaParams t_pf;

bool same_image(const FrameKey& k, const cv::Mat& m) {
    return k.id != 0 && k.data == static_cast<const void*>(m.data) && k.rows == m.rows && k.cols == m.cols &&
           k.step == m.step[0];
}
bool bound(const cv::Mat& img) { return same_image(t_bound, img); }

bool same_params(const ChromaParams& a, const ChromaParams& b) {
    return a.dom_margin == b.dom_margin && a.min_r == b.min_r && a.num == b.num && a.rmin == b.rmin &&
           a.tanh_hue == b.tanh_hue && a.k2 == b.k2 && a.a == b.a && a.b2 == b.b2 && a.s3 == b.s3 && a.lut == b.lut;
}

// ---- inputs and outputs: in place (zero-copy) or through a plane ----

struct In {
    const unsigned char* dev = nullptr;
    size_t pitch = 0;
};

// A Mat input on the device: a mapped Mat of this module where it is (zero-copy mode), else copied into `pl` (staged, then
// uploaded on a discrete GPU; a mapped plane, so one CPU copy and no GPU copy, in the zero-copy mode). `copied`: whether it was.
bool input(const cv::Mat& m, Plane& pl, size_t rowbytes, In& v, bool* copied = nullptr) {
    if (ctx().mapped_io)
        if (unsigned char* d = dev_of(m)) {
            v.dev = d;
            v.pitch = m.step[0];
            if (copied) *copied = false;
            return true;
        }
    if (!plane_alloc(pl, m.rows, rowbytes, true)) return false;
    stage_in(m, pl, rowbytes);
    if (!plane_upload(pl)) return false;
    v.dev = pl.dev;
    v.pitch = pl.pitch;
    if (copied) *copied = true;
    return true;
}

// The frame: once per bound frame (the device keeps it, or reads it in place), else every call.
bool image_in(const cv::Mat& img, In& v) {
    Ctx& c = ctx();
    const bool b = bound(img);
    if (b && c.img_id == t_bound.id && c.img_dev) {
        v.dev = c.img_dev;
        v.pitch = c.img_pitch;
        return true;
    }
    c.img_id = 0;
    bool copied = false;
    if (!input(img, c.img, 3 * static_cast<size_t>(img.cols), v, &copied)) return false;
    if (copied) c.uploads++;
    c.img_dev = v.dev;
    c.img_pitch = v.pitch;
    c.img_id = b ? t_bound.id : 0;
    return true;
}

// An output: in the zero-copy mode a FRESH Mat from the mapped pool that the kernels write in place (handed to the caller as
// it is, no copy); else the plane `pl`, copied back after the wait. Every call's outputs are new Mats, never written over a
// Mat the caller may still hold.
struct Out {
    cv::Mat* m = nullptr;
    Plane* pl = nullptr;
    cv::Mat direct;
    unsigned char* dev = nullptr;
    size_t pitch = 0;
    int rows = 0, cols = 0, type = 0;
    size_t rowbytes = 0;
};

bool out_begin(Out& o, cv::Mat* m, Plane& pl, int rows, int cols, int type) {
    o.m = m;
    o.pl = &pl;
    o.rows = rows;
    o.cols = cols;
    o.type = type;
    o.rowbytes = static_cast<size_t>(cols) * CV_ELEM_SIZE(type);
    if (ctx().mapped_io) {
        cv::Mat t;
        t.allocator = mapped_alloc();
        t.create(rows, cols, type);
        if (unsigned char* d = dev_of(t)) {
            o.direct = t;
            o.dev = d;
            o.pitch = t.step[0];
            return true;
        }
    }
    if (!plane_alloc(pl, rows, o.rowbytes, true)) return false;
    o.dev = pl.dev;
    o.pitch = pl.pitch;
    return true;
}
bool out_download(Out& o) { return !o.direct.empty() || plane_download(*o.pl); }
void out_end(Out& o) {
    if (!o.direct.empty()) *o.m = o.direct;
    else stage_out(*o.pl, *o.m, o.rows, o.cols, o.type, o.rowbytes);
}

ChromaDev chroma_dev(const ChromaParams& p, int step) {
    ChromaDev L;
    L.rmin = p.rmin;
    L.tanh_hue = p.tanh_hue;
    L.k2 = p.k2;
    L.a = p.a;
    L.b2 = p.b2;
    L.s3 = p.s3;
    L.dom_thr = p.dom_margin - 1;
    L.r_thr = p.min_r - 1;
    L.num = p.num;
    L.step = step;
    return L;
}

bool ensure_lut(const float* lut) {
    Ctx& c = ctx();
    if (!c.lut_valid || std::memcmp(c.lut, lut, sizeof(c.lut)) != 0) {
        std::memcpy(c.lut, lut, sizeof(c.lut));
        CK(cudaMemcpyToSymbolAsync(c_lut, c.lut, sizeof(c.lut), 0, cudaMemcpyHostToDevice, c.stream));
        c.lut_valid = true;           // c.lut outlives the copy (it is the context's own)
    }
    return true;
}

// ---- the calls ----

void cmark(const char* label);   // set_comps_profile's marks (below)
void cprof_collect();
bool hs_settle();                // a pending chroma_seg_launch waited for and its results kept (below); every call first

// The strong mask's pixel pass + closes (gn::Core::red_gate_mask_stage) and/or red_dominance_f32: one launch sequence, one
// wait. On the BOUND frame the dominance is made in the same launch even when not asked for, and kept for
// red_dominance_f32 (which then needs no call of its own).
bool run_mask(const cv::Mat& img, const MaskParams& p, cv::Mat* seed_closed, cv::Mat* perm_closed, cv::Mat* dom_f32) {
    if (!init_locked()) return false;
    if (!hs_settle()) return false;
    Ctx& c = ctx();
    if (img.type() != CV_8UC3 || img.rows <= 0 || img.cols <= 0) return false;
    if (!seed_closed && !perm_closed && !dom_f32) return true;
    const int W = img.cols, H = img.rows;
    const bool hyst = (p.c2seg && p.c2hyst) || p.c2bloom;   // detect.cpp:272
    const bool want_seed = seed_closed != nullptr;
    const bool want_perm = perm_closed != nullptr && hyst;
    const bool b = bound(img);
    cv::Mat dom_local;
    cv::Mat* domp = dom_f32 ? dom_f32 : ((want_seed || want_perm) && b ? &dom_local : nullptr);
    const bool want_dom = domp != nullptr;
    // The HSV bright test is only reproducible by the formula; detect.cpp uses cv::cvtColor
    // instead when it does not match this OpenCV build, and then the GPU must stand down.
    if ((want_seed || want_perm) && !gn::hsv_formula_active()) return false;
    const unsigned int kmask = kmask_of(p.k5);
    ensure_size(W, H);
    const size_t w = static_cast<size_t>(W);
    if (want_seed && !plane_alloc(c.pix_a, H, w, false)) return false;
    if (want_perm && !plane_alloc(c.pix_b, H, w, false)) return false;
    if ((want_seed || want_perm) && (!plane_alloc(c.t1, H, w, false) || !plane_alloc(c.t2, H, w, false))) return false;
    if ((want_seed || want_perm) && !ensure_tab(p)) return false;
    In iv;
    if (!image_in(img, iv)) return false;
    Out oa, ob, od;
    if (want_seed && !out_begin(oa, seed_closed, c.out_a, H, W, CV_8UC1)) return false;
    if (want_perm && !out_begin(ob, perm_closed, c.out_b, H, W, CV_8UC1)) return false;
    if (want_dom && !out_begin(od, domp, c.dom, H, W, CV_32FC1)) return false;

    const dim3 blk(32, 8);
    const dim3 grd = grid_of(W, H, blk);
    PixFlags f;
    f.c2seg = p.c2seg ? 1 : 0;
    f.c2bloom = p.c2bloom ? 1 : 0;
    f.want_seed = want_seed ? 1 : 0;
    f.want_perm = want_perm ? 1 : 0;
    f.want_dom = want_dom ? 1 : 0;
    const size_t mpitch = want_seed ? c.pix_a.pitch : c.pix_b.pitch;   // the two scratch planes have one size
    const bool fused = kmask == 0x1ffffffu && c.fused;
    CK(cudaEventRecord(c.ev0, c.stream));
    const bool cp = c.cprof;
    c.cev_n = 0;
    for (int rep_i = 0; rep_i < c.repeat; rep_i++) {   // set_kernel_repeat (diagnostics): the same kernels again
        if (rep_i == 0) cmark("m start");
        if (fused && (want_seed || want_perm)) {    // the all-ones 5x5 (the live path): one kernel (k_mask_fused)
            k_mask_fused<<<dim3((W + kFT - 1) / kFT, (H + kFT - 1) / kFT), dim3(32, 8), 0, c.stream>>>(
                iv.dev, iv.pitch, oa.dev, oa.pitch, ob.dev, ob.pitch, od.dev, od.pitch, W, H, f);
            cmark("m fused");
        } else {
            k_pixel<<<grd, blk, 0, c.stream>>>(iv.dev, iv.pitch, c.pix_a.dev, c.pix_b.dev, mpitch, od.dev, od.pitch, W, H, f);
            cmark("m pixel");
            if (want_seed) launch_close(c.pix_a.dev, c.pix_a.pitch, oa.dev, oa.pitch, kmask, W, H);
            cmark("m close seed");
            if (want_perm) launch_close(c.pix_b.dev, c.pix_b.pitch, ob.dev, ob.pitch, kmask, W, H);
            cmark("m close perm");
        }
        if (rep_i == 0) c.cprof = false;
    }
    if (cp) c.cprof = true;
    CK(cudaGetLastError());
    CK(cudaEventRecord(c.ev1, c.stream));
    if (want_seed && !out_download(oa)) return false;
    if (want_perm && !out_download(ob)) return false;
    if (want_dom && !out_download(od)) return false;
    if (!wait()) return false;
    add_kernel_time();
    if (cp) cprof_collect();
    if (want_seed) out_end(oa);
    if (want_perm) out_end(ob);
    if (perm_closed && !hyst) perm_closed->release();
    if (want_dom) {
        out_end(od);
        if (b) {
            c.dom_cache = *domp;
            c.dom_id = t_bound.id;
        }
    }
    return true;
}

// segment_v2.cpp hyst_weak3_fused (| `extra`) + its 5x5 close, and -- when this thread asked for it
// (prefetch_chroma_half) and the frame is bound -- the chroma test at step 2 on the same strong mask, in the same launch.
bool run_weak(const cv::Mat& strong, const cv::Mat& img, int dm, int mr, int num, const cv::Mat* extra, cv::Mat& weakc) {
    if (!init_locked()) return false;
    if (!hs_settle()) return false;
    Ctx& c = ctx();
    if (img.type() != CV_8UC3 || img.rows <= 0 || img.cols <= 0) return false;
    if (strong.type() != CV_8UC1 || strong.size() != img.size()) return false;
    if (extra && (extra->type() != CV_8UC1 || extra->size() != img.size())) return false;
    // segment_v2.cpp hyst_fusable's bound on num, the one step that is not exact by
    // construction (see its comment): outside it the CPU takes hyst_weak3_ref
    if (num < -65000 || num > 65000) return false;
    const int W = img.cols, H = img.rows;
    const bool b = bound(img);
    const bool pf = t_pf_on && b && !extra && t_pf.lut && t_pf.num >= -65000 && t_pf.num <= 65000;
    const int Wo = (W + 1) / 2, Ho = (H + 1) / 2;
    ensure_size(W, H);
    const size_t w = static_cast<size_t>(W);
    if (!plane_alloc(c.pix_a, H, w, false) || !plane_alloc(c.t1, H, w, false) || !plane_alloc(c.t2, H, w, false)) return false;
    if (pf && !ensure_lut(t_pf.lut)) return false;
    In iv, sv, ev;
    if (!image_in(img, iv)) return false;
    if (!input(strong, c.strong, w, sv)) return false;
    if (extra && !input(*extra, c.extra, w, ev)) return false;
    cv::Mat half;
    Out ow, oh;
    if (!out_begin(ow, &weakc, c.out_a, H, W, CV_8UC1)) return false;
    if (pf && !out_begin(oh, &half, c.cn2, Ho, Wo, CV_8UC1)) return false;
    const ChromaDev L = chroma_dev(t_pf, 2);

    const dim3 blk(32, 8);
    const dim3 grd = grid_of(W, H, blk);
    CK(cudaEventRecord(c.ev0, c.stream));
    for (int rep_i = 0; rep_i < c.repeat; rep_i++) {
        k_weak3<<<grd, blk, 0, c.stream>>>(iv.dev, iv.pitch, sv.dev, sv.pitch, extra ? ev.dev : nullptr, extra ? ev.pitch : 0,
                                           c.pix_a.dev, c.pix_a.pitch, W, H, dm - 1, mr - 1, num);
        launch_close(c.pix_a.dev, c.pix_a.pitch, ow.dev, ow.pitch, 0x1ffffffu, W, H);
        if (pf) k_chroma_new<<<grid_of(Wo, Ho, blk), blk, 0, c.stream>>>(iv.dev, iv.pitch, sv.dev, sv.pitch, oh.dev, oh.pitch, Wo, Ho, L);
    }
    CK(cudaGetLastError());
    CK(cudaEventRecord(c.ev1, c.stream));
    if (!out_download(ow)) return false;
    if (pf && !out_download(oh)) return false;
    if (!wait()) return false;
    add_kernel_time();
    out_end(ow);
    if (pf) {
        out_end(oh);
        c.half_cache = half;
        c.half_strong = strong;
        c.half_p = t_pf;
        c.half_id = t_bound.id;
    }
    return true;
}

// segment_v2.cpp v3_chroma_new at step 1 or 2 (mask_cuda.hpp chroma_new); step 2 on the bound frame and the strong mask the
// flown hysteresis prefetched it for: that result, with no call
bool run_chroma(const cv::Mat& img, const cv::Mat& strong, const ChromaParams& p, int step, cv::Mat& out) {
    if (!init_locked()) return false;
    if (!hs_settle()) return false;
    Ctx& c = ctx();
    if (img.type() != CV_8UC3 || img.rows <= 0 || img.cols <= 0) return false;
    if (strong.type() != CV_8UC1 || strong.size() != img.size() || !p.lut) return false;
    if (step != 1 && step != 2) return false;
    if (p.num < -65000 || p.num > 65000) return false;   // the flown test's integer form (hyst_fusable)
    if (step == 2 && bound(img) && c.half_id == t_bound.id && !c.half_cache.empty() && c.half_strong.data == strong.data &&
        c.half_strong.size() == strong.size() && c.half_strong.step[0] == strong.step[0] && same_params(c.half_p, p)) {
        out = c.half_cache;
        return true;
    }
    const int W = img.cols, H = img.rows;
    const int Wo = (W + step - 1) / step, Ho = (H + step - 1) / step;
    ensure_size(W, H);
    if (!ensure_lut(p.lut)) return false;
    In iv, sv;
    if (!image_in(img, iv)) return false;
    if (!input(strong, c.strong, static_cast<size_t>(W), sv)) return false;
    Out oo;
    if (!out_begin(oo, &out, step == 1 ? c.cn1 : c.cn2, Ho, Wo, CV_8UC1)) return false;
    const ChromaDev L = chroma_dev(p, step);
    const dim3 blk(32, 8);
    CK(cudaEventRecord(c.ev0, c.stream));
    for (int rep_i = 0; rep_i < c.repeat; rep_i++)
        k_chroma_new<<<grid_of(Wo, Ho, blk), blk, 0, c.stream>>>(iv.dev, iv.pitch, sv.dev, sv.pitch, oo.dev, oo.pitch, Wo, Ho, L);
    CK(cudaGetLastError());
    CK(cudaEventRecord(c.ev1, c.stream));
    if (!out_download(oo)) return false;
    if (!wait()) return false;
    add_kernel_time();
    out_end(oo);
    return true;
}

// ---- hyst_seg (mask_cuda.hpp): the hysteresis grow's components and the segmentation's, in one launch ----

constexpr int kCcCap = 65536;     // components a pass lists (more: that pass is not usable, see hyst_seg)

bool ensure_cc(int W, int H) {
    Ctx& c = ctx();
    const int n = W * H;
    if (c.cc_n != n) {
        for (int** p : {&c.cc.L, &c.cc.area, &c.cc.minx, &c.cc.maxx, &c.cc.maxy, &c.cc.aux, &c.cc2.L, &c.cc2.area, &c.cc2.minx,
                        &c.cc2.maxx, &c.cc2.maxy, &c.cc2.aux})
            if (*p) {
                cudaFree(*p);
                *p = nullptr;
            }
        for (int** p : {&c.cc.L, &c.cc.area, &c.cc.minx, &c.cc.maxx, &c.cc.maxy, &c.cc.aux, &c.cc2.L, &c.cc2.area, &c.cc2.minx,
                        &c.cc2.maxx, &c.cc2.maxy, &c.cc2.aux})
            CK(cudaMalloc(reinterpret_cast<void**>(p), sizeof(int) * static_cast<size_t>(n)));
        for (unsigned** p : {&c.cc.wk, &c.cc.sb, &c.cc.ob}) {
            if (*p) cudaFree(*p);
            *p = nullptr;
            CK(cudaMalloc(reinterpret_cast<void**>(p), sizeof(unsigned) * static_cast<size_t>(words_of(W)) * H));
        }
        c.cc_n = n;
    }
    if (!c.cc.roots) CK(cudaMalloc(reinterpret_cast<void**>(&c.cc.roots), sizeof(int) * kCcCap));
    if (!c.cc2.roots) CK(cudaMalloc(reinterpret_cast<void**>(&c.cc2.roots), sizeof(int) * kCcCap));
    if (!c.jobs) CK(cudaMalloc(reinterpret_cast<void**>(&c.jobs), sizeof(int) * kCcCap * kJobInts));
    if (!c.cc_cnt) CK(cudaMalloc(reinterpret_cast<void**>(&c.cc_cnt), sizeof(int) * kCcBlocks * CC_N));
    if (!c.meta_h) {
        void* h = nullptr;
        CK(cudaHostAlloc(&h, sizeof(int) * kCcBlocks * CC_N, cudaHostAllocMapped));
        void* d = nullptr;
        CK(cudaHostGetDevicePointer(&d, h, 0));
        c.meta_h = static_cast<int*>(h);
        c.meta_d = static_cast<int*>(d);
    }
    c.cc.cap = kCcCap;
    c.cc2.cap = kCcCap;
    c.cc2.wk = c.cc.wk;                  // the planes are shared (cc2 reads only the strong one)
    c.cc2.sb = c.cc.sb;
    c.cc2.ob = c.cc.ob;
    return true;
}

// a pass's outputs: the records and the crops, fresh mapped Mats the kernels write in place (null device address: not usable)
// On the Jetson (zero-copy) the kernels write the mapped Mats in place. On a discrete GPU they write device buffers (`slot`: the
// mask's or the strong mask's), and k_copy_out moves the bytes used into the mapped Mats after the kernels' timing ends -- the
// copy a Jetson does not make, kept out of kernel_time like every other output's download.
struct CompsOut {
    cv::Mat rec, crops;
    int* rec_d = nullptr;               // where the kernels write
    unsigned char* crops_d = nullptr;
    int* rec_h = nullptr;               // the mapped Mats' device addresses (== the above on the Jetson)
    unsigned char* crops_h = nullptr;
    int crop_cap = 0;
    bool begin(int W, int H, int slot) {
        Ctx& c = ctx();
        rec.allocator = mapped_alloc();
        rec.create(kCcCap, kRecInts, CV_32S);
        crop_cap = 2 * W * H;
        crops.allocator = mapped_alloc();
        crops.create(1, crop_cap, CV_8U);
        rec_h = reinterpret_cast<int*>(dev_of(rec));
        crops_h = dev_of(crops);
        if (!rec_h || !crops_h) return false;
        if (c.mapped_io) {
            rec_d = rec_h;
            crops_d = crops_h;
            return true;
        }
        if (!c.rec_dev[slot] && cudaMalloc(reinterpret_cast<void**>(&c.rec_dev[slot]), sizeof(int) * kCcCap * kRecInts) != cudaSuccess)
            return fail(cudaGetLastError(), "cudaMalloc(rec)");
        if (c.crop_dev_n[slot] != crop_cap) {
            if (c.crop_dev[slot]) cudaFree(c.crop_dev[slot]);
            c.crop_dev[slot] = nullptr;
            c.crop_dev_n[slot] = 0;
            if (cudaMalloc(reinterpret_cast<void**>(&c.crop_dev[slot]), static_cast<size_t>(crop_cap)) != cudaSuccess)
                return fail(cudaGetLastError(), "cudaMalloc(crops)");
            c.crop_dev_n[slot] = crop_cap;
        }
        rec_d = c.rec_dev[slot];
        crops_d = c.crop_dev[slot];
        return true;
    }
    // the discrete GPU's copy of the bytes used (after the kernels' end event)
    void copy_out(const int* cnt) {
        if (rec_d == rec_h) return;
        Ctx& c = ctx();
        k_copy_out<<<64, 256, 0, c.stream>>>(reinterpret_cast<const uint4*>(rec_d), reinterpret_cast<uint4*>(rec_h), cnt, CC_ROOTS,
                                             kRecInts * 4, kCcCap * kRecInts * 4);
        k_copy_out<<<64, 256, 0, c.stream>>>(reinterpret_cast<const uint4*>(crops_d), reinterpret_cast<uint4*>(crops_h), cnt,
                                             CC_CROP_BYTES, 1, crop_cap);
    }
};

// set_comps_profile: the parts of the call just waited for, added to the per-label sums
void cprof_collect() {
    Ctx& c = ctx();
    for (int i = 1; i < c.cev_n; i++) {
        float t = 0.0f;
        if (cudaEventElapsedTime(&t, c.cev[i - 1], c.cev[i]) != cudaSuccess) continue;
        int j = 0;
        while (j < kCompsMarks && c.cprof_label[j] && std::strcmp(c.cprof_label[j], c.cev_label[i]) != 0) j++;
        if (j == kCompsMarks) continue;
        c.cprof_label[j] = c.cev_label[i];
        c.cprof_ms[j] += t;
    }
}

// set_comps_profile: an event after the work launched so far, labelled
void cmark(const char* label) {
    Ctx& c = ctx();
    if (!c.cprof || c.cev_n >= kCompsMarks) return;
    c.cev_label[c.cev_n] = label;
    cudaEventRecord(c.cev[c.cev_n++], c.stream);
}

// a components pass's job: plane P into scratch B, counters cnt; S (nullable) counted per component, or (euler) the Euler number;
// `o` (nullable): its records and crops
CcJob cc_job(const unsigned* P, const unsigned* S, int euler, const CcBufs& B, int* cnt, const CompsOut* o) {
    CcJob j;
    j.P = P;
    j.S = S;
    j.euler = euler;
    j.B = B;
    j.cnt = cnt;
    if (o) {
        j.rec = o->rec_d;
        j.crops = o->crops_d;
        j.crop_cap = o->crop_cap;
    }
    return j;
}

// the components of one or two planes (nz), side by side
void launch_cc(const CcJob& a, const CcJob& b, int nz, int W, int H, const char* const what[3]) {
    Ctx& c = ctx();
    const dim3 blk = cc_block(), g2 = cc_grid(W, H), grd(g2.x, g2.y, nz);
    k_cc_init<<<grd, blk, 0, c.stream>>>(a, b, W, H);
    cmark(what[0]);
    k_cc_merge<<<grd, blk, 0, c.stream>>>(a, b, W, H);
    cmark(what[1]);
    k_cc_flatten<<<grd, blk, 0, c.stream>>>(a, b, W, H);
    cmark(what[2]);
}
const char* const kCcWeak[3] = {"weak init", "weak merge", "weak flatten"};
const char* const kCcWeakStrong[3] = {"weak+strong init", "weak+strong merge", "weak+strong flatten+euler"};
const char* const kCcMask[3] = {"mask init", "mask merge", "mask flatten+euler"};
const char* const kCcChanged[3] = {"changed init", "changed merge", "changed flatten"};

// the segmentation's outputs of one or two passes: the components listed, recorded and cropped
void launch_seg_out(const CcJob& a, const CcJob& b, int nz, int W, double min_area) {
    Ctx& c = ctx();
    k_cc_select<<<dim3(32, 1, nz), 256, 0, c.stream>>>(a, b, W, min_area);
    cmark("select");
    k_cc_crops<<<dim3(64, 1, nz), 256, 0, c.stream>>>(a, b, W);
    cmark("crops");
}

void comps_end(CompsOut& o, const int* meta, const cv::Mat& key, MaskComps& mc) {
    mc = MaskComps();
    if (meta[CC_ROOT_OVF] || meta[CC_CROP_OVF]) return;
    mc.key = key;
    mc.n = meta[CC_ROOTS];
    mc.rec = o.rec.rowRange(0, std::max(mc.n, 1));
    mc.crops = o.crops;
}

// gn::Core::red_gate_mask_into (detect.cpp) whole on the GPU: run_mask's pixel pass and closes (k_mask_fused, which also writes
// both closed planes as bits), the closed seed's 8-connected components, then the chroma hysteresis flood (k_sh_jobs, k_sh_cc:
// union-find over each envelope) and the mask's bytes -- one launch, one wait, the CPU's hysteresis gone. The live path's configuration only: the all-ones 5x5 fused
// close, the hysteresis on. False, `out` untouched: unavailable, another configuration, or the pass did not fit (more components
// than its list, envelopes past the label arena) -- the caller runs
// red_gate_mask_stage and the CPU's hysteresis instead.
const char* const kCcSeed[3] = {"seed init", "seed merge", "seed flatten"};
bool run_mask_hyst(const cv::Mat& img, const MaskParams& p, cv::Mat& out) {
    if (!init_locked()) return false;
    if (!hs_settle()) return false;
    Ctx& c = ctx();
    if (img.type() != CV_8UC3 || img.rows <= 0 || img.cols <= 0) return false;
    const bool hyst = (p.c2seg && p.c2hyst) || p.c2bloom;   // detect.cpp:272
    const int W = img.cols, H = img.rows;
    if (!hyst || !c.fused || kmask_of(p.k5) != 0x1ffffffu) return false;
    if (!gn::hsv_formula_active()) return false;
    const bool b = bound(img);
    ensure_size(W, H);
    const size_t w = static_cast<size_t>(W);
    if (!plane_alloc(c.pix_a, H, w, false) || !plane_alloc(c.pix_b, H, w, false)) return false;
    if (!ensure_tab(p) || !ensure_cc(W, H)) return false;
    if (!c.sh_l) CK(cudaMalloc(reinterpret_cast<void**>(&c.sh_l), sizeof(int) * static_cast<size_t>(kShMaxPx)));
    In iv;
    if (!image_in(img, iv)) return false;
    cv::Mat res, dom_local;
    Out oa, od;
    if (!out_begin(oa, &res, c.out_a, H, W, CV_8UC1)) return false;
    if (b && !out_begin(od, &dom_local, c.dom, H, W, CV_32FC1)) return false;
    PixFlags f;
    f.c2seg = p.c2seg ? 1 : 0;
    f.c2bloom = p.c2bloom ? 1 : 0;
    f.want_seed = 1;
    f.want_perm = 1;
    f.want_dom = b ? 1 : 0;
    const int Ww = words_of(W);
    int* const cnt = c.cc_cnt;
    CK(cudaEventRecord(c.ev0, c.stream));
    const bool cp = c.cprof;
    c.cev_n = 0;
    for (int rep_i = 0; rep_i < c.repeat; rep_i++) {
        if (rep_i == 0) cmark("mh start");
        CK(cudaMemsetAsync(c.cc_cnt, 0, sizeof(int) * CC_N, c.stream));
        CK(cudaMemsetAsync(c.cc.ob, 0, sizeof(unsigned) * static_cast<size_t>(Ww) * H, c.stream));
        k_mask_fused<<<dim3((W + kFT - 1) / kFT, (H + kFT - 1) / kFT), dim3(32, 8), 0, c.stream>>>(
            iv.dev, iv.pitch, c.pix_a.dev, c.pix_a.pitch, c.pix_b.dev, c.pix_b.pitch, od.dev, od.pitch, W, H, f, c.cc.wk, c.cc.sb);
        cmark("mh fused");
        const CcJob js = cc_job(c.cc.wk, nullptr, 0, c.cc, cnt, nullptr);
        launch_cc(js, js, 1, W, H, kCcSeed);
        k_sh_jobs<<<1, 1024, 0, c.stream>>>(c.cc, cnt, W, H, c.jobs);
        k_sh_cc<0><<<kShBlocks, 256, 0, c.stream>>>(c.cc.sb, cnt, c.jobs, W, c.sh_l, c.cc.ob);
        k_sh_cc<1><<<kShBlocks, 256, 0, c.stream>>>(c.cc.sb, cnt, c.jobs, W, c.sh_l, c.cc.ob);
        cmark("mh envelope cc");
        k_sh_cc<2><<<kShBlocks, 256, 0, c.stream>>>(c.cc.sb, cnt, c.jobs, W, c.sh_l, c.cc.ob);
        cmark("mh flood out");
        k_bits_bytes<<<grid_of(W, H, dim3(32, 8)), dim3(32, 8), 0, c.stream>>>(c.cc.wk, c.cc.ob, oa.dev, oa.pitch, W, H);
        k_meta_out<<<1, 32, 0, c.stream>>>(c.cc_cnt, c.meta_d, CC_N);
        cmark("mh out");
        if (rep_i == 0) c.cprof = false;
    }
    CK(cudaGetLastError());
    CK(cudaEventRecord(c.ev1, c.stream));
    if (!out_download(oa)) return false;
    if (b && !out_download(od)) return false;
    if (!wait()) return false;
    add_kernel_time();
    if (cp) {
        c.cprof = true;
        cprof_collect();
    }
    const int* meta = c.meta_h;
    if (b) {                                  // the dominance is good whatever the hysteresis did
        out_end(od);
        c.dom_cache = dom_local;
        c.dom_id = t_bound.id;
    }
    if (meta[CC_ROOT_OVF] || meta[CC_SH_OVF]) return false;
    out_end(oa);
    out = res;
    c.mask_hyst_done++;
    return true;
}

struct PendingHs {
    bool on = false;                  // launched, not yet waited for
    bool ready = false;               // waited for: the results below
    Out ow;
    cv::Mat out;
    CompsOut cm, cs;
    bool want_mc = false, want_sc = false, cp = false;
    cv::Mat strong, base;             // the inputs the kernels read (held: their buffers cannot be reused meanwhile)
    bool ok = false, same = false;
    cv::Mat keep;
    MaskComps mc, sc;
};

// The pending chroma_seg_launch waited for and finished as run_hyst_seg finishes a chroma_seg (the same tests, the same outputs),
// its results kept for chroma_seg_collect. Every call that reaches the GPU runs this first: they share the scratch, the counters
// and the staging the pending call's outputs are still in.
bool hs_settle() {
    Ctx& c = ctx();
    if (!c.hs || !c.hs->on) return true;
    PendingHs& q = *c.hs;
    q.on = false;
    const auto t0 = std::chrono::steady_clock::now();
    CK(cudaEventSynchronize(c.ev_done));
    c.wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    add_kernel_time();
    if (q.cp) {
        c.cprof = true;
        cprof_collect();
        c.cprof_calls++;
    }
    q.ready = true;
    q.ok = false;
    const int* meta = c.meta_h;
    if (meta[CC_ROOT_OVF]) return true;
    const int* mx = meta + 3 * CC_N;
    const bool mask_empty = meta[CC_ROOTS] == 0;
    q.same = (mask_empty ? mx[CC_X_SB] : mx[CC_X_OB]) == mx[CC_X_BASE];
    if (q.same) {
        q.ok = true;
        return true;
    }
    if (mask_empty || mx[CC_ROOT_OVF]) return true;
    q.ow.m = &q.out;
    out_end(q.ow);
    q.keep = q.out;
    if (q.want_mc) comps_end(q.cm, meta + CC_N, q.keep, q.mc);
    if (q.want_sc) comps_end(q.cs, meta + 2 * CC_N, q.strong, q.sc);
    q.ok = true;
    return true;
}

// `cfull` / `base` / `same` (chroma_seg; all three or none): the weak mask's extra plane is chroma_new at step 1 made here (no
// `extra`), and the mask made is then filtered to its components holding a pixel `base` lacks (mask_cuda.hpp chroma_seg)
bool run_hyst_seg(const cv::Mat& strong, const cv::Mat& img, const HystSegParams& hp, const cv::Mat* extra, bool want_mc,
                  bool want_sc, cv::Mat& mask, bool& mask_empty, MaskComps* mcomps, MaskComps* scomps,
                  const ChromaParams* cfull = nullptr, const cv::Mat* base = nullptr, bool* same = nullptr, bool async_chg = false) {
    if (!init_locked()) return false;
    if (!hs_settle()) return false;
    Ctx& c = ctx();
    if (img.type() != CV_8UC3 || img.rows <= 0 || img.cols <= 0) return false;
    if (strong.type() != CV_8UC1 || strong.size() != img.size()) return false;
    if (extra && (extra->type() != CV_8UC1 || extra->size() != img.size())) return false;
    if (hp.num < -65000 || hp.num > 65000) return false;   // hyst_fusable's bound, as run_weak
    if (hp.close_k > kCloseKMax) return false;
    const bool chg = cfull != nullptr;
    if (chg) {
        if (extra || !base || !same || !cfull->lut || base->type() != CV_8UC1 || base->size() != img.size()) return false;
        if (cfull->num < -65000 || cfull->num > 65000) return false;   // run_chroma's
    }
    want_mc = want_mc && mcomps != nullptr;
    want_sc = want_sc && scomps != nullptr;
    const int W = img.cols, H = img.rows;
    const bool b = bound(img);
    const bool pf = !chg && t_pf_on && b && !extra && t_pf.lut && t_pf.num >= -65000 && t_pf.num <= 65000;
    const int Wo = (W + 1) / 2, Ho = (H + 1) / 2;
    ensure_size(W, H);
    const size_t w = static_cast<size_t>(W);
    if (!plane_alloc(c.pix_a, H, w, false) || !plane_alloc(c.t1, H, w, false) || !plane_alloc(c.t2, H, w, false) ||
        !plane_alloc(c.wk, H, w, false))
        return false;
    if (!ensure_cc(W, H)) return false;
    if (pf && !ensure_lut(t_pf.lut)) return false;
    if (chg && (!ensure_lut(cfull->lut) || !plane_alloc(c.cnf, H, w, false))) return false;
    In iv, sv, ev, bv;
    if (!image_in(img, iv)) return false;
    if (!input(strong, c.strong, w, sv)) return false;
    if (extra && !input(*extra, c.extra, w, ev)) return false;
    if (chg && !input(*base, c.base, w, bv)) return false;
    // the weak mask's extra plane: the caller's, or (chroma_seg) chroma_new made on the device
    const unsigned char* const xdev = chg ? c.cnf.dev : (extra ? ev.dev : nullptr);
    const size_t xpitch = chg ? c.cnf.pitch : (extra ? ev.pitch : 0);
    cv::Mat half, out;
    Out ow, oh;
    if (!out_begin(ow, &out, c.out_a, H, W, CV_8UC1)) return false;
    if (pf && !out_begin(oh, &half, c.cn2, Ho, Wo, CV_8UC1)) return false;
    CompsOut cm, cs;
    if (want_mc && !cm.begin(W, H, 0)) want_mc = false;
    if (want_sc && !cs.begin(W, H, 1)) want_sc = false;
    const ChromaDev L = chroma_dev(t_pf, 2);
    const ChromaDev LF = chg ? chroma_dev(*cfull, 1) : ChromaDev();
    int* const cnt_w = c.cc_cnt;
    int* const cnt_m = c.cc_cnt + CC_N;
    int* const cnt_s = c.cc_cnt + 2 * CC_N;
    int* const cnt_x = c.cc_cnt + 3 * CC_N;

    const dim3 blk(32, 8);
    const dim3 grd = grid_of(W, H, blk);
    CK(cudaEventRecord(c.ev0, c.stream));
    const bool cp = c.cprof;
    c.cev_n = 0;
    for (int rep_i = 0; rep_i < c.repeat; rep_i++) {
        if (rep_i == 0) cmark("start");
        CK(cudaMemsetAsync(c.cc_cnt, 0, sizeof(int) * kCcBlocks * CC_N, c.stream));
        if (chg) k_chroma_new<<<grid_of(W, H, blk), blk, 0, c.stream>>>(iv.dev, iv.pitch, sv.dev, sv.pitch, c.cnf.dev, c.cnf.pitch, W, H, LF);
        cmark("chroma full");
        if (c.fused) {                                // the weak mask's bits and the strong mask's in one kernel (k_weak_fused)
            k_weak_fused<<<dim3((W + kFT - 1) / kFT, (H + kFT - 1) / kFT), dim3(32, 8), 0, c.stream>>>(
                iv.dev, iv.pitch, sv.dev, sv.pitch, xdev, xpitch, W, H, hp.dom_margin - 1, hp.min_r - 1, hp.num, c.cc.wk, c.cc.sb);
            cmark("weak fused");
        } else {
            k_weak3<<<grd, blk, 0, c.stream>>>(iv.dev, iv.pitch, sv.dev, sv.pitch, xdev, xpitch, c.pix_a.dev, c.pix_a.pitch, W, H,
                                               hp.dom_margin - 1, hp.min_r - 1, hp.num, c.cc.sb);
            cmark("weak3");
            launch_close(c.pix_a.dev, c.pix_a.pitch, c.wk.dev, c.wk.pitch, 0x1ffffffu, W, H, c.cc.wk);
            cmark("weak close");
        }
        if (pf) k_chroma_new<<<grid_of(Wo, Ho, blk), blk, 0, c.stream>>>(iv.dev, iv.pitch, sv.dev, sv.pitch, oh.dev, oh.pitch, Wo, Ho, L);
        cmark("chroma half");
        // the grow: the weak mask's components, those holding a strong pixel kept, the low-fill ones closed; beside it (its own
        // scratch) the strong mask's components, for the segmentation
        const CcJob jw = cc_job(c.cc.wk, c.cc.sb, 0, c.cc, cnt_w, nullptr);
        const CcJob js = cc_job(c.cc.sb, nullptr, 1, c.cc2, cnt_s, &cs);
        launch_cc(jw, js, want_sc ? 2 : 1, W, H, want_sc ? kCcWeakStrong : kCcWeak);
        k_hyst_jobs<<<1, 1024, 0, c.stream>>>(c.cc, cnt_w, W, H, hp.close_k, hp.min_area_px, hp.low_fill, c.jobs);
        k_hyst_keep<<<cc_grid(W, H), cc_block(), 0, c.stream>>>(c.cc.wk, c.cc, ow.dev, ow.pitch, c.cc.ob, W, H);
        cmark("jobs+keep");
        if (hp.close_k >= 3)
            k_lowfill_close<<<64, blk, 0, c.stream>>>(c.cc.wk, c.cc, ow.dev, ow.pitch, c.cc.ob, W, hp.close_k, c.jobs, cnt_w);
        cmark("lowfill close");
        if (chg) {
            // chroma_seg: the mask's components holding a pixel `base` lacks (X: those pixels, in the weak mask's plane, free once the
            // low-fill close has read it), kept whole into the mask's bytes and, as bits, into that plane again (the segmentation's
            // components below are then its); the pixel counts beside
            k_changed_bits<<<dim3((W + 31) / 32, (H + 7) / 8), dim3(32, 8), 0, c.stream>>>(c.cc.ob, c.cc.sb, bv.dev, bv.pitch, W, H,
                                                                                           c.cc.wk, cnt_x);
            const CcJob jx = cc_job(c.cc.ob, c.cc.wk, 0, c.cc, cnt_x, nullptr);
            launch_cc(jx, jx, 1, W, H, kCcChanged);
            k_hyst_keep<<<cc_grid(W, H), cc_block(), 0, c.stream>>>(c.cc.ob, c.cc, ow.dev, ow.pitch, c.cc.wk, W, H);
            cmark("changed keep");
        }
        // the segmentation's components: the mask's, the strong mask's
        const CcJob jm = cc_job(chg ? c.cc.wk : c.cc.ob, nullptr, 1, c.cc, cnt_m, &cm);
        if (want_mc) launch_cc(jm, jm, 1, W, H, kCcMask);
        if (want_mc || want_sc) launch_seg_out(want_mc ? jm : js, js, want_mc && want_sc ? 2 : 1, W, hp.min_area_px);
        k_meta_out<<<1, 32, 0, c.stream>>>(c.cc_cnt, c.meta_d, kCcBlocks * CC_N);
        cmark("meta");
        if (rep_i == 0) c.cprof = false;   // one call's parts: the first repeat
    }
    CK(cudaGetLastError());
    CK(cudaEventRecord(c.ev1, c.stream));
    if (want_mc) cm.copy_out(cnt_m);
    if (want_sc) cs.copy_out(cnt_s);
    if (!out_download(ow)) return false;
    if (pf && !out_download(oh)) return false;
    if (chg && async_chg) {                       // chroma_seg_launch: the wait and the rest at hs_settle
        if (!c.hs) c.hs = new PendingHs;
        PendingHs& q = *c.hs;
        q = PendingHs();
        q.on = true;
        q.ow = ow;
        q.out = out;
        q.cm = cm;
        q.cs = cs;
        q.want_mc = want_mc;
        q.want_sc = want_sc;
        q.cp = cp;
        q.strong = strong;
        q.base = *base;
        CK(cudaEventRecord(c.ev_done, c.stream));
        return true;
    }
    if (!wait()) return false;
    add_kernel_time();
    if (cp) {
        c.cprof = true;
        cprof_collect();
        c.cprof_calls++;
    }
    const int* meta = c.meta_h;
    if (meta[CC_ROOT_OVF]) return false;          // the grow's components did not fit: the CPU path (no output was touched)
    if (chg) {
        // add_chroma_'s `countNonZero(mask1) == countNonZero(mask0)`, mask1 being the grown mask or, the weak mask empty, the strong
        // mask itself (hysteresis_mask returns it)
        const int* mx = meta + 3 * CC_N;
        mask_empty = meta[CC_ROOTS] == 0;
        *same = (mask_empty ? mx[CC_X_SB] : mx[CC_X_OB]) == mx[CC_X_BASE];
        if (*same) return true;                   // nothing to segment: `mask` untouched
        if (mask_empty || mx[CC_ROOT_OVF]) return false;   // the strong mask's own filter, or the filter's list full: the separate calls
    }
    out_end(ow);
    mask = out;
    mask_empty = meta[CC_ROOTS] == 0;
    if (pf) {
        out_end(oh);
        c.half_cache = half;
        c.half_strong = strong;
        c.half_p = t_pf;
        c.half_id = t_bound.id;
    }
    if (mcomps) *mcomps = MaskComps();
    if (scomps) *scomps = MaskComps();
    if (want_mc) comps_end(cm, meta + CC_N, mask, *mcomps);
    if (want_sc) comps_end(cs, meta + 2 * CC_N, strong, *scomps);
    return true;
}

// ---- the corner refiner's edge passes (mask_cuda.hpp refine_edges; corners_refine.cpp edge_crossings) ----
//
// One warp per edge, lane k = profile k (nt <= 32). Every operation below is edge_crossings' own, in its order, each rounded on
// its own: the doubles of the sample positions (__dadd_rn / __dmul_rn; in the inner loop their float found exactly in float
// arithmetic, ke_pos), remap_point's float bilinear sum (__fmul_rn /
// __fadd_rn), the plateau medians (a stable insertion sort, as std::sort's for these short ranges: the same order), the
// crossing nearest the centre, the float sub-sample fraction (__fdiv_rn) and the double shift. The dominance is made from the
// image's bytes where it is read: float(int(R) - int(max(B, G))), red_dominance_f32's exact value.

__device__ __forceinline__ float ke_dom(const unsigned char* __restrict__ img, size_t pitch, int x, int y) {
    const unsigned char* p = img + static_cast<size_t>(y) * pitch + 3 * static_cast<size_t>(x);
    const int b = p[0], g = p[1], r = p[2];
    return static_cast<float>(r - (b > g ? b : g));
}

// corners_refine.cpp remap_point<1> on the job's crop (its top-left x0, y0 in the image, cw x ch)
__device__ __forceinline__ float ke_remap(const unsigned char* __restrict__ img, size_t pitch, const EdgeJob& J,
                                          const float* __restrict__ tab, float mx, float my) {
    const int sx = __float2int_rn(__fmul_rn(mx, 32.f)), sy = __float2int_rn(__fmul_rn(my, 32.f));
    const float* w = tab + 4 * ((sy & 31) * 32 + (sx & 31));
    const float w0 = __ldg(w), w1 = __ldg(w + 1), w2 = __ldg(w + 2), w3 = __ldg(w + 3);
    const int x = min(max(sx >> 5, -32768), 32767), y = min(max(sy >> 5, -32768), 32767);   // saturate_cast<short>
    const int W = J.cw, H = J.ch;
    if (static_cast<unsigned>(x) < static_cast<unsigned>(max(W - 1, 0)) &&
        static_cast<unsigned>(y) < static_cast<unsigned>(max(H - 1, 0))) {
        const float a = ke_dom(img, pitch, J.x0 + x, J.y0 + y), b = ke_dom(img, pitch, J.x0 + x + 1, J.y0 + y);
        const float c = ke_dom(img, pitch, J.x0 + x, J.y0 + y + 1), d = ke_dom(img, pitch, J.x0 + x + 1, J.y0 + y + 1);
        return __fadd_rn(__fadd_rn(__fadd_rn(__fmul_rn(a, w0), __fmul_rn(b, w1)), __fmul_rn(c, w2)), __fmul_rn(d, w3));
    }
    const int x0 = x >= 0 ? (x < W ? x : W - 1) : 0, x1 = (x + 1) >= 0 ? ((x + 1) < W ? (x + 1) : W - 1) : 0;
    const int y0 = y >= 0 ? (y < H ? y : H - 1) : 0, y1 = (y + 1) >= 0 ? ((y + 1) < H ? (y + 1) : H - 1) : 0;
    const float v0 = ke_dom(img, pitch, J.x0 + x0, J.y0 + y0), v1 = ke_dom(img, pitch, J.x0 + x1, J.y0 + y0);
    const float v2 = ke_dom(img, pitch, J.x0 + x0, J.y0 + y1), v3 = ke_dom(img, pitch, J.x0 + x1, J.y0 + y1);
    return __fadd_rn(__fadd_rn(__fadd_rn(__fmul_rn(v0, w0), __fmul_rn(v1, w1)), __fmul_rn(v2, w2)), __fmul_rn(v3, w3));
}

// the median of n floats as edge_crossings takes it: sorted, 0.5f * (middle-left + middle-right)
__device__ __forceinline__ float ke_med(float* t, int n) {
    for (int i = 1; i < n; i++) {
        const float v = t[i];
        int j = i;
        while (j > 0 && v < t[j - 1]) {
            t[j] = t[j - 1];
            j--;
        }
        t[j] = v;
    }
    return __fmul_rn(0.5f, __fadd_rn(t[(n - 1) / 2], t[n / 2]));
}

// a double as a pair of floats, h + l (l = the float of the exact remainder)
__device__ __forceinline__ void ke_split(double a, float& h, float& l) {
    h = __double2float_rn(a);
    l = __double2float_rn(__dsub_rn(a, static_cast<double>(h)));
}

// One sample coordinate, in the crop: float(fl64(c + p) - o), edge_crossings' `static_cast<float>(px - origin.x)` with
// px = c + offs[j] * n_out (p is that product, the CPU's double). The subtraction is exact (o is an integer, 0 <= o <= px: the
// sample is inside the crop), so the value is the float nearest the exact c - o + p + (fl64's rounding of c + p, under
// 2^-53 |c + p|). That is found in FLOAT arithmetic -- c - o (exact, `a`) and p as float pairs, summed with TwoSum to within
// ~2^-46 of the exact sum, then rounded once (__fadd_rn) -- which gives the same float unless the sum lies within `tol` of a
// midpoint between two floats (about one sample in 10^5); there, and for values too small for the test, the double path
// itself. Native FP64 is 1/64 of FP32 on these GPUs (the Orin's included), and this is the kernel's inner loop.
__device__ __forceinline__ float ke_pos(float ah, float al, float ph, float pl, double c, double p, double o) {
    const float s = __fadd_rn(ah, ph);
    const float bb = __fsub_rn(s, ah);
    const float err = __fadd_rn(__fsub_rn(ah, __fsub_rn(s, bb)), __fsub_rn(ph, bb));
    const float t = __fadd_rn(err, __fadd_rn(al, pl));
    const float f = __fadd_rn(s, t);
    const float r = __fadd_rn(__fsub_rn(s, f), t);                     // (s + t) - f: s - f is exact (f is s or a neighbour)
    const float inf = __int_as_float(0x7f800000);
    const float up = __fmul_rn(__fsub_rn(nextafterf(f, inf), f), 0.5f);
    const float dn = __fmul_rn(__fsub_rn(f, nextafterf(f, -inf)), 0.5f);
    const float tol = 9.3132257e-10f;                                  // 2^-30: the sum's error is under 2^-33 below 4096 px
    if (f >= 0.0009765625f && fabsf(__fsub_rn(r, up)) > tol && fabsf(__fadd_rn(r, dn)) > tol) return f;
    return __double2float_rn(__dsub_rn(__dadd_rn(c, p), o));
}

// A block per edge: thread t samples profile t % 32 at offsets j = t / 32, t / 32 + 8, ... (its profile's validity test made
// by each of the eight warps alike), then warp 0, lane k = profile k, takes the plateaus, the crossing and the shift from the
// shared profiles -- the samples are the work, and eight threads per profile keep the chain short.
constexpr int kRefineThreads = 256;
constexpr int kRefineGroups = kRefineThreads / 32;
__global__ void __launch_bounds__(kRefineThreads) k_refine_edges(const unsigned char* __restrict__ img, size_t ipitch,
                                                                  const unsigned char* __restrict__ jobs, size_t jpitch,
                                                                  unsigned char* __restrict__ res, size_t rpitch, int n,
                                                                  const float* __restrict__ tab) {
    // the products offs[j] * n_out (the CPU's doubles), and as float pairs; the profiles; each profile's state between passes
    __shared__ double s_pd[2][kEdgeMaxOffs];
    __shared__ float s_ph[2][kEdgeMaxOffs], s_pl[2][kEdgeMaxOffs];
    __shared__ float s_prof[kEdgeMaxProf][kEdgeMaxOffs + 1];
    __shared__ double s_sh[kEdgeMaxProf];
    __shared__ int s_valid[kEdgeMaxProf];
    __shared__ int s_nfound;
    const int e = blockIdx.x;
    if (e >= n) return;
    const int t = threadIdx.x, k = t & 31, grp = t >> 5;
    const EdgeJob& J = *reinterpret_cast<const EdgeJob*>(jobs + static_cast<size_t>(e) * jpitch);
    const int nt = J.nt, no = J.no, n_in = J.n_in, min_pts = J.min_pts;
    const double nx = J.nx, ny = J.ny, ox = J.ox, oy = J.oy;
    for (int j = t; j < no; j += kRefineThreads) {
        const double px = __dmul_rn(J.offs[j], nx), py = __dmul_rn(J.offs[j], ny);
        s_pd[0][j] = px;
        s_pd[1][j] = py;
        ke_split(px, s_ph[0][j], s_pl[0][j]);
        ke_split(py, s_ph[1][j], s_pl[1][j]);
    }
    if (t < kEdgeMaxProf) {
        s_sh[t] = 0.0;
        s_valid[t] = t < nt ? 1 : 0;
    }
    __syncthreads();
    const bool act = k < nt;
    const double bx = act ? J.base[2 * k] : 0.0, by = act ? J.base[2 * k + 1] : 0.0;
    const double inf = __longlong_as_double(0x7ff0000000000000LL);
    const double nan = __longlong_as_double(0x7ff8000000000000LL);
    // `safe = np.where(valid, pts, corner)`: an invalid profile is sampled at the corner
    const float atc = ke_remap(img, ipitch, J, tab, __double2float_rn(__dsub_rn(J.cx, ox)), __double2float_rn(__dsub_rn(J.cy, oy)));
    int ok = 1;
    for (int pass = 0; pass < 2; pass++) {
        double sh = s_sh[k];
        bool valid = s_valid[k] != 0;
        double cx = 0.0, cy = 0.0;
        if (valid && !isfinite(sh)) valid = false;
        if (valid) {
            cx = __dadd_rn(bx, __dmul_rn(sh, nx));
            cy = __dadd_rn(by, __dmul_rn(sh, ny));
            const double x0 = __dadd_rn(cx, s_pd[0][0]), x1 = __dadd_rn(cx, s_pd[0][no - 1]);
            const double y0 = __dadd_rn(cy, s_pd[1][0]), y1 = __dadd_rn(cy, s_pd[1][no - 1]);
            valid = isfinite(x0) && isfinite(x1) && isfinite(y0) && isfinite(y1) && fmin(x0, x1) >= J.lox &&
                    fmin(y0, y1) >= J.loy && fmax(x0, x1) <= J.hix && fmax(y0, y1) <= J.hiy;
        }
        // every warp holds all 32 profiles, so every warp counts the same and the block leaves together
        if (__popc(__ballot_sync(0xffffffffu, valid)) < min_pts) {     // py :1119
            ok = 0;
            break;
        }
        if (act) {
            if (!valid) {
                for (int j = grp; j < no; j += kRefineGroups) s_prof[k][j] = atc;
            } else {
                // the profile lies inside the crop (the test above: its two ends, and every point between them), so
                // cx - ox and cy - oy are exact and ke_pos applies
                float ahx, alx, ahy, aly;
                ke_split(__dsub_rn(cx, ox), ahx, alx);
                ke_split(__dsub_rn(cy, oy), ahy, aly);
                for (int j = grp; j < no; j += kRefineGroups) {
                    const float mx = ke_pos(ahx, alx, s_ph[0][j], s_pl[0][j], cx, s_pd[0][j], ox);
                    const float my = ke_pos(ahy, aly, s_ph[1][j], s_pl[1][j], cy, s_pd[1][j], oy);
                    s_prof[k][j] = ke_remap(img, ipitch, J, tab, mx, my);
                }
            }
        }
        __syncthreads();
        if (grp == 0) {
            bool found = false;
            int jb = 0;
            float s0 = 0.f, s1 = 0.f;
            if (act) {
                float* pr = s_prof[k];
                float tmp[kEdgeMaxIn];
                for (int q = 0; q < n_in; q++) tmp[q] = pr[q];
                const float red = ke_med(tmp, n_in);                                  // the red side
                for (int q = 0; q < n_in; q++) tmp[q] = pr[no - n_in + q];
                const float other = ke_med(tmp, n_in);                                // the other side
                const float half = __fmul_rn(0.5f, __fadd_rn(red, other));
                const float contrast = __fsub_rn(red, other);
                double cb = inf;                                                      // py :1132-1134
                float sp0 = __fsub_rn(pr[0], half);
                for (int j = 0; j < no - 1; j++) {
                    const float sp1 = __fsub_rn(pr[j + 1], half);
                    const bool cross = (sp0 > 0.0f) && (sp1 <= 0.0f);
                    const double c = cross ? fabs(J.offs[j]) : inf;
                    if (c < cb) {
                        cb = c;
                        jb = j;
                        s0 = sp0;
                        s1 = sp1;
                    }
                    sp0 = sp1;
                }
                if (!(cb < inf)) {          // no crossing: jb 0 (np.argmin of all-inf), its two values
                    s0 = __fsub_rn(pr[0], half);
                    s1 = __fsub_rn(pr[no > 1 ? 1 : 0], half);
                }
                found = valid && isfinite(cb) && (static_cast<double>(contrast) >= J.min_contrast);
            }
            const int nf = __popc(__ballot_sync(0xffffffffu, found));
            if (act) {
                const float df = __fsub_rn(s0, s1);
                const float den = (df != 0.0f) ? df : 1.0f;                           // py :1140
                const float f = found ? __fdiv_rn(s0, den) : 0.0f;
                const float fs = __fmul_rn(f, J.fstep);
                s_sh[k] = found ? __dadd_rn(__dadd_rn(sh, J.offs[jb]), static_cast<double>(fs)) : nan;
                s_valid[k] = found ? 1 : 0;
            }
            if (k == 0) s_nfound = nf;
        }
        __syncthreads();
        if (s_nfound < min_pts) {                                                     // py :1136
            ok = 0;
            break;
        }
    }
    if (grp == 0) {
        const bool v = act && s_valid[k] != 0;
        const unsigned vm = __ballot_sync(0xffffffffu, v);
        EdgeRes& R = *reinterpret_cast<EdgeRes*>(res + static_cast<size_t>(e) * rpitch);
        if (act) R.shift[k] = s_sh[k];
        if (k == 0) {
            R.ok = ok;
            R.valid = ok ? vm : 0u;
        }
    }
}

bool run_refine(const cv::Mat& img, const float* bilin, const EdgeJob* const* jobs, const int* counts, EdgeRes* const* res,
                int nsets) {
    if (!init_locked()) return false;
    if (!hs_settle()) return false;
    Ctx& c = ctx();
    if (img.type() != CV_8UC3 || img.rows <= 0 || img.cols <= 0 || !bilin || nsets <= 0) return false;
    long n_l = 0;
    for (int i = 0; i < nsets; i++) {
        if (counts[i] < 0 || (counts[i] > 0 && (!jobs[i] || !res[i]))) return false;
        n_l += counts[i];
    }
    if (n_l > (1 << 20)) return false;
    const int n = static_cast<int>(n_l);
    if (n == 0) return true;
    ensure_size(img.cols, img.rows);
    In iv;
    if (!image_in(img, iv)) return false;
    // corners_refine.cpp's bilinear table, once (it is a static: its address names it)
    if (!c.bilin_ok || c.bilin_src != bilin) {
        if (!plane_alloc(c.bilin, 1, sizeof(float) * 4096, true)) return false;
        std::memcpy(c.bilin.host, bilin, sizeof(float) * 4096);
        if (!plane_upload(c.bilin)) return false;
        c.bilin_ok = true;
        c.bilin_src = bilin;
    }
    int cap = 256;
    while (cap < n) cap *= 2;
    if (c.ej.rows < cap && !plane_alloc(c.ej, cap, sizeof(EdgeJob), true)) return false;
    if (c.er.rows < cap && !plane_alloc(c.er, cap, sizeof(EdgeRes), true)) return false;
    size_t off = 0;
    for (int i = 0; i < nsets; i++)
        for (int k = 0; k < counts[i]; k++, off++) std::memcpy(c.ej.host + off * c.ej.hpitch, &jobs[i][k], sizeof(EdgeJob));
    if (!c.ej.mapped)
        CK(cudaMemcpyAsync(c.ej.dev, c.ej.host, c.ej.pitch * static_cast<size_t>(n), cudaMemcpyHostToDevice, c.stream));
    CK(cudaEventRecord(c.ev0, c.stream));
    for (int rep_i = 0; rep_i < c.repeat; rep_i++)
        k_refine_edges<<<n, kRefineThreads, 0, c.stream>>>(iv.dev, iv.pitch, c.ej.dev, c.ej.pitch, c.er.dev, c.er.pitch, n,
                                                           reinterpret_cast<const float*>(c.bilin.dev));
    CK(cudaGetLastError());
    CK(cudaEventRecord(c.ev1, c.stream));
    if (!c.er.mapped)
        CK(cudaMemcpyAsync(c.er.host, c.er.dev, c.er.pitch * static_cast<size_t>(n), cudaMemcpyDeviceToHost, c.stream));
    if (!wait()) return false;
    add_kernel_time();
    off = 0;
    for (int i = 0; i < nsets; i++)
        for (int k = 0; k < counts[i]; k++, off++) std::memcpy(&res[i][k], c.er.host + off * c.er.hpitch, sizeof(EdgeRes));
    return true;
}

}  // namespace

// ---------------------------------------------------------------------------
// the public entry points (mask_cuda.hpp)
// ---------------------------------------------------------------------------

bool built() { return true; }

bool available() {
    std::lock_guard<std::mutex> lk(mtx());
    return init_locked();
}

const char* status() {
    std::lock_guard<std::mutex> lk(mtx());
    if (init_locked()) {
        Ctx& c = ctx();
        static thread_local std::string s;
        s = c.st + (c.mapped_io ? ", zero-copy (mapped host memory)" : ", copies to device memory");
        return s.c_str();
    }
    return ctx().st.c_str();
}

bool dense_stage(const cv::Mat& img_bgr, const MaskParams& p, cv::Mat* seed_closed,
                 cv::Mat* perm_closed, cv::Mat* dom_f32) {
    std::lock_guard<std::mutex> lk(mtx());
    return run_mask(img_bgr, p, seed_closed, perm_closed, dom_f32);
}

bool red_gate_mask_stage(const cv::Mat& img_bgr, const MaskParams& p, cv::Mat& seed_closed,
                         cv::Mat& perm_closed) {
    std::lock_guard<std::mutex> lk(mtx());
    return run_mask(img_bgr, p, &seed_closed, &perm_closed, nullptr);
}

bool red_gate_mask_hyst(const cv::Mat& img_bgr, const MaskParams& p, cv::Mat& mask) {
    std::lock_guard<std::mutex> lk(mtx());
    return run_mask_hyst(img_bgr, p, mask);
}

bool hyst_weakc(const cv::Mat& strong, const cv::Mat& img_bgr, int dom_margin, int min_r, int num,
                cv::Mat& weakc) {
    std::lock_guard<std::mutex> lk(mtx());
    return run_weak(strong, img_bgr, dom_margin, min_r, num, nullptr, weakc);
}

bool hyst_weakc_or(const cv::Mat& strong, const cv::Mat& img_bgr, int dom_margin, int min_r, int num,
                   const cv::Mat& extra, cv::Mat& weakc) {
    std::lock_guard<std::mutex> lk(mtx());
    return run_weak(strong, img_bgr, dom_margin, min_r, num, &extra, weakc);
}

bool hyst_seg(const cv::Mat& strong, const cv::Mat& img_bgr, const HystSegParams& p, const cv::Mat* extra, bool want_mask_comps,
              bool want_strong_comps, cv::Mat& mask, bool& mask_empty, MaskComps* mask_comps, MaskComps* strong_comps) {
    std::lock_guard<std::mutex> lk(mtx());
    return run_hyst_seg(strong, img_bgr, p, extra, want_mask_comps, want_strong_comps, mask, mask_empty, mask_comps, strong_comps);
}

bool chroma_seg(const cv::Mat& strong, const cv::Mat& img_bgr, const HystSegParams& p, const ChromaParams& cp, const cv::Mat& base,
                bool want_strong_comps, cv::Mat& keep, bool& same, MaskComps* keep_comps, MaskComps* strong_comps) {
    std::lock_guard<std::mutex> lk(mtx());
    same = false;
    bool empty = false;
    return run_hyst_seg(strong, img_bgr, p, nullptr, keep_comps != nullptr, want_strong_comps, keep, empty, keep_comps, strong_comps, &cp, &base,
                        &same);
}

bool chroma_seg_launch(const cv::Mat& strong, const cv::Mat& img_bgr, const HystSegParams& p, const ChromaParams& cp,
                       const cv::Mat& base, bool want_strong_comps, bool want_keep_comps) {
    std::lock_guard<std::mutex> lk(mtx());
    cv::Mat keep;
    bool empty = false, same = false;
    MaskComps kc, sc;
    return run_hyst_seg(strong, img_bgr, p, nullptr, want_keep_comps, want_strong_comps, keep, empty, &kc, &sc, &cp, &base, &same,
                        true);
}

bool chroma_seg_collect(cv::Mat& keep, bool& same, MaskComps* keep_comps, MaskComps* strong_comps) {
    std::lock_guard<std::mutex> lk(mtx());
    same = false;
    if (!init_locked() || !hs_settle()) return false;
    Ctx& c = ctx();
    if (!c.hs || !c.hs->ready) return false;
    PendingHs& q = *c.hs;
    const bool ok = q.ok;
    if (ok) {
        same = q.same;
        if (!same) {
            keep = q.keep;
            if (keep_comps) *keep_comps = q.mc;
            if (strong_comps) *strong_comps = q.sc;
        }
    }
    q = PendingHs();
    return ok;
}

bool refine_edges(const cv::Mat& img_bgr, const float* bilin, const EdgeJob* const* jobs, const int* counts, EdgeRes* const* res,
                  int nsets) {
    std::lock_guard<std::mutex> lk(mtx());
    return run_refine(img_bgr, bilin, jobs, counts, res, nsets);
}

bool red_dominance_f32(const cv::Mat& img_bgr, cv::Mat& out) {
    std::lock_guard<std::mutex> lk(mtx());
    if (!init_locked()) return false;
    Ctx& c = ctx();
    if (bound(img_bgr) && c.dom_id == t_bound.id && !c.dom_cache.empty()) {   // made with the bound frame's strong mask
        out = c.dom_cache;
        return true;
    }
    MaskParams p;
    return run_mask(img_bgr, p, nullptr, nullptr, &out);
}

bool chroma_new(const cv::Mat& img_bgr, const cv::Mat& strong, const ChromaParams& p, int step, cv::Mat& out) {
    std::lock_guard<std::mutex> lk(mtx());
    return run_chroma(img_bgr, strong, p, step, out);
}

void prefetch_chroma_half(const ChromaParams* p) {
    t_pf_on = p != nullptr;
    if (p) t_pf = *p;
}

FrameKey bind_frame(const cv::Mat& img_bgr) {
    const FrameKey prev = t_bound;
    if (same_image(prev, img_bgr)) return prev;      // the same frame bound again (nested): one identity
    FrameKey k;
    k.data = img_bgr.data;
    k.rows = img_bgr.rows;
    k.cols = img_bgr.cols;
    k.step = img_bgr.empty() ? 0 : img_bgr.step[0];
    k.id = img_bgr.empty() ? 0 : g_next_id.fetch_add(1);
    t_bound = k;
    return prev;
}

void restore_frame(const FrameKey& prev) { t_bound = prev; }

unsigned long long bound_id(const cv::Mat& img) { return same_image(t_bound, img) ? t_bound.id : 0; }

void set_zero_copy(int mode) {
    std::lock_guard<std::mutex> lk(mtx());
    Ctx& c = ctx();
    if (c.ok) hs_settle();
    c.io_mode = mode < 0 ? -1 : (mode > 0 ? 1 : 0);
    if (c.ok) apply_io();
}

bool zero_copy() {
    std::lock_guard<std::mutex> lk(mtx());
    return init_locked() && ctx().mapped_io;
}

void set_comps_profile(bool on) {
    std::lock_guard<std::mutex> lk(mtx());
    Ctx& c = ctx();
    if (on && !c.cev[0] && init_locked())
        for (int i = 0; i < kCompsMarks; i++) cudaEventCreate(&c.cev[i]);
    c.cprof = on && c.cev[0] != nullptr;
}

int comps_profile(double* ms, const char** labels, int max, unsigned long long* calls) {
    std::lock_guard<std::mutex> lk(mtx());
    const Ctx& c = ctx();
    int n = 0;
    for (int i = 0; i < kCompsMarks && n < max; i++, n++) {
        if (!c.cprof_label[i]) break;
        ms[n] = c.cprof_ms[i];
        labels[n] = c.cprof_label[i];
    }
    if (calls) *calls = c.cprof_calls;
    return n;
}

void set_kernel_repeat(int n) {
    std::lock_guard<std::mutex> lk(mtx());
    ctx().repeat = std::max(1, n);
}

void set_fused_kernels(bool on) {
    std::lock_guard<std::mutex> lk(mtx());
    ctx().fused = on;
}

void kernel_time(double* ms, unsigned long long* calls, double* wait_ms) {
    std::lock_guard<std::mutex> lk(mtx());
    if (ms) *ms = ctx().kernel_ms;
    if (calls) *calls = ctx().calls;
    if (wait_ms) *wait_ms = ctx().wait_ms;
}

unsigned long long mask_hyst_done() {
    std::lock_guard<std::mutex> lk(mtx());
    return ctx().mask_hyst_done;
}

unsigned long long image_uploads() {
    std::lock_guard<std::mutex> lk(mtx());
    return ctx().uploads;
}

}  // namespace gpu
}  // namespace gv2
