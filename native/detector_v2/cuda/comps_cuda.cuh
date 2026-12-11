// comps_cuda.cuh -- the device half of V3's segmentation components on the GPU (mask_cuda.hpp hyst_seg; v3_gpu_comps, 2026-11-17).
// Included by mask_cuda.cu only (inside its anonymous namespace): kernels and their parameter blocks, no host state.
//
// What runs here, all of it integer and order-free, so the bytes do not depend on the GPU's scheduling:
//   * 8-connected components of a binary plane held as BIT PLANES (32 pixels a word, made by ballots in the kernels that make the
//     masks), by union-find (Playne & Hawick 2018's lock-free atomicMin merge) over run SEGMENTS (a run's piece inside one word,
//     named by its first pixel): k_cc_init links each segment to its run's start, k_cc_merge unites with the row above by bit
//     masks, k_cc_flatten compresses and gathers the stats. A component's root is its SMALLEST raster index: its first pixel in
//     raster order, the pixel cv::findContours starts its outer border at (and the order cv::findContours lists the components
//     in: see segment_v2.cpp contours_from_comps).
//   * per component, in the same pass: area, bbox (warp-aggregated atomics: one per run segment), and either the strong pixels it
//     holds (the hysteresis keep test) or 4 x its Euler number (Gray's bit-quads for 8-connectivity, E8 = (Q1 - Q3 - 2 QD) / 4: a
//     2x2 window's set pixels are all 8-adjacent, so each window belongs to one component), hence its hole count 1 - E8 -- the number
//     of hole contours cv::findContours(RETR_CCOMP) gives it.
//   * segment_v2.cpp hysteresis_mask's v3_fast() keep / drop / low-fill close, on those components (the same set questions).
//   * for every component big enough that the per-component loop could keep it, its bbox crop (0/1, rows of crop_step_d(w) bytes)
//     for the CPU's contour trace; the components too small to be kept need no trace (segment_v2.cpp contours_from_comps).
// Architecture: __match_any_sync / __ballot_sync (sm_70+); nothing newer, so the Orin's sm_87 and the laptop's sm_89 run the same
// code. Shared memory: k_lowfill_close's 21.5 KB static tile buffers (the default 48 KB limit); no dynamic shared memory.
#pragma once

#include <cuda_runtime.h>

#include <climits>

// ---- the counters of one components pass (device ints; copied to the host's meta block at the end of the launch) ----
enum CcCount : int {
    CC_ROOTS = 0,      // components (roots registered)
    CC_ROOT_OVF,       // 1: more components than the root list holds (the pass is not usable)
    CC_CROP_BYTES,     // bytes of crops written
    CC_CROP_OVF,       // 1: the crops did not fit (the components are not usable for tracing)
    CC_JOBS,           // the hysteresis pass: low-fill components to close
    CC_TILES,          // ... and their 32x32 output tiles
    CC_BIG,            // components with a crop
    CC_N = 8
};
constexpr int kRecInts = 8;        // a component record: root, area, x, y, w, h, holes (or strong pixels), crop offset (-1: none)
constexpr int kJobInts = 8;        // a low-fill job: root, x0, y0, x1, y1, tiles_x, first tile, -
constexpr int kCloseT = 32;        // k_lowfill_close's output tile side
constexpr int kCloseKMax = 33;     // the largest lowfill_close_px the GPU closes (larger: the CPU path)

struct CcBufs {                    // one pass's device scratch, W * H ints each (reused by every pass of a launch, in turn)
    unsigned* wk = nullptr;        // the bit planes (words_of(W) x H words): the weak mask, the strong mask, the mask made
    unsigned* sb = nullptr;
    unsigned* ob = nullptr;
    int* L = nullptr;              // union-find parents; the root after k_cc_flatten (set pixels only: background is never read)
    int* area = nullptr;
    int* minx = nullptr;
    int* maxx = nullptr;
    int* maxy = nullptr;
    int* aux = nullptr;            // strong pixels held, or 4 x the Euler number
    int* roots = nullptr;          // the root list (cap)
    int cap = 0;
};

__device__ __forceinline__ int cc_find(const int* L, int x) {
    int y = L[x];
    while (y != x) {
        x = y;
        y = L[x];
    }
    return x;
}

// Playne & Hawick's merge: link the larger root under the smaller; a lost race (the root was linked meanwhile) retries from where
// it now points. Roots only ever decrease, so the final root of a component is its smallest index.
__device__ __forceinline__ void cc_unite(int* L, int a, int b) {
    for (;;) {
        a = cc_find(L, a);
        b = cc_find(L, b);
        if (a == b) return;
        if (a > b) {
            const int t = a;
            a = b;
            b = t;
        }
        const int old = atomicMin(&L[b], a);
        if (old == b) return;
        b = old;
    }
}

// ---- the per-pixel passes, on BIT PLANES: a binary plane as 32-pixel words (bit i of word wx of row y: pixel 32 wx + i), Ww =
// ceil(W / 32) words a row, the bits past W zero. One thread per word, a warp = 32 words = 1024 pixels of one row (blockDim
// (32, 4)). The planes are made by the kernels that make the masks (a ballot over a warp's 32 pixels), so a components pass
// reads 1/8 of the mask's bytes.
//
// The union-find works on SEGMENTS: the pieces of a run inside one word. A segment is named by its first pixel (its "rep"; a
// pixel's rep is the last segment start at or before it in its word, from the word's bits alone), and only reps carry a label, so
// the labels touched are a few per run, not one per pixel. A run's first pixel is a rep, so a component's root -- its smallest
// rep -- is still its first pixel in raster order.
inline int words_of(int W) { return (W + 31) / 32; }
// a crop's row step: its width rounded up to 16 bytes (CompRec::crop)
__host__ __device__ __forceinline__ int crop_step_d(int w) { return (w + 15) & ~15; }
inline dim3 cc_block() { return dim3(32, 4); }
inline dim3 cc_grid(int W, int H) { return dim3((words_of(W) + 31) / 32, (H + 3) / 4); }

// word wx of row y; outside the plane: none
__device__ __forceinline__ unsigned wbits(const unsigned* P, int Ww, int H, int wx, int y) {
    return (y < 0 || y >= H || wx < 0 || wx >= Ww) ? 0u : P[y * Ww + wx];
}
// the segment starts of a word: set bits whose lower neighbour in the word is not (bit 0 always starts one)
__device__ __forceinline__ unsigned seg_starts(unsigned w) { return w & ~(w << 1); }
// the rep bit of set bit i of word w
__device__ __forceinline__ int rep_bit(unsigned w, int i) { return 31 - __clz(seg_starts(w) & ((2u << i) - 1u)); }
// the rep (pixel index) of set pixel x of row y, its word w
__device__ __forceinline__ int rep_of(unsigned w, int W, int x, int y) { return y * W + (x & ~31) + rep_bit(w, x & 31); }

// The reps' labels: a segment that starts a run (its left neighbour clear) is its own; one that continues a run from the word to
// its left links to that run's start inside the warp's 1024-pixel span, or, when the run comes in from the span to the left, to
// the rep of the pixel there (one link per span, flattened later). The stats are seeded at the run starts (every root is one).
__device__ __forceinline__ void d_cc_init(const unsigned* __restrict__ P, const CcBufs& B, int W, int H) {
    const int lane = threadIdx.x, Ww = (W + 31) / 32;
    const int wx = blockIdx.x * 32 + lane, base = wx * 32, seg0 = blockIdx.x * 1024;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (y >= H) return;                                     // the whole warp: one row
    const unsigned b = wbits(P, Ww, H, wx, y);
    const unsigned lw = wbits(P, Ww, H, wx - 1, y);
    const unsigned st = b & ~((b << 1) | (lw >> 31));       // run starts: the pixel to the left clear
    const int lastst = st ? 31 - __clz(st) : 0;
    const unsigned has = __ballot_sync(0xffffffffu, st != 0u);
    const unsigned lm = has & ((1u << lane) - 1u);
    const int posl = __shfl_sync(0xffffffffu, base + lastst, lm ? 31 - __clz(lm) : 0);
    const unsigned span_lw = __shfl_sync(0xffffffffu, lw, 0);   // the word left of the warp's span
    if (!b) return;
    const int row = y * W;
    for (unsigned s = st; s; s &= s - 1u) {
        const int p = row + base + __ffs(s) - 1;
        B.L[p] = p;
        B.area[p] = 0;
        B.minx[p] = INT_MAX;
        B.maxx[p] = -1;
        B.maxy[p] = -1;
        B.aux[p] = 0;
    }
    if ((b & 1u) && !(st & 1u))                             // bit 0 continues a run from the left word
        B.L[row + base] = lm ? row + posl : rep_of(span_lw, W, seg0 - 1, y);
}

// The rows join: a pixel unites (its rep) with the row above (that pixel's rep). Runs are already joined, so one link per overlap
// of a run pair is enough -- the leftmost: N is skipped when W and NW are set (W's link is the same pair), NW when W is set, NE
// when E is set. All by bits.
__device__ __forceinline__ void d_cc_merge(const unsigned* __restrict__ P, const CcBufs& B, int W, int H) {
    const int Ww = (W + 31) / 32;
    const int wx = blockIdx.x * 32 + threadIdx.x, base = wx * 32;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (y < 1 || y >= H || wx >= Ww) return;
    const unsigned b = wbits(P, Ww, H, wx, y);
    if (!b) return;
    const unsigned u = wbits(P, Ww, H, wx, y - 1), uw = wbits(P, Ww, H, wx - 1, y - 1), ue = wbits(P, Ww, H, wx + 1, y - 1);
    const unsigned ul = (u << 1) | (uw >> 31), ur = (u >> 1) | (ue << 31);
    if (!(u | ul | ur)) return;
    const unsigned bl = (b << 1) | (wbits(P, Ww, H, wx - 1, y) >> 31), br = (b >> 1) | (wbits(P, Ww, H, wx + 1, y) << 31);
    const unsigned mn = b & u & ~(bl & ul), mnw = b & ~u & ul & ~bl, mne = b & ~u & ur & ~br;
    for (unsigned t = mn | mnw | mne; t; t &= t - 1u) {
        const int i = __ffs(t) - 1;
        const unsigned bit = 1u << i;
        const int p = rep_of(b, W, base + i, y);
        if (mn & bit) cc_unite(B.L, p, rep_of(u, W, base + i, y - 1));
        if (mnw & bit) cc_unite(B.L, p, i ? rep_of(u, W, base + i - 1, y - 1) : rep_of(uw, W, base - 1, y - 1));
        if (mne & bit) cc_unite(B.L, p, i < 31 ? rep_of(u, W, base + i + 1, y - 1) : rep_of(ue, W, base + 32, y - 1));
    }
}

// Every rep to its root (path compression), the stats at the root, the roots listed. A thread's first segment's stats are summed
// over the lanes sharing its root (one atomic per run per warp); its other segments add their own. `S` (nullable): count the
// pixels also set in S (aux). `euler`: aux += 4 x E8 by Gray's bit-quads -- the 2x2 windows whose bottom-right pixel is in this
// word, the window past the last column, and on the last row the windows below it -- summed per run of windows of one root.
__device__ __forceinline__ void d_cc_flatten(const unsigned* __restrict__ P, const unsigned* __restrict__ S, int euler, const CcBufs& B,
                                             int* cnt, int W,
                             int H) {
    const int lane = threadIdx.x, Ww = (W + 31) / 32;
    const int wx = blockIdx.x * 32 + lane, base = wx * 32;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (y >= H) return;                                     // the whole warp
    const unsigned b = wbits(P, Ww, H, wx, y);
    const unsigned sb = S ? wbits(S, Ww, H, wx, y) & b : 0u;
    const int row = y * W;
    int r0 = -1 - lane, c0 = 0, n0 = 0, mx0 = 0;            // the first segment: root, pixels, strong pixels, last x
    bool first = true;
    for (unsigned t = b; t;) {
        const int i = __ffs(t) - 1;
        const unsigned rest = ~(t >> i);                    // the segment [i, j)
        const int j = rest ? i + __ffs(rest) - 1 : 32;
        const unsigned run = (j - i == 32) ? 0xffffffffu : (((1u << (j - i)) - 1u) << i);
        t &= ~run;
        const int sp = row + base + i;
        const int r = cc_find(B.L, sp);
        B.L[sp] = r;
        const int ns = __popc(sb & run);
        if (r == sp) {                                      // the root is this segment's first pixel
            const int q = atomicAdd(&cnt[CC_ROOTS], 1);
            if (q < B.cap) B.roots[q] = r;
            else cnt[CC_ROOT_OVF] = 1;
        }
        if (first) {
            r0 = r;
            c0 = j - i;
            n0 = ns;
            mx0 = base + j - 1;
            first = false;
        } else {
            atomicAdd(&B.area[r], j - i);
            atomicMin(&B.minx[r], base + i);
            atomicMax(&B.maxx[r], base + j - 1);
            atomicMax(&B.maxy[r], y);
            if (ns) atomicAdd(&B.aux[r], ns);
        }
    }
    const unsigned grp = __match_any_sync(0xffffffffu, r0);
    const unsigned csum = __reduce_add_sync(grp, static_cast<unsigned>(c0));
    const unsigned nsum = __reduce_add_sync(grp, static_cast<unsigned>(n0));
    const int hi = 31 - __clz(grp), lo = __ffs(grp) - 1;
    const int mxg = __shfl_sync(0xffffffffu, mx0, hi);
    const int mng = __shfl_sync(0xffffffffu, base + (b ? __ffs(b) - 1 : 0), lo);
    if (r0 >= 0 && lane == lo) {
        atomicAdd(&B.area[r0], static_cast<int>(csum));
        atomicMin(&B.minx[r0], mng);
        atomicMax(&B.maxx[r0], mxg);
        atomicMax(&B.maxy[r0], y);
        if (nsum) atomicAdd(&B.aux[r0], static_cast<int>(nsum));
    }
    if (!euler || wx >= Ww) return;
    // Window x (bottom-right pixel x) at bit x - base: top-left = row yt at x - 1, top-right = row yt at x, bottom = row yb likewise.
    // A pixel of this word on row y has its root at its rep (written just above); any other pixel is found from its rep.
    const unsigned u = wbits(P, Ww, H, wx, y - 1);
    const unsigned uw = wbits(P, Ww, H, wx - 1, y - 1), bw = wbits(P, Ww, H, wx - 1, y);
    const bool edge = wx == Ww - 1 && (W & 31) == 0;        // the window past the last column is bit 32: its own step
    const int npass = y == H - 1 ? 2 : 1;
    for (int pass = 0; pass < npass; pass++) {
        // pass 0: windows on rows (y - 1, y); pass 1 (last row): rows (y, H), the bottom one empty
        const unsigned tw = pass ? b : u, tww = pass ? bw : uw;   // the top row's word, and the word left of it
        const int yt = pass ? y : y - 1;
        const unsigned tr = tw, tl = (tw << 1) | (tww >> 31);
        const unsigned brr = pass ? 0u : b, bll = pass ? 0u : ((b << 1) | (bw >> 31));
        const unsigned odd = tl ^ tr ^ bll ^ brr, full = (tl & tr) | (bll & brr);
        const unsigned q1 = odd & ~full, q3 = odd & full;
        const unsigned qd = (tl & brr & ~tr & ~bll) | (tr & bll & ~tl & ~brr);
        // the root of set pixel x of row yy whose word is w (this word, or the one left of it for x = base - 1)
        const auto root_px = [&](unsigned w, int x, int yy) {
            const int rp = rep_of(w, W, x, yy);
            return (yy == y && x >= base) ? B.L[rp] : cc_find(B.L, rp);
        };
        int racc = -1, qacc = 0;
        const auto add = [&](int r, int q) {
            if (r != racc) {
                if (qacc) atomicAdd(&B.aux[racc], qacc);
                racc = r;
                qacc = 0;
            }
            qacc += q;
        };
        for (unsigned t = q1 | q3 | qd; t; t &= t - 1u) {
            const int k = __ffs(t) - 1;
            const unsigned bit = 1u << k;
            const int x = base + k;
            int r;
            if (brr & bit) r = root_px(b, x, y);
            else if (bll & bit) r = k ? root_px(b, x - 1, y) : root_px(bw, x - 1, y);
            else if (tr & bit) r = root_px(tw, x, yt);
            else r = k ? root_px(tw, x - 1, yt) : root_px(tww, x - 1, yt);
            add(r, (q1 & bit) ? 1 : ((q3 & bit) ? -1 : -2));
        }
        if (edge) {                                         // the window x = W: its left column is bit 31, its right column empty
            const unsigned a = tw >> 31, c = brr >> 31;
            if (a + c == 1u) add(c ? root_px(b, W - 1, y) : root_px(tw, W - 1, yt), 1);   // one pixel; two stacked: 0
        }
        if (qacc) atomicAdd(&B.aux[racc], qacc);
    }
}

// exclusive block scan of one int per thread (blockDim.x == 1024); returns the block total in *total
__device__ __forceinline__ int block_scan_excl(int v, int* total) {
    __shared__ int warp_sum[32];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    int incl = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int t = __shfl_up_sync(0xffffffffu, incl, o);
        if (lane >= o) incl += t;
    }
    if (lane == 31) warp_sum[wid] = incl;
    __syncthreads();
    if (wid == 0) {
        int ws = warp_sum[lane];
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int t = __shfl_up_sync(0xffffffffu, ws, o);
            if (lane >= o) ws += t;
        }
        warp_sum[lane] = ws;                                // inclusive over warps
    }
    __syncthreads();
    const int before = (wid > 0 ? warp_sum[wid - 1] : 0) + incl - v;
    *total = warp_sum[31];
    __syncthreads();
    return before;
}

// Every listed component to a record (in root-list order: the host sorts), and its crop's place, by an atomic (the crops' order in
// the buffer is the GPU's; nothing reads it but the records). A component gets a crop when the per-component loop could keep it:
// w, h >= 2 and (w - 1) (h - 1) >= min_area_px (its outer contour's contourArea is at most that: the contour's points are pixel
// centres inside its bbox, so a smaller box is rejected for filled < min_area_px whatever its shape, and none of its holes can
// reach min_area_px either). Crops are 16-byte aligned (k_cc_crops stores 16 bytes a thread).
__device__ __forceinline__ void d_cc_select(const CcBufs& B, int* cnt, int W, double min_area, int euler, int* rec, int crop_cap) {
    const int n = min(cnt[CC_ROOTS], B.cap);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const int r = B.roots[i];
        const int x = B.minx[r], y = r / W, w = B.maxx[r] - x + 1, h = B.maxy[r] - y + 1;
        int crop = -1;
        if (w >= 2 && h >= 2 && static_cast<double>(w - 1) * static_cast<double>(h - 1) >= min_area) {
            const int size = crop_step_d(w) * h;
            const int off = atomicAdd(&cnt[CC_CROP_BYTES], size);
            if (off <= crop_cap - size) {
                crop = off;
                atomicAdd(&cnt[CC_BIG], 1);
            } else {
                cnt[CC_CROP_OVF] = 1;
            }
        }
        int* o = rec + static_cast<size_t>(i) * kRecInts;
        o[0] = r;
        o[1] = B.area[r];
        o[2] = x;
        o[3] = y;
        o[4] = w;
        o[5] = h;
        o[6] = euler ? 1 - B.aux[r] / 4 : B.aux[r];
        o[7] = crop;
    }
}

// Each listed component's crop: 1 where the pixel is set AND is this component's, else 0, rows of crop_step_d(w) bytes (the pad
// 0). A block takes a component (a warp each measured worse: the big components' tail); a thread makes 16 crop bytes of one row from the (one or two) plane words under them -- the component's
// bits of a word are its segments whose rep carries its root, a label read per segment, not per pixel -- and stores them at once.
constexpr int kCropGroup = 256;   // k_cc_crops' threads per component
__device__ __forceinline__ unsigned own_bits(unsigned wv, unsigned need, const int* L, int W, int wx, int y, int r) {
    unsigned o = 0u;
    for (unsigned t = wv & need; t;) {
        const int i = __ffs(t) - 1;
        const unsigned rest = ~(t >> i);
        const int j = rest ? i + __ffs(rest) - 1 : 32;
        const unsigned run = (j - i == 32) ? 0xffffffffu : (((1u << (j - i)) - 1u) << i);
        t &= ~run;
        if (L[rep_of(wv, W, wx * 32 + i, y)] == r) o |= run;
    }
    return o;
}
__device__ __forceinline__ void d_cc_crops(const unsigned* __restrict__ P, const CcBufs& B, const int* cnt, int W, const int* rec,
                                           unsigned char* crops) {
    const int n = min(cnt[CC_ROOTS], B.cap), Ww = (W + 31) / 32;
    constexpr int G = kCropGroup;                           // threads per component
    const int lane = threadIdx.x % G, nw = blockDim.x / G;
    for (int i = blockIdx.x * nw + threadIdx.x / G; i < n; i += gridDim.x * nw) {
        const int* o = rec + static_cast<size_t>(i) * kRecInts;
        const int off = o[7];
        if (off < 0) continue;
        const int r = o[0], x = o[2], y = o[3], w = o[4], h = o[5];
        const int cw = crop_step_d(w) / 16, tot = cw * h;
        for (int c = lane; c < tot; c += G) {
            const int yy = c / cw, xx0 = (c - yy * cw) * 16;
            const int nb = min(16, w - xx0);              // the bytes inside the crop (the rest: pad)
            const int X0 = x + xx0, Y = y + yy, wa = X0 >> 5, sh = X0 & 31;
            const unsigned long long want = ((1ull << nb) - 1ull) << sh;   // the bits of words wa, wa + 1 under the 16 bytes
            const unsigned need_a = static_cast<unsigned>(want), need_b = static_cast<unsigned>(want >> 32);
            unsigned long long ob = own_bits(P[Y * Ww + wa], need_a, B.L, W, wa, Y, r);
            if (need_b) ob |= static_cast<unsigned long long>(own_bits(P[Y * Ww + wa + 1], need_b, B.L, W, wa + 1, Y, r)) << 32;
            const unsigned bits = static_cast<unsigned>(ob >> sh) & 0xffffu;
            unsigned v[4];
#pragma unroll
            for (int q = 0; q < 4; q++) {
                const unsigned nib = (bits >> (4 * q)) & 15u;
                v[q] = (nib & 1u) | ((nib & 2u) << 7) | ((nib & 4u) << 14) | ((nib & 8u) << 21);
            }
            *reinterpret_cast<uint4*>(crops + off + static_cast<size_t>(yy) * cw * 16 + xx0) = make_uint4(v[0], v[1], v[2], v[3]);
        }
    }
}

// ---- the launches: one components pass, or two independent ones side by side (blockIdx.z: the weak mask's and the strong
// mask's, each in its own scratch), so the passes of a launch sequence cost one launch per step, not one per mask
struct CcJob {
    const unsigned* P = nullptr;   // the plane
    const unsigned* S = nullptr;   // counted per component (nullable)
    int euler = 0;                 // 1: aux = 4 x the Euler number (S unused)
    CcBufs B;
    int* cnt = nullptr;
    int* rec = nullptr;            // the records and crops (k_cc_select, k_cc_crops)
    unsigned char* crops = nullptr;
    int crop_cap = 0;
};
__global__ void k_cc_init(CcJob a, CcJob b, int W, int H) {
    if (blockIdx.z) d_cc_init(b.P, b.B, W, H);
    else d_cc_init(a.P, a.B, W, H);
}
__global__ void k_cc_merge(CcJob a, CcJob b, int W, int H) {
    if (blockIdx.z) d_cc_merge(b.P, b.B, W, H);
    else d_cc_merge(a.P, a.B, W, H);
}
__global__ void k_cc_flatten(CcJob a, CcJob b, int W, int H) {
    if (blockIdx.z) d_cc_flatten(b.P, b.S, b.euler, b.B, b.cnt, W, H);
    else d_cc_flatten(a.P, a.S, a.euler, a.B, a.cnt, W, H);
}
__global__ void k_cc_select(CcJob a, CcJob b, int W, double min_area) {
    if (blockIdx.z) d_cc_select(b.B, b.cnt, W, min_area, b.euler, b.rec, b.crop_cap);
    else d_cc_select(a.B, a.cnt, W, min_area, a.euler, a.rec, a.crop_cap);
}
__global__ void k_cc_crops(CcJob a, CcJob b, int W) {
    if (blockIdx.z) d_cc_crops(b.P, b.B, b.cnt, W, b.rec, b.crops);
    else d_cc_crops(a.P, a.B, a.cnt, W, a.rec, a.crops);
}

// The hysteresis grow's set questions (segment_v2.cpp hysteresis_mask, v3_fast()): one block of 1024 over the weak mask's
// components lists the LOW-FILL ones -- holding a strong pixel, area >= min_area_px, strong < low_fill x area (the CPU's own double
// comparisons) -- each to be closed with a k x k box inside its bbox grown by k, clipped to the image, in 32 x 32 output tiles.
__global__ void k_hyst_jobs(CcBufs B, int* cnt, int W, int H, int k, double min_area, double low_fill, int* jobs) {
    const int n = min(cnt[CC_ROOTS], B.cap);
    int base = 0, nj = 0;
    for (int i0 = 0; i0 < n; i0 += 1024) {
        const int i = i0 + threadIdx.x;
        int tiles = 0, want = 0;
        int r = 0, x0 = 0, y0 = 0, x1 = 0, y1 = 0, tx = 0;
        if (i < n && k >= 3) {
            r = B.roots[i];
            const int area = B.area[r], ns = B.aux[r];
            if (ns != 0 && !(static_cast<double>(area) < min_area) &&
                !(static_cast<double>(ns) >= low_fill * static_cast<double>(area))) {
                const int x = B.minx[r], y = r / W, w = B.maxx[r] - x + 1, h = B.maxy[r] - y + 1;
                x0 = max(x - k, 0);
                y0 = max(y - k, 0);
                x1 = min(x + w + k, W);
                y1 = min(y + h + k, H);
                tx = (x1 - x0 + kCloseT - 1) / kCloseT;
                tiles = tx * ((y1 - y0 + kCloseT - 1) / kCloseT);
                want = 1;
            }
        }
        int tt = 0;
        const int toff = base + block_scan_excl(tiles, &tt);
        int jt = 0;
        const int jo = nj + block_scan_excl(want, &jt);
        if (want) {
            int* o = jobs + static_cast<size_t>(jo) * kJobInts;
            o[0] = r;
            o[1] = x0;
            o[2] = y0;
            o[3] = x1;
            o[4] = y1;
            o[5] = tx;
            o[6] = toff;
            o[7] = 0;
        }
        base += tt;
        nj += jt;
    }
    if (threadIdx.x == 0) {
        cnt[CC_JOBS] = nj;
        cnt[CC_TILES] = base;
    }
}

// out = the weak mask's components holding a strong pixel, the rest dropped (py np.where(keep[lab], 255, 0) / the HOTPATH erase):
// as bytes (the mask the CPU reads) and as bits (the mask's own components pass)
__global__ void k_hyst_keep(const unsigned* __restrict__ WK, CcBufs B, unsigned char* __restrict__ out, size_t op,
                            unsigned* __restrict__ OB, int W, int H) {
    const int Ww = (W + 31) / 32;
    const int wx = blockIdx.x * 32 + threadIdx.x, base = wx * 32;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (y >= H || wx >= Ww) return;
    const unsigned b = WK[y * Ww + wx];
    const int row = y * W;
    unsigned kb = 0u;
    for (unsigned t = b; t;) {
        const int i = __ffs(t) - 1;
        const unsigned rest = ~(t >> i);
        const int j = rest ? i + __ffs(rest) - 1 : 32;
        const unsigned run = (j - i == 32) ? 0xffffffffu : (((1u << (j - i)) - 1u) << i);
        t &= ~run;
        if (B.aux[B.L[row + base + i]] != 0) kb |= run;
    }
    OB[y * Ww + wx] = kb;
    unsigned char* o = out + static_cast<size_t>(y) * op + base;
    const int n = min(32, W - base);
    if (n == 32 && (reinterpret_cast<size_t>(o) & 15u) == 0u) {
        unsigned v[8];
#pragma unroll
        for (int q = 0; q < 8; q++) {
            const unsigned nib = (kb >> (4 * q)) & 15u;
            v[q] = ((nib & 1u) ? 0xffu : 0u) | ((nib & 2u) ? 0xff00u : 0u) | ((nib & 4u) ? 0xff0000u : 0u) | ((nib & 8u) ? 0xff000000u : 0u);
        }
        reinterpret_cast<uint4*>(o)[0] = make_uint4(v[0], v[1], v[2], v[3]);
        reinterpret_cast<uint4*>(o)[1] = make_uint4(v[4], v[5], v[6], v[7]);
    } else {
        for (int q = 0; q < n; q++) o[q] = ((kb >> q) & 1u) ? 255 : 0;
    }
}

// The low-fill close: cv::morphologyEx(own, closed, MORPH_CLOSE, ones(k, k)) on each listed component's own pixels inside its
// clipped box, OR-ed into out (bytes and bits). MORPH_CLOSE = dilate then erode with the same kernel and anchor (k / 2, k / 2),
// border morphologyDefaultBorderValue: outside the box the dilate reads 0 and the erode reads 255. Per 32 x 32 output tile: the
// own pixels it needs (tile + 2 (k - 1)), the dilate (tile + k - 1), the erode, all in shared memory, max / min separably (exact
// for a box). Blocks take tiles in turn; the job of a tile is found by bisection on the jobs' first tiles.
__global__ void k_lowfill_close(const unsigned* __restrict__ WK, CcBufs B, unsigned char* out, size_t op, unsigned* OB, int W,
                                int k, const int* jobs, const int* cnt) {
    constexpr int T = kCloseT, RO = T + 2 * (kCloseKMax - 1), RD = T + kCloseKMax - 1;
    __shared__ unsigned char own[RO * RO];
    __shared__ unsigned char hmx[RO * RD];
    __shared__ unsigned char dmx[RD * RD];
    __shared__ unsigned char hmn[RD * T];
    const int ntiles = cnt[CC_TILES], njobs = cnt[CC_JOBS], Ww = (W + 31) / 32;
    const int a = k / 2, ro = T + 2 * (k - 1), rd = T + k - 1;
    const int tid = threadIdx.y * blockDim.x + threadIdx.x, nt = blockDim.x * blockDim.y;
    for (int g = blockIdx.x; g < ntiles; g += gridDim.x) {
        int lo = 0, hi = njobs - 1;
        while (lo < hi) {
            const int mid = (lo + hi + 1) / 2;
            if (jobs[static_cast<size_t>(mid) * kJobInts + 6] <= g) lo = mid;
            else hi = mid - 1;
        }
        const int* J = jobs + static_cast<size_t>(lo) * kJobInts;
        const int root = J[0], x0 = J[1], y0 = J[2], x1 = J[3], y1 = J[4], tx = J[5];
        const int t = g - J[6];
        const int ox = x0 + (t % tx) * T, oy = y0 + (t / tx) * T;
        const int dx0 = ox - a, dy0 = oy - a, sx0 = ox - 2 * a, sy0 = oy - 2 * a;
        for (int i = tid; i < ro * ro; i += nt) {
            const int yy = i / ro, xx = i - yy * ro;
            const int X = sx0 + xx, Y = sy0 + yy;
            unsigned char v = 0;
            if (X >= x0 && X < x1 && Y >= y0 && Y < y1) {
                const unsigned wv = WK[Y * Ww + (X >> 5)];
                if (((wv >> (X & 31)) & 1u) && B.L[rep_of(wv, W, X, Y)] == root) v = 1;
            }
            own[i] = v;
        }
        __syncthreads();
        for (int i = tid; i < ro * rd; i += nt) {             // the dilate, along x
            const int yy = i / rd, xd = i - yy * rd;
            unsigned char v = 0;
            for (int j = 0; j < k; j++) v |= own[yy * ro + xd + j];
            hmx[i] = v;
        }
        __syncthreads();
        for (int i = tid; i < rd * rd; i += nt) {             // the dilate, along y; outside the box the erode's border (255)
            const int yd = i / rd, xd = i - yd * rd;
            const int X = dx0 + xd, Y = dy0 + yd;
            unsigned char v = 1;
            if (X >= x0 && X < x1 && Y >= y0 && Y < y1) {
                v = 0;
                for (int j = 0; j < k; j++) v |= hmx[(yd + j) * rd + xd];
            }
            dmx[i] = v;
        }
        __syncthreads();
        for (int i = tid; i < rd * T; i += nt) {              // the erode, along x
            const int yd = i / T, xo = i - yd * T;
            unsigned char v = 1;
            for (int j = 0; j < k; j++) v &= dmx[yd * rd + xo + j];
            hmn[i] = v;
        }
        __syncthreads();
        for (int i = tid; i < T * T; i += nt) {               // the erode, along y; OR-ed in (every writer writes 255 / sets)
            const int yo = i / T, xo = i - yo * T;
            const int X = ox + xo, Y = oy + yo;
            if (X >= x1 || Y >= y1) continue;
            unsigned char v = 1;
            for (int j = 0; j < k; j++) v &= hmn[(yo + j) * T + xo];
            if (v) {
                out[static_cast<size_t>(Y) * op + X] = 255;
                atomicOr(&OB[Y * Ww + (X >> 5)], 1u << (X & 31));
            }
        }
        __syncthreads();
    }
}

// a discrete GPU's copy of the records / crops used to the mapped host buffer: cnt[which] x unit bytes (at most cap), 16 at a time
__global__ void k_copy_out(const uint4* __restrict__ src, uint4* __restrict__ dst, const int* cnt, int which, int unit, int cap) {
    const long bytes = min(static_cast<long>(cnt[which]) * unit, static_cast<long>(cap));
    const long n = (bytes + 15) / 16;
    for (long i = blockIdx.x * static_cast<long>(blockDim.x) + threadIdx.x; i < n; i += static_cast<long>(gridDim.x) * blockDim.x)
        dst[i] = src[i];
}

__global__ void k_meta_out(const int* cnt, int* meta, int n) {
    const int i = threadIdx.x;
    if (i < n) meta[i] = cnt[i];
}
