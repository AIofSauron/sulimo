// The classical lane's chamfer maps on the GPU (lane_cuda.hpp): the edge distance transform (integer-exact) and
// its GaussianBlur copies (FP32, OpenCV's taps and order), one launch sequence and one wait a frame.
//
// What is reproduced, and from where:
//   * native/detector/chamfer.cpp edge_dt_fast: the edge pixels (the in-image 3x3 window of mask > 0 is mixed),
//     the integer weights HV = cvRound(0.955f * 2^16), DG = cvRound(1.3693f * 2^16), the clamp to DMAX and the
//     float conversion (count * 2^-16)
//   * cv::GaussianBlur(dt, (k, k), sigma) on CV_32F (OpenCV 4.5 smooth.dispatch.cpp createGaussianKernels ->
//     cv::getGaussianKernel(k, sigma, CV_32F); filter.simd.hpp RowFilter + RowVec_32f, SymmColumnFilter +
//     SymmColumnVec_32f; BORDER_REFLECT_101)
//
// Built by nvcc into aigp_core (ros2_ws/src/aigp_core/CMakeLists.txt) and _gate_v2_native (native/build.sh);
// lane_cuda_stub.cpp stands in without CUDA.
#include "lane_cuda.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <type_traits>

#include <opencv2/imgproc.hpp>

namespace gv2 {
namespace gpu {
namespace {

// chamfer.cpp edge_dt_fast's constants
constexpr int kInit = 1 << 30;
constexpr int kDmax = INT_MAX >> 2;
constexpr int kMaxTaps = 64;

struct Taps {             // one blur's cv::getGaussianKernel(k, sigma, CV_32F), by value as a kernel argument
    float k[kMaxTaps];
    int n = 0;
};

// ---------------------------------------------------------------------------------------------- kernels -----

// the edge pixels: MORPH_GRADIENT(mask > 0, 3x3) > 0, i.e. the in-image 3x3 window is neither all on nor all off
// (edge_src, read by the first pass); f = 0 on an edge pixel, kInit elsewhere (the transform's sources)

// The 1-D linear transform along a line, g(p) = min_q f(q) + w |p - q|, is
//   g(p) = min(fwd(p), min_{q >= p} fwd(q) + w (q - p)),   fwd(p) = w p + min_{q <= p} (f(q) - w q)
// (the two raster sweeps; the backward one may read the forward values, as the sequential sweeps do, since a
// fwd(q) is itself the cost of a path). Every line of a family is independent.
//
// Columns and diagonals (k_lines): the lines are x = d + S y (S = 0: the columns, +-1: the diagonals), indexed by d,
// the positions by y. A block is 32 lines (the lanes: row y of consecutive lines is consecutive pixels, so every
// access is coalesced) by 32 chunks of rows (the warps); each thread holds its chunk in registers. A chunk's minima
// of f - w y and f + w y, through shared memory, are the other chunks' carries.
// With `out`, the result is written as the transform's float value (chamfer.cpp: min(count, DMAX) * 2^-16).
constexpr int kLanes = 32, kChunks = 32, kMaxC = 32;   // H <= kChunks * kMaxC (k_lines' MC <= kMaxC), W <= 32 * kMaxC

// `m` non-null (the first pass, S == 0): the sources are the edge pixels of the mask m, not A's values.
// MC: the chunk's length bound (H <= 32 MC), so the chunk stays in registers (MC 18 for 540 rows: 1024 threads at
// <= 64 registers without a spill; MC 32 spills, for taller frames)
template <int S, int MC>
__global__ void __launch_bounds__(1024) k_lines(int* __restrict__ A, size_t ap, int W, int H, int w, int d0, int nlines,
                                                float* __restrict__ out, size_t op, const unsigned char* __restrict__ m,
                                                size_t mp) {
    __shared__ int sf[kChunks][kLanes], sb[kChunks][kLanes];
    const int lane = threadIdx.x, c = threadIdx.y;
    const int li = blockIdx.x * kLanes + lane;
    const int d = d0 + li;
    const int C = (H + kChunks - 1) / kChunks;
    const int y0 = c * C;
    const bool line_ok = li < nlines;
    int v[MC];
    int mf = INT_MAX, mb = INT_MAX;
    // the columns' pass from the mask (S == 0): each row of the chunk and the one above and below read once (a byte a
    // lane, coalesced), the horizontal neighbours by shuffles (the warp's edge lanes read theirs); bit r + 1 of ha / hl
    // is row y0 + r's in-image 3-pixel any / all, of hv whether the row is in the image
    unsigned long long ha = 0, hl = 0, hv = 0;
    if (S == 0 && m) {
        const int x = d;
        const bool lv = x - 1 >= 0 && x - 1 < W, rv = x + 1 < W, xin = x < W;
#pragma unroll
        for (int r = -1; r <= MC; r++) {
            const int yy = y0 + r;
            const bool rowin = yy >= 0 && yy < H && r <= C;    // the same for the whole warp
            const unsigned char* rp = m + static_cast<size_t>(rowin ? yy : 0) * mp;
            const int o = (rowin && xin) ? (rp[x] != 0) : 0;
            int left = __shfl_up_sync(0xffffffffu, o, 1), right = __shfl_down_sync(0xffffffffu, o, 1);
            if (lane == 0) left = (rowin && lv) ? (rp[x - 1] != 0) : 0;
            if (lane == 31) right = (rowin && rv) ? (rp[x + 1] != 0) : 0;
            const int any = o | (lv ? left : 0) | (rv ? right : 0);
            const int all = o & (lv ? left : 1) & (rv ? right : 1);
            if (rowin) {
                ha |= static_cast<unsigned long long>(any) << (r + 1);
                hl |= static_cast<unsigned long long>(all) << (r + 1);
                hv |= 1ull << (r + 1);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < MC; i++) {
        const int y = y0 + i, x = d + S * y;
        const bool ok = line_ok && i < C && y < H && x >= 0 && x < W;
        if (S == 0 && m) {
            const unsigned long long w3 = 7ull << i, val = hv & w3;   // rows y - 1, y, y + 1 in the image
            v[i] = (ok && (ha & w3) != 0 && (hl & val) != val) ? 0 : kInit;
        } else {
            v[i] = !ok ? kInit : A[static_cast<size_t>(y) * ap + x];
        }
        if (ok) {
            mf = min(mf, v[i] - w * y);
            mb = min(mb, v[i] + w * y);
        }
    }
    sf[c][lane] = mf;
    sb[c][lane] = mb;
    __syncthreads();
    int cf = INT_MAX, cb = INT_MAX;
    for (int k = 0; k < c; k++) cf = min(cf, sf[k][lane]);
    for (int k = c + 1; k < kChunks; k++) cb = min(cb, sb[k][lane]);
#pragma unroll
    for (int i = 0; i < MC; i++) {              // forward: v becomes fwd
        const int y = y0 + i, x = d + S * y;
        const bool ok = line_ok && i < C && y < H && x >= 0 && x < W;
        if (ok) {
            cf = min(cf, v[i] - w * y);
            v[i] = cf + w * y;
        }
    }
    const float scale = 1.0f / 65536.0f;
#pragma unroll
    for (int i = MC - 1; i >= 0; i--) {         // backward
        const int y = y0 + i, x = d + S * y;
        const bool ok = line_ok && i < C && y < H && x >= 0 && x < W;
        if (ok) {
            cb = min(cb, v[i] + w * y);
            const int g = min(v[i], cb - w * y);
            if (out) out[static_cast<size_t>(y) * op + x] = __fmul_rn(__int2float_rn(min(g, kDmax)), scale);
            else A[static_cast<size_t>(y) * ap + x] = g;
        }
    }
}

// Rows (k_rows): one warp a row, position x = 32 i + lane (coalesced), a warp prefix (forward) and suffix (backward)
// minimum per i with the carry from the previous i. W <= 32 * kMaxC.
__global__ void k_rows(int* __restrict__ A, size_t ap, int W, int H, int w) {
    const int y = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (y >= H) return;                            // whole warps leave together
    int* row = A + static_cast<size_t>(y) * ap;
    const int n = (W + 31) / 32;
    int v[kMaxC];
    int carry = INT_MAX;
#pragma unroll
    for (int i = 0; i < kMaxC; i++) {
        if (i >= n) break;
        const int x = 32 * i + lane;
        const bool ok = x < W;
        v[i] = ok ? row[x] : kInit;
        int t = ok ? v[i] - w * x : INT_MAX;
        for (int off = 1; off < 32; off <<= 1) {
            const int u = __shfl_up_sync(0xffffffffu, t, off);
            if (lane >= off) t = min(t, u);
        }
        t = min(t, carry);
        carry = __shfl_sync(0xffffffffu, t, 31);
        if (ok) v[i] = t + w * x;
    }
    carry = INT_MAX;
#pragma unroll
    for (int i = kMaxC - 1; i >= 0; i--) {
        if (i >= n) continue;
        const int x = 32 * i + lane;
        const bool ok = x < W;
        int t = ok ? v[i] + w * x : INT_MAX;
        for (int off = 1; off < 32; off <<= 1) {
            const int u = __shfl_down_sync(0xffffffffu, t, off);
            if (lane + off < 32) t = min(t, u);
        }
        t = min(t, carry);
        carry = __shfl_sync(0xffffffffu, t, 0);
        if (ok) row[x] = min(v[i], t - w * x);
    }
}

__device__ __forceinline__ int refl101(int i, int n) {   // BORDER_REFLECT_101 (n > 1)
    if (i < 0) i = -i;
    if (i >= n) i = 2 * n - 2 - i;
    return i;
}

// RowFilter<float, float, RowVec_32f>: s = S[x-r] * k[0], then s = fma(S[x-r+i], k[i], s) for i = 1 .. n-1
// (both passes over a rectangle [x0, x1) x [y0, y1) of the image: the blur's values there are the whole frame's).
// A block is kRowTx outputs of kRowTy rows; the row's span (outputs +- the radius, BORDER_REFLECT_101) in shared memory.
constexpr int kRowTx = 128, kRowTy = 2, kColTx = 32, kColTy = 16, kMaxRad = kMaxTaps / 2;
__global__ void k_blur_row(const float* __restrict__ src, size_t sp, float* __restrict__ dst, size_t dp, int W, int H,
                           Taps tp, int x0, int y0, int x1, int y1) {
    __shared__ float t[kRowTy][kRowTx + 2 * kMaxRad];
    const int bx = x0 + blockIdx.x * kRowTx, y = y0 + blockIdx.y * kRowTy + threadIdx.y;
    // the span the block's outputs read (refl101 stays in the image: rad < W)
    const int rad = tp.n / 2, span = min(kRowTx, x1 - bx) + 2 * rad;
    if (y < y1) {
        const float* r = src + static_cast<size_t>(y) * sp;
        for (int j = threadIdx.x; j < span; j += kRowTx) t[threadIdx.y][j] = r[refl101(bx - rad + j, W)];
    }
    __syncthreads();
    const int x = bx + threadIdx.x;
    if (x >= x1 || y >= y1) return;
    const float* q = &t[threadIdx.y][threadIdx.x];
    float s = __fmul_rn(q[0], tp.k[0]);
    for (int i = 1; i < tp.n; i++) s = __fmaf_rn(q[i], tp.k[i], s);
    dst[static_cast<size_t>(y) * dp + x] = s;
}

// SymmColumnFilter + SymmColumnVec_32f (the kernel symmetric): s = fma(R[y], k[c], 0), then
// s = fma(R[y+i] + R[y-i], k[c+i], s) for i = 1 .. c. A block is kColTx columns of kColTy outputs; their rows +- the
// radius (BORDER_REFLECT_101) in shared memory.
__global__ void k_blur_col(const float* __restrict__ src, size_t sp, float* __restrict__ dst, size_t dp, int W, int H,
                           Taps tp, int x0, int y0, int x1, int y1) {
    __shared__ float t[kColTy + 2 * kMaxRad][kColTx];
    const int x = x0 + blockIdx.x * kColTx + threadIdx.x, by = y0 + blockIdx.y * kColTy;
    const int c = tp.n / 2, span = min(kColTy, y1 - by) + 2 * c;
    const int xl = min(x, W - 1);
    for (int j = threadIdx.y; j < span; j += kColTy) t[j][threadIdx.x] = src[static_cast<size_t>(refl101(by - c + j, H)) * sp + xl];
    __syncthreads();
    const int y = by + threadIdx.y;
    if (x >= x1 || y >= y1) return;
    const int m = threadIdx.y + c;
    float s = __fmaf_rn(t[m][threadIdx.x], tp.k[c], 0.0f);
    for (int i = 1; i <= c; i++) s = __fmaf_rn(__fadd_rn(t[m + i][threadIdx.x], t[m - i][threadIdx.x]), tp.k[c + i], s);
    dst[static_cast<size_t>(y) * dp + x] = s;
}

// ---------------------------------------------------------------------------------------- the context -----

struct Ctx {
    bool tried = false, ok = false;
    std::string st = "lane cuda: not initialised";
    cudaStream_t stream = nullptr;
    bool integrated = false;
    int io_mode = -1;
    double kernel_ms = 0.0, wait_ms = 0.0;
    unsigned long long calls = 0;
    bool prof = false;                // lane_set_profile
    int repeat = 1;                   // lane_set_kernel_repeat
    double stage_ms[kLaneStages] = {0};
    unsigned long long prof_launches = 0;
};
Ctx& ctx() {
    static Ctx c;
    return c;
}
std::mutex& mtx() {
    static std::mutex m;
    return m;
}

std::atomic<void (*)()> g_thread_init{nullptr};   // lane_set_thread_init
void thread_init() {
    thread_local const bool done = [] {
        void (*fn)() = g_thread_init.load();
        if (fn) fn();
        return true;
    }();
    (void)done;
}

bool fail_locked(cudaError_t e, const char* what) {
    Ctx& c = ctx();
    c.ok = false;
    c.tried = true;
    char buf[256];
    std::snprintf(buf, sizeof(buf), "lane cuda: failed at %s (%s)", what, cudaGetErrorString(e));
    c.st = buf;
    return false;
}

#define LCK(call)                                                 \
    do {                                                          \
        const cudaError_t e_ = (call);                            \
        if (e_ != cudaSuccess) return fail_locked(e_, #call);     \
    } while (0)

bool init_locked() {
    Ctx& c = ctx();
    if (c.tried) return c.ok;
    c.tried = true;
    int n = 0;
    const cudaError_t e = cudaGetDeviceCount(&n);
    if (e != cudaSuccess || n <= 0) {
        c.st = std::string("lane cuda: no device (") + (e == cudaSuccess ? "count 0" : cudaGetErrorString(e)) + ")";
        return false;
    }
    cudaSetDeviceFlags(cudaDeviceMapHost);
    cudaGetLastError();
    int cur = -1;
    if (cudaGetDevice(&cur) != cudaSuccess || cur != 0) LCK(cudaSetDevice(0));
    cudaDeviceProp prop;
    LCK(cudaGetDeviceProperties(&prop, 0));
    int lo = 0, hi = 0;
    LCK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
    LCK(cudaStreamCreateWithPriority(&c.stream, cudaStreamNonBlocking, hi));
    int integ = 0;
    LCK(cudaDeviceGetAttribute(&integ, cudaDevAttrIntegrated, 0));
    c.integrated = integ != 0 && prop.canMapHostMemory != 0;
    char buf[320];
    std::snprintf(buf, sizeof(buf), "lane cuda: %.200s (sm_%d%d%s)", prop.name, prop.major, prop.minor,
                  c.integrated ? ", integrated, zero-copy" : "");
    c.st = buf;
    c.ok = true;
    return true;
}

bool zero_copy_locked() {
    const Ctx& c = ctx();
    return c.io_mode < 0 ? c.integrated : c.io_mode > 0;
}

// a plane: device memory, and for an output (or the input) a host-visible side -- the same mapped allocation in
// zero-copy mode, else a pinned staging buffer copied with one flat cudaMemcpyAsync
struct Plane {
    unsigned char* host = nullptr;
    unsigned char* dev = nullptr;
    size_t pitch = 0;           // bytes a row, both sides
    int rows = 0;
    bool mapped = false, has_host = false;
};

void plane_free(Plane& p) {
    if (p.mapped) {
        if (p.host) cudaFreeHost(p.host);
    } else {
        if (p.dev) cudaFree(p.dev);
        if (p.host) cudaFreeHost(p.host);
    }
    p = Plane();
}

bool plane_alloc(Plane& p, int rows, size_t rowbytes, bool host, bool zc) {
    const size_t pitch = (rowbytes + 127) / 128 * 128;
    if (p.rows == rows && p.pitch == pitch && p.has_host == host && p.mapped == (zc && host) && p.dev) return true;
    plane_free(p);
    const size_t bytes = pitch * static_cast<size_t>(rows);
    if (zc && host) {
        void* h = nullptr;
        LCK(cudaHostAlloc(&h, bytes, cudaHostAllocMapped));
        void* d = nullptr;
        LCK(cudaHostGetDevicePointer(&d, h, 0));
        p.host = static_cast<unsigned char*>(h);
        p.dev = static_cast<unsigned char*>(d);
        p.mapped = true;
    } else {
        void* d = nullptr;
        LCK(cudaMalloc(&d, bytes));
        p.dev = static_cast<unsigned char*>(d);
        if (host) {
            void* h = nullptr;
            LCK(cudaHostAlloc(&h, bytes, cudaHostAllocDefault));
            p.host = static_cast<unsigned char*>(h);
        }
    }
    p.has_host = host;
    p.pitch = pitch;
    p.rows = rows;
    return true;
}

dim3 grid2(int W, int H, dim3 b) { return dim3((W + b.x - 1) / b.x, (H + b.y - 1) / b.y); }

}  // namespace

bool lane_available() {
    thread_init();
    std::lock_guard<std::mutex> lk(mtx());
    return init_locked();
}

void lane_set_thread_init(void (*fn)()) { g_thread_init.store(fn); }

const char* lane_status() {
    std::lock_guard<std::mutex> lk(mtx());
    init_locked();
    return ctx().st.c_str();
}

void lane_kernel_time(double* ms, unsigned long long* calls, double* wait_ms) {
    std::lock_guard<std::mutex> lk(mtx());
    if (ms) *ms = ctx().kernel_ms;
    if (calls) *calls = ctx().calls;
    if (wait_ms) *wait_ms = ctx().wait_ms;
}

void lane_set_zero_copy(int mode) {
    std::lock_guard<std::mutex> lk(mtx());
    ctx().io_mode = mode < 0 ? -1 : (mode > 0 ? 1 : 0);
}

void lane_set_kernel_repeat(int n) {
    std::lock_guard<std::mutex> lk(mtx());
    ctx().repeat = std::max(1, n);
}

void lane_set_profile(bool on) {
    std::lock_guard<std::mutex> lk(mtx());
    ctx().prof = on;
}

void lane_stage_ms(double out[kLaneStages], unsigned long long* launches) {
    std::lock_guard<std::mutex> lk(mtx());
    for (int i = 0; i < kLaneStages; i++) out[i] = ctx().stage_ms[i];
    if (launches) *launches = ctx().prof_launches;
}

struct ChamferMaps::Impl {
    int W = 0, H = 0;
    bool zc = false;
    Plane mask, work, dt, tmp;
    Plane blur[4];
    std::vector<double> sigmas;
    cv::Rect roi;                        // the pending launch's blurred rectangle
    cudaEvent_t ev0 = nullptr, ev1 = nullptr, ev_done = nullptr;
    cudaEvent_t ev_t1 = nullptr, ev_b0 = nullptr;   // the transform's end, the blurs' start
    int nb0 = 0;                                     // the first blur stage's index in evs
    const void* dt_pending = nullptr;                // launch_transform's mask, not yet followed by launch_blurs
    bool dt_launched = false;
    cudaEvent_t evs[kLaneStages] = {};   // lane_set_profile: after each kernel
    int nev = 0;                         // recorded in the pending launch
    const void* pending = nullptr;
    bool launched = false;
    bool reblur = false;                 // the pending launch is launch_reblur's: no transform of its own
    const void* fetched = nullptr;       // the mask of the transform last fetched (launch_reblur's), until the next transform
    ~Impl() {
        if (!ctx().ok) return;
        if (ev_done) cudaEventSynchronize(ev_done);   // nothing in flight writes into freed memory
        for (Plane* p : {&mask, &work, &dt, &tmp, &blur[0], &blur[1], &blur[2], &blur[3]}) plane_free(*p);
        if (ev0) cudaEventDestroy(ev0);
        if (ev1) cudaEventDestroy(ev1);
        if (ev_t1) cudaEventDestroy(ev_t1);
        if (ev_b0) cudaEventDestroy(ev_b0);
        if (ev_done) cudaEventDestroy(ev_done);
        for (cudaEvent_t e : evs)
            if (e) cudaEventDestroy(e);
    }
};

ChamferMaps::ChamferMaps() : p_(new Impl) {}   // no CUDA call until launch()
ChamferMaps::~ChamferMaps() = default;

const void* ChamferMaps::pending() const { return p_->launched ? p_->pending : nullptr; }
const void* ChamferMaps::transform_pending() const { return p_->dt_launched ? p_->dt_pending : nullptr; }

namespace {
// launch_transform's body, with the lock held
bool transform_locked(ChamferMaps::Impl& m, const cv::Mat& mask) {
    m.launched = m.dt_launched = false;
    m.pending = m.dt_pending = m.fetched = nullptr;
    if (!init_locked()) return false;
    // the passes' register blocking (H <= 1024, W <= 1024)
    if (mask.empty() || mask.type() != CV_8UC1 || mask.rows < 2 || mask.cols < 2 || mask.rows > kChunks * kMaxC ||
        mask.cols > 32 * kMaxC)
        return false;
    Ctx& c = ctx();
    const int W = mask.cols, H = mask.rows;
    const bool zc = zero_copy_locked();
    if (!m.ev0) {
        LCK(cudaEventCreate(&m.ev0));
        LCK(cudaEventCreate(&m.ev1));
        LCK(cudaEventCreate(&m.ev_t1));
        LCK(cudaEventCreate(&m.ev_b0));
        LCK(cudaEventCreateWithFlags(&m.ev_done, cudaEventBlockingSync | cudaEventDisableTiming));
    }
    // every buffer (the mask's host side, the outputs) may still be in use by the previous launch's work: wait for it
    // first (in the steady state it ended long ago: the previous refinement waited for it, or nothing reads it)
    LCK(cudaEventSynchronize(m.ev_done));
    if (m.W != W || m.H != H || m.zc != zc) {
        for (Plane* p : {&m.mask, &m.work, &m.dt, &m.tmp, &m.blur[0], &m.blur[1], &m.blur[2], &m.blur[3]}) plane_free(*p);
        m.W = W;
        m.H = H;
        m.zc = zc;
    }
    if (!plane_alloc(m.mask, H, W, true, zc) || !plane_alloc(m.work, H, 4 * static_cast<size_t>(W), false, zc) ||
        !plane_alloc(m.dt, H, 4 * static_cast<size_t>(W), true, zc) || !plane_alloc(m.tmp, H, 4 * static_cast<size_t>(W), false, zc))
        return false;
    for (int y = 0; y < H; y++) std::memcpy(m.mask.host + static_cast<size_t>(y) * m.mask.pitch, mask.ptr(y), W);
    if (!m.mask.mapped)
        LCK(cudaMemcpyAsync(m.mask.dev, m.mask.host, m.mask.pitch * H, cudaMemcpyHostToDevice, c.stream));
    LCK(cudaEventRecord(m.ev0, c.stream));
    m.nev = 0;
    m.nb0 = 0;
    if (c.prof && !m.evs[0])
        for (cudaEvent_t& e : m.evs) LCK(cudaEventCreate(&e));
    auto mark = [&]() {
        if (c.prof && m.nev < kLaneStages) cudaEventRecord(m.evs[m.nev++], c.stream);
    };
    const int HV = cvRound(0.955f * (1 << 16)), DG = cvRound(1.3693f * (1 << 16));
    int* A = reinterpret_cast<int*>(m.work.dev);
    const size_t ap = m.work.pitch / 4;
    const dim3 bl(kLanes, kChunks);
    const int nd = W + H - 1;
    float* dt = reinterpret_cast<float*>(m.dt.dev);
    const int rep = c.repeat;
    // the columns from the mask's edge pixels, the rows, the two diagonals (the last one writing the floats)
    const bool short_chunks = H <= kChunks * 18;
    auto lines = [&](auto s_tag, int n, int w, int d0, float* out, const unsigned char* src, size_t sp) {
        constexpr int S = decltype(s_tag)::value;
        const dim3 g((n + kLanes - 1) / kLanes);
        for (int r = 0; r < rep; r++) {
            if (short_chunks) k_lines<S, 18><<<g, bl, 0, c.stream>>>(A, ap, W, H, w, d0, n, out, m.dt.pitch / 4, src, sp);
            else k_lines<S, kMaxC><<<g, bl, 0, c.stream>>>(A, ap, W, H, w, d0, n, out, m.dt.pitch / 4, src, sp);
        }
        mark();
    };
    lines(std::integral_constant<int, 0>(), W, HV, 0, nullptr, m.mask.dev, m.mask.pitch);
    for (int r = 0; r < rep; r++) k_rows<<<(H + 3) / 4, 128, 0, c.stream>>>(A, ap, W, H, HV);
    mark();
    lines(std::integral_constant<int, 1>(), nd, DG, -(H - 1), nullptr, nullptr, 0);
    lines(std::integral_constant<int, -1>(), nd, DG, 0, dt, nullptr, 0);
    LCK(cudaGetLastError());
    LCK(cudaEventRecord(m.ev_t1, c.stream));
    LCK(cudaEventRecord(m.ev_done, c.stream));   // a transform never followed by its blurs ends here
    m.dt_pending = mask.data;
    m.dt_launched = true;
    return true;
}
}  // namespace

bool ChamferMaps::launch_transform(const cv::Mat& mask) {
    thread_init();
    std::lock_guard<std::mutex> lk(mtx());
    return transform_locked(*p_, mask);
}

namespace {
// launch_blurs' body, with the lock held: the blurs of the device's transform inside roi_in; `copy_dt` (a discrete GPU): the
// transform's copy to the host queued too (launch_reblur's transform is on the host already)
bool blurs_locked(ChamferMaps::Impl& m, const cv::Rect& roi_in, const std::vector<double>& sigmas, const std::vector<int>& ks,
                  bool copy_dt) {
    const int W = m.W, H = m.H;
    if (sigmas.size() != ks.size() || sigmas.size() > 4) return false;
    std::vector<Taps> taps(sigmas.size());
    for (size_t i = 0; i < sigmas.size(); i++) {
        if (!(sigmas[i] > 0)) continue;
        const int k = ks[i];
        if (k < 1 || k > kMaxTaps - 1 || (k & 1) == 0 || k / 2 >= std::min(W, H)) return false;
        const cv::Mat g = cv::getGaussianKernel(k, sigmas[i], CV_32F);   // GaussianBlur's own taps
        taps[i].n = k;
        for (int j = 0; j < k; j++) taps[i].k[j] = g.at<float>(j);
    }
    for (size_t i = 0; i < sigmas.size(); i++)
        if (taps[i].n > 0 && !plane_alloc(m.blur[i], H, 4 * static_cast<size_t>(W), true, m.zc)) return false;
    Ctx& c = ctx();
    const cv::Rect roi = roi_in & cv::Rect(0, 0, W, H);
    const bool prof = c.prof && m.evs[0] != nullptr;
    auto mark = [&]() {
        if (prof && m.nev < kLaneStages) cudaEventRecord(m.evs[m.nev++], c.stream);
    };
    LCK(cudaEventRecord(m.ev_b0, c.stream));
    m.nb0 = m.nev;
    const float* dt = reinterpret_cast<const float*>(m.dt.dev);
    const int rep = c.repeat;
    // the blurs inside the roi: the row pass over its columns and its rows +- the radius (the column pass reads them)
    for (size_t i = 0; i < sigmas.size(); i++) {
        if (taps[i].n == 0 || roi.empty()) continue;
        const int rad = taps[i].n / 2;
        const int ry0 = std::max(0, roi.y - rad), ry1 = std::min(H, roi.y + roi.height + rad);
        float* tmp = reinterpret_cast<float*>(m.tmp.dev);
        const dim3 br(kRowTx, kRowTy), bc(kColTx, kColTy);
        for (int r = 0; r < rep; r++)
            k_blur_row<<<grid2(roi.width, ry1 - ry0, br), br, 0, c.stream>>>(dt, m.dt.pitch / 4, tmp, m.tmp.pitch / 4, W, H,
                                                                             taps[i], roi.x, ry0, roi.x + roi.width, ry1);
        mark();
        for (int r = 0; r < rep; r++)
            k_blur_col<<<grid2(roi.width, roi.height, bc), bc, 0, c.stream>>>(
                tmp, m.tmp.pitch / 4, reinterpret_cast<float*>(m.blur[i].dev), m.blur[i].pitch / 4, W, H, taps[i], roi.x,
                roi.y, roi.x + roi.width, roi.y + roi.height);
        mark();
    }
    LCK(cudaGetLastError());
    LCK(cudaEventRecord(m.ev1, c.stream));
    if (!m.dt.mapped) {
        if (copy_dt) LCK(cudaMemcpyAsync(m.dt.host, m.dt.dev, m.dt.pitch * H, cudaMemcpyDeviceToHost, c.stream));
        for (size_t i = 0; i < sigmas.size(); i++)   // the roi's rows
            if (taps[i].n > 0 && !roi.empty()) {
                const size_t off = m.blur[i].pitch * static_cast<size_t>(roi.y);
                LCK(cudaMemcpyAsync(m.blur[i].host + off, m.blur[i].dev + off, m.blur[i].pitch * roi.height,
                                    cudaMemcpyDeviceToHost, c.stream));
            }
    }
    LCK(cudaEventRecord(m.ev_done, c.stream));
    m.sigmas.assign(sigmas.size(), 0.0);
    for (size_t i = 0; i < sigmas.size(); i++) m.sigmas[i] = taps[i].n > 0 ? sigmas[i] : 0.0;
    m.roi = roi;
    return true;
}
}  // namespace

bool ChamferMaps::launch_blurs(const cv::Rect& roi_in, const std::vector<double>& sigmas, const std::vector<int>& ks) {
    thread_init();
    std::lock_guard<std::mutex> lk(mtx());
    Impl& m = *p_;
    m.launched = false;
    m.pending = nullptr;
    if (!m.dt_launched || !ctx().ok) return false;
    m.dt_launched = false;   // one set of blurs a transform
    if (!blurs_locked(m, roi_in, sigmas, ks, true)) return false;
    m.reblur = false;
    m.pending = m.dt_pending;
    m.dt_pending = nullptr;
    m.launched = true;
    return true;
}

bool ChamferMaps::launch_reblur(const cv::Mat& mask, const cv::Rect& roi, const std::vector<double>& sigmas,
                                const std::vector<int>& ks) {
    thread_init();
    std::lock_guard<std::mutex> lk(mtx());
    Impl& m = *p_;
    if (m.fetched == nullptr || m.fetched != mask.data || m.launched || m.dt_launched || !ctx().ok) return false;
    // the host may still read the planes' earlier rectangle (zero-copy: the same memory): the kernels write only `roi`, which
    // holds it, with the same values there up to the CPU's own re-blurs (LazyBlur) inside it, which these replace
    if (!blurs_locked(m, roi, sigmas, ks, false)) return false;
    m.reblur = true;
    m.pending = mask.data;
    m.launched = true;
    return true;
}

bool ChamferMaps::launch(const cv::Mat& mask, const cv::Rect& roi, const std::vector<double>& sigmas,
                         const std::vector<int>& ks) {
    return launch_transform(mask) && launch_blurs(roi, sigmas, ks);
}

bool ChamferMaps::fetch(cv::Mat& dt, std::vector<cv::Mat>& blur, cv::Rect* blur_valid) {
    Impl& m = *p_;
    if (!m.launched) return false;
    m.launched = false;
    // the wait, outside the lock (another thread's launch must not queue behind it)
    const auto t0 = std::chrono::steady_clock::now();
    const cudaError_t e = cudaEventSynchronize(m.ev_done);
    const double w_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::lock_guard<std::mutex> lk(mtx());
    if (e != cudaSuccess) return fail_locked(e, "cudaEventSynchronize(lane)");
    Ctx& c = ctx();
    float ta = 0.0f, tb = 0.0f;   // the transform's kernels and the blurs' (not the CPU's time between the two)
    if ((m.reblur || cudaEventElapsedTime(&ta, m.ev0, m.ev_t1) == cudaSuccess) &&
        cudaEventElapsedTime(&tb, m.ev_b0, m.ev1) == cudaSuccess)
        c.kernel_ms += (ta + tb) / c.repeat;
    c.calls++;
    if (m.reblur) m.nev = 0;   // the stage table: the transform's launches only
    if (m.nev > 0) {
        for (int i = 0; i < m.nev; i++) {
            const cudaEvent_t prev = i == 0 ? m.ev0 : (i == m.nb0 ? m.ev_b0 : m.evs[i - 1]);
            float t = 0.0f;
            if (cudaEventElapsedTime(&t, prev, m.evs[i]) == cudaSuccess) c.stage_ms[i] += t / c.repeat;
        }
        c.prof_launches++;
        m.nev = 0;
    }
    c.wait_ms += w_ms;
    dt = cv::Mat(m.H, m.W, CV_32F, m.dt.host, m.dt.pitch);
    blur.assign(m.sigmas.size(), cv::Mat());
    for (size_t i = 0; i < m.sigmas.size(); i++)
        if (m.sigmas[i] > 0) blur[i] = cv::Mat(m.H, m.W, CV_32F, m.blur[i].host, m.blur[i].pitch);
    if (blur_valid) *blur_valid = m.roi;
    m.fetched = m.pending;
    m.reblur = false;
    return true;
}

}  // namespace gpu
}  // namespace gv2
