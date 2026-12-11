// gsc_fast.cu -- the GSC core's real-time GPU kernels (gsc_fast.hpp): IPPE + MSAC, LM refines, print registrations. FP32 only.
// Built by native/build.sh gsc when nvcc is present (--cuda-archs, default "87 89": the Orin NX and this laptop).
#include <cuda.h>
#include <cuda_runtime.h>
#include <dlfcn.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "gsc_fast.hpp"

namespace gsc {
namespace fast {

namespace {

constexpr int NT = 128;                       // threads a block (supports, refines, registrations)
constexpr float CHI2 = 9.2103f;
constexpr float HO_F = 2.69875f / 2, HI_F = 1.4986f / 2;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("gsc fast cuda: ") + what + ": " + cudaGetErrorString(e));
}

long long now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct G {
    std::atomic<long long> calls{0}, launches{0}, syncs{0}, h2d{0}, d2h{0}, ns_ippe{0}, ns_sup{0}, ns_ref{0}, ns_print{0}, n_pick{0},
        n_hyp{0}, n_ref{0}, n_ref_iter{0}, n_reg{0}, gns_ippe{0}, gns_sup{0}, gns_ref{0}, gns_print{0};
    // launch shapes, for the Orin accounting (blocks a launch = n_* / c_*; the largest grid of each kind)
    std::atomic<long long> c_ippe{0}, c_sup{0}, c_ref{0}, c_print{0}, mx_hyp{0}, mx_ref{0}, mx_reg{0};
    std::atomic<long long> n_sup_full{0};       // full MSAC supports computed (all hypotheses, or the preemptive top)
    std::atomic<long long> cells_sup{0}, cells_pre{0};   // cell evaluations of the full supports, of the preemptive subsets
    std::atomic<long long> px_reg{0}, px_pre{0};         // pixel evaluations of the full registrations, of the preemptive ones
    std::atomic<long long> c_solve{0};                   // solve_round calls (IPPE + supports + candidates + refines in one round trip)
    std::atomic<long long> gns_cand{0};                  // solve_round: k_cands' GPU time (counted in gns_ref too)
};
void fetch_max(std::atomic<long long>& a, long long v) {
    long long o = a.load();
    while (v > o && !a.compare_exchange_weak(o, v)) {
    }
}
G& gs() {
    static G g;
    return g;
}

struct Dev {
    bool ok = false;
    std::string why;
};
Dev& dev() {
    static Dev d;
    static std::once_flag once;
    std::call_once(once, [] {
        int n = 0;
        cudaError_t e = cudaGetDeviceCount(&n);
        if (e != cudaSuccess || n == 0) {
            d.why = std::string("no CUDA device: ") + (e != cudaSuccess ? cudaGetErrorString(e) : "count 0");
            cudaGetLastError();
            return;
        }
        cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);   // refused (harmlessly) when a context exists already
        cudaGetLastError();
        e = cudaFree(nullptr);
        if (e != cudaSuccess) {
            d.why = std::string("CUDA context: ") + cudaGetErrorString(e);
            cudaGetLastError();
            return;
        }
        d.ok = true;
    });
    return d;
}

// one host thread's stream and buffers (grown as needed, never shrunk)
struct TCtx {
    cudaStream_t s = nullptr;
    char* d = nullptr;
    size_t dcap = 0;
    char* h = nullptr;
    size_t hcap = 0;
    float* tex = nullptr;
    size_t texcap = 0;
    uint64_t tex_key = 0;
    cudaEvent_t e0 = nullptr, e1 = nullptr;       // the kernels' GPU time: after the H2D, after the last launch
    cudaEvent_t em = nullptr, ec = nullptr;       // solve_round: after the supports, after the candidates (its kernel time split)
    ~TCtx() {
        if (e0) cudaEventDestroy(e0);
        if (em) cudaEventDestroy(em);
        if (ec) cudaEventDestroy(ec);
        if (e1) cudaEventDestroy(e1);
        if (d) cudaFree(d);
        if (h) cudaFreeHost(h);
        if (tex) cudaFree(tex);
        if (s) cudaStreamDestroy(s);
    }
};
// one CUDA green context of n SMs (the driver API through dlopen, so nothing links libcuda); sms_out: the SMs it got
CUcontext make_green(int sms, const char* who, int* sms_out) {
    void* lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
    if (!lib) throw std::runtime_error(std::string(who) + ": no libcuda.so.1");
    auto sym = [&](const char* n) { void* p = dlsym(lib, n); if (!p) throw std::runtime_error(std::string(who) + ": no " + n); return p; };
    auto pInit = reinterpret_cast<CUresult (*)(unsigned)>(sym("cuInit"));
    auto pDev = reinterpret_cast<CUresult (*)(CUdevice*, int)>(sym("cuDeviceGet"));
    auto pRes = reinterpret_cast<CUresult (*)(CUdevice, CUdevResource*, CUdevResourceType)>(sym("cuDeviceGetDevResource"));
    auto pSplit = reinterpret_cast<CUresult (*)(CUdevResource*, unsigned*, const CUdevResource*, CUdevResource*, unsigned, unsigned)>(
        sym("cuDevSmResourceSplitByCount"));
    auto pDesc = reinterpret_cast<CUresult (*)(CUdevResourceDesc*, CUdevResource*, unsigned)>(sym("cuDevResourceGenerateDesc"));
    auto pGreen = reinterpret_cast<CUresult (*)(CUgreenCtx*, CUdevResourceDesc, CUdevice, unsigned)>(sym("cuGreenCtxCreate"));
    auto pFrom = reinterpret_cast<CUresult (*)(CUcontext*, CUgreenCtx)>(sym("cuCtxFromGreenCtx"));
    CUdevice d;
    CUdevResource all, part, rem;
    CUdevResourceDesc desc;
    CUgreenCtx g;
    CUcontext c;
    unsigned n = 1;
    if (pInit(0) || pDev(&d, 0) || pRes(d, &all, CU_DEV_RESOURCE_TYPE_SM) || pSplit(&part, &n, &all, &rem, 0, static_cast<unsigned>(sms)) ||
        pDesc(&desc, &part, 1) || pGreen(&g, desc, d, CU_GREEN_CTX_DEFAULT_STREAM) || pFrom(&c, g))
        throw std::runtime_error(std::string(who) + ": green context failed");
    std::fprintf(stderr, "gsc fast: green context, %u of %u SMs\n", part.sm.smCount, all.sm.smCount);
    if (sms_out) *sms_out = static_cast<int>(part.sm.smCount);
    return c;
}

void set_current(CUcontext ctx, const char* who) {
    static auto pSet = reinterpret_cast<CUresult (*)(CUcontext)>(dlsym(dlopen("libcuda.so.1", RTLD_NOW), "cuCtxSetCurrent"));
    if (!pSet || pSet(ctx)) throw std::runtime_error(std::string(who) + ": cuCtxSetCurrent failed");
}

// set_ref_sub (gsc::Options::fast_ref_sub, was GSC_FAST_REF_SUB): the refine's subset phase "stride,last"
std::atomic<int> g_ref_stride{1}, g_ref_last{2};

// set_green_sms (2026-11-11): the whole process's context, requested by the caller's parameter (ml_gsc_node gsc_green_sms:=,
// mode_probe / ml_gsc_bench --gsc-green-sms); made at the first green_bind()
std::mutex g_green_mu;
int g_green_req = 0, g_green_got = 0;
CUcontext g_green_ctx = nullptr;

}  // namespace

void set_green_sms(int n) {
    std::lock_guard<std::mutex> lk(g_green_mu);
    if (g_green_ctx && n != g_green_req) throw std::runtime_error("set_green_sms: the green context was already made with another SM count");
    g_green_req = std::max(0, n);
}

bool green_bind() {
    CUcontext ctx = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_green_mu);
        if (g_green_req <= 0) return false;
        if (!g_green_ctx) g_green_ctx = make_green(g_green_req, "gsc_green_sms", &g_green_got);
        ctx = g_green_ctx;
    }
    set_current(ctx, "gsc_green_sms");
    return true;
}

int green_sm_count() {
    std::lock_guard<std::mutex> lk(g_green_mu);
    return g_green_ctx ? g_green_got : 0;
}

namespace {



TCtx& tctx() {
    thread_local TCtx c;
    if (!c.s) {
        if (!dev().ok) throw std::runtime_error("gsc fast cuda: " + dev().why);
        green_bind();                             // set_green_sms's context (gsc::Options::green_sms; nothing when off)
        ck(cudaStreamCreateWithFlags(&c.s, cudaStreamNonBlocking), "stream");
        ck(cudaEventCreate(&c.e0), "event");
        ck(cudaEventCreate(&c.e1), "event");
        ck(cudaEventCreate(&c.em), "event");
        ck(cudaEventCreate(&c.ec), "event");
    }
    return c;
}
long long ev_ns(TCtx& c) {                        // after the stream sync
    float ms = 0.0f;
    return cudaEventElapsedTime(&ms, c.e0, c.e1) == cudaSuccess ? static_cast<long long>(ms * 1e6f) : 0;
}
void need(TCtx& c, size_t dbytes, size_t hbytes) {
    if (dbytes > c.dcap) {
        if (c.d) cudaFree(c.d);
        c.dcap = std::max(dbytes, c.dcap * 2);
        ck(cudaMalloc(&c.d, c.dcap), "cudaMalloc");
    }
    if (hbytes > c.hcap) {
        if (c.h) cudaFreeHost(c.h);
        c.hcap = std::max(hbytes, c.hcap * 2);
        ck(cudaMallocHost(&c.h, c.hcap), "cudaMallocHost");
    }
}

// a byte layout of named arrays (aligned to 256)
struct Lay {
    size_t n = 0;
    size_t add(size_t bytes) {
        const size_t o = n;
        n += (bytes + 255) & ~size_t(255);
        return o;
    }
};

// the problem's arrays packed: P 3n, m 2n, Ss 4n (floats), c0 n, c1 n (bytes)
struct PLay {
    size_t P, m, Ss, c0, c1;
};
PLay lay_prob(Lay& L, int n) {
    PLay p;
    p.P = L.add(sizeof(float) * 3 * n);
    p.m = L.add(sizeof(float) * 2 * n);
    p.Ss = L.add(sizeof(float) * 4 * n);
    p.c0 = L.add(n);
    p.c1 = L.add(n);
    return p;
}
void put_prob(char* h, const PLay& p, const Prob& pb) {
    std::memcpy(h + p.P, pb.P, sizeof(float) * 3 * pb.n);
    std::memcpy(h + p.m, pb.m, sizeof(float) * 2 * pb.n);
    std::memcpy(h + p.Ss, pb.Ss, sizeof(float) * 4 * pb.n);
    std::memcpy(h + p.c0, pb.c0, pb.n);
    std::memcpy(h + p.c1, pb.c1, pb.n);
}

struct DProb {
    int n;
    const float* P;
    const float* m;
    const float* Ss;
    const uint8_t* c0;
    const uint8_t* c1;
    float floor;
};
DProb dprob(char* d, const PLay& p, const Prob& pb) {
    return DProb{pb.n, reinterpret_cast<const float*>(d + p.P), reinterpret_cast<const float*>(d + p.m), reinterpret_cast<const float*>(d + p.Ss),
                 reinterpret_cast<const uint8_t*>(d + p.c0), reinterpret_cast<const uint8_t*>(d + p.c1), pb.floor};
}

// ------------------------------------------------------------------------------------------------ device helpers
// gsc_solver Problem::eval of one cell: d2, and (full) the residual, the 2 x 2 information and the camera point
__device__ __forceinline__ float cell_eval(const DProb& P, int q, const float* R, const float* t, bool full, float r[2], float W[4], float X[3],
                                           bool& bad) {
    const float p0 = P.P[3 * q], p1 = P.P[3 * q + 1], p2 = P.P[3 * q + 2];
    const float x0 = R[0] * p0 + R[1] * p1 + R[2] * p2 + t[0];
    const float x1 = R[3] * p0 + R[4] * p1 + R[5] * p2 + t[1];
    const float x2 = R[6] * p0 + R[7] * p1 + R[8] * p2 + t[2];
    bad = !(x2 >= 0.1f);
    const float Zs = bad ? 1.0f : x2;
    const float iz = 1.0f / Zs;
    const float x = x0 * iz, y = x1 * iz;
    const float r0 = x - P.m[2 * q], r1 = y - P.m[2 * q + 1];
    const int k0 = P.c0[q], k1 = P.c1[q];
    // R's columns k0, k1 by selects, not by a runtime index (an indexed R would live in local memory)
    const float r00 = k0 == 0 ? R[0] : (k0 == 1 ? R[1] : R[2]), r30 = k0 == 0 ? R[3] : (k0 == 1 ? R[4] : R[5]);
    const float r60 = k0 == 0 ? R[6] : (k0 == 1 ? R[7] : R[8]);
    const float r01 = k1 == 0 ? R[0] : (k1 == 1 ? R[1] : R[2]), r31 = k1 == 0 ? R[3] : (k1 == 1 ? R[4] : R[5]);
    const float r61 = k1 == 0 ? R[6] : (k1 == 1 ? R[7] : R[8]);
    const float a00 = (r00 - x * r60) * iz, a01 = (r01 - x * r61) * iz;
    const float a10 = (r30 - y * r60) * iz, a11 = (r31 - y * r61) * iz;
    const float* s = &P.Ss[4 * q];
    const float b00 = a00 * s[0] + a01 * s[2], b01 = a00 * s[1] + a01 * s[3];
    const float b10 = a10 * s[0] + a11 * s[2], b11 = a10 * s[1] + a11 * s[3];
    const float S00 = b00 * a00 + b01 * a01 + P.floor, S01 = b00 * a10 + b01 * a11;
    const float S10 = b10 * a00 + b11 * a01, S11 = b10 * a10 + b11 * a11 + P.floor;
    const float det = S00 * S11 - S01 * S10;
    const float id = 1.0f / det;
    const float w00 = S11 * id, w01 = -S01 * id, w10 = -S10 * id, w11 = S00 * id;
    float dd = r0 * (w00 * r0 + w01 * r1) + r1 * (w10 * r0 + w11 * r1);
    // FP32 at a grazing / near-camera pose can lose the 2 x 2 covariance's positive definiteness: such a cell is 'bad' (d2 1e6)
    if (!(det > 0.0f) || !(dd >= 0.0f) || !isfinite(dd)) bad = true;
    if (bad) dd = 1e6f;
    if (full) {
        r[0] = r0;
        r[1] = r1;
        W[0] = w00; W[1] = w01; W[2] = w10; W[3] = w11;
        X[0] = x0; X[1] = x1; X[2] = x2;
    }
    return dd;
}

template <int K>
__device__ __forceinline__ void block_sum(float* v, float* sh) {   // v[K] per thread -> sh[0..K) the block's sums (all threads see them)
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
#pragma unroll
    for (int k = 0; k < K; ++k) {
        float x = v[k];
        for (int o = 16; o > 0; o >>= 1) x += __shfl_down_sync(0xffffffffu, x, o);
        if (lane == 0) sh[wid * K + k] = x;
    }
    __syncthreads();
    if (threadIdx.x < K) {
        float x = 0.0f;
        for (int w = 0; w < NT / 32; ++w) x += sh[w * K + threadIdx.x];
        sh[NT / 32 * K + threadIdx.x] = x;
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < K; ++k) v[k] = sh[NT / 32 * K + k];
    __syncthreads();
}

// The refine's reduction (lever 3, 2026-11-10): v[30] per thread -> tot[0..30) the block's sums, in shared memory only (no broadcast
// back to the threads). The warp step is the transposed butterfly: every xor step halves the values a lane carries, 31 shuffles a
// warp instead of block_sum's 150, and lane l ends with value l's warp sum. It pairs the same lanes in the same order as block_sum's
// shuffle-down tree (x + y == y + x exactly), and the warps are added in the same order, so the sums are bit-identical. Two syncs;
// tot is safe to read after it returns. sh: NT / 32 * 30 floats.
// One butterfly step: lanes with bit H set keep the upper half of their H + H values, the others the lower half. Templated so every
// index is a constant, and bitwise selects: a ternary on the lane bit, or a loop the compiler leaves rolled, compiles to a runtime
// index into a[], i.e. the array in local memory (seen in SASS).
template <int H>
__device__ __forceinline__ void bfly_step(float* a, int lane) {
    const int up = (lane & H) ? -1 : 0;
#pragma unroll
    for (int k = 0; k < H; ++k) {
        const int lo = __float_as_int(a[k]), hi = __float_as_int(a[k + H]);
        const float keep = __int_as_float((hi & up) | (lo & ~up));
        const float send = __int_as_float((lo & up) | (hi & ~up));
        a[k] = keep + __shfl_xor_sync(0xffffffffu, send, H);
    }
}
__device__ __forceinline__ void block_sum30_to(float* v, float* sh, float* tot) {
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    float a[32];
#pragma unroll
    for (int k = 0; k < 30; ++k) a[k] = v[k];
    a[30] = 0.0f;
    a[31] = 0.0f;
    bfly_step<16>(a, lane);
    bfly_step<8>(a, lane);
    bfly_step<4>(a, lane);
    bfly_step<2>(a, lane);
    bfly_step<1>(a, lane);
    if (lane < 30) sh[wid * 30 + lane] = a[0];
    __syncthreads();
    if (threadIdx.x < 30) {
        float x = 0.0f;
        for (int w = 0; w < NT / 32; ++w) x += sh[w * 30 + threadIdx.x];
        tot[threadIdx.x] = x;
    }
    __syncthreads();
}

__device__ void so3_exp_f(const float w[3], float Rk[9]) {
    const float th = sqrtf(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
    if (th < 1e-12f) {
#pragma unroll
        for (int a = 0; a < 9; ++a) Rk[a] = (a % 4 == 0) ? 1.0f : 0.0f;
        return;
    }
    const float kx = w[0] / th, ky = w[1] / th, kz = w[2] / th;
    const float s = sinf(th), sh = sinf(0.5f * th), c1 = 2.0f * sh * sh;      // 1 - cos
    const float K[9] = {0, -kz, ky, kz, 0, -kx, -ky, kx, 0};
    float K2[9];
#pragma unroll
    for (int a = 0; a < 3; ++a)
#pragma unroll
        for (int b = 0; b < 3; ++b) K2[3 * a + b] = K[3 * a] * K[b] + K[3 * a + 1] * K[3 + b] + K[3 * a + 2] * K[6 + b];
#pragma unroll
    for (int a = 0; a < 9; ++a) Rk[a] = ((a % 4 == 0) ? 1.0f : 0.0f) + s * K[a] + c1 * K2[a];
}

__device__ __forceinline__ float msac_term(float d2) {
    const float v = 1.0f - d2 / CHI2;
    return v > 0.0f ? v : 0.0f;                 // NaN -> 0
}

// ------------------------------------------------------------------------------------------------ IPPE (one thread a pick)
__device__ bool solve_lin(float* A, int n, int ld, float* x) {   // A: n x (n+1) augmented, row stride ld; partial pivoting
    for (int c = 0; c < n; ++c) {
        int p = c;
        float best = fabsf(A[c * ld + c]);
        for (int r = c + 1; r < n; ++r)
            if (fabsf(A[r * ld + c]) > best) { best = fabsf(A[r * ld + c]); p = r; }
        if (!(best > 1e-20f)) return false;
        if (p != c)
            for (int k = c; k <= n; ++k) { const float tmp = A[c * ld + k]; A[c * ld + k] = A[p * ld + k]; A[p * ld + k] = tmp; }
        const float iv = 1.0f / A[c * ld + c];
        for (int r = c + 1; r < n; ++r) {
            const float f = A[r * ld + c] * iv;
            if (f == 0.0f) continue;
            for (int k = c; k <= n; ++k) A[r * ld + k] -= f * A[c * ld + k];
        }
    }
    for (int r = n - 1; r >= 0; --r) {
        float s = A[r * ld + n];
        for (int k = r + 1; k < n; ++k) s -= A[r * ld + k] * x[k];
        x[r] = s / A[r * ld + r];
    }
    return true;
}

__global__ void k_ippe(DProb P, int npick, const int* picks, float* R9, float* t3, uint8_t* ok) {
    const int ip = blockIdx.x * blockDim.x + threadIdx.x;
    if (ip >= npick) return;
    for (int s = 0; s < 2; ++s) ok[2 * ip + s] = 0;
    int id[4];
    for (int k = 0; k < 4; ++k) id[k] = picks[4 * ip + k];
    for (int a = 0; a < 4; ++a)
        for (int b = a + 1; b < 4; ++b)
            if (id[a] == id[b]) return;
    float ox[4], oy[4], u[4], v[4], z0 = 0, cx = 0, cy = 0;
    for (int k = 0; k < 4; ++k) {
        ox[k] = P.P[3 * id[k]];
        oy[k] = P.P[3 * id[k] + 1];
        z0 += P.P[3 * id[k] + 2];
        u[k] = P.m[2 * id[k]];
        v[k] = P.m[2 * id[k] + 1];
        cx += ox[k];
        cy += oy[k];
    }
    z0 *= 0.25f;
    cx *= 0.25f;
    cy *= 0.25f;
    float sc = 0;
    for (int k = 0; k < 4; ++k) {
        ox[k] -= cx;
        oy[k] -= cy;
        sc += ox[k] * ox[k] + oy[k] * oy[k];
    }
    sc = sqrtf(sc * 0.25f);
    if (!(sc > 1e-6f)) return;
    const float is = 1.0f / sc;
    // DLT with h22 = 1 on the scaled object points: (xn, yn, 1) -> (u, v, 1)
    float A[8 * 9];
    for (int k = 0; k < 4; ++k) {
        const float xn = ox[k] * is, yn = oy[k] * is;
        float* r0 = &A[(2 * k) * 9];
        float* r1 = &A[(2 * k + 1) * 9];
        r0[0] = xn; r0[1] = yn; r0[2] = 1; r0[3] = 0; r0[4] = 0; r0[5] = 0; r0[6] = -u[k] * xn; r0[7] = -u[k] * yn; r0[8] = u[k];
        r1[0] = 0; r1[1] = 0; r1[2] = 0; r1[3] = xn; r1[4] = yn; r1[5] = 1; r1[6] = -v[k] * xn; r1[7] = -v[k] * yn; r1[8] = v[k];
    }
    float h[8];
    if (!solve_lin(A, 8, 9, h)) return;
    // homography on the centred (unscaled) object coordinates: columns 0, 1 divided by sc
    const float H00 = h[0] * is, H01 = h[1] * is, H02 = h[2];
    const float H10 = h[3] * is, H11 = h[4] * is, H12 = h[5];
    const float H20 = h[6] * is, H21 = h[7] * is;
    const float j00 = H00 - H20 * H02, j01 = H01 - H21 * H02, j10 = H10 - H20 * H12, j11 = H11 - H21 * H12;
    const float p = H02, q = H12;
    // Rv: the rotation taking e3 onto (p, q, 1) / |.|
    float Rv[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    const float pq = sqrtf(p * p + q * q);
    if (pq > 1e-9f) {
        const float nv = sqrtf(p * p + q * q + 1.0f);
        const float w[3] = {-q / pq * atan2f(pq, 1.0f), p / pq * atan2f(pq, 1.0f), 0.0f};
        so3_exp_f(w, Rv);
        (void)nv;
    }
    const float b00 = Rv[0] - p * Rv[6], b01 = Rv[1] - p * Rv[7], b10 = Rv[3] - q * Rv[6], b11 = Rv[4] - q * Rv[7];
    const float dt = b00 * b11 - b01 * b10;
    if (!(fabsf(dt) > 1e-12f)) return;
    const float idt = 1.0f / dt;
    const float bi00 = b11 * idt, bi01 = -b01 * idt, bi10 = -b10 * idt, bi11 = b00 * idt;
    const float a00 = bi00 * j00 + bi01 * j10, a01 = bi00 * j01 + bi01 * j11, a10 = bi10 * j00 + bi11 * j10, a11 = bi10 * j01 + bi11 * j11;
    const float aa = a00 * a00 + a01 * a01, ab = a00 * a10 + a01 * a11, cc = a10 * a10 + a11 * a11;
    const float gam = sqrtf(0.5f * (aa + cc + sqrtf((aa - cc) * (aa - cc) + 4.0f * ab * ab)));
    if (!(gam > 1e-9f)) return;
    const float r00 = a00 / gam, r01 = a01 / gam, r10 = a10 / gam, r11 = a11 / gam;
    float bb0 = sqrtf(fmaxf(0.0f, 1.0f - r00 * r00 - r10 * r10));
    float bb1 = sqrtf(fmaxf(0.0f, 1.0f - r01 * r01 - r11 * r11));
    if (-(r00 * r01 + r10 * r11) < 0.0f) bb1 = -bb1;
    float su = 0, sv = 0, suv = 0;
    for (int k = 0; k < 4; ++k) { su += u[k]; sv += v[k]; suv += u[k] * u[k] + v[k] * v[k]; }
    for (int s = 0; s < 2; ++s) {
        const float sg = s == 0 ? 1.0f : -1.0f;
        const float c0[3] = {r00, r10, sg * bb0}, c1[3] = {r01, r11, sg * bb1};
        const float c2[3] = {c0[1] * c1[2] - c0[2] * c1[1], c0[2] * c1[0] - c0[0] * c1[2], c0[0] * c1[1] - c0[1] * c1[0]};
        float R[9];
        for (int a = 0; a < 3; ++a) {
            R[3 * a + 0] = Rv[3 * a] * c0[0] + Rv[3 * a + 1] * c0[1] + Rv[3 * a + 2] * c0[2];
            R[3 * a + 1] = Rv[3 * a] * c1[0] + Rv[3 * a + 1] * c1[1] + Rv[3 * a + 2] * c1[2];
            R[3 * a + 2] = Rv[3 * a] * c2[0] + Rv[3 * a + 1] * c2[1] + Rv[3 * a + 2] * c2[2];
        }
        // the translation by least squares on the four points (centred coordinates)
        float bx = 0, by = 0, bz = 0;
        for (int k = 0; k < 4; ++k) {
            const float q0 = R[0] * ox[k] + R[1] * oy[k], q1 = R[3] * ox[k] + R[4] * oy[k], q2 = R[6] * ox[k] + R[7] * oy[k];
            const float ex = u[k] * q2 - q0, ey = v[k] * q2 - q1;
            bx += ex;
            by += ey;
            bz += -u[k] * ex - v[k] * ey;
        }
        float M[3 * 4] = {4, 0, -su, bx, 0, 4, -sv, by, -su, -sv, suv, bz};
        float tc[3];
        if (!solve_lin(M, 3, 4, tc)) continue;
        // back to the object's own origin: t = tc - R (cx, cy, 0), then the pick's mean depth along R's normal (gsc_solver.ransac)
        float t[3];
        for (int a = 0; a < 3; ++a) t[a] = tc[a] - (R[3 * a] * cx + R[3 * a + 1] * cy) - z0 * R[3 * a + 2];
        bool fin = true;
        for (int a = 0; a < 9; ++a) fin = fin && isfinite(R[a]);
        for (int a = 0; a < 3; ++a) fin = fin && isfinite(t[a]);
        if (!fin) continue;
        for (int a = 0; a < 9; ++a) R9[9 * (2 * ip + s) + a] = R[a];
        for (int a = 0; a < 3; ++a) t3[3 * (2 * ip + s) + a] = t[a];
        ok[2 * ip + s] = 1;
    }
}

// ------------------------------------------------------------------------------------------------ MSAC supports (one block a pose)
// list (may be null): block b scores hypothesis list[b] (the preemptive top), else hypothesis b
__global__ void k_sup(DProb P, const float* R9, const float* t3, const uint8_t* ok, const int* list, float* sup) {
    __shared__ float sh[NT / 32 + 1];
    __shared__ float Rs[12];
    const int h = list ? list[blockIdx.x] : blockIdx.x;
    if (ok && !ok[h]) {
        if (threadIdx.x == 0) sup[h] = 0.0f;
        return;
    }
    if (threadIdx.x < 9) Rs[threadIdx.x] = R9[9 * h + threadIdx.x];
    else if (threadIdx.x < 12) Rs[threadIdx.x] = t3[3 * h + threadIdx.x - 9];
    __syncthreads();
    float acc = 0.0f;
    float r[2], W[4], X[3];
    bool bad;
    for (int q = threadIdx.x; q < P.n; q += NT) acc += msac_term(cell_eval(P, q, Rs, Rs + 9, false, r, W, X, bad));
    float v[1] = {acc};
    block_sum<1>(v, sh);
    if (threadIdx.x == 0) sup[h] = isfinite(v[0]) ? v[0] : 0.0f;
}

// ------------------------------------------------------------------------------------------------ preemptive supports (Nister 2003)
// Every hypothesis is first scored on every stride-th cell (q = 0, s, 2s, ...; one WARP a hypothesis, NT / 32 a block), scaled by
// n / (cells scored); only the best `top` of those get the full support (k_sup over the list k_top writes). The candidates of the
// refines are read off the full supports, so the subset only decides which hypotheses are worth a full support.
constexpr int PW = NT / 32;
__global__ void k_sup_pre(DProb P, int nh, const float* R9, const float* t3, const uint8_t* ok, int stride, float scale, float* pre) {
    const int lane = threadIdx.x & 31;
    const int h = blockIdx.x * PW + (threadIdx.x >> 5);
    if (h >= nh) return;                                      // warp-uniform
    if (ok && !ok[h]) {
        if (lane == 0) pre[h] = -1.0f;                        // below every scored hypothesis (scores are >= 0)
        return;
    }
    float R[9], t[3];
#pragma unroll
    for (int a = 0; a < 9; ++a) R[a] = R9[9 * h + a];
#pragma unroll
    for (int a = 0; a < 3; ++a) t[a] = t3[3 * h + a];
    float acc = 0.0f, r[2], W[4], X[3];
    bool bad;
    for (int q = lane * stride; q < P.n; q += 32 * stride) acc += msac_term(cell_eval(P, q, R, t, false, r, W, X, bad));
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if (lane == 0) pre[h] = isfinite(acc) ? acc * scale : 0.0f;
}

// one block: a bitonic sort of the P (a power of two >= nh) scores in shared memory, best first (higher score, ties to the lower index:
// a strict order); list[0..top) = the best top. (A rank count over all pairs, nh^2 compares, cost more than the supports it saved.)
// Block b sorts the segment pre[b nh, (b + 1) nh) and writes its best into list[b top, (b + 1) top) as indices into pre.
__global__ void k_top(const float* pre, int nh, int P, int top, int* list) {
    extern __shared__ float sm[];
    float* key = sm;
    int* id = reinterpret_cast<int*>(sm + P);
    pre += static_cast<size_t>(blockIdx.x) * nh;
    list += static_cast<size_t>(blockIdx.x) * top;
    for (int i = threadIdx.x; i < P; i += blockDim.x) {
        key[i] = i < nh ? pre[i] : -INFINITY;
        id[i] = i;
    }
    __syncthreads();
    for (int k = 2; k <= P; k <<= 1)
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = threadIdx.x; i < P; i += blockDim.x) {
                const int l = i ^ j;
                if (l <= i) continue;
                const float ki = key[i], kl = key[l];
                const int ii = id[i], il = id[l];
                const bool ib = ki > kl || (ki == kl && ii < il);
                if (((i & k) == 0) != ib) {           // best-first segments where (i & k) == 0, worst-first elsewhere
                    key[i] = kl; key[l] = ki;
                    id[i] = il; id[l] = ii;
                }
            }
            __syncthreads();
        }
    for (int i = threadIdx.x; i < top; i += blockDim.x) list[i] = id[i] + blockIdx.x * nh;
}

// ------------------------------------------------------------------------------------------------ refine candidates (solve_round)
// gsc_fast_path.cpp distinct_pose in FP32: the centres more than 10 cm apart, or the rotations more than 3 deg (cos 3 deg = 0.99862953)
__device__ __forceinline__ bool distinct_f(const float* R1, const float* t1, const float* p2) {
    const float d0 = t1[0] - p2[9], d1 = t1[1] - p2[10], d2 = t1[2] - p2[11];
    if (d0 * d0 + d1 * d1 + d2 * d2 > 0.01f) return true;
    float tr = 0.0f;
#pragma unroll
    for (int a = 0; a < 9; ++a) tr += R1[a] * p2[a];
    return (tr - 1.0f) * 0.5f < 0.99862953f;
}

// One warp: solve_fast's refine candidates on the device, so the refines follow the supports without a host round trip (2026-11-10).
// The host orders the kept poses (ok) fully supported first, then by support (higher first), and takes greedily each one distinct
// (distinct_f, FP32 here) from every earlier candidate, at most cmax (<= kMaxCand). The pool here is the fully supported poses only:
// the preemptive top (list[0..top), top <= kCandPool) or, without preemption, every pose (nh <= kCandPool). Sorted by a warp bitonic
// in registers (two poses a lane; ties to the lower slot), then the greedy pass 32 positions at a time, one ballot a candidate.
// cand[0..cmax) = their slots, then -1; where the pool ran out before cmax with subset-estimated poses left (the host goes on into
// those), cand[0] = -2 and no candidate (the host refines its own). Measured (clock64, laptop): this kernel 13 k cycles a call (the
// sort 5.8 k); a block-wide bitonic sort of all 512 poses had cost 23 k, an argmax-and-rule-out pass a candidate 41 k. The call saves
// one round trip (30-60 us on the Orin), and 13 k cycles are 32 us at 408 MHz: this kernel has to stay small.
// The host recomputes its own candidates (np_argsort, FP64 distances) and refines those wherever a start differs (a tie in support,
// a distance at a threshold, the pool), so the solve's output is the two-call path's by construction.
__device__ __forceinline__ bool kc_better(int ca, float ka, int ia, int cb, float kb, int ib) {
    return ca > cb || (ca == cb && (ka > kb || (ka == kb && ia < ib)));
}
__global__ void k_cands(int nh, const float* R9, const float* t3, const uint8_t* ok, const float* sup, const int* list, int top, int cmax,
                        int* cand) {
    __shared__ float pc[kMaxCand][12];            // the candidates' poses
    const int lane = threadIdx.x;
    const int m = list ? top : nh;                // the pool, <= 64
    int cl[2], id[2];
    float ky[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int e = lane + 32 * r;
        const int h = e < m ? (list ? list[e] : e) : 0x7fffffff;
        const bool kept = e < m && ok[h];
        cl[r] = kept ? 1 : 0;
        ky[r] = kept ? sup[h] : -INFINITY;
        id[r] = h;
    }
    // bitonic, best first: position e = lane + 32 r
#pragma unroll
    for (int k = 2; k <= 64; k <<= 1)
#pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            if (j == 32) {                            // k = 64: (lane, 0) against (lane, 1); the lower position takes the better
                if (kc_better(cl[1], ky[1], id[1], cl[0], ky[0], id[0])) {
                    const int c0 = cl[0], i0 = id[0];
                    const float k0 = ky[0];
                    cl[0] = cl[1]; ky[0] = ky[1]; id[0] = id[1];
                    cl[1] = c0; ky[1] = k0; id[1] = i0;
                }
                continue;
            }
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int e = lane + 32 * r, p = e ^ j;
                const int oc = __shfl_xor_sync(0xffffffffu, cl[r], j), oi = __shfl_xor_sync(0xffffffffu, id[r], j);
                const float ok_ = __shfl_xor_sync(0xffffffffu, ky[r], j);
                const bool lower = e < p, want = ((e < p ? e : p) & k) == 0;     // want: the lower position takes the better
                const bool mine = kc_better(cl[r], ky[r], id[r], oc, ok_, oi);
                if (!((lower == want) ? mine : !mine)) { cl[r] = oc; ky[r] = ok_; id[r] = oi; }
            }
        }
    float ps[2][12];
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int a = 0; a < 12; ++a) ps[r][a] = cl[r] ? (a < 9 ? R9[9 * id[r] + a] : t3[3 * id[r] + a - 9]) : 0.0f;
    int nc = 0;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        bool live = cl[r] != 0;
        for (int c = 0; c < nc && live; ++c)
            if (!distinct_f(ps[r], ps[r] + 9, pc[c])) live = false;
        unsigned msk = __ballot_sync(0xffffffffu, live);
        while (msk && nc < cmax) {
            const int l = __ffs(msk) - 1;         // the earliest live position: the next candidate
            if (lane == l) {
#pragma unroll
                for (int a = 0; a < 12; ++a) pc[nc][a] = ps[r][a];
                cand[nc] = id[r];
                live = false;
            }
            __syncwarp();
            if (live && !distinct_f(ps[r], ps[r] + 9, pc[nc])) live = false;
            ++nc;
            msk = __ballot_sync(0xffffffffu, live);
        }
    }
    // the pool ran out with subset-estimated poses left: no candidate at all (cand[0] = -2), so no refine is spent on a set the host
    // replaces anyway (10 % of the preemptive solves on 0200)
    const bool gave_up = list && nc < cmax;
    __syncwarp();
    for (int i = lane; i < cmax; i += 32)
        if (gave_up || i >= nc) cand[i] = gave_up && i == 0 ? -2 : -1;
}

// ------------------------------------------------------------------------------------------------ LM refines (one block a refine)
// One block a refine. One WARP a refine was tried (2026-11-09) and measured slower: 3.0 against 2.0 ms of refine kernels a picture
// on 0200, because with up to 1500 cells a lane's share of each pass is the critical path. What made the block kernel faster (2.6 ->
// 2.0 ms) is keeping the 6 x 6 solve and the column picks in registers (fully unrolled loops; selects instead of R[k] with a runtime k).
// thread 0: the damped 6 x 6 system (Jacobi-scaled Cholesky), step = -A^-1 g; false = not positive definite
// Hp: the upper triangle packed row by row (the refine pass's acc[0..21) order), read in place (2026-11-10: no 6 x 6 copy an iteration)
__host__ __device__ constexpr int hpk(int i, int j) { return i <= j ? 6 * i - i * (i - 1) / 2 + (j - i) : 6 * j - j * (j - 1) / 2 + (i - j); }
__device__ bool solve6(const float* Hp, const float* g, float lam, float* step) {
    // every loop fully unrolled: A, d, y stay in registers (a runtime-indexed array would live in local memory)
    float A[36], d[6], il[6];
    bool ok = true;
#pragma unroll
    for (int i = 0; i < 6; ++i) {
        d[i] = Hp[hpk(i, i)] + lam * (Hp[hpk(i, i)] + 1e-12f);
        ok = ok && d[i] > 0.0f;
        d[i] = rsqrtf(d[i]);
    }
    if (!ok) return false;
#pragma unroll
    for (int i = 0; i < 6; ++i)
#pragma unroll
        for (int j = 0; j < 6; ++j) A[6 * i + j] = (i == j ? Hp[hpk(i, i)] + lam * (Hp[hpk(i, i)] + 1e-12f) : Hp[hpk(i, j)]) * d[i] * d[j];
#pragma unroll
    for (int j = 0; j < 6; ++j) {                 // Cholesky, lower, in place
        float s = A[7 * j];
#pragma unroll
        for (int k = 0; k < j; ++k) s -= A[6 * j + k] * A[6 * j + k];
        ok = ok && s > 1e-12f;
        const float l = sqrtf(fmaxf(s, 1e-12f));
        A[7 * j] = l;
        il[j] = 1.0f / l;
#pragma unroll
        for (int i = j + 1; i < 6; ++i) {
            float x = A[6 * i + j];
#pragma unroll
            for (int k = 0; k < j; ++k) x -= A[6 * i + k] * A[6 * j + k];
            A[6 * i + j] = x * il[j];
        }
    }
    if (!ok) return false;
    float y[6];
#pragma unroll
    for (int i = 0; i < 6; ++i) {
        float s = -g[i] * d[i];
#pragma unroll
        for (int k = 0; k < i; ++k) s -= A[6 * i + k] * y[k];
        y[i] = s * il[i];
    }
#pragma unroll
    for (int i = 5; i >= 0; --i) {
        float s = y[i];
#pragma unroll
        for (int k = i + 1; k < 6; ++k) s -= A[6 * k + i] * step[k];
        step[i] = s * il[i];
    }
#pragma unroll
    for (int i = 0; i < 6; ++i) step[i] *= d[i];
    return true;
}

// one cell's weighted normal-equation terms in the gate-origin parameterization: X = R P + t, dX/dw = w x (X - t), dX/dt = I
__device__ __forceinline__ void cell_normal(const float* X, const float* t, const float r[2], const float W[4], float w, float* acc) {
    const float Z = X[2], iz = 1.0f / Z;
    const float x = X[0] * iz, y = X[1] * iz;
    const float q0 = X[0] - t[0], q1 = X[1] - t[1], q2 = X[2] - t[2];
    // dX/d(w0, w1, w2, t0, t1, t2) columns: (0, -q2, q1), (q2, 0, -q0), (-q1, q0, 0), e0, e1, e2
    const float dX0[6] = {0.0f, q2, -q1, 1.0f, 0.0f, 0.0f};
    const float dX1[6] = {-q2, 0.0f, q0, 0.0f, 1.0f, 0.0f};
    const float dX2[6] = {q1, -q0, 0.0f, 0.0f, 0.0f, 1.0f};
    float J0[6], J1[6];
#pragma unroll
    for (int c = 0; c < 6; ++c) {
        J0[c] = iz * dX0[c] - x * iz * dX2[c];
        J1[c] = iz * dX1[c] - y * iz * dX2[c];
    }
    float JW0[6], JW1[6];
#pragma unroll
    for (int i = 0; i < 6; ++i) {
        JW0[i] = (J0[i] * W[0] + J1[i] * W[2]) * w;
        JW1[i] = (J0[i] * W[1] + J1[i] * W[3]) * w;
    }
    int k = 0;
#pragma unroll
    for (int i = 0; i < 6; ++i)
#pragma unroll
        for (int j = i; j < 6; ++j) acc[k++] += JW0[i] * J0[j] + JW1[i] * J1[j];
#pragma unroll
    for (int i = 0; i < 6; ++i) acc[21 + i] += JW0[i] * r[0] + JW1[i] * r[1];
}

// One pass over the cells at a pose: its Cauchy cost, the weighted normal equations (H upper triangle 0..20, g 21..26), cost 27,
// MSAC support 28, inliers 29; d2 (may be null) every cell's d2 there.
// `s` > 1: every s-th cell only (the subset phase of the refine; d2 is then null).
__device__ __forceinline__ void refine_pass(const DProb& P, const float* R, const float* t, float c2, float* acc, float* d2, int s = 1) {
    float r[2], W[4], X[3];
    bool bad;
#pragma unroll
    for (int k = 0; k < 30; ++k) acc[k] = 0.0f;
    for (int q = threadIdx.x * s; q < P.n; q += NT * s) {
        const float dd = cell_eval(P, q, R, t, true, r, W, X, bad);
        if (d2) d2[q] = dd;
        acc[27] += c2 * log1pf(dd / c2);
        acc[28] += msac_term(dd);
        acc[29] += dd < CHI2 ? 1.0f : 0.0f;
        if (!bad) cell_normal(X, t, r, W, 1.0f / (1.0f + dd / c2), acc);
    }
}

// The fused LM (2026-11-09): each trial pose gets ONE pass (refine_pass) that gives its cost and, when the trial is accepted, the
// next iteration's normal equations, the support, the inliers and d2 there. The earlier kernel ran a linearization pass at the
// current pose every iteration, a cost-only pass a trial, and a final pass at the end; the sums are the same sums at the same poses
// (the accepted trial's pose IS the next current pose), so the result is the same, with one pass a trial plus one at the start.
// d2 is double-buffered (d2out and d2scr): a rejected trial writes the other slab; the end copies the current slab to d2out.
//
// The subset phase (lever 3, 2026-11-10; `sub` > 1, `last` >= 1): the iterations run on every sub-th cell until they converge or
// iters - last of them are spent, then the refine switches to every cell (one pass at the current pose) for at most `last` more
// iterations; the outputs (sums, support, inliers, d2, the covariance's H) always come from full-set passes. sub <= 1, or a problem
// with fewer than kRefMinSub cells in its subset: every iteration on every cell, as before (byte-identical).
constexpr int kRefMinSub = 64;
//
// The trial chain (lever 3, 2026-11-10). Timed inside the kernel at 8 SMs (clock64, thread 0, 0200): a trial was 51 % cells, 23 %
// block_sum<30> (150 shuffles a warp, 30 serial lane-0 stores, a broadcast back to every thread, 3 syncs), 22 % thread 0's solve,
// 3 % the accept and its sync; an iteration also copied the sums into a 6 x 6 matrix behind one more sync. Now:
// - the sums go to shared memory only (block_sum30_to: 31 shuffles a warp, every lane stores one, 2 syncs);
// - the sums are double-buffered (cb[ci]) and the poses live in 5 slots (ps[pi] the current one): a trial's sums land in cb[ci ^ 1]
//   and its pose in its own slot, so an accepted trial is an index change that every thread decides alike from the same shared sums,
//   with no sync and no copy;
// - the damped solves come in batches: up to 4 trials' (lambda x 1, 10, 100, 1000) at once, one a warp, so only the first trial of
//   an iteration (and the 5th) waits for a solve;
// - lambda, the slab and the accept flag live in registers (every thread runs the same arithmetic on the same shared values);
// - solve6 reads the packed sums in place.
// Same sums, same order, same decisions: the outputs are bit-identical to the kernel before.
// sel (may be null): block b starts from pose sel[b] (solve_round's candidates; sel[b] < 0: no candidate, the block exits), else from
// pose b. Either way block b writes out[b] and slab b of d2out.
__global__ void k_refine(DProb P, const float* R9, const float* t3, int iters, float c2, RefOut* out, float* d2out, float* d2scr, int sub,
                         int last, const int* sel) {
    __shared__ float sh[NT / 32 * 30];
    __shared__ float cb[2][30], ps[5][12], st[4][6];
    __shared__ int s_ok[4], s_flags;
    const int b = blockIdx.x;
    const int h0 = sel ? sel[b] : b;
    if (h0 < 0) return;                           // block-uniform
    float* slab[2] = {d2out ? d2out + static_cast<size_t>(b) * P.n : nullptr, d2scr ? d2scr + static_cast<size_t>(b) * P.n : nullptr};
    int ci = 0, pi = 0, sl = 0;                   // the current sums, the current pose, the current d2 slab
    float lam = 1e-3f;                            // every thread keeps the same lambda (the same updates on the same values)
    if (threadIdx.x < 12) ps[0][threadIdx.x] = threadIdx.x < 9 ? R9[9 * h0 + threadIdx.x] : t3[3 * h0 + threadIdx.x - 9];
    if (threadIdx.x == 0) s_flags = 0;
    __syncthreads();
    // the phase: s = the cell stride (1: every cell); budget = the iterations this phase may run
    int s = (sub > 1 && last >= 1 && (P.n + sub - 1) / sub >= kRefMinSub) ? sub : 1;
    int budget = s > 1 ? max(iters - last, 0) : iters;
    float acc[30];
    refine_pass(P, ps[0], ps[0] + 9, c2, acc, s == 1 ? slab[0] : nullptr, s);
    block_sum30_to(acc, sh, cb[0]);
    int it_done = 0, it_phase = 0;
    while (true) {
        if (it_phase >= budget) {                 // the phase's budget spent
            if (s == 1) break;
            s = 1;                                // the subset phase ends: one full pass at the current pose
            budget = last;
            it_phase = 0;
            refine_pass(P, ps[pi], ps[pi] + 9, c2, acc, slab[0], 1);
            block_sum30_to(acc, sh, cb[ci ^ 1]);
            ci ^= 1;
            sl = 0;
            continue;
        }
        ++it_done;
        ++it_phase;
        bool accepted = false, small = false;
        const float* cur = cb[ci];
        for (int tr = 0; tr < 6; ++tr) {
            const int w = tr & 3;                 // the trial's slot in its batch (trials 0-3, then 4-5)
            if (w == 0) {
                // a batch of damped solves at once: lane 0 of warp v solves at lambda x 10^v (by repeated x 10: the lambda the loop
                // has after v rejections, bit for bit), into pose slot (pi + 1 + v) % 5. The other warps idle during thread 0's solve
                // anyway, so a rejected trial no longer waits for a solve.
                const int v = threadIdx.x >> 5;
                if ((threadIdx.x & 31) == 0 && tr + v < 6) {
                    float lv = lam;
                    for (int u = 0; u < v; ++u) lv *= 10.0f;
                    float* sv = st[v];
                    if (!solve6(cur, cur + 21, lv, sv)) {
                        s_ok[v] = 0;
                    } else {
                        const float* Rc = ps[pi];
                        float* p1 = ps[(pi + 1 + v) % 5];
                        float Rk[9];
                        so3_exp_f(sv, Rk);
                        for (int a = 0; a < 3; ++a)
                            for (int c = 0; c < 3; ++c) p1[3 * a + c] = Rk[3 * a] * Rc[c] + Rk[3 * a + 1] * Rc[3 + c] + Rk[3 * a + 2] * Rc[6 + c];
                        for (int a = 0; a < 3; ++a) p1[9 + a] = Rc[9 + a] + sv[3 + a];
                        s_ok[v] = 1;
                    }
                }
                __syncthreads();
            }
            if (!s_ok[w]) {                       // the damped system at this trial's lambda is not positive definite
                if (threadIdx.x == 0) s_flags |= F_SINGULAR;
                break;
            }
            float sn = 0;
            for (int i = 0; i < 6; ++i) sn += st[w][i] * st[w][i];
            small = sqrtf(sn) < 1e-6f;
            const int other = 1 - sl, pt = (pi + 1 + w) % 5;
            refine_pass(P, ps[pt], ps[pt] + 9, c2, acc, s == 1 ? slab[other] : nullptr, s);
            block_sum30_to(acc, sh, cb[ci ^ 1]);
            if (cb[ci ^ 1][27] <= cur[27]) {      // every thread, the same shared values: the same decision
                lam = fmaxf(lam / 3.0f, 1e-7f);
                ci ^= 1;
                pi = pt;
                if (s == 1) sl = other;
                accepted = true;
                break;
            }
            lam *= 10.0f;
        }
        if (!accepted || small) {                 // no accepted trial (6 rejected, or singular), or converged
            if (s == 1) break;
            budget = 0;                           // the subset phase converged (or stalled): on to the full set
        }
    }
    // the end: the current pose's sums (from its own pass); d2 to d2out
    if (sl == 1 && slab[0] && slab[1])
        for (int q = threadIdx.x; q < P.n; q += NT) slab[0][q] = slab[1][q];
    if (threadIdx.x == 0) {
        const float* cur = cb[ci];
        const float* pc = ps[pi];
        RefOut& o = out[b];
        int k = 0;
        for (int i = 0; i < 6; ++i)
            for (int j = i; j < 6; ++j) { o.Hc[6 * i + j] = cur[k]; o.Hc[6 * j + i] = cur[k]; ++k; }
        for (int a = 0; a < 9; ++a) o.R[a] = pc[a];
        for (int a = 0; a < 3; ++a) o.t[a] = pc[9 + a];
        o.cost = cur[27];
        o.support = cur[28];
        o.n_in = static_cast<int>(cur[29] + 0.5f);
        o.iters = it_done;
        int fl = s_flags;
        if (!isfinite(o.cost)) fl |= F_NONFINITE;
        o.flags = fl;
    }
}

// ------------------------------------------------------------------------------------------------ print registrations
struct PSearch {
    int n, off;
};
__device__ __forceinline__ float pred_f(const float* tex, int tw, int th, float mpp, float x, float y) {
    const float ax = fabsf(x), ay = fabsf(y);
    const bool ok = isfinite(x) && isfinite(y) && ax <= HO_F && ay <= HO_F && !(ax < HI_F && ay < HI_F);
    if (!ok) return 0.0f;
    int u = static_cast<int>((x + HO_F) / mpp), v = static_cast<int>((y + HO_F) / mpp);
    u = min(max(u, 0), tw - 1);
    v = min(max(v, 0), th - 1);
    return tex[v * tw + u];
}

// One pass over the pixels: the sums of B' = B - K (K: the first pixel's prediction, so a constant B gives exact zeros), B'^2, a B', a,
// a^2; the Pearson correlation from them. (Two passes, the mean first, read every texel twice: 2026-11-09, (ii).)
__device__ __forceinline__ float print_corr(const float* v, float n) {
    const float sbb = fmaxf(v[1] - v[0] * v[0] / n, 0.0f);
    const float saa = fmaxf(v[4] - v[3] * v[3] / n, 0.0f);
    const float sab = v[2] - v[0] * v[3] / n;
    const float den = sqrtf(saa * sbb);
    return den > 1e-12f ? sab / den : 0.0f;
}
__device__ __forceinline__ void print_acc(const float* tex, int tw, int th, float mpp, const float* A, const float* xs, const float* ys, int off,
                                          int n, float gx, float gy, int k0, int step, float v[5]) {
    const float K = pred_f(tex, tw, th, mpp, xs[off] - gx, ys[off] - gy);
    for (int k = k0; k < n; k += step) {
        const float B = pred_f(tex, tw, th, mpp, xs[off + k] - gx, ys[off + k] - gy) - K;
        const float a = A[off + k];
        v[0] += B;
        v[1] += B * B;
        v[2] += a * B;
        v[3] += a;
        v[4] += a * a;
    }
}

// one block a registration: blockIdx.x, or list[blockIdx.x] (the preemptive best); score[that registration]
__global__ void k_print(const float* tex, int tw, int th, float mpp, const PSearch* S, const float* A, const float* xs, const float* ys, int ng,
                        const float* grid, const int* list, float* score) {
    __shared__ float sh[(NT / 32 + 1) * 5];
    const int b = list ? list[blockIdx.x] : blockIdx.x;
    const int s = b / (ng * ng), r = b % (ng * ng);
    const float gx = grid[r / ng], gy = grid[r % ng];
    const int n = S[s].n, off = S[s].off;
    if (n <= 0) {
        if (threadIdx.x == 0) score[b] = 0.0f;
        return;
    }
    float v[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    print_acc(tex, tw, th, mpp, A, xs, ys, off, n, gx, gy, threadIdx.x, NT, v);
    block_sum<5>(v, sh);
    if (threadIdx.x == 0) score[b] = print_corr(v, static_cast<float>(n));
}

// preemptive: one WARP a registration, every ps-th pixel (ps lowered until >= kPrintMinPx pixels of the search are read)
__global__ void k_print_pre(const float* tex, int tw, int th, float mpp, const PSearch* S, const float* A, const float* xs, const float* ys,
                            int ng, const float* grid, int nreg, int ps, float* pre) {
    const int lane = threadIdx.x & 31;
    const int b = blockIdx.x * PW + (threadIdx.x >> 5);
    if (b >= nreg) return;                                    // warp-uniform
    const int s = b / (ng * ng), r = b % (ng * ng);
    const float gx = grid[r / ng], gy = grid[r % ng];
    const int n = S[s].n, off = S[s].off;
    if (n <= 0) {
        if (lane == 0) pre[b] = 0.0f;
        return;
    }
    int st = ps;
    while (st > 1 && (n + st - 1) / st < kPrintMinPx) --st;
    float v[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    print_acc(tex, tw, th, mpp, A, xs, ys, off, n, gx, gy, lane * st, 32 * st, v);
#pragma unroll
    for (int i = 0; i < 5; ++i)
        for (int o = 16; o > 0; o >>= 1) v[i] += __shfl_down_sync(0xffffffffu, v[i], o);
    if (lane == 0) pre[b] = print_corr(v, static_cast<float>((n + st - 1) / st));
}

}  // namespace

// ------------------------------------------------------------------------------------------------ host entry points
bool compiled() { return true; }

bool device_ok(std::string* why) {
    const Dev& d = dev();
    if (!d.ok && why) *why = d.why;
    return d.ok;
}

void ippe_supports(const Prob& pb, int npick, const int* picks4, float* R9, float* t3, uint8_t* ok, float* sup, const Preempt* pre,
                   uint8_t* full) {
    if (npick <= 0) return;
    TCtx& c = tctx();
    const long long t0 = now_ns();
    Lay L;
    const PLay pl = lay_prob(L, pb.n);
    const size_t o_pk = L.add(sizeof(int) * 4 * npick);
    const size_t in_bytes = L.n;
    const int nh = 2 * npick;
    const size_t o_R = L.add(sizeof(float) * 9 * nh), o_t = L.add(sizeof(float) * 3 * nh), o_ok = L.add(nh), o_s = L.add(sizeof(float) * nh);
    // preemptive: a stride that keeps >= kPreMinCells cells scored, and only when it saves full supports
    int st = pre ? pre->stride : 0;
    const int top = pre ? pre->top : 0;
    while (st > 1 && (pb.n + st - 1) / st < kPreMinCells) --st;
    const bool pe = st > 1 && top > 0 && nh > top && nh <= kPreMaxHyp;
    const size_t o_pre = pe ? L.add(sizeof(float) * nh) : L.n, o_ls = pe ? L.add(sizeof(int) * top) : L.n;
    need(c, L.n, L.n);
    put_prob(c.h, pl, pb);
    std::memcpy(c.h + o_pk, picks4, sizeof(int) * 4 * npick);
    ck(cudaMemcpyAsync(c.d, c.h, in_bytes, cudaMemcpyHostToDevice, c.s), "H2D");
    const DProb dp = dprob(c.d, pl, pb);
    float* dR = reinterpret_cast<float*>(c.d + o_R);
    float* dt = reinterpret_cast<float*>(c.d + o_t);
    uint8_t* dok = reinterpret_cast<uint8_t*>(c.d + o_ok);
    float* ds = reinterpret_cast<float*>(c.d + o_s);
    ck(cudaEventRecord(c.e0, c.s), "event");
    k_ippe<<<(npick + 63) / 64, 64, 0, c.s>>>(dp, npick, reinterpret_cast<const int*>(c.d + o_pk), dR, dt, dok);
    if (pe) {
        float* dpre = reinterpret_cast<float*>(c.d + o_pre);
        int* dls = reinterpret_cast<int*>(c.d + o_ls);
        const int nsub = (pb.n + st - 1) / st;
        k_sup_pre<<<(nh + PW - 1) / PW, NT, 0, c.s>>>(dp, nh, dR, dt, dok, st, static_cast<float>(pb.n) / static_cast<float>(nsub), dpre);
        int P2 = 1;
        while (P2 < nh) P2 <<= 1;
        k_top<<<1, P2 < 1024 ? P2 : 1024, (sizeof(float) + sizeof(int)) * P2, c.s>>>(dpre, nh, P2, top, dls);
        k_sup<<<top, NT, 0, c.s>>>(dp, dR, dt, dok, dls, ds);
    } else {
        k_sup<<<nh, NT, 0, c.s>>>(dp, dR, dt, dok, nullptr, ds);
    }
    ck(cudaGetLastError(), "launch ippe/sup");
    ck(cudaEventRecord(c.e1, c.s), "event");
    ck(cudaMemcpyAsync(c.h + o_R, c.d + o_R, L.n - o_R, cudaMemcpyDeviceToHost, c.s), "D2H");
    ck(cudaStreamSynchronize(c.s), "sync");
    std::memcpy(R9, c.h + o_R, sizeof(float) * 9 * nh);
    std::memcpy(t3, c.h + o_t, sizeof(float) * 3 * nh);
    std::memcpy(ok, c.h + o_ok, nh);
    if (pe) {                         // the subset estimates, then the full supports of the top over them
        const float* hp = reinterpret_cast<const float*>(c.h + o_pre);
        const float* hs = reinterpret_cast<const float*>(c.h + o_s);
        const int* hl = reinterpret_cast<const int*>(c.h + o_ls);
        std::memcpy(sup, hp, sizeof(float) * nh);
        if (full) std::memset(full, 0, nh);
        for (int i = 0; i < top; ++i) {
            const int h = hl[i];
            sup[h] = hs[h];
            if (full) full[h] = 1;
        }
    } else {
        std::memcpy(sup, c.h + o_s, sizeof(float) * nh);
        if (full) std::memset(full, 1, nh);
    }
    G& g = gs();
    ++g.calls;
    g.launches += pe ? 4 : 2;
    g.n_sup_full += pe ? top : nh;
    g.cells_sup += static_cast<long long>(pe ? top : nh) * pb.n;
    if (pe) g.cells_pre += static_cast<long long>(nh) * ((pb.n + st - 1) / st);
    ++g.syncs;
    g.h2d += static_cast<long long>(in_bytes);
    g.d2h += static_cast<long long>(L.n - o_R);
    g.n_pick += npick;
    g.n_hyp += nh;
    ++g.c_ippe;
    fetch_max(g.mx_hyp, nh);
    g.ns_ippe += now_ns() - t0;
    g.gns_ippe += ev_ns(c);
}

void supports(const Prob& pb, int nh, const float* R9, const float* t3, float* sup) {
    if (nh <= 0) return;
    TCtx& c = tctx();
    const long long t0 = now_ns();
    Lay L;
    const PLay pl = lay_prob(L, pb.n);
    const size_t o_R = L.add(sizeof(float) * 9 * nh), o_t = L.add(sizeof(float) * 3 * nh);
    const size_t in_bytes = L.n;
    const size_t o_s = L.add(sizeof(float) * nh);
    need(c, L.n, L.n);
    put_prob(c.h, pl, pb);
    std::memcpy(c.h + o_R, R9, sizeof(float) * 9 * nh);
    std::memcpy(c.h + o_t, t3, sizeof(float) * 3 * nh);
    ck(cudaMemcpyAsync(c.d, c.h, in_bytes, cudaMemcpyHostToDevice, c.s), "H2D");
    const DProb dp = dprob(c.d, pl, pb);
    ck(cudaEventRecord(c.e0, c.s), "event");
    k_sup<<<nh, NT, 0, c.s>>>(dp, reinterpret_cast<const float*>(c.d + o_R), reinterpret_cast<const float*>(c.d + o_t), nullptr, nullptr,
                              reinterpret_cast<float*>(c.d + o_s));
    ck(cudaGetLastError(), "launch sup");
    ck(cudaEventRecord(c.e1, c.s), "event");
    ck(cudaMemcpyAsync(c.h + o_s, c.d + o_s, sizeof(float) * nh, cudaMemcpyDeviceToHost, c.s), "D2H");
    ck(cudaStreamSynchronize(c.s), "sync");
    std::memcpy(sup, c.h + o_s, sizeof(float) * nh);
    G& g = gs();
    ++g.calls;
    ++g.launches;
    ++g.syncs;
    g.h2d += static_cast<long long>(in_bytes);
    g.d2h += static_cast<long long>(sizeof(float) * nh);
    g.n_hyp += nh;
    g.n_sup_full += nh;
    g.cells_sup += static_cast<long long>(nh) * pb.n;
    ++g.c_sup;
    fetch_max(g.mx_hyp, nh);
    g.ns_sup += now_ns() - t0;
    g.gns_sup += ev_ns(c);
}

void refines(const Prob& pb, int nr, const float* R9, const float* t3, int iters, float c2, RefOut* out, float* d2) {
    if (nr <= 0) return;
    TCtx& c = tctx();
    const long long t0 = now_ns();
    Lay L;
    const PLay pl = lay_prob(L, pb.n);
    const size_t o_R = L.add(sizeof(float) * 9 * nr), o_t = L.add(sizeof(float) * 3 * nr);
    const size_t in_bytes = L.n;
    // the fused LM's second d2 slab (device only: before the outputs, so the D2H does not carry it)
    const size_t o_scr = d2 ? L.add(sizeof(float) * static_cast<size_t>(nr) * pb.n) : 0;
    const size_t o_o = L.add(sizeof(RefOut) * nr);
    const size_t o_d = d2 ? L.add(sizeof(float) * static_cast<size_t>(nr) * pb.n) : 0;
    need(c, L.n, L.n);
    put_prob(c.h, pl, pb);
    std::memcpy(c.h + o_R, R9, sizeof(float) * 9 * nr);
    std::memcpy(c.h + o_t, t3, sizeof(float) * 3 * nr);
    ck(cudaMemcpyAsync(c.d, c.h, in_bytes, cudaMemcpyHostToDevice, c.s), "H2D");
    const DProb dp = dprob(c.d, pl, pb);
    ck(cudaEventRecord(c.e0, c.s), "event");
    // the subset phase (k_refine): stride, last (set_ref_sub; default 1, 2); a stride <= 1: every iteration on every cell
    const int2 rsub = make_int2(g_ref_stride.load(), g_ref_last.load());
    k_refine<<<nr, NT, 0, c.s>>>(dp, reinterpret_cast<const float*>(c.d + o_R), reinterpret_cast<const float*>(c.d + o_t), iters, c2,
                                 reinterpret_cast<RefOut*>(c.d + o_o), d2 ? reinterpret_cast<float*>(c.d + o_d) : nullptr,
                                 d2 ? reinterpret_cast<float*>(c.d + o_scr) : nullptr, rsub.x, rsub.y, nullptr);
    ck(cudaGetLastError(), "launch refine");
    ck(cudaEventRecord(c.e1, c.s), "event");
    ck(cudaMemcpyAsync(c.h + o_o, c.d + o_o, L.n - o_o, cudaMemcpyDeviceToHost, c.s), "D2H");
    ck(cudaStreamSynchronize(c.s), "sync");
    std::memcpy(out, c.h + o_o, sizeof(RefOut) * nr);
    if (d2) std::memcpy(d2, c.h + o_d, sizeof(float) * static_cast<size_t>(nr) * pb.n);
    G& g = gs();
    ++g.calls;
    ++g.launches;
    ++g.syncs;
    g.h2d += static_cast<long long>(in_bytes);
    g.d2h += static_cast<long long>(L.n - o_o);
    g.n_ref += nr;
    ++g.c_ref;
    fetch_max(g.mx_ref, nr);
    long long its = 0;
    for (int i = 0; i < nr; ++i) its += out[i].iters;
    g.n_ref_iter += its;
    g.ns_ref += now_ns() - t0;
    g.gns_ref += ev_ns(c);
}

bool solve_round(const Prob& pb, int npick, const int* picks4, float* R9, float* t3, uint8_t* ok, float* sup, const Preempt* pre,
                 uint8_t* full, int cmax, int iters, float c2, int* cand, RefOut* out, float* d2) {
    const int nh = 2 * npick;
    int st = pre ? pre->stride : 0;
    const int top = pre ? pre->top : 0;
    while (st > 1 && (pb.n + st - 1) / st < kPreMinCells) --st;
    const bool pe = st > 1 && top > 0 && nh > top && nh <= kPreMaxHyp;
    // k_cands' pool (the preemptive top, or every pose) must fit its warp; else the caller makes the two calls
    if (npick <= 0 || cmax <= 0 || cmax > kMaxCand || (pe ? top : nh) > kCandPool) return false;
    TCtx& c = tctx();
    const long long t0 = now_ns();
    Lay L;
    const PLay pl = lay_prob(L, pb.n);
    const size_t o_pk = L.add(sizeof(int) * 4 * npick);
    const size_t in_bytes = L.n;
    int P2 = 1;
    while (P2 < nh) P2 <<= 1;
    const size_t nd2 = static_cast<size_t>(cmax) * pb.n;
    const size_t o_scr = L.add(sizeof(float) * nd2);          // the fused LM's second d2 slab (device only: before the outputs)
    const size_t o_R = L.add(sizeof(float) * 9 * nh), o_t = L.add(sizeof(float) * 3 * nh), o_ok = L.add(nh), o_s = L.add(sizeof(float) * nh);
    const size_t o_pre = pe ? L.add(sizeof(float) * nh) : L.n, o_ls = pe ? L.add(sizeof(int) * top) : L.n;
    const size_t o_c = L.add(sizeof(int) * cmax), o_o = L.add(sizeof(RefOut) * cmax), o_d = L.add(sizeof(float) * nd2);
    need(c, L.n, L.n);
    put_prob(c.h, pl, pb);
    std::memcpy(c.h + o_pk, picks4, sizeof(int) * 4 * npick);
    ck(cudaMemcpyAsync(c.d, c.h, in_bytes, cudaMemcpyHostToDevice, c.s), "H2D");
    const DProb dp = dprob(c.d, pl, pb);
    float* dR = reinterpret_cast<float*>(c.d + o_R);
    float* dt = reinterpret_cast<float*>(c.d + o_t);
    uint8_t* dok = reinterpret_cast<uint8_t*>(c.d + o_ok);
    float* ds = reinterpret_cast<float*>(c.d + o_s);
    float* dpre = pe ? reinterpret_cast<float*>(c.d + o_pre) : nullptr;
    int* dls = pe ? reinterpret_cast<int*>(c.d + o_ls) : nullptr;
    int* dc = reinterpret_cast<int*>(c.d + o_c);
    ck(cudaEventRecord(c.e0, c.s), "event");
    k_ippe<<<(npick + 63) / 64, 64, 0, c.s>>>(dp, npick, reinterpret_cast<const int*>(c.d + o_pk), dR, dt, dok);
    if (pe) {
        const int nsub = (pb.n + st - 1) / st;
        k_sup_pre<<<(nh + PW - 1) / PW, NT, 0, c.s>>>(dp, nh, dR, dt, dok, st, static_cast<float>(pb.n) / static_cast<float>(nsub), dpre);
        k_top<<<1, P2 < 1024 ? P2 : 1024, (sizeof(float) + sizeof(int)) * P2, c.s>>>(dpre, nh, P2, top, dls);
        k_sup<<<top, NT, 0, c.s>>>(dp, dR, dt, dok, dls, ds);
    } else {
        k_sup<<<nh, NT, 0, c.s>>>(dp, dR, dt, dok, nullptr, ds);
    }
    ck(cudaEventRecord(c.em, c.s), "event");
    k_cands<<<1, 32, 0, c.s>>>(nh, dR, dt, dok, ds, dls, top, cmax, dc);
    ck(cudaEventRecord(c.ec, c.s), "event");
    const int2 rsub = make_int2(g_ref_stride.load(), g_ref_last.load());   // set_ref_sub
    k_refine<<<cmax, NT, 0, c.s>>>(dp, dR, dt, iters, c2, reinterpret_cast<RefOut*>(c.d + o_o), reinterpret_cast<float*>(c.d + o_d),
                                   reinterpret_cast<float*>(c.d + o_scr), rsub.x, rsub.y, dc);
    ck(cudaGetLastError(), "launch solve_round");
    ck(cudaEventRecord(c.e1, c.s), "event");
    ck(cudaMemcpyAsync(c.h + o_R, c.d + o_R, L.n - o_R, cudaMemcpyDeviceToHost, c.s), "D2H");
    ck(cudaStreamSynchronize(c.s), "sync");
    std::memcpy(R9, c.h + o_R, sizeof(float) * 9 * nh);
    std::memcpy(t3, c.h + o_t, sizeof(float) * 3 * nh);
    std::memcpy(ok, c.h + o_ok, nh);
    if (pe) {
        const float* hp = reinterpret_cast<const float*>(c.h + o_pre);
        const float* hs = reinterpret_cast<const float*>(c.h + o_s);
        const int* hl = reinterpret_cast<const int*>(c.h + o_ls);
        std::memcpy(sup, hp, sizeof(float) * nh);
        if (full) std::memset(full, 0, nh);
        for (int i = 0; i < top; ++i) {
            const int h = hl[i];
            sup[h] = hs[h];
            if (full) full[h] = 1;
        }
    } else {
        std::memcpy(sup, c.h + o_s, sizeof(float) * nh);
        if (full) std::memset(full, 1, nh);
    }
    std::memcpy(cand, c.h + o_c, sizeof(int) * cmax);
    std::memcpy(out, c.h + o_o, sizeof(RefOut) * cmax);
    std::memcpy(d2, c.h + o_d, sizeof(float) * nd2);
    int nr = 0;
    long long its = 0;
    while (nr < cmax && cand[nr] >= 0) its += out[nr++].iters;
    float ms_a = 0.0f, ms_b = 0.0f, ms_c = 0.0f;
    const bool tm = cudaEventElapsedTime(&ms_a, c.e0, c.em) == cudaSuccess && cudaEventElapsedTime(&ms_b, c.em, c.e1) == cudaSuccess;
    const long long ga = tm ? static_cast<long long>(ms_a * 1e6f) : 0, gb = tm ? static_cast<long long>(ms_b * 1e6f) : 0;
    const long long gc = cudaEventElapsedTime(&ms_c, c.em, c.ec) == cudaSuccess ? static_cast<long long>(ms_c * 1e6f) : 0;
    const long long wall = now_ns() - t0;
    G& g = gs();
    ++g.calls;
    ++g.syncs;
    ++g.c_solve;
    g.launches += (pe ? 4 : 2) + 2;
    g.n_sup_full += pe ? top : nh;
    g.cells_sup += static_cast<long long>(pe ? top : nh) * pb.n;
    if (pe) g.cells_pre += static_cast<long long>(nh) * ((pb.n + st - 1) / st);
    g.h2d += static_cast<long long>(in_bytes);
    g.d2h += static_cast<long long>(L.n - o_R);
    g.n_pick += npick;
    g.n_hyp += nh;
    ++g.c_ippe;
    fetch_max(g.mx_hyp, nh);
    g.n_ref += nr;
    g.n_ref_iter += its;
    ++g.c_ref;
    fetch_max(g.mx_ref, cmax);
    // the one call's host wall split between the kinds in the ratio of their kernel time (the candidates count with the refines)
    const long long wa = ga + gb > 0 ? static_cast<long long>(static_cast<double>(wall) * ga / (ga + gb)) : wall / 2;
    g.ns_ippe += wa;
    g.ns_ref += wall - wa;
    g.gns_ippe += ga;
    g.gns_ref += gb;
    g.gns_cand += gc;
    return true;
}

void print_regs(const PrintTex& T, int ns, const int* n, const int* off, const float* A, const float* xsd, const float* ysd, int ng,
                const float* grid, float* score, const Preempt* pre, uint8_t* full) {
    if (ns <= 0) return;
    TCtx& c = tctx();
    const long long t0 = now_ns();
    G& g = gs();
    if (c.tex_key != T.key) {
        const size_t tb = sizeof(float) * static_cast<size_t>(T.w) * T.h;
        if (tb > c.texcap) {
            if (c.tex) cudaFree(c.tex);
            ck(cudaMalloc(&c.tex, tb), "cudaMalloc tex");
            c.texcap = tb;
        }
        ck(cudaMemcpyAsync(c.tex, T.tex, tb, cudaMemcpyHostToDevice, c.s), "tex H2D");
        c.tex_key = T.key;
    }
    int np_ = 0;
    for (int s = 0; s < ns; ++s) np_ = std::max(np_, off[s] + n[s]);
    Lay L;
    const size_t o_S = L.add(sizeof(PSearch) * ns), o_A = L.add(sizeof(float) * np_), o_x = L.add(sizeof(float) * np_),
                 o_y = L.add(sizeof(float) * np_), o_g = L.add(sizeof(float) * ng);
    const size_t in_bytes = L.n;
    const int nreg = ns * ng * ng;
    const size_t o_sc = L.add(sizeof(float) * nreg);
    const int ps = pre ? pre->stride : 0, top = pre ? pre->top : 0;
    int P2 = 1;
    while (P2 < ng * ng) P2 <<= 1;
    const bool pe = ps > 1 && top > 0 && ng * ng > top && P2 <= 1024;
    const size_t o_pre = pe ? L.add(sizeof(float) * nreg) : L.n, o_ls = pe ? L.add(sizeof(int) * ns * top) : L.n;
    need(c, L.n, L.n);
    PSearch* hs = reinterpret_cast<PSearch*>(c.h + o_S);
    for (int s = 0; s < ns; ++s) hs[s] = PSearch{n[s], off[s]};
    std::memcpy(c.h + o_A, A, sizeof(float) * np_);
    std::memcpy(c.h + o_x, xsd, sizeof(float) * np_);
    std::memcpy(c.h + o_y, ysd, sizeof(float) * np_);
    std::memcpy(c.h + o_g, grid, sizeof(float) * ng);
    ck(cudaMemcpyAsync(c.d, c.h, in_bytes, cudaMemcpyHostToDevice, c.s), "H2D");
    ck(cudaEventRecord(c.e0, c.s), "event");
    const PSearch* dS = reinterpret_cast<const PSearch*>(c.d + o_S);
    const float *dA = reinterpret_cast<const float*>(c.d + o_A), *dx = reinterpret_cast<const float*>(c.d + o_x),
                *dy = reinterpret_cast<const float*>(c.d + o_y), *dg = reinterpret_cast<const float*>(c.d + o_g);
    float* dsc = reinterpret_cast<float*>(c.d + o_sc);
    if (pe) {
        float* dpre = reinterpret_cast<float*>(c.d + o_pre);
        int* dls = reinterpret_cast<int*>(c.d + o_ls);
        k_print_pre<<<(nreg + PW - 1) / PW, NT, 0, c.s>>>(c.tex, T.w, T.h, T.mpp, dS, dA, dx, dy, ng, dg, nreg, ps, dpre);
        k_top<<<ns, P2 < 1024 ? P2 : 1024, (sizeof(float) + sizeof(int)) * P2, c.s>>>(dpre, ng * ng, P2, top, dls);
        k_print<<<ns * top, NT, 0, c.s>>>(c.tex, T.w, T.h, T.mpp, dS, dA, dx, dy, ng, dg, dls, dsc);
    } else {
        k_print<<<nreg, NT, 0, c.s>>>(c.tex, T.w, T.h, T.mpp, dS, dA, dx, dy, ng, dg, nullptr, dsc);
    }
    ck(cudaGetLastError(), "launch print");
    ck(cudaEventRecord(c.e1, c.s), "event");
    ck(cudaMemcpyAsync(c.h + o_sc, c.d + o_sc, L.n - o_sc, cudaMemcpyDeviceToHost, c.s), "D2H");
    ck(cudaStreamSynchronize(c.s), "sync");
    long long px = 0;
    for (int q = 0; q < ns; ++q) px += n[q];
    if (pe) {                         // the subset estimates, then the full correlations of each search's best over them
        const float* hp = reinterpret_cast<const float*>(c.h + o_pre);
        const float* hs = reinterpret_cast<const float*>(c.h + o_sc);
        const int* hl = reinterpret_cast<const int*>(c.h + o_ls);
        std::memcpy(score, hp, sizeof(float) * nreg);
        if (full) std::memset(full, 0, nreg);
        for (int i = 0; i < ns * top; ++i) {
            score[hl[i]] = hs[hl[i]];
            if (full) full[hl[i]] = 1;
        }
        long long pp = 0;
        for (int q = 0; q < ns; ++q) {
            int st = ps;
            while (st > 1 && (n[q] + st - 1) / st < kPrintMinPx) --st;
            pp += (n[q] + st - 1) / st;
        }
        g.px_reg += px * top;
        g.px_pre += pp * ng * ng;
    } else {
        std::memcpy(score, c.h + o_sc, sizeof(float) * nreg);
        if (full) std::memset(full, 1, nreg);
        g.px_reg += px * ng * ng;
    }
    ++g.calls;
    g.launches += pe ? 3 : 1;
    ++g.syncs;
    g.h2d += static_cast<long long>(in_bytes);
    g.d2h += static_cast<long long>(L.n - o_sc);
    g.n_reg += pe ? ns * top : nreg;
    ++g.c_print;
    fetch_max(g.mx_reg, nreg);
    g.ns_print += now_ns() - t0;
    g.gns_print += ev_ns(c);
}

Stats stats() {
    const G& g = gs();
    Stats s;
    s.calls = g.calls; s.launches = g.launches; s.syncs = g.syncs; s.bytes_h2d = g.h2d; s.bytes_d2h = g.d2h;
    s.ns_ippe = g.ns_ippe; s.ns_sup = g.ns_sup; s.ns_ref = g.ns_ref; s.ns_print = g.ns_print;
    s.gns_ippe = g.gns_ippe; s.gns_sup = g.gns_sup; s.gns_ref = g.gns_ref; s.gns_print = g.gns_print;
    s.n_pick = g.n_pick; s.n_hyp = g.n_hyp; s.n_ref = g.n_ref; s.n_ref_iter = g.n_ref_iter; s.n_reg = g.n_reg;
    s.c_ippe = g.c_ippe; s.c_sup = g.c_sup; s.c_ref = g.c_ref; s.c_print = g.c_print;
    s.mx_hyp = g.mx_hyp; s.mx_ref = g.mx_ref; s.mx_reg = g.mx_reg; s.n_sup_full = g.n_sup_full;
    s.cells_sup = g.cells_sup; s.cells_pre = g.cells_pre; s.px_reg = g.px_reg; s.px_pre = g.px_pre;
    s.c_solve = g.c_solve; s.gns_cand = g.gns_cand;
    return s;
}

void reset_stats() {
    G& g = gs();
    for (auto* a : {&g.calls, &g.launches, &g.syncs, &g.h2d, &g.d2h, &g.ns_ippe, &g.ns_sup, &g.ns_ref, &g.ns_print, &g.n_pick, &g.n_hyp, &g.n_ref,
                    &g.n_ref_iter, &g.n_reg, &g.gns_ippe, &g.gns_sup, &g.gns_ref, &g.gns_print, &g.c_ippe, &g.c_sup, &g.c_ref,
                    &g.c_print, &g.mx_hyp, &g.mx_ref, &g.mx_reg, &g.n_sup_full, &g.cells_sup,
                    &g.cells_pre, &g.px_reg, &g.px_pre, &g.c_solve, &g.gns_cand})
        a->store(0);
}

void set_ref_sub(int stride, int last) {
    g_ref_stride.store(stride);
    g_ref_last.store(last);
}

}  // namespace fast
}  // namespace gsc
