// gsc_net_cu.cu -- GSC net pre/post-processing kernels (gsc_net_cu.hpp): INTER_AREA + canvas, the decode and the cell compaction.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#include "gsc_net_cu.hpp"

namespace gsc {
namespace netcu {

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("gsc net cuda: ") + what + ": " + cudaGetErrorString(e));
}

// cv::resize INTER_AREA of one destination pixel (downscale): every source pixel's overlap with [x sx, (x + 1) sx) x [y sy, (y + 1) sy),
// / (sx sy), rounded (saturate_cast); an integer factor is the plain k x k mean
__device__ void area_px(const uint8_t* src, int w, int h, size_t step, int x, int y, float out[3]) {
    const float sx = static_cast<float>(w) / W, sy = static_cast<float>(h) / H;
    const float x0 = x * sx, x1 = x0 + sx, y0 = y * sy, y1 = y0 + sy;
    float acc[3] = {0.0f, 0.0f, 0.0f};
    const int ix0 = static_cast<int>(floorf(x0)), ix1 = min(static_cast<int>(ceilf(x1)), w);
    const int iy0 = static_cast<int>(floorf(y0)), iy1 = min(static_cast<int>(ceilf(y1)), h);
    for (int yy = iy0; yy < iy1; ++yy) {
        const float wy = fminf(y1, yy + 1.0f) - fmaxf(y0, static_cast<float>(yy));
        if (wy <= 0.0f) continue;
        const uint8_t* row = src + static_cast<size_t>(yy) * step;
        for (int xx = ix0; xx < ix1; ++xx) {
            const float wx = fminf(x1, xx + 1.0f) - fmaxf(x0, static_cast<float>(xx));
            if (wx <= 0.0f) continue;
            const float ww = wx * wy;
            acc[0] += ww * row[3 * xx];
            acc[1] += ww * row[3 * xx + 1];
            acc[2] += ww * row[3 * xx + 2];
        }
    }
    const float ia = 1.0f / (sx * sy);
    for (int c = 0; c < 3; ++c) out[c] = acc[c] * ia;
}

__global__ void k_prep(const uint8_t* src, int w, int h, size_t step, uint8_t* pic, float* canvas) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, yc = blockIdx.y;
    if (x >= W || yc >= CH) return;
    const size_t plane = static_cast<size_t>(CH) * W;
    const int y = yc - CROW0;
    if (y < 0 || y >= H) {
        for (int c = 0; c < 3; ++c) canvas[c * plane + static_cast<size_t>(yc) * W + x] = 114.0f / 255.0f;
        return;
    }
    uint8_t v[3];
    if (w == W && h == H) {
        const uint8_t* p = src + static_cast<size_t>(y) * step + 3 * x;
        v[0] = p[0]; v[1] = p[1]; v[2] = p[2];
    } else {
        float f[3];
        area_px(src, w, h, step, x, y, f);
        for (int c = 0; c < 3; ++c) v[c] = static_cast<uint8_t>(min(255, max(0, __float2int_rn(f[c]))));
    }
    uint8_t* q = pic + (static_cast<size_t>(y) * W + x) * 3;
    q[0] = v[0]; q[1] = v[1]; q[2] = v[2];
    for (int c = 0; c < 3; ++c) canvas[c * plane + static_cast<size_t>(yc) * W + x] = v[2 - c] / 255.0f;   // RGB
}

__device__ __forceinline__ float h16(float x) { return __half2float(__float2half_rn(x)); }

// one picture cell: the fields GscNet.decode keeps (dense, NF x NCELL) and whether it is a cell (p(face) + p(side) >= thr)
__global__ void k_decode(const float* o, float thr, uint8_t* seg, float* dense, uint8_t* flag) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= NCELL) return;
    const int j = c / GW, i = c % GW;
    const size_t pl = static_cast<size_t>(OUT_H) * OUT_W, off = static_cast<size_t>(j + OROW0) * OUT_W + i;
    auto at = [&](int k) { return o[k * pl + off]; };
    // seg 0:4
    float m = at(0);
    int am = 0;
    for (int k = 1; k < 4; ++k) {
        const float v = at(k);
        if (v > m) { m = v; am = k; }
    }
    float e[4], s = 0.0f;
    for (int k = 0; k < 4; ++k) { e[k] = expf(at(k) - m); s += e[k]; }
    const float p1 = e[1] / s, p2 = e[2] / s, pg = p1 + p2;
    seg[c] = static_cast<uint8_t>(am);
    // bar 4:17
    float bm = at(4);
    int ba = 0;
    for (int k = 1; k < 13; ++k) {
        const float v = at(4 + k);
        if (v > bm) { bm = v; ba = k; }
    }
    float bs = 0.0f;
    for (int k = 0; k < 13; ++k) bs += expf(at(4 + k) - bm);
    // member 17:20
    float mm = fmaxf(at(17), fmaxf(at(18), at(19)));
    float me[3], ms = 0.0f;
    for (int k = 0; k < 3; ++k) { me[k] = expf(at(17 + k) - mm); ms += me[k]; }
    float* d = dense;
    const size_t N = NCELL;
    d[0 * N + c] = static_cast<float>(j);
    d[1 * N + c] = static_cast<float>(i);
    d[2 * N + c] = h16(pg);
    d[3 * N + c] = h16(p2);
    d[4 * N + c] = static_cast<float>(ba);
    d[5 * N + c] = h16(1.0f / bs);                       // the max of the bar softmax
    for (int k = 0; k < 3; ++k) d[(6 + k) * N + c] = h16(me[k] / ms);
    d[9 * N + c] = at(20);
    d[10 * N + c] = at(21);
    d[11 * N + c] = fminf(fmaxf(at(22), -3.0f), 7.0f);
    d[12 * N + c] = fminf(fmaxf(at(23), -3.0f), 7.0f);
    d[13 * N + c] = at(24);
    for (int k = 0; k < 3; ++k) d[(14 + k) * N + c] = at(25 + k);
    flag[c] = pg >= thr ? 1 : 0;
}

constexpr int SCAN_T = 1024, PER = (NCELL + SCAN_T - 1) / SCAN_T;
__global__ void k_compact(const float* dense, const uint8_t* flag, float* cells, int* count) {
    __shared__ int sh[SCAN_T];
    const int t = threadIdx.x, c0 = t * PER;
    int n = 0;
    for (int k = 0; k < PER; ++k) {
        const int c = c0 + k;
        if (c < NCELL) n += flag[c];
    }
    sh[t] = n;
    __syncthreads();
    for (int o = 1; o < SCAN_T; o <<= 1) {               // inclusive Hillis-Steele scan
        const int v = t >= o ? sh[t - o] : 0;
        __syncthreads();
        sh[t] += v;
        __syncthreads();
    }
    int pos = sh[t] - n;
    if (t == SCAN_T - 1) *count = sh[t];
    for (int k = 0; k < PER; ++k) {
        const int c = c0 + k;
        if (c >= NCELL || !flag[c]) continue;
        for (int f = 0; f < NF; ++f) cells[static_cast<size_t>(f) * NCELL + pos] = dense[static_cast<size_t>(f) * NCELL + c];
        ++pos;
    }
}

struct Scratch {
    float* dense = nullptr;
    uint8_t* flag = nullptr;
};
Scratch& scratch() {
    static Scratch s;
    if (!s.dense) {
        ck(cudaMalloc(&s.dense, sizeof(float) * NF * NCELL), "malloc dense");
        ck(cudaMalloc(&s.flag, NCELL), "malloc flag");
    }
    return s;
}

}  // namespace

void prep(const uint8_t* d_src, int w, int h, size_t step, uint8_t* d_pic, float* d_canvas, void* stream) {
    if (w < W || h < H) throw std::invalid_argument("gsc net: the picture is smaller than 640 x 360");
    const dim3 b(128, 1), g((W + 127) / 128, CH);
    k_prep<<<g, b, 0, static_cast<cudaStream_t>(stream)>>>(d_src, w, h, step, d_pic, d_canvas);
    ck(cudaGetLastError(), "k_prep");
}

void decode(const float* d_out, float thr, uint8_t* d_seg, float* d_cells, int* d_count, void* stream) {
    Scratch& s = scratch();
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    k_decode<<<(NCELL + 127) / 128, 128, 0, st>>>(d_out, thr, d_seg, s.dense, s.flag);
    k_compact<<<1, SCAN_T, 0, st>>>(s.dense, s.flag, d_cells, d_count);
    ck(cudaGetLastError(), "k_decode");
}

}  // namespace netcu
}  // namespace gsc
