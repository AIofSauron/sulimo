// camera_stage_cuda.cu -- simcam::GpuStage: the camera stage of camera_stage.hpp on CUDA, single
// precision, for the closed loop's 30 frames a second (the CPU Stage, double precision, is the
// reference it is tested against: tools/ros2/test_camera_stage.py). One CUDA stream, the default; a
// GpuStage is not thread-safe (the relay calls it from one thread).
//
// The passes, each a kernel over pixels:
//   depth    every render pixel's ray against the scene (camera_stage.hpp Scene): the floor plane,
//            the backdrop's sphere, each mesh's box then its triangles
//   forward  every render pixel to the output row whose own time sees it (the row's fixed point)
//   raster   every render quad's two triangles into a 64-bit z-buffer: atomicMin of (depth bits <<
//            32 | triangle), so the nearest surface wins and a tie goes to the lower triangle;
//            an edge triangle (depths apart by more than depth_ratio) is drawn kBehind farther,
//            or not at all when one of its output sides is longer than stretch_px
//   resolve  every output pixel: its triangle's barycentric source coordinates
//   fill     every hole: the source of the nearest covered (non-edge) pixel on the farther side,
//            the row first, then the column, else the rotation alone from the static ray
//   sample   the render bilinearly (the tone curve's inverse table), accumulated over the instants
//   sensor   the PSF (separable, OpenCV's kernel and BORDER_REFLECT_101), the noise (a counter
//            hash, Box-Muller), T, OpenCV's 8-bit YCrCb (its integer coefficients), the chroma
//            blur, 4:2:0 (2 x 2 mean, bilinear back)
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/imgproc.hpp>

#include "../camera_stage.hpp"

namespace simcam {

namespace {

#define CK(x)                                                                                                   \
    do {                                                                                                        \
        cudaError_t e_ = (x);                                                                                   \
        if (e_ != cudaSuccess) throw std::runtime_error(std::string("camera_stage_cuda: ") + #x + ": " + cudaGetErrorString(e_)); \
    } while (0)

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

struct DL {
    int w, h;
    float fx, fy, cx, cy, k1, k2, p1, p2, k3, r2max;
};
struct DP {
    int w, h;
    float f, cx, cy;
};
struct DMo {
    float w[3], v[3], al[3], ac[3];
};
struct DSh {
    float R, base, reach, far_m, ratio, s2, kbehind;
    int search;
};

constexpr float kBehind = 1e7f;
constexpr int kIters = 20;
constexpr float kTol = 1e-3f;
constexpr unsigned long long kEmpty = 0xFFFFFFFFFFFFFFFFull;

__constant__ float c_lut[256];
__constant__ float c_k1[64];      // the PSF's kernel
__constant__ float c_k2[128];     // the chroma blur's

__device__ __forceinline__ bool d_project(const DL& L, float X, float Y, float Z, float& u, float& v) {
    if (!(Z > 1e-6f)) return false;
    const float x = X / Z, y = Y / Z, r2 = x * x + y * y;
    if (!(r2 <= L.r2max)) return false;
    const float rad = 1.f + L.k1 * r2 + L.k2 * r2 * r2 + L.k3 * r2 * r2 * r2;
    const float xd = x * rad + 2.f * L.p1 * x * y + L.p2 * (r2 + 2.f * x * x);
    const float yd = y * rad + L.p1 * (r2 + 2.f * y * y) + 2.f * L.p2 * x * y;
    u = L.fx * xd + L.cx;
    v = L.fy * yd + L.cy;
    return true;
}

// R(w t) P (Rodrigues)
__device__ __forceinline__ void d_rot(const float w[3], float t, const float P[3], float Q[3]) {
    const float n = sqrtf(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
    if (n < 1e-12f) {
        Q[0] = P[0], Q[1] = P[1], Q[2] = P[2];
        return;
    }
    const float k[3] = {w[0] / n, w[1] / n, w[2] / n};
    float s, c;
    sincosf(n * t, &s, &c);
    const float kp = k[0] * P[0] + k[1] * P[1] + k[2] * P[2];
    const float kx[3] = {k[1] * P[2] - k[2] * P[1], k[2] * P[0] - k[0] * P[2], k[0] * P[1] - k[1] * P[0]};
    for (int i = 0; i < 3; ++i) Q[i] = P[i] * c + kx[i] * s + k[i] * kp * (1.f - c);
}

// one point to its output row: (u, v, z) or false
__device__ bool d_forward(const DL& L, const DMo& m, float R, float base, const float P[3], float u0, float v0, float& u, float& v, float& z) {
    u = u0, v = v0;
    float Q[3] = {P[0], P[1], P[2]};
    for (int it = 0; it < kIters; ++it) {
        const float tau = base + ((v + 0.5f) / L.h - 0.5f) * R;
        const float h = 0.5f * tau * tau;
        const float D[3] = {P[0] - (m.v[0] * tau + m.ac[0] * h), P[1] - (m.v[1] * tau + m.ac[1] * h), P[2] - (m.v[2] * tau + m.ac[2] * h)};
        const float th[3] = {m.w[0] * tau + m.al[0] * h, m.w[1] * tau + m.al[1] * h, m.w[2] * tau + m.al[2] * h};
        d_rot(th, -1.f, D, Q);
        float u2, v2;
        if (!d_project(L, Q[0], Q[1], Q[2], u2, v2)) return false;
        const float dv = fabsf(v2 - v);
        u = u2, v = v2;
        if (dv < kTol) break;
    }
    z = Q[2];
    return true;
}

__global__ void k_forward(DL L, DP P, DMo m, DSh S, const float* __restrict__ depth, const float* __restrict__ su,
                          const float* __restrict__ sv, float* fu, float* fv, float* fz) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= P.w * P.h) return;
    const int i = idx % P.w, j = idx / P.w;
    const float us = su[idx], vs = sv[idx];
    const float NaN = __int_as_float(0x7fffffff);
    if (!(us >= -S.reach && us <= L.w - 1 + S.reach && vs >= -S.reach && vs <= L.h - 1 + S.reach)) {
        fu[idx] = fv[idx] = fz[idx] = NaN;
        return;
    }
    float Z = depth[idx];
    if (!(Z > 0.f) || !isfinite(Z)) Z = S.far_m;
    const float Pt[3] = {(i - P.cx) / P.f * Z, (j - P.cy) / P.f * Z, Z};
    float u, v, z;
    if (d_forward(L, m, S.R, S.base, Pt, us, vs, u, v, z))
        fu[idx] = u, fv[idx] = v, fz[idx] = z;
    else
        fu[idx] = fv[idx] = fz[idx] = NaN;
}

// the triangle's barycentrics at (x, y); false if outside
__device__ __forceinline__ bool d_bary(float ua, float va, float ub, float vb, float uc, float vc, float x, float y, float& w0, float& w1, float& w2) {
    const float den = (vb - vc) * (ua - uc) + (uc - ub) * (va - vc);
    if (fabsf(den) < 1e-12f) return false;
    const float id = 1.f / den;
    w0 = ((vb - vc) * (x - uc) + (uc - ub) * (y - vc)) * id;
    w1 = ((vc - va) * (x - uc) + (ua - uc) * (y - vc)) * id;
    w2 = 1.f - w0 - w1;
    const float eps = -1e-6f;
    return w0 >= eps && w1 >= eps && w2 >= eps;
}

__device__ void d_draw(const DL& L, const DSh& S, const float* fu, const float* fv, const float* fz, int ka, int kb, int kc, unsigned id,
                       unsigned long long* keys) {
    const float ua = fu[ka], va = fv[ka], ub = fu[kb], vb = fv[kb], uc = fu[kc], vc = fv[kc];
    if (!(ua == ua && ub == ub && uc == uc)) return;
    const float vmin = fminf(va, fminf(vb, vc)), vmax = fmaxf(va, fmaxf(vb, vc));
    const int ylo = max(0, (int)ceilf(vmin)), yhi = min(L.h - 1, (int)floorf(vmax));
    if (ylo > yhi) return;
    const float umin = fminf(ua, fminf(ub, uc)), umax = fmaxf(ua, fmaxf(ub, uc));
    const int xlo = max(0, (int)ceilf(umin)), xhi = min(L.w - 1, (int)floorf(umax));
    if (xlo > xhi || (xhi - xlo + 1) * (yhi - ylo + 1) > 256) return;
    const float za = fz[ka], zb = fz[kb], zc = fz[kc];
    const float zmin = fminf(za, fminf(zb, zc)), zmax = fmaxf(za, fmaxf(zb, zc));
    const bool edge = zmax > zmin * S.ratio;
    if (edge) {
        const float e1 = (ua - ub) * (ua - ub) + (va - vb) * (va - vb), e2 = (ub - uc) * (ub - uc) + (vb - vc) * (vb - vc),
                    e3 = (uc - ua) * (uc - ua) + (vc - va) * (vc - va);
        if (fmaxf(e1, fmaxf(e2, e3)) > S.s2) return;
    }
    for (int y = ylo; y <= yhi; ++y)
        for (int x = xlo; x <= xhi; ++x) {
            float w0, w1, w2;
            if (!d_bary(ua, va, ub, vb, uc, vc, (float)x, (float)y, w0, w1, w2)) continue;
            const float z = w0 * za + w1 * zb + w2 * zc + (edge ? kBehind : 0.f);
            const unsigned long long key = ((unsigned long long)__float_as_uint(fmaxf(z, 0.f)) << 32) | id;
            atomicMin(&keys[y * L.w + x], key);
        }
}

__global__ void k_raster(DL L, DP P, DSh S, const float* fu, const float* fv, const float* fz, unsigned long long* keys) {
    const int q = blockIdx.x * blockDim.x + threadIdx.x;
    const int nq = (P.w - 1) * (P.h - 1);
    if (q >= nq) return;
    const int i = q % (P.w - 1), j = q / (P.w - 1);
    const int a = j * P.w + i, b = a + 1, c = a + P.w, d = c + 1;
    d_draw(L, S, fu, fv, fz, a, b, d, 2u * q, keys);
    d_draw(L, S, fu, fv, fz, a, d, c, 2u * q + 1u, keys);
}

__global__ void k_resolve(DL L, DP P, const float* fu, const float* fv, const float* fz, const unsigned long long* keys, float* sx, float* sy,
                          float* zt, unsigned char* kind) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= L.w * L.h) return;
    const unsigned long long key = keys[p];
    const float INF = __int_as_float(0x7f800000);
    if (key == kEmpty) {
        zt[p] = INF, kind[p] = 2, sx[p] = sy[p] = 0.f;
        return;
    }
    const unsigned id = (unsigned)(key & 0xFFFFFFFFull);
    const unsigned q = id >> 1;
    const int i = q % (P.w - 1), j = q / (P.w - 1);
    const int a = j * P.w + i, b = a + 1, c = a + P.w, d = c + 1;
    int k0 = a, k1 = b, k2 = d;
    float i0 = i, j0 = j, i1 = i + 1, j1 = j, i2 = i + 1, j2 = j + 1;
    if (id & 1u) k1 = d, k2 = c, i1 = i + 1, j1 = j + 1, i2 = i, j2 = j + 1;
    const int x = p % L.w, y = p / L.w;
    float w0, w1, w2;
    d_bary(fu[k0], fv[k0], fu[k1], fv[k1], fu[k2], fv[k2], (float)x, (float)y, w0, w1, w2);
    sx[p] = w0 * i0 + w1 * i1 + w2 * i2;
    sy[p] = w0 * j0 + w1 * j1 + w2 * j2;
    zt[p] = w0 * fz[k0] + w1 * fz[k1] + w2 * fz[k2];
    kind[p] = __uint_as_float((unsigned)(key >> 32)) >= 0.5f * kBehind ? 1 : 0;
}

__global__ void k_fill(DL L, DP P, DMo m, DSh S, const float* zt, unsigned char* kind, const float* mapx, const float* mapy, float* sx, float* sy,
                       unsigned* counters) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= L.w * L.h) return;
    const float INF = __int_as_float(0x7f800000);
    if (zt[p] != INF) {
        if (kind[p] == 1) atomicAdd(&counters[2], 1u);
        return;
    }
    atomicAdd(&counters[0], 1u);
    const int x = p % L.w, y = p / L.w, Sr = S.search;
    int best = -1;
    float bz = -1.f;
    for (int d = 1; d <= Sr && x - d >= 0; ++d) {
        const int k = p - d;
        if (zt[k] != INF && kind[k] != 1) {
            best = k, bz = zt[k];
            break;
        }
    }
    for (int d = 1; d <= Sr && x + d < L.w; ++d) {
        const int k = p + d;
        if (zt[k] != INF && kind[k] != 1) {
            if (zt[k] > bz) best = k, bz = zt[k];
            break;
        }
    }
    if (best < 0) {
        for (int d = 1; d <= Sr && y - d >= 0; ++d) {
            const int k = p - d * L.w;
            if (zt[k] != INF && kind[k] != 1) {
                best = k, bz = zt[k];
                break;
            }
        }
        for (int d = 1; d <= Sr && y + d < L.h; ++d) {
            const int k = p + d * L.w;
            if (zt[k] != INF && kind[k] != 1) {
                if (zt[k] > bz) best = k, bz = zt[k];
                break;
            }
        }
    }
    if (best < 0) {
        atomicAdd(&counters[1], 1u);
        kind[p] = 3;
        const float rx = (mapx[p] - P.cx) / P.f, ry = (mapy[p] - P.cy) / P.f;
        const float tau = S.base + ((y + 0.5f) / L.h - 0.5f) * S.R;
        const float Pt[3] = {rx, ry, 1.f};
        const float h = 0.5f * tau * tau;
        const float th[3] = {m.w[0] * tau + m.al[0] * h, m.w[1] * tau + m.al[1] * h, m.w[2] * tau + m.al[2] * h};
        float Q[3];
        d_rot(th, 1.f, Pt, Q);
        sx[p] = P.f * Q[0] / Q[2] + P.cx;
        sy[p] = P.f * Q[1] / Q[2] + P.cy;
        return;
    }
    sx[p] = sx[best];
    sy[p] = sy[best];
}

__global__ void k_sample(DL L, DP P, const unsigned char* __restrict__ img, const float* sx, const float* sy, float* acc) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= L.w * L.h) return;
    const float x = sx[p], y = sy[p];
    // cv::remap INTER_LINEAR, BORDER_REPLICATE: each neighbour clamped into the picture
    const float fx0 = floorf(x), fy0 = floorf(y);
    const float ax = x - fx0, ay = y - fy0;
    const int x0 = (int)fx0, y0 = (int)fy0;
    const int xa = min(max(x0, 0), P.w - 1), xb = min(max(x0 + 1, 0), P.w - 1);
    const int ya = min(max(y0, 0), P.h - 1), yb = min(max(y0 + 1, 0), P.h - 1);
    for (int c = 0; c < 3; ++c) {
        const float v00 = c_lut[img[(ya * P.w + xa) * 3 + c]], v01 = c_lut[img[(ya * P.w + xb) * 3 + c]];
        const float v10 = c_lut[img[(yb * P.w + xa) * 3 + c]], v11 = c_lut[img[(yb * P.w + xb) * 3 + c]];
        acc[p * 3 + c] += (v00 * (1.f - ax) + v01 * ax) * (1.f - ay) + (v10 * (1.f - ax) + v11 * ax) * ay;
    }
}

__global__ void k_travel(DL L, DP P, DMo m, DSh S, const float* depth, const float* su, const float* sv, float T, int step, unsigned* out) {
    const int gw = (P.w + step - 1) / step, gh = (P.h + step - 1) / step;
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= gw * gh) return;
    const int i = (g % gw) * step, j = (g / gw) * step;
    const int idx = j * P.w + i;
    float Z = depth[idx];
    if (!(Z > 0.f) || !isfinite(Z)) Z = S.far_m;
    const float Pt[3] = {(i - P.cx) / P.f * Z, (j - P.cy) / P.f * Z, Z};
    if (!(su[idx] == su[idx])) return;
    float ua, va, za, ub, vb, zb;
    if (!d_forward(L, m, S.R, S.base - T / 2, Pt, su[idx], sv[idx], ua, va, za)) return;
    if (!d_forward(L, m, S.R, S.base + T / 2, Pt, su[idx], sv[idx], ub, vb, zb)) return;
    if (!(ua >= 0 && ua <= L.w - 1 && va >= 0 && va <= L.h - 1)) return;
    const float t = hypotf(ub - ua, vb - va);
    atomicMax(out, __float_as_uint(t));
}

// ---- the scene's depth
struct DSc {
    int n_mesh, floor, sphere;
    float floor_half, sc[3], sr, far_m;
};

__device__ __forceinline__ float d_slab(const float o[3], const float d[3], const float* box) {
    float t0 = 0.f, t1 = __int_as_float(0x7f800000);
    for (int a = 0; a < 3; ++a) {
        const float inv = 1.f / d[a];
        float ta = (box[a] - o[a]) * inv, tb = (box[3 + a] - o[a]) * inv;
        if (ta > tb) {
            const float s = ta;
            ta = tb, tb = s;
        }
        t0 = fmaxf(t0, ta), t1 = fminf(t1, tb);
        if (t0 > t1) return __int_as_float(0x7f800000);
    }
    return t0;
}

__device__ __forceinline__ float d_tri(const float o[3], const float d[3], const float* v) {
    const float INF = __int_as_float(0x7f800000);
    const float e1[3] = {v[3] - v[0], v[4] - v[1], v[5] - v[2]}, e2[3] = {v[6] - v[0], v[7] - v[1], v[8] - v[2]};
    const float p[3] = {d[1] * e2[2] - d[2] * e2[1], d[2] * e2[0] - d[0] * e2[2], d[0] * e2[1] - d[1] * e2[0]};
    const float det = e1[0] * p[0] + e1[1] * p[1] + e1[2] * p[2];
    if (fabsf(det) < 1e-12f) return INF;
    const float inv = 1.f / det;
    const float s[3] = {o[0] - v[0], o[1] - v[1], o[2] - v[2]};
    const float u = (s[0] * p[0] + s[1] * p[1] + s[2] * p[2]) * inv;
    if (u < 0.f || u > 1.f) return INF;
    const float q[3] = {s[1] * e1[2] - s[2] * e1[1], s[2] * e1[0] - s[0] * e1[2], s[0] * e1[1] - s[1] * e1[0]};
    const float w = (d[0] * q[0] + d[1] * q[1] + d[2] * q[2]) * inv;
    if (w < 0.f || u + w > 1.f) return INF;
    const float t = (e2[0] * q[0] + e2[1] * q[1] + e2[2] * q[2]) * inv;
    return t > 1e-6f ? t : INF;
}

// the scene's depth: the camera's centre is subtracted from the scene on the host (the vertices are
// relative to it), so single precision keeps millimetres anywhere on a 50 m course; the floor is
// floor_d below the camera (NED down)
__global__ void k_depth(DP P, DSc S, float floor_d, const float* __restrict__ R, const float* __restrict__ tri, const float* __restrict__ box,
                         const int* __restrict__ first, const int* __restrict__ count, float* depth) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= P.w * P.h) return;
    const int i = idx % P.w, j = idx / P.w;
    const float x = (i - P.cx) / P.f, y = (j - P.cy) / P.f;
    const float d[3] = {R[0] * x + R[1] * y + R[2], R[3] * x + R[4] * y + R[5], R[6] * x + R[7] * y + R[8]};
    const float o[3] = {0.f, 0.f, 0.f};
    const float INF = __int_as_float(0x7f800000);
    float best = INF;
    if (S.floor && d[2] > 1e-9f) {                    // the floor floor_d below the camera (NED down)
        const float t = floor_d / d[2];
        const float pn = t * d[0] - S.sc[0], pe = t * d[1] - S.sc[1];
        if (t > 0.f && fabsf(pn) <= S.floor_half && fabsf(pe) <= S.floor_half) best = t;
    }
    if (S.sphere) {                                   // from inside: the far root
        const float oc[3] = {-S.sc[0], -S.sc[1], -S.sc[2]};
        const float A = d[0] * d[0] + d[1] * d[1] + d[2] * d[2], B = oc[0] * d[0] + oc[1] * d[1] + oc[2] * d[2];
        const float C = oc[0] * oc[0] + oc[1] * oc[1] + oc[2] * oc[2] - S.sr * S.sr;
        const float disc = B * B - A * C;
        if (disc >= 0.f) {
            const float t = (-B + sqrtf(disc)) / A;
            if (t > 0.f) best = fminf(best, t);
        }
    }
    for (int k = 0; k < S.n_mesh; ++k) {
        const float tb = d_slab(o, d, &box[6 * k]);
        if (!(tb < best)) continue;
        const int f0 = first[k], n = count[k];
        for (int q = f0; q < f0 + n; ++q) best = fminf(best, d_tri(o, d, &tri[9 * q]));
    }
    depth[idx] = best < INF ? best : S.far_m;
}

// ---- the sensor's kernels
// the opt-in gain / vignette (camera_stage.hpp SensorModel, scale_signal on the CPU): BGR interleaved linear, in place
__global__ void k_gain_vignette(float* acc, int w, int h, float blk, float gain, float vig) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= w * h) return;
    const float cx = 0.5f * (w - 1), cy = 0.5f * (h - 1);
    const float dx = (p % w) - cx, dy = (p / w) - cy;
    const float f = gain * (1.f - vig * (dx * dx + dy * dy) / (cx * cx + cy * cy));
    for (int c = 0; c < 3; ++c) acc[3 * p + c] = blk + (acc[3 * p + c] - blk) * f;
}

__device__ __forceinline__ int refl101(int i, int n) {
    if (n == 1) return 0;
    while (i < 0 || i >= n) i = i < 0 ? -i : 2 * n - 2 - i;
    return i;
}

template <int CH>
__global__ void k_blur_h(const float* in, float* out, int w, int h, int r, int which, float scale) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= w * h) return;
    const int x = p % w, y = p / w;
    const float* k = which == 1 ? c_k1 : c_k2;
    for (int c = 0; c < CH; ++c) {
        float s = 0.f;
        for (int t = -r; t <= r; ++t) s += k[t + r] * in[(y * w + refl101(x + t, w)) * CH + c];
        out[p * CH + c] = s * scale;
    }
}

template <int CH>
__global__ void k_blur_v(const float* in, float* out, int w, int h, int r, int which) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= w * h) return;
    const int x = p % w, y = p / w;
    const float* k = which == 1 ? c_k1 : c_k2;
    for (int c = 0; c < CH; ++c) {
        float s = 0.f;
        for (int t = -r; t <= r; ++t) s += k[t + r] * in[(refl101(y + t, h) * w + x) * CH + c];
        out[p * CH + c] = s;
    }
}

__device__ __forceinline__ unsigned long long d_mix(unsigned long long z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

// noise, then T: lin -> 8 bits
__global__ void k_noise_tone(const float* lin, unsigned char* out, int n, float a, float b, unsigned long long seed, unsigned long long frame,
                             float gamma, float beta) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n) return;
    const float ig = 1.f / gamma, ib = 1.f / (1.f - beta);
    for (int c = 0; c < 3; ++c) {
        float l = lin[p * 3 + c];
        if (a > 0.f || b > 0.f) {
            const unsigned long long h = d_mix(seed * 0x9E3779B97F4A7C15ull ^ (frame + 1) * 0xD1B54A32D192ED03ull ^
                                               ((unsigned long long)(p * 3 + c) + 1) * 0x8CB92BA72F3D8DD7ull);
            const float u1 = ((h >> 40) + 1.f) * (1.f / 16777217.f), u2 = ((h & 0xFFFFFFull) + 0.5f) * (1.f / 16777216.f);
            const float g = sqrtf(-2.f * logf(u1)) * cospif(2.f * u2);
            l += sqrtf(fmaxf(a * l + b, 0.f)) * g;
        }
        const float x = fmaxf(0.f, (l / 255.f - beta) * ib);
        const float d = rintf(255.f * powf(x, ig));
        out[p * 3 + c] = (unsigned char)fminf(255.f, fmaxf(0.f, d));
    }
}

// OpenCV's 8-bit BGR <-> YCrCb (its integer coefficients, checked against cv2 4.5.4: exact)
__device__ __forceinline__ unsigned char sat8(int v) { return (unsigned char)min(255, max(0, v)); }
__global__ void k_to_ycc(const unsigned char* bgr, unsigned char* Y, float* cr, float* cb, int n) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n) return;
    const int B = bgr[p * 3], G = bgr[p * 3 + 1], R = bgr[p * 3 + 2];
    const int y = (B * 1868 + G * 9617 + R * 4899 + 8192) >> 14;
    Y[p] = (unsigned char)y;
    cr[p] = sat8(((R - y) * 11682 + (128 << 14) + 8192) >> 14);
    cb[p] = sat8(((B - y) * 9241 + (128 << 14) + 8192) >> 14);
}
__global__ void k_from_ycc(const unsigned char* Y, const float* cr, const float* cb, unsigned char* bgr, int n) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n) return;
    const int y = Y[p];
    const int Cr = (int)fminf(255.f, fmaxf(0.f, rintf(cr[p]))) - 128, Cb = (int)fminf(255.f, fmaxf(0.f, rintf(cb[p]))) - 128;
    bgr[p * 3] = sat8(y + ((Cb * 29049 + 8192) >> 14));
    bgr[p * 3 + 1] = sat8(y + ((Cr * -11698 + Cb * -5636 + 8192) >> 14));
    bgr[p * 3 + 2] = sat8(y + ((Cr * 22987 + 8192) >> 14));
}
// 4:2:0 on one chroma plane in place: the 2 x 2 mean (cv::resize INTER_AREA at 1/2), bilinear back
// (cv::resize INTER_LINEAR at 2: x_src = x / 2 - 0.25, clamped at the borders)
__global__ void k_half(const float* in, float* half, int w, int h) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    const int hw = w / 2, hh = h / 2;
    if (p >= hw * hh) return;
    const int x = p % hw, y = p / hw;
    half[p] = (in[(2 * y) * w + 2 * x] + in[(2 * y) * w + 2 * x + 1] + in[(2 * y + 1) * w + 2 * x] + in[(2 * y + 1) * w + 2 * x + 1]) * 0.25f;
}
__global__ void k_up(const float* half, float* out, int w, int h) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= w * h) return;
    const int hw = w / 2, hh = h / 2;
    const int x = p % w, y = p / w;
    float sxf = (x + 0.5f) * 0.5f - 0.5f, syf = (y + 0.5f) * 0.5f - 0.5f;
    int x0 = (int)floorf(sxf), y0 = (int)floorf(syf);
    float fx = sxf - x0, fy = syf - y0;
    if (x0 < 0) x0 = 0, fx = 0.f;
    if (x0 >= hw - 1) x0 = hw - 1, fx = 0.f;
    if (y0 < 0) y0 = 0, fy = 0.f;
    if (y0 >= hh - 1) y0 = hh - 1, fy = 0.f;
    const int x1 = min(x0 + 1, hw - 1), y1 = min(y0 + 1, hh - 1);
    const float a = half[y0 * hw + x0] * (1.f - fx) + half[y0 * hw + x1] * fx;
    const float b = half[y1 * hw + x0] * (1.f - fx) + half[y1 * hw + x1] * fx;
    out[p] = a * (1.f - fy) + b * fy;
}

inline int blocks(long n, int t = 256) { return static_cast<int>((n + t - 1) / t); }

}  // namespace

bool gpu_available(std::string* why) {
    int n = 0;
    const cudaError_t e = cudaGetDeviceCount(&n);
    if (e != cudaSuccess || n == 0) {
        if (why) *why = e != cudaSuccess ? cudaGetErrorString(e) : "no CUDA device";
        return false;
    }
    return true;
}

struct GpuStage::Impl {
    Lens lens;
    Pinhole pin;
    DL L;
    DP P;
    long np = 0, no = 0;
    unsigned char *render = nullptr, *out8 = nullptr, *Y = nullptr, *kind = nullptr;
    float *depth = nullptr, *su = nullptr, *sv = nullptr, *fu = nullptr, *fv = nullptr, *fz = nullptr;
    float *sx = nullptr, *sy = nullptr, *zt = nullptr, *acc = nullptr, *tmp = nullptr, *mapx = nullptr, *mapy = nullptr;
    float *cr = nullptr, *cb = nullptr, *ctmp = nullptr, *chalf = nullptr, *R9 = nullptr;
    unsigned long long* keys = nullptr;
    unsigned* counters = nullptr;
    float *tri = nullptr, *box = nullptr;
    int *first = nullptr, *count = nullptr;
    Scene scene;
    bool has_scene = false;
    std::vector<float> lut_g;
    double lut_gamma = -1, lut_beta = -1;

    void lut(double gamma, double beta) {
        if (gamma == lut_gamma && beta == lut_beta) return;
        lut_g = linear_lut(gamma, beta);
        CK(cudaMemcpyToSymbol(c_lut, lut_g.data(), 256 * sizeof(float)));
        lut_gamma = gamma, lut_beta = beta;
    }
};

GpuStage::GpuStage(const Lens& lens, const Pinhole& pin, const cv::Mat& map_x, const cv::Mat& map_y) : d_(new Impl) {
    std::string why;
    if (!gpu_available(&why)) {
        delete d_;
        throw std::runtime_error("camera_stage_cuda: " + why);
    }
    Impl& d = *d_;
    d.lens = lens, d.pin = pin;
    d.L = DL{lens.w, lens.h, (float)lens.fx, (float)lens.fy, (float)lens.cx, (float)lens.cy, (float)lens.k1, (float)lens.k2,
             (float)lens.p1, (float)lens.p2, (float)lens.k3, (float)lens.r2_max};
    d.P = DP{pin.w, pin.h, (float)pin.f, (float)pin.cx, (float)pin.cy};
    d.np = static_cast<long>(pin.w) * pin.h, d.no = static_cast<long>(lens.w) * lens.h;
    CK(cudaMalloc(&d.render, d.np * 3));
    CK(cudaMalloc(&d.depth, d.np * 4));
    CK(cudaMalloc(&d.su, d.np * 4));
    CK(cudaMalloc(&d.sv, d.np * 4));
    CK(cudaMalloc(&d.fu, d.np * 4));
    CK(cudaMalloc(&d.fv, d.np * 4));
    CK(cudaMalloc(&d.fz, d.np * 4));
    CK(cudaMalloc(&d.keys, d.no * 8));
    CK(cudaMalloc(&d.sx, d.no * 4));
    CK(cudaMalloc(&d.sy, d.no * 4));
    CK(cudaMalloc(&d.zt, d.no * 4));
    CK(cudaMalloc(&d.kind, d.no));
    CK(cudaMalloc(&d.acc, d.no * 12));
    CK(cudaMalloc(&d.tmp, d.no * 12));
    CK(cudaMalloc(&d.out8, d.no * 3));
    CK(cudaMalloc(&d.Y, d.no));
    CK(cudaMalloc(&d.cr, d.no * 4));
    CK(cudaMalloc(&d.cb, d.no * 4));
    CK(cudaMalloc(&d.ctmp, d.no * 4));
    CK(cudaMalloc(&d.chalf, d.no));     // (w/2)(h/2) floats = no bytes
    CK(cudaMalloc(&d.mapx, d.no * 4));
    CK(cudaMalloc(&d.mapy, d.no * 4));
    CK(cudaMalloc(&d.R9, 9 * 4));
    CK(cudaMalloc(&d.counters, 8 * 4));
    cv::Mat mx = map_x.isContinuous() ? map_x : map_x.clone(), my = map_y.isContinuous() ? map_y : map_y.clone();
    CK(cudaMemcpy(d.mapx, mx.data, d.no * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.mapy, my.data, d.no * 4, cudaMemcpyHostToDevice));
    // the static place of each render pixel (the CPU Stage's su_/sv_, in single precision)
    std::vector<float> su(d.np, std::numeric_limits<float>::quiet_NaN()), sv(d.np, std::numeric_limits<float>::quiet_NaN());
    for (int j = 0; j < pin.h; ++j)
        for (int i = 0; i < pin.w; ++i) {
            const double x = (i - pin.cx) / pin.f, y = (j - pin.cy) / pin.f, r2 = x * x + y * y;
            if (!(r2 <= lens.r2_max)) continue;
            const double rad = 1.0 + lens.k1 * r2 + lens.k2 * r2 * r2 + lens.k3 * r2 * r2 * r2;
            const double xd = x * rad + 2.0 * lens.p1 * x * y + lens.p2 * (r2 + 2.0 * x * x);
            const double yd = y * rad + lens.p1 * (r2 + 2.0 * y * y) + 2.0 * lens.p2 * x * y;
            su[static_cast<size_t>(j) * pin.w + i] = static_cast<float>(lens.fx * xd + lens.cx);
            sv[static_cast<size_t>(j) * pin.w + i] = static_cast<float>(lens.fy * yd + lens.cy);
        }
    CK(cudaMemcpy(d.su, su.data(), d.np * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.sv, sv.data(), d.np * 4, cudaMemcpyHostToDevice));
    CK(cudaMemset(d.depth, 0, d.np * 4));
}

GpuStage::~GpuStage() {
    if (!d_) return;
    for (void* p : {(void*)d_->render, (void*)d_->depth, (void*)d_->su, (void*)d_->sv, (void*)d_->fu, (void*)d_->fv, (void*)d_->fz,
                    (void*)d_->keys, (void*)d_->sx, (void*)d_->sy, (void*)d_->zt, (void*)d_->kind, (void*)d_->acc, (void*)d_->tmp,
                    (void*)d_->out8, (void*)d_->Y, (void*)d_->cr, (void*)d_->cb, (void*)d_->ctmp, (void*)d_->chalf, (void*)d_->mapx,
                    (void*)d_->mapy, (void*)d_->R9, (void*)d_->counters, (void*)d_->tri, (void*)d_->box, (void*)d_->first,
                    (void*)d_->count})
        if (p) cudaFree(p);
    delete d_;
}

void GpuStage::set_scene(const Scene& s) {
    Impl& d = *d_;
    d.scene = s;
    for (void* p : {(void*)d.tri, (void*)d.box, (void*)d.first, (void*)d.count})
        if (p) cudaFree(p);
    d.tri = d.box = nullptr, d.first = d.count = nullptr;
    const size_t nt = s.tri.size(), nm = s.mesh_first.size();
    CK(cudaMalloc(&d.tri, std::max<size_t>(nt, 9) * 4));
    CK(cudaMalloc(&d.box, std::max<size_t>(6 * nm, 6) * 4));
    CK(cudaMalloc(&d.first, std::max<size_t>(nm, 1) * 4));
    CK(cudaMalloc(&d.count, std::max<size_t>(nm, 1) * 4));
    if (nm) {
        CK(cudaMemcpy(d.first, s.mesh_first.data(), nm * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d.count, s.mesh_count.data(), nm * 4, cudaMemcpyHostToDevice));
    }
    d.has_scene = true;
}

void GpuStage::scene_depth(const double R_wc[9], const double c[3]) {
    Impl& d = *d_;
    if (!d.has_scene) throw std::runtime_error("camera_stage_cuda: scene_depth before set_scene");
    const Scene& s = d.scene;
    // the scene relative to the camera's centre, in single precision
    std::vector<float> tri(s.tri.size()), box(s.mesh_box.size());
    for (size_t k = 0; k < s.tri.size(); ++k) tri[k] = static_cast<float>(s.tri[k] - c[k % 3]);
    for (size_t k = 0; k < s.mesh_box.size(); ++k) box[k] = static_cast<float>(s.mesh_box[k] - c[k % 3]);
    if (!tri.empty()) CK(cudaMemcpy(d.tri, tri.data(), tri.size() * 4, cudaMemcpyHostToDevice));
    if (!box.empty()) CK(cudaMemcpy(d.box, box.data(), box.size() * 4, cudaMemcpyHostToDevice));
    float R[9];
    for (int k = 0; k < 9; ++k) R[k] = static_cast<float>(R_wc[k]);
    CK(cudaMemcpy(d.R9, R, 36, cudaMemcpyHostToDevice));
    DSc S{static_cast<int>(s.mesh_first.size()), s.floor ? 1 : 0, s.sphere ? 1 : 0, static_cast<float>(s.floor_half),
          {static_cast<float>(s.sphere_c[0] - c[0]), static_cast<float>(s.sphere_c[1] - c[1]), static_cast<float>(s.sphere_c[2] - c[2])},
          static_cast<float>(s.sphere_r), static_cast<float>(s.far_m)};
    k_depth<<<blocks(d.np), 256>>>(d.P, S, static_cast<float>(-c[2]), d.R9, d.tri, d.box, d.first, d.count, d.depth);
    CK(cudaGetLastError());
}

void GpuStage::set_depth(const cv::Mat& depth) {
    if (depth.type() != CV_32FC1 || depth.rows != d_->pin.h || depth.cols != d_->pin.w)
        throw std::invalid_argument("camera_stage_cuda: the depth must be CV_32FC1 at the pinhole's size");
    cv::Mat z = depth.isContinuous() ? depth : depth.clone();
    CK(cudaMemcpy(d_->depth, z.data, d_->np * 4, cudaMemcpyHostToDevice));
}

cv::Mat GpuStage::depth() const {
    cv::Mat z(d_->pin.h, d_->pin.w, CV_32FC1);
    CK(cudaMemcpy(z.data, d_->depth, d_->np * 4, cudaMemcpyDeviceToHost));
    return z;
}

namespace {
DSh shutter_dev(const Lens& lens, const Shutter& sh, const Motion& m, double e, double zmin) {
    auto n3 = [](const double a[3]) { return std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]); };
    const double wn = n3(m.omega), vn = n3(m.v), an = n3(m.alpha), cn = n3(m.accel);
    const double base = sh.t_offset_s + e;
    const double t_max = std::fabs(base) + std::fabs(sh.readout_s) / 2 + 1e-6;
    const double reach = 1.5 * std::max(lens.fx, lens.fy) * (1.0 + lens.r2_max) *
                         ((wn + 0.5 * an * t_max) * t_max + (vn + 0.5 * cn * t_max) * t_max / zmin) + 4.0;
    return DSh{static_cast<float>(sh.readout_s), static_cast<float>(base), static_cast<float>(reach), static_cast<float>(sh.far_m),
               static_cast<float>(sh.depth_ratio), static_cast<float>(sh.stretch_px * sh.stretch_px), kBehind, sh.hole_search_px};
}
DMo motion_dev(const Motion& m) {
    DMo d;
    for (int i = 0; i < 3; ++i)
        d.w[i] = (float)m.omega[i], d.v[i] = (float)m.v[i], d.al[i] = (float)m.alpha[i], d.ac[i] = (float)m.accel[i];
    return d;
}
}  // namespace

namespace {
// the smallest depth in the frame (the translation's reach), a reduction on the host's side of a
// coarse download: every 8th pixel of every 8th row
double depth_floor(const float* dz, const Pinhole& pin) {
    std::vector<float> rows(static_cast<size_t>((pin.h + 7) / 8) * pin.w);
    CK(cudaMemcpy2D(rows.data(), pin.w * 4, dz, 8 * pin.w * 4, pin.w * 4, (pin.h + 7) / 8, cudaMemcpyDeviceToHost));
    float m = std::numeric_limits<float>::infinity();
    for (size_t k = 0; k < rows.size(); k += 8)
        if (rows[k] > 0 && rows[k] < m) m = rows[k];
    return std::max(0.05, std::isfinite(m) ? static_cast<double>(m) * 0.5 : 0.05);    // a coarse grid: half of it, to be safe
}
}  // namespace

void GpuStage::source_map(const Motion& m, const Shutter& sh, double e, cv::Mat& mx, cv::Mat& my, cv::Mat* kind, Stats* st) {
    Impl& d = *d_;
    const auto t0 = std::chrono::steady_clock::now();
    const DSh S = shutter_dev(d.lens, sh, m, e, depth_floor(d.depth, d.pin));
    const DMo M = motion_dev(m);
    CK(cudaMemset(d.keys, 0xFF, d.no * 8));
    CK(cudaMemset(d.counters, 0, 8 * 4));
    k_forward<<<blocks(d.np), 256>>>(d.L, d.P, M, S, d.depth, d.su, d.sv, d.fu, d.fv, d.fz);
    k_raster<<<blocks(static_cast<long>(d.pin.w - 1) * (d.pin.h - 1)), 256>>>(d.L, d.P, S, d.fu, d.fv, d.fz, d.keys);
    k_resolve<<<blocks(d.no), 256>>>(d.L, d.P, d.fu, d.fv, d.fz, d.keys, d.sx, d.sy, d.zt, d.kind);
    k_fill<<<blocks(d.no), 256>>>(d.L, d.P, M, S, d.zt, d.kind, d.mapx, d.mapy, d.sx, d.sy, d.counters);
    CK(cudaGetLastError());
    mx.create(d.lens.h, d.lens.w, CV_32FC1);
    my.create(d.lens.h, d.lens.w, CV_32FC1);
    CK(cudaMemcpy(mx.data, d.sx, d.no * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(my.data, d.sy, d.no * 4, cudaMemcpyDeviceToHost));
    if (kind) {
        kind->create(d.lens.h, d.lens.w, CV_8UC1);
        CK(cudaMemcpy(kind->data, d.kind, d.no, cudaMemcpyDeviceToHost));
    }
    unsigned c[8];
    CK(cudaMemcpy(c, d.counters, 32, cudaMemcpyDeviceToHost));
    if (st) st->holes += c[0], st->unrecorded += c[1], st->stretched += c[2], st->ms_warp += ms_since(t0);
}

namespace {
__global__ void k_scale(float* v, long n, float s) {
    const long p = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (p < n) v[p] *= s;
}
__global__ void k_copy_static(const float* mapx, const float* mapy, float* sx, float* sy, unsigned char* kind, int n) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < n) sx[p] = mapx[p], sy[p] = mapy[p], kind[p] = 0;
}
bool moves(const Motion& m) {
    for (int i = 0; i < 3; ++i)
        if (m.omega[i] != 0 || m.v[i] != 0 || m.alpha[i] != 0 || m.accel[i] != 0) return true;
    return false;
}
}  // namespace

// The warp and the exposure, the average left in linear light in d.acc. Returns the instants' count.
int run_expose(GpuStage::Impl& d, const cv::Mat& render_bgr, const Motion& m, const Shutter& sh, double gamma, double beta, Stats* st) {
    if (render_bgr.type() != CV_8UC3 || render_bgr.rows != d.pin.h || render_bgr.cols != d.pin.w)
        throw std::invalid_argument("camera_stage_cuda: the render must be CV_8UC3 at the pinhole's size");
    const auto t0 = std::chrono::steady_clock::now();
    d.lut(gamma, beta);
    cv::Mat r = render_bgr.isContinuous() ? render_bgr : render_bgr.clone();
    CK(cudaMemcpy(d.render, r.data, d.np * 3, cudaMemcpyHostToDevice));
    const bool still = !moves(m) && !sh.force_raster;
    const double zmin = still ? 1.0 : depth_floor(d.depth, d.pin);
    const DMo M = motion_dev(m);
    // the exposure's instants, from the travel over a grid of the render (Stage::instants)
    double L = 0;
    if (sh.exposure_s > 0 && !still) {
        const DSh S0 = shutter_dev(d.lens, sh, m, 0.0, zmin);
        CK(cudaMemset(d.counters, 0, 32));
        const int step = 16, gw = (d.pin.w + step - 1) / step, gh = (d.pin.h + step - 1) / step;
        k_travel<<<blocks(static_cast<long>(gw) * gh), 256>>>(d.L, d.P, M, S0, d.depth, d.su, d.sv, static_cast<float>(sh.exposure_s), step,
                                                             d.counters + 7);
        unsigned bits = 0;
        CK(cudaMemcpy(&bits, d.counters + 7, 4, cudaMemcpyDeviceToHost));
        float f;
        std::memcpy(&f, &bits, 4);
        L = f;
    }
    const int n = instant_count(L, sh);
    CK(cudaMemset(d.acc, 0, d.no * 12));
    // the counters summed over the instants on the device, read once: a read per instant stalled the loop on the host
    CK(cudaMemset(d.counters, 0, 7 * 4));
    Stats local;
    for (int k = 0; k < n; ++k) {
        const double e = n == 1 ? 0.0 : -sh.exposure_s / 2 + sh.exposure_s * k / (n - 1);
        if (still) {
            k_copy_static<<<blocks(d.no), 256>>>(d.mapx, d.mapy, d.sx, d.sy, d.kind, static_cast<int>(d.no));
        } else {
            const DSh S = shutter_dev(d.lens, sh, m, e, zmin);
            CK(cudaMemset(d.keys, 0xFF, d.no * 8));
            k_forward<<<blocks(d.np), 256>>>(d.L, d.P, M, S, d.depth, d.su, d.sv, d.fu, d.fv, d.fz);
            k_raster<<<blocks(static_cast<long>(d.pin.w - 1) * (d.pin.h - 1)), 256>>>(d.L, d.P, S, d.fu, d.fv, d.fz, d.keys);
            k_resolve<<<blocks(d.no), 256>>>(d.L, d.P, d.fu, d.fv, d.fz, d.keys, d.sx, d.sy, d.zt, d.kind);
            k_fill<<<blocks(d.no), 256>>>(d.L, d.P, M, S, d.zt, d.kind, d.mapx, d.mapy, d.sx, d.sy, d.counters);
        }
        k_sample<<<blocks(d.no), 256>>>(d.L, d.P, d.render, d.sx, d.sy, d.acc);
        CK(cudaGetLastError());
    }
    if (!still) {
        unsigned c[3];
        CK(cudaMemcpy(c, d.counters, 12, cudaMemcpyDeviceToHost));
        local.holes += c[0], local.unrecorded += c[1], local.stretched += c[2];
    }
    if (n > 1) k_scale<<<blocks(d.no * 3), 256>>>(d.acc, d.no * 3, 1.0f / n);
    if (st) {
        CK(cudaDeviceSynchronize());
        local.n_sub = n, local.L_px = L, local.ms_warp = ms_since(t0);
        *st = local;
    }
    return n;
}

cv::Mat GpuStage::expose(const cv::Mat& render_bgr, const Motion& m, const Shutter& sh, double gamma, double beta, Stats* st) {
    Impl& d = *d_;
    run_expose(d, render_bgr, m, sh, gamma, beta, st);
    cv::Mat lin(d.lens.h, d.lens.w, CV_32FC3);
    CK(cudaMemcpy(lin.data, d.acc, d.no * 12, cudaMemcpyDeviceToHost));
    return lin;
}

namespace {
// OpenCV's GaussianBlur kernel for a float picture (ksize = round(8 sigma + 1) | 1, its own
// getGaussianKernel) into constant memory slot `which`; returns the radius
int load_kernel(double sigma, int which) {
    const int k = cvRound(sigma * 8 + 1) | 1;
    const int cap = which == 1 ? 64 : 128;
    if (k > cap - 1) throw std::invalid_argument("camera_stage_cuda: a Gaussian of sigma " + std::to_string(sigma) + " is too wide");
    const cv::Mat g = cv::getGaussianKernel(k, sigma, CV_32F);
    std::vector<float> v(g.begin<float>(), g.end<float>());
    if (which == 1)
        CK(cudaMemcpyToSymbol(c_k1, v.data(), v.size() * 4));
    else
        CK(cudaMemcpyToSymbol(c_k2, v.data(), v.size() * 4));
    return k / 2;
}

void blur_plane(float* p, float* tmp, int w, int h, double sigma) {
    const int r = load_kernel(sigma, 2);
    const long n = static_cast<long>(w) * h;
    k_blur_h<1><<<blocks(n), 256>>>(p, tmp, w, h, r, 2, 1.f);
    k_blur_v<1><<<blocks(n), 256>>>(tmp, p, w, h, r, 2);
}
}  // namespace

// the sensor on the linear picture in d.acc -> 8-bit BGR in d.out8
void run_sensor(GpuStage::Impl& d, const SensorModel& s, uint64_t frame) {
    const int w = d.lens.w, h = d.lens.h;
    const long n = d.no;
    if (sensor_scales(s))           // opt-in, skipped when off (every earlier picture unchanged)
        k_gain_vignette<<<blocks(n), 256>>>(d.acc, w, h, static_cast<float>(255.0 * s.beta), static_cast<float>(s.gain),
                                            static_cast<float>(s.vignette));
    if (s.extra_var_x > 0 || s.extra_var_y > 0) {   // match flight sharpness's frame (camera_stage.hpp SensorModel): x's kernel in
        const double p2 = s.psf_sigma * s.psf_sigma;  // slot 1, y's in slot 2 (the chroma blur below loads its own after)
        const int rx = load_kernel(std::sqrt(p2 + std::max(s.extra_var_x, 0.0)), 1);
        const int ry = load_kernel(std::sqrt(p2 + std::max(s.extra_var_y, 0.0)), 2);
        k_blur_h<3><<<blocks(n), 256>>>(d.acc, d.tmp, w, h, rx, 1, 1.f);
        k_blur_v<3><<<blocks(n), 256>>>(d.tmp, d.acc, w, h, ry, 2);
    } else if (s.psf_sigma > 0) {
        const int r = load_kernel(s.psf_sigma, 1);
        k_blur_h<3><<<blocks(n), 256>>>(d.acc, d.tmp, w, h, r, 1, 1.f);
        k_blur_v<3><<<blocks(n), 256>>>(d.tmp, d.acc, w, h, r, 1);
    }
    k_noise_tone<<<blocks(n), 256>>>(d.acc, d.out8, static_cast<int>(n), static_cast<float>(s.a), static_cast<float>(s.b), s.seed, frame,
                                     static_cast<float>(s.gamma), static_cast<float>(s.beta));
    if (s.chroma_sigma > 0) {
        k_to_ycc<<<blocks(n), 256>>>(d.out8, d.Y, d.cr, d.cb, static_cast<int>(n));
        blur_plane(d.cr, d.ctmp, w, h, s.chroma_sigma);
        blur_plane(d.cb, d.ctmp, w, h, s.chroma_sigma);
        k_from_ycc<<<blocks(n), 256>>>(d.Y, d.cr, d.cb, d.out8, static_cast<int>(n));
    }
    if (s.yuv420) {
        if (w % 2 || h % 2) throw std::invalid_argument("camera_stage_cuda: 4:2:0 needs an even size");
        k_to_ycc<<<blocks(n), 256>>>(d.out8, d.Y, d.cr, d.cb, static_cast<int>(n));
        for (float* c : {d.cr, d.cb}) {
            k_half<<<blocks(n / 4), 256>>>(c, d.chalf, w, h);
            k_up<<<blocks(n), 256>>>(d.chalf, c, w, h);
        }
        k_from_ycc<<<blocks(n), 256>>>(d.Y, d.cr, d.cb, d.out8, static_cast<int>(n));
    }
    CK(cudaGetLastError());
}

cv::Mat GpuStage::sensor(const cv::Mat& lin, const SensorModel& s, uint64_t frame) {
    Impl& d = *d_;
    if (lin.type() != CV_32FC3 || lin.rows != d.lens.h || lin.cols != d.lens.w)
        throw std::invalid_argument("camera_stage_cuda: the linear picture must be CV_32FC3 at the lens's size");
    if (!s.cn_levels.empty() || !s.rn_levels.empty()) return apply_sensor(lin, s, frame);
    cv::Mat l = lin.isContinuous() ? lin : lin.clone();
    CK(cudaMemcpy(d.acc, l.data, d.no * 12, cudaMemcpyHostToDevice));
    run_sensor(d, s, frame);
    cv::Mat out(d.lens.h, d.lens.w, CV_8UC3);
    CK(cudaMemcpy(out.data, d.out8, d.no * 3, cudaMemcpyDeviceToHost));
    return out;
}

cv::Mat GpuStage::frame(const cv::Mat& render_bgr, const Motion& m, const Shutter& sh, const SensorModel* sensor, uint64_t frame, Stats* st) {
    Impl& d = *d_;
    const SensorModel plain;
    const double gamma = sensor ? sensor->gamma : plain.gamma, beta = sensor ? sensor->beta : plain.beta;
    run_expose(d, render_bgr, m, sh, gamma, beta, st);
    const auto t1 = std::chrono::steady_clock::now();
    cv::Mat out(d.lens.h, d.lens.w, CV_8UC3);
    if (sensor && (!sensor->cn_levels.empty() || !sensor->rn_levels.empty())) {
        // the 9009/9010 fits' chroma and per-channel noise: the CPU sensor on the downloaded picture
        cv::Mat lin(d.lens.h, d.lens.w, CV_32FC3);
        CK(cudaMemcpy(lin.data, d.acc, d.no * 12, cudaMemcpyDeviceToHost));
        out = apply_sensor(lin, *sensor, frame);
    } else {
        SensorModel s = sensor ? *sensor : plain;
        if (!sensor) s.psf_sigma = 0, s.a = 0, s.b = 0, s.chroma_sigma = 0, s.yuv420 = false, s.extra_var_x = 0, s.extra_var_y = 0;
        run_sensor(d, s, frame);
        CK(cudaMemcpy(out.data, d.out8, d.no * 3, cudaMemcpyDeviceToHost));
    }
    if (st) st->ms_sensor = ms_since(t1);
    return out;
}

}  // namespace simcam
