// exposure_norm.cpp -- DET_V3_EXPOSURE_NORM (exposure_norm.hpp).
#include "exposure_norm.hpp"
#include "gate_v2_core.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/core/hal/intrin.hpp>
#include <opencv2/imgproc.hpp>

namespace gv2 {

namespace {

void check(const cv::Mat& img) {
    if (img.type() != CV_8UC3) throw std::invalid_argument("exposure_norm: an HxWx3 uint8 BGR image");
}

double normalise_global(const cv::Mat& img, const ExposureNormConfig& c, cv::Mat& out) {
    const double b = frame_brightness(img, c.stride);
    if (!(b > c.ref) || !(b > c.above)) return 1.0;
    const double g = c.ref / b;               // < 1
    cv::Mat lut(1, 256, CV_8U);
    uint8_t* t = lut.ptr<uint8_t>(0);
    for (int v = 0; v < 256; v++) {
        const long q = static_cast<long>(std::floor(static_cast<double>(v) * g + 0.5));
        t[v] = static_cast<uint8_t>(std::min<long>(255, std::max<long>(0, q)));
    }
    cv::Mat dst;
    cv::LUT(img, lut, dst);
    out = dst;
    return g;
}

cv::Mat smoothed_map(const cv::Mat& img, double sigma_px) {
    const int H = img.rows, W = img.cols;
    cv::Mat V(H, W, CV_32F);
    for (int y = 0; y < H; y++) {
        const uint8_t* p = img.ptr<uint8_t>(y);
        float* v = V.ptr<float>(y);
        for (int x = 0; x < W; x++) v[x] = static_cast<float>(std::max(std::max(p[3 * x], p[3 * x + 1]), p[3 * x + 2]));
    }
    cv::Mat small;
    cv::resize(V, small, cv::Size((W + 4) / 8, (H + 4) / 8), 0, 0, cv::INTER_AREA);
    cv::GaussianBlur(small, small, cv::Size(0, 0), sigma_px / 8.0);
    return small;
}

// v3_fast(): the same map without the full-frame float plane -- max(B, G, R) and INTER_AREA's weights (OpenCV's
// computeResizeAreaTab, both axes) folded into one pass over the bytes. The sums run in another order than cv::resize's, so the
// map agrees to float rounding, not bit for bit (the works bar, not byte identity, judges it); test_v3_runs checks the agreement.
struct AreaTab {
    std::vector<int> di, si;
    std::vector<float> a;
};

void area_tab(int ssize, int dsize, AreaTab& t) {
    const double scale = static_cast<double>(ssize) / dsize;
    t.di.clear(); t.si.clear(); t.a.clear();
    for (int dx = 0; dx < dsize; dx++) {
        const double fsx1 = dx * scale, fsx2 = fsx1 + scale;
        const double cell = std::min(scale, ssize - fsx1);
        int sx1 = static_cast<int>(std::ceil(fsx1)), sx2 = static_cast<int>(std::floor(fsx2));
        sx2 = std::min(sx2, ssize - 1);
        sx1 = std::min(sx1, sx2);
        auto add = [&](int s, double w) { t.di.push_back(dx); t.si.push_back(s); t.a.push_back(static_cast<float>(w)); };
        if (sx1 - fsx1 > 1e-3) add(sx1 - 1, (sx1 - fsx1) / cell);
        for (int sx = sx1; sx < sx2; sx++) add(sx, 1.0 / cell);
        if (fsx2 - sx2 > 1e-3) add(sx2, std::min(std::min(fsx2 - sx2, 1.0), cell) / cell);
    }
}

cv::Mat smoothed_map_fast(const cv::Mat& img, double sigma_px) {
    const int H = img.rows, W = img.cols, w = (W + 4) / 8, h = (H + 4) / 8;
    thread_local AreaTab xt, yt;
    thread_local int tw = -1, th = -1;
    if (tw != W || th != H) {
        area_tab(W, w, xt);
        area_tab(H, h, yt);
        tw = W;
        th = H;
    }
    // x8: the column table is W = 8 w, every output column the mean of 8 whole source columns (weight 1 / 8, sources 8 dx ..
    // 8 dx + 7: the 960 px tap). Then a column's sum of the products 0.125 m (each exact: m <= 255) is exact in float in any
    // order (multiples of 1 / 8 up to 255 need 11 bits), so it is the integer sum of the 8 maxima times 0.125f, bit for bit the
    // sequential sum below; the maxima and their sums of 8 come 16 pixels at a time (OpenCV's universal intrinsics, integers).
    thread_local bool x8 = false;
    if (tw == W && xt.si.size() == static_cast<size_t>(8 * w) && W == 8 * w) {
        x8 = true;
        for (size_t j = 0; j < xt.si.size() && x8; j++)
            x8 = xt.di[j] == static_cast<int>(j / 8) && xt.si[j] == static_cast<int>(j) && xt.a[j] == 0.125f;
    } else {
        x8 = false;
    }
    cv::Mat small = cv::Mat::zeros(h, w, CV_32F);
    thread_local std::vector<float> row;
    row.assign(static_cast<size_t>(w), 0.0f);
    thread_local std::vector<uint8_t> mx;
    mx.resize(static_cast<size_t>(W));
    size_t k = 0;
    const size_t ny = yt.si.size(), nx = xt.si.size();
    for (int y = 0; y < H && k < ny; y++) {
        if (yt.si[k] != y) continue;                    // a row no output cell reads (never, for a shrink)
        const uint8_t* p = img.ptr<uint8_t>(y);
        if (x8) {
            int x = 0;
#if CV_SIMD128
            for (; x + 16 <= W; x += 16) {
                cv::v_uint8x16 b, g, r;
                cv::v_load_deinterleave(p + 3 * x, b, g, r);
                const cv::v_uint8x16 m = cv::v_max(r, cv::v_max(g, b));
                cv::v_uint16x8 lo, hi;
                cv::v_expand(m, lo, hi);
                row[static_cast<size_t>(x / 8)] = static_cast<float>(cv::v_reduce_sum(lo)) * 0.125f;
                row[static_cast<size_t>(x / 8 + 1)] = static_cast<float>(cv::v_reduce_sum(hi)) * 0.125f;
            }
#endif
            for (; x < W; x += 8) {
                int sum = 0;
                for (int i = x; i < x + 8; i++) sum += std::max(std::max(p[3 * i], p[3 * i + 1]), p[3 * i + 2]);
                row[static_cast<size_t>(x / 8)] = static_cast<float>(sum) * 0.125f;
            }
        } else {
            for (int x = 0; x < W; x++) mx[static_cast<size_t>(x)] = std::max(std::max(p[3 * x], p[3 * x + 1]), p[3 * x + 2]);
            std::fill(row.begin(), row.end(), 0.0f);
            for (size_t j = 0; j < nx; j++) row[static_cast<size_t>(xt.di[j])] += xt.a[j] * static_cast<float>(mx[static_cast<size_t>(xt.si[j])]);
        }
        for (; k < ny && yt.si[k] == y; k++) {          // every output row this source row feeds
            float* o = small.ptr<float>(yt.di[k]);
            const float ay = yt.a[k];
            for (int x = 0; x < w; x++) o[x] += ay * row[static_cast<size_t>(x)];
        }
    }
    cv::GaussianBlur(small, small, cv::Size(0, 0), sigma_px / 8.0);
    return small;
}

double normalise_local(const cv::Mat& img, const ExposureNormConfig& c, cv::Mat& out, double* peak_out) {
    const int H = img.rows, W = img.cols;
    cv::Mat small = v3_fast() ? smoothed_map_fast(img, c.sigma_px) : smoothed_map(img, c.sigma_px);
    double mx = 0.0;
    cv::minMaxLoc(small, nullptr, &mx);
    if (peak_out) *peak_out = mx;
    const float ref = static_cast<float>(c.ref);
    if (!(static_cast<float>(mx) > ref) || !(mx > c.above)) return 1.0;
    // the gain at the map's scale, min(1, ref / L), then up to the frame (INTER_LINEAR): one multiply per byte
    cv::Mat gs(small.size(), CV_32F);
    for (int y = 0; y < small.rows; y++) {
        const float* l = small.ptr<float>(y);
        float* g = gs.ptr<float>(y);
        for (int x = 0; x < small.cols; x++) g[x] = std::min(1.0f, ref / l[x]);
    }
    cv::Mat gl;
    cv::resize(gs, gl, cv::Size(W, H), 0, 0, cv::INTER_LINEAR);
    cv::Mat dst(H, W, CV_8UC3);
    float gmin = 1.0f;
    for (int y = 0; y < H; y++) {
        const uint8_t* p = img.ptr<uint8_t>(y);
        const float* g = gl.ptr<float>(y);
        uint8_t* q = dst.ptr<uint8_t>(y);
        for (int x = 0; x < W; x++) {
            const float gx = g[x];
            gmin = std::min(gmin, gx);
            q[3 * x] = static_cast<uint8_t>(static_cast<float>(p[3 * x]) * gx + 0.5f);       // <= 255.5: floor fits
            q[3 * x + 1] = static_cast<uint8_t>(static_cast<float>(p[3 * x + 1]) * gx + 0.5f);
            q[3 * x + 2] = static_cast<uint8_t>(static_cast<float>(p[3 * x + 2]) * gx + 0.5f);
        }
    }
    out = dst;
    return static_cast<double>(gmin);
}

}  // namespace

double smoothed_peak(const cv::Mat& img, double sigma_px) {
    if (img.empty()) return 0.0;
    check(img);
    double mx = 0.0;
    cv::minMaxLoc(smoothed_map(img, sigma_px), nullptr, &mx);
    return mx;
}

bool warm_recolour(const cv::Mat& img, const WarmConfig& c, cv::Mat& out, double peak) {
    out = img;
    if (!c.on || img.empty()) return false;
    check(img);
    if (!((peak >= 0.0 ? peak : smoothed_peak(img, c.sigma_px)) > c.above)) return false;
    cv::Mat dst;
    bool any = false;
    for (int y = 0; y < img.rows; y++) {
        const uint8_t* p = img.ptr<uint8_t>(y);
        for (int x = 0; x < img.cols; x++) {
            const int b = p[3 * x], g = p[3 * x + 1], r = p[3 * x + 2];
            if (r >= c.r_min && g >= c.g_min && g - b >= c.gb_min) {
                if (!any) {
                    dst = img.clone();
                    any = true;
                }
                dst.ptr<uint8_t>(y)[3 * x + 1] = static_cast<uint8_t>(b);
            }
        }
    }
    if (!any) return false;
    out = dst;
    return true;
}

double frame_brightness(const cv::Mat& img, int stride) {
    if (img.empty()) return 0.0;
    check(img);
    const int s = std::max(1, stride);
    long long sum = 0, n = 0;
    for (int y = 0; y < img.rows; y += s) {
        const uint8_t* p = img.ptr<uint8_t>(y);
        for (int x = 0; x < img.cols; x += s) {
            sum += std::max(std::max(p[3 * x], p[3 * x + 1]), p[3 * x + 2]);
            n++;
        }
    }
    return n ? static_cast<double>(sum) / static_cast<double>(n) : 0.0;
}

double exposure_normalise(const cv::Mat& img, const ExposureNormConfig& c, cv::Mat& out, double* peak_out) {
    out = img;
    if (!c.on || img.empty() || !(c.ref > 0.0)) return 1.0;
    check(img);
    // DET_V3_EXPOSURE_NORM_BELOW: a frame bright all over is not scaled (its new sightings were mostly wrong)
    if (c.below > 0.0 && !(frame_brightness(img, c.stride) < c.below)) return 1.0;
    return c.local ? normalise_local(img, c, out, peak_out) : normalise_global(img, c, out);
}

}  // namespace gv2
