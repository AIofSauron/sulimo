// camera_stage.cpp -- see camera_stage.hpp for the model.
#include "camera_stage.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <thread>

#include <opencv2/imgproc.hpp>

namespace simcam {

namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

int resolve_threads(int t) {
    if (t > 0) return t;
    const unsigned h = std::thread::hardware_concurrency();
    return static_cast<int>(std::max(1u, std::min(h ? h : 1u, 16u)));
}

// fn(i) for i in [0, n), on `threads` threads, dynamically (an atomic counter)
template <class F>
void parallel_for(int n, int threads, F fn) {
    threads = std::max(1, std::min(threads, n));
    if (threads == 1) {
        for (int i = 0; i < n; ++i) fn(i);
        return;
    }
    std::atomic<int> next{0};
    std::vector<std::thread> pool;
    pool.reserve(threads);
    for (int t = 0; t < threads; ++t)
        pool.emplace_back([&] {
            for (int i; (i = next.fetch_add(1)) < n;) fn(i);
        });
    for (auto& th : pool) th.join();
}

// P rotated by angle |w| t about w (Rodrigues): R(w t) P. R(w t)^T P is rot(w, -t, P).
inline void rot(const double w[3], double t, const double P[3], double Q[3]) {
    const double n = std::sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
    const double th = n * t;
    if (n < 1e-15 || std::fabs(th) < 1e-18) {
        Q[0] = P[0], Q[1] = P[1], Q[2] = P[2];
        return;
    }
    const double k[3] = {w[0] / n, w[1] / n, w[2] / n};
    const double c = std::cos(th), s = std::sin(th);
    const double kp = k[0] * P[0] + k[1] * P[1] + k[2] * P[2];
    const double kx[3] = {k[1] * P[2] - k[2] * P[1], k[2] * P[0] - k[0] * P[2], k[0] * P[1] - k[1] * P[0]};
    for (int i = 0; i < 3; ++i) Q[i] = P[i] * c + kx[i] * s + k[i] * kp * (1.0 - c);
}

// The camera's turn from the render instant to tau (a rotation vector) and its centre's travel
inline void turn_of(const Motion& m, double tau, double th[3]) {
    for (int i = 0; i < 3; ++i) th[i] = m.omega[i] * tau + 0.5 * m.alpha[i] * tau * tau;
}
// P (the render camera's, at tau = 0) as the camera sees it at tau: R(theta)^T (P - d)
inline void seen_at(const Motion& m, double tau, const double P[3], double Q[3]) {
    double th[3];
    turn_of(m, tau, th);
    const double D[3] = {P[0] - (m.v[0] * tau + 0.5 * m.accel[0] * tau * tau), P[1] - (m.v[1] * tau + 0.5 * m.accel[1] * tau * tau),
                         P[2] - (m.v[2] * tau + 0.5 * m.accel[2] * tau * tau)};
    rot(th, -1.0, D, Q);
}
inline double norm3(const double a[3]) { return std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]); }

// splitmix64 (Steele, Lea, Flood 2014): the seed of each row's generator
inline uint64_t splitmix(uint64_t& x) {
    uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// xoshiro256+ (Blackman, Vigna 2018): uniform doubles in (0, 1]
struct Rng {
    uint64_t s[4];
    explicit Rng(uint64_t seed) {
        for (auto& x : s) x = splitmix(seed);
    }
    static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
    uint64_t next() {
        const uint64_t r = s[0] + s[3], t = s[1] << 17;
        s[2] ^= s[0], s[3] ^= s[1], s[1] ^= s[2], s[0] ^= s[3], s[2] ^= t, s[3] = rotl(s[3], 45);
        return r;
    }
    double uniform() { return (static_cast<double>(next() >> 11) + 1.0) * (1.0 / 9007199254740992.0); }
};

// numpy.interp: linear between the levels, flat outside
inline double interp(double x, const std::vector<double>& xs, const std::vector<double>& ys) {
    if (xs.empty()) return 0.0;
    if (x <= xs.front()) return ys.front();
    if (x >= xs.back()) return ys.back();
    size_t i = static_cast<size_t>(std::upper_bound(xs.begin(), xs.end(), x) - xs.begin());
    const double x0 = xs[i - 1], x1 = xs[i];
    return ys[i - 1] + (ys[i] - ys[i - 1]) * (x - x0) / (x1 - x0);
}

// sensor_sim._unit_var: the variance a Gaussian blur of `sig` px leaves of unit white noise, summed
// over the kernel sensor_sim takes (2 round(4 sig) + 1 taps from 0.8 px, 2 round(3 sig) + 1 below)
double unit_var(double sig) {
    const int k = sig >= 0.8 ? static_cast<int>(2 * std::nearbyint(4 * sig) + 1) : static_cast<int>(2 * std::nearbyint(3 * sig) + 1);
    const cv::Mat g = cv::getGaussianKernel(k, sig, CV_64F);
    double s2 = 0;
    for (int i = 0; i < g.rows; ++i) s2 += g.at<double>(i) * g.at<double>(i);
    return s2 * s2;
}

// unit noise, blurred by `sig` and renormalised to unit variance (sensor_sim's grain)
cv::Mat grain(int h, int w, double sig, uint64_t seed, uint64_t frame, uint64_t stream, int threads) {
    cv::Mat n = gauss_noise(h, w, seed, frame, stream, threads);
    if (sig > 0) {
        cv::GaussianBlur(n, n, cv::Size(0, 0), sig);
        n *= 1.0 / std::sqrt(unit_var(sig));
    }
    return n;
}

}  // namespace

// ----------------------------------------------------------------------------- the sensor ---

void check_flight_sharpness(const FlightSharpness& f) {
    if (!f.on()) return;
    auto rising = [](const std::vector<double>& v) {
        for (size_t i = 1; i < v.size(); ++i)
            if (!(v[i] > v[i - 1])) return false;
        return !v.empty();
    };
    if (f.speed_mps.size() != f.level.size() || f.u.size() != f.var_x.size() || f.u.size() != f.var_y.size())
        throw std::invalid_argument("flight_sharpness: the speed and level knots, or u and the variances, differ in length");
    if (!rising(f.speed_mps) || !rising(f.u) || f.u.front() < 0 || f.u.back() > 1)
        throw std::invalid_argument("flight_sharpness: the speed knots and u must rise (u within 0..1)");
    for (double x : f.level)
        if (!(x >= 0)) throw std::invalid_argument("flight_sharpness: a negative level");
    for (size_t i = 0; i < f.u.size(); ++i)
        if (!(f.var_x[i] >= 0) || !(f.var_y[i] >= 0) || (i && (f.var_x[i] < f.var_x[i - 1] || f.var_y[i] < f.var_y[i - 1])))
            throw std::invalid_argument("flight_sharpness: the variances must be >= 0 and not fall with u (quantile functions)");
}

double flight_sharpness_u(uint64_t seed, uint64_t frame) {
    uint64_t x = seed * 0xD1342543DE82EF95ULL + frame + 0x464C494748542D42ULL;    // its own stream (the constant of 2026-12-06: draws as before)
    const uint64_t z = splitmix(x);
    return (static_cast<double>(z >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}

void flight_sharpness_draw(const FlightSharpness& f, double speed_mps, uint64_t seed, uint64_t frame, double& vx, double& vy) {
    vx = vy = 0.0;
    if (!f.on()) return;
    const double lev = interp(speed_mps, f.speed_mps, f.level);
    if (!(lev > 0)) return;
    const double u = flight_sharpness_u(seed, frame);
    vx = lev * interp(u, f.u, f.var_x), vy = lev * interp(u, f.u, f.var_y);
}

std::vector<float> linear_lut(double gamma, double beta) {
    std::vector<float> t(256);
    for (int i = 0; i < 256; ++i) t[i] = static_cast<float>(255.0 * (beta + (1.0 - beta) * std::pow(i / 255.0, gamma)));
    return t;
}

cv::Mat to_uint8(const cv::Mat& lin, double gamma, double beta, int threads) {
    CV_Assert(lin.type() == CV_32FC3);
    cv::Mat out(lin.size(), CV_8UC3);
    const double ig = 1.0 / gamma, ib = 1.0 / (1.0 - beta);
    parallel_for(lin.rows, resolve_threads(threads), [&](int r) {
        const float* a = lin.ptr<float>(r);
        uint8_t* o = out.ptr<uint8_t>(r);
        for (int i = 0; i < lin.cols * 3; ++i) {
            // sensor_sim.to_display then np.rint (half to even: nearbyint in the default rounding mode)
            const double x = std::max(0.0, (static_cast<double>(a[i]) / 255.0 - beta) * ib);
            const double d = std::nearbyint(255.0 * std::pow(x, ig));
            o[i] = static_cast<uint8_t>(std::min(255.0, std::max(0.0, d)));
        }
    });
    return out;
}

cv::Mat gauss_noise(int h, int w, uint64_t seed, uint64_t frame, uint64_t stream, int threads) {
    cv::Mat n(h, w, CV_32FC1);
    parallel_for(h, resolve_threads(threads), [&](int r) {
        uint64_t k = seed * 0x9E3779B97F4A7C15ULL ^ (frame + 1) * 0xD1B54A32D192ED03ULL ^ (stream + 1) * 0xAEF17502108EF2D9ULL ^
                     (static_cast<uint64_t>(r) + 1) * 0x8CB92BA72F3D8DD7ULL;
        Rng g(splitmix(k));
        float* p = n.ptr<float>(r);
        for (int i = 0; i < w; i += 2) {      // Box-Muller, two at a time
            const double u1 = g.uniform(), u2 = g.uniform();
            const double rr = std::sqrt(-2.0 * std::log(u1)), th = 6.283185307179586 * u2;
            p[i] = static_cast<float>(rr * std::cos(th));
            if (i + 1 < w) p[i + 1] = static_cast<float>(rr * std::sin(th));
        }
    });
    return n;
}

void scale_signal(cv::Mat& lin, const SensorModel& s, int threads) {
    CV_Assert(lin.type() == CV_32FC3);
    const double blk = 255.0 * s.beta;
    const double cx = 0.5 * (lin.cols - 1), cy = 0.5 * (lin.rows - 1);
    const double ir2 = 1.0 / (cx * cx + cy * cy);
    parallel_for(lin.rows, resolve_threads(threads), [&](int r) {
        float* p = lin.ptr<float>(r);
        const double dy2 = (r - cy) * (r - cy);
        for (int i = 0; i < lin.cols; ++i) {
            const double f = s.gain * (1.0 - s.vignette * ((i - cx) * (i - cx) + dy2) * ir2);
            for (int c = 0; c < 3; ++c) p[3 * i + c] = static_cast<float>(blk + (p[3 * i + c] - blk) * f);
        }
    });
}

cv::Mat apply_sensor(const cv::Mat& lin_in, const SensorModel& s, uint64_t frame, int threads, double* ms) {
    const auto t0 = Clock::now();
    CV_Assert(lin_in.type() == CV_32FC3);
    threads = resolve_threads(threads);
    cv::Mat lin = lin_in;
    if (sensor_scales(s)) {          // the opt-in gain / vignette (camera_stage.hpp SensorModel); skipped when off
        lin = lin_in.clone();
        scale_signal(lin, s, threads);
    }
    if (s.extra_var_x > 0 || s.extra_var_y > 0) {   // match flight sharpness's frame: an anisotropic Gaussian PSF
        // GaussianBlur's own kernels (a float picture: 2 round(4 sigma) + 1 taps, getGaussianKernel), set out per axis so
        // that a zero sigma on one axis is no blur there (GaussianBlur would take it for the other axis's)
        const double p2 = s.psf_sigma * s.psf_sigma;
        auto kern = [](double sig) { return cv::getGaussianKernel(cvRound(sig * 8 + 1) | 1, sig, CV_32F); };
        cv::Mat b;
        cv::sepFilter2D(lin, b, -1, kern(std::sqrt(p2 + std::max(s.extra_var_x, 0.0))), kern(std::sqrt(p2 + std::max(s.extra_var_y, 0.0))),
                        cv::Point(-1, -1), 0, cv::BORDER_REFLECT_101);
        lin = b;
    } else if (s.psf_sigma > 0) {
        cv::Mat b;
        cv::GaussianBlur(lin, b, cv::Size(0, 0), s.psf_sigma);
        lin = b;
    }
    if (s.a > 0 || s.b > 0) {
        if (lin.data == lin_in.data) lin = lin.clone();
        cv::Mat ch[3] = {gauss_noise(lin.rows, lin.cols, s.seed, frame, 0, threads), gauss_noise(lin.rows, lin.cols, s.seed, frame, 1, threads),
                         gauss_noise(lin.rows, lin.cols, s.seed, frame, 2, threads)};
        parallel_for(lin.rows, threads, [&](int r) {
            float* p = lin.ptr<float>(r);
            const float* n[3] = {ch[0].ptr<float>(r), ch[1].ptr<float>(r), ch[2].ptr<float>(r)};
            for (int i = 0; i < lin.cols; ++i)
                for (int c = 0; c < 3; ++c) {
                    const double var = std::max(0.0, s.a * p[3 * i + c] + s.b);
                    p[3 * i + c] = static_cast<float>(p[3 * i + c] + std::sqrt(var) * n[c][i]);
                }
        });
    }
    cv::Mat out = to_uint8(lin, s.gamma, s.beta, threads);
    const bool chroma = s.chroma_sigma > 0 || !s.cn_levels.empty();
    if (chroma) {
        // sensor_sim.chroma_blur / chroma_noise: OpenCV YCrCb of the 8-bit picture, Cr and Cb only,
        // rounded and clipped back to 8 bits after each
        cv::Mat ycc8, y;
        cv::cvtColor(out, ycc8, cv::COLOR_BGR2YCrCb);
        if (s.chroma_sigma > 0) {
            ycc8.convertTo(y, CV_32F);
            std::vector<cv::Mat> p;
            cv::split(y, p);
            for (int c = 1; c <= 2; ++c) cv::GaussianBlur(p[c], p[c], cv::Size(0, 0), s.chroma_sigma);
            cv::merge(p, y);
            y.convertTo(ycc8, CV_8U);       // saturate_cast: round half to even, clipped (np.clip(np.rint))
            cv::cvtColor(ycc8, out, cv::COLOR_YCrCb2BGR);
        }
        if (!s.cn_levels.empty()) {
            cv::cvtColor(out, ycc8, cv::COLOR_BGR2YCrCb);
            ycc8.convertTo(y, CV_32F);
            const cv::Mat ncr = grain(y.rows, y.cols, s.cn_sigma, s.seed, frame, 3, threads);
            const cv::Mat ncb = grain(y.rows, y.cols, s.cn_sigma, s.seed, frame, 4, threads);
            parallel_for(y.rows, threads, [&](int r) {
                float* p = y.ptr<float>(r);
                const float* a = ncr.ptr<float>(r);
                const float* b = ncb.ptr<float>(r);
                for (int i = 0; i < y.cols; ++i) {
                    const double luma = p[3 * i];
                    p[3 * i + 1] = static_cast<float>(p[3 * i + 1] + static_cast<float>(interp(luma, s.cn_levels, s.cn_cr)) * a[i]);
                    p[3 * i + 2] = static_cast<float>(p[3 * i + 2] + static_cast<float>(interp(luma, s.cn_levels, s.cn_cb)) * b[i]);
                }
            });
            y.convertTo(ycc8, CV_8U);
            cv::cvtColor(ycc8, out, cv::COLOR_YCrCb2BGR);
        }
    }
    if (!s.rn_levels.empty()) {
        // sensor_sim.rgb_noise: per channel in linear light, by level, then T
        const std::vector<float> lut = linear_lut(s.gamma, s.beta);
        cv::Mat l2(out.size(), CV_32FC3);
        cv::Mat g[3] = {grain(out.rows, out.cols, s.rn_sigma, s.seed, frame, 5, threads), grain(out.rows, out.cols, s.rn_sigma, s.seed, frame, 6, threads),
                        grain(out.rows, out.cols, s.rn_sigma, s.seed, frame, 7, threads)};
        const std::vector<double>* var[3] = {&s.rn_var_b, &s.rn_var_g, &s.rn_var_r};
        parallel_for(out.rows, threads, [&](int r) {
            const uint8_t* o = out.ptr<uint8_t>(r);
            float* p = l2.ptr<float>(r);
            for (int i = 0; i < out.cols; ++i)
                for (int c = 0; c < 3; ++c) {
                    const float L = lut[o[3 * i + c]];
                    const double sd = std::sqrt(std::max(0.0, interp(L, s.rn_levels, *var[c])));
                    p[3 * i + c] = L + static_cast<float>(sd) * g[c].ptr<float>(r)[i];
                }
        });
        out = to_uint8(l2, s.gamma, s.beta, threads);
    }
    if (s.yuv420) out = chroma_420(out);
    if (ms) *ms = ms_since(t0);
    return out;
}

cv::Mat chroma_420(const cv::Mat& bgr) {
    // The ISP hands NV12 to the tap's converter: Cr and Cb at half resolution both ways. Modelled
    // as a 2 x 2 mean (a filtered decimation, as an ISP's scaler does) and the converter's
    // bilinear interpolation back, in OpenCV's 8-bit YCrCb, rounded once. Not OpenCV's own
    // BGR2YUV_I420, which (4.5.4, checked 2026-10-14) keeps each block's top-left pixel and aliases.
    CV_Assert(bgr.type() == CV_8UC3 && bgr.rows % 2 == 0 && bgr.cols % 2 == 0);
    cv::Mat ycc8, y, out;
    cv::cvtColor(bgr, ycc8, cv::COLOR_BGR2YCrCb);
    ycc8.convertTo(y, CV_32F);
    std::vector<cv::Mat> p;
    cv::split(y, p);
    for (int c = 1; c <= 2; ++c) {
        cv::Mat half;
        cv::resize(p[c], half, cv::Size(p[c].cols / 2, p[c].rows / 2), 0, 0, cv::INTER_AREA);      // the exact 2 x 2 mean
        cv::resize(half, p[c], p[c].size(), 0, 0, cv::INTER_LINEAR);
    }
    cv::merge(p, y);
    y.convertTo(ycc8, CV_8U);
    cv::cvtColor(ycc8, out, cv::COLOR_YCrCb2BGR);
    return out;
}

cv::Mat tap(const cv::Mat& bgr, int width) {
    if (width <= 0 || width == bgr.cols) return bgr;
    const int h = static_cast<int>(std::lround(static_cast<double>(bgr.rows) * width / bgr.cols));
    cv::Mat out;
    cv::resize(bgr, out, cv::Size(width, h), 0, 0, cv::INTER_LINEAR);
    return out;
}

// ----------------------------------------------------------------------------- the stage ----

Stage::Stage(const Lens& lens, const Pinhole& pin, const cv::Mat& map_x, const cv::Mat& map_y, int threads)
    : lens_(lens), pin_(pin), map_x_(map_x.clone()), map_y_(map_y.clone()), threads_(resolve_threads(threads)) {
    if (map_x.type() != CV_32FC1 || map_y.type() != CV_32FC1 || map_x.rows != lens.h || map_x.cols != lens.w || map_y.size() != map_x.size())
        throw std::invalid_argument("camera_stage: the static map must be CV_32FC1 at the lens's size");
    if (pin.w < 2 || pin.h < 2 || !(pin.f > 0)) throw std::invalid_argument("camera_stage: the pinhole needs a size and a focal length");
    if (!(lens_.r2_max > 0)) throw std::invalid_argument("camera_stage: the lens needs its field (r2_max)");
    su_.assign(static_cast<size_t>(pin_.w) * pin_.h, std::numeric_limits<float>::quiet_NaN());
    sv_.assign(su_.size(), std::numeric_limits<float>::quiet_NaN());
    parallel_for(pin_.h, threads_, [&](int j) {
        for (int i = 0; i < pin_.w; ++i) {
            double u, v;
            if (project((i - pin_.cx) / pin_.f, (j - pin_.cy) / pin_.f, 1.0, u, v))
                su_[static_cast<size_t>(j) * pin_.w + i] = static_cast<float>(u), sv_[static_cast<size_t>(j) * pin_.w + i] = static_cast<float>(v);
        }
    });
}

bool Stage::project(double X, double Y, double Z, double& u, double& v) const {
    if (!(Z > 1e-6)) return false;
    const double x = X / Z, y = Y / Z;
    const double r2 = x * x + y * y;
    if (!(r2 <= lens_.r2_max)) return false;
    const double rad = 1.0 + lens_.k1 * r2 + lens_.k2 * r2 * r2 + lens_.k3 * r2 * r2 * r2;
    const double xd = x * rad + 2.0 * lens_.p1 * x * y + lens_.p2 * (r2 + 2.0 * x * x);
    const double yd = y * rad + lens_.p1 * (r2 + 2.0 * y * y) + 2.0 * lens_.p2 * x * y;
    u = lens_.fx * xd + lens_.cx;
    v = lens_.fy * yd + lens_.cy;
    return true;
}

namespace {
constexpr int kRowItersMax = 20;
constexpr double kRowTol = 1e-5;     // px
}  // namespace

void Stage::forward_points(const std::vector<double>& src_uv, const std::vector<double>& depth, const Motion& m, const Shutter& sh,
                           double e, std::vector<double>& out, int* max_iters) const {
    const size_t n = depth.size();
    if (src_uv.size() != 2 * n) throw std::invalid_argument("forward_points: src_uv is (n, 2), depth (n,)");
    out.assign(3 * n, std::numeric_limits<double>::quiet_NaN());
    int most = 0;
    const double H = lens_.h, R = sh.readout_s, base = sh.t_offset_s + e;
    for (size_t k = 0; k < n; ++k) {
        double Z = depth[k];
        if (!(Z > 0) || !std::isfinite(Z)) Z = sh.far_m;
        const double P[3] = {(src_uv[2 * k] - pin_.cx) / pin_.f * Z, (src_uv[2 * k + 1] - pin_.cy) / pin_.f * Z, Z};
        double u, v;
        if (!project(P[0], P[1], P[2], u, v)) continue;
        double Q[3] = {P[0], P[1], P[2]};
        bool ok = true;
        int it = 0;
        for (; it < kRowItersMax; ++it) {
            const double tau = base + ((v + 0.5) / H - 0.5) * R;
            seen_at(m, tau, P, Q);
            double u2, v2;
            if (!project(Q[0], Q[1], Q[2], u2, v2)) {
                ok = false;
                break;
            }
            const double dv = std::fabs(v2 - v);
            u = u2, v = v2;
            if (dv < kRowTol) break;
        }
        most = std::max(most, it + 1);
        if (!ok) continue;
        out[3 * k] = u, out[3 * k + 1] = v, out[3 * k + 2] = Q[2];
    }
    if (max_iters) *max_iters = most;
}

double Stage::exposure_travel_px(const cv::Mat& depth, const Motion& m, const Shutter& sh) const {
    if (!(sh.exposure_s > 0)) return 0.0;
    std::vector<double> uv, z;
    const int step = 16;
    for (int j = 0; j < pin_.h; j += step)
        for (int i = 0; i < pin_.w; i += step) {
            uv.push_back(i), uv.push_back(j);
            z.push_back(depth.at<float>(j, i));
        }
    std::vector<double> a, b;
    forward_points(uv, z, m, sh, -sh.exposure_s / 2, a);
    forward_points(uv, z, m, sh, sh.exposure_s / 2, b);
    double L = 0;
    for (size_t k = 0; k < z.size(); ++k) {
        const double du = b[3 * k] - a[3 * k], dv = b[3 * k + 1] - a[3 * k + 1];
        if (std::isfinite(du) && std::isfinite(dv) && a[3 * k] >= 0 && a[3 * k] <= lens_.w - 1 && a[3 * k + 1] >= 0 &&
            a[3 * k + 1] <= lens_.h - 1)
            L = std::max(L, std::hypot(du, dv));
    }
    return L;
}

std::vector<double> Stage::instants(const cv::Mat& depth, const Motion& m, const Shutter& sh, double* L_px) const {
    const double L = exposure_travel_px(depth, m, sh);
    if (L_px) *L_px = L;
    const int n = instant_count(L, sh);
    if (n == 1) return {0.0};
    std::vector<double> t(n);
    for (int k = 0; k < n; ++k) t[k] = -sh.exposure_s / 2 + sh.exposure_s * k / (n - 1);
    return t;
}

void Stage::source_map(const cv::Mat& depth, const Motion& m, const Shutter& sh, double e, cv::Mat& mx, cv::Mat& my, Stats* st,
                       cv::Mat* kind) const {
    if (depth.type() != CV_32FC1 || depth.rows != pin_.h || depth.cols != pin_.w)
        throw std::invalid_argument("camera_stage: the depth must be CV_32FC1 at the pinhole's size");
    const double wn = norm3(m.omega), vn = norm3(m.v), an = norm3(m.alpha), cn = norm3(m.accel);
    if (!sh.force_raster && wn == 0.0 && vn == 0.0 && an == 0.0 && cn == 0.0) {        // nothing moves: the lens alone, exactly
        mx = map_x_.clone();
        my = map_y_.clone();
        if (kind) kind->create(lens_.h, lens_.w, CV_8UC1), kind->setTo(0);
        return;
    }
    const int W = lens_.w, H = lens_.h, Wp = pin_.w, Hp = pin_.h;
    const auto tp0 = Clock::now();
    const double R = sh.readout_s, base = sh.t_offset_s + e;
    const float NaN = std::numeric_limits<float>::quiet_NaN();

    // R(omega tau)^T as a table over the output row: 4 entries a row from -H to 2H (the render's
    // margin projects outside the picture), linear between -- the angle between two entries is
    // |omega| R / (4 H), 3e-5 rad at 14 rad/s, so the interpolation is good to 1e-10
    constexpr int kSub = 4;
    const int t_lo = -H, t_n = 3 * H * kSub + 1;
    std::vector<double> rt(static_cast<size_t>(t_n) * 9);
    for (int k = 0; k < t_n; ++k) {
        const double v = t_lo + static_cast<double>(k) / kSub;
        const double tau = base + ((v + 0.5) / H - 0.5) * R;
        double th[3];
        turn_of(m, tau, th);
        for (int c = 0; c < 3; ++c) {
            const double ec[3] = {c == 0 ? 1.0 : 0.0, c == 1 ? 1.0 : 0.0, c == 2 ? 1.0 : 0.0};
            double q[3];
            rot(th, -1.0, ec, q);
            for (int r = 0; r < 3; ++r) rt[static_cast<size_t>(k) * 9 + r * 3 + c] = q[r];
        }
    }
    auto rot_at = [&](double v, const double D[3], double Q[3]) {
        const double x = (v - t_lo) * kSub;
        if (!(x >= 0) || x >= t_n - 1) {               // off the table: the rotation itself
            double th[3];
            turn_of(m, base + ((v + 0.5) / H - 0.5) * R, th);
            rot(th, -1.0, D, Q);
            return;
        }
        const int k = static_cast<int>(x);
        const double a = x - k;
        const double* A = &rt[static_cast<size_t>(k) * 9];
        const double* B = A + 9;
        for (int r = 0; r < 3; ++r) {
            double s = 0;
            for (int c = 0; c < 3; ++c) s += (A[r * 3 + c] + a * (B[r * 3 + c] - A[r * 3 + c])) * D[c];
            Q[r] = s;
        }
    };

    // which render pixels can reach the picture at all: a ray turns by at most |omega| t_max and its
    // centre moves |v| t_max over the rows' times, so a pixel whose static place is farther outside
    // the picture than that travel (bounded through the lens's widest stretch) is skipped
    double zmin = 0;
    cv::minMaxLoc(depth, &zmin, nullptr);
    zmin = std::max(0.05, std::isfinite(zmin) && zmin > 0 ? zmin : 0.05);
    const double t_max = std::fabs(base) + std::fabs(R) / 2 + 1e-6;
    const double reach = 1.5 * std::max(lens_.fx, lens_.fy) * (1.0 + lens_.r2_max) *
                             ((wn + 0.5 * an * t_max) * t_max + (vn + 0.5 * cn * t_max) * t_max / zmin) + 4.0;

    // 1. forward: every render pixel to the output row whose own time sees it there. The row's
    // fixed point starts from the previous pixel's row shift (neighbours share it to a hundredth of
    // a pixel), so most pixels converge on the first projection.
    std::vector<float> fu(static_cast<size_t>(Wp) * Hp), fv(fu.size()), fz(fu.size());
    std::vector<int> iters(Hp, 0);
    std::vector<long> bad(Hp, 0);
    parallel_for(Hp, threads_, [&](int j) {
        const float* dz = depth.ptr<float>(j);
        const float* su = &su_[static_cast<size_t>(j) * Wp];
        const float* sv = &sv_[static_cast<size_t>(j) * Wp];
        int most = 0;
        double dv_prev = 0;
        for (int i = 0; i < Wp; ++i) {
            const size_t k = static_cast<size_t>(j) * Wp + i;
            const double us = su[i], vs = sv[i];
            if (!(us >= -reach && us <= W - 1 + reach && vs >= -reach && vs <= H - 1 + reach)) {   // NaN: outside the lens's field
                fu[k] = fv[k] = fz[k] = NaN;
                if (us != us) ++bad[j];
                continue;
            }
            double Z = dz[i];
            if (!(Z > 0) || !std::isfinite(Z)) Z = sh.far_m;
            const double P[3] = {(i - pin_.cx) / pin_.f * Z, (j - pin_.cy) / pin_.f * Z, Z};
            double u = us, v = vs + dv_prev, Q[3] = {P[0], P[1], P[2]};
            bool ok = true;
            int it = 0;
            for (; it < kRowItersMax; ++it) {
                const double tau = base + ((v + 0.5) / H - 0.5) * R;
                const double D[3] = {P[0] - (m.v[0] * tau + 0.5 * m.accel[0] * tau * tau), P[1] - (m.v[1] * tau + 0.5 * m.accel[1] * tau * tau),
                                     P[2] - (m.v[2] * tau + 0.5 * m.accel[2] * tau * tau)};
                rot_at(v, D, Q);
                double u2, v2;
                ok = project(Q[0], Q[1], Q[2], u2, v2);
                if (!ok) break;
                const double dv = std::fabs(v2 - v);
                u = u2, v = v2;
                if (dv < kRowTol) break;
            }
            most = std::max(most, it + 1);
            if (ok) {
                fu[k] = static_cast<float>(u), fv[k] = static_cast<float>(v), fz[k] = static_cast<float>(Q[2]);
                dv_prev = v - vs;
            } else {
                fu[k] = fv[k] = fz[k] = NaN;
                ++bad[j];
            }
        }
        iters[j] = most;
    });

    const double t_fwd = ms_since(tp0);
    // each render row's quads (this row and the next) in chunks of kChunk columns: their reach in
    // output rows and columns, so a band of output rows skips what cannot touch it
    constexpr int kChunk = 32;
    const int nch = (Wp - 1 + kChunk - 1) / kChunk;
    const float FINF = std::numeric_limits<float>::infinity();
    std::vector<float> clo(static_cast<size_t>(Hp) * nch, FINF), chi(clo.size(), -FINF), cul(clo.size(), FINF), cuh(clo.size(), -FINF);
    parallel_for(Hp - 1, threads_, [&](int j) {
        for (int c = 0; c < nch; ++c) {
            const int i0 = c * kChunk, i1 = std::min(Wp - 1, i0 + kChunk);
            float lo = FINF, hi = -FINF, ul = FINF, uh = -FINF;
            for (int jj = j; jj <= j + 1; ++jj)
                for (int i = i0; i <= i1; ++i) {
                    const size_t k = static_cast<size_t>(jj) * Wp + i;
                    const float v = fv[k];
                    if (v == v) lo = std::min(lo, v), hi = std::max(hi, v), ul = std::min(ul, fu[k]), uh = std::max(uh, fu[k]);
                }
            const size_t q = static_cast<size_t>(j) * nch + c;
            clo[q] = lo, chi[q] = hi, cul[q] = ul, cuh[q] = uh;
        }
    });

    const double t_chunks = ms_since(tp0);
    // 2. rasterize: bands of output rows, each its own thread, the z-buffer per pixel
    const float INF = std::numeric_limits<float>::infinity();
    cv::Mat zb(H, W, CV_32FC1, cv::Scalar(INF)), zt(H, W, CV_32FC1, cv::Scalar(INF));   // zb: key (edges behind), zt: true z
    mx.create(H, W, CV_32FC1);
    my.create(H, W, CV_32FC1);
    mx.setTo(NaN);
    my.setTo(NaN);
    cv::Mat edge(H, W, CV_8UC1, cv::Scalar(0));
    const int band = 8, nb = (H + band - 1) / band;
    const double ratio = sh.depth_ratio, s2 = sh.stretch_px * sh.stretch_px;
    constexpr float kBehind = 1e7f;
    parallel_for(nb, threads_, [&](int b) {
        const int y0 = b * band, y1 = std::min(H, y0 + band);
        auto draw = [&](size_t ka, size_t kb, size_t kc, double ia, double ja, double ib, double jb, double ic, double jc) {
            const double ua = fu[ka], va = fv[ka], ub = fu[kb], vb = fv[kb], uc = fu[kc], vc = fv[kc];
            if (!(ua == ua && ub == ub && uc == uc)) return;
            const double vmin = std::min(va, std::min(vb, vc)), vmax = std::max(va, std::max(vb, vc));
            const int ylo = std::max(y0, static_cast<int>(std::ceil(vmin))), yhi = std::min(y1 - 1, static_cast<int>(std::floor(vmax)));
            if (ylo > yhi) return;
            const double umin = std::min(ua, std::min(ub, uc)), umax = std::max(ua, std::max(ub, uc));
            const int xlo = std::max(0, static_cast<int>(std::ceil(umin))), xhi = std::min(W - 1, static_cast<int>(std::floor(umax)));
            if (xlo > xhi) return;
            const double za = fz[ka], zb_ = fz[kb], zc = fz[kc];
            const double zmin = std::min(za, std::min(zb_, zc)), zmax = std::max(za, std::max(zb_, zc));
            bool is_edge = zmax > zmin * ratio;
            if (is_edge) {
                const double e1 = (ua - ub) * (ua - ub) + (va - vb) * (va - vb), e2 = (ub - uc) * (ub - uc) + (vb - vc) * (vb - vc),
                             e3 = (uc - ua) * (uc - ua) + (vc - va) * (vc - va);
                if (std::max(e1, std::max(e2, e3)) > s2) return;      // a disocclusion: leave the hole
            }
            const double den = (vb - vc) * (ua - uc) + (uc - ub) * (va - vc);
            if (std::fabs(den) < 1e-12) return;
            const double id = 1.0 / den, eps = -1e-9;
            for (int y = ylo; y <= yhi; ++y) {
                float* zrow = zb.ptr<float>(y);
                float* ztr = zt.ptr<float>(y);
                float* xr = mx.ptr<float>(y);
                float* yr = my.ptr<float>(y);
                uint8_t* er = edge.ptr<uint8_t>(y);
                for (int x = xlo; x <= xhi; ++x) {
                    const double w0 = ((vb - vc) * (x - uc) + (uc - ub) * (y - vc)) * id;
                    const double w1 = ((vc - va) * (x - uc) + (ua - uc) * (y - vc)) * id;
                    const double w2 = 1.0 - w0 - w1;
                    if (w0 < eps || w1 < eps || w2 < eps) continue;
                    const double z = w0 * za + w1 * zb_ + w2 * zc;
                    const float key = static_cast<float>(z) + (is_edge ? kBehind : 0.0f);
                    if (key < zrow[x]) {
                        zrow[x] = key;
                        ztr[x] = static_cast<float>(z);
                        xr[x] = static_cast<float>(w0 * ia + w1 * ib + w2 * ic);
                        yr[x] = static_cast<float>(w0 * ja + w1 * jb + w2 * jc);
                        er[x] = is_edge ? 1 : 0;
                    }
                }
            }
        };
        for (int j = 0; j < Hp - 1; ++j) {
            const size_t r0 = static_cast<size_t>(j) * Wp, r1 = r0 + Wp;
            for (int c = 0; c < nch; ++c) {
                const size_t q = static_cast<size_t>(j) * nch + c;
                if (!(chi[q] >= y0 - 1 && clo[q] <= y1) || !(cuh[q] >= -1 && cul[q] <= W)) continue;
                const int i0 = c * kChunk, i1 = std::min(Wp - 1, i0 + kChunk);
                for (int i = i0; i < i1; ++i) {
                    // quad (i, j) (i+1, j) (i, j+1) (i+1, j+1): two triangles
                    draw(r0 + i, r0 + i + 1, r1 + i + 1, i, j, i + 1, j, i + 1, j + 1);
                    draw(r0 + i, r1 + i + 1, r1 + i, i, j, i + 1, j + 1, i, j + 1);
                }
            }
        }
    });

    const double t_raster = ms_since(tp0);
    // 3. the disocclusions: the nearest covered pixel on the farther side, along the row first
    std::vector<long> holes(H, 0), unrec(H, 0), stretched(H, 0);
    const int S = sh.hole_search_px;
    parallel_for(H, threads_, [&](int y) {
        const float* zr = zt.ptr<float>(y);
        const uint8_t* er = edge.ptr<uint8_t>(y);
        float* xr = mx.ptr<float>(y);
        float* yr = my.ptr<float>(y);
        for (int x = 0; x < W; ++x) stretched[y] += er[x];
        for (int x = 0; x < W; ++x) {
            if (zr[x] != INF) continue;
            ++holes[y];
            int best = -1;
            float bz = -1;
            int by = y;
            for (int d = 1; d <= S && x - d >= 0; ++d)
                if (zr[x - d] != INF && er[x - d] != 1) {
                    best = x - d, bz = zr[x - d];
                    break;
                }
            for (int d = 1; d <= S && x + d < W; ++d)
                if (zr[x + d] != INF && er[x + d] != 1) {
                    if (zr[x + d] > bz) best = x + d, bz = zr[x + d];
                    break;
                }
            if (best < 0) {
                // no row candidate: the column, which reads another row's time
                for (int d = 1; d <= S && y - d >= 0; ++d)
                    if (zt.at<float>(y - d, x) != INF && edge.at<uint8_t>(y - d, x) != 1) {
                        best = x, by = y - d, bz = zt.at<float>(y - d, x);
                        break;
                    }
                for (int d = 1; d <= S && y + d < H; ++d)
                    if (zt.at<float>(y + d, x) != INF && edge.at<uint8_t>(y + d, x) != 1) {
                        if (zt.at<float>(y + d, x) > bz) best = x, by = y + d, bz = zt.at<float>(y + d, x);
                        break;
                    }
            }
            if (best < 0) {
                ++unrec[y];
                edge.at<uint8_t>(y, x) = 3;
                // nothing rendered near: the rotation alone, from the static ray (the picture's border)
                const double rx = (map_x_.at<float>(y, x) - pin_.cx) / pin_.f, ry = (map_y_.at<float>(y, x) - pin_.cy) / pin_.f;
                const double tau = base + ((y + 0.5) / H - 0.5) * R;
                const double P[3] = {rx, ry, 1.0};
                double Q[3];
                double th[3];
                turn_of(m, tau, th);
                rot(th, 1.0, P, Q);
                xr[x] = static_cast<float>(pin_.f * Q[0] / Q[2] + pin_.cx);
                yr[x] = static_cast<float>(pin_.f * Q[1] / Q[2] + pin_.cy);
                continue;
            }
            xr[x] = mx.at<float>(by, best);       // a stretched background: the far side's own source
            edge.at<uint8_t>(y, x) = 2;
            yr[x] = my.at<float>(by, best);
        }
    });
    // a hole's copy may read a hole filled earlier in the same row: only covered pixels are read above
    // (zt is never written in pass 3), so the order does not matter

    const double t_fill = ms_since(tp0);
    if (kind) *kind = edge;
    if (st) st->ms_fwd += t_fwd, st->ms_chunks += t_chunks - t_fwd, st->ms_raster += t_raster - t_chunks, st->ms_fill += t_fill - t_raster;
    if (st) {
        for (int y = 0; y < H; ++y) st->holes += holes[y], st->unrecorded += unrec[y], st->stretched += stretched[y];
        for (int j = 0; j < Hp; ++j) st->invalid_src += bad[j], st->max_row_iters = std::max(st->max_row_iters, iters[j]);
        std::vector<double> rows(H, 0.0);
        parallel_for(H, threads_, [&](int y) {
            const float *a = mx.ptr<float>(y), *b = my.ptr<float>(y), *c = map_x_.ptr<float>(y), *d = map_y_.ptr<float>(y);
            double best = 0;
            for (int x = 0; x < W; ++x) {
                const double dx = a[x] - c[x], dy = b[x] - d[x], s = dx * dx + dy * dy;
                if (s > best) best = s;
            }
            rows[y] = best;
        });
        st->max_shift_px = std::max(st->max_shift_px, std::sqrt(*std::max_element(rows.begin(), rows.end())));
    }
}

cv::Mat Stage::expose(const cv::Mat& render_bgr, const cv::Mat& depth, const Motion& m, const Shutter& sh, double gamma, double beta,
                      Stats* st) const {
    if (render_bgr.type() != CV_8UC3 || render_bgr.rows != pin_.h || render_bgr.cols != pin_.w)
        throw std::invalid_argument("camera_stage: the render must be CV_8UC3 at the pinhole's size");
    const auto t0 = Clock::now();
    double L = 0;
    const std::vector<double> ts = instants(depth, m, sh, &L);
    // the render in linear light once (sensor_sim.to_linear)
    const std::vector<float> lut = linear_lut(gamma, beta);
    cv::Mat lin(render_bgr.size(), CV_32FC3);
    parallel_for(render_bgr.rows, threads_, [&](int r) {
        const uint8_t* a = render_bgr.ptr<uint8_t>(r);
        float* o = lin.ptr<float>(r);
        for (int i = 0; i < render_bgr.cols * 3; ++i) o[i] = lut[a[i]];
    });
    cv::Mat acc(lens_.h, lens_.w, CV_32FC3, cv::Scalar::all(0));
    double ms_warp = 0, ms_sample = 0;
    Stats local;
    for (double e : ts) {
        const auto tw = Clock::now();
        cv::Mat mx, my;
        source_map(depth, m, sh, e, mx, my, &local);
        ms_warp += ms_since(tw);
        const auto ts0 = Clock::now();
        cv::Mat s;
        cv::remap(lin, s, mx, my, cv::INTER_LINEAR, cv::BORDER_REPLICATE);
        acc += s;
        ms_sample += ms_since(ts0);
    }
    if (ts.size() > 1) acc *= 1.0 / static_cast<double>(ts.size());
    if (st) {
        local.n_sub = static_cast<int>(ts.size());
        local.L_px = L;
        local.ms_warp = ms_warp;
        local.ms_sample = ms_sample + (ms_since(t0) - ms_warp - ms_sample);
        *st = local;
    }
    return acc;
}

// ------------------------------------------------------------------------------ the depth ---

namespace {

// the ray o + t d against an axis-aligned box: the entry t (or the exit when inside), +inf if missed
inline double slab(const double o[3], const double d[3], const float* box) {
    double t0 = 0.0, t1 = std::numeric_limits<double>::infinity();
    for (int a = 0; a < 3; ++a) {
        const double inv = 1.0 / d[a];
        double ta = (box[a] - o[a]) * inv, tb = (box[3 + a] - o[a]) * inv;
        if (ta > tb) std::swap(ta, tb);
        t0 = std::max(t0, ta), t1 = std::min(t1, tb);
        if (t0 > t1) return std::numeric_limits<double>::infinity();
    }
    return t0;
}

// Moller-Trumbore, both faces: t > 0 or +inf
inline double tri_hit(const double o[3], const double d[3], const float* v) {
    const double e1[3] = {v[3] - v[0], v[4] - v[1], v[5] - v[2]}, e2[3] = {v[6] - v[0], v[7] - v[1], v[8] - v[2]};
    const double p[3] = {d[1] * e2[2] - d[2] * e2[1], d[2] * e2[0] - d[0] * e2[2], d[0] * e2[1] - d[1] * e2[0]};
    const double det = e1[0] * p[0] + e1[1] * p[1] + e1[2] * p[2];
    if (std::fabs(det) < 1e-14) return std::numeric_limits<double>::infinity();
    const double inv = 1.0 / det;
    const double s[3] = {o[0] - v[0], o[1] - v[1], o[2] - v[2]};
    const double u = (s[0] * p[0] + s[1] * p[1] + s[2] * p[2]) * inv;
    if (u < 0.0 || u > 1.0) return std::numeric_limits<double>::infinity();
    const double q[3] = {s[1] * e1[2] - s[2] * e1[1], s[2] * e1[0] - s[0] * e1[2], s[0] * e1[1] - s[1] * e1[0]};
    const double w = (d[0] * q[0] + d[1] * q[1] + d[2] * q[2]) * inv;
    if (w < 0.0 || u + w > 1.0) return std::numeric_limits<double>::infinity();
    const double t = (e2[0] * q[0] + e2[1] * q[1] + e2[2] * q[2]) * inv;
    return t > 1e-6 ? t : std::numeric_limits<double>::infinity();
}

}  // namespace

cv::Mat scene_depth(const Scene& s, const Pinhole& pin, const double R[9], const double c[3], int threads) {
    cv::Mat out(pin.h, pin.w, CV_32FC1);
    const int nm = static_cast<int>(s.mesh_first.size());
    parallel_for(pin.h, resolve_threads(threads), [&](int j) {
        float* row = out.ptr<float>(j);
        for (int i = 0; i < pin.w; ++i) {
            // the ray t (x, y, 1) in the camera: t IS the planar depth
            const double x = (i - pin.cx) / pin.f, y = (j - pin.cy) / pin.f;
            const double d[3] = {R[0] * x + R[1] * y + R[2], R[3] * x + R[4] * y + R[5], R[6] * x + R[7] * y + R[8]};
            double best = std::numeric_limits<double>::infinity();
            if (s.floor && d[2] > 1e-12) {
                const double t = -c[2] / d[2];
                const double pn = c[0] + t * d[0] - s.sphere_c[0], pe = c[1] + t * d[1] - s.sphere_c[1];
                if (t > 0 && std::fabs(pn) <= s.floor_half && std::fabs(pe) <= s.floor_half) best = t;
            }
            if (s.sphere) {
                const double oc[3] = {c[0] - s.sphere_c[0], c[1] - s.sphere_c[1], c[2] - s.sphere_c[2]};
                const double A = d[0] * d[0] + d[1] * d[1] + d[2] * d[2], B = oc[0] * d[0] + oc[1] * d[1] + oc[2] * d[2];
                const double C = oc[0] * oc[0] + oc[1] * oc[1] + oc[2] * oc[2] - s.sphere_r * s.sphere_r;
                const double disc = B * B - A * C;
                if (disc >= 0) {
                    const double t = (-B + std::sqrt(disc)) / A;          // inside: the far root
                    if (t > 0) best = std::min(best, t);
                }
            }
            for (int k = 0; k < nm; ++k) {
                const double tb = slab(c, d, &s.mesh_box[6 * k]);
                if (!(tb < best)) continue;
                const int f0 = s.mesh_first[k], n = s.mesh_count[k];
                for (int q = f0; q < f0 + n; ++q) best = std::min(best, tri_hit(c, d, &s.tri[9 * static_cast<size_t>(q)]));
            }
            row[i] = static_cast<float>(std::isfinite(best) ? best : s.far_m);
        }
    });
    return out;
}

}  // namespace simcam
