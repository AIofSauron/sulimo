// gsc_print.cpp -- the E2f print-consistency scorer (gsc_print.py score, texture, print_channel, face_coords, predicted, corr) in C++
// (gsc-port S3; see gsc_ev.hpp).  The arithmetic follows numpy's dtypes: the picture's print channel and the template are float32
// (numpy's float32 log is its AVX2 kernel, emulated bit for bit below; float32 sums are numpy's pairwise sums), the panel coordinates
// float64.  Semantics-preserving reuse: the picture's blur is done once per picture (the Python blurs it per group), the undistorted
// pixel rays once per camera (the Python undistorts each group's pixels per hypothesis), and corr()'s centring of the picture side once
// per registration sweep (the Python recomputes the same numbers per registration).
#include <opencv2/core.hpp>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>

#include "cuda/gsc_cu.hpp"
#include "gsc_cuda.hpp"
#include "gsc_fastpath.hpp"
#include "cuda/gsc_fast.hpp"
#include "gsc_ev.hpp"
#include "gsc_options.hpp"

namespace gsc {

namespace {

constexpr double SIG_M = 0.02, TOL_M = 0.28, TOL_STEP = 0.04, SHIFT = 2 * 1.049, COVER_MIN = 0.90;
constexpr int N_PX_MAX = 4000;

// numpy >= 1.20 float32 log on AVX2 + FMA3 (loops_exponent_log.dispatch.c.src simd_log_FLOAT): range reduction to [sqrt(.5), sqrt(2)),
// a 5/5 rational polynomial in fma, + exponent * ln 2.  Checked bit for bit against np.log on 3.3 M float32 values (rtmo numpy 1.26.4
// and the system numpy 1.21.5); glibc's logf differs on 3.6 % of them.
float np_logf(float xin) {
    const float P0 = 0.000000000000000000000e+00f, P1 = 9.999999999999998702752e-01f, P2 = 2.112677543073053063722e+00f,
                P3 = 1.480000633576506585156e+00f, P4 = 3.808837741388407920751e-01f, P5 = 2.589979117907922693523e-02f;
    const float Q0 = 1.000000000000000000000e+00f, Q1 = 2.612677543073109236779e+00f, Q2 = 2.453006071784736363091e+00f,
                Q3 = 9.864942958519418960339e-01f, Q4 = 1.546476374983906719538e-01f, Q5 = 5.875095403124574342950e-03f;
    const float LOGE2 = 0.693147180559945309417232121458176568f, SQRT1_2 = 0.707106781186547524400844362104849039f;
    if (std::isnan(xin)) return xin;
    if (xin < 0.0f) return -std::numeric_limits<float>::quiet_NaN();
    if (xin == 0.0f) return -std::numeric_limits<float>::infinity();
    if (std::isinf(xin)) return xin;
    float x = xin;
    const bool den = x < 1.17549435e-38f;
    if (den) x = x * 0x1p100f;
    uint32_t b;
    std::memcpy(&b, &x, 4);
    float e = static_cast<float>(static_cast<int32_t>(b >> 23) - 126);
    if (den) e = e - 100.0f;
    const uint32_t mb = (b & 0x7fffffu) | (126u << 23);
    float m;
    std::memcpy(&m, &mb, 4);
    if (m <= SQRT1_2) {
        m = m + m;
        e = e - 1.0f;
    }
    m = m - 1.0f;
    float num = std::fmaf(P5, m, P4);
    num = std::fmaf(num, m, P3);
    num = std::fmaf(num, m, P2);
    num = std::fmaf(num, m, P1);
    num = std::fmaf(num, m, P0);
    float dd = std::fmaf(Q5, m, Q4);
    dd = std::fmaf(dd, m, Q3);
    dd = std::fmaf(dd, m, Q2);
    dd = std::fmaf(dd, m, Q1);
    dd = std::fmaf(dd, m, Q0);
    const float poly = num / dd;
    return std::fmaf(e, LOGE2, poly);
}

// numpy's FLOAT_pairwise_sum (float accumulators); the reduction adds it to the identity 0
float pairwise_f(const float* a, long n) {
    if (n < 8) {
        float s = 0.0f;
        for (long q = 0; q < n; ++q) s += a[q];
        return s;
    }
    if (n <= 128) {
        float r[8];
        for (int q = 0; q < 8; ++q) r[q] = a[q];
        long q = 8;
        for (; q < n - (n % 8); q += 8)
            for (int k = 0; k < 8; ++k) r[k] += a[q + k];
        float res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; q < n; ++q) res += a[q];
        return res;
    }
    long n2 = n / 2;
    n2 -= n2 % 8;
    return pairwise_f(a, n2) + pairwise_f(a + n2, n - n2);
}

// np.add.reduce of a contiguous float32 array: the ufunc loop sees the array in buffer-size chunks (8192 elements), pairwise inside each
// chunk, accumulated into the output (identity 0) chunk by chunk
inline float sum_f(const float* a, long n) {
    float s = 0.0f;
    for (long i = 0; i < n; i += 8192) s = s + pairwise_f(a + i, std::min<long>(8192, n - i));
    return s;
}
inline float mean_f(const float* a, long n) { return sum_f(a, n) / static_cast<float>(n); }

// gsc_print.corr with a (the picture side) already centred: A = a - a.mean(), saa = (A * A).sum()
struct Centred {
    std::vector<float> A;
    float saa = 0;
};

Centred centre(const std::vector<float>& a) {
    Centred c;
    const long n = static_cast<long>(a.size());
    const float m = mean_f(a.data(), n);
    c.A.resize(n);
    for (long q = 0; q < n; ++q) c.A[q] = a[q] - m;
    std::vector<float> t(n);
    for (long q = 0; q < n; ++q) t[q] = c.A[q] * c.A[q];
    c.saa = sum_f(t.data(), n);
    return c;
}

double corr_c(const Centred& a, const float* b, long n, std::vector<float>& B, std::vector<float>& t) {
    B.resize(n);
    t.resize(n);
    const float mb = mean_f(b, n);
    for (long q = 0; q < n; ++q) B[q] = b[q] - mb;
    for (long q = 0; q < n; ++q) t[q] = B[q] * B[q];
    const float sbb = sum_f(t.data(), n);
    const float prod = a.saa * sbb;                      // float32 * float32
    const double den = std::sqrt(static_cast<double>(prod));
    for (long q = 0; q < n; ++q) t[q] = a.A[q] * B[q];
    const float sab = sum_f(t.data(), n);
    return den > 1e-12 ? static_cast<double>(sab) / den : 0.0;
}

inline bool in_ring(double x, double y) {
    const double ax = std::fabs(x), ay = std::fabs(y);
    return (ax <= HO) && (ay <= HO) && !((ax < HI) && (ay < HI));
}

// gsc_print.predicted at one point: (value, ok); value 0 where not ok (np.nan_to_num of the NaN)
inline float pred(const PrintTemplate& T, double x, double y, bool& ok) {
    ok = std::isfinite(x) && std::isfinite(y) && in_ring(x, y);
    if (!ok) return 0.0f;
    long u = static_cast<long>((x + HO) / T.mpp), v = static_cast<long>((y + HO) / T.mpp);
    u = std::min<long>(std::max<long>(u, 0), T.w - 1);
    v = std::min<long>(std::max<long>(v, 0), T.h - 1);
    return T.tex[v * T.w + u];
}

// np.arange(-TOL_M, TOL_M + 1e-9, TOL_STEP): start, start + step, then numpy's fill: start + i * ((start + step) - start)
std::vector<double> reg_grid() {
    const double start = -TOL_M, stop = TOL_M + 1e-9;
    const long len = static_cast<long>(std::ceil((stop - start) / TOL_STEP));
    std::vector<double> g(len);
    g[0] = start;
    if (len > 1) g[1] = start + TOL_STEP;
    const double delta = g.size() > 1 ? g[1] - g[0] : 0.0;
    for (long i = 2; i < len; ++i) g[i] = start + i * delta;
    return g;
}

// numpy.percentile(q, p) (linear) of float32 values: float32 endpoints, float64 lerp (numpy's _lerp)
double percentile_f(std::vector<float> q, double p) {
    const long n = static_cast<long>(q.size());
    std::sort(q.begin(), q.end());
    const double vi = (n - 1) * (p / 100.0);
    long lo = static_cast<long>(std::floor(vi)), hi = lo + 1;
    double g = vi - lo;
    if (vi >= n - 1) { lo = hi = n - 1; g = vi - std::floor(vi); }
    if (lo < 0) lo = 0;
    if (hi > n - 1) hi = n - 1;
    const float a = q[lo], b = q[hi];
    const float d = b - a;
    return g >= 0.5 ? static_cast<double>(b) - static_cast<double>(d) * (1 - g) : static_cast<double>(a) + static_cast<double>(d) * g;
}

std::string alias_name(int sx, int sy) {
    auto one = [](int s) { return s < 0 ? std::string("-1") : s > 0 ? std::string("+1") : std::string("+0"); };
    return one(sx) + "," + one(sy);
}

}  // namespace

// ------------------------------------------------------------------------------------------------ template, picture
PrintTemplate print_template_from_mask(const uint8_t* mask, int h, int w) {
    cv::Mat pm(h, w, CV_32F);
    for (int q = 0; q < h * w; ++q) pm.at<float>(q / w, q % w) = mask[q] ? 1.0f : 0.0f;
    PrintTemplate T;
    T.h = h;
    T.w = w;
    T.mpp = 2 * HO / h;
    const double s = SIG_M / T.mpp;
    cv::Mat bl;
    cv::GaussianBlur(pm, bl, cv::Size(0, 0), s);
    T.tex.assign(reinterpret_cast<const float*>(bl.data), reinterpret_cast<const float*>(bl.data) + h * w);
    static std::atomic<uint64_t> next_id{1};
    T.id = next_id++;
    return T;
}

PrintTemplate load_print_template(const std::string& path) {
    const cv::Mat im = cv::imread(path, cv::IMREAD_COLOR);
    if (im.empty()) throw std::runtime_error("load_print_template: cannot read " + path);
    cv::Mat hsv;
    cv::cvtColor(im, hsv, cv::COLOR_BGR2HSV);
    std::vector<uint8_t> mask(im.rows * im.cols);
    for (int r = 0; r < im.rows; ++r)
        for (int c = 0; c < im.cols; ++c) {
            const cv::Vec3b p = hsv.at<cv::Vec3b>(r, c);
            mask[r * im.cols + c] = (p[1] < 138) && (p[2] > 60);
        }
    return print_template_from_mask(mask.data(), im.rows, im.cols);
}

PrintPicture print_picture(const uint8_t* bgr, int h, int w) {
    if (h != H || w != W) throw std::invalid_argument("print_picture: a 640 x 360 picture");
    const long long t0 = thread_cpu_ns();
    cv::Mat im(h, w, CV_8UC3, const_cast<uint8_t*>(bgr)), f32, bl;
    im.convertTo(f32, CV_32F);
    cv::GaussianBlur(f32, bl, cv::Size(0, 0), 0.7);
    PrintPicture P;
    P.f.assign(reinterpret_cast<const float*>(bl.data), reinterpret_cast<const float*>(bl.data) + h * w * 3);
    P.cpu_ns = thread_cpu_ns() - t0;
    return P;
}

float PrintPicture::channel(int u, int v) const {
    const float* p = &f[3 * (v * W + u)];
    const float a = (p[0] + p[1]) / 2.0f + 8.0f;
    const float b = p[2] + 8.0f;
    return np_logf(a) - np_logf(b);
}

const std::vector<double>& pixel_rays(const Camera& cam) {
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    if (!cam.px_rays) {
        cv::Mat uv(H * W, 1, CV_64FC2), out;
        for (int v = 0; v < H; ++v)
            for (int u = 0; u < W; ++u) uv.at<cv::Vec2d>(v * W + u, 0) = cv::Vec2d(u + 0.5, v + 0.5);
        cv::Mat Km(3, 3, CV_64F, const_cast<double*>(cam.K)), Dm(1, 5, CV_64F, const_cast<double*>(cam.dist));
        // gsc_geom.Camera.undistort_px: cv2.undistortPointsIter(pts, K, dist, None, None, (COUNT | EPS, 50, 1e-12)), point by point
        cv::undistortPoints(uv, out, Km, Dm, cv::noArray(), cv::noArray(),
                            cv::TermCriteria(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 50, 1e-12));
        auto rays = std::make_shared<std::vector<double>>(2 * H * W);
        for (int q = 0; q < H * W; ++q) {
            const cv::Vec2d& p = out.at<cv::Vec2d>(q, 0);
            (*rays)[2 * q] = p[0];
            (*rays)[2 * q + 1] = p[1];
        }
        cam.px_rays = rays;
    }
    return *cam.px_rays;
}

// ------------------------------------------------------------------------------------------------ score
PrintScore print_score(const PrintTemplate& T, const Camera& cam, const PrintPicture& P, const std::vector<int>& js, const std::vector<int>& is,
                       const Mat3& R, const Vec3& t, const std::vector<int>* sel_pos, Rng* rng) {
    const long long t0 = thread_cpu_ns();
    const std::vector<double>& rays = pixel_rays(cam);
    PrintScore o;
    const long nc = static_cast<long>(js.size()), np_ = 16 * nc;
    o.n_px = static_cast<int>(np_);
    const double NaN = std::numeric_limits<double>::quiet_NaN();
    if (np_ < 64) {
        o.early = true;
        o.cover = 0.0;
        o.score = o.margin = o.contrast = NaN;
        o.cpu_ns = thread_cpu_ns() - t0;
        return o;
    }
    // pixels (4 x 4 per cell, row-major inside the cell), print channel, face-plane coordinates
    std::vector<float> ch(np_);
    std::vector<double> x(np_), y(np_);
    const Vec3 nz = R.col(2);
    Vec3 p0;
    for (int a = 0; a < 3; ++a) p0[a] = t[a] + (R(a, 0) * 0.0 + R(a, 1) * 0.0 + R(a, 2) * (-HD));
    const double np0 = nz[0] * p0[0] + nz[1] * p0[1] + nz[2] * p0[2];
    for (long c = 0; c < nc; ++c)
        for (int k = 0; k < 16; ++k) {
            const long q = 16 * c + k;
            const int u = STRIDE * is[c] + (k % 4), v = STRIDE * js[c] + (k / 4);
            ch[q] = P.channel(u, v);
            const double dx = rays[2 * (v * W + u)], dy = rays[2 * (v * W + u) + 1];
            const double den = dx * nz[0] + dy * nz[1] + 1.0 * nz[2];
            const double lam = std::fabs(den) > 1e-9 ? np0 / den : -1.0;
            const double X0 = lam * dx - t[0], X1 = lam * dy - t[1], X2 = lam * 1.0 - t[2];
            x[q] = X0 * R(0, 0) + X1 * R(1, 0) + X2 * R(2, 0);
            y[q] = X0 * R(0, 1) + X1 * R(1, 1) + X2 * R(2, 1);
            if (lam <= 0.05) x[q] = y[q] = NaN;
        }
    std::vector<uint8_t> okH(np_);
    std::vector<float> pH(np_);
    long nok = 0;
    for (long q = 0; q < np_; ++q) {
        bool ok;
        pH[q] = pred(T, x[q], y[q], ok);
        okH[q] = ok;
        nok += ok;
    }
    o.cover = static_cast<double>(nok) / static_cast<double>(np_);
    if (nok < 64) {
        o.early = true;
        o.score = o.margin = o.contrast = NaN;
        o.cpu_ns = thread_cpu_ns() - t0;
        return o;
    }
    std::vector<float> qv, pv;
    std::vector<long> sel;
    for (long q = 0; q < np_; ++q)
        if (okH[q]) {
            qv.push_back(ch[q]);
            pv.push_back(pH[q]);
            sel.push_back(q);
        }
    o.contrast = percentile_f(qv, 90) - percentile_f(qv, 10);
    long nsh = 0;
    for (float v : pv) nsh += v > 0.5f;
    o.has_share = true;
    o.pred_print_share = static_cast<double>(nsh) / static_cast<double>(pv.size());
    std::vector<float> Bb, tt;
    o.score0 = corr_c(centre(qv), pv.data(), static_cast<long>(pv.size()), Bb, tt);
    o.n_ok = static_cast<int>(sel.size());
    if (static_cast<long>(sel.size()) > N_PX_MAX) {
        std::vector<int> pos;
        if (sel_pos) {
            pos = *sel_pos;
        } else {
            (void)rng;               // gsc_print: np.random.default_rng(len(sel)).choice(sel, N_PX_MAX, replace=False), sorted
            Rng own(static_cast<uint64_t>(sel.size()));
            std::vector<int> all(sel.size());
            std::iota(all.begin(), all.end(), 0);
            pos = own.choice(all, N_PX_MAX);
            std::sort(pos.begin(), pos.end());
        }
        std::vector<long> s2;
        for (int p : pos) s2.push_back(sel.at(p));
        sel.swap(s2);
    }
    const long ns = static_cast<long>(sel.size());
    o.n_sel = static_cast<int>(ns);
    std::vector<double> xs(ns), ys(ns);
    std::vector<float> cs(ns);
    for (long k = 0; k < ns; ++k) {
        xs[k] = x[sel[k]];
        ys[k] = y[sel[k]];
        cs[k] = ch[sel[k]];
    }
    const std::vector<double> grid = reg_grid();
    // one registration search; its own buffers, so the base and the alias searches run in parallel
    auto best = [&](double dx, double dy, const std::vector<uint8_t>* m, double& b, double arg[2], long& nreg) {
        std::vector<float> a, pbuf, Bl, tl;
        std::vector<long> ix;
        for (long k = 0; k < ns; ++k)
            if (!m || (*m)[k]) { a.push_back(cs[k]); ix.push_back(k); }
        const long nm = static_cast<long>(ix.size());
        const Centred ca = centre(a);
        b = -1.0;
        arg[0] = arg[1] = 0.0;
        pbuf.resize(nm);
        for (double ox : grid)
            for (double oy : grid) {
                for (long k = 0; k < nm; ++k) {
                    bool ok;
                    pbuf[k] = pred(T, (xs[ix[k]] - dx) - ox, (ys[ix[k]] - dy) - oy, ok);
                }
                ++nreg;
                const double s = corr_c(ca, pbuf.data(), nm, Bl, tl);
                if (s > b) {
                    b = s;
                    arg[0] = ox;
                    arg[1] = oy;
                }
            }
    };
    // item 0: the published pose; items 1..8: the aliases shifted by (dx, dy), dx outer, dy inner (the Python's order)
    const double SH[3] = {-SHIFT, 0.0, SHIFT};
    struct Item { int a, b; bool used = false, all = true; PrintAlias pa; long nreg = 0; };
    std::vector<Item> items(9);
    for (int q = 0, ia = 0; ia < 3; ++ia)
        for (int ib = 0; ib < 3; ++ib) {
            if (ia == 1 && ib == 1) continue;
            items[1 + q].a = ia;
            items[1 + q].b = ib;
            ++q;
        }
    if (fast_active()) {
        // the real-time path: every item's searches built here (the same masks / covers), all their registrations in one FP32 GPU call,
        // each search's first maximum taken here in the CPU's (ox outer, oy inner) order
        struct Srch { int item, kind; double dx, dy; const std::vector<uint8_t>* m; };
        std::vector<std::vector<uint8_t>> masks(9);
        std::vector<Srch> sr;
        sr.push_back({0, 0, 0.0, 0.0, nullptr});
        for (int i = 1; i < 9; ++i) {
            Item& it = items[i];
            const double dx = SH[it.a], dy = SH[it.b];
            long both = 0;
            std::vector<uint8_t> oka(np_);
            for (long q = 0; q < np_; ++q) {
                bool ok;
                pred(T, x[q] - dx, y[q] - dy, ok);
                oka[q] = ok;
                both += ok && okH[q];
            }
            const double cov = static_cast<double>(both) / static_cast<double>(std::max<long>(nok, 1));
            if (cov < COVER_MIN) continue;
            it.used = true;
            masks[i].resize(ns);
            for (long k = 0; k < ns; ++k) {
                masks[i][k] = oka[sel[k]];
                it.all = it.all && masks[i][k];
            }
            it.pa.cover = cov;
            sr.push_back({i, 0, dx, dy, &masks[i]});
            if (!it.all) sr.push_back({i, 1, 0.0, 0.0, &masks[i]});
        }
        const int nsr = static_cast<int>(sr.size()), ng = static_cast<int>(grid.size());
        std::vector<int> nn(nsr), off(nsr);
        std::vector<float> Aall, xd, yd, gf(grid.begin(), grid.end());
        for (int s = 0; s < nsr; ++s) {
            std::vector<float> a;
            std::vector<long> ix;
            for (long k = 0; k < ns; ++k)
                if (!sr[s].m || (*sr[s].m)[k]) { a.push_back(cs[k]); ix.push_back(k); }
            float mu = 0.0f;
            for (float v : a) mu += v;
            mu /= static_cast<float>(std::max<size_t>(a.size(), 1));
            off[s] = static_cast<int>(Aall.size());
            nn[s] = static_cast<int>(ix.size());
            for (float v : a) Aall.push_back(v - mu);
            for (long k : ix) {
                xd.push_back(static_cast<float>(xs[k] - sr[s].dx));
                yd.push_back(static_cast<float>(ys[k] - sr[s].dy));
            }
        }
        std::vector<float> sc(static_cast<size_t>(nsr) * ng * ng);
        std::vector<uint8_t> scf(sc.size(), 1);
        fast::PrintTex tx;
        tx.tex = T.tex.data();
        tx.w = T.w;
        tx.h = T.h;
        tx.mpp = static_cast<float>(T.mpp);
        tx.key = T.id;
        const fast::Preempt ppre = print_preempt_cfg();
        fast::print_regs(tx, nsr, nn.data(), off.data(), Aall.data(), xd.data(), yd.data(), ng, gf.data(), sc.data(), &ppre, scf.data());
        // each search's first maximum (ox outer, oy inner) over the fully correlated shifts
        auto argmax = [&](const std::vector<float>& v, const std::vector<uint8_t>* f, int s) {
            int ib = -1;
            double b = -1.0;
            for (int r = 0; r < ng * ng; ++r) {
                const size_t q = static_cast<size_t>(s) * ng * ng + r;
                if (f && !(*f)[q]) continue;
                if (v[q] > b) { b = v[q]; ib = r; }
            }
            return ib;
        };
        if (options().fast_print_check && std::find(scf.begin(), scf.end(), 0) != scf.end()) {
            std::vector<float> sc2(sc.size());
            fast::print_regs(tx, nsr, nn.data(), off.data(), Aall.data(), xd.data(), yd.data(), ng, gf.data(), sc2.data());
            long long moved = 0;
            for (int s = 0; s < nsr; ++s) moved += argmax(sc, &scf, s) != argmax(sc2, nullptr, s);
            note_print_check(nsr, moved);
        }
        for (int s = 0; s < nsr; ++s) {
            double b = -1.0, arg[2] = {0.0, 0.0};
            for (int ix = 0; ix < ng; ++ix)
                for (int iy = 0; iy < ng; ++iy) {
                    if (!scf[static_cast<size_t>(s) * ng * ng + ix * ng + iy]) continue;
                    const double v = sc[static_cast<size_t>(s) * ng * ng + ix * ng + iy];
                    if (v > b) {
                        b = v;
                        arg[0] = grid[ix];
                        arg[1] = grid[iy];
                    }
                }
            Item& it = items[sr[s].item];
            it.nreg += static_cast<long>(ng) * ng;
            if (sr[s].item == 0) {
                o.score = b;
                o.reg[0] = arg[0];
                o.reg[1] = arg[1];
            } else if (sr[s].kind == 0) {
                it.pa.score = b;
                it.pa.reg[0] = arg[0];
                it.pa.reg[1] = arg[1];
            } else {
                it.pa.score_H_same = b;
            }
        }
    } else if (cuda_active()) {
        // the CUDA path: every item's searches built here (the same masks / covers), all their registrations in one launch (the scores
        // bit for bit the CPU's: gsc_cu.hpp), each search's first maximum taken here in the CPU's (ox outer, oy inner) order
        struct Srch { int item, kind; double dx, dy; const std::vector<uint8_t>* m; };    // kind 0: score, 1: score_H_same
        std::vector<std::vector<uint8_t>> masks(9);
        std::vector<Srch> sr;
        sr.push_back({0, 0, 0.0, 0.0, nullptr});
        for (int i = 1; i < 9; ++i) {
            Item& it = items[i];
            const double dx = SH[it.a], dy = SH[it.b];
            long both = 0;
            std::vector<uint8_t> oka(np_);
            for (long q = 0; q < np_; ++q) {
                bool ok;
                pred(T, x[q] - dx, y[q] - dy, ok);
                oka[q] = ok;
                both += ok && okH[q];
            }
            const double cov = static_cast<double>(both) / static_cast<double>(std::max<long>(nok, 1));
            if (cov < COVER_MIN) continue;
            it.used = true;
            masks[i].resize(ns);
            for (long k = 0; k < ns; ++k) {
                masks[i][k] = oka[sel[k]];
                it.all = it.all && masks[i][k];
            }
            it.pa.cover = cov;
            sr.push_back({i, 0, dx, dy, &masks[i]});
            if (!it.all) sr.push_back({i, 1, 0.0, 0.0, &masks[i]});
        }
        const int nsr = static_cast<int>(sr.size()), ng = static_cast<int>(grid.size());
        std::vector<int> nn(nsr), off(nsr);
        std::vector<float> saa(nsr), Aall;
        std::vector<double> xd, yd;
        for (int s = 0; s < nsr; ++s) {
            std::vector<float> a;
            std::vector<long> ix;
            for (long k = 0; k < ns; ++k)
                if (!sr[s].m || (*sr[s].m)[k]) { a.push_back(cs[k]); ix.push_back(k); }
            const Centred ca = centre(a);
            off[s] = static_cast<int>(Aall.size());
            nn[s] = static_cast<int>(ix.size());
            saa[s] = ca.saa;
            Aall.insert(Aall.end(), ca.A.begin(), ca.A.end());
            for (long k : ix) {
                xd.push_back(xs[k] - sr[s].dx);
                yd.push_back(ys[k] - sr[s].dy);
            }
        }
        std::vector<double> sc(static_cast<size_t>(nsr) * ng * ng);
        cu::PrintTex tx;
        tx.tex = T.tex.data();
        tx.w = T.w;
        tx.h = T.h;
        tx.mpp = T.mpp;
        tx.key = T.id;
        long long nf = 0;
        CudaStats& S = cuda_stats();
        const auto tg = std::chrono::steady_clock::now();
        cu::print_regs(tx, nsr, nn.data(), off.data(), Aall.data(), saa.data(), xd.data(), yd.data(), ng, grid.data(), sc.data(), &nf);
        const long long dg = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - tg).count();
        S.gpu_ns += dg;
        S.pr_ns += dg;
        ++S.launches;
        ++S.pr_launch;
        S.print_reg += static_cast<long long>(nsr) * ng * ng;
        S.print_px += static_cast<long long>(xd.size()) * ng * ng;
        S.print_px_fp64 += nf;
        for (int s = 0; s < nsr; ++s) {
            double b = -1.0, arg[2] = {0.0, 0.0};
            for (int ix = 0; ix < ng; ++ix)
                for (int iy = 0; iy < ng; ++iy) {
                    const double v = sc[static_cast<size_t>(s) * ng * ng + ix * ng + iy];
                    if (v > b) {
                        b = v;
                        arg[0] = grid[ix];
                        arg[1] = grid[iy];
                    }
                }
            Item& it = items[sr[s].item];
            it.nreg += static_cast<long>(ng) * ng;
            if (sr[s].item == 0) {
                o.score = b;
                o.reg[0] = arg[0];
                o.reg[1] = arg[1];
            } else if (sr[s].kind == 0) {
                it.pa.score = b;
                it.pa.reg[0] = arg[0];
                it.pa.reg[1] = arg[1];
            } else {
                it.pa.score_H_same = b;
            }
        }
    } else parallel_for(9, [&](int i) {
        Item& it = items[i];
        if (i == 0) {
            best(0.0, 0.0, nullptr, o.score, o.reg, it.nreg);
            return;
        }
        const double dx = SH[it.a], dy = SH[it.b];
        long both = 0;
        std::vector<uint8_t> oka(np_);
        for (long q = 0; q < np_; ++q) {
            bool ok;
            pred(T, x[q] - dx, y[q] - dy, ok);
            oka[q] = ok;
            both += ok && okH[q];
        }
        const double cov = static_cast<double>(both) / static_cast<double>(std::max<long>(nok, 1));
        if (cov < COVER_MIN) return;
        it.used = true;
        std::vector<uint8_t> m(ns);
        for (long k = 0; k < ns; ++k) {
            m[k] = oka[sel[k]];
            it.all = it.all && m[k];
        }
        it.pa.cover = cov;
        best(dx, dy, &m, it.pa.score, it.pa.reg, it.nreg);
        if (!it.all) {
            double dummy[2];
            best(0.0, 0.0, &m, it.pa.score_H_same, dummy, it.nreg);
        }
    });
    std::map<std::string, PrintAlias> alts;
    std::vector<std::string> order;
    for (int i = 0; i < 9; ++i) {
        o.n_reg += static_cast<int>(items[i].nreg);
        if (i == 0 || !items[i].used) continue;
        if (items[i].all) items[i].pa.score_H_same = o.score;
        const std::string nm = alias_name(items[i].a - 1, items[i].b - 1);
        alts[nm] = items[i].pa;
        order.push_back(nm);
    }
    // min(score_H_same - score) over the aliases in the Python's insertion order (dx outer, dy inner), default inf
    o.margin = std::numeric_limits<double>::infinity();
    bool first = true;
    for (const auto& nm : order) {
        const PrintAlias& pa = alts.at(nm);
        const double v = pa.score_H_same - pa.score;
        if (first || v < o.margin) o.margin = v;
        first = false;
    }
    for (const auto& kv : alts) o.alts.emplace_back(kv.first, kv.second);
    o.cpu_ns = thread_cpu_ns() - t0;
    return o;
}

}  // namespace gsc
