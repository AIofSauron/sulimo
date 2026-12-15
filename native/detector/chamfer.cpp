// gate_prior's chamfer refinement (DET_PRIOR): pose_from_corners, mask_edge_distance_transform,
// chamfer_refine_translation (_lm_stage, _project_rotated, _sample_dt, _robust_cost),
// chamfer_accept, opencv_pose_to_body, refine_detection_pose.
// Idea after De Wagter et al. 2022 (docs/references.md).
#include <algorithm>
#include <cmath>
#include <atomic>
#include <climits>
#include <cstring>
#include <functional>
#include <limits>

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

#include "gate_core.hpp"
#include "npcompat.hpp"

namespace gn {

namespace {
const double kInf = std::numeric_limits<double>::infinity();
const double kNaN = std::numeric_limits<double>::quiet_NaN();

struct Proj {
    std::vector<double> u, v;     // NaN behind the camera
};

// _project_rotated(Xr, t, K) with camera_model.distort_norm
void project_rotated(const Config& cfg, const std::vector<double>& Xr, const double t[3], Proj& p) {
    const size_t n = Xr.size() / 3;
    p.u.resize(n);
    p.v.resize(n);
    const double* k = cfg.dist8;
    const double K00 = cfg.K.at<double>(0, 0), K02 = cfg.K.at<double>(0, 2);
    const double K11 = cfg.K.at<double>(1, 1), K12 = cfg.K.at<double>(1, 2);
    const double tp1 = 2.0 * k[2], tp2 = 2.0 * k[3];   // 2.0 * p1, 2.0 * p2
    for (size_t i = 0; i < n; i++) {
        const double X = Xr[3 * i] + t[0], Y = Xr[3 * i + 1] + t[1], Z = Xr[3 * i + 2] + t[2];
        const bool infront = Z > 1e-6;
        const double zc = infront ? Z : 1.0;
        double x = X / zc, y = Y / zc;
        if (cfg.dist_active) {
            const double r2 = x * x + y * y;
            const double r4 = r2 * r2, r6 = std::pow(r2, 3.0);
            const double radial = (((1.0 + k[0] * r2) + k[1] * r4) + k[4] * r6) /
                                  (((1.0 + k[5] * r2) + k[6] * r4) + k[7] * r6);
            const double ox = ((x * radial) + ((tp1 * x) * y)) + (k[3] * (r2 + ((2.0 * x) * x)));
            const double oy = ((y * radial) + (k[2] * (r2 + ((2.0 * y) * y)))) + ((tp2 * x) * y);
            x = ox;
            y = oy;
        }
        if (infront) {
            p.u[i] = K00 * x + K02;
            p.v[i] = K11 * y + K12;
        } else {
            p.u[i] = kNaN;
            p.v[i] = kNaN;
        }
    }
}

// _sample_dt(dt, uv): bilinear, OUT_PENALTY off-frame
void sample_dt(const cv::Mat& dt, const Proj& p, double out_penalty, std::vector<double>& vals, std::vector<char>& inb) {
    const int h = dt.rows, w = dt.cols;
    const size_t n = p.u.size();
    vals.assign(n, out_penalty);
    inb.assign(n, 0);
    for (size_t i = 0; i < n; i++) {
        const double u = p.u[i], v = p.v[i];
        if (!(std::isfinite(u) && std::isfinite(v) && u >= 0 && u <= w - 1 && v >= 0 && v <= h - 1)) continue;
        inb[i] = 1;
        const long x0 = static_cast<long>(std::floor(u)), y0 = static_cast<long>(std::floor(v));
        const long x1 = std::min(x0 + 1, static_cast<long>(w - 1)), y1 = std::min(y0 + 1, static_cast<long>(h - 1));
        const double fx = u - static_cast<double>(x0), fy = v - static_cast<double>(y0);
        const double v00 = dt.ptr<float>(static_cast<int>(y0))[x0], v01 = dt.ptr<float>(static_cast<int>(y0))[x1];
        const double v10 = dt.ptr<float>(static_cast<int>(y1))[x0], v11 = dt.ptr<float>(static_cast<int>(y1))[x1];
        const double top = v00 * (1 - fx) + v01 * fx;
        const double bot = v10 * (1 - fx) + v11 * fx;
        vals[i] = top * (1 - fy) + bot * fy;
    }
}

// _robust_cost(vals, delta): the Huber mean (numpy's pairwise mean)
double robust_cost(const std::vector<double>& vals, double delta, std::vector<double>& scratch) {
    const size_t n = vals.size();
    scratch.resize(n);
    for (size_t i = 0; i < n; i++) {
        const double a = std::fabs(vals[i]);
        scratch[i] = a <= delta ? (0.5 * a) * a : delta * (a - 0.5 * delta);
    }
    return npc::np_mean(scratch.data(), static_cast<std::ptrdiff_t>(n));
}

// cv2.GaussianBlur(dt, (k, k), sigma), computed only where the LM samples it. The chamfer
// reads the blurred DT at the projected model's samples only, so the blur is made over a
// rectangle that grows to cover them: GaussianBlur on a VIEW into the full DT (OpenCV then
// filters with the real neighbours, the border rule only at the image's own edges), the
// rectangle's x range on a 16 px grid or ending at the image's right edge, so each pixel goes
// through the same vector or scalar code path of OpenCV's separable filter as in the
// full-frame call. The first kVerify refinements of a process also blur the full frame and
// compare; on any difference the rectangle is never used again (the full frame is blurred).
std::atomic<int> g_roi_blur_state{0};   // >= 0: verifications passed so far; -1: disabled
const int kVerify = 8;
// FrameCache::accel: the blurs are asked for over the seed pose's samples and this many pixels around them (the LM's
// steps of up to max_step_m move the samples by a few pixels a stage at the ranges the chamfer runs; what falls
// outside is blurred on the CPU, as without a provider)
const int kAccelMargin = 32;

struct LazyBlur {
    const cv::Mat* dt = nullptr;   // the full DT
    cv::Mat* out = nullptr;        // full-size, valid inside *valid
    cv::Rect* valid = nullptr;
    int k = 0;
    double sigma = 0;
    bool verify = false;           // compare this refinement's rectangles with a full blur
    double* prof = nullptr;
    double* npx = nullptr;         // profiling: the pixels blurred
    // (2026-11-21) the frame's GPU maps provider, when this frame's blurs came from it (FrameCache::accel_maps): asked first
    // for a rectangle the LM's samples leave, the union of *valid and it (ChamferAccel::reblur: the blurs again over it,
    // grown, into the same buffers -- the bytes maps() and the between-refinements reblur already stand for). An LM that
    // travels (0200 f1925: 179 evaluations, 2.8 Mpx of CPU blur, 11.7 ms laptop) then pays a GPU call or two instead.
    // false: the CPU blurs it, as before. Not while verifying (the check is of the CPU rectangle).
    std::function<bool(const cv::Rect&)> grow;
    void full() {
        if (*valid == cv::Rect(0, 0, dt->cols, dt->rows)) return;
        ProfTimer tb(prof);
        if (npx) *npx += static_cast<double>(dt->total());
        cv::GaussianBlur(*dt, *out, cv::Size(k, k), sigma);
        *valid = cv::Rect(0, 0, dt->cols, dt->rows);
    }
    void ensure(int x0, int y0, int x1, int y1) {   // inclusive pixel bounds
        if (g_roi_blur_state.load() < 0) {
            full();
            return;
        }
        const cv::Rect need(x0, y0, x1 - x0 + 1, y1 - y0 + 1);
        if ((*valid & need) == need) return;
        cv::Rect r = valid->area() ? (*valid | need) : need;
        if (grow && !verify && grow(r) && (*valid & need) == need) return;
        const int W = dt->cols, H = dt->rows, m = 16;
        int rx0 = std::max(0, r.x - m), ry0 = std::max(0, r.y - m);
        int rx1 = std::min(W, r.x + r.width + m), ry1 = std::min(H, r.y + r.height + m);
        rx0 = (rx0 / 16) * 16;
        rx1 = std::min(W, ((rx1 + 15) / 16) * 16);
        if (W - rx1 < 16) rx1 = W;
        const cv::Rect roi(rx0, ry0, rx1 - rx0, ry1 - ry0);
        ProfTimer tb(prof);
        if (npx) *npx += static_cast<double>(roi.area());
        cv::Mat src = (*dt)(roi), dst = (*out)(roi);
        cv::GaussianBlur(src, dst, cv::Size(k, k), sigma);
        if (dst.data != out->data + roi.y * out->step[0] + roi.x * sizeof(float))
            throw std::runtime_error("LazyBlur: GaussianBlur reallocated its ROI output");
        *valid = roi;
        if (verify) {
            cv::Mat ref;
            cv::GaussianBlur(*dt, ref, cv::Size(k, k), sigma);
            const cv::Mat a = ref(roi);
            bool same = true;
            for (int y = 0; y < a.rows && same; y++)
                same = std::memcmp(a.ptr<float>(y), dst.ptr<float>(y), a.cols * sizeof(float)) == 0;
            if (!same) {
                g_roi_blur_state.store(-1);
                ref.copyTo(*out);
                *valid = cv::Rect(0, 0, W, H);
            }
        }
    }
};

// _lm_stage(dt, R_gc, t_init, model_pts, K, max_iter=30, huber_delta, step_px_tol, axes=(0, 1))
int lm_stage(const Config& cfg, const cv::Mat& dt, const std::vector<double>& Xr, double t[3], int max_iter,
             double huber, double step_tol, LazyBlur* lz, double* n_eval) {
    const int na = 2;
    const int axes[2] = {0, 1};
    const size_t n = Xr.size() / 3;
    Proj pr;
    std::vector<double> vals0, vp, scratch, J(n * na), r0(n);
    std::vector<char> inb0, inbp;
    const double wl = dt.cols - 1, hl = dt.rows - 1;
    auto residuals = [&](const double tv[3], std::vector<double>& vals, std::vector<char>& inb) {
        if (n_eval) *n_eval += 1.0;
        project_rotated(cfg, Xr, tv, pr);
        if (lz) {
            // the pixels sample_dt will read: floor(u), floor(u)+1 (clipped) of in-frame samples
            int x0 = INT_MAX, y0 = INT_MAX, x1 = -1, y1 = -1;
            for (size_t i = 0; i < pr.u.size(); i++) {
                const double u = pr.u[i], v = pr.v[i];
                if (!(std::isfinite(u) && std::isfinite(v) && u >= 0 && u <= wl && v >= 0 && v <= hl)) continue;
                const int fx = static_cast<int>(std::floor(u)), fy = static_cast<int>(std::floor(v));
                x0 = std::min(x0, fx);
                y0 = std::min(y0, fy);
                x1 = std::max(x1, std::min(fx + 1, dt.cols - 1));
                y1 = std::max(y1, std::min(fy + 1, dt.rows - 1));
            }
            if (x1 >= 0) lz->ensure(x0, y0, x1, y1);
        }
        sample_dt(dt, pr, cfg.out_penalty, vals, inb);
    };
    double lam = 1e-2;
    residuals(t, vals0, inb0);
    double cost = robust_cost(vals0, huber, scratch);
    const double eps = 1e-2;
    double step = 0.0;
    int it = 0;
    std::vector<double> ws(n);
    for (it = 0; it < max_iter; it++) {
        for (size_t i = 0; i < n; i++) {
            const double w0 = std::min(1.0, huber / std::max(std::fabs(vals0[i]), 1e-6));
            ws[i] = std::sqrt(w0);
            r0[i] = ws[i] * vals0[i];
        }
        for (int k = 0; k < na; k++) {
            double tp[3] = {t[0], t[1], t[2]};
            tp[axes[k]] += eps;
            residuals(tp, vp, inbp);
            for (size_t i = 0; i < n; i++) J[i * na + k] = ws[i] * (vp[i] - vals0[i]) / eps;
        }
        long msum = 0;
        for (size_t i = 0; i < n; i++) msum += inb0[i] ? 1 : 0;
        if (msum < 6) break;
        // H = Jm.T @ Jm, g = Jm.T @ rm: sequential sums over the in-frame rows (BLAS)
        double H00 = 0.0, H01 = 0.0, H11 = 0.0, g0 = 0.0, g1 = 0.0;
        for (size_t i = 0; i < n; i++) {
            if (!inb0[i]) continue;
            const double a = J[i * na], b = J[i * na + 1];
            H00 += a * a;
            H01 += a * b;
            H11 += b * b;
            g0 += a * r0[i];
            g1 += b * r0[i];
        }
        bool improved = false;
        for (int ls = 0; ls < 8; ls++) {
            // np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-9), -g)
            const double A[4] = {H00 + lam * (H00 + 1e-9), H01 + lam * 0.0, H01 + lam * 0.0, H11 + lam * (H11 + 1e-9)};
            const double b[2] = {-g0, -g1};
            double s[2];
            if (!npc::solve2(A, b, s)) {
                s[0] = 0.0;
                s[1] = 0.0;
            }
            double d[3] = {s[0], s[1], 0.0};
            const double sn = npc::norm3(d);
            if (sn > cfg.max_step_m) {
                const double f = cfg.max_step_m / sn;
                for (int q = 0; q < 3; q++) d[q] = d[q] * f;
            }
            const double tn[3] = {t[0] + d[0], t[1] + d[1], t[2] + d[2]};
            std::vector<double> vn;
            std::vector<char> inbn;
            residuals(tn, vn, inbn);
            const double c_new = robust_cost(vn, huber, scratch);
            if (c_new < cost) {
                for (int q = 0; q < 3; q++) t[q] = tn[q];
                cost = c_new;
                vals0.swap(vn);
                inb0.swap(inbn);
                lam = std::max(lam * 0.5, 1e-6);
                improved = true;
                step = npc::norm3(d);
                break;
            }
            lam = std::min(lam * 3.0, 1e6);
        }
        if (!improved) break;
        if (step < step_tol) break;
    }
    return it + 1;
}

// gate_prior.mask_edge_distance_transform(mask), exactly, faster:
//   py: m = (mask > 0) * 255; edges = MORPH_GRADIENT(m, 3x3); inv = edges > 0 ? 0 : 255
//       dt = cv2.distanceTransform(inv, DIST_L2, 3)
// OpenCV's 3x3 L2 distance transform is integer chamfer arithmetic (distanceTransform_3x3:
// weights round(0.955 * 2^16) and round(1.3693 * 2^16), a forward and a backward raster pass,
// float = count * 2^-16 at the end), so any exact evaluation of the same passes is bit-identical.
// Each pass here takes the min over the previous row's three neighbours for the whole row at
// once (vectorisable) and then runs the in-row neighbour as a short serial scan: 5 ms -> ~1 ms
// at 960x540. The morphological gradient of a 0/255 mask is fused in (an edge pixel is one
// whose in-image 3x3 window is mixed). Checked once per process against OpenCV's own chain on
// a synthetic mask; on any difference OpenCV's is used.
void edge_dt_opencv(const cv::Mat& mask, cv::Mat& dt);

void edge_dt_fast(const cv::Mat& mask, cv::Mat& dt) {
    const int H = mask.rows, W = mask.cols;
    if (H + W > 6000) {   // the int32 bound above
        edge_dt_opencv(mask, dt);
        return;
    }
    const int32_t HV = cvRound(0.955f * (1 << 16));
    const int32_t DG = cvRound(1.3693f * (1 << 16));
    // OpenCV starts the border at INT_MAX (unsigned sums); anything that only the border reaches
    // ends above DIST_MAX and is clamped to it, and every real distance is far below, so a
    // border of 2^30 gives the same output and keeps every sum (and x*HV offset) inside int32
    // for images up to ~4000 px on a side.
    const int32_t INIT = 1 << 30, DMAX = INT_MAX >> 2;
    const float scale = 1.f / (1 << 16);
    const int S = W + 2;
    thread_local std::vector<int32_t> buf;
    thread_local std::vector<uint8_t> bin, hany, hall, feat;
    thread_local std::vector<int32_t> c;
    buf.resize(static_cast<size_t>(H + 2) * S);
    bin.resize(static_cast<size_t>(H) * W);
    hany.resize(static_cast<size_t>(H) * W);
    hall.resize(static_cast<size_t>(H) * W);
    feat.resize(static_cast<size_t>(H) * W);
    c.resize(W);
    // plain pointers: thread_local vectors indexed inside the loops defeat vectorisation
    int32_t* const B = buf.data();
    uint8_t* const BIN = bin.data();
    uint8_t* const HA = hany.data();
    uint8_t* const HL = hall.data();
    uint8_t* const F = feat.data();
    int32_t* const C = c.data();
    for (int x = 0; x < S; x++) {
        B[x] = INIT;
        B[static_cast<size_t>(H + 1) * S + x] = INIT;
    }
    // edge pixels (MORPH_GRADIENT > 0): the in-image 3x3 window of (mask > 0) is not uniform
    for (int y = 0; y < H; y++) {
        const uint8_t* m = mask.ptr<uint8_t>(y);
        uint8_t* b = &BIN[static_cast<size_t>(y) * W];
        for (int x = 0; x < W; x++) b[x] = m[x] != 0;
        uint8_t* a = &HA[static_cast<size_t>(y) * W];
        uint8_t* l = &HL[static_cast<size_t>(y) * W];
        a[0] = b[0] | (W > 1 ? b[1] : 0);
        l[0] = b[0] & (W > 1 ? b[1] : 1);
        for (int x = 1; x < W - 1; x++) {
            a[x] = b[x - 1] | b[x] | b[x + 1];
            l[x] = b[x - 1] & b[x] & b[x + 1];
        }
        if (W > 1) {
            a[W - 1] = b[W - 2] | b[W - 1];
            l[W - 1] = b[W - 2] & b[W - 1];
        }
    }
    for (int y = 0; y < H; y++) {
        const size_t r0 = static_cast<size_t>(std::max(y - 1, 0)) * W, r1 = static_cast<size_t>(y) * W,
                     r2 = static_cast<size_t>(std::min(y + 1, H - 1)) * W;
        uint8_t* f = &F[r1];
        for (int x = 0; x < W; x++)
            f[x] = static_cast<uint8_t>((HA[r0 + x] | HA[r1 + x] | HA[r2 + x]) &
                                        ((HL[r0 + x] & HL[r1 + x] & HL[r2 + x]) ^ 1));
    }
    // forward pass: the row above (vectorisable), then the left neighbour (serial)
    for (int y = 0; y < H; y++) {
        const int32_t* up = &B[static_cast<size_t>(y) * S + 1];
        int32_t* cur = &B[static_cast<size_t>(y + 1) * S + 1];
        cur[-1] = INIT;
        cur[W] = INIT;
        const uint8_t* f = &F[static_cast<size_t>(y) * W];
        // t[x] = min(c[x], t[x-1] + HV) is t[x] = x*HV + min_{k<=x}(c[k] - k*HV): a running
        // minimum (exact in integers; an edge pixel's c is 0, and 0 wins over t[x-1] + HV)
        for (int x = 0; x < W; x++) {
            const int32_t t0 = std::min(std::min(up[x - 1] + DG, up[x] + HV), up[x + 1] + DG);
            C[x] = (f[x] ? 0 : t0) - x * HV;
        }
        int32_t run = INIT + HV;          // t[-1] = INIT, as u[-1] = INIT - (-1)*HV
        for (int x = 0; x < W; x++) {
            run = std::min(run, C[x]);
            C[x] = run;
        }
        for (int x = 0; x < W; x++) cur[x] = C[x] + x * HV;
    }
    // backward pass: the row below (vectorisable), then the right neighbour (serial)
    dt.create(H, W, CV_32F);
    for (int y = H - 1; y >= 0; y--) {
        int32_t* cur = &B[static_cast<size_t>(y + 1) * S + 1];
        const int32_t* dn = &B[static_cast<size_t>(y + 2) * S + 1];
        // t[x] = min(c[x], t[x+1] + HV) is t[x] = min_{k>=x}(c[k] + k*HV) - x*HV
        for (int x = 0; x < W; x++)
            C[x] = std::min(std::min(cur[x], dn[x + 1] + DG), std::min(dn[x] + HV, dn[x - 1] + DG)) + x * HV;
        int32_t run = INIT + W * HV;      // t[W] = INIT
        for (int x = W - 1; x >= 0; x--) {
            run = std::min(run, C[x]);
            C[x] = run;
        }
        for (int x = 0; x < W; x++) cur[x] = C[x] - x * HV;
        float* d = dt.ptr<float>(y);
        for (int x = 0; x < W; x++) d[x] = static_cast<float>(std::min(cur[x], DMAX)) * scale;
    }
}

void edge_dt_opencv(const cv::Mat& mask, cv::Mat& dt) {
    cv::Mat m, edges, inv;
    cv::compare(mask, 0, m, cv::CMP_GT);
    cv::morphologyEx(m, edges, cv::MORPH_GRADIENT, cv::Mat::ones(3, 3, CV_8U));
    cv::compare(edges, 0, inv, cv::CMP_EQ);
    cv::distanceTransform(inv, dt, cv::DIST_L2, 3);
}

bool edge_dt_fast_ok() {
    static const bool ok = []() {
        // blobs, rings, lines and specks on 3 sizes (odd widths, big empty areas, borders)
        const cv::Size sizes[3] = {cv::Size(211, 97), cv::Size(640, 360), cv::Size(37, 300)};
        cv::RNG rng(12345);
        for (const cv::Size& sz : sizes) {
            cv::Mat m = cv::Mat::zeros(sz, CV_8U);
            for (int k = 0; k < 12; k++) {
                const cv::Point p(rng.uniform(-10, sz.width + 10), rng.uniform(-10, sz.height + 10));
                const int r = rng.uniform(1, 40);
                if (k % 3 == 0) cv::circle(m, p, r, cv::Scalar(255), -1);
                else if (k % 3 == 1) cv::rectangle(m, cv::Rect(p.x, p.y, r, r / 2 + 1), cv::Scalar(200), 3);
                else cv::line(m, p, cv::Point(rng.uniform(0, sz.width), rng.uniform(0, sz.height)), cv::Scalar(1), 1);
            }
            m.at<uint8_t>(0, 0) = 255;
            cv::Mat a, b;
            edge_dt_fast(m, a);
            edge_dt_opencv(m, b);
            if (cv::norm(a, b, cv::NORM_INF) != 0.0) return false;
            if (!(a.size() == b.size() && std::memcmp(a.data, b.data, a.total() * sizeof(float)) == 0)) return false;
        }
        return true;
    }();
    return ok;
}

double median_of(std::vector<double> v) {
    const size_t n = v.size();
    std::sort(v.begin(), v.end());
    if (n % 2) return v[n / 2];
    return (v[n / 2 - 1] + v[n / 2]) / 2.0;
}
}  // namespace

bool edge_dt_fast_active() { return edge_dt_fast_ok(); }
int roi_blur_state() { return g_roi_blur_state.load(); }

void edge_dt(const cv::Mat& mask, cv::Mat& dt, bool fast) {
    if (fast) edge_dt_fast(mask, dt);
    else edge_dt_opencv(mask, dt);
}

bool Core::refine_detection_pose(const cv::Mat& img, const double corners[8], double half, const cv::Mat& mask,
                                 FrameCache& fc, ChamferRes& res) const {
    // pose_from_corners: IPPE_SQUARE, the lower-error solution
    std::vector<cv::Point3d> obj = {{-half, half, 0.0}, {half, half, 0.0}, {half, -half, 0.0}, {-half, -half, 0.0}};
    std::vector<cv::Point2d> ip(4);
    for (int i = 0; i < 4; i++) ip[i] = cv::Point2d(corners[2 * i], corners[2 * i + 1]);
    pcount(C_CHAMFER);
    std::vector<cv::Mat> rvecs, tvecs;
    cv::Mat errs;
    try {
        ProfTimer tprof(pf(P_CH_IPPE));
        int ok = cv::solvePnPGeneric(obj, ip, cfg.K, cfg.dist, rvecs, tvecs, false, cv::SOLVEPNP_IPPE_SQUARE,
                                     cv::noArray(), cv::noArray(), errs);
        if (!ok || rvecs.empty()) return false;
    } catch (const cv::Exception&) {
        return false;
    }
    int si = 0;
    for (int k = 0; k < static_cast<int>(rvecs.size()); k++) {
        const double ek = errs.at<double>(k);
        if (std::isnan(ek)) { si = k; break; }
        if (ek < errs.at<double>(si)) si = k;
    }
    cv::Mat R, rv, tv;
    rvecs[si].convertTo(rv, CV_64F);
    tvecs[si].convertTo(tv, CV_64F);
    cv::Rodrigues(rv, R);
    double Rg[9];
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 3; c++) Rg[3 * r + c] = R.at<double>(r, c);
    double t[3] = {tv.ptr<double>()[0], tv.ptr<double>()[1], tv.ptr<double>()[2]};

    // the model points rotated (model_pts @ R.T), before the maps: the provider is told where the first projection lands
    const size_t n = cfg.model_pts.size() / 3;
    std::vector<double> Xr(3 * n);
    for (size_t i = 0; i < n; i++) {
        const double* m = &cfg.model_pts[3 * i];
        for (int j = 0; j < 3; j++) {
            double s = 0.0;   // (model_pts @ R.T)[i, j], sequential over k
            s += m[0] * Rg[3 * j];
            s += m[1] * Rg[3 * j + 1];
            s += m[2] * Rg[3 * j + 2];
            Xr[3 * i + j] = s;
        }
    }
    // the seed pose's in-frame samples (LazyBlur's pixels: floor, floor + 1), widened by kAccelMargin for the LM's travel
    const auto seed_roi = [&]() {
        Proj p0;
        project_rotated(cfg, Xr, t, p0);
        int x0 = INT_MAX, y0 = INT_MAX, x1 = -1, y1 = -1;
        for (size_t i = 0; i < p0.u.size(); i++) {
            const double u = p0.u[i], v = p0.v[i];
            if (!(std::isfinite(u) && std::isfinite(v) && u >= 0 && u <= mask.cols - 1 && v >= 0 && v <= mask.rows - 1))
                continue;
            const int fx = static_cast<int>(std::floor(u)), fy = static_cast<int>(std::floor(v));
            x0 = std::min(x0, fx);
            y0 = std::min(y0, fy);
            x1 = std::max(x1, std::min(fx + 1, mask.cols - 1));
            y1 = std::max(y1, std::min(fy + 1, mask.rows - 1));
        }
        const int mg = kAccelMargin;
        return x1 >= 0 ? cv::Rect(x0 - mg, y0 - mg, x1 - x0 + 1 + 2 * mg, y1 - y0 + 1 + 2 * mg) & cv::Rect(0, 0, mask.cols, mask.rows)
                       : cv::Rect();
    };
    // mask_edge_distance_transform(mask), and the blurred copies, once per frame
    if (fc.mask_ptr != mask.data || fc.dt.empty()) {
        ProfTimer tr(pf(P_CHAMFER_DT));
        cv::Mat adt;
        std::vector<cv::Mat> ablur;
        cv::Rect avalid;
        bool provided = false;
        if (fc.accel) {
            const cv::Rect roi = seed_roi();
            provided = fc.accel->maps(mask, roi, adt, ablur, avalid) && ablur.size() == cfg.blur_schedule.size() &&
                       adt.size() == mask.size() && adt.type() == CV_32F;
        }
        if (provided) {
            // the provider's maps: the transform whole, the blurs inside avalid (LazyBlur blurs the rest when sampled)
            fc.dt = adt;
            fc.dt_blur = ablur;
            fc.blur_valid.assign(cfg.blur_schedule.size(), cv::Rect());
            for (size_t b = 0; b < cfg.blur_schedule.size(); b++) {
                if (cfg.blur_schedule[b] <= 0) continue;
                if (fc.dt_blur[b].size() != mask.size() || fc.dt_blur[b].type() != CV_32F) fc.dt_blur[b] = cv::Mat();
                else fc.blur_valid[b] = avalid & cv::Rect(0, 0, mask.cols, mask.rows);
            }
            fc.accel_maps = true;
        } else {
            fc.accel_maps = false;
            fc.dt.release();          // never write into a provider's buffer
            if (edge_dt_fast_ok()) edge_dt_fast(mask, fc.dt);
            else edge_dt_opencv(mask, fc.dt);
            fc.dt_blur.assign(cfg.blur_schedule.size(), cv::Mat());
            fc.blur_valid.assign(cfg.blur_schedule.size(), cv::Rect());
        }
        fc.mask_ptr = mask.data;
    } else if (fc.accel && fc.accel_maps) {
        // a later refinement of the frame (2026-11-18): where its samples leave the blurs' rectangle, the provider blurs the
        // union again (one more GPU launch and wait) rather than LazyBlur on the CPU (~1.5 ms laptop on frodo 0200's slowest tenth)
        const cv::Rect roi = seed_roi();
        cv::Rect have;
        bool need = false;
        for (size_t b = 0; b < cfg.blur_schedule.size(); b++)
            if (cfg.blur_schedule[b] > 0) {
                need = need || (fc.blur_valid[b] & roi) != roi;
                have = have.area() ? (have | fc.blur_valid[b]) : fc.blur_valid[b];
            }
        if (need && !roi.empty()) {
            ProfTimer tr(pf(P_CHAMFER_DT));
            std::vector<cv::Mat> ablur;
            cv::Rect avalid;
            const cv::Rect u = have.area() ? (have | roi) : roi;
            if (fc.accel->reblur(mask, u, ablur, avalid) && ablur.size() == cfg.blur_schedule.size()) {
                for (size_t b = 0; b < cfg.blur_schedule.size(); b++) {
                    if (cfg.blur_schedule[b] <= 0) continue;
                    if (ablur[b].data != fc.dt_blur[b].data || ablur[b].size() != mask.size()) {   // not the same planes: as before
                        fc.accel_maps = false;
                        break;
                    }
                    fc.blur_valid[b] = avalid & cv::Rect(0, 0, mask.cols, mask.rows);
                }
            } else {
                fc.accel_maps = false;   // LazyBlur as before, this frame
            }
        }
    }
    // chamfer_refine_translation(dt, R_gc, t0): coarse to fine, transverse only
    int vstate = g_roi_blur_state.load();
    const bool verify = vstate >= 0 && vstate < kVerify;
    for (size_t b = 0; b < cfg.blur_schedule.size(); b++) {
        const double sigma = cfg.blur_schedule[b];
        if (sigma > 0) {
            ProfTimer tr(pf(P_CHAMFER_LM));
            if (fc.dt_blur[b].empty()) fc.dt_blur[b].create(fc.dt.size(), CV_32F);
            LazyBlur lz;
            lz.dt = &fc.dt;
            lz.out = &fc.dt_blur[b];
            lz.valid = &fc.blur_valid[b];
            lz.k = static_cast<int>(2 * std::nearbyint(3 * sigma) + 1);
            lz.sigma = sigma;
            lz.verify = verify;
            lz.prof = pf(P_CHAMFER_BLUR);
            lz.npx = pf(C_BLUR_PX);
            if (fc.accel && fc.accel_maps)
                lz.grow = [&](const cv::Rect& u) -> bool {
                    if (!fc.accel_maps) return false;
                    ProfTimer tg(pf(P_CHAMFER_DT));
                    std::vector<cv::Mat> ablur;
                    cv::Rect avalid;
                    if (!fc.accel->reblur(mask, u, ablur, avalid) || ablur.size() != cfg.blur_schedule.size()) {
                        fc.accel_maps = false;   // the CPU from here, this frame
                        return false;
                    }
                    for (size_t b2 = 0; b2 < cfg.blur_schedule.size(); b2++)
                        if (cfg.blur_schedule[b2] > 0 && (ablur[b2].data != fc.dt_blur[b2].data || ablur[b2].size() != mask.size())) {
                            fc.accel_maps = false;   // not the same planes: as the between-refinements reblur
                            return false;
                        }
                    for (size_t b2 = 0; b2 < cfg.blur_schedule.size(); b2++)
                        if (cfg.blur_schedule[b2] > 0) fc.blur_valid[b2] = avalid & cv::Rect(0, 0, mask.cols, mask.rows);
                    return true;
                };
            const int it = lm_stage(cfg, fc.dt_blur[b], Xr, t, 30, cfg.huber_delta, 1e-3, &lz, pf(C_LM_EVAL));
            pcount(C_LM_ITER, it);
        } else {
            ProfTimer tr(pf(P_CHAMFER_LM));
            const int it = lm_stage(cfg, fc.dt, Xr, t, 30, cfg.huber_delta, 1e-3, nullptr, pf(C_LM_EVAL));
            pcount(C_LM_ITER, it);
        }
    }
    if (verify) {
        int expect = vstate;
        g_roi_blur_state.compare_exchange_strong(expect, vstate + 1);
    }
    ProfTimer tfinal(pf(P_CH_FINAL));
    Proj pr;
    std::vector<double> vals, scratch, inframe;
    std::vector<char> inb;
    project_rotated(cfg, Xr, t, pr);   // _project(R, t, model_pts): model_pts @ R.T is Xr
    sample_dt(fc.dt, pr, cfg.out_penalty, vals, inb);
    long nin = 0, ninl = 0;
    for (size_t i = 0; i < n; i++)
        if (inb[i]) {
            inframe.push_back(vals[i]);
            nin++;
            ninl += vals[i] <= cfg.huber_delta ? 1 : 0;
        }
    res.median_dt = nin ? median_of(inframe) : kInf;
    res.inlier_frac = nin ? static_cast<double>(ninl) / static_cast<double>(nin) : 0.0;
    res.cost = robust_cost(vals, cfg.huber_delta, scratch);
    res.n_inframe = static_cast<int>(nin);
    for (int k = 0; k < 3; k++) res.t[k] = t[k];
    // opencv_pose_to_body
    const double pos_cam[3] = {t[2], t[0], t[1]};
    const double normal_cam[3] = {Rg[8], Rg[2], Rg[5]};
    camera_pos_to_body(pos_cam, res.pos_body);
    camera_to_body(normal_cam, res.normal_body);
    res.range_m = npc::norm3(res.pos_body);
    res.az = std::atan2(res.pos_body[1], res.pos_body[0]);
    res.el = std::atan2(res.pos_body[2], res.pos_body[0]);
    res.accept = res.n_inframe >= cfg.accept_min_inframe && res.median_dt <= cfg.accept_median_dt &&
                 res.inlier_frac >= cfg.accept_min_inlier;
    res.has_center = t[2] > 1e-6;
    if (res.has_center) {
        const double K00 = cfg.K.at<double>(0, 0), K02 = cfg.K.at<double>(0, 2);
        const double K11 = cfg.K.at<double>(1, 1), K12 = cfg.K.at<double>(1, 2);
        res.center[0] = K00 * t[0] / t[2] + K02;
        res.center[1] = K11 * t[1] / t[2] + K12;
    }
    (void)img;
    return true;
}

}  // namespace gn
