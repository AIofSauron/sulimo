// frame_v2.cpp -- see frame_v2.hpp. Each function names the Python it ports (gate_detector.py,
// gate_native.py) and keeps its order of operations; numpy's as npcompat.hpp measured it.
#include "frame_v2.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numeric>
#include <opencv2/imgproc.hpp>

#include "../detector/npcompat.hpp"
#include "cuda/lane_cuda.hpp"

extern "C" void dgelsd_(const int* m, const int* n, const int* nrhs, double* a, const int* lda, double* b,
                        const int* ldb, double* s, const double* rcond, int* rank, double* work, const int* lwork,
                        int* iwork, int* info);

namespace gv2 {

namespace {

// Python's x ** y on floats is libm's pow; GCC would fold pow(x, 2.0) into x * x
double (*volatile p_pow)(double, double) = &::pow;

double pmin(double a, double b) { return b < a ? b : a; }
double wall_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
double pmax(double a, double b) { return b > a ? b : a; }

// CPython 3.10 mathmodule.c vector_norm, as math.hypot calls it for two arguments
double py_hypot(double x0, double x1) {
    double vec[2] = {std::fabs(x0), std::fabs(x1)};
    double mx = 0.0;
    bool found_nan = false;
    for (double x : vec) {
        found_nan |= std::isnan(x);
        if (x > mx) mx = x;
    }
    const double T27 = 134217729.0;
    double x, scale, oldcsum, csum = 1.0, frac1 = 0.0, frac2 = 0.0, frac3 = 0.0;
    double t, hi, lo, h;
    int max_e;
    if (std::isinf(mx)) return mx;
    if (found_nan) return std::numeric_limits<double>::quiet_NaN();
    if (mx == 0.0) return mx;
    std::frexp(mx, &max_e);
    if (max_e >= -1023) {
        scale = std::ldexp(1.0, -max_e);
        for (int i = 0; i < 2; ++i) {
            x = vec[i];
            x *= scale;
            t = x * T27;
            hi = t - (t - x);
            lo = x - hi;
            x = hi * hi;
            oldcsum = csum;
            csum += x;
            frac1 += (oldcsum - csum) + x;
            x = 2.0 * hi * lo;
            oldcsum = csum;
            csum += x;
            frac2 += (oldcsum - csum) + x;
            frac3 += lo * lo;
        }
        h = std::sqrt(csum - 1.0 + (frac1 + frac2 + frac3));
        x = h;
        t = x * T27;
        hi = t - (t - x);
        lo = x - hi;
        x = -hi * hi;
        oldcsum = csum;
        csum += x;
        frac1 += (oldcsum - csum) + x;
        x = -2.0 * hi * lo;
        oldcsum = csum;
        csum += x;
        frac2 += (oldcsum - csum) + x;
        x = -lo * lo;
        oldcsum = csum;
        csum += x;
        frac3 += (oldcsum - csum) + x;
        x = csum - 1.0 + (frac1 + frac2 + frac3);
        return (h + x / (2.0 * h)) / scale;
    }
    for (int i = 0; i < 2; ++i) {
        x = vec[i];
        x /= mx;
        x = x * x;
        oldcsum = csum;
        csum += x;
        frac1 += (oldcsum - csum) + x;
    }
    return mx * std::sqrt(csum - 1.0 + frac1);
}

// np.cross of two 3-vectors (numpy/core/numeric.py: the product, then the other subtracted)
void cross3(const double a[3], const double b[3], double o[3]) {
    o[0] = a[1] * b[2] - a[2] * b[1];
    o[1] = a[2] * b[0] - a[0] * b[2];
    o[2] = a[0] * b[1] - a[1] * b[0];
}

// the demotion the merge rules and the far bound share
void demote(ClassicalObs& c, const std::string& why) {
    c.range_trusted = false;
    c.reliable = false;
    c.normal_dropped = true;
    c.localize_reason = why;
}

void demote(V2Obs& o, const std::string& why) {
    o.range_trusted = false;
    o.has_normal = false;
    o.localize_reason = why;
}

// gate_detector.plane_from_line: the unit normal of the plane through the optical centre and an image line,
// on the side of +fwd (camera frame fwd, right, down)
void plane_of(const gn::LineFit& f, const gn::Config& c, double m[3]) {
    const double pa[2] = {f.p0[0], f.p0[1]};
    const double pb[2] = {f.p0[0] + 100.0 * f.v[0], f.p0[1] + 100.0 * f.v[1]};
    const double ra[3] = {1.0, (pa[0] - c.CX) / c.FX, (pa[1] - c.CY) / c.FY};
    const double rb[3] = {1.0, (pb[0] - c.CX) / c.FX, (pb[1] - c.CY) / c.FY};
    cross3(ra, rb, m);
    const double nm = pmax(npc::norm3(m), 1e-12);
    for (int k = 0; k < 3; k++) m[k] = m[k] / nm;
    const double e1[3] = {1.0, 0.0, 0.0};
    if (npc::dot3(m, e1) < 0.0)
        for (int k = 0; k < 3; k++) m[k] = -m[k];
}

// gate_detector.partial_solve with the vertical already chosen (partial_vertical's source: the members'
// vanishing direction or the attitude's down): dv_in is normalised and made downward here, then the edge
// direction, the gate normal and the opening centre by np_lstsq. ok false where the Python returns None.
struct PartialSolution {
    bool ok = false;
    double C[3] = {0, 0, 0}, n_cam[3] = {0, 0, 0};
};

PartialSolution partial_solution(const double mL[3], const double mR[3], const double* mT, const double* mB,
                                 const double dv_in[3], double half) {
    PartialSolution out;
    double dv[3] = {dv_in[0], dv_in[1], dv_in[2]};
    if (npc::norm3(dv) < 1e-6) return out;
    {
        const double nd = npc::norm3(dv);
        for (int k = 0; k < 3; k++) dv[k] = dv[k] / nd;
        if (dv[2] < 0.0)
            for (int k = 0; k < 3; k++) dv[k] = -dv[k];
    }
    const double* mTB = mT ? mT : mB;                  // planes.get("T", planes.get("B"))
    double e[3];
    cross3(mTB, dv, e);
    if (npc::norm3(e) < 1e-6) return out;
    {
        const double ne = npc::norm3(e);
        for (int k = 0; k < 3; k++) e[k] = e[k] / ne;
        if (e[1] < 0.0)
            for (int k = 0; k < 3; k++) e[k] = -e[k];
    }
    cross3(dv, e, out.n_cam);
    {
        const double nn = pmax(npc::norm3(out.n_cam), 1e-12);
        for (int k = 0; k < 3; k++) out.n_cam[k] = out.n_cam[k] / nn;
        if (out.n_cam[0] > 0.0)
            for (int k = 0; k < 3; k++) out.n_cam[k] = -out.n_cam[k];
    }
    std::vector<double> A, bv;
    auto row = [&](const double m[3], double rhs) {
        A.insert(A.end(), m, m + 3);
        bv.push_back(rhs);
    };
    row(mL, half * npc::dot3(mL, e));
    row(mR, -half * npc::dot3(mR, e));
    if (mT) row(mT, half * npc::dot3(mT, dv));
    if (mB) row(mB, -half * npc::dot3(mB, dv));
    int rank = 0;
    np_lstsq(A.data(), static_cast<int>(bv.size()), 3, bv.data(), out.C, rank);
    if (rank < 3 || out.C[0] <= 0.0) return out;
    out.ok = true;
    return out;
}

bool is_nan(double x) { return x != x; }

}  // namespace

// DET_V3_FAR_RED_HOLE_MAX: the mean red dominance R - max(G, B) over the opening of a classical corner quad (TL, TR,
// BR, BL as observe() returns it, x, y interleaved): the gate's inner square, the quad's own homography from the unit
// square evaluated at +-k (k = inner / outer). NaN for a degenerate quad or an opening of fewer than min_px pixels.
double quad_opening_red(const cv::Mat& img, const double q[8], double k, int min_px) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    if (img.empty() || img.type() != CV_8UC3) return nan;
    const cv::Point2f sq[4] = {{-1.f, -1.f}, {1.f, -1.f}, {1.f, 1.f}, {-1.f, 1.f}};
    cv::Point2f qd[4];
    for (int i = 0; i < 4; i++) {
        if (!std::isfinite(q[2 * i]) || !std::isfinite(q[2 * i + 1])) return nan;
        qd[i] = cv::Point2f(static_cast<float>(q[2 * i]), static_cast<float>(q[2 * i + 1]));
    }
    cv::Mat H;
    try {
        H = cv::getPerspectiveTransform(sq, qd);
    } catch (const cv::Exception&) {
        return nan;
    }
    if (H.empty() || !cv::checkRange(H) || std::fabs(cv::determinant(H)) < 1e-12) return nan;
    std::vector<cv::Point2f> in(4), op(4);
    for (int i = 0; i < 4; i++) in[static_cast<size_t>(i)] = sq[i] * static_cast<float>(k);
    cv::perspectiveTransform(in, op, H);
    double x0 = op[0].x, x1 = op[0].x, y0 = op[0].y, y1 = op[0].y;
    for (const cv::Point2f& p : op) {
        if (!std::isfinite(p.x) || !std::isfinite(p.y)) return nan;
        x0 = pmin(x0, p.x);
        x1 = pmax(x1, p.x);
        y0 = pmin(y0, p.y);
        y1 = pmax(y1, p.y);
    }
    const int rx0 = std::max(0, static_cast<int>(std::floor(x0))), ry0 = std::max(0, static_cast<int>(std::floor(y0)));
    const int rx1 = std::min(img.cols - 1, static_cast<int>(std::ceil(x1))), ry1 = std::min(img.rows - 1, static_cast<int>(std::ceil(y1)));
    if (rx1 < rx0 || ry1 < ry0) return nan;
    cv::Mat m = cv::Mat::zeros(ry1 - ry0 + 1, rx1 - rx0 + 1, CV_8U);
    cv::Point pl[4];
    for (int i = 0; i < 4; i++)
        pl[i] = cv::Point(static_cast<int>(std::lround(op[static_cast<size_t>(i)].x)) - rx0,
                          static_cast<int>(std::lround(op[static_cast<size_t>(i)].y)) - ry0);
    cv::fillConvexPoly(m, pl, 4, cv::Scalar(1));
    double sum = 0.0;
    long n = 0;
    for (int y = ry0; y <= ry1; y++) {
        const unsigned char* mp = m.ptr<unsigned char>(y - ry0);
        const unsigned char* ip = img.ptr<unsigned char>(y);
        for (int x = rx0; x <= rx1; x++) {
            if (!mp[x - rx0]) continue;
            const unsigned char b = ip[3 * x], g = ip[3 * x + 1], r = ip[3 * x + 2];
            sum += static_cast<double>(static_cast<int>(r) - static_cast<int>(b > g ? b : g));
            n++;
        }
    }
    return n >= min_px ? sum / static_cast<double>(n) : nan;
}

// DET_V3_PARTIAL_LEVEL_MAX_TILT_DEG: how far (deg) a normal in this module's camera frame (fwd, right, down) leans out of
// the horizontal plane of the level frame `lv` (its down_cv is OpenCV right, down, fwd)
double partial_level_tilt_deg(const double n_cam[3], const aigp::Upright& lv) {
    const double dn[3] = {lv.down_cv[2], lv.down_cv[0], lv.down_cv[1]};
    const double s_t = std::fabs(npc::dot3(n_cam, dn)) / pmax(npc::norm3(n_cam) * npc::norm3(dn), 1e-12);
    return std::asin(pmin(s_t, 1.0)) * 180.0 / 3.141592653589793;
}

// ------------------------------------------------------------ np.linalg.lstsq -----
void np_lstsq(const double* A, int m, int n, const double* b, double* x, int& rank) {
    const int nrhs = 1;
    const int lda = std::max(m, 1), ldb = std::max(std::max(m, n), 1);
    std::vector<double> a(static_cast<size_t>(lda) * n), bb(static_cast<size_t>(ldb) * nrhs, 0.0);
    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++) a[static_cast<size_t>(i + j * lda)] = A[i * n + j];   // Fortran order
    for (int i = 0; i < m; i++) bb[static_cast<size_t>(i)] = b[i];
    std::vector<double> s(static_cast<size_t>(std::max(std::min(m, n), 1)));
    const double rcond = std::numeric_limits<double>::epsilon() * std::max(m, n);
    int info = 0;
    // the workspace query numpy makes (init_gelsd), then the call with exactly that much
    double work_q = 0.0;
    int iwork_q = 0, lwork = -1;
    dgelsd_(&m, &n, &nrhs, a.data(), &lda, bb.data(), &ldb, s.data(), &rcond, &rank, &work_q, &lwork, &iwork_q,
            &info);
    if (info != 0) throw LinAlgError("SVD did not converge in Linear Least Squares");
    const int work_count = static_cast<int>(work_q);
    std::vector<double> work(static_cast<size_t>(std::max(work_count, 1)));
    std::vector<int> iwork(static_cast<size_t>(std::max(iwork_q, 1)));
    lwork = work_count;
    dgelsd_(&m, &n, &nrhs, a.data(), &lda, bb.data(), &ldb, s.data(), &rcond, &rank, work.data(), &lwork,
            iwork.data(), &info);
    if (info != 0) throw LinAlgError("SVD did not converge in Linear Least Squares");
    for (int j = 0; j < n; j++) x[j] = bb[static_cast<size_t>(j)];
}

// ------------------------------------------------------- the lane's GPU stage -----
// v3_fast(): the chamfer refinement's maps (the edge distance transform, exact, and its blurs, FP32) on the GPU,
// one launch and one wait a frame (cuda/lane_cuda.hpp), handed to the classical core through FrameCache::accel.
// Launched at the first refinement of the frame (refine_detection_pose asks for them), so a frame that refines
// nothing launches nothing.
class LaneGpu : public gn::ChamferAccel {
public:
    explicit LaneGpu(const gn::Config& c) : sig_(c.blur_schedule) {
        for (double s : sig_) ks_.push_back(s > 0 ? static_cast<int>(2 * std::nearbyint(3 * s) + 1) : 0);   // LazyBlur's k
    }
    // After the frame's detect (its mask final): when the previous frame refined, the transform is queued now, so it
    // runs beside the CPU's observe up to the refinement, which then waits for the blurs alone. A frame that refines
    // nothing has spent that GPU time for nothing (only at the end of a run of refining frames) and never uses it.
    void begin_frame(const cv::Mat& mask) {
        pre_ = nullptr;
        if (used_ && !mask.empty() && maps_.launch_transform(mask)) pre_ = mask.data;
        used_ = false;
    }
    bool maps(const cv::Mat& mask, const cv::Rect& roi, cv::Mat& dt, std::vector<cv::Mat>& blur,
              cv::Rect& blur_valid) override {
        used_ = true;
        const bool pre = pre_ != nullptr && pre_ == mask.data && maps_.transform_pending() == pre_;
        pre_ = nullptr;
        if (!pre && !maps_.launch_transform(mask)) return false;
        // the blurs over the seed pose's rectangle `roi` grown by kBlurGrow px more (2026-11-18): the LM's samples often leave
        // `roi` itself, and LazyBlur then re-blurs the union on the CPU (1.6 ms laptop a refining frame of frodo 0200's slowest
        // tenth, cl_chamfer.blur)
        const cv::Rect big = cv::Rect(roi.x - kBlurGrow, roi.y - kBlurGrow, roi.width + 2 * kBlurGrow, roi.height + 2 * kBlurGrow) &
                             cv::Rect(0, 0, mask.cols, mask.rows);
        if (!maps_.launch_blurs(roi.empty() ? roi : big, sig_, ks_)) return false;
        return maps_.fetch(dt, blur, &blur_valid);
    }
    // a later refinement's rectangle (gn::ChamferAccel::reblur): the blurs again over it, grown as maps' (it holds the earlier one)
    bool reblur(const cv::Mat& mask, const cv::Rect& roi, std::vector<cv::Mat>& blur, cv::Rect& blur_valid) override {
        const cv::Rect big = cv::Rect(roi.x - kBlurGrow, roi.y - kBlurGrow, roi.width + 2 * kBlurGrow, roi.height + 2 * kBlurGrow) &
                             cv::Rect(0, 0, mask.cols, mask.rows);
        cv::Mat dt;
        return maps_.launch_reblur(mask, big, sig_, ks_) && maps_.fetch(dt, blur, &blur_valid);
    }

private:
    static constexpr int kBlurGrow = 96;
    std::vector<double> sig_;
    std::vector<int> ks_;
    gpu::ChamferMaps maps_;
    const void* pre_ = nullptr;   // this frame's transform, queued by begin_frame (its mask's data)
    bool used_ = false;           // maps() was called since the last begin_frame
};

// ------------------------------------------------------------------ the frame -----
FrameV1pV2::FrameV1pV2(const FrameConfig& fc, const gn::Config& classical, const PublishConfig& pc,
                       PipelineV2& filt)
    : cfg_(fc), core_(classical), pub_(pc, classical, filt) {}

// gate_native.NativeGateDetector.observe_partial: partial_lines, then gate_detector's
// plane_from_line / partial_geometry / partial_solve and the observation's numbers
std::optional<ClassicalObs> FrameV1pV2::partial(const cv::Mat& img, const std::vector<gn::Det>& gate_dets,
                                                const std::vector<int>& det_idx, const aigp::Upright* up) const {
    std::vector<const gn::Det*> dp;
    for (const gn::Det& d : gate_dets) dp.push_back(&d);
    const gn::PartialOut po = core_.partial_lines(img, dp, cfg_.pl_min_area, cfg_.pl_line_min, cfg_.pl_line_inlier,
                                                  cfg_.pl_region_min_frac);
    if (!po.has_lines) return std::nullopt;
    const gn::LineFit* L = nullptr;
    const gn::LineFit* R = nullptr;
    const gn::LineFit* T = nullptr;
    const gn::LineFit* B = nullptr;
    for (const auto& kv : po.lines) {
        if (kv.first == 'L') L = &kv.second;
        if (kv.first == 'R') R = &kv.second;
        if (kv.first == 'T') T = &kv.second;
        if (kv.first == 'B') B = &kv.second;
    }
    if (!L || !R || !(T || B)) return std::nullopt;
    if (cfg_.partial_edge_ends) {
        // gate_detector.partial_edge_overrun: a horizontal edge's ends past the members, / the members' span
        auto x_at = [](const gn::LineFit& f, double y) {
            return f.p0[0] + (y - f.p0[1]) * f.v[0] / (std::fabs(f.v[1]) > 1e-6 ? f.v[1] : 1e-6);
        };
        double worst = -std::numeric_limits<double>::infinity();
        for (const gn::LineFit* f : {T, B}) {
            if (!f) continue;
            double xa = f->p0[0] + f->a0 * f->v[0], ya = f->p0[1] + f->a0 * f->v[1];
            double xb = f->p0[0] + f->a1 * f->v[0], yb = f->p0[1] + f->a1 * f->v[1];
            if (xb < xa) {
                std::swap(xa, xb);
                std::swap(ya, yb);
            }
            const double span = std::max(x_at(*R, ya) - x_at(*L, ya), 1.0);
            worst = std::max(worst, std::max(x_at(*L, ya) - xa, xb - x_at(*R, yb)) / span);
        }
        if (worst > cfg_.partial_edge_ends_max) return std::nullopt;
    }
    const gn::Config& c = core_.cfg;

    // plane_from_line
    double mL[3], mR[3], mT[3] = {0, 0, 0}, mB[3] = {0, 0, 0};
    plane_of(*L, c, mL);
    plane_of(*R, c, mR);
    if (T) plane_of(*T, c, mT);
    if (B) plane_of(*B, c, mB);

    // partial_vertical: DET_V3_PARTIAL_UPRIGHT with the frame's Upright, the world's down (down_cv is
    // OpenCV right/down/fwd -> this module's fwd/right/down); else partial_geometry, the vanishing direction
    const aigp::Upright* gv = (cfg_.partial_upright && up != nullptr) ? up : nullptr;
    auto vertical = [&](const double l[3], const double r[3], double dv[3]) {
        if (gv != nullptr) {
            dv[0] = gv->down_cv[2];
            dv[1] = gv->down_cv[0];
            dv[2] = gv->down_cv[1];
        } else {
            cross3(l, r, dv);
        }
    };
    double dv0[3];
    vertical(mL, mR, dv0);

    // partial_solve
    const double half = c.inner_half;                  // GATE_INNER_HALF_M
    const PartialSolution sol = partial_solution(mL, mR, T ? mT : nullptr, B ? mB : nullptr, dv0, half);
    if (!sol.ok) return std::nullopt;
    const double* C = sol.C;
    const double* n_cam = sol.n_cam;

    // the observation (gate_native.observe_partial)
    ClassicalObs o;
    double num = 0.0;                                  // sum(): from int 0
    long den = 0;
    for (const auto& kv : po.lines) {
        num = num + p_pow(kv.second.rms, 2.0) * static_cast<double>(kv.second.n);
        den += kv.second.n;
    }
    if (den == 0) throw std::domain_error("float division by zero");
    const double rms = std::sqrt(num / static_cast<double>(den));
    core_.camera_pos_to_body(C, o.p_pos);
    const double r = npc::norm3(o.p_pos);
    const double y_mid = 0.5 * (L->p0[1] + R->p0[1]);
    auto x_at = [&](const gn::LineFit& f) {
        const double den_ = std::fabs(f.v[1]) > 1e-6 ? f.v[1] : 1e-6;
        return f.p0[0] + (y_mid - f.p0[1]) * f.v[0] / den_;
    };
    const double span_px = pmax(std::fabs(x_at(*R) - x_at(*L)), 1.0);
    // ring = max((d for d in gate_dets if d.clipped), key=area): the first largest
    int ring = -1;
    double best = 0.0;
    for (size_t i = 0; i < gate_dets.size(); i++) {
        if (!gate_dets[i].clipped) continue;
        const double a = gate_dets[i].has_area ? gate_dets[i].area : 0.0;
        if (ring < 0 || a > best) {
            ring = static_cast<int>(i);
            best = a;
        }
    }
    if (ring < 0) throw std::invalid_argument("max() arg is an empty sequence");
    o.det = -1;
    o.ring = det_idx[static_cast<size_t>(ring)];
    o.p_range = r;
    o.p_az = std::atan2(o.p_pos[1], o.p_pos[0]);
    o.p_el = std::atan2(o.p_pos[2], py_hypot(o.p_pos[0], o.p_pos[1]));
    core_.camera_to_body(n_cam, o.p_normal);
    o.p_rms = rms;
    // max(0.03 * r, ...): the second term is numpy's (span_px is), so which one wins decides the type
    const double s_floor = 0.03 * r, s_fit = c.det8_cov_safety * r * pmax(rms, 0.5) / span_px;
    o.p_sigma = pmax(s_floor, s_fit);
    o.p_sigma_np = s_fit > s_floor;
    o.p_center[0] = (x_at(*L) + x_at(*R)) / 2.0;
    o.p_center[1] = y_mid;
    std::string keys;
    for (const auto& kv : po.lines) keys.push_back(kv.first);
    std::sort(keys.begin(), keys.end());
    o.p_feature = "partial-" + keys;
    const gn::Det& rd = gate_dets[static_cast<size_t>(ring)];
    o.bbox[0] = rd.bx1;
    o.bbox[1] = rd.by1;
    o.bbox[2] = rd.bx2;
    o.bbox[3] = rd.by2;
    o.area_px = rd.has_area ? rd.area : 0.0;
    o.range_m = r;
    o.range_trusted = true;
    o.reliable = true;
    // DET_V3_PARTIAL_LEVEL_MAX_TILT_DEG: the vanishing direction's normal against the level frame's vertical (module camera
    // frame fwd, right, down). A vertical taken from the attitude makes the normal horizontal by construction: no test.
    const aigp::Upright* lv = up != nullptr ? up : has_level_ ? &level_ : nullptr;
    if (cfg_.partial_level_max_tilt_deg > 0.0 && gv == nullptr && lv != nullptr) {
        const double tilt_deg = partial_level_tilt_deg(n_cam, *lv);
        if (tilt_deg > cfg_.partial_level_max_tilt_deg) {
            char buf[80];
            std::snprintf(buf, sizeof buf, "partial normal %.1f deg off level", tilt_deg);
            demote(o, buf);
            return o;
        }
    }
    if (cfg_.partial_range_conditioning) {
        // gate_detector.partial_condition_demote / partial_range_sigma. Each line is uncertain by e at each end
        // (e = partial_range_line_end_px scaled to the working width): orientation sqrt(2) e / len about its
        // centroid, offset e / sqrt(2) along its normal. 16 sigma points, the rows of a Walsh-Hadamard matrix:
        // draw i moves error k by -sd or +sd as popcount(i & (k + 1)) is odd or even, every error at once; sigma is
        // the root mean square of (range_i - range), and a draw with no solution is sigma = inf.
        auto range_of = [&](const gn::LineFit* const ls[4], double& rng) {
            double m[4][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
            for (int w = 0; w < 4; w++)
                if (ls[w]) plane_of(*ls[w], c, m[w]);
            double dv[3];
            vertical(m[0], m[1], dv);
            const PartialSolution ps = partial_solution(m[0], m[1], ls[2] ? m[2] : nullptr, ls[3] ? m[3] : nullptr, dv, half);
            if (!ps.ok) return false;
            double pb[3];
            core_.camera_pos_to_body(ps.C, pb);
            rng = npc::norm3(pb);
            return true;
        };
        const double e_px = cfg_.partial_range_line_end_px * c.FRAME_SCALE;
        const gn::LineFit* slots[4] = {L, R, T, B};
        struct LineError {
            int line, kind;
            double sd;
        };
        std::vector<LineError> errs;
        for (int w = 0; w < 4; w++) {
            if (!slots[w]) continue;
            errs.push_back({w, 0, std::sqrt(2.0) * e_px / pmax(slots[w]->len, 1.0)});
            errs.push_back({w, 1, e_px / std::sqrt(2.0)});
        }
        double var = 0.0;
        bool failed = false;
        for (int i = 0; i < 16 && !failed; i++) {
            double mv[4][2] = {{0, 0}, {0, 0}, {0, 0}, {0, 0}};
            for (size_t k = 0; k < errs.size(); k++)
                mv[errs[k].line][errs[k].kind] += (__builtin_popcount(static_cast<unsigned>(i) & static_cast<unsigned>(k + 1)) & 1) ? -errs[k].sd : errs[k].sd;
            gn::LineFit drawn[4];
            const gn::LineFit* use[4] = {nullptr, nullptr, nullptr, nullptr};
            for (int w = 0; w < 4; w++) {
                if (!slots[w]) continue;
                drawn[w] = *slots[w];
                const double cc = std::cos(mv[w][0]), ss = std::sin(mv[w][0]);
                const double vx = slots[w]->v[0], vy = slots[w]->v[1];
                drawn[w].p0[0] = slots[w]->p0[0] - mv[w][1] * vy;
                drawn[w].p0[1] = slots[w]->p0[1] + mv[w][1] * vx;
                drawn[w].v[0] = cc * vx - ss * vy;
                drawn[w].v[1] = ss * vx + cc * vy;
                use[w] = &drawn[w];
            }
            double rd = 0.0;
            if (!range_of(use, rd)) {
                failed = true;
                break;
            }
            var += (rd - r) * (rd - r);
        }
        const double sigma = failed ? std::numeric_limits<double>::infinity() : std::sqrt(var / 16.0);
        o.p_cond_sigma = sigma;
        if (!(sigma <= cfg_.partial_range_sigma_max * r)) {
            char buf[96];
            std::snprintf(buf, sizeof buf, "partial range sigma %.0f%% >%.0f%%", 100.0 * sigma / r,
                          100.0 * cfg_.partial_range_sigma_max);
            demote(o, buf);
        }
    }
    return o;
}

void partial_dim_pixels(const cv::Mat& img, const cv::Mat& strong, const FrameConfig& c, cv::Mat& out) {
    out.create(img.rows, img.cols, CV_8U);
    // the dim test per pixel, as a table on r: with dom = r - max(g, b), each of the three comparisons
    //   r >= r_min, dom >= dom_min, double(dom) >= frac * double(r)
    // is monotone in dom for a given r, so "dim" is max(g, b) <= mx_max[r], where mx_max[r] = r - (the least dom in
    // [-255, 255] that passes them, evaluated with those very expressions), -1 when none does: the same verdict for
    // every pixel (test_v3_lane checks all 2^24 colours)
    int mx_max[256];
    for (int r = 0; r < 256; r++) {
        mx_max[r] = -1;
        for (int dom = -255; dom <= 255; dom++)
            if (r >= c.partial_dim_r_min && dom >= c.partial_dim_dom_min &&
                static_cast<double>(dom) >= c.partial_dim_frac * static_cast<double>(r)) {
                mx_max[r] = r - dom;
                break;
            }
    }
    for (int y = 0; y < img.rows; y++) {
        const uint8_t* px = img.ptr<uint8_t>(y);
        const uint8_t* s = strong.ptr<uint8_t>(y);
        uint8_t* o = out.ptr<uint8_t>(y);
        for (int x = 0; x < img.cols; x++) {
            const int b = px[3 * x], g = px[3 * x + 1], r = px[3 * x + 2];
            const int mx = g > b ? g : b;
            o[x] = static_cast<uint8_t>(s[x] | (mx <= mx_max[r] ? 255 : 0));
        }
    }
}

// DET_V3_PARTIAL_DIM: gate_detector.GateDetector.observe_partial_dim. The frame's mask OR the dim saturated
// red (R >= r_min, dom = R - max(G,B) >= dom_min, dom >= frac * R in double, as numpy's float64 compare), closed
// with the 5x5 kernel; its blobs by detect() on that mask, largest first (stable); the partial fit on them when
// the largest is clipped. The ring is not one of the frame's detections: ring -1, its bbox and area on the obs.
std::optional<ClassicalObs> FrameV1pV2::partial_dim(const cv::Mat& img, const gn::Inst& inst,
                                                    const std::vector<gn::Det>& gd, const aigp::Upright* up) const {
    std::optional<gn::ProfTimer> tsub(std::in_place, core_.pf(gn::P_PDIM_PIX));
    cv::Mat m;
    partial_dim_pixels(img, gd[0].mask, cfg_, m);
    tsub.emplace(core_.pf(gn::P_PDIM_CLOSE));
    cv::Mat mc;
    cv::morphologyEx(m, mc, cv::MORPH_CLOSE, cv::Mat::ones(5, 5, CV_8U));
    tsub.emplace(core_.pf(gn::P_PDIM_DETECT));
    std::vector<gn::DetOut> dets;
    core_.detect(img, inst, mc, dets, true);
    tsub.reset();
    std::vector<int> order(dets.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        return dets[static_cast<size_t>(a)].area > dets[static_cast<size_t>(b)].area;
    });
    std::vector<gn::Det> dd;
    for (int i : order) {
        const gn::DetOut& d = dets[static_cast<size_t>(i)];
        gn::Det x;
        x.bx1 = d.x1;
        x.by1 = d.y1;
        x.bx2 = d.x2;
        x.by2 = d.y2;
        x.has_area = true;
        x.area = d.area;
        x.contour = d.contour.empty() ? cv::Mat(0, 1, CV_32SC2)
                                      : cv::Mat(static_cast<int>(d.contour.size()), 1, CV_32SC2,
                                                const_cast<cv::Point*>(d.contour.data()));
        x.has_holes = true;
        for (const auto& h : d.holes)
            x.holes.push_back(h.empty() ? cv::Mat(0, 1, CV_32SC2)
                                        : cv::Mat(static_cast<int>(h.size()), 1, CV_32SC2,
                                                  const_cast<cv::Point*>(h.data())));
        x.clipped = d.clipped;
        x.opening_ok = d.opening_ok;
        x.mask = mc;
        dd.push_back(std::move(x));
    }
    if (dd.empty() || !dd[0].clipped) return std::nullopt;
    // the widened mask must restore a ring (gate_detector.observe_partial_dim, the same comparison)
    if (dd[0].area < (1.0 + cfg_.partial_dim_grow) * (gd[0].has_area ? gd[0].area : 0.0)) return std::nullopt;
    std::vector<int> none(dd.size(), -1);
    std::optional<ClassicalObs> p = partial(img, dd, none);
    if (p) {
        const double* n = p->p_normal;     // an oblique fit is where the widened mask was wrong
        if (std::fabs(n[0]) < cfg_.partial_dim_cos_max_off * std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]))
            return std::nullopt;
        p->ring = -1;
        p->p_feature = "partial-dim-" + p->p_feature.substr(8);
    }
    return p;
}

FrameResult FrameV1pV2::frame(const cv::Mat& img, const cv::Mat& strong, const gn::Inst& inst,
                              const std::vector<GateCorners>& gcs, const std::vector<V2Verdict>& verdicts,
                              double v2_budget_ms, const aigp::Upright* up) {
    return merge(classical_part(img, strong, inst, up), img, gcs, verdicts, v2_budget_ms, up);
}

FrameResult FrameV1pV2::classical_part(const cv::Mat& img, const cv::Mat& strong, const gn::Inst& inst,
                                       const aigp::Upright* up) const {
    FrameResult fr;
    double tw = wall_ms();
    // ---- _detect_classical: detect on the shared strong mask
    fr.mask = cv::Mat(img.rows, img.cols, CV_8U);
    bool ready = false;
    if (!strong.empty()) {
        strong.copyTo(fr.mask);
        ready = true;
    }
    {
        gn::ProfTimer tprof(core_.pf(gn::P_CDETECT));
        core_.detect(img, inst, fr.mask, fr.dets, ready);
    }
    // v3_fast() (and only then: no CUDA call otherwise) with the lane's GPU up: the chamfer maps there (LaneGpu)
    LaneGpu* lane = nullptr;
    if (v3_fast() && cfg_.lane_gpu) {
        if (!lane_gpu_ && gpu::lane_available()) lane_gpu_ = std::make_shared<LaneGpu>(core_.cfg);
        lane = lane_gpu_.get();
        if (lane) lane->begin_frame(fr.mask);
    }
    fr.t_cdetect_ms = wall_ms() - tw;
    tw = wall_ms();

    // ---- _observe_all_classical: the gate detections largest first (sorted(reverse=True): stable)
    std::vector<int> order(fr.dets.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
        return fr.dets[static_cast<size_t>(a)].area > fr.dets[static_cast<size_t>(b)].area;
    });
    std::vector<std::vector<cv::Point>> keep_c;
    std::vector<gn::Det> gd;
    gd.reserve(order.size());
    for (int i : order) {
        const gn::DetOut& d = fr.dets[static_cast<size_t>(i)];
        gn::Det x;
        x.bx1 = d.x1;
        x.by1 = d.y1;
        x.bx2 = d.x2;
        x.by2 = d.y2;
        x.has_area = true;
        x.area = d.area;
        x.contour = d.contour.empty() ? cv::Mat(0, 1, CV_32SC2)
                                      : cv::Mat(static_cast<int>(d.contour.size()), 1, CV_32SC2,
                                                const_cast<cv::Point*>(d.contour.data()));
        x.has_holes = true;
        for (const auto& h : d.holes)
            x.holes.push_back(h.empty() ? cv::Mat(0, 1, CV_32SC2)
                                        : cv::Mat(static_cast<int>(h.size()), 1, CV_32SC2,
                                                  const_cast<cv::Point*>(h.data())));
        x.clipped = d.clipped;
        x.opening_ok = d.opening_ok;
        x.mask = fr.mask;
        gd.push_back(std::move(x));
    }
    {
        using clk = std::chrono::steady_clock;
        bool budget = cfg_.vis_budget_ms > 0.0;
        auto t_dead = clk::now() + std::chrono::duration_cast<clk::duration>(
                                       std::chrono::duration<double, std::milli>(budget ? cfg_.vis_budget_ms : 0.0));
        if (deadline_.on) {                 // frame_deadline_ms: the frame's cut time when it comes first (or with no budget)
            t_dead = budget ? std::min(t_dead, deadline_.t) : deadline_.t;
            budget = true;
        }
        gn::FrameCache fc;
        fc.accel = lane;
        // v3_fast(): the inner opening's corners from this frame's mask (gd[k].mask) cropped, not a second red mask of the
        // crop on this thread (gn::FrameCache::inner_frame_mask; 2026-11-18: ~1.4 ms laptop p90 of the lane on 0200)
        fc.inner_frame_mask = v3_fast();
        for (size_t k = 0; k < gd.size(); k++) {
            if (budget && k > 0 && clk::now() > t_dead) {
                fr.vis_truncated_at = static_cast<int>(k);
                break;
            }
            std::optional<gn::Obs> o = core_.observe(gd[k], img, inst, fc, nullptr, up);
            if (!o) continue;
            ClassicalObs c;
            c.det = order[k];
            c.obs = std::move(*o);
            c.bbox[0] = gd[k].bx1;
            c.bbox[1] = gd[k].by1;
            c.bbox[2] = gd[k].bx2;
            c.bbox[3] = gd[k].by2;
            c.area_px = gd[k].area;
            c.range_m = c.obs.range_m;
            c.range_trusted = c.obs.range_trusted;
            c.reliable = c.obs.reliable;
            fr.first.push_back(std::move(c));
        }
    }
    fr.t_observe_ms = wall_ms() - tw;
    tw = wall_ms();
    // the partial fit, when the largest blob is a big clipped ring nothing ranged
    if (cfg_.publish_partial && !gd.empty() && gd[0].clipped && gd[0].area >= cfg_.near_clip_min_area_px) {
        bool ranged0 = false;
        for (const ClassicalObs& c : fr.first)
            if (c.range_trusted && c.bbox[0] == gd[0].bx1 && c.bbox[1] == gd[0].by1 && c.bbox[2] == gd[0].bx2 &&
                c.bbox[3] == gd[0].by2)
                ranged0 = true;
        if (!ranged0) {
            std::optional<ClassicalObs> p;
            {
                gn::ProfTimer tprof(core_.pf(gn::P_PART));
                p = partial(img, gd, order, up);
            }
            if (!p && cfg_.partial_dim) {
                gn::ProfTimer tprof(core_.pf(gn::P_PDIM));
                core_.pcount(gn::C_PDIM);
                p = partial_dim(img, inst, gd, up);
            }
            if (p) {
                std::vector<ClassicalObs> kept;
                for (ClassicalObs& c : fr.first)
                    if (!(c.bbox[0] == gd[0].bx1 && c.bbox[1] == gd[0].by1 && c.bbox[2] == gd[0].bx2 &&
                          c.bbox[3] == gd[0].by2))
                        kept.push_back(std::move(c));
                kept.push_back(std::move(*p));
                fr.first.swap(kept);
            }
        }
    }
    {
        std::vector<ClassicalObs> kept;                // o.range_m <= self.max_range_m
        for (ClassicalObs& c : fr.first)
            if (c.range_m <= cfg_.max_range_m) kept.push_back(std::move(c));
        fr.first.swap(kept);
    }

    fr.t_partial_ms = wall_ms() - tw;
    return fr;
}

FrameResult FrameV1pV2::merge(FrameResult&& fr_in, const cv::Mat& img, const std::vector<GateCorners>& gcs,
                              const std::vector<V2Verdict>& verdicts, double v2_budget_ms, const aigp::Upright* up) {
    FrameResult fr = std::move(fr_in);
    double tw = wall_ms();
    // ---- _merge_v2_into
    fr.v2 = pub_.publish(gcs, verdicts, img, v2_budget_ms, up);
    fr.t_publish_ms = wall_ms() - tw;
    tw = wall_ms();
    std::vector<V2Obs>& all = fr.v2.all;
    if (fr.first.empty()) {
        for (int i : fr.v2.published) fr.out.emplace_back(1, i);
    } else {
        // _stacked_pair_demote (and, when it runs to the end, _tall_blob_demote)
        std::vector<int> halves;
        for (size_t i = 0; i < all.size(); i++)
            if (all[i].stacked_half && !all[i].chroma && !all[i].v3union && !all[i].cref) halves.push_back(static_cast<int>(i));   // flown only
        if (halves.size() >= 2) {
            std::vector<std::vector<int>> groups;
            for (int h : halves) {
                const double hx1 = all[static_cast<size_t>(h)].bbox[0], hx2 = all[static_cast<size_t>(h)].bbox[2];
                bool placed = false;
                for (auto& g : groups) {
                    const double gx1 = all[static_cast<size_t>(g[0])].bbox[0], gx2 = all[static_cast<size_t>(g[0])].bbox[2];
                    const double ov = pmin(hx2, gx2) - pmax(hx1, gx1);
                    if (ov > 0.5 * pmin(hx2 - hx1, gx2 - gx1)) {
                        g.push_back(h);
                        placed = true;
                        break;
                    }
                }
                if (!placed) groups.push_back({h});
            }
            for (const auto& g : groups) {
                if (g.size() < 2) continue;
                double u[4];
                for (int k = 0; k < 4; k++) u[k] = all[static_cast<size_t>(g[0])].bbox[k];
                for (size_t j = 1; j < g.size(); j++) {
                    const double* b = all[static_cast<size_t>(g[j])].bbox;
                    u[0] = pmin(u[0], b[0]);
                    u[1] = pmin(u[1], b[1]);
                    u[2] = pmax(u[2], b[2]);
                    u[3] = pmax(u[3], b[3]);
                }
                for (ClassicalObs& c : fr.first) {
                    if (!c.range_trusted) continue;
                    if (bbox_inside_frac(c.bbox, u) <= 0.5) continue;
                    demote(c, "stacked pair: v2 split");
                    fr.stacked++;
                }
            }
            // _tall_blob_demote
            std::vector<int> tall, trusted;
            for (size_t i = 0; i < all.size(); i++) {
                // flown only, as for the pair rule above: py reads `_v2_frame_all`, which holds no
                // DET_V3_SEG_CHROMA / union / cref candidate (gate_detector._v2_published). Before
                // 2026-10-13 a V3 arm's candidate could resolve a tall blob here, or be one, and the
                // C++ frame (--native-det, the ROS node) could demote differently from the worker.
                if (all[i].chroma || all[i].v3union || all[i].cref) continue;
                const double* b = all[i].bbox;
                if (all[i].range_trusted) trusted.push_back(static_cast<int>(i));
                if (all[i].stacked_half) continue;
                const double bw = b[2] - b[0], bh = b[3] - b[1];
                if (bw > 0.0 && bh >= cfg_.stacked_tall_min_hw * bw) tall.push_back(static_cast<int>(i));
            }
            for (int t : tall) {
                const V2Obs& o = all[static_cast<size_t>(t)];
                if (o.range_trusted) continue;
                bool resolved = false;
                for (int q : trusted)
                    if (q != t && bbox_inside_frac(o.bbox, all[static_cast<size_t>(q)].bbox) > 0.5) resolved = true;
                if (resolved) continue;
                for (ClassicalObs& c : fr.first) {
                    if (!c.range_trusted) continue;
                    if (bbox_inside_frac(c.bbox, o.bbox) <= 0.5) continue;
                    demote(c, "tall blob: unresolved");
                    fr.tall++;
                }
            }
        }
        // DET_V3_LOOSE_FIT_YIELDS (gate_detector._loose_fit_yield): a range-trusted classical CORNER fit (not the
        // partial, det < 0) past loose_fit_px, overlapped by more than merge_iou by a published range- and
        // pose-trusted FLOWN v2 sighting, is removed: it stays in `first` (the indices hold) but never in `out`
        std::vector<char> gone(fr.first.size(), 0);
        if (cfg_.loose_fit_yields) {
            for (int i : fr.v2.published) {
                const V2Obs& o = all[static_cast<size_t>(i)];
                if (!(o.range_trusted && o.pose_trusted) || o.chroma || o.v3union || o.cref || o.xray) continue;
                for (size_t j = 0; j < fr.first.size(); j++) {
                    const ClassicalObs& c = fr.first[j];
                    if (gone[j] || !c.range_trusted || c.det < 0 || !c.obs.has_reproj) continue;
                    if (!(c.obs.reproj > cfg_.loose_fit_px)) continue;
                    if (bbox_iou(o.bbox, c.bbox) > cfg_.merge_iou) {
                        gone[j] = 1;
                        fr.loose++;
                    }
                }
            }
        }
        // DET_V3_UNREFINED_WITHHOLD: a range-trusted classical fit of the whole outer border whose edges the edge
        // refinement could not take (observe(): no '+edges', its corners are the mask hull's) is removed like the loose
        // fit above -- it stays in `first`, never in `out` -- and a v2 sighting of its blob goes out in its place
        if (cfg_.unrefined_withhold) {
            for (size_t j = 0; j < fr.first.size(); j++) {
                ClassicalObs& c = fr.first[j];
                if (gone[j] || !c.range_trusted || c.det < 0 || c.obs.kind != gn::OBS_SOLVEPNP) continue;
                if (c.obs.method.find("+edges") != std::string::npos) continue;
                char buf[64];
                std::snprintf(buf, sizeof buf, "unrefined corners at %.1fm", c.range_m);
                c.localize_reason = std::string(buf);
                gone[j] = 1;
                fr.unrefined++;
            }
        }
        // the IoU rule: v2 only on a blob v1 did not fit, or did and could not range
        std::vector<int> add;
        for (int i : fr.v2.published) {
            const V2Obs& o = all[static_cast<size_t>(i)];
            bool any_same = false, any_trusted = false;
            const double same_iou = o.chroma ? cfg_.chroma_same_blob_iou : cfg_.merge_iou;
            for (size_t j = 0; j < fr.first.size(); j++) {
                const ClassicalObs& c = fr.first[j];
                if (gone[j]) continue;
                if (bbox_iou(o.bbox, c.bbox) > same_iou) {
                    any_same = true;
                    any_trusted = any_trusted || c.range_trusted;
                }
            }
            if (!any_same || (o.range_trusted && !any_trusted)) add.push_back(i);
        }
        for (size_t j = 0; j < fr.first.size(); j++)
            if (!gone[j]) fr.out.emplace_back(0, static_cast<int>(j));
        if (!add.empty()) {
            for (int i : add) fr.out.emplace_back(1, i);
            auto area = [&](const std::pair<int, int>& e) {
                return e.first == 0 ? fr.first[static_cast<size_t>(e.second)].area_px
                                    : all[static_cast<size_t>(e.second)].area_px;
            };
            std::stable_sort(fr.out.begin(), fr.out.end(),
                             [&](const std::pair<int, int>& a, const std::pair<int, int>& b) { return area(a) > area(b); });
        }
    }

    // ---- _far_bound, on the frame's list
    for (const auto& e : fr.out) {
        const bool classical = e.first == 0;
        const bool rt = classical ? fr.first[static_cast<size_t>(e.second)].range_trusted
                                  : all[static_cast<size_t>(e.second)].range_trusted;
        if (!rt) continue;
        const double r = classical ? fr.first[static_cast<size_t>(e.second)].range_m
                                   : all[static_cast<size_t>(e.second)].range_m;
        if (is_nan(r) || r <= cfg_.far_publish_max_range_m) continue;
        char buf[96];
        std::snprintf(buf, sizeof buf, "far %.0fm >%.0fm", r, cfg_.far_publish_max_range_m);
        if (classical) demote(fr.first[static_cast<size_t>(e.second)], buf);
        else demote(all[static_cast<size_t>(e.second)], buf);
        fr.far++;
    }

    // ---- DET_V3_FAR_RED_HOLE_MAX (FrameConfig): a classical corner fit past the far bound whose opening is solid red
    // leaves the published list (its row stays in `first`, its reason says why)
    if (cfg_.far_red_hole_max > 0.0) {
        const double k = core_.cfg.half > 0.0 ? core_.cfg.inner_half / core_.cfg.half : 0.0;
        std::vector<std::pair<int, int>> kept;
        kept.reserve(fr.out.size());
        for (const auto& e : fr.out) {
            if (e.first == 0 && k > 0.0) {
                ClassicalObs& c = fr.first[static_cast<size_t>(e.second)];
                if (c.det >= 0 && c.obs.kind == gn::OBS_SOLVEPNP && c.obs.has_corners && !is_nan(c.range_m) &&
                    c.range_m > cfg_.far_publish_max_range_m) {
                    const double red = quad_opening_red(img, c.obs.corners, k, 4);
                    if (std::isfinite(red) && red >= cfg_.far_red_hole_max) {
                        char buf[96];
                        std::snprintf(buf, sizeof buf, "far solid red: opening %.0f >= %.0f at %.0fm", red,
                                      cfg_.far_red_hole_max, c.range_m);
                        c.localize_reason = std::string(buf);
                        fr.far_red++;
                        continue;
                    }
                }
            }
            kept.push_back(e);
        }
        fr.out.swap(kept);
    }

    // ---- DET_V3_NF_CORNER_OUTER_WITHHOLD (gate_detector.nf_corner_outer_withheld): the classical near-field
    // 'corner-outer' bearing leaves the published list; its row stays in `first`
    if (cfg_.nf_corner_outer_withhold) {
        static const std::string tail = "+nf-corner-outer";
        std::vector<std::pair<int, int>> kept;
        kept.reserve(fr.out.size());
        for (const auto& e : fr.out) {
            if (e.first == 0) {
                const ClassicalObs& c = fr.first[static_cast<size_t>(e.second)];
                const std::string& m = c.obs.method;
                if (c.det >= 0 && m.size() >= tail.size() && m.compare(m.size() - tail.size(), tail.size(), tail) == 0) continue;
            }
            kept.push_back(e);
        }
        fr.out.swap(kept);
    }
    fr.t_merge_ms = wall_ms() - tw;
    return fr;
}

}  // namespace gv2
