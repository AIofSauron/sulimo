#include <cmath>
#include <limits>
#include <algorithm>
#include <chrono>
#include <opencv2/imgproc.hpp>
// The v2 path end to end, with no Python in it: gate_corners_v2.detect_gates_v2 (py :1951)
// then gate_verdict_v2.judge_all then gate_localize_filter_v2.LocalizeFilter.update, which
// is the order tools/replay/v2_quicklook.py and gate_detector.detect_and_observe_v2 use.
// The drone's pure-C++ stack links this; gate_v2_native.cpp binds the same objects for
// Python.
#include <cstring>

#include "cuda/mask_cuda.hpp"
#include "gate_v2_core.hpp"
#include "runs_v2.hpp"
#include "threads_v2.hpp"

namespace gv2 {

namespace {
SegmentConfig flown_segment(SegmentConfig sc) {
    sc.chroma_shade = false;
    sc.union_arms.clear();
    return sc;
}

// DET_V3_UNION_ARMS: `extra`'s candidates not pixel-identical (bbox and area) to one in `out`,
// tagged `tag` and appended, their split_from / nested_in remapped into `out` (dropped when the
// one they point at was dropped) -- the chroma arm's append, shared.
void append_new(std::vector<GateCandidate>& out, std::vector<GateCandidate>& extra, const char* tag) {
    const int base = static_cast<int>(out.size());
    std::vector<int> remap(extra.size(), -1);
    int next = base;
    for (size_t i = 0; i < extra.size(); i++) {
        bool same = false;
        for (int j = 0; j < base && !same; j++) {
            const int* p = out[static_cast<size_t>(j)].bbox;
            const int* q = extra[i].bbox;
            same = p[0] == q[0] && p[1] == q[1] && p[2] == q[2] && p[3] == q[3] &&
                   out[static_cast<size_t>(j)].area_px == extra[i].area_px;
        }
        if (!same) remap[i] = next++;
    }
    for (size_t i = 0; i < extra.size(); i++) {
        if (remap[i] < 0) continue;
        GateCandidate c = extra[i];
        auto fix = [&](std::optional<int>& ix) {
            if (!ix) return;
            const int k = *ix;
            ix = (k >= 0 && k < static_cast<int>(remap.size()) && remap[static_cast<size_t>(k)] >= 0)
                     ? std::optional<int>(remap[static_cast<size_t>(k)])
                     : std::nullopt;
        };
        fix(c.split_from);
        fix(c.nested_in);
        c.trace.push_back(tag);
        out.push_back(std::move(c));
    }
}
}  // namespace

PipelineV2::PipelineV2(const Cam& cam, const MaskConfig& mc, const SegmentConfig& sc,
                       const CornerConfig& cc, const VerdictConfig& vc, const LocalizeConfig& lc,
                       const SpeedConfig& sp)
    : cam_(cam), seg_(mc, flown_segment(sc)), corners_(cam, cc), judge_(cam.K, vc), filter_(lc), speed_(sp) {
    corners_.set_speed(sp);
    filter_.set_far_bearing_only(sp.far_bearing_only);
    pool_ = std::make_shared<WorkPool>(WorkPool::resolve(sp.threads));
    seg_.set_pool(pool_);
    corners_.set_pool(pool_);
    if (sc.chroma_shade) {
        seg_chroma_ = std::make_shared<Segmenter>(mc, sc);
        seg_chroma_->set_pool(pool_);
        // the two passes' configs differ only in what flown_segment clears (chroma_shade, union_arms), which the strong
        // restore does not read: a shipping-mask component both restore is built once a frame (Segmenter::set_restore_share)
        seg_.set_restore_share(1);
        seg_chroma_->set_restore_share(1);
        chroma_max_ = sc.chroma_max_candidates;
    }
    for (const SegmentConfig& arm : sc.union_arms) {
        seg_union_.push_back(std::make_shared<Segmenter>(mc, flown_segment(arm)));
        seg_union_.back()->set_pool(pool_);
    }
    union_max_ = sc.union_max_candidates;
    union_gate_w_ = sc.union_gate_w_px;
    cref_chroma_cands_ = sc.cref_chroma_cands;
    cref_fallback_ = sc.cref_fallback;
    cref_tilt_sin_ = std::sin(sc.cref_tilt_deg * CV_PI / 180.0);
    if (cref_chroma_cands_ || cref_fallback_) {
        CornerConfig cc2 = cc;
        cc2.refine_chroma = true;
        // the chroma test's own noise floor (SegmentConfig::chroma_noise_*), so the two cannot drift apart
        cc2.refine_chroma_noise_k = sc.chroma_noise_k;
        cc2.refine_chroma_noise_a = sc.chroma_noise_a;
        cc2.refine_chroma_noise_b = sc.chroma_noise_b;
        corners_chroma_.reset(new CornerExtractor(cam, cc2));
        corners_chroma_->set_speed(sp);
        corners_chroma_->set_pool(pool_);
    }
    union_nocand_every_ = sc.union_gate_nocand_every;
}

void PipelineV2::set_speed(const SpeedConfig& s) {
    speed_ = s;
    corners_.set_speed(s);
    if (corners_chroma_) corners_chroma_->set_speed(s);
    filter_.set_far_bearing_only(s.far_bearing_only);
    const int want = WorkPool::resolve(s.threads);
    if (!pool_ || pool_->threads() != want) {
        pool_ = std::make_shared<WorkPool>(want);
        seg_.set_pool(pool_);
        if (seg_chroma_) seg_chroma_->set_pool(pool_);
        for (auto& s : seg_union_) s->set_pool(pool_);
        corners_.set_pool(pool_);
        if (corners_chroma_) corners_chroma_->set_pool(pool_);
    }
}

int PipelineV2::threads() const { return pool_ ? pool_->threads() : 1; }

// py detect_gates_v2(img_bgr, K, dist, seg_cfg, cfg):
//     cands = gate_segment_v2.segment_gates(img_bgr, seg_cfg, debug)
//     return [extract_corners(img_bgr, c, K, dist, cfg) for c in cands]
// K/dist are the ones this object was built with; the Python's "K is None -> camera_model"
// branch has already happened on the Python side (or in the caller of this library).
//
// Between the two lines sits the SpeedConfig (SPEED.md rows 11-12): the candidates come out
// of the segmenter LARGEST FIRST, and each one is either extracted or skipped, in that order,
// for one of four reasons -- too small to survive the verdict, too far to be of use, past the
// candidate cap, or past this frame's CPU budget. A skipped candidate is still a detection
// (the judge sees its candidate and labels it; the filter refuses it for having no pose),
// only its corners are absent and its `reasons` say why.
const cv::Mat& PipelineV2::frame_dom(const cv::Mat& img_bgr) const {
    if (img_bgr.empty()) {
        frame_dom_ = cv::Mat();
        frame_dom_id_ = 0;
        return frame_dom_;
    }
    // The bound frame (FrameDriver::frame, v3_cuda: gpu::bound_id) is known by its binding: no 1.5 MB copy of the picture a
    // frame, nor a 1.5 MB compare at every later call (the corner stage, the judge, the filter's own pipeline). The same dom.
    if (const unsigned long long bid = gpu::bound_id(img_bgr)) {
        if (bid != frame_dom_id_) {
            frame_copy_.release();
            ProfTimer _pt(PV_VER_DOM);
            cv::Mat d;
            if (dense_gpu() && gpu::red_dominance_f32(img_bgr, d)) frame_dom_ = d;
            else red_dominance_f32(img_bgr, frame_dom_, pool_.get());
            frame_dom_id_ = bid;
        }
        return frame_dom_;
    }
    frame_dom_id_ = 0;
    bool same = !frame_copy_.empty() && frame_copy_.rows == img_bgr.rows &&
                frame_copy_.cols == img_bgr.cols && frame_copy_.type() == img_bgr.type();
    if (same) {
        const size_t row_bytes = static_cast<size_t>(img_bgr.cols) * img_bgr.elemSize();
        for (int y = 0; y < img_bgr.rows && same; y++)
            same = std::memcmp(frame_copy_.ptr(y), img_bgr.ptr(y), row_bytes) == 0;
    }
    if (!same) {
        img_bgr.copyTo(frame_copy_);
        ProfTimer _pt(PV_VER_DOM);
        // v3_cuda: on the GPU (integer-exact, cuda/mask_cuda.hpp) when built, present and allowed
        cv::Mat d;
        if (dense_gpu() && gpu::red_dominance_f32(img_bgr, d)) frame_dom_ = d;
        else red_dominance_f32(img_bgr, frame_dom_, pool_.get());
    }
    return frame_dom_;
}

std::vector<GateCorners> PipelineV2::detect_gates_v2(const cv::Mat& img_bgr,
                                                     SegmentDebug* debug,
                                                     const cv::Mat& strong_in,
                                                     cv::Mat* strong_out,
                                                     const aigp::Upright* up) const {
    // the budget's clock starts before segmentation
    return detect_gates_v2_from(img_bgr, strong_in, strong_out, up, prof_clock(), debug);
}

cv::Mat PipelineV2::strong_mask(const cv::Mat& img_bgr) const {
    ProfTimer t(PV_SEGMENT);                    // where segment() books it when it computes the mask itself
    return seg_.red_mask().compute(img_bgr);
}

std::vector<GateCorners> PipelineV2::detect_gates_v2_from(const cv::Mat& img_bgr, const cv::Mat& strong_in,
                                                          cv::Mat* strong_out, const aigp::Upright* up,
                                                          double t_frame, SegmentDebug* debug) const {
    // The two halves the frame pipeline runs on two threads, one frame apart
    // (pipeline_async_v2.cpp); back to back here they are the serial path, unchanged.
    // one frame: its segmentation passes trace the strong mask's contours once (gate_v2_core.hpp)
    const SegFrameScope seg_frame;
    cv::Mat strong_local;
    cv::Mat* so = strong_out ? strong_out : (seg_union_.empty() ? nullptr : &strong_local);
    std::vector<GateCandidate> cands = segment(img_bgr, strong_in, so, debug);
    std::vector<GateCorners> gcs = corners_of(img_bgr, cands, cv::Mat(), t_frame, 0, nullptr, up);
    if (cref_fallback_) cref_stage(img_bgr, cands, gcs, cv::Mat(), up);
    if (!seg_union_.empty()) union_stage(img_bgr, *so, cands, gcs, cv::Mat(), t_frame, up);
    return gcs;
}

std::vector<GateCandidate> PipelineV2::segment(const cv::Mat& img_bgr, const cv::Mat& strong_in,
                                               cv::Mat* strong_out, SegmentDebug* debug) const {
    ProfTimer t(PV_SEGMENT);
    if (!seg_chroma_) return seg_.segment_gates(img_bgr, debug, strong_in, strong_out);
    cv::Mat strong, mask0;
    // v3_cuda: the chroma gate's half-resolution test (add_chroma_) made in the flown hysteresis' GPU launch, on the same
    // strong mask (cuda/mask_cuda.hpp prefetch_chroma_half): one GPU wait fewer a frame, the same bytes
    gpu::ChromaParams cp;
    const bool pf = seg_chroma_->cfg().chroma_gain_min > 0.0 && dense_gpu();
    if (pf) v3_chroma_params(seg_chroma_->cfg(), cp);
    std::vector<GateCandidate> out;
    {
        const gpu::ChromaPrefetch pfr(pf ? &cp : nullptr);
        // Segmenter::segment_gates in its steps (py gd._red_gate_mask, or the strong mask handed in; hysteresis_mask)
        strong = strong_in.empty() ? seg_.red_mask().compute(img_bgr) : strong_in;
        mask0 = seg_.hysteresis_mask(strong, img_bgr);
    }
    // v3_gpu_comps (2026-11-18): the chroma arm's gate now, and its GPU call (chroma_changed_gpu) launched before the flown
    // segmentation and collected by add_chroma_ after it, so the GPU's work runs beside the CPU's. The same steps, the same bytes.
    bool gated = false, launched = false;
    const bool split = v3_gpu_comps();
    if (split) {
        const ProfWall _pw(PV_W_CHROMA);
        gated = chroma_gate_(img_bgr, strong);
        if (gated) launched = seg_chroma_->chroma_changed_gpu_launch(strong, img_bgr, mask0);
    }
    // `debug` gets the chroma pass (as before)
    if (split && gated) {
        // (2026-11-21) the chroma arm's segmentation INSIDE the flown one's: when the flown pass reaches its per-component
        // loop, the chroma pass runs up to its own (the GPU collected, its mask traced), and the two passes' components then
        // run on the pool in ONE batch, biggest first -- the near gate's component of each side by side instead of one after
        // the other. Each pass's jobs, merges, restore and sort are its own, so the candidates are the same.
        std::vector<GateCandidate> extra;
        bool asked = false, have = false;
        // The flown jobs start on the pool's workers while this thread collects the chroma arm's GPU call and runs its pass up
        // to its loop; its jobs then join the same batch (WorkPool::run_with), each list biggest first.
        const std::function<void(const Segmenter::CompJobs&)> outer = [&](const Segmenter::CompJobs& fj) {
            asked = true;
            const std::vector<int> fo = Segmenter::comp_jobs_order(fj);
            const Segmenter::CompJobs* cjp = nullptr;
            std::vector<int> co;
            const std::function<void(int)> task = [&](int i) {
                if (i < fj.n) fj.run(fo[static_cast<size_t>(i)]);
                else cjp->run(co[static_cast<size_t>(i - fj.n)]);
            };
            pool_->run_with(fj.n, task, [&](const std::function<void(int)>& join) {
                const std::function<void(const Segmenter::CompJobs&)> inner = [&](const Segmenter::CompJobs& cj) {
                    cjp = &cj;
                    co = Segmenter::comp_jobs_order(cj);
                    join(cj.n);
                };
                double w0 = 0.0, w1 = 0.0;
                const bool on = prof_on.load(std::memory_order_relaxed);
                if (on) gpu::kernel_time(nullptr, nullptr, &w0);
                have = chroma_extra_(img_bgr, strong, mask0, debug, gated, launched, &inner, extra);
                if (on) {
                    gpu::kernel_time(nullptr, nullptr, &w1);
                    prof[PV_W_OVLWAIT] += 1e-3 * (w1 - w0);   // prof is in seconds
                }
            });
        };
        out = seg_.segment_from_mask(img_bgr, nullptr, strong, mask0, &outer);
        if (strong_out) *strong_out = strong;
        if (!asked) have = chroma_extra_(img_bgr, strong, mask0, debug, gated, launched, nullptr, extra);
        if (have) chroma_merge_(out, extra);
        return out;
    }
    out = seg_.segment_from_mask(img_bgr, nullptr, strong, mask0);
    if (strong_out) *strong_out = strong;
    if (!split || gated) add_chroma_(img_bgr, strong, mask0, debug, out, gated, launched);
    return out;
}

// The frame's median gate-edge width in full-resolution px (SegmentConfig::union_gate_w_px), NaN
// when no flown candidate qualifies. tools/learned/augment/edge_width.py's `--mode original`
// measurement, scaled from the 1920 px frame it was defined on to this image (s = width / 1920):
// one profile across the midpoint of each side of the OUTER square, along the side's normal,
// +-20 s px at 0.5 s px (bilinear) of red dominance clipped at 0; the step is the largest
// |gradient| within +-10 s px of the midpoint, the plateaus the min and max over +-8 s px of it;
// width = (plateau difference) / (peak gradient) / s; edges under 25 levels of contrast are
// dropped; only candidates with a pose of rms <= 3 s px and an outer square of >= 30000 s^2 px.
static double union_edge_width_px(const std::vector<GateCorners>& gcs, size_t n, const cv::Mat& dom,
                                  int img_w) {
    if (dom.empty() || img_w <= 0) return std::numeric_limits<double>::quiet_NaN();
    const double s = img_w / 1920.0;
    auto px = [&](int xx, int yy) { return std::max(0.0, static_cast<double>(dom.at<float>(yy, xx))); };
    auto at = [&](double x, double y) -> double {
        const int x0 = static_cast<int>(std::floor(x)), y0 = static_cast<int>(std::floor(y));
        const double fx = x - x0, fy = y - y0;
        return (1 - fy) * ((1 - fx) * px(x0, y0) + fx * px(x0 + 1, y0)) +
               fy * ((1 - fx) * px(x0, y0 + 1) + fx * px(x0 + 1, y0 + 1));
    };
    std::vector<double> ws;
    const double span = 20.0 * s, step = 0.5 * s;
    const int ns = static_cast<int>(std::lround(2 * span / step)) + 1;
    const int i_win = static_cast<int>(std::lround(10.0 * s / step));
    const int i_pl = static_cast<int>(std::lround(8.0 * s / step));
    std::vector<double> prof(static_cast<size_t>(ns));
    for (size_t g = 0; g < n && g < gcs.size(); g++) {
        const GateCorners& gc = gcs[g];
        if (!gc.pose || gc.pose->rms_px > 3.0 * s) continue;
        bool ok = true;
        for (int k = 4; k < 8; k++) ok = ok && std::isfinite(gc.uv8[k].x) && std::isfinite(gc.uv8[k].y);
        if (!ok) continue;
        double area = 0;
        for (int k = 0; k < 4; k++) {
            const cv::Point2f& a = gc.uv8[4 + k];
            const cv::Point2f& b = gc.uv8[4 + (k + 1) % 4];
            area += double(a.x) * b.y - double(b.x) * a.y;
        }
        if (std::abs(area) / 2 < 30000.0 * s * s) continue;
        for (int k = 0; k < 4; k++) {
            const cv::Point2f p = gc.uv8[4 + k], q = gc.uv8[4 + (k + 1) % 4];
            const double mx = 0.5 * (p.x + q.x), my = 0.5 * (p.y + q.y);
            const double dx = q.x - p.x, dy = q.y - p.y;
            const double L = std::hypot(dx, dy) + 1e-9;
            const double nx = -dy / L, ny = dx / L;
            bool inside = true;
            for (int j = 0; j < ns; j++) {
                const double t = -span + j * step;
                const double x = mx + t * nx, y = my + t * ny;
                if (x < 2 || y < 2 || x > dom.cols - 3 || y > dom.rows - 3) { inside = false; break; }
                prof[static_cast<size_t>(j)] = at(x, y);
            }
            if (!inside) continue;
            const int c = ns / 2;
            int jb = -1;
            double gb = -1;
            for (int j = std::max(1, c - i_win); j <= std::min(ns - 2, c + i_win); j++) {
                const double gr = std::abs(prof[static_cast<size_t>(j + 1)] - prof[static_cast<size_t>(j - 1)]) / (2 * step);
                if (gr > gb) { gb = gr; jb = j; }
            }
            if (jb < 0 || gb <= 0) continue;
            double lo = 1e18, hi = -1e18;
            for (int j = std::max(0, jb - i_pl); j <= std::min(ns - 1, jb + i_pl); j++) {
                lo = std::min(lo, prof[static_cast<size_t>(j)]);
                hi = std::max(hi, prof[static_cast<size_t>(j)]);
            }
            if (hi - lo < 25.0) continue;
            ws.push_back((hi - lo) / gb / s);
        }
    }
    if (ws.empty()) return std::numeric_limits<double>::quiet_NaN();
    std::sort(ws.begin(), ws.end());
    const size_t m = ws.size();
    return m % 2 ? ws[m / 2] : 0.5 * (ws[m / 2 - 1] + ws[m / 2]);
}

// --gate-upright (upright.hpp) on a cv::Vec3d normal: |n.y| with no upright, as flown
static double tilt_cv_of(const cv::Vec3d& n, const aigp::Upright* up) {
    const double a[3] = {n[0], n[1], n[2]};
    return aigp::tilt_cv(a, up);
}

static bool tag_of(const GateCandidate& c, const char* t) {
    return std::find(c.trace.begin(), c.trace.end(), std::string(t)) != c.trace.end();
}

void PipelineV2::cref_stage(const cv::Mat& img_bgr, std::vector<GateCandidate>& cands, std::vector<GateCorners>& gcs,
                            const cv::Mat& dom_in, const aigp::Upright* up) const {
    if (!cref_fallback_ || !corners_chroma_) return;
    const ProfWall _pw(PV_W_CREF);
    const size_t n0 = cands.size();
    std::vector<size_t> todo;
    for (size_t i = 0; i < n0 && i < gcs.size(); i++) {
        const GateCandidate& c = cands[i];
        if (tag_of(c, kV3CHROMA) || tag_of(c, kV3UNION) || tag_of(c, kV3CREF)) continue;   // flown only
        const GateCorners& g = gcs[i];
        if (!g.pose || (!g.reasons.empty() && (g.reasons[0] == kXRAY || g.reasons[0] == kFAR_BEARING))) continue;
        if (tilt_cv_of(g.pose->normal_cam, up) <= cref_tilt_sin_) continue;   // its normal is upright
        todo.push_back(i);
    }
    if (todo.empty()) return;
    ProfTimer t(PV_CORNERS);
    const cv::Mat& dom = dom_in.empty() ? frame_dom(img_bgr) : dom_in;
    std::vector<GateCorners> res(todo.size());
    pool_->run(static_cast<int>(todo.size()), [&](int k) {
        res[static_cast<size_t>(k)] = corners_chroma_->extract_corners(img_bgr, cands[todo[static_cast<size_t>(k)]], dom, up);
    });
    for (size_t k = 0; k < todo.size(); k++) {
        GateCorners& g = res[k];
        if (!g.pose || tilt_cv_of(g.pose->normal_cam, up) > cref_tilt_sin_) continue;   // still tilted: nothing added
        GateCandidate c = cands[todo[k]];
        c.split_from.reset();
        c.nested_in.reset();
        c.trace.push_back(kV3CREF);
        g.cand = c;
        cands.push_back(std::move(c));
        gcs.push_back(std::move(g));
    }
}

void PipelineV2::union_stage(const cv::Mat& img_bgr, const cv::Mat& strong, std::vector<GateCandidate>& cands,
                             std::vector<GateCorners>& gcs, const cv::Mat& dom_in, double t_frame,
                             const aigp::Upright* up) const {
    if (seg_union_.empty()) return;
    const ProfWall _pw(PV_W_UNION);
    const size_t n0 = cands.size();
    bool any_flown = false;
    for (const GateCandidate& c : cands)
        if (!tag_of(c, kV3CHROMA) && !tag_of(c, kV3CREF)) {
            any_flown = true;
            break;
        }
    double w = std::numeric_limits<double>::quiet_NaN();
    int fired = 0;
    if (union_gate_w_ <= 0.0) {
        fired = 3;
    } else {
        ProfTimer _pg(PV_SEG_HYST);
        if (n0 > 0) {
            const cv::Mat& dom = dom_in.empty() ? frame_dom(img_bgr) : dom_in;
            w = union_edge_width_px(gcs, n0, dom, img_bgr.cols);
        }
        if (std::isfinite(w) && w > union_gate_w_) {
            fired = 1;
        } else if (!any_flown) {
            const long k = union_nocand_n_++;
            if (union_nocand_every_ > 0 && k % union_nocand_every_ == 0) fired = 2;
        }
    }
    union_hist_.push_back(UnionGateRec{w, !any_flown, fired});
    if (!fired) return;
    {
        ProfTimer t(PV_SEGMENT);
        for (const auto& su : seg_union_) {
            std::vector<GateCandidate> extra = su->segment_gates(img_bgr, nullptr, strong, nullptr);
            append_new(cands, extra, kV3UNION);
        }
    }
    if (cands.size() == n0) return;
    gcs = corners_of(img_bgr, cands, dom_in, t_frame, n0, &gcs, up);
}

bool PipelineV2::chroma_gate_(const cv::Mat& img_bgr, const cv::Mat& strong) const {
    const SegmentConfig& ccfg = seg_chroma_->cfg();
    // The cheap gate (SegmentConfig::chroma_gain_min): is there any strong component around
    // which the chroma test would add enough to matter? Most frames: no, and the frame costs
    // one connected-components pass and the pixel test inside a few boxes.
    // The gate reads the chroma pixels on a half-resolution grid (every 2nd pixel of every 2nd
    // row, counts x 4); the full-resolution pass runs only on a frame that passes it.
    // The SEGMENTER's pool throughout: with frame pipelining (pipeline_async_v2.cpp) this runs
    // on the segmentation thread while pool_ extracts the previous frame's corners.
    if (ccfg.chroma_gain_min > 0.0) {
        ProfTimer _pg(PV_SEG_HYST);
        ProfTimer _pg2(PV_CHR_GATE);
        const cv::Mat half = v3_chroma_new(img_bgr, strong, ccfg, seg_chroma_->pool(), 2);
        // the strong components' areas and boxes: v3_fast() from the mask's runs (runs_v2.hpp; any component that passes decides,
        // so the order does not matter), else OpenCV's label image
        // v3_gpu_comps: the records the flown hysteresis' GPU launch already made of these components (strong_comps_of; the same
        // set, so the same answer), when it made them
        cv::Mat lab, st, cen;
        thread_local MaskRuns sr;
        const bool runs = v3_fast();
        const gpu::MaskComps* const gsc = runs ? strong_comps_of(strong) : nullptr;
        int n;
        if (gsc) {
            n = gsc->n + 1;
        } else if (runs) {
            mask_runs8(strong, sr);
            n = sr.n + 1;
        } else {
            n = cv::connectedComponentsWithStats(strong, lab, st, cen, 8, CV_32S);
        }
        bool need = false;
        for (int i = 1; i < n && !need; i++) {
            const size_t c = static_cast<size_t>(i - 1);
            const gpu::CompRec* const gr = gsc ? gsc->at(i - 1) : nullptr;
            const int area = gr ? gr->area : runs ? static_cast<int>(sr.area[c]) : st.at<int>(i, cv::CC_STAT_AREA);
            if (area < 0.25 * ccfg.min_area_px) continue;
            const int x = gr ? gr->x : runs ? sr.left[c] : st.at<int>(i, cv::CC_STAT_LEFT);
            const int y = gr ? gr->y : runs ? sr.top[c] : st.at<int>(i, cv::CC_STAT_TOP);
            const int w = gr ? gr->w : runs ? sr.right[c] - sr.left[c] + 1 : st.at<int>(i, cv::CC_STAT_WIDTH);
            const int h = gr ? gr->h : runs ? sr.bottom[c] - sr.top[c] + 1 : st.at<int>(i, cv::CC_STAT_HEIGHT);
            const int g = std::max(8, std::max(w, h) / 2);
            const int x0 = std::max(0, (x - g) / 2), y0 = std::max(0, (y - g) / 2);
            const int x1 = std::min(half.cols, (x + w + g + 1) / 2), y1 = std::min(half.rows, (y + h + g + 1) / 2);
            if (x1 <= x0 || y1 <= y0) continue;
            const int got = 4 * cv::countNonZero(half(cv::Rect(x0, y0, x1 - x0, y1 - y0)));
            need = got >= ccfg.chroma_gain_min * area;
        }
        return need;
    }
    return true;
}

void PipelineV2::add_chroma_(const cv::Mat& img_bgr, const cv::Mat& strong, const cv::Mat& mask0,
                             SegmentDebug* debug, std::vector<GateCandidate>& out, bool gated, bool launched) const {
    std::vector<GateCandidate> extra;
    if (chroma_extra_(img_bgr, strong, mask0, debug, gated, launched, nullptr, extra)) chroma_merge_(out, extra);
}

bool PipelineV2::chroma_extra_(const cv::Mat& img_bgr, const cv::Mat& strong, const cv::Mat& mask0, SegmentDebug* debug,
                               bool gated, bool launched, const std::function<void(const Segmenter::CompJobs&)>* hook,
                               std::vector<GateCandidate>& extra) const {
    const ProfWall _pw(PV_W_CHROMA);
    // DET_V3_SEG_CHROMA (docs/V3_XRAY.md 5f). The flown candidates, untouched and first (each
    // carries its own mask, and the corner stage's prune / cap decisions run in candidate
    // order, so nothing about them changes), then the chroma segmentation's candidates that are
    // not identical to a flown one (bbox and area), each tagged with a kV3CHROMA trace line. The publish
    // stage (publish_v2.cpp) gives them their OWN localize filter and publishes one only where
    // no published flown v2 sighting overlaps it -- a gate the flown mask starved or broke,
    // never a second representation of one it delivered. The chroma pass reuses the flown
    // strong mask (the arm changes only the hysteresis). `debug` gets the chroma pass.
    const SegmentConfig& ccfg = seg_chroma_->cfg();
    if (!gated && !chroma_gate_(img_bgr, strong)) return false;
    // v3_gpu_comps: the chroma pixels, the hysteresis with them and the changed-only filter below in ONE GPU launch
    // (Segmenter::chroma_changed_gpu; the same bytes: three GPU calls and two CPU passes become one call); else the steps one by one
    cv::Mat gkeep;
    bool gsame = false;
    if (ccfg.chroma_changed_only && ((launched && seg_chroma_->chroma_changed_gpu_collect(strong, gkeep, gsame)) ||
                                     (!launched && seg_chroma_->chroma_changed_gpu(strong, img_bgr, mask0, gkeep, gsame)))) {
        if (gsame) return false;
        extra = seg_chroma_->segment_from_mask(img_bgr, debug, strong, gkeep, hook);
    } else if (ccfg.chroma_changed_only) {
        cv::Mat cnew;
        {
            ProfTimer _pn(PV_SEG_HYST);
            ProfTimer _pn2(PV_CHR_NEW);
            cnew = v3_chroma_new(img_bgr, strong, ccfg, seg_chroma_->pool());
        }
        // SegmentConfig::chroma_changed_only. The chroma test only ADDS weak pixels, so its mask
        // holds the flown one; where they are equal the chroma segmentation is the flown one and
        // adds nothing (every candidate identical). Otherwise only the components holding a new
        // pixel are segmented.
        cv::Mat mask1 = seg_chroma_->hysteresis_mask(strong, img_bgr, cnew);
        {
            ProfTimer _pd(PV_SEG_HYST);
            ProfTimer _pd2(PV_CHR_CC);
            // mask1 holds mask0, so equal counts are equal masks
            if (cv::countNonZero(mask1) == cv::countNonZero(mask0)) return false;
            if (v3_fast()) {
                // the components of mask1 holding a pixel mask0 lacks, from mask1's runs (runs_v2.hpp): the same set, so the same bytes
                thread_local MaskRuns mr;
                mask_runs8(mask1, mr);
                std::vector<char> hit(static_cast<size_t>(mr.n), 0);
                for (const MaskRuns::Run& r : mr.runs)
                    if (!hit[static_cast<size_t>(r.comp)] && any_zero_span(mask0, r.y, r.x0, r.x1)) hit[static_cast<size_t>(r.comp)] = 1;
                cv::Mat keep = cv::Mat::zeros(mask1.size(), CV_8U);
                for (const MaskRuns::Run& r : mr.runs)
                    if (hit[static_cast<size_t>(r.comp)]) std::memset(keep.ptr<uint8_t>(r.y) + r.x0, 255, static_cast<size_t>(r.x1 - r.x0 + 1));
                mask1 = keep;
            } else {
            cv::Mat lab;
            const int n = cv::connectedComponents(mask1, lab, 8, CV_32S);
            std::vector<unsigned char> hit(static_cast<size_t>(n), 0);
            for (int y = 0; y < mask1.rows; y++) {
                const uint8_t* a = mask1.ptr<uint8_t>(y);
                const uint8_t* b = mask0.ptr<uint8_t>(y);
                const int* l = lab.ptr<int>(y);
                for (int x = 0; x < mask1.cols; x++)
                    if (a[x] && !b[x]) hit[static_cast<size_t>(l[x])] = 1;
            }
            hit[0] = 0;
            cv::Mat keep(mask1.size(), CV_8U);
            for (int y = 0; y < mask1.rows; y++) {
                const int* l = lab.ptr<int>(y);
                uint8_t* k = keep.ptr<uint8_t>(y);
                for (int x = 0; x < mask1.cols; x++) k[x] = hit[static_cast<size_t>(l[x])] ? 255 : 0;
            }
            mask1 = keep;
            }
        }
        extra = seg_chroma_->segment_from_mask(img_bgr, debug, strong, mask1, hook);
    } else {
        extra = seg_chroma_->segment_gates(img_bgr, debug, strong, nullptr);
    }
    return true;
}

void PipelineV2::chroma_merge_(std::vector<GateCandidate>& out, const std::vector<GateCandidate>& extra) const {
    const SegmentConfig& ccfg = seg_chroma_->cfg();
    const int base = static_cast<int>(out.size());
    std::vector<int> remap(extra.size(), -1);
    int next = base;
    for (size_t i = 0; i < extra.size(); i++) {
        bool same = false;
        for (int j = 0; j < base && !same; j++) {
            const int* p = out[static_cast<size_t>(j)].bbox;
            const int* q = extra[i].bbox;
            same = p[0] == q[0] && p[1] == q[1] && p[2] == q[2] && p[3] == q[3] &&
                   out[static_cast<size_t>(j)].area_px == extra[i].area_px;   // the same pixels
        }
        // the grow gate (SegmentConfig::chroma_grow_min): a candidate on the same blob as a flown
        // one must have grown by that factor, or it is the flown candidate again
        if (!same && ccfg.chroma_grow_min > 1.0) {
            const int* q = extra[i].bbox;
            for (int j = 0; j < base && !same; j++) {
                const int* p = out[static_cast<size_t>(j)].bbox;
                const double ix = std::max(0, std::min(p[2], q[2]) - std::max(p[0], q[0]));
                const double iy = std::max(0, std::min(p[3], q[3]) - std::max(p[1], q[1]));
                const double in = ix * iy;
                const double un = double(p[2] - p[0]) * (p[3] - p[1]) + double(q[2] - q[0]) * (q[3] - q[1]) - in;
                if (un > 0 && in / un > 0.5 &&
                    extra[i].area_px < ccfg.chroma_grow_min * out[static_cast<size_t>(j)].area_px)
                    same = true;
            }
        }
        if (!same) remap[i] = next++;
    }
    for (size_t i = 0; i < extra.size(); i++) {
        if (remap[i] < 0) continue;
        GateCandidate c = extra[i];
        auto fix = [&](std::optional<int>& ix) {
            if (!ix) return;
            const int k = *ix;
            ix = (k >= 0 && k < static_cast<int>(remap.size()) && remap[static_cast<size_t>(k)] >= 0)
                     ? std::optional<int>(remap[static_cast<size_t>(k)])
                     : std::nullopt;
        };
        fix(c.split_from);
        fix(c.nested_in);
        c.trace.push_back(kV3CHROMA);
        out.push_back(std::move(c));
    }
}

std::vector<GateCorners> PipelineV2::corners_of(const cv::Mat& img_bgr,
                                                const std::vector<GateCandidate>& cands,
                                                const cv::Mat& dom_in, double t_frame,
                                                size_t first, const std::vector<GateCorners>* prior,
                                                const aigp::Upright* up) const {
    const SpeedConfig& sp = speed_;
    const ProfWall _pw(PV_W_CORNERS);
    // DET_V3_CREF_CHROMA_CANDS: a DET_V3_SEG_CHROMA candidate (segmented on chromaticity) is refined
    // on chromaticity; every other candidate, and every candidate with the arm off, on the flown one
    auto extractor_for = [&](const GateCandidate& c) -> const CornerExtractor& {
        if (cref_chroma_cands_ && corners_chroma_ &&
            std::find(c.trace.begin(), c.trace.end(), std::string(kV3CHROMA)) != c.trace.end())
            return *corners_chroma_;
        return corners_;
    };
    // One output slot per candidate, filled in candidate order whatever thread does the
    // work: the merge IS the slot index, so the result cannot depend on the thread count.
    std::vector<GateCorners> out(cands.size());
    if (prior)
        for (size_t i = 0; i < first && i < prior->size(); i++) out[i] = (*prior)[i];
    {
        ProfTimer t(PV_CORNERS);
        // `dom_in` given (the pipeline's per-frame Mat) is used as is; empty means the
        // synchronous path, where the frame's dom is this pipeline's one-frame cache and is
        // computed HERE, inside PV_CORNERS, exactly as it was before the split.
        const cv::Mat& dom = (cands.empty() || !corners_.cfg().refine)
                                 ? cv::Mat()
                                 : (dom_in.empty() ? frame_dom(img_bgr) : dom_in);
        pc_add(PC_CANDS, static_cast<double>(cands.size() - first));
        const double fx = cam_.K(0, 0);
        const double outer_m = corners_.cfg().outer_m;
        int n_extracted = 0;
        if (first == 0) last_work_.assign(cands.size(), 0);
        else last_work_.resize(cands.size(), 0);
        // Pass 1, serial and in order: the prune / cap / budget decisions (they depend on
        // the count extracted so far, so they cannot be taken in parallel), the skipped
        // candidates' placeholders, and the list of the ones to extract.
        std::vector<int> todo;
        todo.reserve(cands.size());
        // SpeedConfig::far_bearing_only: how many cheap bearing-only emits this frame has
        // already spent of far_bearing_max. The loop walks the candidates LARGEST FIRST (the
        // segmenter's order), so the cap keeps the largest ones.
        int n_far = 0;
        // the bearing-only emits already spent on slots [0, first) (union_stage): the rescued skips,
        // not the occluded far gates, which never counted against far_bearing_max
        for (size_t i = 0; i < first && i < out.size(); i++) {
            const auto& rs = out[i].reasons;
            if (rs.size() > 1 && rs[0] == kFAR_BEARING && rs[1].rfind("occluded", 0) != 0) n_far++;
        }
        int n_chroma = 0;   // DET_V3_SEG_CHROMA candidates extracted (SegmentConfig::chroma_max_candidates)
        int n_union = 0;    // DET_V3_UNION_ARMS candidates extracted (SegmentConfig::union_max_candidates)
        // The V3 x-ray arm (gate_v2_core.hpp XrConfig). With it off `xr_take` is never true and
        // nothing below it runs. With it on, an XR candidate keeps the placeholder the OFF path
        // just wrote (xr_off: restored if the acceptance gates refuse it) and is extracted in
        // pass 2 WITHOUT counting against max_candidates.
        std::vector<int> xr_todo;
        std::vector<GateCorners> xr_off;
        auto xr_take = [&](size_t i) {
            const GateCandidate& c = cands[i];
            if (!sp.xr.enable || static_cast<int>(xr_todo.size()) >= sp.xr.max_per_frame) return;
            if (c.occluded_sides == 0 && !c.nested_in.has_value()) return;
            xr_todo.push_back(static_cast<int>(i));
            xr_off.push_back(out[i]);
        };
        for (size_t i = first; i < cands.size(); i++) {
            const GateCandidate& c = cands[i];
            // OCCLUDED FAR GATE (segment_v2.cpp): a whole side of this gate is behind the
            // near frame, so a square fitted to its visible opening has an unobservable yaw.
            // What the camera really saw is a direction to a gate, and that is what is
            // published -- unconditionally, not behind SpeedConfig::far_bearing_only, because
            // this is not a speed trade but the truth of the measurement.
            if (c.occluded_sides != 0) {
                GateCorners& gc = out[i];
                gc.centre_uv = candidate_centre(c);
                gc.reasons.push_back(kFAR_BEARING);
                gc.reasons.push_back("occluded: a side of this gate is behind the near frame; "
                                     "its yaw is unobservable, so no pose is published");
                gc.cand = c;
                xr_take(i);
                continue;
            }
            std::string skip;
            // DET_V3_SEG_CHROMA's added candidates (kV3CHROMA, after every flown one): outside the
            // candidate cap and the CPU budget and not counted in n_extracted, so no flown
            // decision can depend on them; the size prunes still apply.
            const bool v3u = !seg_union_.empty() &&
                             std::find(c.trace.begin(), c.trace.end(), std::string(kV3UNION)) != c.trace.end();
            // a union arm's candidate is outside the flown cap and budget exactly as a chroma one is
            const bool v3c = v3u || std::find(c.trace.begin(), c.trace.end(), std::string(kV3CHROMA)) != c.trace.end();
            // Whether THIS skip is one a bearing-only emit may rescue: the range prune and
            // the area cap only. A sliver is a bearing to nothing and a spent CPU budget must
            // not buy more work (gate_v2_core.hpp SpeedConfig::far_bearing_only).
            bool far_ok = false;
            const double side = c.est_outer_side_px;
            // A WHOLE blob inside the classical detector's own publish range is exempt from
            // both the range prune and the candidate cap: the corner stage answers it with
            // v1's contour quad and v1's 4-point fit, so admitting it costs v1's POISON, not
            // v2's far-gate POISON (gate_v2_core.hpp SpeedConfig::whole_blob_max_range_m).
            const bool whole_exempt =
                sp.whole_blob_max_range_m > 0.0 && side > 0.0 &&
                fx * outer_m / side <= sp.whole_blob_max_range_m &&
                blob_is_whole(c, corners_.cfg().complete_free_boundary_min);
            if (sp.prune_min_est_side_px > 0.0 && side < sp.prune_min_est_side_px) {
                skip = fmt("prune: est_side=%.0fpx<%.0f -> corners not extracted (the verdict "
                           "rejects it as a sliver whatever they are)",
                           side, sp.prune_min_est_side_px);
            } else if (!whole_exempt && !c.stacked_half && sp.prune_max_range_m > 0.0 &&
                       side > 0.0 && fx * outer_m / side > sp.prune_max_range_m) {
                // (a stacked half is exempt here for the same reason as at the cap below:
                //  the two halves are ONE object at ONE range that the segmenter has already
                //  identified, and the prune reads each half's size separately. On 0134 f1530
                //  that put the two sides of the same pair either side of the 25 m line --
                //  68 px -> 25.4 m pruned, 77 px -> 22.3 m extracted -- and publishing HALF a
                //  pair is the mis-association this split exists to prevent. Nothing ranged
                //  escapes by it: the 20 m publish bound still demotes whatever comes back.)
                skip = fmt("prune: size-implied range %.0f m > %.0f -> corners not extracted",
                           fx * outer_m / side, sp.prune_max_range_m);
                far_ok = true;
            } else if (v3u && union_max_ > 0 && n_union >= union_max_) {
                skip = fmt("v3-union: %d union candidates already extracted this frame (cap %d, "
                           "largest first) -> corners not extracted", n_union, union_max_);
            } else if (v3c && !v3u && chroma_max_ > 0 && n_chroma >= chroma_max_) {
                skip = fmt("v3-chroma: %d chroma candidates already extracted this frame (cap %d, "
                           "largest first) -> corners not extracted", n_chroma, chroma_max_);
            } else if (!v3c && !whole_exempt && !c.stacked_half && sp.max_candidates > 0 &&
                       n_extracted >= sp.max_candidates) {
                // (a stacked half is exempt: gate_v2_core.hpp GateCandidate::stacked_half --
                //  the pair is ONE object the segmenter has already identified, and it may not
                //  cost the frame two of its cap slots)
                skip = fmt("budget: %d candidates already extracted this frame (cap %d, largest "
                           "first) -> corners not extracted",
                           n_extracted, sp.max_candidates);
                far_ok = true;
            } else if (!v3c && sp.detect_budget_ms > 0.0) {
                // Serial: this thread's CPU time as the candidates are extracted one by one.
                // Parallel (threads > 1): the candidates are not yet extracted when this is
                // decided, so the budget is measured against the segmentation only and a
                // spent budget skips the whole frame's corners (SpeedConfig::threads).
                const double spent_ms = (prof_clock() - t_frame) * 1e3;
                if (spent_ms > sp.detect_budget_ms)
                    skip = fmt("budget: %.1f ms of this frame's %.1f ms CPU budget spent before "
                               "candidate %d of %d -> corners not extracted",
                               spent_ms, sp.detect_budget_ms, static_cast<int>(i) + 1,
                               static_cast<int>(cands.size()));
            }
            if (!skip.empty()) {
                pc_add(PC_PRUNED, 1);
                GateCorners& gc = out[i];       // uv8 NaN, vis8 0, src8 "none", no pose
                // The bearing-only rescue. The corners stay absent -- that is the whole point,
                // it is what makes this cheap -- and so does the pose; what the candidate
                // gains is a CENTRE, which is a bearing the estimator can fuse against the
                // map with an uninformative range (map_fusion's bearing_only branch). The tag
                // goes FIRST so every stage after this can find it in O(1).
                if (sp.far_bearing_only && far_ok && n_far < sp.far_bearing_max) {
                    n_far++;
                    pc_add(PC_FARBEAR, 1);
                    gc.centre_uv = candidate_centre(c);
                    gc.reasons.push_back(kFAR_BEARING);
                    gc.reasons.push_back(skip);
                    gc.cand = c;
                    if (far_ok) xr_take(i);
                    continue;
                }
                gc.reasons.push_back(skip);
                gc.reasons.push_back("result: 0 corner(s), 0 confirmed, pose no, trusted False");
                gc.cand = c;
                // the x-ray arm rescues the range prune and the area cap only, as
                // far_bearing_only does: never the sliver cut, never a spent CPU budget
                if (far_ok) xr_take(i);
                continue;
            }
            pc_add(PC_EXTRACTED, 1);
            if (!v3c) n_extracted++;
            else if (v3u) n_union++;
            else n_chroma++;
            todo.push_back(static_cast<int>(i));
            if (pool_->threads() == 1 && sp.detect_budget_ms > 0.0) {
                // The serial budget semantics: extract NOW, so the next decision sees the
                // CPU time this candidate cost.
                const double solves0 = pcount[PC_SOLVEPNP];
                out[i] = extractor_for(c).extract_corners(img_bgr, c, dom, up);
                last_work_[i] = static_cast<int>(pcount[PC_SOLVEPNP] - solves0);
                todo.pop_back();
            }
        }
        // Pass 2: the extractions, independent of one another (each builds its own
        // RefineCtx / memo and writes only its slot); the pool's caller participates, and
        // with 1 thread this is the plain in-order loop.
        std::vector<double> cw(prof_on ? todo.size() : 0, 0.0);   // each extraction's wall (PV_W_CORMAX: the longest)
        // (2026-11-21) handed to the pool biggest bbox first: the candidates are in area order per pass, but a chroma
        // candidate (after every flown one) can be as big as the biggest flown one, and started last it was the stage's tail.
        // Only the order the extractions START in changes; each writes its own slot.
        std::vector<int> by_size(todo.size());
        for (size_t k = 0; k < todo.size(); k++) by_size[k] = static_cast<int>(k);
        const auto bbox_area = [&](int k) {
            const int* b = cands[static_cast<size_t>(todo[static_cast<size_t>(k)])].bbox;
            return static_cast<long>(b[2] - b[0]) * static_cast<long>(b[3] - b[1]);
        };
        std::stable_sort(by_size.begin(), by_size.end(), [&](int a, int b) { return bbox_area(a) > bbox_area(b); });
        // (2026-11-21, v3_gpu_refine) the corners every candidate's quad ranking may ask its edge refiner for, planned on the pool
        // (CornerExtractor::plan_refine) and measured on the GPU for the whole frame in ONE call before the extractions; an
        // extraction then finishes each one it asks for from the GPU's passes (a line fit) instead of measuring it. The same
        // corners: a plan the GPU did not measure is dropped and the CPU measures, as before.
        std::vector<RefinePlanPtr> plans;
        if (!todo.empty() && v3_gpu_refine()) {
            plans.resize(todo.size());
            pool_->run(static_cast<int>(todo.size()), [&](int kk) {
                const int k = by_size[static_cast<size_t>(kk)];
                const GateCandidate& c = cands[static_cast<size_t>(todo[static_cast<size_t>(k)])];
                ProfTimer _pp(PV_COR_PLAN);
                plans[static_cast<size_t>(k)] = extractor_for(c).plan_refine(img_bgr, c);
            });
            std::vector<cx::RefinePlan*> ps(plans.size());
            for (size_t k = 0; k < plans.size(); k++) ps[k] = plans[k].get();
            const ProfWall _pg(PV_W_CORGPU);
            if (!CornerExtractor::measure_plans(img_bgr, ps)) plans.clear();
        }
        pool_->run(static_cast<int>(todo.size()), [&](int kk) {
            const int k = by_size[static_cast<size_t>(kk)];
            const int i = todo[static_cast<size_t>(k)];
            const double solves0 = pcount[PC_SOLVEPNP];   // this thread's own counter
            const auto t0 = std::chrono::steady_clock::now();
            out[static_cast<size_t>(i)] = extractor_for(cands[static_cast<size_t>(i)]).extract_corners(
                img_bgr, cands[static_cast<size_t>(i)], dom, up, plans.empty() ? nullptr : plans[static_cast<size_t>(k)].get());
            if (!cw.empty()) cw[static_cast<size_t>(k)] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            last_work_[static_cast<size_t>(i)] = static_cast<int>(pcount[PC_SOLVEPNP] - solves0);
        });
        if (!cw.empty()) prof[PV_W_CORMAX] += *std::max_element(cw.begin(), cw.end());
        // The x-ray arm's extractions (empty with it off): the same extractor, one slot each,
        // then the kXRAY tag FIRST and a centre; with the gates on, a candidate they refuse
        // gets the OFF path's placeholder back, so it publishes exactly as it did before.
        if (!xr_todo.empty()) {
            pool_->run(static_cast<int>(xr_todo.size()), [&](int k) {
                const int i = xr_todo[static_cast<size_t>(k)];
                out[static_cast<size_t>(i)] = corners_.extract_corners(img_bgr, cands[static_cast<size_t>(i)], dom, up);
            });
            for (size_t k = 0; k < xr_todo.size(); k++) {
                const size_t i = static_cast<size_t>(xr_todo[k]);
                const GateCandidate& c = cands[i];
                GateCorners& gc = out[i];
                std::vector<std::string> rs;
                rs.push_back(kXRAY);
                rs.push_back(c.occluded_sides != 0
                                 ? "xray: occluded far gate (a side behind the near frame), bearing-only"
                                 : "xray: nested far gate kept out of the extractor by the range prune "
                                   "or the area cap, bearing-only");
                for (const std::string& r : gc.reasons) rs.push_back(r);
                gc.reasons.swap(rs);
                gc.centre_uv = candidate_centre(c);
                if (sp.xr.gates) {
                    cv::Rect encl;
                    const int p = xr_enclosing(cands, i, encl);
                    const cv::Mat none;
                    const XrEval e = xr_evaluate(gc, c, encl, p >= 0 ? cands[static_cast<size_t>(p)].mask : none,
                                                 sp.xr);
                    if (e.gate1 && e.gate2) {
                        gc.centre_uv = e.centre;
                        gc.reasons.push_back(e.why);
                    } else {
                        gc = xr_off[k];
                        gc.reasons.push_back(e.why);
                    }
                }
            }
        }
    }
    return out;
}

std::vector<std::pair<bool, std::string>> PipelineV2::localize(int frame_idx,
                                                               const std::vector<GateCorners>& gcs,
                                                               const std::vector<Verdict>& verdicts,
                                                               const cv::Mat& img_bgr) {
    ProfTimer t(PV_FILTER);
    std::vector<std::string> labels;
    labels.reserve(verdicts.size());
    for (size_t i = 0; i < verdicts.size(); i++) labels.push_back(verdicts[i].label);
    // py: fx comes from the caller's K (gate_localize_filter_v2 takes it as an argument;
    // v2_quicklook passes K[0, 0]).
    return filter_.update(frame_idx, gcs, labels, cam_.K(0, 0), img_bgr, judge_,
                          frame_dom(img_bgr));
}

}  // namespace gv2
