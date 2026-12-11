// frame_driver.cpp -- see frame_driver.hpp.
#include "frame_driver.hpp"
#include "exposure_norm.hpp"

#include <chrono>
#include <condition_variable>
#include <cstring>
#include <cmath>
#include <exception>
#include <functional>
#include <limits>
#include <mutex>
#include <thread>

#include "../detector/npcompat.hpp"
#include "corners_pose.hpp"
#include "cuda/lane_cuda.hpp"
#include "cuda/mask_cuda.hpp"
#include "rolling_shutter.hpp"
#include "stack_stage.hpp"

namespace gv2 {

namespace {

// DET_V3_WARM_FALLBACK never takes these rows from the recoloured frame: both fit the ring's outer edge, which the
// recolouring moves outward (gate_detector.WARM_OUTER_METHODS; docs/V3_EXPOSURE.md section 7)
bool warm_outer_method(const std::string& m) { return m == "hsv+solvepnp" || m == "v2+pnp+trusted+outer"; }

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

std::unique_ptr<PipelineV2> pipeline(const V2CoreConfig& c, int w, int h) {
    return std::make_unique<PipelineV2>(Cam(c.K, c.dist, w, h), c.mask, c.segment, c.corners, c.verdict, c.localize,
                                        c.speed);
}

// NativeGateDetector._obs / _partial_obs, then Sighting.from_observation
SightingOut classical_sighting(const ClassicalObs& c, const std::vector<gn::DetOut>& dets) {
    SightingOut s;
    if (c.det >= 0) {
        const gn::Obs& o = c.obs;
        for (int i = 0; i < 3; i++) s.pos[i] = o.pos[i];
        s.has_normal = o.has_normal;
        for (int i = 0; i < 3; i++) s.normal[i] = o.normal[i];
        s.range_trusted = o.range_trusted;
        s.has_sigma = o.has_sigma && std::isfinite(o.range_sigma);
        s.range_sigma = o.range_sigma;
        s.reproj_px = o.has_reproj ? o.reproj : std::numeric_limits<double>::quiet_NaN();
        s.area_px = dets[static_cast<size_t>(c.det)].area;
        s.method = o.method;
        s.opening_center = o.opening_center;
    } else {
        for (int i = 0; i < 3; i++) s.pos[i] = c.p_pos[i];
        s.has_normal = true;
        for (int i = 0; i < 3; i++) s.normal[i] = c.p_normal[i];
        s.range_trusted = true;
        s.has_sigma = std::isfinite(c.p_sigma);
        s.range_sigma = c.p_sigma;
        s.reproj_px = c.p_rms;
        // DET_V3_PARTIAL_DIM: the ring is a blob of the widened mask, not one of the frame's detections
        // (ring -1, its area on the obs; gate_native._partial_obs)
        s.area_px = c.ring >= 0 ? dets[static_cast<size_t>(c.ring)].area : c.area_px;
        s.method = "hsv+partial";
        s.opening_center = true;
    }
    for (int i = 0; i < 4; i++) s.bbox[i] = c.bbox[i];
    if (c.normal_dropped) {              // the merge's demotion: bearing only, no normal
        s.range_trusted = false;
        s.has_normal = false;
    }
    return s;
}

SightingOut v2_sighting_local(const V2Obs& o) {
    SightingOut s;
    for (int i = 0; i < 3; i++) s.pos[i] = o.pos[i];
    s.has_normal = o.has_normal;
    for (int i = 0; i < 3; i++) s.normal[i] = o.normal[i];
    s.range_trusted = o.range_trusted;
    s.has_sigma = o.has_sigma && std::isfinite(o.range_sigma);
    s.range_sigma = o.range_sigma;
    s.reproj_px = o.has_reproj ? o.reproj : std::numeric_limits<double>::quiet_NaN();
    s.area_px = o.area_px;
    s.method = o.method;
    s.opening_center = o.opening_center;
    for (int i = 0; i < 4; i++) s.bbox[i] = o.bbox[i];
    s.verdict = o.verdict;
    if (o.verdict_reason) s.verdict_reason = *o.verdict_reason;
    s.frees_frame = o.verdict_reason && *o.verdict_reason == "ext_bg_behind";
    s.pose_trusted = o.pose_trusted;
    return s;
}

bool ends_with(const std::string& s, const char* t) {
    const size_t n = std::strlen(t);
    return s.size() >= n && s.compare(s.size() - n, n, t) == 0;
}

// rolling_shutter.body_to_cv with cos/sin of the tilt already taken (gn::Config's tilt_ct/st are
// math.cos/sin(CAMERA_TILT), the values the Python computes)
cv::Vec3d body_to_cv_cs(const cv::Vec3d& b, double ct, double st) {
    const double mx = ct * b[0] - st * b[2], my = b[1], mz = st * b[0] + ct * b[2];
    return cv::Vec3d(my, mz, mx);
}

// gate_detector._camera_to_body(_cv_cam_to_module_cam(v)), with the lever arm when `pos`
cv::Vec3d cv_to_body(const cv::Vec3d& q, const gn::Config& cc, bool pos) {
    const double x = q[2], y = q[0], z = q[1];
    cv::Vec3d b(cc.tilt_ct * x + cc.tilt_st * z, y, -cc.tilt_st * x + cc.tilt_ct * z);
    if (pos && cc.cam_offset_active)
        for (int i = 0; i < 3; i++) b[i] = b[i] + cc.cam_off[i];
    return b;
}

// gate_detector.rs_correct_observations over the driver's sightings, then _far_bound (the frame is
// V1pV2, never classical). Each sighting's corners and pose come from the frame result it was made of.
void rs_apply(std::vector<SightingOut>& out, const FrameResult& r, const std::vector<GateCorners>& gcs,
              const DriverConfig& cfg, int w, int h, const MotionHint& hint, const FrameConfig& fc) {
    const gn::Config& cc = cfg.classical;
    const Cam cam(cfg.detect.K, cfg.detect.dist, w, h);
    const cv::Vec3d lever = cc.cam_offset_active ? cv::Vec3d(cc.cam_off[0], cc.cam_off[1], cc.cam_off[2])
                                                 : cv::Vec3d(0.0, 0.0, 0.0);
    const cv::Vec3d wb(hint.omega_body[0], hint.omega_body[1], hint.omega_body[2]);
    const cv::Vec3d vb(hint.v_body[0], hint.v_body[1], hint.v_body[2]);
    // py camera_motion
    const cv::Vec3d vc(vb[0] + (wb[1] * lever[2] - wb[2] * lever[1]), vb[1] + (wb[2] * lever[0] - wb[0] * lever[2]),
                       vb[2] + (wb[0] * lever[1] - wb[1] * lever[0]));
    const cv::Vec3d w_cv = body_to_cv_cs(wb, cc.tilt_ct, cc.tilt_st), v_cv = body_to_cv_cs(vc, cc.tilt_ct, cc.tilt_st);
    const double R = cfg.rs_readout_s;
    std::vector<double> rng(out.size(), std::numeric_limits<double>::quiet_NaN());
    int moved = 0;
    for (size_t k = 0; k < out.size(); k++) {
        SightingOut& s = out[k];
        const std::pair<int, int>& e = r.out[k];
        double r_old;
        bool has_center = false;
        cv::Point2d center(0.0, 0.0);
        bool posed = false;
        std::vector<cv::Point3d> obj;
        Pts2d uv;
        cv::Vec3d rv, tv;
        if (e.first == 0) {
            const ClassicalObs& c = r.first[static_cast<size_t>(e.second)];
            r_old = c.range_m;
            if (c.det >= 0) {
                const gn::Obs& o = c.obs;
                has_center = o.has_center;
                center = cv::Point2d(o.center[0], o.center[1]);
                // py _rs_pose_of, v1: its 4 corners on the outer (inner) square, the IPPE twin whose normal is the obs's
                if (o.has_corners && ends_with(o.method, "+solvepnp") && o.method.find("+pnp8") == std::string::npos) {
                    const double size = o.method.find("+inner-solvepnp") != std::string::npos ? cc.inner_size : cc.outer_size;
                    cv::Point2d q4[4];
                    bool fin = true;
                    for (int i = 0; i < 4; i++) {
                        q4[i] = cv::Point2d(o.corners[2 * i], o.corners[2 * i + 1]);
                        fin = fin && std::isfinite(q4[i].x) && std::isfinite(q4[i].y);
                    }
                    const std::vector<SubsetSolution> sols = fin ? pose::solve_square(q4, size, cam)
                                                                 : std::vector<SubsetSolution>();
                    if (!sols.empty()) {
                        size_t best = 0;
                        if (s.has_normal && sols.size() > 1) {
                            const cv::Vec3d n_cv = body_to_cv_cs(cv::Vec3d(s.normal[0], s.normal[1], s.normal[2]),
                                                                 cc.tilt_ct, cc.tilt_st);
                            double bd = -std::numeric_limits<double>::infinity();
                            for (size_t j = 0; j < sols.size(); j++) {
                                const cv::Vec3d& nc = sols[j].normal_cam;
                                const double d = (nc[0] * n_cv[0] + nc[1] * n_cv[1]) + nc[2] * n_cv[2];
                                if (d > bd) {
                                    bd = d;
                                    best = j;
                                }
                            }
                        }
                        obj = pose::obj_square(size);
                        uv.assign(q4, q4 + 4);
                        rv = sols[best].rvec;
                        tv = sols[best].tvec;
                        posed = true;
                    }
                }
            } else {
                has_center = true;
                center = cv::Point2d(c.p_center[0], c.p_center[1]);
            }
        } else {
            const V2Obs& o = r.v2.all[static_cast<size_t>(e.second)];
            r_old = o.range_m;
            has_center = o.has_center;
            center = cv::Point2d(o.center[0], o.center[1]);
            const GateCorners& g = gcs[o.gc];
            if (g.pose && o.method.compare(0, 6, "v2+pnp") == 0) {
                const std::vector<cv::Point3d> o8 = pose::obj_gate8(cfg.detect.corners.inner_m, cfg.detect.corners.outer_m);
                bool fin = true;
                for (int i = 0; i < 8; i++) {
                    if (!g.pose->used_mask[static_cast<size_t>(i)]) continue;
                    obj.push_back(o8[static_cast<size_t>(i)]);
                    const cv::Point2f& q = g.uv8[static_cast<size_t>(i)];
                    uv.emplace_back(static_cast<double>(q.x), static_cast<double>(q.y));
                    fin = fin && std::isfinite(q.x) && std::isfinite(q.y);
                }
                if (obj.size() >= 4 && fin) {
                    rv = g.pose->rvec;
                    tv = g.pose->tvec;
                    posed = true;
                }
            }
        }
        const cv::Vec3d pb(s.pos[0], s.pos[1], s.pos[2]);
        if (!std::isfinite(pb[0]) || !std::isfinite(pb[1]) || !std::isfinite(pb[2])) continue;
        const cv::Vec3d p_cv = body_to_cv_cs(cv::Vec3d(pb[0] - lever[0], pb[1] - lever[1], pb[2] - lever[2]),
                                             cc.tilt_ct, cc.tilt_st);
        const bool has_n = s.has_normal;
        const cv::Vec3d n_cv = has_n ? body_to_cv_cs(cv::Vec3d(s.normal[0], s.normal[1], s.normal[2]), cc.tilt_ct,
                                                     cc.tilt_st)
                                     : cv::Vec3d(0.0, 0.0, 0.0);
        cv::Vec3d q, n_new;
        if (posed) {
            cv::Matx33d Rd;
            cv::Vec3d td;
            rs::pose_delta(obj, uv, rv, tv, cam, w_cv, v_cv, R, 2, Rd, td);
            q = rs::apply_rigid(Rd, td, p_cv, true);
            if (has_n) n_new = rs::apply_rigid(Rd, td, n_cv, false);
        } else {
            cv::Matx33d dR;
            rs::point_motion(p_cv, has_center, center, cam, w_cv, v_cv, R, dR, q);
            if (has_n) n_new = rs::apply_rigid(dR, cv::Vec3d(), n_cv, false);
        }
        const cv::Vec3d pos = cv_to_body(q, cc, true);
        const double qm[3] = {q[2], q[0], q[1]};
        const double pa[3] = {pos[0], pos[1], pos[2]};
        const double r_new = posed ? npc::norm3(pa) : npc::norm3(qm);
        for (int i = 0; i < 3; i++) s.pos[i] = pos[i];
        if (has_n) {
            const cv::Vec3d nb = cv_to_body(n_new, cc, false);
            for (int i = 0; i < 3; i++) s.normal[i] = nb[i];
        }
        if (r_old == r_old && r_old > 0.0) {
            if (s.has_sigma) s.range_sigma = s.range_sigma * (r_new / r_old);
            rng[k] = r_new;
        } else {
            rng[k] = r_old;
        }
        moved++;
    }
    if (!moved) return;
    // py GateDetector._far_bound, again, on the corrected ranges (the frame's first pass ran inside it)
    for (size_t k = 0; k < out.size(); k++) {
        SightingOut& s = out[k];
        if (!s.range_trusted) continue;
        double rr = rng[k];
        if (rr != rr) {                                  // not moved: its range is the frame's own
            const std::pair<int, int>& e = r.out[k];
            rr = e.first == 0 ? r.first[static_cast<size_t>(e.second)].range_m : r.v2.all[static_cast<size_t>(e.second)].range_m;
        }
        if (rr != rr || rr <= fc.far_publish_max_range_m) continue;
        s.range_trusted = false;
        s.has_normal = false;
    }
}

// --gate-map-pose-cov: pose_uncertainty.PoseUncertainty.for_observation on each published sighting, from the corners of the
// observation it was made of and its FINAL pose (after the rolling-shutter move and the far bound), as the worker does in
// Sighting.from_observation
void annotate(const pc::Annotator& an, const FrameResult& r, std::vector<SightingOut>& out) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (size_t k = 0; k < out.size(); k++) {
        SightingOut& s = out[k];
        pc::Input in;
        in.method = s.method;
        in.range_trusted = s.range_trusted;
        in.has_normal = s.has_normal;
        for (int i = 0; i < 3; i++) {
            in.pos[i] = s.pos[i];
            in.normal[i] = s.normal[i];
        }
        in.reproj_px = s.reproj_px;
        in.area_px = s.area_px;
        const std::pair<int, int>& e = r.out[k];
        if (e.first == 0) {
            const ClassicalObs& c = r.first[static_cast<size_t>(e.second)];
            if (c.det >= 0) {
                if (c.obs.has_corners) {
                    in.has_c4 = true;
                    for (int i = 0; i < 8; i++) in.c4[i] = c.obs.corners[i];
                }
            } else if (std::isfinite(c.p_cond_sigma)) {
                in.has_partial_sigma = true;
                in.partial_sigma = c.p_cond_sigma;
            }
        } else {
            const V2Obs& o = r.v2.all[static_cast<size_t>(e.second)];
            in.has_uv8 = true;
            for (int i = 0; i < 16; i++) in.uv8[i] = static_cast<double>(o.uv8[i]);
            if (o.has_corners) {
                in.has_c4 = true;
                for (int i = 0; i < 8; i++) in.c4[i] = o.corners[i];
            }
        }
        (void)nan;
        const pc::Output o = an.annotate(in);
        if (!o.ok) continue;
        s.has_cov = true;
        for (int i = 0; i < 9; i++) s.cov[i] = o.cov[i];
        s.normal_sigma = o.normal_sigma;      // NaN for a bearing: the node sends it as none
    }
}

}  // namespace

SightingOut v2_sighting_out(const V2Obs& o) { return v2_sighting_local(o); }

// One persistent worker thread that runs one job at a time (DriverConfig::classical_thread): submit() hands it the job,
// wait() blocks until it is done and rethrows what it threw.
class Lane {
public:
    Lane() : th_([this] { loop(); }) {}
    ~Lane() {
        {
            std::lock_guard<std::mutex> lk(m_);
            quit_ = true;
        }
        cv_.notify_all();
        th_.join();
    }
    void submit(std::function<void()> job) {
        {
            std::lock_guard<std::mutex> lk(m_);
            job_ = std::move(job);
            done_ = false;
            err_ = nullptr;
        }
        cv_.notify_all();
    }
    void wait() {
        std::unique_lock<std::mutex> lk(m_);
        cv_done_.wait(lk, [this] { return done_; });
        if (err_) std::rethrow_exception(err_);
    }

private:
    void loop() {
        for (;;) {
            std::function<void()> job;
            {
                std::unique_lock<std::mutex> lk(m_);
                cv_.wait(lk, [this] { return quit_ || job_; });
                if (quit_) return;
                job.swap(job_);
            }
            std::exception_ptr e;
            try {
                job();
            } catch (...) {
                e = std::current_exception();
            }
            {
                std::lock_guard<std::mutex> lk(m_);
                err_ = e;
                done_ = true;
            }
            cv_done_.notify_all();
        }
    }
    std::mutex m_;
    std::condition_variable cv_, cv_done_;
    std::function<void()> job_;
    bool done_ = true, quit_ = false;
    std::exception_ptr err_;
    std::thread th_;
};

struct FrameDriver::Cores {
    int w = 0, h = 0;
    std::unique_ptr<PipelineV2> detect, judge, filter;
    std::unique_ptr<FrameV1pV2> frame;
    std::unique_ptr<Lane> lane;           // DriverConfig::classical_thread
};

FrameDriver::FrameDriver(DriverConfig cfg) : cfg_(std::move(cfg)) {
    set_dense_gpu(cfg_.gpu && cfg_.v3_cuda);
    set_v3_fast(cfg_.gpu && cfg_.v3_cuda);
    // v3_cuda on runs V3's GPU stages or nothing (Neel 2026-11-17): a stub build or no device refuses the driver here, for every
    // user (vision_node, the benches, the tools), instead of the CPU running quietly in their place
    if (cfg_.gpu && cfg_.v3_cuda) {
        const std::string e = v3_cuda_startup_error(true);
        if (!e.empty()) throw std::runtime_error("FrameDriver: " + e);
    }
    if (cfg_.pose_cov) annot_ = std::make_unique<pc::Annotator>(*cfg_.pose_cov);
    if (cfg_.frame.warm_fallback) {
        DriverConfig w = cfg_;
        w.frame.warm_fallback = false;
        warm_ = std::make_unique<FrameDriver>(std::move(w));
    }
}
FrameDriver::~FrameDriver() = default;

void FrameDriver::build(int w, int h) {
    c_ = std::make_unique<Cores>();
    c_->w = w;
    c_->h = h;
    c_->detect = pipeline(cfg_.detect, w, h);
    if (!cfg_.judge_shares_detect) c_->judge = pipeline(cfg_.judge, w, h);
    c_->filter = pipeline(cfg_.filter, w, h);
    c_->frame = std::make_unique<FrameV1pV2>(cfg_.frame, cfg_.classical, cfg_.publish, *c_->filter);
    c_->frame->set_pool(&c_->detect->pool());
    if (cfg_.classical_thread) c_->lane = std::make_unique<Lane>();
    c_->frame->set_classical_prof(classical_prof_);
}

void FrameDriver::set_classical_prof(bool on) {
    classical_prof_ = on;
    if (c_) c_->frame->set_classical_prof(on);
}
const double* FrameDriver::classical_prof() const { return c_ ? c_->frame->classical().prof : nullptr; }

int FrameDriver::filter_k() const { return c_ ? c_->frame->filter_k() : 0; }
int FrameDriver::threads() const { return c_ ? c_->detect->threads() : 0; }

void FrameDriver::set_deadline(const aigp::dl::Deadline& d) {
    deadline_ = d;
    if (warm_) warm_->set_deadline(d);
}

DriverFrame FrameDriver::frame(const cv::Mat& img_in, const MotionHint* hint, const aigp::Upright* up,
                               const aigp::Upright* up_level) {
    if (img_in.empty() || img_in.type() != CV_8UC3) throw std::invalid_argument("FrameDriver: an HxWx3 uint8 BGR image");
    // A CUDA failure mid-run retires the GPU module (mask_cuda / lane_cuda: available() turns false for the process), and the
    // stages then run on the CPU. Build and start-up refuse a missing GPU outright (the constructor above, vision_node, the
    // launch); mid-flight the frame is kept (losing V3 is worse than a slower frame): it is counted and flagged in the
    // DriverFrame (gpu_error, gpu_errors, gpu_run, gpu_error_msg) and vision_node logs it as an ERROR, rate-limited, with
    // "V3 running on CPU" once errors keep coming. No mode switch. kAbortOnGpuFailure (one line) makes it an abort instead.
    constexpr bool kAbortOnGpuFailure = false;
    std::string gpu_err;
    if (cfg_.gpu && cfg_.v3_cuda && !(gpu::available() && gpu::lane_available())) {
        gpu_err = std::string("V3's GPU stages stopped working: ") + gpu::status() + "; " + gpu::lane_status();
        if (kAbortOnGpuFailure) throw std::runtime_error("FrameDriver: v3_cuda is on but " + gpu_err);
        gpu_errors_++;
        gpu_run_++;
    } else {
        gpu_run_ = 0;
    }
    // DET_V3_EXPOSURE_NORM: every stage below reads the scaled frame (the input itself when the gain is 1)
    cv::Mat img_n;
    ExposureNormConfig ec;
    ec.on = cfg_.frame.expo_norm;
    ec.local = cfg_.frame.expo_norm_local;
    ec.ref = cfg_.frame.expo_norm_ref;
    ec.sigma_px = cfg_.frame.expo_norm_sigma_px;
    ec.above = cfg_.frame.expo_norm_above;
    ec.stride = cfg_.frame.expo_norm_stride;
    ec.below = cfg_.frame.expo_norm_below;
    const double te = now_ms();
    // the local map's peak when the normalisation computed it: the warm fallback's trigger (the same map, the same sigma)
    // reuses it instead of computing the map again
    double expo_peak = -1.0;
    const double expo_gain = exposure_normalise(img_in, ec, img_n, &expo_peak);
    const double expo_ms = now_ms() - te;
    const cv::Mat& img = img_n;
    // v3_cuda: the frame (as normalised) bound for the call, so its image crosses to the GPU once for every GPU stage
    // below (cuda/mask_cuda.hpp bind_frame); img_n is not written again before frame() returns
    const gpu::FrameBind gpu_frame(img, cfg_.gpu && cfg_.v3_cuda);
    // the cores at the first frame, for its size; a size change is a new stream
    if (!c_ || c_->w != img.cols || c_->h != img.rows) build(img.cols, img.rows);
    c_->frame->set_level(up_level);        // DET_V3_PARTIAL_LEVEL_MAX_TILT_DEG (before the lane takes the classical stage)
    c_->frame->set_deadline(deadline_);    // frame_deadline_ms: the classical observe loop's cut (before the lane takes the stage)
    DriverFrame out;
    out.gpu_error = !gpu_err.empty();
    out.gpu_errors = gpu_errors_;
    out.gpu_run = gpu_run_;
    out.gpu_error_msg = gpu_err;
    out.expo_gain = expo_gain;
    out.expo_ms = expo_ms;
    const double t0 = now_ms();
    // GateDetector._v2_detect: the strong mask the frame was segmented with comes back
    cv::Mat strong;
    std::vector<GateCorners> gcs;
    // DriverConfig::classical_thread: the strong mask first (the segmenter's own RedMask, so the same mask), then the
    // classical stage on the lane while v2 segments, extracts and judges on this thread; joined before the merge. The
    // detect budget's CPU clock starts before the mask, as when the segmenter computes it.
    FrameResult cls;
    Lane* lane = c_->lane.get();
    double t_cpu = 0.0;
    if (lane) {
        t_cpu = prof_clock();
        strong = c_->detect->strong_mask(img);
        lane->submit([&] { cls = c_->frame->classical_part(img, strong, cfg_.inst, up); });
    }
    std::vector<V2Verdict> verdicts;
    try {
        gcs = lane ? c_->detect->detect_gates_v2_from(img, strong, nullptr, up, t_cpu)
                   : c_->detect->detect_gates_v2(img, nullptr, cv::Mat(), &strong, up);
        out.n_candidates = gcs.size();
        out.detect_ms = now_ms() - t0;
        // gate_detector._v2_judge: (label, score, the first reason)
        if (!gcs.empty()) {
            const std::vector<Verdict> vs = (c_->judge ? *c_->judge : *c_->detect).judge_all(gcs, img);
            verdicts.reserve(gcs.size());
            for (size_t i = 0; i < gcs.size(); i++) {
                V2Verdict v;
                if (i < vs.size()) {
                    v.label = vs[i].label;
                    v.score = vs[i].score;
                    if (!vs[i].reasons.empty()) v.reason = vs[i].reasons[0];
                } else {
                    v.label = "gate";
                    v.score = std::numeric_limits<double>::quiet_NaN();
                }
                verdicts.push_back(std::move(v));
            }
        }
    } catch (...) {
        if (lane) {                        // the lane reads this frame's picture and mask: let it finish first
            try {
                lane->wait();
            } catch (...) {
            }
        }
        throw;
    }
    const double tj = now_ms();
    out.judge_ms = tj - t0 - out.detect_ms;
    // what is left of the observe budget: the Python's clock starts before the detection
    double budget = cfg_.v2_observe_budget_ms;
    if (budget > 0.0) budget = std::max(budget - (now_ms() - t0), 1e-9);
    budget = deadline_.cap_budget_ms(budget, aigp::dl::clk::now());   // frame_deadline_ms: no later than the frame's cut time
    if (lane) {
        lane->wait();                      // rethrows what the classical stage threw, as frame() would have
        out.classical_wait_ms = now_ms() - tj;
        out.result = c_->frame->merge(std::move(cls), img, gcs, verdicts, budget, up);
    } else {
        out.result = c_->frame->frame(img, strong, cfg_.inst, gcs, verdicts, budget, up);
    }
    const double tf = now_ms();
    out.frame_ms = tf - tj;
    const FrameResult& r = out.result;
    out.sightings.reserve(r.out.size());
    for (const std::pair<int, int>& e : r.out) {
        if (e.first == 0) out.sightings.push_back(classical_sighting(r.first[static_cast<size_t>(e.second)], r.dets));
        else out.sightings.push_back(v2_sighting_local(r.v2.all[static_cast<size_t>(e.second)]));
    }
    if (cfg_.rs_correct && hint) rs_apply(out.sightings, r, gcs, cfg_, img.cols, img.rows, *hint, cfg_.frame);
    // --gate-map-pose-cov: before the stack stage, because annotate also indexes r.out by sighting
    if (annot_) annotate(*annot_, r, out.sightings);
    // DET_V3_STACKED_RIGID: after the rolling-shutter move (which indexes r.out by sighting), so the stack's own
    // sighting, appended here, has no entry there. It is not rolling-shutter corrected (README: what is not done).
    // The rows it replaces take the joint pose's covariance in place of the annotator's.
    if (cfg_.stack.enabled) stack::apply_stage(cfg_.stack, gcs, cfg_.detect.K, cfg_.detect.dist, up, cfg_.classical,
                                               cfg_.frame.far_publish_max_range_m, out.sightings, out.stack);
    const double tp = now_ms();
    out.post_ms = tp - tf;
    // DET_V3_WARM_FALLBACK (gate_detector.GateDetector._warm_fallback): the recoloured frame through the second driver on
    // EVERY frame that triggers (its tracks see what the Python sub-detector's see); its range-trusted rows, less the
    // outer-edge fits (warm_outer_method), replace this frame's list only when that list has none
    if (warm_) {
        WarmConfig wc;
        wc.on = true;
        wc.above = cfg_.frame.warm_above;
        wc.sigma_px = cfg_.frame.expo_norm_sigma_px;
        wc.r_min = cfg_.frame.warm_r_min;
        wc.g_min = cfg_.frame.warm_g_min;
        wc.gb_min = cfg_.frame.warm_gb_min;
        cv::Mat rc;
        if (warm_recolour(img_in, wc, rc, wc.sigma_px == ec.sigma_px ? expo_peak : -1.0)) {
            out.warm_ran = true;
            const DriverFrame w = warm_->frame(rc, hint, up, up_level);
            bool ranged = false;
            for (const SightingOut& s : out.sightings) ranged = ranged || s.range_trusted;
            if (!ranged) {
                std::vector<SightingOut> t;
                for (const SightingOut& s : w.sightings)
                    if (s.range_trusted && !warm_outer_method(s.method)) t.push_back(s);
                if (!t.empty()) {
                    out.sightings = std::move(t);
                    out.warm_used = true;
                }
            }
        }
    }
    out.total_ms = now_ms() - t0;
    out.warm_ms = now_ms() - tp;
    return out;
}

}  // namespace gv2
