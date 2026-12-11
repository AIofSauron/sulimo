// stack_stage.cpp -- see stack_stage.hpp. A port of flight_client/gate_nine_stage.py; the comments name its functions.
#include "stack_stage.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace gv2 {
namespace stack {

const char* const kMethod = "stack9+pnp";

namespace {

const double kNaN = std::numeric_limits<double>::quiet_NaN();

// gate_detector._camera_to_body(_cv_cam_to_module_cam(q)), with the lever arm for a position
cv::Vec3d cv_to_body(const cv::Vec3d& q, const gn::Config& cc, bool pos) {
    const double x = q[2], y = q[0], z = q[1];
    cv::Vec3d b(cc.tilt_ct * x + cc.tilt_st * z, y, -cc.tilt_st * x + cc.tilt_ct * z);
    if (pos && cc.cam_offset_active)
        for (int i = 0; i < 3; i++) b[i] = b[i] + cc.cam_off[i];
    return b;
}

// gate_nine_stage._body_map: the OpenCV camera frame -> the body frame, as a rotation
cv::Matx33d body_map(const gn::Config& cc) {
    const cv::Matx33d to_module(0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0);
    const cv::Matx33d to_body(cc.tilt_ct, 0.0, cc.tilt_st, 0.0, 1.0, 0.0, -cc.tilt_st, 0.0, cc.tilt_ct);
    return to_body * to_module;
}

struct BodyPose {
    cv::Vec3d pos, normal;
    cv::Matx33d cov;
};

// gate_nine_stage.pose_in_body
BodyPose pose_in_body(const Fit& fit, char frame, const gn::Config& cc) {
    BodyPose p;
    p.pos = cv_to_body(fit.centre_cam(frame), cc, true);
    p.normal = cv_to_body(fit.normal_cam(), cc, false);
    const cv::Matx33d B = body_map(cc);
    p.cov = B * fit.centre_cov(frame) * B.t();
    return p;
}

double range_sigma_of(const cv::Vec3d& pos, const cv::Matx33d& cov) {      // _range_sigma
    const double n = std::max(cv::norm(pos), 1e-9);
    const cv::Vec3d u(pos[0] / n, pos[1] / n, pos[2] / n);
    return std::sqrt(std::max(u.dot(cov * u), 0.0));
}

double angle_deg(const cv::Vec3d& a, const cv::Vec3d& b) {                 // _angle_deg
    const double na = cv::norm(a), nb = cv::norm(b);
    double c = a.dot(b) / (na * nb);
    c = std::max(-1.0, std::min(1.0, c));
    return std::acos(c) * 180.0 / M_PI;
}

void set_cov(SightingOut& s, const cv::Matx33d& cov, double normal_sigma) {
    s.has_cov = true;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) s.cov[3 * i + j] = cov(i, j);
    s.normal_sigma = normal_sigma;
}

void set_pose(SightingOut& s, const BodyPose& p) {
    for (int i = 0; i < 3; i++) {
        s.pos[i] = p.pos[i];
        s.normal[i] = p.normal[i];
    }
    s.has_normal = true;
}

// gate_nine_stage._inside_frac: the share of box a that lies inside box b
double inside_frac(const double a[4], const double b[4]) {
    const double ix = std::max(0.0, std::min(a[2], b[2]) - std::max(a[0], b[0]));
    const double iy = std::max(0.0, std::min(a[3], b[3]) - std::max(a[1], b[1]));
    const double area = std::max((a[2] - a[0]) * (a[3] - a[1]), 1e-9);
    return ix * iy / area;
}

// gate_nine_stage.replace_contradicting
void replace_contradicting(const Fit& fit, const double union_box[4], const gn::Config& cc, std::vector<SightingOut>& out,
                           StageStats& st) {
    const BodyPose poses[2] = {pose_in_body(fit, 'b', cc), pose_in_body(fit, 't', cc)};
    for (SightingOut& o : out) {
        if (o.method == kMethod || !o.range_trusted) continue;
        if (!(std::isfinite(o.pos[0]) && std::isfinite(o.pos[1]) && std::isfinite(o.pos[2]))) continue;
        if (inside_frac(o.bbox, union_box) < 0.5) continue;
        const cv::Vec3d pos(o.pos[0], o.pos[1], o.pos[2]);
        const double r = cv::norm(pos);
        int best = -1;
        double best_ang = 0.0;
        for (int f = 0; f < 2; f++) {
            const double ang = angle_deg(pos, poses[f].pos);
            const double ratio = r / std::max(cv::norm(poses[f].pos), 1e-9);
            if (ang <= kBearingTolDeg && ratio >= kRangeWindowLo && ratio <= kRangeWindowHi && (best < 0 || ang < best_ang)) {
                best = f;
                best_ang = ang;
            }
        }
        if (best < 0) continue;
        const BodyPose& p = poses[best];
        const double s_row = o.has_sigma && std::isfinite(o.range_sigma) ? o.range_sigma : 0.03 * r;
        const double tol = std::max(kMinTolM, 2.5 * std::hypot(s_row, range_sigma_of(p.pos, p.cov)));
        if (cv::norm(pos - p.pos) <= tol) {
            st.agreeing++;
            continue;
        }
        char note[128];
        std::snprintf(note, sizeof note, "stack9: replaced (%s read %.2f m, joint %.2f m)", o.method.c_str(), r, cv::norm(p.pos));
        o.note = note;
        set_pose(o, p);
        o.has_sigma = true;
        o.range_sigma = range_sigma_of(p.pos, p.cov);
        o.reproj_px = fit.rms_px;
        o.range_trusted = true;
        set_cov(o, p.cov, fit.normal_sigma_rad());
        st.replaced++;
    }
}

}  // namespace

std::vector<CornerSet> corner_sets(const std::vector<GateCorners>& gcs) {
    std::vector<CornerSet> out;
    for (const GateCorners& g : gcs) {
        CornerSet cs;
        int n = 0;
        for (size_t s = 0; s < 8; s++) {
            cs.uv8[s] = cv::Point2d(static_cast<double>(g.uv8[s].x), static_cast<double>(g.uv8[s].y));
            if (std::isfinite(cs.uv8[s].x)) n++;
            cs.vis8[s] = g.vis8[s];
            cs.src8[s] = g.src8[s];
        }
        if (n < 2) continue;
        for (int i = 0; i < 4; i++) cs.bbox[i] = static_cast<double>(g.cand.bbox[i]);
        out.push_back(cs);
    }
    return out;
}

bool apply_stage(const StageConfig& cfg, const std::vector<GateCorners>& gcs, const cv::Matx33d& K, const cv::Mat& dist,
                 const aigp::Upright* up, const gn::Config& cc, double far_max_range_m, std::vector<SightingOut>& out,
                 StageStats& stats) {
    return apply_stage_sets(cfg, corner_sets(gcs), K, dist, up, cc, far_max_range_m, out, stats);
}

bool apply_stage_sets(const StageConfig& cfg, const std::vector<CornerSet>& sets_in, const cv::Matx33d& K, const cv::Mat& dist,
                      const aigp::Upright* up, const gn::Config& cc, double far_max_range_m, std::vector<SightingOut>& out,
                      StageStats& stats) {
    stats.reason.clear();
    // at most cfg.solver.max_sets candidates are solved (gate_nine_rigid.select_sets)
    std::vector<CornerSet> picked;
    const std::vector<CornerSet>* use = &sets_in;
    if (static_cast<int>(sets_in.size()) > cfg.solver.max_sets) {
        for (size_t i : select_sets(sets_in, cfg.solver)) picked.push_back(sets_in[i]);
        use = &picked;
    }
    const std::vector<CornerSet>& sets = *use;
    if (sets.size() < 2) {
        stats.reason = "candidates: " + std::to_string(sets.size());
        return false;
    }
    // gravity in the OpenCV camera frame: the frame's, or the body's down through the mount tilt
    const cv::Vec3d down = up ? cv::Vec3d(up->down_cv[0], up->down_cv[1], up->down_cv[2]) : cv::Vec3d(0.0, cc.tilt_ct, -cc.tilt_st);
    const Found f = find_stack(sets, K, dist, &down, cfg.solver);
    if (!f.accepted) {
        stats.reason = f.reason;
        return false;
    }
    const Fit& fit = f.fit;
    const BodyPose anchor = pose_in_body(fit, fit.anchor, cc);
    if (cv::norm(anchor.pos) > far_max_range_m) {
        stats.reason = "far";
        return false;
    }
    // the boxes of the candidates that kept inliers, and their union
    std::vector<int> used(fit.obs_set);
    std::sort(used.begin(), used.end());
    used.erase(std::unique(used.begin(), used.end()), used.end());
    double u[4] = {kNaN, kNaN, kNaN, kNaN};
    for (size_t i = 0; i < used.size(); i++) {
        const double* b = sets[static_cast<size_t>(used[i])].bbox;
        if (i == 0) std::copy(b, b + 4, u);
        else {
            u[0] = std::min(u[0], b[0]);
            u[1] = std::min(u[1], b[1]);
            u[2] = std::max(u[2], b[2]);
            u[3] = std::max(u[3], b[3]);
        }
    }
    SightingOut s;
    set_pose(s, anchor);
    s.range_trusted = true;
    s.has_sigma = true;
    s.range_sigma = range_sigma_of(anchor.pos, anchor.cov);
    s.reproj_px = fit.rms_px;
    s.area_px = (u[2] - u[0]) * (u[3] - u[1]);
    s.method = kMethod;
    s.opening_center = true;
    std::copy(u, u + 4, s.bbox);
    set_cov(s, anchor.cov, fit.normal_sigma_rad());
    if (cfg.suppress) replace_contradicting(fit, u, cc, out, stats);
    stats.fits++;
    out.push_back(s);                    // appended: the other rows keep their order and their index in FrameResult::out
    return true;
}

}  // namespace stack
}  // namespace gv2
