// The simulator's perfect-corner camera: see corner_sensor.hpp.
#include "sim/corner_sensor.hpp"

#include <algorithm>
#include <cmath>

#include <opencv2/calib3d.hpp>

namespace aigp {
namespace sim {

namespace {
constexpr double PI = 3.14159265358979323846;
constexpr double DEG = PI / 180.0;

// gn::Config with only what estimate_pose_solvepnp, camera_to_body and camera_pos_to_body read
gn::Config pnp_config(const CornerSensorCfg& c, const GateFrame& f) {
    gn::Config g;
    g.FX = c.cam.fx, g.FY = c.cam.fy, g.CX = c.cam.cx, g.CY = c.cam.cy;
    g.IMG_W = c.cam.width, g.IMG_H = c.cam.height;
    g.K = (cv::Mat_<double>(3, 3) << c.cam.fx, 0.0, c.cam.cx, 0.0, c.cam.fy, c.cam.cy, 0.0, 0.0, 1.0);
    bool any = false;
    for (double d : c.cam.dist) any = any || d != 0.0;
    g.dist_active = any;
    if (any) {
        g.dist = cv::Mat(1, static_cast<int>(c.cam.dist.size()), CV_64F);
        for (size_t i = 0; i < c.cam.dist.size(); ++i) g.dist.at<double>(0, static_cast<int>(i)) = c.cam.dist[i];
    }
    g.tilt_ct = std::cos(c.cam.tilt_deg * DEG);
    g.tilt_st = std::sin(c.cam.tilt_deg * DEG);
    g.cam_offset_active = c.cam.offset_body.norm() > 0.0;
    for (int k = 0; k < 3; ++k) g.cam_off[k] = c.cam.offset_body(k);
    g.outer_size = f.outer, g.half = f.outer / 2.0, g.inner_size = f.inner, g.inner_half = f.inner / 2.0;
    g.pnp_polish = true;                     // DET_PNP_POLISH, on in the flown stack
    return g;
}

// the gate's own frame: x along the through-axis, y left of it, z up (quad_plant's contact)
struct GateAxes {
    Vec3 ax, left, up;
};
GateAxes axes_of(const Gate& g) {
    GateAxes a;
    a.ax = Vec3(g.axis.x(), g.axis.y(), 0.0).normalized();
    a.up = Vec3(0.0, 0.0, -1.0);
    a.left = a.up.cross(a.ax);
    return a;
}

double quad_area(const double q[8]) {
    double s = 0.0;
    for (int i = 0; i < 4; ++i) {
        const int j = (i + 1) % 4;
        s += q[2 * i] * q[2 * j + 1] - q[2 * j] * q[2 * i + 1];
    }
    return std::fabs(s) / 2.0;
}

// the four points in the picture's clockwise order from the top-left (y down): TL TR BR BL, the
// order gate_detector's quad fits hand estimate_pose_solvepnp
void order_clockwise(const double in[8], double out[8]) {
    double cu = 0, cv = 0;
    for (int i = 0; i < 4; ++i) cu += in[2 * i] / 4.0, cv += in[2 * i + 1] / 4.0;
    std::array<int, 4> idx{0, 1, 2, 3};
    std::sort(idx.begin(), idx.end(), [&](int a, int b) {
        return std::atan2(in[2 * a + 1] - cv, in[2 * a] - cu) < std::atan2(in[2 * b + 1] - cv, in[2 * b] - cu);
    });
    int start = 0;                           // the top-left: the least u + v
    for (int k = 1; k < 4; ++k)
        if (in[2 * idx[k]] + in[2 * idx[k] + 1] < in[2 * idx[start]] + in[2 * idx[start] + 1]) start = k;
    for (int k = 0; k < 4; ++k) {
        const int i = idx[(start + k) % 4];
        out[2 * k] = in[2 * i];
        out[2 * k + 1] = in[2 * i + 1];
    }
}
}  // namespace

CornerSensor::CornerSensor(CornerSensorCfg cfg, std::vector<Gate> gates, GateFrame frame)
    : cfg_(std::move(cfg)), gates_(std::move(gates)), frame_(frame), core_(pnp_config(cfg_, frame_)) {
    for (Gate& g : gates_) g.axis = Vec3(g.axis.x(), g.axis.y(), 0.0).normalized();
    if (cfg_.has_truth_cam) {                // the as-built camera's K and distortion, as pnp_config makes them
        CornerSensorCfg t = cfg_;
        t.cam = cfg_.truth_cam;
        const gn::Config g = pnp_config(t, frame_);
        proj_K_ = g.K.clone();
        proj_dist_active_ = g.dist_active;
        if (g.dist_active) proj_dist_ = g.dist.clone();
    }
}

std::array<Vec3, 8> CornerSensor::corners_world(size_t i, const Vec3& lens) const {
    const Gate& g = gates_[i];
    const GateAxes a = axes_of(g);
    const double side = (lens - g.p).dot(a.ax) >= 0.0 ? 1.0 : -1.0;
    const Vec3 face = g.p + side * (frame_.depth / 2.0) * a.ax;
    const double o = frame_.outer / 2.0, n = frame_.inner / 2.0;
    // TL TR BR BL as seen from the face's side: "right" of a viewer facing the gate from there
    const Vec3 right = side * a.left;
    std::array<Vec3, 8> c;
    const double sx[4] = {-1, 1, 1, -1}, sz[4] = {1, 1, -1, -1};
    for (int k = 0; k < 4; ++k) {
        c[static_cast<size_t>(k)] = face + sx[k] * o * right + sz[k] * o * a.up;
        c[static_cast<size_t>(k + 4)] = face + sx[k] * n * right + sz[k] * n * a.up;
    }
    return c;
}

bool CornerSensor::project(const Vec3& p, const Eigen::Quaterniond& q, const Vec3& x_world, double uv[2]) const {
    const Eigen::Matrix3d R = q.toRotationMatrix();
    const CornerCamera& pc = proj_cam();
    const Vec3 b = R.transpose() * (x_world - p) - pc.offset_body;
    const double ct = std::cos(pc.tilt_deg * DEG), st = std::sin(pc.tilt_deg * DEG);
    // the inverse of gate_detector._camera_to_body: camera (fwd, right, down)
    const double xc = ct * b.x() - st * b.z(), yc = b.y(), zc = st * b.x() + ct * b.z();
    if (xc <= 0.05) return false;
    const double xn = yc / xc, yn = zc / xc;
    if (std::fabs(xn) > 2.0 || std::fabs(yn) > 2.0) return false;   // far outside the field: the lens model folds there
    std::vector<cv::Point3d> obj{cv::Point3d(yc, zc, xc)};
    std::vector<cv::Point2d> img;
    cv::Mat z = cv::Mat::zeros(3, 1, CV_64F);
    if (cfg_.has_truth_cam)
        cv::projectPoints(obj, z, z, proj_K_, proj_dist_active_ ? proj_dist_ : cv::Mat(), img);
    else
        cv::projectPoints(obj, z, z, core_.cfg.K, core_.cfg.dist_active ? core_.cfg.dist : cv::Mat(), img);
    uv[0] = img[0].x;
    uv[1] = img[0].y;
    return true;
}

// a ray from the lens to the corner through another gate's frame member, short of the corner
bool CornerSensor::hidden(const Vec3& lens, const Vec3& corner, size_t own) const {
    const double wm = (frame_.outer - frame_.inner) / 2.0, off = frame_.inner / 2.0 + wm / 2.0;
    struct Member {
        Vec3 c, half;
    };
    const Member members[4] = {{Vec3(0.0, 0.0, off), Vec3(frame_.depth / 2, frame_.outer / 2, wm / 2)},
                               {Vec3(0.0, 0.0, -off), Vec3(frame_.depth / 2, frame_.outer / 2, wm / 2)},
                               {Vec3(0.0, off, 0.0), Vec3(frame_.depth / 2, wm / 2, frame_.inner / 2)},
                               {Vec3(0.0, -off, 0.0), Vec3(frame_.depth / 2, wm / 2, frame_.inner / 2)}};
    const Vec3 d = corner - lens;
    const double len = d.norm();
    const double t_max = 1.0 - 0.02 / std::max(len, 1e-6);
    for (size_t i = 0; i < gates_.size(); ++i) {
        if (i == own) continue;
        const Gate& g = gates_[i];
        const GateAxes a = axes_of(g);
        const Vec3 o = lens - g.p;
        const Vec3 ol(o.dot(a.ax), o.dot(a.left), o.dot(a.up)), dl(d.dot(a.ax), d.dot(a.left), d.dot(a.up));
        for (const Member& m : members) {
            double t0 = 0.0, t1 = t_max;
            bool miss = false;
            for (int k = 0; k < 3 && !miss; ++k) {
                const double lo = m.c(k) - m.half(k), hi = m.c(k) + m.half(k);
                if (std::fabs(dl(k)) < 1e-12) {
                    if (ol(k) < lo || ol(k) > hi) miss = true;
                } else {
                    double ta = (lo - ol(k)) / dl(k), tb = (hi - ol(k)) / dl(k);
                    if (ta > tb) std::swap(ta, tb);
                    t0 = std::max(t0, ta);
                    t1 = std::min(t1, tb);
                    if (t0 > t1) miss = true;
                }
            }
            if (!miss) return true;
        }
    }
    return false;
}

CornerFrame CornerSensor::measure(const Vec3& p, const Eigen::Quaterniond& q, std::mt19937& rng) const {
    CornerFrame out;
    std::normal_distribution<double> nd(0.0, 1.0);
    const Eigen::Matrix3d R = q.toRotationMatrix();
    const CornerCamera& pc = proj_cam();
    const Vec3 lens = p + R * pc.offset_body;
    const double W = cfg_.cam.width, H = cfg_.cam.height, mg = cfg_.margin_px;
    const double ct = std::cos(pc.tilt_deg * DEG), st = std::sin(pc.tilt_deg * DEG);
    // --gate-upright level: the world's down in the body at this frame (R is body -> world NED)
    aigp::Upright up;
    if (cfg_.upright_level) {
        const Vec3 dn = R.transpose() * Vec3(0.0, 0.0, 1.0);
        const double dd[3] = {dn.x(), dn.y(), dn.z()};
        up = aigp::upright_from_down(dd, cfg_.cam.tilt_deg * DEG);   // the detector's: the believed tilt
    }
    const aigp::Upright* up_p = cfg_.upright_level ? &up : nullptr;
    for (size_t i = 0; i < gates_.size(); ++i) {
        const Gate& g = gates_[i];
        GateView view;
        view.gate = static_cast<int>(i);
        view.range_m = (g.p - lens).norm();
        if (view.range_m > cfg_.view_max_range_m) continue;
        double c_uv[2];
        if (!project(p, q, g.p, c_uv)) continue;           // the opening's centre behind the camera
        view.u = c_uv[0], view.v = c_uv[1];
        view.centre_in_image = c_uv[0] >= 0 && c_uv[0] < W && c_uv[1] >= 0 && c_uv[1] < H;
        {
            const Vec3 b = R.transpose() * (g.p - p) - pc.offset_body;
            const double xc = ct * b.x() - st * b.z(), yc = b.y(), zc = st * b.x() + ct * b.z();
            view.az_deg = std::atan2(yc, xc) / DEG;
            view.el_deg = std::atan2(zc, xc) / DEG;
        }
        double up_uv[2];
        if (project(p, q, g.p + Vec3(0.0, 0.0, -0.5), up_uv))
            view.roll_deg = std::atan2(up_uv[0] - c_uv[0], -(up_uv[1] - c_uv[1])) / DEG;
        const std::array<Vec3, 8> cw = corners_world(i, lens);
        double uv[16] = {0};
        bool front[8], seen[8];
        for (int k = 0; k < 8; ++k) {
            front[k] = project(p, q, cw[static_cast<size_t>(k)], &uv[2 * k]);
            const bool in = front[k] && uv[2 * k] >= mg && uv[2 * k] <= W - 1 - mg && uv[2 * k + 1] >= mg &&
                            uv[2 * k + 1] <= H - 1 - mg;
            const bool hid = in && cfg_.occlusion && hidden(lens, cw[static_cast<size_t>(k)], i);
            seen[k] = in && !hid;
            if (hid) ++view.n_hidden;
            if (seen[k]) (k < 4 ? view.n_outer : view.n_inner) += 1;
        }
        if (front[0] && front[1] && front[2] && front[3]) {
            double qd[8];
            for (int k = 0; k < 8; ++k) qd[k] = uv[k];
            view.size_px = std::sqrt(quad_area(qd));
        }
        // the corners the detector would hand the PnP: the outer square whole, else the opening whole
        const int base = view.n_outer == 4 ? 0 : (view.n_inner == 4 ? 4 : -1);
        if (base < 0) {
            out.views.push_back(view);
            continue;
        }
        double raw[8], ord[8];
        for (int k = 0; k < 4; ++k) {
            raw[2 * k] = uv[2 * (base + k)] + cfg_.noise_px * nd(rng);
            raw[2 * k + 1] = uv[2 * (base + k) + 1] + cfg_.noise_px * nd(rng);
        }
        order_clockwise(raw, ord);
        const bool inner = base == 4;
        gn::Core::Pose pose{};
        bool ok = core_.estimate_pose_solvepnp(ord, inner ? frame_.inner / 2.0 : frame_.outer / 2.0, pose);
        const double r_cam = std::sqrt(pose.pos_cam[0] * pose.pos_cam[0] + pose.pos_cam[1] * pose.pos_cam[1] +
                                       pose.pos_cam[2] * pose.pos_cam[2]);
        if (ok && (pose.pos_cam[0] <= 0.0 || r_cam > cfg_.max_range_m || pose.reproj > cfg_.max_reproj_px)) ok = false;
        if (!ok) {
            out.views.push_back(view);
            continue;
        }
        CornerSighting s;
        s.gate = static_cast<int>(i);
        double pb[3], nb[3];
        core_.camera_pos_to_body(pose.pos_cam, pb);
        core_.camera_to_body(pose.normal_cam, nb);
        s.pos_body = Vec3(pb[0], pb[1], pb[2]);
        s.normal_body = Vec3(nb[0], nb[1], nb[2]);
        s.has_normal = true;
        s.reproj_px = pose.reproj;
        const double range = s.pos_body.norm();
        const bool normal_ok = aigp::tilt_body(nb, up_p) <= cfg_.max_normal_tilt_z;
        if (!inner) {
            // observe.cpp regime 1 (`+solvepnp`)
            s.area_px = quad_area(ord);
            const bool trusted = range <= cfg_.reliable_range_m && normal_ok;
            s.range_trusted = trusted && std::sqrt(std::max(s.area_px, 0.0)) >= cfg_.range_trusted_min_px;
            s.method = "sim+corners+solvepnp";
        } else {
            // observe.cpp regime 2 (`+inner-solvepnp`): the blob is the outer square cut by the picture
            double x0 = W, x1 = 0, y0 = H, y1 = 0;
            for (int k = 0; k < 4; ++k) {
                if (!front[k]) continue;
                x0 = std::min(x0, std::max(0.0, uv[2 * k])), x1 = std::max(x1, std::min(W - 1, uv[2 * k]));
                y0 = std::min(y0, std::max(0.0, uv[2 * k + 1])), y1 = std::max(y1, std::min(H - 1, uv[2 * k + 1]));
            }
            double mnx = ord[0], mxx = ord[0], mny = ord[1], mxy = ord[1];
            for (int k = 1; k < 4; ++k) {
                mnx = std::min(mnx, ord[2 * k]), mxx = std::max(mxx, ord[2 * k]);
                mny = std::min(mny, ord[2 * k + 1]), mxy = std::max(mxy, ord[2 * k + 1]);
            }
            const double hole_px = std::sqrt(std::max(1e-6, (mxx - mnx) * (mxy - mny)));
            const bool plaus = range <= cfg_.inner_max_range_m &&
                               hole_px >= cfg_.inner_min_hole_frac * std::max(x1 - x0, y1 - y0) && normal_ok;
            if (!plaus) {                    // unverified: DET_VERIFIED_ONLY withholds it
                out.views.push_back(view);
                continue;
            }
            s.area_px = std::max(0.0, (x1 - x0) * (y1 - y0));
            s.range_trusted = true;
            s.range_sigma_m = std::max(0.03 * range, cfg_.det8_cov_safety * range * std::max(pose.reproj, 0.5) / hole_px);
            s.method = "sim+corners+inner-solvepnp";
        }
        view.used = inner ? 2 : 1;
        // the far bound (frame_v2's _far_bound): a ranged fit past LOC_MAX_RANGE_M goes out as a bearing
        if (s.range_trusted && range > cfg_.far_publish_max_range_m) {
            s.range_trusted = false;
            s.has_normal = false;
            s.range_sigma_m = std::numeric_limits<double>::quiet_NaN();
        }
        view.published = s.range_trusted ? 1 : 2;
        out.sightings.push_back(s);
        out.views.push_back(view);
    }
    return out;
}

}  // namespace sim
}  // namespace aigp
