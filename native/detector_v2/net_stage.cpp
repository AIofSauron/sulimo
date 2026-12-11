// net_stage.cpp -- see net_stage.hpp. The Python it is held to: flight_client/gate_net.py (corner_slots, cand_for, gate_corners,
// LearnedStage.observe) and flight_client/gate_detector.py (_v2_published, _far_bound).
#include "net_stage.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>

#include <opencv2/calib3d.hpp>

#include "corners_pose.hpp"
#include "cuda/mask_cuda.hpp"

namespace gv2 {

namespace {

const double NaN = std::numeric_limits<double>::quiet_NaN();
const char* const NET_METHOD = "v2+net+";        // gate_net.NET_METHOD

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

std::unique_ptr<PipelineV2> pipeline(const V2CoreConfig& c, int w, int h) {
    return std::make_unique<PipelineV2>(Cam(c.K, c.dist, w, h), c.mask, c.segment, c.corners, c.verdict, c.localize, c.speed);
}

// gate_net._quad_area: 0.5 |x . roll(y, -1) - y . roll(x, -1)|
double quad_area(const cv::Point2d q[4]) {
    double a = 0.0, b = 0.0;
    for (int i = 0; i < 4; i++) {
        a += q[i].x * q[(i + 1) % 4].y;
        b += q[i].y * q[(i + 1) % 4].x;
    }
    return 0.5 * std::fabs(a - b);
}

double mean_side(const cv::Point2d q[4]) {
    double s = 0.0;
    for (int i = 0; i < 4; i++) {
        const cv::Point2d d = q[i] - q[(i + 1) % 4];
        s += std::sqrt(d.x * d.x + d.y * d.y);
    }
    return s / 4.0;
}

// gate_net._absent_corners_outside: does an ABSENT corner lie past that border (the homography of the gate square through the
// >= 4 present corners projects the absent ones). Fewer than 4 present, all 8, or a degenerate fit: none.
Touches absent_outside(const cv::Point2d uv[8], const bool pres[8], int w, int h, double margin, double k) {
    Touches t;
    int n = 0;
    for (int i = 0; i < 8; i++) n += pres[i] ? 1 : 0;
    if (n == 8 || n < 4) return t;
    const cv::Point2d obj[8] = {{-k, k}, {k, k}, {k, -k}, {-k, -k}, {-1, 1}, {1, 1}, {1, -1}, {-1, -1}};
    std::vector<cv::Point2d> src, dst, absent;
    for (int i = 0; i < 8; i++) {
        if (pres[i]) {
            src.push_back(obj[i]);
            dst.push_back(uv[i]);
        } else {
            absent.push_back(obj[i]);
        }
    }
    cv::Mat H = cv::findHomography(src, dst, 0);
    if (H.empty()) return t;
    for (int i = 0; i < 9; i++)
        if (!std::isfinite(H.at<double>(i / 3, i % 3))) return t;
    std::vector<cv::Point2d> q;
    cv::perspectiveTransform(absent, q, H);
    for (const cv::Point2d& p : q)
        if (!std::isfinite(p.x) || !std::isfinite(p.y)) return t;
    for (const cv::Point2d& p : q) {
        t.left = t.left || p.x < -margin;
        t.right = t.right || p.x > w - 1 + margin;
        t.top = t.top || p.y < -margin;
        t.bottom = t.bottom || p.y > h - 1 + margin;
    }
    return t;
}

// gate_net.cand_for: the GateCandidate a net instance carries
GateCandidate cand_for(const std::array<cv::Point2f, 8>& uv8f, const double box[4], int cid, double score, int w, int h,
                       double k, double margin = 2.0) {
    cv::Point2d uv[8];
    bool pres[8];
    for (int i = 0; i < 8; i++) {
        uv[i] = cv::Point2d(static_cast<double>(uv8f[static_cast<size_t>(i)].x), static_cast<double>(uv8f[static_cast<size_t>(i)].y));
        pres[i] = std::isfinite(uv[i].x) && std::isfinite(uv[i].y);
    }
    const bool has_outer = pres[4] && pres[5] && pres[6] && pres[7];
    const bool has_inner = pres[0] && pres[1] && pres[2] && pres[3];
    double xmin = std::min(box[0], box[2]), xmax = std::max(box[0], box[2]);
    double ymin = std::min(box[1], box[3]), ymax = std::max(box[1], box[3]);
    std::vector<cv::Point2d> pts;
    for (int i = 0; i < 8; i++)
        if (pres[i]) {
            pts.push_back(uv[i]);
            xmin = std::min(xmin, uv[i].x), xmax = std::max(xmax, uv[i].x);
            ymin = std::min(ymin, uv[i].y), ymax = std::max(ymax, uv[i].y);
        }
    GateCandidate c;
    c.cid = cid;
    const int x0 = static_cast<int>(std::max(0.0, std::floor(xmin)));
    const int y0 = static_cast<int>(std::max(0.0, std::floor(ymin)));
    const int x1 = static_cast<int>(std::min(static_cast<double>(w), std::ceil(xmax) + 1));
    const int y1 = static_cast<int>(std::min(static_cast<double>(h), std::ceil(ymax) + 1));
    c.touches.left = x0 <= margin;
    c.touches.top = y0 <= margin;
    c.touches.right = x1 - 1 >= w - 1 - margin;
    c.touches.bottom = y1 - 1 >= h - 1 - margin;
    const Touches ab = absent_outside(uv, pres, w, h, margin, k);
    c.touches.left = c.touches.left || ab.left;
    c.touches.top = c.touches.top || ab.top;
    c.touches.right = c.touches.right || ab.right;
    c.touches.bottom = c.touches.bottom || ab.bottom;
    double side;
    if (has_outer) side = mean_side(uv + 4);
    else if (has_inner) side = mean_side(uv) / k;
    else side = static_cast<double>(std::max(x1 - x0, y1 - y0));
    const double ao = has_outer ? quad_area(uv + 4)
                                : (has_inner ? quad_area(uv) / (k * k) : static_cast<double>((x1 - x0) * (y1 - y0)));
    const double ai = has_inner ? quad_area(uv) : ao * k * k;
    auto f32 = [&](int a, int n) {
        Pts2f p;
        for (int i = a; i < a + n; i++) p.emplace_back(static_cast<float>(uv[i].x), static_cast<float>(uv[i].y));
        return p;
    };
    if (has_outer) {
        c.outer_pts = f32(4, 4);
    } else {
        for (const cv::Point2d& p : pts) c.outer_pts.emplace_back(static_cast<float>(p.x), static_cast<float>(p.y));
    }
    c.outer_all_pts = c.outer_pts;
    if (has_inner) c.hole_pts = f32(0, 4);
    c.bbox[0] = x0, c.bbox[1] = y0, c.bbox[2] = x1, c.bbox[3] = y1;
    c.area_px = std::max(ao - ai, 0.0);
    c.hole_area_px = has_inner ? ai : 0.0;
    c.clipped = c.touches.any();
    c.est_outer_side_px = side;
    char buf[64];
    std::snprintf(buf, sizeof buf, "net score %.4f", score);
    c.trace.push_back(buf);
    return c;
}

}  // namespace

struct NetStage::Cores {
    int w = 0, h = 0;
    std::unique_ptr<PipelineV2> detect, judge, filter;
    std::unique_ptr<V2Publisher> pub;
};

NetStage::NetStage(DriverConfig dc, NetStageConfig nc) : dc_(std::move(dc)), nc_(std::move(nc)) {
    const std::string why = unsupported(nc_);
    if (!why.empty()) throw std::invalid_argument("net stage: " + why);
    set_dense_gpu(dc_.gpu);
    if (dc_.pose_cov) annot_ = std::make_unique<pc::Annotator>(*dc_.pose_cov);
    if (nc_.refine.on) {
        // the refiner's edges run on the GPU or the node does not start (no silent CPU run); refine.gpu false is the offline A/B
        if (nc_.refine.gpu && !(gpu::built() && gpu::available()))
            throw std::invalid_argument(std::string("net stage: net_refine is on but V3's GPU module cannot run here (") + gpu::status() +
                                        "); net_refine:=false runs the net's corners unrefined");
        if (!(nc_.refine.foreign_bar > 0.0) || !(nc_.refine.max_range_m >= 0.0) || !std::isfinite(nc_.refine.max_range_m) ||
            !std::isfinite(nc_.refine.tap_offset_px) || !(nc_.refine.sigma_raw_px > 0.0) ||
            !(nc_.refine.sigma_refined_px > 0.0))
            throw std::invalid_argument("net stage: net_refine_foreign_bar, net_refine_sigma_raw_px and net_refine_sigma_refined_px must "
                                        "be positive, net_refine_max_range_m finite and >= 0, and the net section's frame_scale known");
    }
}
NetStage::~NetStage() = default;

std::string NetStage::unsupported(const NetStageConfig& nc) {
    if (nc.fallback != "off")
        return "DET_NET_FALLBACK " + nc.fallback + " (the classical fallbacks are not in the C++ node: the graph's net runs with off)";
    if (nc.trust_side_frac > 0.0) return "DET_NET_TRUST_SIDE_FRAC > 0 is not in the C++ node";
    if (nc.stacked_rigid) return "DET_NET_STACKED_RIGID is not in the C++ node";
    if (nc.aux_onboard) return "DET_NET_AUX_ONBOARD is not in the C++ node (GSC is the out-of-frame net in the graph)";
    if (nc.gap_fill_v2) return "DET_NET_GAP_FILL_V2 needs the gap fallback";
    return "";
}

void NetStage::build(int w, int h) {
    c_ = std::make_unique<Cores>();
    c_->w = w;
    c_->h = h;
    c_->detect = pipeline(dc_.detect, w, h);
    if (!dc_.judge_shares_detect) c_->judge = pipeline(dc_.judge, w, h);
    c_->filter = pipeline(dc_.filter, w, h);
    c_->pub = std::make_unique<V2Publisher>(dc_.publish, dc_.classical, *c_->filter);
    if (nc_.refine.on) refiner_ = std::make_unique<NetRefiner>(c_->detect->corners().cam(), c_->detect->corners().cfg(), nc_.refine);
}

int NetStage::filter_k() const { return c_ ? c_->pub->filter_k() : 0; }

NetStageResult NetStage::frame(const cv::Mat& img, const std::vector<NetInstance>& inst, const aigp::Upright* up,
                               const aigp::Upright* up_level) {
    if (img.empty() || img.type() != CV_8UC3) throw std::invalid_argument("NetStage: an HxWx3 uint8 BGR image");
    if (!c_ || c_->w != img.cols || c_->h != img.rows) build(img.cols, img.rows);
    NetStageResult out;
    const double t0 = now_ms();
    const int w = img.cols, h = img.rows;
    const double k = dc_.detect.corners.inner_m / dc_.detect.corners.outer_m;      // gate_corners_v2._CONCENTRIC_K
    const CornerExtractor& cx = c_->detect->corners();
    const CornerConfig& cfg = cx.cfg();
    // ---- CornerConfig::occlusion_fit, step 1: which admitted corner is a nearer gate's post hiding it. A corner of instance i
    // lies on, or within the ext_bg_lo_bar edge band of, the ring of instance j (ExtBgRing, the ring ext_bg_behind uses), and j is
    // nearer: its range from its own outer side (fx * outer_m / side) is smaller than i's by ext_bg_behind_dz_m (one gate width,
    // the same ordering ext_bg_behind applies). No new threshold.
    std::vector<std::array<bool, 8>> hidden(inst.size());
    std::vector<int> hidden_by(inst.size(), -1);
    if (cfg.occlusion_fit && inst.size() > 1) {
        const VerdictConfig& vc = (dc_.judge_shares_detect ? dc_.detect : dc_.judge).verdict;
        const double fx = cx.cam().K(0, 0);
        std::vector<ExtBgRing> ring(inst.size());
        std::vector<char> has_ring(inst.size(), 0);
        std::vector<double> rng(inst.size(), NaN);
        for (size_t i = 0; i < inst.size(); i++) {
            hidden[i].fill(false);
            std::array<cv::Point2f, 8> raw;
            int n_ok = 0;
            for (size_t s = 0; s < 8; s++) {
                raw[s] = cv::Point2f(static_cast<float>(inst[i].kpts[2 * s]), static_cast<float>(inst[i].kpts[2 * s + 1]));
                n_ok += (inst[i].kconf[s] >= nc_.corner_conf) ? 1 : 0;
            }
            // a nearer ring must itself be a gate the net stands behind: all eight corners predicted, four of them confident
            if (n_ok >= 4 && ext_bg_ring_of(raw, vc.ext_bg_bar_frac, vc.ext_bg_lo_bar, ring[i])) {
                double side = 0.0;
                for (int q = 0; q < 4; q++) {
                    const cv::Point2f a = raw[static_cast<size_t>(4 + q)], b = raw[static_cast<size_t>(4 + (q + 1) % 4)];
                    side += std::hypot(static_cast<double>(b.x - a.x), static_cast<double>(b.y - a.y));
                }
                side *= 0.25;
                if (side > 0.0) {
                    has_ring[i] = 1;
                    rng[i] = fx * cx.cfg().outer_m / side;
                }
            }
        }
        for (size_t i = 0; i < inst.size(); i++) {
            if (!has_ring[i]) continue;
            for (size_t s = 0; s < 8; s++) {
                const double x = inst[i].kpts[2 * s], y = inst[i].kpts[2 * s + 1];
                if (!(inst[i].kconf[s] >= nc_.corner_conf)) continue;
                for (size_t j = 0; j < inst.size(); j++) {
                    if (j == i || !has_ring[j] || !(rng[j] + vc.ext_bg_behind_dz_m <= rng[i])) continue;
                    if (ring[j].contains(static_cast<float>(x), static_cast<float>(y))) {
                        hidden[i][s] = true;
                        hidden_by[i] = static_cast<int>(j);
                        break;
                    }
                }
            }
        }
    }
    // ---- (net_refine) the admitted corners onto the image's red edges, every instance of the frame at once (one GPU call)
    // DET_NET_BORDER_PX (gate_net.corner_slots): a corner within border_px of the picture's border is not admitted (0: inside it)
    const double bp = nc_.border_px;
    auto admitted = [&](size_t i, int s) {
        const NetInstance& n = inst[i];
        const double x = n.kpts[2 * s], y = n.kpts[2 * s + 1];
        return n.kconf[s] >= nc_.corner_conf && std::isfinite(x) && std::isfinite(y) && x >= bp && x <= w - 1 - bp && y >= bp &&
               y <= h - 1 - bp && !hidden[i][static_cast<size_t>(s)];
    };
    std::vector<NetRefineCorners> rc(inst.size());
    for (size_t i = 0; i < inst.size(); i++)
        for (int s = 0; s < 8; s++)
            if (admitted(i, s)) rc[i].uv[static_cast<size_t>(s)] = cv::Point2d(inst[i].kpts[2 * s], inst[i].kpts[2 * s + 1]);
    if (refiner_ && !inst.empty()) refiner_->frame(img, rc, out.refine);
    std::vector<std::string> flags8(inst.size());
    // ---- gate_net.gate_corners: each instance's corners through v2's own pose stage
    std::vector<GateCorners> gcs;
    gcs.reserve(inst.size());
    std::vector<std::array<double, 8>> conf8;
    for (size_t i = 0; i < inst.size(); i++) {
        const NetInstance& n = inst[i];
        GateCorners g;
        std::array<double, 8> c8;
        int n_present = 0;
        for (int s = 0; s < 8; s++) {
            const double x = n.kpts[2 * s], y = n.kpts[2 * s + 1];
            const size_t u = static_cast<size_t>(s);
            const bool ok = admitted(i, s);
            if (ok) {
                const bool ref = refiner_ && rc[i].flag[u] == NetCorner::Refined;
                const cv::Point2d p = ref ? rc[i].uv[u] : cv::Point2d(x, y);
                g.uv8[u] = cv::Point2f(static_cast<float>(p.x), static_cast<float>(p.y));
                g.vis8[u] = 2;
                g.src8[u] = ref ? "net+refined" : "net";
                c8[u] = n.kconf[s];
                n_present++;
            } else {
                g.uv8[u] = cv::Point2f(std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::quiet_NaN());
                g.vis8[u] = 0;
                g.src8[u] = "none";
                c8[u] = NaN;
            }
        }
        const GateCandidate cand = cand_for(g.uv8, n.box, -static_cast<int>(i + 1), n.score, w, h, k);
        // NativeV2.pose_stage(g0, False, -1, "smc"): each square's IPPE pair from its own four corners
        std::vector<SubsetSolution> sq_sols[2];
        const int idx[2][4] = {{0, 1, 2, 3}, {4, 5, 6, 7}};
        const double size_m[2] = {cfg.inner_m, cfg.outer_m};
        for (int t = 0; t < 2; t++) {
            cv::Point2d uv4[4];
            bool ok = true;
            for (int q = 0; q < 4; q++) {
                const size_t s = static_cast<size_t>(idx[t][q]);
                const cv::Point2f& p = g.uv8[s];
                if (g.vis8[s] < 1 || !std::isfinite(p.x) || !std::isfinite(p.y) || g.src8[s] == "derived") ok = false;
                uv4[q] = cv::Point2d(static_cast<double>(p.x), static_cast<double>(p.y));
            }
            if (ok) sq_sols[t] = pose::solve_square(uv4, size_m[t], cx.cam());
        }
        const std::array<cv::Point2f, 8> measured = g.uv8;
        std::optional<SubsetSolution> pose_out;
        bool trusted = false;
        std::vector<int> demoted;
        std::vector<std::string> reasons;
        bool occluded = false;
        for (size_t s = 0; s < 8; s++) occluded = occluded || hidden[i][s];
        cx.pose_stage(g.uv8, g.vis8, g.src8, reasons, sq_sols, measured, false, pose_out, trusted, demoted, up, occluded, up_level);
        // (net_refine) a fit over refined AND unrefined corners: re-solved with each corner's measured weight, 1 / sigma^2, from the
        // fit's own pose over the same corners. Kept only when it does not take a fit under the trusted residual bar over it.
        std::string fl(8, '-');
        for (size_t s = 0; s < 8; s++) fl[s] = refiner_ ? static_cast<char>(rc[i].flag[s]) : (g.vis8[s] ? 'r' : '-');
        flags8[i] = fl;
        if (refiner_ && pose_out.has_value() && !pose_out->gravity) {
            int n_ref = 0, n_raw = 0;
            std::array<double, 8> w8;
            const double sr = nc_.refine.sigma_refined_px, sw = nc_.refine.sigma_raw_px;
            for (size_t s = 0; s < 8; s++) {
                const bool ref = g.src8[s] == "net+refined";
                w8[s] = 1.0 / ((ref ? sr : sw) * (ref ? sr : sw));
                if (pose_out->used_mask[s]) (ref ? n_ref : n_raw)++;
            }
            if (n_ref > 0 && n_raw > 0) {
                SubsetSolution wfit = *pose_out;
                if (NetRefiner::weighted_refit(g.uv8, w8, cfg.inner_m, cfg.outer_m, cx.cam(), wfit) &&
                    !(pose_out->reproj_max_px <= cfg.trusted_reproj_px && !(wfit.reproj_max_px <= cfg.trusted_reproj_px))) {
                    char wb[160];
                    std::snprintf(wb, sizeof wb, "net_refine: %d refined + %d unrefined corner(s) re-fitted by their noise (%.2f / %.2f px): "
                                  "%.2f -> %.2f px max, %.3f -> %.3f m", n_ref, n_raw, sr, sw, pose_out->reproj_max_px, wfit.reproj_max_px,
                                  pose_out->range_m, wfit.range_m);
                    reasons.push_back(wb);
                    pose_out = wfit;
                    out.n_refit++;
                }
            }
        }
        g.pose = pose_out;
        g.pose_trusted = trusted;
        g.demoted = demoted;
        g.cand = cand;
        char buf[96];
        std::snprintf(buf, sizeof buf, "net: score %.4f, %d corner(s) >= %.2f", static_cast<double>(n.score), n_present, nc_.corner_conf);
        g.reasons.push_back(buf);
        if (occluded) {
            std::string idxs;
            for (size_t s = 0; s < 8; s++)
                if (hidden[i][s]) idxs += (idxs.empty() ? "" : ",") + std::to_string(s);
            std::snprintf(buf, sizeof buf, "occlusion: corner(s) %s on the ring of nearer instance %d -> held out", idxs.c_str(),
                          hidden_by[i]);
            g.reasons.push_back(buf);
        }
        for (std::string& r : reasons) g.reasons.push_back(std::move(r));
        out.n_corners += static_cast<size_t>(n_present);
        out.n_pose += trusted ? 1 : 0;
        conf8.push_back(c8);
        gcs.push_back(std::move(g));
    }
    out.n_inst = inst.size();
    out.n_candidates = gcs.size();
    const double t1 = now_ms();
    // ---- _v2_published: the verdicts, then the publish chain (localize filter, DET_VERIFIED_ONLY, the caps)
    std::vector<V2Verdict> verdicts;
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
                v.score = NaN;
            }
            verdicts.push_back(std::move(v));
        }
    }
    const double t2 = now_ms();
    double budget = dc_.v2_observe_budget_ms;
    if (budget > 0.0) budget = std::max(budget - (t2 - t1), 1e-9);
    budget = deadline_.cap_budget_ms(budget, aigp::dl::clk::now());   // frame_deadline_ms: no later than the frame's cut time
    out.publish = c_->pub->publish(gcs, verdicts, img, budget, up);
    // ---- _far_bound on what was published, then the 'v2+net+' tag (LearnedStage.observe)
    std::vector<V2Obs> rows;
    for (int pi : out.publish.published) rows.push_back(out.publish.all[static_cast<size_t>(pi)]);
    for (V2Obs& o : rows) {
        if (o.range_trusted && std::isfinite(o.range_m) && !(o.range_m <= dc_.frame.far_publish_max_range_m)) {
            char buf[96];
            std::snprintf(buf, sizeof buf, "far %.0fm >%.0fm", o.range_m, dc_.frame.far_publish_max_range_m);
            o.range_trusted = false;
            o.has_normal = false;
            o.localize_reason = buf;
        }
        if (o.method.compare(0, 3, "v2+") == 0 && o.method.compare(0, 7, NET_METHOD) != 0)
            o.method = std::string(NET_METHOD) + o.method.substr(3);
    }
    // ---- net_publish_rule
    std::vector<double> scores;
    std::vector<V2Obs> kept;
    for (const V2Obs& o : rows) {
        const GateCorners& g = gcs[o.gc];
        double sc = NaN;      // instance_score: parsed from the candidate's trace line, as printed (4 decimals)
        for (const std::string& t : g.cand.trace)
            if (t.compare(0, 10, "net score ") == 0) sc = std::strtod(t.c_str() + 10, nullptr);
        if (nc_.require_gate && o.verdict != "gate") continue;
        if (nc_.bearing_min_score > 0.0 && !o.range_trusted && !(sc >= nc_.bearing_min_score)) continue;
        kept.push_back(o);
        scores.push_back(sc);
    }
    // ---- Sighting.from_observation, with --gate-map-pose-cov (the net's corner scores in)
    for (const V2Obs& o : kept) {
        out.inst_of.push_back(static_cast<int>(o.gc));
        SightingOut s = v2_sighting_out(o);
        s.corner_flags = flags8[o.gc];
        if (annot_) {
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
            in.has_uv8 = true;
            for (int i = 0; i < 16; i++) in.uv8[i] = static_cast<double>(o.uv8[i]);
            if (o.has_corners) {
                in.has_c4 = true;
                for (int i = 0; i < 8; i++) in.c4[i] = o.corners[i];
            }
            in.has_conf8 = true;
            for (int i = 0; i < 8; i++) in.conf8[i] = conf8[o.gc][static_cast<size_t>(i)];
            if (refiner_) {   // a refined corner's sigma is the net model's x the measured refined / raw noise ratio
                in.has_scale8 = true;
                for (int i = 0; i < 8; i++)
                    in.scale8[i] = s.corner_flags[static_cast<size_t>(i)] == 'R' ? nc_.refine.sigma_refined_px / nc_.refine.sigma_raw_px : 1.0;
            }
            const pc::Output po = annot_->annotate(in);
            if (po.ok) {
                s.has_cov = true;
                for (int i = 0; i < 9; i++) s.cov[i] = po.cov[i];
                s.normal_sigma = po.normal_sigma;
            }
        }
        out.sightings.push_back(std::move(s));
    }
    out.scores = std::move(scores);
    for (NetRefineCorners& c : rc)
        if (!refiner_) c.raw = c.uv;
    out.corners = std::move(rc);
    const double t3 = now_ms();
    out.pose_ms = t1 - t0;
    out.judge_ms = t2 - t1;
    out.publish_ms = t3 - t2;
    out.total_ms = t3 - t0;
    return out;
}

}  // namespace gv2
