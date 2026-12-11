// pybind11 bindings of the hardened gate path: module _gate_v2_native, used by
// flight_client/gate_v2_native.py (which owns the configuration and builds the Python
// dataclasses -- GateCandidate, GateCorners, SubsetSolution, Verdict -- from the tuples
// below, exactly as gate_native.py does for Detection / GateObservation).
//
// Nothing in native/detector_v2/*_v2.cpp except this file knows that Python exists.
#include <cmath>
#include <cstring>
#include <memory>
#include <optional>
#include <stdexcept>
#include <limits>
#include <string>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <opencv2/core.hpp>

#include "gate_v2_core.hpp"
#include "corners_pose.hpp"
#include "frame_v2.hpp"
#include "publish_v2.hpp"
#include "../detector/config_bind.hpp"
#include "config_load_v2.hpp"
#include "frame_driver_load.hpp"
#include "pose_cov.hpp"
#include "threads_v2.hpp"
#include "rolling_shutter.hpp"
#include "stack_rigid_load.hpp"
#include "stack_stage.hpp"
#include "exposure_norm.hpp"

namespace py = pybind11;
using namespace gv2;

namespace {

using ImgArr = py::array_t<uint8_t, py::array::c_style | py::array::forcecast>;
using F32Arr = py::array_t<float, py::array::c_style | py::array::forcecast>;
using F64Arr = py::array_t<double, py::array::c_style | py::array::forcecast>;

// ---------------------------------------------------------------- config --
double getd(const py::dict& d, const char* k) { return py::cast<double>(d[k]); }
int geti(const py::dict& d, const char* k) { return py::cast<int>(d[k]); }
bool getb(const py::dict& d, const char* k) { return py::cast<bool>(d[k]); }

MaskConfig mask_config_from(const py::dict& d) { return gv2_load::mask_config_from(gn_bind::PyAcc(d)); }

// Every field is read by name: a threshold renamed in the Python dataclass fails loudly here
// instead of silently keeping the C++ default.
SegmentConfig segment_config_from(const py::dict& d) { return gv2_load::segment_config_from(gn_bind::PyAcc(d)); }

CornerConfig corner_config_from(const py::dict& d) { return gv2_load::corner_config_from(gn_bind::PyAcc(d)); }

VerdictConfig verdict_config_from(const py::dict& d) { return gv2_load::verdict_config_from(gn_bind::PyAcc(d)); }

LocalizeConfig localize_config_from(const py::dict& d) { return gv2_load::localize_config_from(gn_bind::PyAcc(d)); }

// The speed knobs (gate_v2_core.hpp SpeedConfig). An absent "speed" key, or an absent field,
// means OFF -- the Python's behaviour -- NOT the struct's default: the dict says everything.
// flight_client/gate_v2_native.py builds it from speed_defaults() and the DET_V2_* variables,
// so a Python caller gets the deployed defaults unless DET_V2_SPEED=0 asks for the exact port.
py::dict speed_defaults() {
    SpeedConfig s;
    py::dict d;
    d["prune_min_est_side_px"] = s.prune_min_est_side_px;
    d["prune_max_range_m"] = s.prune_max_range_m;
    d["max_candidates"] = s.max_candidates;
    d["detect_budget_ms"] = s.detect_budget_ms;
    d["rank_early_accept"] = s.rank_early_accept;
    d["demote_max_rounds"] = s.demote_max_rounds;
    d["demote_cheap_trials"] = s.demote_cheap_trials;
    d["refine_samples"] = s.refine_samples;
    d["far_bearing_only"] = s.far_bearing_only;
    d["far_bearing_max"] = s.far_bearing_max;
    d["xr_enable"] = s.xr.enable;
    d["xr_max_per_frame"] = s.xr.max_per_frame;
    d["xr_gates"] = s.xr.gates;
    d["xr_explained_min"] = s.xr.explained_min;
    d["xr_min_confirmed"] = s.xr.min_confirmed;
    d["xr_fill_min"] = s.xr.fill_min;
    d["xr_centre_tol_frac"] = s.xr.centre_tol_frac;
    return d;
}

SpeedConfig speed_config_from(const py::dict& cfg) { return gv2_load::speed_config_from(gn_bind::PyAcc(cfg)); }

// The thread count is NOT a speed knob (it changes no output), so it comes in beside the
// speed dict, not inside it: cfg["threads"], -1 = auto (SpeedConfig::threads), and it is
// read whether or not DET_V2_SPEED=0 emptied the speed dict.
SpeedConfig with_threads(SpeedConfig s, const py::dict& cfg) { return gv2_load::with_threads(s, gn_bind::PyAcc(cfg)); }

// ------------------------------------------------------------ conversion --
cv::Mat img_mat(const py::object& o, std::vector<py::object>& keep) {
    ImgArr a = py::cast<ImgArr>(o);
    keep.push_back(a);
    if (a.ndim() != 3 || a.shape(2) != 3) throw std::runtime_error("expected an HxWx3 uint8 image");
    return cv::Mat(static_cast<int>(a.shape(0)), static_cast<int>(a.shape(1)), CV_8UC3,
                   const_cast<uint8_t*>(a.data()));
}

cv::Mat mask_mat(const py::object& o, std::vector<py::object>& keep) {
    ImgArr a = py::cast<ImgArr>(o);
    keep.push_back(a);
    if (a.ndim() != 2) throw std::runtime_error("expected an HxW uint8 mask");
    return cv::Mat(static_cast<int>(a.shape(0)), static_cast<int>(a.shape(1)), CV_8U,
                   const_cast<uint8_t*>(a.data()));
}

py::object tri(const std::optional<bool>& v) {
    return v.has_value() ? py::object(py::bool_(*v)) : py::object(py::none());
}
py::object opt_int(const std::optional<int>& v) {
    return v.has_value() ? py::object(py::int_(*v)) : py::object(py::none());
}

py::array_t<float> pts_f32(const Pts2f& p) {
    py::array_t<float> a({static_cast<py::ssize_t>(p.size()), py::ssize_t(2)});
    float* q = a.mutable_data();
    for (size_t i = 0; i < p.size(); i++) {
        q[2 * i] = p[i].x;
        q[2 * i + 1] = p[i].y;
    }
    return a;
}

Pts2f pts_from(const py::handle& o) {
    Pts2f out;
    if (o.is_none()) return out;
    F32Arr a = py::cast<F32Arr>(o);
    const py::ssize_t n = a.size() / 2;
    out.resize(static_cast<size_t>(n));
    const float* p = a.data();
    for (py::ssize_t i = 0; i < n; i++)
        out[static_cast<size_t>(i)] = cv::Point2f(p[2 * i], p[2 * i + 1]);
    return out;
}

py::array_t<uint8_t> mask_arr(const cv::Mat& m) {
    py::array_t<uint8_t> a({static_cast<py::ssize_t>(m.rows), static_cast<py::ssize_t>(m.cols)});
    uint8_t* d = a.mutable_data();
    for (int r = 0; r < m.rows; r++) std::memcpy(d + static_cast<size_t>(r) * static_cast<size_t>(m.cols),
                                                 m.ptr<uint8_t>(r), static_cast<size_t>(m.cols));
    return a;
}

// The pipeline's own copy of a frame, as a numpy HxWx3 uint8 array: the Python side needs
// the image OBJECT the corners belong to (gate_v2_native.py's one-frame cache is keyed on
// its identity, as gate_detector._v2_frame is).
py::array_t<uint8_t> img_arr(const cv::Mat& m) {
    py::array_t<uint8_t> a({static_cast<py::ssize_t>(m.rows), static_cast<py::ssize_t>(m.cols),
                            py::ssize_t(3)});
    uint8_t* d = a.mutable_data();
    const size_t row = static_cast<size_t>(m.cols) * 3;
    for (int r = 0; r < m.rows; r++) std::memcpy(d + static_cast<size_t>(r) * row, m.ptr(r), row);
    return a;
}

py::tuple cand_tuple(const GateCandidate& c) {
    py::dict t;
    t["left"] = c.touches.left;
    t["right"] = c.touches.right;
    t["top"] = c.touches.top;
    t["bottom"] = c.touches.bottom;
    py::list trace;
    for (size_t i = 0; i < c.trace.size(); i++) trace.append(py::str(c.trace[i]));
    return py::make_tuple(
        c.cid, pts_f32(c.outer_pts), pts_f32(c.outer_all_pts),
        c.hole_pts.has_value() ? py::object(pts_f32(*c.hole_pts)) : py::object(py::none()),
        py::make_tuple(c.bbox[0], c.bbox[1], c.bbox[2], c.bbox[3]), c.area_px, c.hole_area_px, t,
        c.clipped, tri(c.opening_ok), c.est_outer_side_px, opt_int(c.split_from), c.merged_junk,
        mask_arr(c.mask), trace, opt_int(c.nested_in), c.stacked_half);
}

// A Python GateCandidate (duck-typed) -> GateCandidate. The mask is a VIEW on numpy's
// memory, kept alive by `keep` for the duration of the call.
GateCandidate cand_from(const py::handle& o, std::vector<py::object>& keep) {
    GateCandidate c;
    c.cid = py::cast<int>(o.attr("cid"));
    c.outer_pts = pts_from(o.attr("outer_pts"));
    c.outer_all_pts = pts_from(o.attr("outer_all_pts"));
    py::object hp = o.attr("hole_pts");
    if (!hp.is_none()) c.hole_pts = pts_from(hp);
    py::sequence bb = py::reinterpret_borrow<py::sequence>(o.attr("bbox"));
    for (int i = 0; i < 4; i++) c.bbox[i] = py::cast<int>(bb[static_cast<size_t>(i)]);
    c.area_px = py::cast<double>(o.attr("area_px"));
    c.hole_area_px = py::cast<double>(o.attr("hole_area_px"));
    py::dict t = py::cast<py::dict>(o.attr("touches"));
    c.touches.left = t.contains("left") && py::cast<bool>(t["left"]);
    c.touches.right = t.contains("right") && py::cast<bool>(t["right"]);
    c.touches.top = t.contains("top") && py::cast<bool>(t["top"]);
    c.touches.bottom = t.contains("bottom") && py::cast<bool>(t["bottom"]);
    c.clipped = py::cast<bool>(py::bool_(o.attr("clipped")));
    py::object ok = o.attr("opening_ok");
    if (!ok.is_none()) c.opening_ok = py::cast<bool>(py::bool_(ok));
    c.est_outer_side_px = py::cast<double>(o.attr("est_outer_side_px"));
    py::object sf = o.attr("split_from");
    if (!sf.is_none()) c.split_from = py::cast<int>(sf);
    c.merged_junk = py::cast<bool>(py::bool_(o.attr("merged_junk")));
    py::object m = o.attr("mask");
    if (!m.is_none()) {
        ImgArr a = py::cast<ImgArr>(m);
        keep.push_back(a);
        c.mask = cv::Mat(static_cast<int>(a.shape(0)), static_cast<int>(a.shape(1)), CV_8U,
                         const_cast<uint8_t*>(a.data()));
    }
    for (py::handle s : py::cast<py::list>(o.attr("trace"))) c.trace.push_back(py::cast<std::string>(s));
    py::object ni = o.attr("nested_in");
    if (!ni.is_none()) c.nested_in = py::cast<int>(ni);
    // one of the two halves of a STACKED DOUBLE GATE. getattr with a default, not attr():
    // the pure-Python segmenter in the reference tree predates the field.
    c.stacked_half = py::cast<bool>(py::bool_(
        py::getattr(o, "stacked_half", py::bool_(false))));
    return c;
}

py::object pose_tuple(const std::optional<SubsetSolution>& p) {
    if (!p.has_value()) return py::none();
    const SubsetSolution& s = *p;
    py::array_t<double> rvec({py::ssize_t(3), py::ssize_t(1)});
    py::array_t<double> tvec({py::ssize_t(3), py::ssize_t(1)});
    py::array_t<double> R({py::ssize_t(3), py::ssize_t(3)});
    py::array_t<double> n({py::ssize_t(3)});
    py::array_t<bool> used({py::ssize_t(8)});
    py::array_t<double> res({py::ssize_t(8)});
    for (int i = 0; i < 3; i++) {
        rvec.mutable_data()[i] = s.rvec[i];
        tvec.mutable_data()[i] = s.tvec[i];
        n.mutable_data()[i] = s.normal_cam[i];
        for (int j = 0; j < 3; j++) R.mutable_data()[3 * i + j] = s.R(i, j);
    }
    for (int i = 0; i < 8; i++) {
        used.mutable_data()[i] = s.used_mask[static_cast<size_t>(i)];
        res.mutable_data()[i] = s.residuals_px[static_cast<size_t>(i)];
    }
    return py::make_tuple(rvec, tvec, R, n, s.range_m, s.reproj_max_px, s.rms_px, s.n_pts, used,
                          res, s.facing, s.gravity);
}

std::optional<SubsetSolution> pose_from(const py::handle& o) {
    if (o.is_none()) return std::nullopt;
    SubsetSolution s;
    F64Arr rv = py::cast<F64Arr>(o.attr("rvec"));
    F64Arr tv = py::cast<F64Arr>(o.attr("tvec"));
    F64Arr R = py::cast<F64Arr>(o.attr("R"));
    F64Arr n = py::cast<F64Arr>(o.attr("normal_cam"));
    for (int i = 0; i < 3; i++) {
        s.rvec[i] = rv.data()[i];
        s.tvec[i] = tv.data()[i];
        s.normal_cam[i] = n.data()[i];
        for (int j = 0; j < 3; j++) s.R(i, j) = R.data()[3 * i + j];
    }
    s.range_m = py::cast<double>(o.attr("range_m"));
    s.reproj_max_px = py::cast<double>(o.attr("reproj_max_px"));
    s.rms_px = py::cast<double>(o.attr("rms_px"));
    s.n_pts = py::cast<int>(o.attr("n_pts"));
    py::array_t<bool, py::array::c_style | py::array::forcecast> um =
        py::cast<py::array_t<bool, py::array::c_style | py::array::forcecast> >(o.attr("used_mask"));
    F64Arr rp = py::cast<F64Arr>(o.attr("residuals_px"));
    for (int i = 0; i < 8; i++) {
        s.used_mask[static_cast<size_t>(i)] = um.data()[i];
        s.residuals_px[static_cast<size_t>(i)] = rp.data()[i];
    }
    s.facing = py::cast<double>(o.attr("facing"));
    s.gravity = py::cast<bool>(py::bool_(py::getattr(o, "gravity", py::bool_(false))));   // DET_V3_GRAVITY_POSE
    return s;
}

py::tuple gc_tuple(const GateCorners& g) {
    py::array_t<float> uv({py::ssize_t(8), py::ssize_t(2)});
    py::array_t<int64_t> vis({py::ssize_t(8)});     // py vis8 is np.zeros(8, dtype=int)
    py::list src, demoted, reasons;
    for (int i = 0; i < 8; i++) {
        uv.mutable_data()[2 * i] = g.uv8[static_cast<size_t>(i)].x;
        uv.mutable_data()[2 * i + 1] = g.uv8[static_cast<size_t>(i)].y;
        vis.mutable_data()[i] = g.vis8[static_cast<size_t>(i)];
        src.append(py::str(g.src8[static_cast<size_t>(i)]));
    }
    for (size_t i = 0; i < g.demoted.size(); i++) demoted.append(g.demoted[i]);
    for (size_t i = 0; i < g.reasons.size(); i++) reasons.append(py::str(g.reasons[i]));
    // Element 9 is the C++-only `centre_uv` (gate_v2_core.hpp GateCorners): (u, v) for a
    // far_bearing_only emit, None otherwise. gate_v2_native.py attaches it to the Python
    // GateCorners as a plain attribute -- the frozen dataclass has no such field and must
    // not grow one.
    py::object centre = py::none();
    if (std::isfinite(g.centre_uv.x) && std::isfinite(g.centre_uv.y))
        centre = py::make_tuple(static_cast<double>(g.centre_uv.x),
                                static_cast<double>(g.centre_uv.y));
    return py::make_tuple(uv, vis, src, pose_tuple(g.pose), g.pose_trusted, demoted, reasons,
                          cand_tuple(g.cand), centre);
}

// A Python GateCorners (duck-typed) -> GateCorners, for judge_all / the filter when the
// caller did not get the objects from this module's detect_gates_v2.
//
// judge_all and filter_update are called with the objects detect_gates_v2 just returned, so
// this is a C++ -> Python -> C++ round trip per frame. It is a BINDING artifact: the drone's
// PipelineV2 hands the same structs from stage to stage and converts nothing. The mask comes
// back as a view (no copy); the point lists are copied but no stage past the corners reads
// them. It is honest rather than fast, and it keeps the boundary stateless -- the alternative,
// holding the last frame's structs and matching them by identity, makes judge_all's answer
// depend on what was called before it.
GateCorners gc_from(const py::handle& o, std::vector<py::object>& keep) {
    GateCorners g;
    F32Arr uv = py::cast<F32Arr>(o.attr("uv8"));
    py::array_t<int64_t, py::array::c_style | py::array::forcecast> vis =
        py::cast<py::array_t<int64_t, py::array::c_style | py::array::forcecast> >(o.attr("vis8"));
    for (int i = 0; i < 8; i++) {
        g.uv8[static_cast<size_t>(i)] = cv::Point2f(uv.data()[2 * i], uv.data()[2 * i + 1]);
        g.vis8[static_cast<size_t>(i)] = static_cast<int>(vis.data()[i]);
    }
    int k = 0;
    for (py::handle s : py::cast<py::list>(o.attr("src8"))) {
        if (k < 8) g.src8[static_cast<size_t>(k)] = py::cast<std::string>(s);
        k++;
    }
    g.pose = pose_from(o.attr("pose"));
    g.pose_trusted = py::cast<bool>(py::bool_(o.attr("pose_trusted")));
    for (py::handle d : py::cast<py::list>(o.attr("demoted"))) g.demoted.push_back(py::cast<int>(d));
    for (py::handle r : py::cast<py::list>(o.attr("reasons")))
        g.reasons.push_back(py::cast<std::string>(r));
    // The C++-only attribute gate_v2_native.py attaches (gc_tuple element 9). Absent on a
    // GateCorners the frozen Python built, so it is asked for, not demanded; the round trip
    // then preserves it for judge_all / filter_update.
    if (py::hasattr(o, "centre_uv")) {
        py::object cu = o.attr("centre_uv");
        if (!cu.is_none()) {
            std::vector<double> v = py::cast<std::vector<double> >(cu);
            if (v.size() == 2)
                g.centre_uv = cv::Point2f(static_cast<float>(v[0]), static_cast<float>(v[1]));
        }
    }
    g.cand = cand_from(o.attr("cand"), keep);
    return g;
}

// ---------------------------------------------------------------- module --
// --gate-upright (upright.hpp): None -> no Upright (the flown tests), else gate_upright.Upright.as_tuple()'s
// six numbers (down_body, down_cv)
static std::optional<aigp::Upright> upright_of(const py::object& o) {
    if (o.is_none()) return std::nullopt;
    py::sequence t = py::cast<py::sequence>(o);
    if (py::len(t) != 6) throw std::invalid_argument("upright: six numbers (down_body x3, down_cv x3)");
    double v[6];
    for (size_t i = 0; i < 6; i++) v[i] = py::cast<double>(t[i]);
    return aigp::upright_from6(v);
}

class NativeV2 {
public:
    explicit NativeV2(const py::dict& cfg)
        : cam_(k_from(cfg), dist_from(cfg), geti(cfg, "img_w"), geti(cfg, "img_h")),
          pipe_(cam_, mask_config_from(py::cast<py::dict>(cfg["mask"])),
                segment_config_from(py::cast<py::dict>(cfg["segment"])),
                corner_config_from(py::cast<py::dict>(cfg["corners"])),
                verdict_config_from(py::cast<py::dict>(cfg["verdict"])),
                localize_config_from(py::cast<py::dict>(cfg["localize"])),
                with_threads(speed_config_from(cfg), cfg)) {}

    // py gate_corners_v2.detect_gates_v2 -> [gc_tuple]. `strong_o`: the classical detector's
    // `_red_gate_mask` of this frame (HxW uint8, 0/255) when the caller already has it; the
    // segmenter then skips its own, identical, computation (Segmenter::segment_gates strong_in).
    // `want_strong`: return ([gc_tuple], strong_mask) instead, the strong mask being the one
    // this frame was segmented with (computed here or `strong_o`), so the classical detector
    // running next on the same frame can take it (gate_detector._detect_hsv; SPEED.md row 15).
    // The GIL is released for the whole detect: the pool's threads (SpeedConfig::threads)
    // gain nothing otherwise, and the Python side may run its own work meanwhile.
    py::object detect_gates_v2(const py::object& img_o, const py::object& strong_o, bool want_strong,
                               const py::object& up_o) {
        const std::optional<aigp::Upright> up = upright_of(up_o);
        std::vector<py::object> keep;
        cv::Mat img = img_mat(img_o, keep);
        cv::Mat strong;
        if (!strong_o.is_none()) {
            strong = mask_mat(strong_o, keep);
            if (strong.rows != img.rows || strong.cols != img.cols)
                throw std::invalid_argument("detect_gates_v2: strong mask must be HxW of the image");
        }
        std::vector<GateCorners> gcs;
        cv::Mat strong_used;
        {
            py::gil_scoped_release rel;
            gcs = pipe_.detect_gates_v2(img, nullptr, strong, want_strong ? &strong_used : nullptr, up ? &*up : nullptr);
        }
        last_pose_in_.clear();
        for (size_t i = 0; i < gcs.size(); i++)
            last_pose_in_.push_back(PoseIn{{gcs[i].pose_in_sq[0], gcs[i].pose_in_sq[1]},
                                           gcs[i].pose_in_measured, gcs[i].pose_in_complete});
        py::list out;
        for (size_t i = 0; i < gcs.size(); i++) out.append(gc_tuple(gcs[i]));
        if (!want_strong) return std::move(out);
        py::object sm = strong_used.empty() ? py::object(py::none()) : py::object(mask_arr(strong_used));
        return py::make_tuple(out, sm);
    }

    int threads() const { return pipe_.threads(); }
    // the pipeline itself (V2Frame's filter core: its LocalizeFilter, Judge and frame_dom)
    PipelineV2& pipe() { return pipe_; }
    // The GPU dense stage (gate_v2_core.hpp set_dense_gpu / cuda/mask_cuda.hpp): process-wide,
    // so it is a module function below as well; this is the per-core convenience.
    static void set_gpu(bool on) { set_dense_gpu(on); }
    static bool gpu_active() { return dense_gpu(); }

    // py gate_verdict_v2.judge_all -> [(label, score, [reasons])]
    // tools/learned/eval/pose_stage.py: CornerExtractor::pose_stage (step 4 of extract_corners)
    // on the corners of a GateCorners-like object -- its uv8, its vis8 BEFORE any demotion, its
    // src8 and its cand -- with each square's IPPE pair solved from its own four corners when all
    // four are present and none is exactly 'derived'. `complete`: extract_corners' complete-blob
    // flag at step 4. Returns a gc_tuple; the object's own pose, demotions and reasons are ignored.
    // The step-4 inputs of the last detect_gates_v2 call, one per GateCorners, in order: an
    // opaque index for pose_stage(gc, complete, inputs=i, take=...), `take` naming which of them
    // replace what pose_stage would build from the corners -- 's' the squares' IPPE pairs, 'm' the
    // corners before the derivation, 'c' the complete flag. Nothing else reads them.
    int last_pose_inputs() const { return static_cast<int>(last_pose_in_.size()); }

    py::tuple pose_stage(const py::object& g_o, bool complete, int inputs, const std::string& take,
                         const py::object& up_o) {
        const std::optional<aigp::Upright> up = upright_of(up_o);
        std::vector<py::object> keep;
        GateCorners g = gc_from(g_o, keep);
        g.pose.reset();
        g.pose_trusted = false;
        g.demoted.clear();
        g.reasons.clear();
        const CornerExtractor& cx = pipe_.corners();
        const CornerConfig& cfg = cx.cfg();
        std::vector<SubsetSolution> sq_sols[2];
        const int idx[2][4] = {{0, 1, 2, 3}, {4, 5, 6, 7}};
        const double size_m[2] = {cfg.inner_m, cfg.outer_m};
        for (int t = 0; t < 2; t++) {
            cv::Point2d uv4[4];
            bool ok = true;
            for (int k = 0; k < 4; k++) {
                const size_t s = static_cast<size_t>(idx[t][k]);
                const cv::Point2f& p = g.uv8[s];
                if (g.vis8[s] < 1 || !std::isfinite(p.x) || !std::isfinite(p.y) || g.src8[s] == "derived")
                    ok = false;
                uv4[k] = cv::Point2d(static_cast<double>(p.x), static_cast<double>(p.y));
            }
            if (ok) sq_sols[t] = pose::solve_square(uv4, size_m[t], cx.cam());
        }
        std::array<cv::Point2f, 8> measured = g.uv8;
        if (inputs >= 0) {                  // exactly what extract_corners handed step 4
            if (inputs >= static_cast<int>(last_pose_in_.size()))
                throw std::out_of_range("pose_stage: no such step-4 input of the last detect");
            const PoseIn& pi = last_pose_in_[static_cast<size_t>(inputs)];
            if (take.find('s') != std::string::npos) {
                sq_sols[0] = pi.sq[0];
                sq_sols[1] = pi.sq[1];
            }
            if (take.find('m') != std::string::npos) measured = pi.measured;
            if (take.find('c') != std::string::npos) complete = pi.complete;
        }
        std::optional<SubsetSolution> pose_out;
        bool trusted = false;
        std::vector<int> demoted;
        cx.pose_stage(g.uv8, g.vis8, g.src8, g.reasons, sq_sols, measured, complete, pose_out, trusted,
                      demoted, up ? &*up : nullptr);
        g.pose = pose_out;
        g.pose_trusted = trusted;
        g.demoted = demoted;
        return gc_tuple(g);
    }

    py::list judge_all(const py::list& gcs_l, const py::object& img_o) {
        std::vector<py::object> keep;
        cv::Mat img;
        if (!img_o.is_none()) img = img_mat(img_o, keep);
        std::vector<GateCorners> gcs;
        gcs.reserve(gcs_l.size());
        for (py::handle h : gcs_l) gcs.push_back(gc_from(h, keep));
        std::vector<Verdict> v;
        {
            py::gil_scoped_release rel;
            v = pipe_.judge_all(gcs, img);   // the frame's dom, shared through PipelineV2
        }
        py::list out;
        for (size_t i = 0; i < v.size(); i++) {
            py::list reasons;
            for (size_t j = 0; j < v[i].reasons.size(); j++) reasons.append(py::str(v[i].reasons[j]));
            out.append(py::make_tuple(v[i].label, v[i].score, reasons));
        }
        return out;
    }

    // py gate_localize_filter_v2.LocalizeFilter.update -> [(usable, reason)]
    py::list filter_update(int k, const py::list& gcs_l, const py::list& labels_l, double fx,
                           const py::object& img_o, const py::object& up_o) {
        const std::optional<aigp::Upright> up = upright_of(up_o);
        std::vector<py::object> keep;
        cv::Mat img;
        if (!img_o.is_none()) img = img_mat(img_o, keep);
        std::vector<GateCorners> gcs;
        gcs.reserve(gcs_l.size());
        for (py::handle h : gcs_l) gcs.push_back(gc_from(h, keep));
        std::vector<std::string> labels;
        labels.reserve(labels_l.size());
        for (py::handle h : labels_l) labels.push_back(py::cast<std::string>(h));
        std::vector<std::pair<bool, std::string> > res;
        {
            py::gil_scoped_release rel;
            ProfTimer t(PV_FILTER);   // PipelineV2::localize's stage timer, for this entry point
            res = pipe_.filter().update(k, gcs, labels, fx, img, pipe_.judge(),
                                        pipe_.frame_dom(img), up ? &*up : nullptr);
        }
        py::list out;
        for (size_t i = 0; i < res.size(); i++)
            out.append(py::make_tuple(res[i].first, py::str(res[i].second)));
        return out;
    }

    void filter_reset() { pipe_.filter().reset(); }
    // anygap DET_V2_SIZE_ANGULAR (gate_v2_core.hpp LocalizeFilter::set_size_angular): the size
    // test from subtended angle, with this core's own camera (K + dist).
    void filter_set_size_angular(bool on) { pipe_.filter().set_size_angular(on ? &cam_ : nullptr); }

    // ------------------------------------------------- frame pipelining (opt-in) --
    // gate_v2_core.hpp PipelineV2Async: submit frame k, poll frame k-1. The pipeline is
    // created on the first submit and owned here.
    //
    // NOT to be interleaved with the synchronous methods above while frames are in flight:
    // they share this PipelineV2 -- frame_dom's one-frame cache, the segmenter's pool, the
    // filter's tracks -- and the two stage threads have it until the last frame is polled.
    // The Python wrapper enforces the useful case by caching the polled frame's result and
    // answering detect_gates_v2 / judge_all for THAT frame out of the cache.
    long pipeline_submit(const py::object& img_o, double t_cap, const py::object& strong_o,
                         const py::object& up_o) {
        const std::optional<aigp::Upright> up = upright_of(up_o);
        std::vector<py::object> keep;
        cv::Mat img = img_mat(img_o, keep);
        cv::Mat strong;
        if (!strong_o.is_none()) {
            strong = mask_mat(strong_o, keep);
            if (strong.rows != img.rows || strong.cols != img.cols)
                throw std::invalid_argument("pipeline_submit: strong mask must be HxW of the image");
        }
        if (!async_) async_.reset(new PipelineV2Async(pipe_));
        // The GIL goes while the frame is copied and while the producer waits for room in
        // the queue; the caller must not touch the array until this returns (the copy reads
        // it), which is the same rule detect_gates_v2 already has.
        py::gil_scoped_release rel;
        return async_->submit(img, t_cap, strong, up ? &*up : nullptr);
    }

    // None, or (seq, t_cap, img, [gc_tuple], [verdict_tuple], strong|None, seg_ms, cor_ms),
    // in submission order. `img` is the pipeline's own copy: the frame the corners belong to.
    py::object pipeline_poll(bool wait) {
        if (!async_) return py::none();
        std::optional<AsyncResult> r;
        {
            py::gil_scoped_release rel;
            r = async_->poll(wait);              // rethrows this frame's exception, if any
        }
        if (!r.has_value()) return py::none();
        py::list gl;
        for (size_t i = 0; i < r->gcs.size(); i++) gl.append(gc_tuple(r->gcs[i]));
        py::list vl;
        for (size_t i = 0; i < r->verdicts.size(); i++) {
            py::list reasons;
            for (size_t j = 0; j < r->verdicts[i].reasons.size(); j++)
                reasons.append(py::str(r->verdicts[i].reasons[j]));
            vl.append(py::make_tuple(r->verdicts[i].label, r->verdicts[i].score, reasons));
        }
        py::object sm = r->strong.empty() ? py::object(py::none())
                                          : py::object(mask_arr(r->strong));
        return py::make_tuple(r->seq, r->t_cap, img_arr(r->img), gl, vl, sm, r->seg_ms, r->cor_ms);
    }

    int pipeline_pending() const { return async_ ? async_->pending() : 0; }

    void pipeline_stop() {
        if (!async_) return;
        py::gil_scoped_release rel;
        hz_ = async_->throughput_hz();
        async_->stop();
        async_.reset();                          // a later submit starts a fresh pipeline
    }

    double pipeline_throughput_hz() const { return async_ ? async_->throughput_hz() : hz_; }

    // ---- DIAGNOSTIC ONLY (no behaviour change) -------------------------------------
    // The segmenter's own reject list for this frame: every connected component it looked at
    // and threw away before a GateCandidate existed, as (x1, y1, x2, y2, reason).  It is the
    // half of the pipeline Python cannot otherwise see -- detect_gates_v2 returns one entry
    // per SURVIVING candidate (pruned ones included, with their reasons), so the components
    // that never became candidates are invisible without this.  Nothing on the flight path
    // calls it; it exists so `no v2 candidate on the blob` can be split into "segmentation
    // produced nothing here" and "a named pre-candidate filter killed it".
    py::list segment_rejected(const py::object& img_o) {
        std::vector<py::object> keep;
        cv::Mat img = img_mat(img_o, keep);
        SegmentDebug dbg;
        {
            py::gil_scoped_release rel;
            (void)pipe_.segment(img, cv::Mat(), nullptr, &dbg);
        }
        py::list out;
        for (size_t i = 0; i < dbg.rejected.size(); i++) {
            const std::array<int, 4>& b = dbg.rejected[i].first;
            out.append(py::make_tuple(b[0], b[1], b[2], b[3], py::str(dbg.rejected[i].second)));
        }
        return out;
    }

    // (strong, mask): the segmenter's strong mask and the hysteresis-grown mask it segments,
    // for checks only (docs/V3_XRAY.md 5f: DET_V3_SEG_CHROMA's superset property).
    py::tuple segment_masks(const py::object& img_o) {
        std::vector<py::object> keep;
        cv::Mat img = img_mat(img_o, keep);
        SegmentDebug dbg;
        {
            py::gil_scoped_release rel;
            (void)pipe_.segment(img, cv::Mat(), nullptr, &dbg);
        }
        return py::make_tuple(mask_arr(dbg.strong_mask), mask_arr(dbg.mask));
    }

    py::dict profile(bool reset) {
        py::dict d;
        for (int i = 0; i < PV_N; i++) d[kProfNames[i]] = prof[i];
        for (int i = 0; i < PC_N; i++) d[kCountNames[i]] = pcount[i];
        if (reset) {
            for (int i = 0; i < PV_N; i++) prof[i] = 0.0;
            for (int i = 0; i < PC_N; i++) pcount[i] = 0.0;
        }
        return d;
    }
    void set_profile(bool on) { prof_on = on; }
    // DET_V3_UNION_ARMS' frame gate, one (w_px, nocand, fired) per frame since the last call
    py::list union_gate_hist() {
        py::list out;
        for (const auto& r : pipe_.take_union_gate_hist()) out.append(py::make_tuple(r.w_px, r.nocand, r.fired));
        return out;
    }
    py::list last_work() const {
        py::list out;
        for (int v : pipe_.last_work()) out.append(v);
        return out;
    }

private:
    struct PoseIn {
        std::vector<SubsetSolution> sq[2];
        std::array<cv::Point2f, 8> measured;
        bool complete;
    };
    std::vector<PoseIn> last_pose_in_;
    static cv::Matx33d k_from(const py::dict& d) {
        F64Arr a = py::cast<F64Arr>(d["K"]);
        cv::Matx33d K;
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) K(i, j) = a.data()[3 * i + j];
        return K;
    }
    static cv::Mat dist_from(const py::dict& d) {
        if (d["dist"].is_none()) return cv::Mat();
        F64Arr a = py::cast<F64Arr>(d["dist"]);
        return cv::Mat(1, static_cast<int>(a.size()), CV_64F, const_cast<double*>(a.data())).clone();
    }
    Cam cam_;
    PipelineV2 pipe_;
    std::unique_ptr<PipelineV2Async> async_;     // created on the first pipeline_submit
    double hz_ = 0.0;                            // the last pipeline's throughput, after stop
};


// ------------------------------------------------ stage 4a: v2's half of observe_all --
// gate_detector._v2_published in C++ (publish_v2.cpp). Owns the filter pipeline the flown
// gate_detector's LocalizeFilter object owned (its own core: its own tracks), built from the
// same config dict; `cam` is gate_native.config(gd)'s dict, of which the camera fields are read.
gn::Config cam_from(const py::dict& d) { return gv2_load::cam_from(gn_bind::PyAcc(d)); }

PublishConfig publish_config_from(const py::dict& d) { return gv2_load::publish_config_from(gn_bind::PyAcc(d)); }

py::object opt_str(const std::optional<std::string>& s) {
    return s ? py::object(py::str(*s)) : py::object(py::none());
}

// One V2Obs as the tuple gate_v2_native._v2_obs builds a GateObservation from.
py::tuple v2obs_tuple(const V2Obs& o) {
    py::array_t<double> pos(3), bbox(4);
    for (int i = 0; i < 3; i++) pos.mutable_data()[i] = o.pos[i];
    py::object normal = py::none();
    if (o.has_normal) {
        py::array_t<double> n(3);
        for (int i = 0; i < 3; i++) n.mutable_data()[i] = o.normal[i];
        normal = n;
    }
    py::object corners = py::none();
    if (o.has_corners) {
        py::array_t<double> c({4, 2});
        for (int i = 0; i < 8; i++) c.mutable_data()[i] = o.corners[i];
        corners = c;
    }
    py::array_t<float> uv({8, 2});
    for (int i = 0; i < 16; i++) uv.mutable_data()[i] = o.uv8[i];
    py::list vis;
    for (int i = 0; i < 8; i++) vis.append(o.vis8[i]);
    py::object center = o.has_center ? py::object(py::make_tuple(o.center[0], o.center[1])) : py::object(py::none());
    py::tuple b = py::make_tuple(o.bbox[0], o.bbox[1], o.bbox[2], o.bbox[3]);
    py::list t;
    t.append(static_cast<long>(o.gc));
    t.append(o.range_m);
    t.append(o.az);
    t.append(o.el);
    t.append(pos);
    t.append(b);
    t.append(py::str(o.method));
    t.append(normal);
    t.append(corners);
    t.append(o.has_reproj ? py::object(py::float_(o.reproj)) : py::object(py::none()));
    t.append(o.area_px);
    t.append(o.range_trusted);
    t.append(o.has_sigma ? py::object(py::float_(o.range_sigma)) : py::object(py::none()));
    t.append(center);
    t.append(o.opening_center);
    t.append(tri(o.opening_verified));
    t.append(uv);
    t.append(vis);
    t.append(o.pose_trusted);
    t.append(py::str(o.verdict));
    t.append(o.verdict_score);
    t.append(opt_str(o.verdict_reason));
    t.append(o.n_corners);
    t.append(o.has_reproj ? py::object(py::float_(o.reproj_max)) : py::object(py::none()));
    t.append(o.merged_junk);
    t.append(opt_int(o.split_from));
    t.append(o.far_bearing);
    t.append(o.stacked_half);
    t.append(opt_str(o.localize_reason));
    return py::tuple(t);
}

class V2Frame {
public:
    V2Frame(const py::dict& filter_cfg, const py::dict& publish_cfg, const py::dict& cam)
        : flt_(filter_cfg), pub_(publish_config_from(publish_cfg), cam_from(cam), flt_.pipe()) {}

    // _v2_published: gcs are the frame's Python GateCorners (the round trip the flown filter
    // made, gc_from), verdicts [(label, score, first_reason)] as gate_detector._v2_judge makes
    // them. -> ([v2obs_tuple, ...] (the whole list), [published index, ...], truncated_at,
    //           demoted, capped, filter_ran, filter_error | None)
    py::tuple publish(const py::list& gcs_l, const py::list& verdicts_l, const py::object& img_o,
                      double budget_ms, const py::object& up_o) {
        const std::optional<aigp::Upright> up = upright_of(up_o);
        std::vector<py::object> keep;
        cv::Mat img = img_mat(img_o, keep);
        std::vector<GateCorners> gcs;
        gcs.reserve(gcs_l.size());
        for (py::handle h : gcs_l) gcs.push_back(gc_from(h, keep));
        std::vector<V2Verdict> vs;
        for (py::handle h : verdicts_l) {
            py::sequence s = py::reinterpret_borrow<py::sequence>(h);
            V2Verdict v;
            v.label = py::cast<std::string>(s[0]);
            v.score = py::cast<double>(s[1]);
            if (s.size() > 2 && !s[2].is_none()) v.reason = py::cast<std::string>(s[2]);
            vs.push_back(std::move(v));
        }
        PublishResult r;
        {
            py::gil_scoped_release rel;
            r = pub_.publish(gcs, vs, img, budget_ms, up ? &*up : nullptr);
        }
        py::list all, pubd;
        for (const V2Obs& o : r.all) all.append(v2obs_tuple(o));
        for (int i : r.published) pubd.append(i);
        return py::make_tuple(all, pubd, r.truncated_at, r.demoted, r.capped, r.filter_ran,
                              opt_str(r.filter_error));
    }

    int filter_k() const { return pub_.filter_k(); }

private:
    NativeV2 flt_;
    V2Publisher pub_;
};


// ------------------------------------------- stage 4b: observe_all's V1pV2 branch --
// One gn::Obs as gate_native.cpp's obs_tuple, which gate_native.NativeGateDetector._obs builds
// the GateObservation from (the same function, so the classical rows come out as they flew).
py::object classical_obs_tuple(const gn::Obs& o) {
    auto arr_ = [](const double* v, std::vector<py::ssize_t> shape) {
        py::array_t<double> a(shape);
        std::copy(v, v + a.size(), a.mutable_data());
        return a;
    };
    auto opt_s = [](const std::string& s) { return s.empty() ? py::object(py::none()) : py::object(py::str(s)); };
    auto tri_ = [](int v) { return v < 0 ? py::object(py::none()) : py::object(py::bool_(v == 1)); };
    return py::make_tuple(
        static_cast<int>(o.kind), o.method, o.range_m, o.az, o.el, arr_(o.pos, {3}),
        o.has_normal ? py::object(arr_(o.normal, {3})) : py::object(py::none()),
        o.has_corners ? py::object(arr_(o.corners, {4, 2})) : py::object(py::none()),
        o.has_reproj ? py::object(py::float_(o.reproj)) : py::object(py::none()), o.reliable, o.range_trusted,
        o.opening_center, tri_(o.opening_verified),
        o.has_sigma ? py::object(py::float_(o.range_sigma)) : py::object(py::none()),
        o.has_center ? py::object(py::make_tuple(o.center[0], o.center[1])) : py::object(py::none()),
        opt_s(o.nf_feature), opt_s(o.nf_scale_src), o.median_dt, o.inlier_frac);
}

FrameConfig frame_config_from(const py::dict& d) { return gv2_load::frame_config_from(gn_bind::PyAcc(d)); }

class FrameV2 {
public:
    FrameV2(const py::dict& filter_cfg, const py::dict& publish_cfg, const py::dict& frame_cfg,
            const py::dict& classical)
        : flt_(filter_cfg),
          fr_(frame_config_from(frame_cfg), gn_bind::config_from(classical), publish_config_from(publish_cfg),
              flt_.pipe()) {}

    // observe_all(dets, img) under V1pV2. -> (mask, [(x1, y1, x2, y2, area, clipped, opening_ok)],
    //   first: [(det | -1, obs_tuple | None, partial | None, (demoted, localize_reason))],
    //   vis_truncated_at, v2: [v2obs_tuple], published, v2_truncated_at, demoted, capped,
    //   filter_error | None, out: [(0 | 1, index)], (stacked, tall, far))
    py::tuple frame(const py::object& img_o, const py::object& strong_o, const py::tuple& inst_t,
                    const py::list& gcs_l, const py::list& verdicts_l, double v2_budget_ms,
                    const py::object& up_o) {
        const std::optional<aigp::Upright> up = upright_of(up_o);
        std::vector<py::object> keep;
        cv::Mat img = img_mat(img_o, keep);
        cv::Mat strong;
        if (!strong_o.is_none()) {
            strong = mask_mat(strong_o, keep);
            if (strong.rows != img.rows || strong.cols != img.cols)
                throw std::invalid_argument("frame: strong mask must be HxW of the image");
        }
        const gn::Inst inst = gn_bind::inst_from(inst_t);
        std::vector<GateCorners> gcs;
        gcs.reserve(gcs_l.size());
        for (py::handle h : gcs_l) gcs.push_back(gc_from(h, keep));
        std::vector<V2Verdict> vs;
        for (py::handle h : verdicts_l) {
            py::sequence s = py::reinterpret_borrow<py::sequence>(h);
            V2Verdict v;
            v.label = py::cast<std::string>(s[0]);
            v.score = py::cast<double>(s[1]);
            if (s.size() > 2 && !s[2].is_none()) v.reason = py::cast<std::string>(s[2]);
            vs.push_back(std::move(v));
        }
        FrameResult r;
        {
            py::gil_scoped_release rel;
            r = fr_.frame(img, strong, inst, gcs, vs, v2_budget_ms, up ? &*up : nullptr);
        }
        py::list rows;
        for (const gn::DetOut& d : r.dets)
            rows.append(py::make_tuple(d.x1, d.y1, d.x2, d.y2, d.area, d.clipped, tri(
                d.opening_ok < 0 ? std::optional<bool>() : std::optional<bool>(d.opening_ok == 1))));
        py::list first;
        for (const ClassicalObs& c : r.first) {
            py::object ot = py::none(), pt = py::none();
            if (c.det >= 0) {
                ot = classical_obs_tuple(c.obs);
            } else {
                py::array_t<double> pos(3), nrm(3);
                for (int k = 0; k < 3; k++) {
                    pos.mutable_data()[k] = c.p_pos[k];
                    nrm.mutable_data()[k] = c.p_normal[k];
                }
                pt = py::make_tuple(c.ring, c.p_range, c.p_az, c.p_el, pos, nrm, c.p_rms, c.p_sigma,
                                    py::make_tuple(c.p_center[0], c.p_center[1]), c.p_feature, c.p_sigma_np,
                                    py::make_tuple(c.bbox[0], c.bbox[1], c.bbox[2], c.bbox[3]), c.area_px, c.p_cond_sigma);
            }
            const bool demoted = c.normal_dropped;
            first.append(py::make_tuple(c.det, ot, pt, py::make_tuple(demoted, opt_str(c.localize_reason))));
        }
        py::list all, pubd, out;
        for (const V2Obs& o : r.v2.all) all.append(v2obs_tuple(o));
        for (int i : r.v2.published) pubd.append(i);
        for (const auto& e : r.out) out.append(py::make_tuple(e.first, e.second));
        return py::make_tuple(mask_arr(r.mask), rows, first, r.vis_truncated_at, all, pubd, r.v2.truncated_at,
                              r.v2.demoted, r.v2.capped, opt_str(r.v2.filter_error), out,
                              py::make_tuple(r.stacked, r.tall, r.far));
    }

    int filter_k() const { return fr_.filter_k(); }

private:
    NativeV2 flt_;
    FrameV1pV2 fr_;
};

// ---------------------------------------- the frame driver (the ROS detector node's) --
// gv2::FrameDriver (frame_driver.hpp): a frame to its sightings with no Python in between. Bound
// only so flight_client/test_frame_driver_native.py can hold it to the flown detector class.
class PyFrameDriver {
public:
    explicit PyFrameDriver(const py::dict& cfg) : d_(gv2_load::driver_config_from(gn_bind::PyAcc(cfg))) {}

    // -> ([(pos, normal | None, range_trusted, range_sigma_m | None, reproj_px, area_px, method,
    //       opening_center)], candidates, filter_k)
    py::tuple frame(const py::object& img_o, const py::object& hint_o, const py::object& up_o) {
        const std::optional<aigp::Upright> up = upright_of(up_o);
        std::vector<py::object> keep;
        cv::Mat img = img_mat(img_o, keep);
        // DET_RS_CORRECT: (omega_body[3], v_body[3]) or a rolling_shutter.MotionHint tuple
        // (t_cap, omega_body, v_body[, source]); None = no hint
        MotionHint hint;
        const bool has_hint = !hint_o.is_none();
        if (has_hint) {
            py::sequence t = py::cast<py::sequence>(hint_o);
            const size_t o = py::len(t) >= 3 && !py::isinstance<py::sequence>(t[0]) ? 1 : 0;
            py::sequence w = py::cast<py::sequence>(t[o]), v = py::cast<py::sequence>(t[o + 1]);
            for (int i = 0; i < 3; i++) {
                hint.omega_body[i] = py::cast<double>(w[i]);
                hint.v_body[i] = py::cast<double>(v[i]);
            }
        }
        DriverFrame r;
        {
            py::gil_scoped_release rel;
            r = d_.frame(img, has_hint ? &hint : nullptr, up ? &*up : nullptr);
        }
        py::list out;
        for (const SightingOut& s : r.sightings) {
            py::array_t<double> pos(3);
            for (int i = 0; i < 3; i++) pos.mutable_data()[i] = s.pos[i];
            py::object normal = py::none();
            if (s.has_normal) {
                py::array_t<double> n(3);
                for (int i = 0; i < 3; i++) n.mutable_data()[i] = s.normal[i];
                normal = n;
            }
            out.append(py::make_tuple(pos, normal, s.range_trusted,
                                      s.has_sigma ? py::object(py::float_(s.range_sigma)) : py::object(py::none()),
                                      s.reproj_px, s.area_px, s.method, s.opening_center));
        }
        return py::make_tuple(out, r.n_candidates, d_.filter_k());
    }

    // DIAGNOSTIC (the milestone videos, tools/sim_racing/milestone_video.py): frame() as the ROS detector node
    // calls it -- the Upright made from the frame's level roll / pitch and the mount tilt by aigp::upright_from_rp,
    // exactly gate_detector_node.on_image's (`roll` None: no Upright, the flown body tests) -- and, beside each
    // published sighting, the picture-side numbers it came from: which list (classical / partial / v2), its bbox,
    // its centre, its 4 corners (TL TR BR BL, tap px) and v2's 8 (outer 4 then inner 4, NaN absent) with their
    // visibility. Nothing the driver computes changes; this only reads FrameResult.
    py::tuple frame_detail(const py::object& img_o, const py::object& roll_o, double pitch, double camera_tilt_rad) {
        std::optional<aigp::Upright> up;
        if (!roll_o.is_none()) up = aigp::upright_from_rp(py::cast<double>(roll_o), pitch, camera_tilt_rad);
        std::vector<py::object> keep;
        cv::Mat img = img_mat(img_o, keep);
        DriverFrame r;
        {
            py::gil_scoped_release rel;
            r = d_.frame(img, nullptr, up ? &*up : nullptr);
        }
        auto vec = [](const double* v, int n) {
            py::list l;
            for (int i = 0; i < n; i++) l.append(v[i]);
            return l;
        };
        py::list out;
        for (size_t k = 0; k < r.sightings.size(); k++) {
            const SightingOut& s = r.sightings[k];
            py::dict d;
            d["pos"] = vec(s.pos, 3);
            d["range_trusted"] = s.range_trusted;
            d["reproj_px"] = s.reproj_px;
            d["method"] = s.method;
            d["has_normal"] = s.has_normal;
            d["normal"] = vec(s.normal, 3);
            if (s.has_cov) {                      // --gate-map-pose-cov or the stack stage (one field, two keys)
                d["pose_cov"] = vec(s.cov, 9);    // the stack stage's key
                d["cov"] = vec(s.cov, 9);         // the annotator's key
                d["normal_sigma"] = s.normal_sigma;
            }
            if (!s.note.empty()) d["note"] = s.note;
            if (k >= r.result.out.size()) {                      // the stack stage's own sighting (appended)
                d["src"] = "stack";
                d["bbox"] = vec(s.bbox, 4);
                out.append(d);
                continue;
            }
            const std::pair<int, int>& e = r.result.out[k];
            if (e.first == 0) {
                const ClassicalObs& c = r.result.first[static_cast<size_t>(e.second)];
                d["src"] = c.det < 0 ? "partial" : "classical";
                d["bbox"] = vec(c.bbox, 4);
                if (c.det >= 0 && c.obs.has_corners) d["corners4"] = vec(c.obs.corners, 8);
                if (c.det >= 0 && c.obs.has_center) d["center"] = vec(c.obs.center, 2);
                if (c.det < 0) d["center"] = vec(c.p_center, 2);
            } else {
                const V2Obs& o = r.result.v2.all[static_cast<size_t>(e.second)];
                d["src"] = "v2";
                d["bbox"] = vec(o.bbox, 4);
                if (o.has_corners) d["corners4"] = vec(o.corners, 8);
                if (o.has_center) d["center"] = vec(o.center, 2);
                py::list uv, vis;
                for (int i = 0; i < 16; i++) uv.append(static_cast<double>(o.uv8[i]));
                for (int i = 0; i < 8; i++) vis.append(o.vis8[i]);
                d["uv8"] = uv;
                d["vis8"] = vis;
            }
            out.append(d);
        }
        return py::make_tuple(out, r.n_candidates, r.total_ms);
    }

private:
    FrameDriver d_;
};

// the per-fix pose covariance on its own (pose_cov.hpp), bound so flight_client/test_pose_cov_native.py can hold it to
// flight_client/pose_uncertainty.py on the same observations. annotate(dict) -> dict | None
class PyPoseCov {
public:
    explicit PyPoseCov(const py::dict& cfg) : a_(gv2_load::pose_cov_config_from(gn_bind::PyAcc(cfg))) {}

    py::object annotate(const py::dict& o) const {
        pc::Input in;
        auto f64 = [&](const char* k) { return py::cast<py::array_t<double, py::array::c_style | py::array::forcecast>>(o[k]); };
        if (o.contains("uv8") && !o["uv8"].is_none()) {
            auto u = f64("uv8");
            if (u.size() != 16) throw std::invalid_argument("uv8: 8 x 2");
            in.has_uv8 = true;
            for (int i = 0; i < 16; i++) in.uv8[i] = u.data()[i];
        }
        if (o.contains("corners_px") && !o["corners_px"].is_none()) {
            auto u = f64("corners_px");
            if (u.size() != 8) throw std::invalid_argument("corners_px: 4 x 2");
            in.has_c4 = true;
            for (int i = 0; i < 8; i++) in.c4[i] = u.data()[i];
        }
        in.method = py::cast<std::string>(o["method"]);
        in.range_trusted = py::cast<bool>(o["range_trusted"]);
        auto pos = f64("pos");
        for (int i = 0; i < 3; i++) in.pos[i] = pos.data()[i];
        if (o.contains("normal") && !o["normal"].is_none()) {
            auto n = f64("normal");
            in.has_normal = true;
            for (int i = 0; i < 3; i++) in.normal[i] = n.data()[i];
        }
        in.reproj_px = o.contains("reproj_px") && !o["reproj_px"].is_none() ? py::cast<double>(o["reproj_px"]) : std::numeric_limits<double>::quiet_NaN();
        in.area_px = o.contains("area_px") && !o["area_px"].is_none() ? py::cast<double>(o["area_px"]) : 0.0;
        if (o.contains("partial_range_sigma_m") && !o["partial_range_sigma_m"].is_none()) {
            in.has_partial_sigma = true;
            in.partial_sigma = py::cast<double>(o["partial_range_sigma_m"]);
        }
        if (o.contains("conf8") && !o["conf8"].is_none()) {
            auto c = f64("conf8");
            in.has_conf8 = true;
            for (int i = 0; i < 8; i++) in.conf8[i] = c.data()[i];
        }
        const pc::Output r = a_.annotate(in);
        if (!r.ok) return py::none();
        py::array_t<double> cov({3, 3});
        for (int i = 0; i < 9; i++) cov.mutable_data()[i] = r.cov[i];
        py::dict d;
        d["cov"] = cov;
        d["normal_sigma"] = r.normal_sigma;
        d["sigma_range_m"] = r.sigma_range_m;
        d["n_pts"] = r.n_pts;
        d["inflate"] = r.inflate;
        d["fit_gap_m"] = r.fit_gap_m;
        return d;
    }

private:
    pc::Annotator a_;
};

}  // namespace


// --- DET_RS_CORRECT: the rolling-shutter correction's kernels (rolling_shutter.cpp), called per
// observation by gate_detector.GateDetector.rs_correct when DET_V2_NATIVE is on
// (flight_client/rolling_shutter.py is the reference; test_rolling_shutter.py holds them equal).
namespace rsb {

Cam cam_of(const F64Arr& K, const py::object& dist, int w, int h) {
    cv::Matx33d k;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) k(i, j) = K.data()[3 * i + j];
    cv::Mat d;
    if (!dist.is_none()) {
        F64Arr a = py::cast<F64Arr>(dist);
        d = cv::Mat(1, static_cast<int>(a.size()), CV_64F, const_cast<double*>(a.data())).clone();
    }
    return Cam(k, d, w, h);
}

cv::Vec3d vec3(const F64Arr& a) {
    if (a.size() != 3) throw std::invalid_argument("rolling shutter: a 3-vector");
    return cv::Vec3d(a.data()[0], a.data()[1], a.data()[2]);
}

Pts2d pts2(const F64Arr& a) {
    if (a.size() % 2) throw std::invalid_argument("rolling shutter: an (N, 2) array");
    Pts2d p(a.size() / 2);
    for (size_t i = 0; i < p.size(); i++) p[i] = cv::Point2d(a.data()[2 * i], a.data()[2 * i + 1]);
    return p;
}

py::array_t<double> arr_pts(const Pts2d& p) {
    py::array_t<double> a({static_cast<py::ssize_t>(p.size()), py::ssize_t(2)});
    double* d = a.mutable_data();
    for (size_t i = 0; i < p.size(); i++) {
        d[2 * i] = p[i].x;
        d[2 * i + 1] = p[i].y;
    }
    return a;
}

py::array_t<double> arr33(const cv::Matx33d& M) {
    py::array_t<double> a({py::ssize_t(3), py::ssize_t(3)});
    double* d = a.mutable_data();
    for (int i = 0; i < 9; i++) d[i] = M.val[i];
    return a;
}

py::array_t<double> arr3(const cv::Vec3d& v) {
    py::array_t<double> a(py::ssize_t(3));
    double* d = a.mutable_data();
    for (int i = 0; i < 3; i++) d[i] = v[i];
    return a;
}

}  // namespace rsb

// ------------------------------------------------ gate 9 as one rigid object (stack_rigid.cpp, stack_stage.cpp)
namespace stack_bind {

using namespace gv2::stack;

cv::Matx33d k_of(const F64Arr& K) {
    if (K.size() != 9) throw std::invalid_argument("stack: K is 3x3");
    cv::Matx33d k;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) k(i, j) = K.data()[3 * i + j];
    return k;
}

cv::Mat dist_of(const py::object& d) {
    if (d.is_none()) return cv::Mat();
    F64Arr a = py::cast<F64Arr>(d);
    return cv::Mat(1, static_cast<int>(a.size()), CV_64F, const_cast<double*>(a.data())).clone();
}

// a CornerSet from (uv8 (8, 2), vis8 (8,), src8 [8 str], bbox (4,))
std::vector<CornerSet> sets_of(const py::sequence& seq) {
    std::vector<CornerSet> out;
    for (py::handle h : seq) {
        py::sequence t = py::cast<py::sequence>(h);
        F64Arr uv = py::cast<F64Arr>(t[0]);
        F64Arr vis = py::cast<F64Arr>(t[1]);
        py::sequence src = py::cast<py::sequence>(t[2]);
        F64Arr bb = py::cast<F64Arr>(t[3]);
        if (uv.size() != 16 || vis.size() != 8 || bb.size() != 4 || py::len(src) != 8)
            throw std::invalid_argument("stack: a corner set is (uv8 (8, 2), vis8 (8,), src8 [8], bbox (4,))");
        CornerSet cs;
        for (int s = 0; s < 8; s++) {
            cs.uv8[static_cast<size_t>(s)] = cv::Point2d(uv.data()[2 * s], uv.data()[2 * s + 1]);
            cs.vis8[static_cast<size_t>(s)] = static_cast<int>(vis.data()[s]);
            cs.src8[static_cast<size_t>(s)] = py::cast<std::string>(src[static_cast<size_t>(s)]);
        }
        for (int i = 0; i < 4; i++) cs.bbox[i] = bb.data()[i];
        out.push_back(cs);
    }
    return out;
}

py::list list3(const cv::Vec3d& v) {
    py::list l;
    for (int i = 0; i < 3; i++) l.append(v[i]);
    return l;
}

py::dict fit_dict(const Fit& f) {
    py::dict d;
    d["ok"] = f.ok;
    d["reason"] = f.reason;
    d["has_pose"] = f.has_pose;
    d["rms_px"] = f.rms_px;
    d["max_px"] = f.max_px;
    d["n_obs"] = f.n_obs;
    d["n_used"] = f.n_used;
    d["n_distinct"] = f.n_distinct;
    d["used_ids"] = f.used_ids;
    d["obs_ids"] = f.obs_ids;
    d["obs_set"] = f.obs_set;
    d["chi2_scale"] = f.chi2_scale;
    d["cost"] = f.cost;
    d["alt_cost"] = f.alt_cost;
    d["ambiguous"] = f.ambiguous;
    d["anchor"] = std::string(1, f.anchor);
    d["up_cos"] = f.up_cos;
    d["tilt"] = f.tilt;
    d["n_sets_used"] = f.n_sets_used;
    d["n_relabelled"] = f.n_relabelled;
    if (f.has_pose) {
        py::array_t<double> R({3, 3}), cov({6, 6});
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) R.mutable_data()[3 * i + j] = f.R(i, j);
        for (int i = 0; i < 6; i++)
            for (int j = 0; j < 6; j++) cov.mutable_data()[6 * i + j] = f.cov6(i, j);
        d["R"] = R;
        d["cov6"] = cov;
        d["t"] = list3(f.t);
        d["range_sigma_b"] = f.range_sigma('b');
        d["range_sigma_t"] = f.range_sigma('t');
        d["centre_cam_b"] = list3(f.centre_cam('b'));
        d["centre_cam_t"] = list3(f.centre_cam('t'));
        d["normal_sigma_rad"] = f.normal_sigma_rad();
    }
    return d;
}

py::dict sighting_dict(const SightingOut& s) {
    py::dict d;
    d["pos"] = list3(cv::Vec3d(s.pos[0], s.pos[1], s.pos[2]));
    d["normal"] = s.has_normal ? py::object(list3(cv::Vec3d(s.normal[0], s.normal[1], s.normal[2]))) : py::object(py::none());
    d["range_trusted"] = s.range_trusted;
    d["range_sigma"] = s.has_sigma ? py::object(py::float_(s.range_sigma)) : py::object(py::none());
    d["reproj_px"] = s.reproj_px;
    d["area_px"] = s.area_px;
    d["method"] = s.method;
    d["bbox"] = py::make_tuple(s.bbox[0], s.bbox[1], s.bbox[2], s.bbox[3]);
    d["note"] = s.note;
    if (s.has_cov) {
        py::list c;
        for (int i = 0; i < 9; i++) c.append(s.cov[i]);
        d["pose_cov"] = c;
        d["normal_sigma"] = s.normal_sigma;
    }
    return d;
}

SightingOut sighting_of(const py::dict& d) {
    SightingOut s;
    py::sequence p = py::cast<py::sequence>(d["pos"]);
    for (int i = 0; i < 3; i++) s.pos[i] = py::cast<double>(p[static_cast<size_t>(i)]);
    if (!d["normal"].is_none()) {
        s.has_normal = true;
        py::sequence n = py::cast<py::sequence>(d["normal"]);
        for (int i = 0; i < 3; i++) s.normal[i] = py::cast<double>(n[static_cast<size_t>(i)]);
    }
    s.range_trusted = py::cast<bool>(d["range_trusted"]);
    if (!d["range_sigma"].is_none()) {
        s.has_sigma = true;
        s.range_sigma = py::cast<double>(d["range_sigma"]);
    }
    s.reproj_px = py::cast<double>(d["reproj_px"]);
    s.area_px = py::cast<double>(d["area_px"]);
    s.method = py::cast<std::string>(d["method"]);
    py::sequence b = py::cast<py::sequence>(d["bbox"]);
    for (int i = 0; i < 4; i++) s.bbox[i] = py::cast<double>(b[static_cast<size_t>(i)]);
    return s;
}

}  // namespace stack_bind

PYBIND11_MODULE(_gate_v2_native, m) {
    m.doc() = "The hardened (v2) gate path in C++: segmentation, corners, verdict, filter.";
    // Exactly the three entry points the Python hook replaces, plus the profiling counters
    // the parity check's timing table reads. Nothing else is exposed: the binding exists to
    // prove parity, and the drone's C++ stack links gate_v2_core.hpp directly.
    py::class_<NativeV2>(m, "NativeV2")
        .def(py::init<const py::dict&>())
        .def("detect_gates_v2", &NativeV2::detect_gates_v2, py::arg("img"),
             py::arg("strong") = py::none(), py::arg("want_strong") = false, py::arg("upright") = py::none())
        .def("threads", &NativeV2::threads)
        .def_static("set_gpu", &NativeV2::set_gpu)
        .def_static("gpu_active", &NativeV2::gpu_active)
        .def("judge_all", &NativeV2::judge_all)
        .def("pose_stage", &NativeV2::pose_stage, py::arg("gc"), py::arg("complete") = false,
             py::arg("inputs") = -1, py::arg("take") = "smc", py::arg("upright") = py::none())
        .def("last_pose_inputs", &NativeV2::last_pose_inputs)
        .def("filter_update", &NativeV2::filter_update, py::arg("k"), py::arg("gcs"), py::arg("labels"),
             py::arg("fx"), py::arg("img"), py::arg("upright") = py::none())
        .def("filter_reset", &NativeV2::filter_reset)
        .def("filter_set_size_angular", &NativeV2::filter_set_size_angular, py::arg("on"))
        .def("segment_masks", &NativeV2::segment_masks, py::arg("img"))
        .def("profile", &NativeV2::profile, py::arg("reset") = false)
        .def("set_profile", &NativeV2::set_profile)
        .def("union_gate_hist", &NativeV2::union_gate_hist)
        .def("last_work", &NativeV2::last_work)
        .def("segment_rejected", &NativeV2::segment_rejected, py::arg("img"),
             "DIAGNOSTIC: the segmenter's rejected components this frame, [(x1,y1,x2,y2,why)].")
        .def("pipeline_submit", &NativeV2::pipeline_submit, py::arg("img"), py::arg("t_cap"),
             py::arg("strong") = py::none(), py::arg("upright") = py::none())
        .def("pipeline_poll", &NativeV2::pipeline_poll, py::arg("wait") = true)
        .def("pipeline_pending", &NativeV2::pipeline_pending)
        .def("pipeline_stop", &NativeV2::pipeline_stop)
        .def("pipeline_throughput_hz", &NativeV2::pipeline_throughput_hz);
    // stage 4b: gate_detector.observe_all's V1pV2 branch (frame_v2.cpp); a failed partial solve
    // raises numpy.linalg.LinAlgError, as np.linalg.lstsq does
    py::register_exception_translator([](std::exception_ptr p) {
        try {
            if (p) std::rethrow_exception(p);
        } catch (const LinAlgError& e) {
            py::object cls = py::module_::import("numpy.linalg").attr("LinAlgError");
            PyErr_SetString(cls.ptr(), e.what());
        }
    });
    py::class_<FrameV2>(m, "FrameV2")
        .def(py::init<const py::dict&, const py::dict&, const py::dict&, const py::dict&>(), py::arg("filter_cfg"),
             py::arg("publish_cfg"), py::arg("frame_cfg"), py::arg("classical"))
        .def("frame", &FrameV2::frame, py::arg("img"), py::arg("strong"), py::arg("inst"), py::arg("gcs"),
             py::arg("verdicts"), py::arg("v2_budget_ms") = 0.0, py::arg("upright") = py::none())
        .def_property_readonly("filter_k", &FrameV2::filter_k);
    py::class_<PyFrameDriver>(m, "FrameDriver")
        .def(py::init<const py::dict&>(), py::arg("cfg"))
        .def("frame", &PyFrameDriver::frame, py::arg("img"), py::arg("hint") = py::none(),
             py::arg("upright") = py::none())
        .def("frame_detail", &PyFrameDriver::frame_detail, py::arg("img"), py::arg("roll"), py::arg("pitch"),
             py::arg("camera_tilt_rad"));
    py::class_<PyPoseCov>(m, "PoseCov")
        .def(py::init<const py::dict&>(), py::arg("cfg"))
        .def("annotate", &PyPoseCov::annotate, py::arg("obs"));
    // stage 4a of the C++ port: gate_detector._v2_published (publish_v2.cpp)
    py::class_<V2Frame>(m, "V2Frame")
        .def(py::init<const py::dict&, const py::dict&, const py::dict&>(), py::arg("filter_cfg"),
             py::arg("publish_cfg"), py::arg("cam"))
        .def("publish", &V2Frame::publish, py::arg("gcs"), py::arg("verdicts"), py::arg("img"),
             py::arg("budget_ms") = 0.0, py::arg("upright") = py::none())
        .def_property_readonly("filter_k", &V2Frame::filter_k);

    // DET_RS_CORRECT (rolling_shutter.cpp): the three kernels of flight_client/rolling_shutter.py
    m.def("rs_pixels",
          [](const F64Arr& uv, const F64Arr& K, const py::object& dist, int w, int h, const F64Arr& omega_cv,
             const F64Arr& v_cv, double readout_s, const py::object& depth) {
              const Cam cam = rsb::cam_of(K, dist, w, h);
              std::vector<double> lam;
              if (!depth.is_none()) {
                  F64Arr a = py::cast<F64Arr>(depth);
                  lam.assign(a.data(), a.data() + a.size());
              }
              return rsb::arr_pts(rs::correct_pixels(rsb::pts2(uv), cam, rsb::vec3(omega_cv), rsb::vec3(v_cv), readout_s,
                                                     depth.is_none() ? nullptr : &lam));
          },
          py::arg("uv"), py::arg("K"), py::arg("dist"), py::arg("w"), py::arg("h"), py::arg("omega_cv"),
          py::arg("v_cv"), py::arg("readout_s"), py::arg("depth") = py::none(),
          "rolling_shutter.correct_pixels: the corners as the camera at t_cap would have seen them.");
    m.def("rs_pose_delta",
          [](const F64Arr& obj, const F64Arr& uv, const F64Arr& rvec, const F64Arr& tvec, const F64Arr& K,
             const py::object& dist, int w, int h, const F64Arr& omega_cv, const F64Arr& v_cv, double readout_s,
             int passes) {
              if (obj.size() % 3 || obj.size() / 3 != uv.size() / 2)
                  throw std::invalid_argument("rs_pose_delta: obj (N, 3) and uv (N, 2)");
              std::vector<cv::Point3d> o(obj.size() / 3);
              for (size_t i = 0; i < o.size(); i++)
                  o[i] = cv::Point3d(obj.data()[3 * i], obj.data()[3 * i + 1], obj.data()[3 * i + 2]);
              const Cam cam = rsb::cam_of(K, dist, w, h);
              cv::Matx33d Rd;
              cv::Vec3d td;
              rs::pose_delta(o, rsb::pts2(uv), rsb::vec3(rvec), rsb::vec3(tvec), cam, rsb::vec3(omega_cv),
                             rsb::vec3(v_cv), readout_s, passes, Rd, td);
              return py::make_tuple(rsb::arr33(Rd), rsb::arr3(td));
          },
          py::arg("obj"), py::arg("uv"), py::arg("rvec"), py::arg("tvec"), py::arg("K"), py::arg("dist"), py::arg("w"),
          py::arg("h"), py::arg("omega_cv"), py::arg("v_cv"), py::arg("readout_s"), py::arg("passes") = 2,
          "rolling_shutter.pose_delta: (R_d, t_d), the camera-frame motion the observation's pose takes.");
    m.def("rs_point",
          [](const F64Arr& p_cv, const py::object& center, const F64Arr& K, const py::object& dist, int w, int h,
             const F64Arr& omega_cv, const F64Arr& v_cv, double readout_s) {
              const Cam cam = rsb::cam_of(K, dist, w, h);
              cv::Point2d c(0.0, 0.0);
              const bool has = !center.is_none();
              if (has) {
                  F64Arr a = py::cast<F64Arr>(center);
                  c = cv::Point2d(a.data()[0], a.data()[1]);
              }
              cv::Matx33d dR;
              cv::Vec3d q;
              rs::point_motion(rsb::vec3(p_cv), has, c, cam, rsb::vec3(omega_cv), rsb::vec3(v_cv), readout_s, dR, q);
              return py::make_tuple(rsb::arr33(dR), rsb::arr3(q));
          },
          py::arg("p_cv"), py::arg("center"), py::arg("K"), py::arg("dist"), py::arg("w"), py::arg("h"),
          py::arg("omega_cv"), py::arg("v_cv"), py::arg("readout_s"),
          "rolling_shutter.point_motion: a corner-less sighting moved as one point at its centre's row.");
    // DET_V3_GRAVITY_POSE's solver alone (corners_pose.cpp gravity_pose), for the parity test against
    // gate_gravity_pose.gravity_solution: (rvec, tvec, range_m, reproj_max_px, rms_px, n_pts, facing) or None.
    m.def("gravity_pose",
          [](const F64Arr& uv8, const py::sequence& mask8, double inner_m, double outer_m, const F64Arr& K,
             const py::object& dist, const F64Arr& down_cv) -> py::object {
              std::array<cv::Point2f, 8> uv;
              std::array<bool, 8> mk{};
              for (int i = 0; i < 8; i++) {
                  uv[static_cast<size_t>(i)] = cv::Point2f(static_cast<float>(uv8.data()[2 * i]),
                                                           static_cast<float>(uv8.data()[2 * i + 1]));
                  mk[static_cast<size_t>(i)] = py::cast<bool>(mask8[static_cast<size_t>(i)]);
              }
              cv::Matx33d Km;
              for (int r = 0; r < 3; r++)
                  for (int c = 0; c < 3; c++) Km(r, c) = K.data()[3 * r + c];
              cv::Mat dm;
              if (!dist.is_none()) {
                  F64Arr d = py::cast<F64Arr>(dist);
                  dm = cv::Mat(1, static_cast<int>(d.size()), CV_64F);
                  for (py::ssize_t i = 0; i < d.size(); i++) dm.at<double>(0, static_cast<int>(i)) = d.data()[i];
              }
              Cam cam(Km, dm, 1920, 1080);
              const double dc[3] = {down_cv.data()[0], down_cv.data()[1], down_cv.data()[2]};
              std::optional<SubsetSolution> s = pose::gravity_pose(uv, mk, inner_m, outer_m, cam, dc);
              if (!s.has_value()) return py::none();
              return py::make_tuple(py::make_tuple(s->rvec[0], s->rvec[1], s->rvec[2]),
                                    py::make_tuple(s->tvec[0], s->tvec[1], s->tvec[2]), s->range_m, s->reproj_max_px,
                                    s->rms_px, s->n_pts, s->facing);
          },
          py::arg("uv8"), py::arg("mask8"), py::arg("inner_m"), py::arg("outer_m"), py::arg("K"), py::arg("dist"),
          py::arg("down_cv"), "The gravity-aided pose of a gate from the corners mask8 selects, or None.");
    // DET_V3_GRAVITY_DROP_ONE's search alone (corners_pose.cpp gravity_drop_one), for the parity test against
    // gate_gravity_pose.drop_one_solution: (rvec, tvec, range_m, reproj_max_px, n_pts, facing, k, off_px, n_pass) with
    // rvec / tvec None when refused.
    m.def("gravity_drop_one",
          [](const F64Arr& uv8, const py::sequence& mask8, double inner_m, double outer_m, const F64Arr& K,
             const py::object& dist, const F64Arr& down_cv, double bar_px, double factor) -> py::object {
              std::array<cv::Point2f, 8> uv;
              std::array<bool, 8> mk{};
              for (int i = 0; i < 8; i++) {
                  uv[static_cast<size_t>(i)] = cv::Point2f(static_cast<float>(uv8.data()[2 * i]),
                                                           static_cast<float>(uv8.data()[2 * i + 1]));
                  mk[static_cast<size_t>(i)] = py::cast<bool>(mask8[static_cast<size_t>(i)]);
              }
              cv::Matx33d Km;
              for (int r = 0; r < 3; r++)
                  for (int c = 0; c < 3; c++) Km(r, c) = K.data()[3 * r + c];
              cv::Mat dm;
              if (!dist.is_none()) {
                  F64Arr d = py::cast<F64Arr>(dist);
                  dm = cv::Mat(1, static_cast<int>(d.size()), CV_64F);
                  for (py::ssize_t i = 0; i < d.size(); i++) dm.at<double>(0, static_cast<int>(i)) = d.data()[i];
              }
              Cam cam(Km, dm, 1920, 1080);
              const double dc[3] = {down_cv.data()[0], down_cv.data()[1], down_cv.data()[2]};
              pose::DropOne r = pose::gravity_drop_one(uv, mk, inner_m, outer_m, cam, dc, bar_px, factor);
              if (!r.sol.has_value())
                  return py::make_tuple(py::none(), py::none(), 0.0, 0.0, 0, 0.0, r.k, r.off_px, r.n_pass);
              const SubsetSolution& s = *r.sol;
              return py::make_tuple(py::make_tuple(s.rvec[0], s.rvec[1], s.rvec[2]),
                                    py::make_tuple(s.tvec[0], s.tvec[1], s.tvec[2]), s.range_m, s.reproj_max_px,
                                    s.n_pts, s.facing, r.k, r.off_px, r.n_pass);
          },
          py::arg("uv8"), py::arg("mask8"), py::arg("inner_m"), py::arg("outer_m"), py::arg("K"), py::arg("dist"),
          py::arg("down_cv"), py::arg("bar_px"), py::arg("factor"),
          "The DET_V3_GRAVITY_DROP_ONE search over the corners mask8 selects.");
    // DET_V3_EXPOSURE_NORM (exposure_norm.hpp): (the scaled frame, the gain). The input OBJECT itself comes back
    // when the gain is 1, so a caller's per-frame memo keyed on the frame's identity is unchanged by the arm there.
    m.def("exposure_normalise",
          [](const py::object& img_o, double ref, bool local, double sigma_px, int stride, double above, double below) {
              std::vector<py::object> keep;
              const cv::Mat img = img_mat(img_o, keep);
              ExposureNormConfig c;
              c.on = true;
              c.local = local;
              c.ref = ref;
              c.sigma_px = sigma_px;
              c.above = above;
              c.stride = stride;
              c.below = below;
              cv::Mat out;
              double g;
              {
                  py::gil_scoped_release rel;
                  g = exposure_normalise(img, c, out);
              }
              if (g == 1.0) return py::make_tuple(img_o, 1.0);
              return py::make_tuple(img_arr(out), g);
          },
          py::arg("img"), py::arg("ref"), py::arg("local") = true, py::arg("sigma_px") = 60.0, py::arg("stride") = 4, py::arg("above") = 0.0,
          py::arg("below") = 0.0,
          "DET_V3_EXPOSURE_NORM: (the frame scaled down where brighter than ref, else the frame itself; the smallest gain).");
    m.def("warm_recolour",
          [](const py::object& img_o, double above, double sigma_px, int r_min, int g_min, int gb_min) {
              std::vector<py::object> keep;
              const cv::Mat img = img_mat(img_o, keep);
              WarmConfig c;
              c.on = true;
              c.above = above;
              c.sigma_px = sigma_px;
              c.r_min = r_min;
              c.g_min = g_min;
              c.gb_min = gb_min;
              cv::Mat out;
              const bool used = warm_recolour(img, c, out);
              if (!used) return py::make_tuple(img_o, false);
              return py::make_tuple(img_arr(out), true);
          },
          py::arg("img"), py::arg("above"), py::arg("sigma_px") = 60.0, py::arg("r_min") = 250, py::arg("g_min") = 150,
          py::arg("gb_min") = 80,
          "DET_V3_WARM_FALLBACK: (the frame with every clipped warm pixel's G set to its B, True) or (the frame itself, False).");
    m.def("smoothed_peak", [](const py::object& img_o, double sigma_px) {
              std::vector<py::object> keep;
              return smoothed_peak(img_mat(img_o, keep), sigma_px);
          }, py::arg("img"), py::arg("sigma_px") = 60.0);
    m.def("frame_brightness",
          [](const py::object& img_o, int stride) {
              std::vector<py::object> keep;
              return frame_brightness(img_mat(img_o, keep), stride);
          },
          py::arg("img"), py::arg("stride") = 4, "The mean of max(B, G, R) over the stride grid (exposure_norm.hpp).");
    m.def("speed_defaults", &speed_defaults,
          "The deployed SpeedConfig defaults (gate_v2_core.hpp), as the 'speed' dict.");
    m.def("gpu_status", []() { return std::string(dense_gpu_status()); },
          "The GPU dense stage's state: 'cuda: <device> ...' or 'cuda: not built' / why not.");
    m.def("set_gpu", [](bool on) { set_dense_gpu(on); },
          "Allow (true, the default) or forbid the GPU dense stage when it is built and present.");
    m.def("gpu_active", []() { return dense_gpu(); }, "Allowed AND available.");
    m.def("auto_threads", []() { return WorkPool::auto_threads(); },
          "The default thread count of the v2 pool on this machine (threads_v2.hpp).");
    // The V3 x-ray arm's acceptance gates 1-2 on one candidate (xray_v3.cpp), for the tests on
    // synthetic candidates. `occluded_sides` is passed in because the Python GateCandidate does
    // not carry the C++-only field; `encl` is (x, y, w, h) of the near opening, w 0 = none.
    m.def("xr_evaluate",
          [](const py::object& gc, const py::sequence& encl, const py::object& parent_mask,
             int occluded_sides, const py::dict& speed) {
              std::vector<py::object> keep;
              GateCorners g = gc_from(gc, keep);
              g.cand.occluded_sides = occluded_sides;
              const cv::Rect r(py::cast<int>(encl[0]), py::cast<int>(encl[1]), py::cast<int>(encl[2]),
                               py::cast<int>(encl[3]));
              cv::Mat pm;
              if (!parent_mask.is_none()) pm = mask_mat(parent_mask, keep);
              py::dict sd;
              sd["speed"] = speed;
              const SpeedConfig sp = speed_config_from(sd);
              const XrEval e = xr_evaluate(g, g.cand, r, pm, sp.xr);
              py::dict d;
              d["has_opening"] = e.has_opening;
              d["explained"] = e.explained;
              d["accounted"] = e.accounted;
              d["fill"] = e.fill;
              d["confirmed"] = e.confirmed;
              d["n_meas"] = e.n_meas;
              d["spread_frac"] = e.spread_frac;
              d["side_px"] = e.side_px;
              d["centre"] = py::make_tuple(e.centre.x, e.centre.y);
              d["gate1"] = e.gate1;
              d["gate2"] = e.gate2;
              d["why"] = e.why;
              return d;
          },
          py::arg("gc"), py::arg("encl"), py::arg("parent_mask"), py::arg("occluded_sides"),
          py::arg("speed"));
    // gate 9 as one rigid object (stack_rigid.cpp): flight_client/gate_nine_rigid.find_stack on the same inputs.
    // sets: [(uv8 (8, 2) NaN absent, vis8 (8,), src8 [8 str], bbox (4,))]; K 3x3; dist or None; down (3,) or None.
    m.def("stack_find",
          [](const py::sequence& sets, const F64Arr& K, const py::object& dist, const py::object& down, const py::dict& cfg) {
              using namespace stack_bind;
              const std::vector<gv2::stack::CornerSet> cs = sets_of(sets);
              cv::Vec3d dv;
              const cv::Vec3d* dp = nullptr;
              if (!down.is_none()) {
                  F64Arr a = py::cast<F64Arr>(down);
                  dv = cv::Vec3d(a.data()[0], a.data()[1], a.data()[2]);
                  dp = &dv;
              }
              const gv2::stack::Config scfg = gv2_load::stack_solver_from(gn_bind::PyAcc(cfg));   // Python objects: before the release
              const cv::Matx33d kk = k_of(K);
              const cv::Mat dd = dist_of(dist);
              gv2::stack::Found f;
              {
                  py::gil_scoped_release rel;
                  f = gv2::stack::find_stack(cs, kk, dd, dp, scfg);
              }
              py::dict d;
              d["accepted"] = f.accepted;
              d["reason"] = f.reason;
              d["fit"] = fit_dict(f.fit);
              return d;
          },
          py::arg("sets"), py::arg("K"), py::arg("dist"), py::arg("down"), py::arg("cfg"));
    // gate_nine_rigid.select_sets: which candidates (original indices) the stage solves
    m.def("stack_select",
          [](const py::sequence& sets, const py::dict& cfg) {
              const std::vector<gv2::stack::CornerSet> cs = stack_bind::sets_of(sets);
              return gv2::stack::select_sets(cs, gv2_load::stack_solver_from(gn_bind::PyAcc(cfg)));
          },
          py::arg("sets"), py::arg("cfg"));
    // the stage around it (stack_stage.cpp): flight_client/gate_nine_stage.apply on the same inputs. rows: [dict]
    // (pos, normal, range_trusted, range_sigma, reproj_px, area_px, method, bbox); returns (applied, rows, stats).
    m.def("stack_stage",
          [](const py::sequence& sets, const py::list& rows, const F64Arr& K, const py::object& dist, const py::object& down,
             const py::dict& stage_cfg, double tilt_rad, const py::object& cam_off, double far_max) {
              using namespace stack_bind;
              const std::vector<gv2::stack::CornerSet> cs = sets_of(sets);
              std::vector<SightingOut> out;
              for (py::handle h : rows) out.push_back(sighting_of(py::cast<py::dict>(h)));
              gn::Config cc;
              cc.tilt_ct = std::cos(tilt_rad);
              cc.tilt_st = std::sin(tilt_rad);
              if (!cam_off.is_none()) {
                  F64Arr a = py::cast<F64Arr>(cam_off);
                  cc.cam_offset_active = true;
                  for (int i = 0; i < 3; i++) cc.cam_off[i] = a.data()[i];
              }
              std::optional<aigp::Upright> up;
              if (!down.is_none()) {
                  F64Arr a = py::cast<F64Arr>(down);
                  aigp::Upright u;
                  for (int i = 0; i < 3; i++) u.down_cv[i] = a.data()[i];
                  up = u;
              }
              const gv2::stack::StageConfig scfg = gv2_load::stack_stage_from(gn_bind::PyAcc(stage_cfg));
              const cv::Matx33d kk = k_of(K);
              const cv::Mat dd = dist_of(dist);
              gv2::stack::StageStats st;
              bool applied;
              {
                  py::gil_scoped_release rel;
                  applied = gv2::stack::apply_stage_sets(scfg, cs, kk, dd, up ? &*up : nullptr, cc, far_max, out, st);
              }
              py::list o;
              for (const SightingOut& s : out) o.append(sighting_dict(s));
              py::dict sd;
              sd["fits"] = st.fits;
              sd["replaced"] = st.replaced;
              sd["agreeing"] = st.agreeing;
              sd["reason"] = st.reason;
              return py::make_tuple(applied, o, sd);
          },
          py::arg("sets"), py::arg("rows"), py::arg("K"), py::arg("dist"), py::arg("down"), py::arg("stage_cfg"),
          py::arg("tilt_rad"), py::arg("cam_off"), py::arg("far_max"));
}
