// pybind11 bindings of the native gate detector: module _gate_native, used by
// flight_client/gate_native.py (which owns the configuration and builds the Python
// Detection / GateObservation objects).
#include <chrono>
#include <optional>
#include <stdexcept>
#include <cstring>
#include <string>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <opencv2/core.hpp>

#include "config_bind.hpp"
#include "gate_core.hpp"

namespace py = pybind11;
using namespace gn;

namespace {

using gn_bind::config_from;
using gn_bind::inst_from;

using ImgArr = py::array_t<uint8_t, py::array::c_style | py::array::forcecast>;
using I32Arr = py::array_t<int32_t, py::array::c_style | py::array::forcecast>;
using F64Arr = py::array_t<double, py::array::c_style | py::array::forcecast>;

cv::Mat img_mat(const py::object& o, std::vector<py::object>& keep) {
    if (o.is_none()) return cv::Mat();
    ImgArr a = py::cast<ImgArr>(o);
    if (a.ndim() != 3 || a.shape(2) != 3) throw std::invalid_argument("img_bgr must be HxWx3 uint8");
    keep.push_back(a);
    return cv::Mat(static_cast<int>(a.shape(0)), static_cast<int>(a.shape(1)), CV_8UC3, const_cast<uint8_t*>(a.data()));
}

cv::Mat contour_mat(const py::handle& o, std::vector<py::object>& keep) {
    I32Arr a = py::cast<I32Arr>(o);
    keep.push_back(a);
    const int n = static_cast<int>(a.size() / 2);
    if (n == 0) return cv::Mat(0, 1, CV_32SC2);
    return cv::Mat(n, 1, CV_32SC2, const_cast<int32_t*>(a.data()));
}

// A Python Detection (duck-typed) -> Det, views onto its arrays (kept alive in `keep`)
Det det_from(const py::handle& d, std::vector<py::object>& keep) {
    Det o;
    py::sequence bb = py::reinterpret_borrow<py::sequence>(d.attr("bbox_xyxy"));
    o.bx1 = py::cast<double>(bb[0]);
    o.by1 = py::cast<double>(bb[1]);
    o.bx2 = py::cast<double>(bb[2]);
    o.by2 = py::cast<double>(bb[3]);
    py::object area = d.attr("area");
    o.has_area = !area.is_none();
    if (o.has_area) o.area = py::cast<double>(area);
    py::object c = d.attr("contour");
    if (!c.is_none()) o.contour = contour_mat(c, keep);
    py::object hs = d.attr("holes");
    o.has_holes = !hs.is_none();
    if (o.has_holes)
        for (py::handle h : hs) o.holes.push_back(contour_mat(h, keep));
    o.clipped = py::cast<bool>(py::bool_(d.attr("clipped")));
    py::object ok = d.attr("opening_ok");
    o.opening_ok = ok.is_none() ? -1 : (py::cast<bool>(py::bool_(ok)) ? 1 : 0);
    py::object m = d.attr("mask");
    if (!m.is_none()) {
        py::array_t<uint8_t, py::array::c_style | py::array::forcecast> a = py::cast<py::array_t<uint8_t, py::array::c_style | py::array::forcecast>>(m);
        keep.push_back(a);
        o.mask = cv::Mat(static_cast<int>(a.shape(0)), static_cast<int>(a.shape(1)), CV_8U, const_cast<uint8_t*>(a.data()));
    }
    return o;
}

py::array_t<double> arr(const double* v, std::vector<py::ssize_t> shape) {
    py::array_t<double> a(shape);
    std::copy(v, v + a.size(), a.mutable_data());
    return a;
}

py::object opt_str(const std::string& s) { return s.empty() ? py::object(py::none()) : py::object(py::str(s)); }
py::object tri(int v) { return v < 0 ? py::object(py::none()) : py::object(py::bool_(v == 1)); }

py::tuple obs_tuple(const Obs& o) {
    return py::make_tuple(
        static_cast<int>(o.kind), o.method, o.range_m, o.az, o.el, arr(o.pos, {3}),
        o.has_normal ? py::object(arr(o.normal, {3})) : py::object(py::none()),
        o.has_corners ? py::object(arr(o.corners, {4, 2})) : py::object(py::none()),
        o.has_reproj ? py::object(py::float_(o.reproj)) : py::object(py::none()), o.reliable, o.range_trusted,
        o.opening_center, tri(o.opening_verified),
        o.has_sigma ? py::object(py::float_(o.range_sigma)) : py::object(py::none()),
        o.has_center ? py::object(py::make_tuple(o.center[0], o.center[1])) : py::object(py::none()),
        opt_str(o.nf_feature), opt_str(o.nf_scale_src), o.median_dt, o.inlier_frac);
}

py::array_t<int32_t> pts_arr(const std::vector<cv::Point>& c) {
    py::array_t<int32_t> a({static_cast<py::ssize_t>(c.size()), py::ssize_t(1), py::ssize_t(2)});
    int32_t* p = a.mutable_data();
    for (size_t i = 0; i < c.size(); i++) {
        p[2 * i] = c[i].x;
        p[2 * i + 1] = c[i].y;
    }
    return a;
}

class Native {
public:
    explicit Native(const py::dict& cfg) : core(config_from(cfg)) {}
    Core core;

    // -> (mask, [(x1, y1, x2, y2, area, contour, [holes], clipped, opening_ok), ...])
    // strong: this frame's _red_gate_mask (HxW uint8, 0/255) when a sharer (detector_v2's
    // segmenter) already computed it -- SPEED.md row 15; copied into the output mask and
    // core.detect() skips recomputing it. None (the default) is today's behaviour, exactly.
    py::tuple detect(const py::object& img_o, const py::tuple& inst_t, const py::object& strong_o = py::none()) {
        std::vector<py::object> keep;
        cv::Mat img = img_mat(img_o, keep);
        const Inst inst = inst_from(inst_t);
        py::array_t<uint8_t> mask_a({static_cast<py::ssize_t>(img.rows), static_cast<py::ssize_t>(img.cols)});
        cv::Mat mask(img.rows, img.cols, CV_8U, mask_a.mutable_data());
        bool mask_ready = false;
        if (!strong_o.is_none()) {
            ImgArr s = py::cast<ImgArr>(strong_o);
            if (s.ndim() != 2 || s.shape(0) != img.rows || s.shape(1) != img.cols)
                throw std::invalid_argument("strong must be an HxW uint8 mask of the image's size");
            std::memcpy(mask_a.mutable_data(), s.data(), static_cast<size_t>(img.rows) * img.cols);
            mask_ready = true;
        }
        std::vector<DetOut> out;
        {
            py::gil_scoped_release rel;
            core.detect(img, inst, mask, out, mask_ready);
        }
        if (mask.data != mask_a.data()) throw std::runtime_error("mask reallocated");
        py::list dets;
        for (const DetOut& d : out) {
            py::list holes;
            for (const auto& h : d.holes) holes.append(pts_arr(h));
            dets.append(py::make_tuple(d.x1, d.y1, d.x2, d.y2, d.area, pts_arr(d.contour), holes, d.clipped, tri(d.opening_ok)));
        }
        return py::make_tuple(mask_a, dets);
    }

    // observe() over a list (observe_all's loop, the budget included).
    // -> ([(index, obs_tuple), ...], truncated_at (-1 none), n_skipped)
    py::tuple observe_all(const py::object& img_o, const py::list& dets_l, const py::tuple& inst_t, double budget_ms,
                          bool impl_only, const py::object& up_o) {
        // up_o: None (the flown body-frame normal test) or gate_upright.Upright.as_tuple()'s six numbers
        std::optional<aigp::Upright> up;
        if (!up_o.is_none()) {
            const py::tuple t = up_o.cast<py::tuple>();
            if (t.size() != 6) throw std::invalid_argument("upright: six numbers (down_body, down_cv)");
            double v[6];
            for (int i = 0; i < 6; ++i) v[i] = t[static_cast<size_t>(i)].cast<double>();
            up = aigp::upright_from6(v);
        }
        const aigp::Upright* upp = up ? &*up : nullptr;
        std::vector<py::object> keep;
        cv::Mat img = img_mat(img_o, keep);
        const Inst inst = inst_from(inst_t);
        std::vector<Det> dets;
        dets.reserve(dets_l.size());
        for (py::handle h : dets_l) dets.push_back(det_from(h, keep));
        std::vector<std::pair<int, Obs>> res;
        int trunc = -1, skipped = 0;
        {
            py::gil_scoped_release rel;
            using clk = std::chrono::steady_clock;
            const bool budget = budget_ms > 0.0;
            const auto t_dead = clk::now() + std::chrono::duration_cast<clk::duration>(
                                                 std::chrono::duration<double, std::milli>(budget ? budget_ms : 0.0));
            FrameCache fc;
            for (int k = 0; k < static_cast<int>(dets.size()); k++) {
                if (budget && k > 0 && clk::now() > t_dead) {
                    trunc = k;
                    break;
                }
                std::optional<Obs> o;
                if (impl_only) o = core.observe_impl(dets[k], img, inst, fc, upp);
                else {
                    bool sk = false;
                    o = core.observe(dets[k], img, inst, fc, &sk, upp);
                    skipped += sk ? 1 : 0;
                }
                if (o) res.emplace_back(k, std::move(*o));
            }
        }
        py::list out;
        for (auto& r : res) out.append(py::make_tuple(r.first, obs_tuple(r.second)));
        return py::make_tuple(out, trunc, skipped);
    }

    py::object partial_lines(const py::object& img_o, const py::list& dets_l, double min_area_px, double line_min_px,
                             double line_inlier_px, double region_min_frac) {
        std::vector<py::object> keep;
        cv::Mat img = img_mat(img_o, keep);
        std::vector<Det> dets;
        for (py::handle h : dets_l) dets.push_back(det_from(h, keep));
        std::vector<const Det*> dp;
        for (const Det& d : dets) dp.push_back(&d);
        PartialOut p;
        {
            py::gil_scoped_release rel;
            p = core.partial_lines(img, dp, min_area_px, line_min_px, line_inlier_px, region_min_frac);
        }
        py::object lines = py::none();
        if (p.has_lines) {
            py::dict dd;
            for (auto& kv : p.lines) {
                py::dict f;
                f["p0"] = arr(kv.second.p0, {2});
                f["v"] = arr(kv.second.v, {2});
                f["rms"] = kv.second.rms;
                f["n"] = kv.second.n;
                f["len"] = kv.second.len;
                f["a0"] = kv.second.a0;
                f["a1"] = kv.second.a1;
                dd[py::str(std::string(1, kv.first))] = f;
            }
            lines = dd;
        }
        py::object region = py::none();
        if (p.has_region) region = py::make_tuple(p.region_how, p.region_size, p.region_ncand);
        return py::make_tuple(lines, region);
    }

    py::object inner_opening_corners(const py::object& img_o, const py::sequence& bbox, double pad_frac, double min_area) {
        std::vector<py::object> keep;
        cv::Mat img = img_mat(img_o, keep);
        double q[8];
        bool ok;
        {
            const double b0 = py::cast<double>(bbox[0]), b1 = py::cast<double>(bbox[1]);
            const double b2 = py::cast<double>(bbox[2]), b3 = py::cast<double>(bbox[3]);
            py::gil_scoped_release rel;
            ok = core.inner_opening_corners(img, b0, b1, b2, b3, pad_frac, min_area, q);
        }
        if (!ok) return py::none();
        return arr(q, {4, 2});
    }

    py::array_t<uint8_t> red_gate_mask(const py::object& img_o) {
        std::vector<py::object> keep;
        cv::Mat img = img_mat(img_o, keep);
        py::array_t<uint8_t> a({static_cast<py::ssize_t>(img.rows), static_cast<py::ssize_t>(img.cols)});
        cv::Mat m(img.rows, img.cols, CV_8U, a.mutable_data());
        core.red_gate_mask_into(img, m);
        if (m.data != a.data()) throw std::runtime_error("mask reallocated");
        return a;
    }

    py::object quad_corners_from_contour(const py::object& c, double min_area) {
        std::vector<py::object> keep;
        cv::Mat cm = contour_mat(c, keep);
        double q[8];
        if (!core.quad_corners_from_contour(cm, min_area, q)) return py::none();
        return arr(q, {4, 2});
    }

    py::object estimate_pose_solvepnp(const py::object& corners, double half) {
        F64Arr a = py::cast<F64Arr>(corners);
        if (a.size() != 8) throw std::invalid_argument("4 corners expected");
        Core::Pose p;
        if (!core.estimate_pose_solvepnp(a.data(), half, p)) return py::none();
        py::dict d;
        d["pos_cam"] = arr(p.pos_cam, {3});
        d["rotation_cam"] = arr(p.R, {3, 3});
        d["normal_cam"] = arr(p.normal_cam, {3});
        d["reproj_error_px"] = p.reproj;
        return d;
    }

    py::object refine_quad_edges(const py::object& img_o, const py::object& corners, bool red_inside) {
        std::vector<py::object> keep;
        cv::Mat img = img_mat(img_o, keep);
        F64Arr a = py::cast<F64Arr>(corners);
        if (a.size() != 8) throw std::invalid_argument("4 corners expected");
        double q[8];
        if (!core.refine_quad_edges(img, a.data(), red_inside, q)) return py::none();
        return arr(q, {4, 2});
    }

    py::array_t<double> undistort_px(const py::object& pts) {
        F64Arr a = py::cast<F64Arr>(pts);
        std::vector<double> v(a.data(), a.data() + a.size());
        core.undistort_px(v.data(), static_cast<int>(v.size() / 2));
        return arr(v.data(), {static_cast<py::ssize_t>(v.size() / 2), 2});
    }

    // gate_prior.refine_detection_pose (for the function-level checks)
    py::object refine_detection_pose(const py::object& img_o, const py::object& corners, double half,
                                      const py::object& mask_o) {
        std::vector<py::object> keep;
        cv::Mat img = img_mat(img_o, keep);
        F64Arr a = py::cast<F64Arr>(corners);
        py::array_t<uint8_t, py::array::c_style | py::array::forcecast> m = py::cast<py::array_t<uint8_t, py::array::c_style | py::array::forcecast>>(mask_o);
        cv::Mat mask(static_cast<int>(m.shape(0)), static_cast<int>(m.shape(1)), CV_8U, const_cast<uint8_t*>(m.data()));
        FrameCache fc;
        Core::ChamferRes r;
        if (!core.refine_detection_pose(img, a.data(), half, mask, fc, r)) return py::none();
        py::dict d;
        d["pos_body"] = arr(r.pos_body, {3});
        d["normal_body"] = arr(r.normal_body, {3});
        d["range_m"] = r.range_m;
        d["az"] = r.az;
        d["el"] = r.el;
        d["cost"] = r.cost;
        d["median_dt"] = r.median_dt;
        d["inlier_frac"] = r.inlier_frac;
        d["n_inframe"] = r.n_inframe;
        d["accept"] = r.accept;
        d["t"] = arr(r.t, {3});
        d["center_px"] = r.has_center ? py::object(py::make_tuple(r.center[0], r.center[1])) : py::object(py::none());
        return d;
    }
};

}  // namespace

PYBIND11_MODULE(_gate_native, m) {
    m.doc() = "Native (C++/OpenCV) port of flight_client/gate_detector.py's live path; see gate_native.py";
    // an OpenCV error inside the native code reaches Python as cv2.error, as the Python's does
    static py::object cv2_error;
    try {
        cv2_error = py::module_::import("cv2").attr("error");
    } catch (const py::error_already_set&) {
        cv2_error = py::object();
    }
    py::register_exception_translator([](std::exception_ptr p) {
        try {
            if (p) std::rethrow_exception(p);
        } catch (const cv::Exception& e) {
            if (cv2_error) PyErr_SetString(cv2_error.ptr(), e.what());
            else PyErr_SetString(PyExc_RuntimeError, e.what());
        }
    });
    m.attr("OPENCV_VERSION") = CV_VERSION;
    m.def("fast_paths", []() {
        py::dict d;
        d["hsv_formula"] = hsv_formula_active();
        d["edge_dt"] = edge_dt_fast_active();
        d["roi_blur"] = roi_blur_state();
        return d;
    }, "which exact fast paths passed their self-check against this OpenCV");
    m.def("hsv_formula", [](py::array_t<uint8_t, py::array::c_style | py::array::forcecast> bgr) {
        py::array_t<uint8_t> out(std::vector<py::ssize_t>(bgr.shape(), bgr.shape() + bgr.ndim()));
        hsv_formula(bgr.data(), out.mutable_data(), static_cast<size_t>(bgr.size() / 3));
        return out;
    }, "the 8-bit BGR->HSV the mask uses (== cv2.cvtColor(COLOR_BGR2HSV))");
    m.def("edge_dt", [](py::array_t<uint8_t, py::array::c_style | py::array::forcecast> mask, bool fast) {
        cv::Mat m(static_cast<int>(mask.shape(0)), static_cast<int>(mask.shape(1)), CV_8U, const_cast<uint8_t*>(mask.data()));
        cv::Mat dt;
        edge_dt(m, dt, fast);
        py::array_t<float> out({static_cast<py::ssize_t>(dt.rows), static_cast<py::ssize_t>(dt.cols)});
        std::memcpy(out.mutable_data(), dt.data, dt.total() * sizeof(float));
        return out;
    }, "gate_prior.mask_edge_distance_transform (fast=False: OpenCV's calls)");
    py::class_<Native>(m, "Native")
        .def(py::init<const py::dict&>())
        .def("detect", &Native::detect, py::arg("img"), py::arg("inst"), py::arg("strong") = py::none())
        .def("observe_all", &Native::observe_all, py::arg("img"), py::arg("dets"), py::arg("inst"), py::arg("budget_ms"),
             py::arg("impl_only"), py::arg("upright") = py::none())
        .def("partial_lines", &Native::partial_lines)
        .def("inner_opening_corners", &Native::inner_opening_corners)
        .def("red_gate_mask", &Native::red_gate_mask)
        .def("quad_corners_from_contour", &Native::quad_corners_from_contour)
        .def("estimate_pose_solvepnp", &Native::estimate_pose_solvepnp)
        .def("refine_quad_edges", &Native::refine_quad_edges)
        .def("undistort_px", &Native::undistort_px)
        .def("refine_detection_pose", &Native::refine_detection_pose)
        .def("set_profiling", [](Native& n, bool on) { n.core.prof_on = on; })
        .def("prof", [](Native& n, bool reset) {
            py::dict d;
            for (int i = 0; i < P_N; i++) d[kProfNames[i]] = n.core.prof[i];
            if (reset)
                for (int i = 0; i < P_N; i++) n.core.prof[i] = 0.0;
            return d;
        }, py::arg("reset") = false);
}
