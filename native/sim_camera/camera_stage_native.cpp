// camera_stage_native.cpp -- _sim_camera_native: the simulator's camera stage (camera_stage.hpp) for
// Python, so the offline tools (tools/ros2/camera_stage.py and its checks) run the same code the ROS
// relay does. The Python face is tools/ros2/camera_stage.py; nothing here is on the flight path.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstring>

#include "camera_stage.hpp"

namespace py = pybind11;
using namespace simcam;

namespace {

template <typename T>
T get(const py::dict& d, const char* key, T dflt) {
    if (!d.contains(key) || d[key].is_none()) return dflt;
    return d[key].cast<T>();
}

// a numpy array as a cv::Mat (copied: the stage keeps nothing of the caller's)
template <typename T>
cv::Mat to_mat(const py::array& a0, int cv_depth, int channels) {
    py::array_t<T, py::array::c_style | py::array::forcecast> a(a0);
    const py::buffer_info b = a.request();
    if (b.ndim < 2 || b.ndim > 3) throw std::invalid_argument("expected an (H, W) or (H, W, C) array");
    const int h = static_cast<int>(b.shape[0]), w = static_cast<int>(b.shape[1]);
    const int c = b.ndim == 3 ? static_cast<int>(b.shape[2]) : 1;
    if (c != channels) throw std::invalid_argument("expected " + std::to_string(channels) + " channel(s), got " + std::to_string(c));
    cv::Mat m(h, w, CV_MAKETYPE(cv_depth, c));
    std::memcpy(m.data, b.ptr, static_cast<size_t>(h) * w * c * sizeof(T));
    return m;
}

template <typename T>
py::array from_mat(const cv::Mat& m) {
    const int c = m.channels();
    std::vector<py::ssize_t> shape = c == 1 ? std::vector<py::ssize_t>{m.rows, m.cols} : std::vector<py::ssize_t>{m.rows, m.cols, c};
    py::array_t<T> a(shape);
    for (int y = 0; y < m.rows; ++y)
        std::memcpy(static_cast<T*>(a.mutable_data()) + static_cast<size_t>(y) * m.cols * c, m.ptr(y), static_cast<size_t>(m.cols) * c * sizeof(T));
    return std::move(a);
}

Lens lens_of(const py::dict& d) {
    Lens l;
    l.w = get<int>(d, "w", 0), l.h = get<int>(d, "h", 0);
    l.fx = get<double>(d, "fx", 0), l.fy = get<double>(d, "fy", 0), l.cx = get<double>(d, "cx", 0), l.cy = get<double>(d, "cy", 0);
    l.k1 = get<double>(d, "k1", 0), l.k2 = get<double>(d, "k2", 0), l.p1 = get<double>(d, "p1", 0), l.p2 = get<double>(d, "p2", 0),
    l.k3 = get<double>(d, "k3", 0);
    l.r2_max = get<double>(d, "r2_max", 0);
    return l;
}

Pinhole pin_of(const py::dict& d) {
    Pinhole p;
    p.w = get<int>(d, "w", 0), p.h = get<int>(d, "h", 0);
    p.f = get<double>(d, "f", 0), p.cx = get<double>(d, "cx", 0), p.cy = get<double>(d, "cy", 0);
    return p;
}

Shutter shutter_of(const py::dict& d) {
    Shutter s;
    s.readout_s = get<double>(d, "readout_s", s.readout_s);
    s.exposure_s = get<double>(d, "exposure_s", s.exposure_s);
    s.t_offset_s = get<double>(d, "t_offset_s", s.t_offset_s);
    s.step_px = get<double>(d, "step_px", s.step_px);
    s.max_sub = get<int>(d, "max_sub", s.max_sub);
    s.depth_ratio = get<double>(d, "depth_ratio", s.depth_ratio);
    s.stretch_px = get<double>(d, "stretch_px", s.stretch_px);
    s.hole_search_px = get<int>(d, "hole_search_px", s.hole_search_px);
    s.far_m = get<double>(d, "far_m", s.far_m);
    s.force_raster = get<bool>(d, "force_raster", s.force_raster);
    return s;
}

// the motion: omega, v, and (empty: zero) alpha and accel, each a 3-vector
Motion motion_of(const std::vector<double>& w, const std::vector<double>& v, const std::vector<double>& al,
                 const std::vector<double>& ac) {
    if (w.size() != 3 || v.size() != 3 || (!al.empty() && al.size() != 3) || (!ac.empty() && ac.size() != 3))
        throw std::invalid_argument("omega, v, alpha and accel are 3-vectors (alpha, accel may be empty)");
    Motion m;
    for (int i = 0; i < 3; ++i) m.omega[i] = w[i], m.v[i] = v[i], m.alpha[i] = al.empty() ? 0.0 : al[i], m.accel[i] = ac.empty() ? 0.0 : ac[i];
    return m;
}

SensorModel sensor_of(const py::dict& d) {
    SensorModel s;
    s.gamma = get<double>(d, "gamma", s.gamma), s.beta = get<double>(d, "beta", s.beta);
    s.psf_sigma = get<double>(d, "psf_sigma", 0), s.a = get<double>(d, "a", 0), s.b = get<double>(d, "b", 0);
    s.chroma_sigma = get<double>(d, "chroma_sigma", 0);
    s.cn_sigma = get<double>(d, "cn_sigma", 0);
    s.cn_levels = get<std::vector<double>>(d, "cn_levels", {}), s.cn_cr = get<std::vector<double>>(d, "cn_cr", {}),
    s.cn_cb = get<std::vector<double>>(d, "cn_cb", {});
    s.rn_sigma = get<double>(d, "rn_sigma", 0);
    s.rn_levels = get<std::vector<double>>(d, "rn_levels", {}), s.rn_var_b = get<std::vector<double>>(d, "rn_var_b", {}),
    s.rn_var_g = get<std::vector<double>>(d, "rn_var_g", {}), s.rn_var_r = get<std::vector<double>>(d, "rn_var_r", {});
    s.yuv420 = get<bool>(d, "yuv420", true);
    s.seed = get<uint64_t>(d, "seed", 0);
    s.gain = get<double>(d, "gain", 1.0), s.vignette = get<double>(d, "vignette", 0.0);   // opt-in, off by default
    s.extra_var_x = get<double>(d, "extra_var_x", 0.0), s.extra_var_y = get<double>(d, "extra_var_y", 0.0);   // this frame's match-flight-sharpness draw
    if (!(s.extra_var_x >= 0) || !(s.extra_var_y >= 0)) throw std::invalid_argument("sensor: extra_var_x / extra_var_y must be >= 0");
    if (!(s.gain > 0) || !(s.vignette >= 0 && s.vignette < 1))
        throw std::invalid_argument("sensor: gain must be > 0 and vignette in [0, 1)");
    if (s.cn_levels.size() != s.cn_cr.size() || s.cn_levels.size() != s.cn_cb.size())
        throw std::invalid_argument("sensor: the chroma noise's levels, cn_cr and cn_cb differ in length");
    if (s.rn_levels.size() != s.rn_var_b.size() || s.rn_levels.size() != s.rn_var_g.size() || s.rn_levels.size() != s.rn_var_r.size())
        throw std::invalid_argument("sensor: the per-channel noise's levels and variances differ in length");
    return s;
}

// the scene (camera_stage.hpp Scene): {"tri": (n, 9) float, "mesh_first", "mesh_count", "mesh_box": (m, 6),
// "floor", "floor_half", "sphere", "sphere_c", "sphere_r", "far_m"}
Scene scene_of(const py::dict& d) {
    Scene s;
    if (d.contains("tri")) {
        py::array_t<float, py::array::c_style | py::array::forcecast> t(d["tri"]);
        s.tri.assign(t.data(), t.data() + t.size());
    }
    s.mesh_first = get<std::vector<int>>(d, "mesh_first", {});
    s.mesh_count = get<std::vector<int>>(d, "mesh_count", {});
    if (d.contains("mesh_box")) {
        py::array_t<float, py::array::c_style | py::array::forcecast> b(d["mesh_box"]);
        s.mesh_box.assign(b.data(), b.data() + b.size());
    }
    s.floor = get<bool>(d, "floor", s.floor), s.floor_half = get<double>(d, "floor_half", s.floor_half);
    s.sphere = get<bool>(d, "sphere", s.sphere), s.sphere_r = get<double>(d, "sphere_r", s.sphere_r);
    s.far_m = get<double>(d, "far_m", s.far_m);
    const std::vector<double> c = get<std::vector<double>>(d, "sphere_c", {0, 0, 0});
    for (int i = 0; i < 3 && i < static_cast<int>(c.size()); ++i) s.sphere_c[i] = c[i];
    if (s.tri.size() % 9 || s.mesh_first.size() != s.mesh_count.size() || s.mesh_box.size() != 6 * s.mesh_first.size())
        throw std::invalid_argument("scene: tri is (n, 9), mesh_first/mesh_count one each a mesh, mesh_box (m, 6)");
    for (size_t k = 0; k < s.mesh_first.size(); ++k)
        if (s.mesh_first[k] < 0 || s.mesh_count[k] < 0 || static_cast<size_t>(s.mesh_first[k] + s.mesh_count[k]) * 9 > s.tri.size())
            throw std::invalid_argument("scene: a mesh's triangles run past the table");
    return s;
}

py::dict stats_dict(const Stats& s) {
    py::dict d;
    d["n_sub"] = s.n_sub, d["L_px"] = s.L_px, d["max_shift_px"] = s.max_shift_px, d["holes"] = s.holes, d["unrecorded"] = s.unrecorded;
    d["stretched"] = s.stretched, d["invalid_src"] = s.invalid_src, d["max_row_iters"] = s.max_row_iters;
    d["ms_warp"] = s.ms_warp, d["ms_sample"] = s.ms_sample, d["ms_sensor"] = s.ms_sensor;
    d["ms_fwd"] = s.ms_fwd, d["ms_chunks"] = s.ms_chunks, d["ms_raster"] = s.ms_raster, d["ms_fill"] = s.ms_fill;
    return d;
}

}  // namespace

PYBIND11_MODULE(_sim_camera_native, m) {
    m.doc() = "the simulator's camera stage: lens, rolling shutter, exposure, sensor (native/sim_camera/camera_stage.hpp)";
    py::class_<Stage>(m, "Stage")
        .def(py::init([](const py::dict& lens, const py::dict& pin, const py::array& mx, const py::array& my, int threads) {
                 return Stage(lens_of(lens), pin_of(pin), to_mat<float>(mx, CV_32F, 1), to_mat<float>(my, CV_32F, 1), threads);
             }),
             py::arg("lens"), py::arg("pinhole"), py::arg("map_x"), py::arg("map_y"), py::arg("threads") = 0)
        .def_property_readonly("threads", &Stage::threads)
        .def(
            "source_map",
            [](const Stage& s, const py::array& depth, const std::vector<double>& w, const std::vector<double>& v, const py::dict& sh,
               double e, const std::vector<double>& al, const std::vector<double>& ac) {
                cv::Mat d = to_mat<float>(depth, CV_32F, 1), mx, my, kind;
                const Motion mo = motion_of(w, v, al, ac);
                const Shutter shu = shutter_of(sh);      // the dict read with the GIL held
                Stats st;
                {
                    py::gil_scoped_release nogil;
                    s.source_map(d, mo, shu, e, mx, my, &st, &kind);
                }
                return py::make_tuple(from_mat<float>(mx), from_mat<float>(my), stats_dict(st), from_mat<uint8_t>(kind));
            },
            py::arg("depth"), py::arg("omega"), py::arg("v"), py::arg("shutter"), py::arg("e") = 0.0, py::arg("alpha") = std::vector<double>{}, py::arg("accel") = std::vector<double>{})
        .def(
            "forward_points",
            [](const Stage& s, const py::array& uv, const py::array& depth, const std::vector<double>& w, const std::vector<double>& v,
               const py::dict& sh, double e, const std::vector<double>& al, const std::vector<double>& ac) {
                py::array_t<double, py::array::c_style | py::array::forcecast> a(uv), z(depth);
                std::vector<double> u(a.data(), a.data() + a.size()), zz(z.data(), z.data() + z.size()), out;
                int it = 0;
                s.forward_points(u, zz, motion_of(w, v, al, ac), shutter_of(sh), e, out, &it);
                py::array_t<double> r({static_cast<py::ssize_t>(zz.size()), static_cast<py::ssize_t>(3)});
                std::memcpy(r.mutable_data(), out.data(), out.size() * sizeof(double));
                return py::make_tuple(r, it);
            },
            py::arg("uv"), py::arg("depth"), py::arg("omega"), py::arg("v"), py::arg("shutter"), py::arg("e") = 0.0, py::arg("alpha") = std::vector<double>{}, py::arg("accel") = std::vector<double>{})
        .def(
            "instants",
            [](const Stage& s, const py::array& depth, const std::vector<double>& w, const std::vector<double>& v, const py::dict& sh, const std::vector<double>& al, const std::vector<double>& ac) {
                double L = 0;
                auto t = s.instants(to_mat<float>(depth, CV_32F, 1), motion_of(w, v, al, ac), shutter_of(sh), &L);
                return py::make_tuple(t, L);
            },
            py::arg("depth"), py::arg("omega"), py::arg("v"), py::arg("shutter"), py::arg("alpha") = std::vector<double>{}, py::arg("accel") = std::vector<double>{})
        .def(
            "expose",
            [](const Stage& s, const py::array& render, const py::array& depth, const std::vector<double>& w, const std::vector<double>& v,
               const py::dict& sh, double gamma, double beta, const std::vector<double>& al, const std::vector<double>& ac) {
                cv::Mat r = to_mat<uint8_t>(render, CV_8U, 3), d = to_mat<float>(depth, CV_32F, 1), lin;
                const Motion mo = motion_of(w, v, al, ac);
                const Shutter shu = shutter_of(sh);      // the dict read with the GIL held
                Stats st;
                {
                    py::gil_scoped_release nogil;
                    lin = s.expose(r, d, mo, shu, gamma, beta, &st);
                }
                return py::make_tuple(from_mat<float>(lin), stats_dict(st));
            },
            py::arg("render"), py::arg("depth"), py::arg("omega"), py::arg("v"), py::arg("shutter"), py::arg("gamma"), py::arg("beta"), py::arg("alpha") = std::vector<double>{}, py::arg("accel") = std::vector<double>{});
    m.def(
        "apply_sensor",
        [](const py::array& lin, const py::dict& sensor, uint64_t frame, int threads) {
            cv::Mat l = to_mat<float>(lin, CV_32F, 3), out;
            const SensorModel s = sensor_of(sensor);
            {
                py::gil_scoped_release nogil;
                out = apply_sensor(l, s, frame, threads);
            }
            return from_mat<uint8_t>(out);
        },
        py::arg("lin"), py::arg("sensor"), py::arg("frame") = 0, py::arg("threads") = 0);
    m.def(
        "to_uint8", [](const py::array& lin, double gamma, double beta) { return from_mat<uint8_t>(to_uint8(to_mat<float>(lin, CV_32F, 3), gamma, beta)); },
        py::arg("lin"), py::arg("gamma"), py::arg("beta"));
    m.def("linear_lut", &linear_lut, py::arg("gamma"), py::arg("beta"));
    m.def("flight_sharpness_u", &flight_sharpness_u, py::arg("seed"), py::arg("frame"));
    m.def(
        "flight_sharpness_draw",
        [](const py::dict& d, double speed_mps, uint64_t seed, uint64_t frame) {
            FlightSharpness f;
            f.speed_mps = get<std::vector<double>>(d, "speed_mps", {}), f.level = get<std::vector<double>>(d, "level", {});
            f.u = get<std::vector<double>>(d, "u", {}), f.var_x = get<std::vector<double>>(d, "var_x", {}),
            f.var_y = get<std::vector<double>>(d, "var_y", {});
            check_flight_sharpness(f);
            double vx = 0, vy = 0;
            flight_sharpness_draw(f, speed_mps, seed, frame, vx, vy);
            return py::make_tuple(vx, vy);
        },
        py::arg("flight_sharpness"), py::arg("speed_mps"), py::arg("seed"), py::arg("frame"));
    m.def(
        "tap", [](const py::array& bgr, int width) { return from_mat<uint8_t>(tap(to_mat<uint8_t>(bgr, CV_8U, 3), width)); }, py::arg("bgr"),
        py::arg("width"));
    m.def(
        "gauss_noise",
        [](int h, int w, uint64_t seed, uint64_t frame, uint64_t stream, int threads) {
            return from_mat<float>(gauss_noise(h, w, seed, frame, stream, threads));
        },
        py::arg("h"), py::arg("w"), py::arg("seed"), py::arg("frame"), py::arg("stream"), py::arg("threads") = 0);
    m.def(
        "chroma_420", [](const py::array& bgr) { return from_mat<uint8_t>(chroma_420(to_mat<uint8_t>(bgr, CV_8U, 3))); }, py::arg("bgr"));
    m.def(
        "scene_depth",
        [](const py::dict& scene, const py::dict& pin, const std::vector<double>& R, const std::vector<double>& c, int threads) {
            if (R.size() != 9 || c.size() != 3) throw std::invalid_argument("R_wc is 9 numbers (row-major), c 3");
            const Scene s = scene_of(scene);
            const Pinhole ph = pin_of(pin);      // with the GIL: a dict
            cv::Mat z;
            {
                py::gil_scoped_release nogil;
                z = scene_depth(s, ph, R.data(), c.data(), threads);
            }
            return from_mat<float>(z);
        },
        py::arg("scene"), py::arg("pinhole"), py::arg("R_wc"), py::arg("c"), py::arg("threads") = 0);
    m.def("gpu_available", []() {
        std::string why;
        const bool ok = gpu_available(&why);
        return py::make_tuple(ok, why);
    });
    py::class_<GpuStage>(m, "GpuStage")
        .def(py::init([](const py::dict& lens, const py::dict& pin, const py::array& mx, const py::array& my) {
                 return new GpuStage(lens_of(lens), pin_of(pin), to_mat<float>(mx, CV_32F, 1), to_mat<float>(my, CV_32F, 1));
             }),
             py::arg("lens"), py::arg("pinhole"), py::arg("map_x"), py::arg("map_y"))
        .def("set_scene", [](GpuStage& g, const py::dict& scene) { g.set_scene(scene_of(scene)); }, py::arg("scene"))
        .def(
            "scene_depth",
            [](GpuStage& g, const std::vector<double>& R, const std::vector<double>& c) {
                if (R.size() != 9 || c.size() != 3) throw std::invalid_argument("R_wc is 9 numbers (row-major), c 3");
                g.scene_depth(R.data(), c.data());
            },
            py::arg("R_wc"), py::arg("c"))
        .def("set_depth", [](GpuStage& g, const py::array& d) { g.set_depth(to_mat<float>(d, CV_32F, 1)); }, py::arg("depth"))
        .def("depth", [](const GpuStage& g) { return from_mat<float>(g.depth()); })
        .def(
            "source_map",
            [](GpuStage& g, const std::vector<double>& w, const std::vector<double>& v, const py::dict& sh, double e, const std::vector<double>& al, const std::vector<double>& ac) {
                cv::Mat mx, my, kind;
                Stats st;
                g.source_map(motion_of(w, v, al, ac), shutter_of(sh), e, mx, my, &kind, &st);
                return py::make_tuple(from_mat<float>(mx), from_mat<float>(my), stats_dict(st), from_mat<uint8_t>(kind));
            },
            py::arg("omega"), py::arg("v"), py::arg("shutter"), py::arg("e") = 0.0, py::arg("alpha") = std::vector<double>{}, py::arg("accel") = std::vector<double>{})
        .def(
            "expose",
            [](GpuStage& g, const py::array& render, const std::vector<double>& w, const std::vector<double>& v, const py::dict& sh,
               double gamma, double beta, const std::vector<double>& al, const std::vector<double>& ac) {
                Stats st;
                cv::Mat lin = g.expose(to_mat<uint8_t>(render, CV_8U, 3), motion_of(w, v, al, ac), shutter_of(sh), gamma, beta, &st);
                return py::make_tuple(from_mat<float>(lin), stats_dict(st));
            },
            py::arg("render"), py::arg("omega"), py::arg("v"), py::arg("shutter"), py::arg("gamma"), py::arg("beta"), py::arg("alpha") = std::vector<double>{}, py::arg("accel") = std::vector<double>{})
        .def(
            "sensor", [](GpuStage& g, const py::array& lin, const py::dict& s, uint64_t frame) {
                return from_mat<uint8_t>(g.sensor(to_mat<float>(lin, CV_32F, 3), sensor_of(s), frame));
            },
            py::arg("lin"), py::arg("sensor"), py::arg("frame") = 0)
        .def(
            "frame",
            [](GpuStage& g, const py::array& render, const std::vector<double>& w, const std::vector<double>& v, const py::dict& sh,
               const py::object& sensor, uint64_t frame, const std::vector<double>& al, const std::vector<double>& ac) {
                Stats st;
                SensorModel s;
                const bool has = !sensor.is_none();
                if (has) s = sensor_of(sensor.cast<py::dict>());
                cv::Mat out = g.frame(to_mat<uint8_t>(render, CV_8U, 3), motion_of(w, v, al, ac), shutter_of(sh), has ? &s : nullptr, frame, &st);
                return py::make_tuple(from_mat<uint8_t>(out), stats_dict(st));
            },
            py::arg("render"), py::arg("omega"), py::arg("v"), py::arg("shutter"), py::arg("sensor") = py::none(), py::arg("frame") = 0, py::arg("alpha") = std::vector<double>{},
            py::arg("accel") = std::vector<double>{});
}
