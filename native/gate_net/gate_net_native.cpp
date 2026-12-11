// gate_net_native.cpp -- _gate_net_native: gnet::LearnedFrameDriver for Python
// (flight_client/gate_net.py TrtCornerNet). Built by `native/build.sh gate_net` only where the
// TensorRT headers and libraries are (the board; a laptop with --trt-root).
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstring>

#include "aux_post.hpp"
#include "learned_driver.hpp"

namespace py = pybind11;
using namespace gnet;

namespace {

template <typename T>
T get(const py::dict& d, const char* k, T dflt) {
    return d.contains(k) ? d[k].cast<T>() : dflt;
}

class PyDriver {
public:
    explicit PyDriver(const py::dict& d) {
        DriverConfig c;
        if (!d.contains("engine")) throw std::invalid_argument("LearnedFrameDriver: no engine");
        c.engine = d["engine"].cast<std::string>();
        c.decode.name = get<std::string>(d, "decode", "rtmo_head");
        c.decode.score_min = static_cast<float>(get<double>(d, "score_min", 0.4));
        c.decode.nms_iou = get<double>(d, "nms_iou", 0.65);
        c.decode.max_inst = get<int>(d, "max_inst", 6);
        c.input_w = get<int>(d, "input_w", 640);
        c.input_h = get<int>(d, "input_h", 384);
        c.n_priors = get<int>(d, "n_priors", 0);
        c.dcc_weights = get<std::string>(d, "dcc_weights", "");
        c.dcc_threads = get<int>(d, "dcc_threads", 1);
        drv_.reset(new LearnedFrameDriver(c));
    }

    py::tuple infer(py::array_t<uint8_t, py::array::c_style | py::array::forcecast> img) {
        if (img.ndim() != 3 || img.shape(2) != 3) throw std::invalid_argument("infer: an HxWx3 uint8 BGR image");
        cv::Mat m(static_cast<int>(img.shape(0)), static_cast<int>(img.shape(1)), CV_8UC3,
                  const_cast<uint8_t*>(img.data()));
        NetResult r;
        {
            py::gil_scoped_release nogil;
            r = drv_->infer(m);
        }
        const py::ssize_t n = static_cast<py::ssize_t>(r.inst.size());
        py::array_t<double> sc(n);
        py::array_t<double> bb(std::vector<py::ssize_t>{n, 4});
        py::array_t<double> kp(std::vector<py::ssize_t>{n, 8, 2});
        py::array_t<double> kc(std::vector<py::ssize_t>{n, 8});
        auto S = sc.mutable_unchecked<1>();
        auto B = bb.mutable_unchecked<2>();
        auto K = kp.mutable_unchecked<3>();
        auto C = kc.mutable_unchecked<2>();
        for (py::ssize_t i = 0; i < n; ++i) {
            S(i) = static_cast<double>(r.inst[i].score);
            for (int c = 0; c < 4; ++c) B(i, c) = r.box_src[i][c];
            for (int c = 0; c < 8; ++c) {
                K(i, c, 0) = r.kpts_src[i][2 * c];
                K(i, c, 1) = r.kpts_src[i][2 * c + 1];
                C(i, c) = static_cast<double>(r.inst[i].kconf[c]);
            }
        }
        py::dict ms;
        ms["pre"] = r.ms_pre;
        ms["infer"] = r.ms_infer;
        ms["decode"] = r.ms_decode;
        ms["total"] = r.ms_total;
        return py::make_tuple(sc, bb, kp, kc, r.n_raw, ms);
    }

    // the raw graph outputs of the last infer (the equivalence tests compare them to onnxruntime's)
    py::dict last_raw() {
        py::dict o;
        for (const auto& t : drv_->runner().tensors()) {
            if (t.input) continue;
            std::vector<py::ssize_t> shape(t.shape.begin(), t.shape.end());
            py::array_t<float> a(shape);
            std::memcpy(a.mutable_data(), drv_->runner().host(t.name), t.count * sizeof(float));
            o[py::str(t.name)] = a;
        }
        return o;
    }

    py::dict info() const {
        py::dict d, ts;
        for (const auto& t : drv_->runner().tensors()) {
            py::dict e;
            e["input"] = t.input;
            e["shape"] = t.shape;
            ts[py::str(t.name)] = e;
        }
        d["tensors"] = ts;
        d["trt_version"] = trt_version();
        d["device"] = drv_->runner().device_name();
        d["decode"] = drv_->config().decode.name;
        d["n_priors"] = drv_->config().n_priors;
        return d;
    }

private:
    std::unique_ptr<LearnedFrameDriver> drv_;
};

// One engine, raw: a float32 input tensor in, every output tensor out by name. The auxiliary heads'
// runtime (flight_client/aux_heads.py TrtBackend: the out-of-frame fallback, later the close-range pose
// head); their decode is in Python. The same TrtRunner as the main net, on a CUDA stream of its own.
class PyEngine {
public:
    PyEngine(const std::string& path, bool low_priority) : r_(new TrtRunner(path, low_priority)) {}

    py::dict run(py::array_t<float, py::array::c_style | py::array::forcecast> x) {
        const TensorInfo& in = r_->input();
        if (static_cast<size_t>(x.size()) != in.count)
            throw std::invalid_argument("TrtEngine.run: " + std::to_string(x.size()) + " values, the input " + in.name +
                                        " takes " + std::to_string(in.count));
        std::memcpy(r_->host(in.name), x.data(), in.count * sizeof(float));
        {
            py::gil_scoped_release nogil;
            r_->run();
        }
        py::dict o;
        for (const auto& t : r_->tensors()) {
            if (t.input) continue;
            std::vector<py::ssize_t> shape(t.shape.begin(), t.shape.end());
            py::array_t<float> a(shape);
            std::memcpy(a.mutable_data(), r_->host(t.name), t.count * sizeof(float));
            o[py::str(t.name)] = a;
        }
        return o;
    }

    py::dict info() const {
        py::dict d, ts;
        for (const auto& t : r_->tensors()) {
            py::dict e;
            e["input"] = t.input;
            e["shape"] = t.shape;
            ts[py::str(t.name)] = e;
        }
        d["tensors"] = ts;
        d["trt_version"] = trt_version();
        d["device"] = r_->device_name();
        return d;
    }

private:
    std::unique_ptr<TrtRunner> r_;
};

// aux_post: the out-of-frame head's PnP (None or a dict like tools/amodal_corners/pose.solve's)
py::object amodal_solve_pose_py(py::array_t<double, py::array::c_style | py::array::forcecast> K,
                                py::array_t<double, py::array::c_style | py::array::forcecast> dist, double r_lim, double scale,
                                py::array_t<double, py::array::c_style | py::array::forcecast> uv,
                                py::array_t<bool, py::array::c_style | py::array::forcecast> use, py::object sigma) {
    if (K.size() != 9 || dist.size() != 5 || uv.size() != 16 || use.size() != 8)
        throw std::invalid_argument("amodal_solve_pose: K 3x3, dist 5, uv 8x2, use 8");
    AmodalCamera cam;
    std::memcpy(cam.K, K.data(), sizeof(cam.K));
    std::memcpy(cam.dist, dist.data(), sizeof(cam.dist));
    cam.r_lim = r_lim;
    cam.scale = scale;
    std::vector<double> sg;
    if (!sigma.is_none()) {
        auto s = sigma.cast<py::array_t<double, py::array::c_style | py::array::forcecast>>();
        if (s.size() != 8) throw std::invalid_argument("amodal_solve_pose: sigma 8");
        sg.assign(s.data(), s.data() + 8);
    }
    AmodalPose p;
    bool ok;
    {
        py::gil_scoped_release nogil;
        ok = amodal_solve_pose(cam, uv.data(), use.data(), sg.empty() ? nullptr : sg.data(), p);
    }
    if (!ok) return py::none();
    py::array_t<double> R(std::vector<py::ssize_t>{3, 3}), t(3), C(std::vector<py::ssize_t>{3, 3});
    std::memcpy(R.mutable_data(), p.R, sizeof(p.R));
    std::memcpy(t.mutable_data(), p.t, sizeof(p.t));
    std::memcpy(C.mutable_data(), p.cov_t, sizeof(p.cov_t));
    py::dict d;
    d["R"] = R;
    d["t"] = t;
    d["cov_t"] = C;
    d["cov_n_deg"] = p.cov_n_deg;
    d["rms_norm"] = p.rms_norm;
    d["n"] = p.n;
    return d;
}

py::array_t<float> amodal_prep_py(py::array_t<uint8_t, py::array::c_style | py::array::forcecast> img, int pic_w, int pic_h,
                                  int canvas_w, int canvas_h, int y0, int pad) {
    if (img.ndim() != 3 || img.shape(2) != 3) throw std::invalid_argument("amodal_prep: an HxWx3 uint8 BGR image");
    cv::Mat m(static_cast<int>(img.shape(0)), static_cast<int>(img.shape(1)), CV_8UC3, const_cast<uint8_t*>(img.data()));
    py::array_t<float> out(std::vector<py::ssize_t>{1, 3, canvas_h, canvas_w});
    float* o = out.mutable_data();
    {
        py::gil_scoped_release nogil;
        amodal_prep(m, pic_w, pic_h, canvas_w, canvas_h, y0, pad, o);
    }
    return out;
}

}  // namespace

PYBIND11_MODULE(_gate_net_native, m) {
    m.doc() = "the learned gate-corner detector's TensorRT runtime (native/gate_net)";
    py::class_<PyDriver>(m, "LearnedFrameDriver")
        .def(py::init<const py::dict&>(), py::arg("cfg"))
        .def("infer", &PyDriver::infer, py::arg("img"),
             "tap BGR -> (scores (n,), boxes (n,4), kpts (n,8,2), kpt_scores (n,8), n_raw, ms) in tap px")
        .def("last_raw", &PyDriver::last_raw)
        .def("info", &PyDriver::info);
    py::class_<PyEngine>(m, "TrtEngine")
        .def(py::init<const std::string&, bool>(), py::arg("engine"), py::arg("low_priority") = false,
             "low_priority: the device's lowest stream priority (default: its highest, as the main net)")
        .def("run", &PyEngine::run, py::arg("x"), "float32 input (its shape's element count) -> {output name: float32 array}")
        .def("info", &PyEngine::info);
    m.def("amodal_solve_pose", &amodal_solve_pose_py, py::arg("K"), py::arg("dist"), py::arg("r_lim"), py::arg("scale"),
          py::arg("uv"), py::arg("use"), py::arg("sigma") = py::none(),
          "tools/amodal_corners/pose.solve in C++ (aux_post.cpp): None or dict(R, t, cov_t, cov_n_deg, rms_norm, n)");
    m.def("amodal_prep", &amodal_prep_py, py::arg("img"), py::arg("pic_w"), py::arg("pic_h"), py::arg("canvas_w"),
          py::arg("canvas_h"), py::arg("y0"), py::arg("pad"), "tap BGR -> (1, 3, canvas_h, canvas_w) float32 RGB / 255");
    m.def("trt_version", &trt_version, "the TensorRT library loaded, e.g. 10.3.0");
}
