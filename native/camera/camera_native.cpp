// camera_native.cpp -- _camera_native: the camera module (mkv_source.hpp, gst_camera.hpp) and the
// run's video recording (native/recording/video_recorder.hpp) for Python. Stage 5 of the C++
// port. The Python face is onboard/seqlib/native_cam.py.
//
// The GIL: GStreamer's streaming threads call back into Python (the camera_frame record), so
// every call here that waits on those threads -- start, stop, the writer's EOS, the destructor --
// releases it first, and every callback takes it.
#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cmath>

#include "gst_camera.hpp"
#include "mkv_source.hpp"

namespace py = pybind11;
using namespace cam;

namespace {

py::object mat_to_array(const cv::Mat& img) {
    if (img.empty()) return py::none();
    py::array_t<uint8_t> a({img.rows, img.cols, img.channels()});
    if (img.isContinuous()) {
        std::memcpy(a.mutable_data(), img.data, static_cast<size_t>(img.rows) * img.cols * img.channels());
    } else {
        for (int y = 0; y < img.rows; ++y)
            std::memcpy(a.mutable_data(y), img.ptr(y), static_cast<size_t>(img.cols) * img.channels());
    }
    return std::move(a);
}

template <typename T>
T cfg_get(const py::dict& d, const char* key, T dflt) {
    if (!d.contains(key) || d[key].is_none()) return dflt;
    return d[key].cast<T>();
}

py::tuple frame_tuple(const rec::EncodedFrame& f) {
    return py::make_tuple(f.pts_ns, f.dts_ns ? py::object(py::int_(*f.dts_ns)) : py::object(py::none()),
                          f.duration_ns ? py::object(py::int_(*f.duration_ns)) : py::object(py::none()), f.keyframe,
                          py::bytes(reinterpret_cast<const char*>(f.data->data()), f.data->size()), f.frame);
}

rec::EncodedFrame frame_of(const py::tuple& t) {
    rec::EncodedFrame f;
    f.pts_ns = t[0].cast<int64_t>();
    if (!t[1].is_none()) f.dts_ns = t[1].cast<int64_t>();
    if (!t[2].is_none()) f.duration_ns = t[2].cast<int64_t>();
    f.keyframe = t[3].cast<bool>();
    std::string data = t[4].cast<std::string>();
    f.data = std::make_shared<std::vector<uint8_t>>(data.begin(), data.end());
    f.frame = t[5].cast<int64_t>();
    return f;
}

// The camera with its recorder, as CameraCapture held them together.
struct PyCamera {
    std::unique_ptr<GstCamera> cam;
    std::unique_ptr<rec::VideoRecorder> recorder;
    py::object on_frame, on_event;

    PyCamera(const py::dict& d, double preroll_s, bool test_source, py::object frame_cb, py::object event_cb)
        : on_frame(std::move(frame_cb)), on_event(std::move(event_cb)) {
        CameraConfig c;
        c.pipeline = cfg_get<std::string>(d, "pipeline", "");
        c.sensor_id = cfg_get<int>(d, "sensor_id", 0);
        c.width = cfg_get<int>(d, "width", 1920);
        c.height = cfg_get<int>(d, "height", 1080);
        c.fps = cfg_get<int>(d, "fps", 30);
        c.bitrate_kbps = cfg_get<int>(d, "bitrate_kbps", 8000);
        c.flip = cfg_get<int>(d, "flip", 0);
        c.argus_props = cfg_get<std::string>(d, "argus_props", "");
        c.tap = d.contains("tap") && py::bool_(d["tap"]);
        c.tap_width = cfg_get<int>(d, "tap_width", 0);
        c.test_source = test_source;
        cam = std::make_unique<GstCamera>(c);
        recorder = std::make_unique<rec::VideoRecorder>(preroll_s);
        rec::VideoRecorder* r = recorder.get();
        GstCamera* g = cam.get();
        cam->on_encoded = [r, g](const rec::EncodedFrame& f) {
            r->set_caps(g->encoded_caps());
            r->add(f);
        };
        if (!on_frame.is_none()) {
            PyObject* cb = on_frame.ptr();
            cam->on_frame = [cb](const FrameRecord& fr) {
                py::gil_scoped_acquire gil;
                try {
                    py::reinterpret_borrow<py::object>(cb)(fr.frame, fr.pts_ns, fr.t_mono, fr.t_handoff, fr.dt_ms,
                                                           fr.latency_ms);
                } catch (py::error_already_set& e) {
                    e.discard_as_unraisable("camera_frame record");
                }
            };
        }
        if (!on_event.is_none()) {
            PyObject* cb = on_event.ptr();
            cam->on_event = [cb](const std::string& kind, const std::string& detail) {
                py::gil_scoped_acquire gil;
                py::reinterpret_borrow<py::object>(cb)(kind, detail);
            };
        }
    }

    ~PyCamera() {
        {
            py::gil_scoped_release nogil;             // the streaming threads may be waiting for it
            if (recorder) recorder->detach();
            cam.reset();
            recorder.reset();
        }
    }
};

}  // namespace

PYBIND11_MODULE(_camera_native, m) {
    m.doc() = "The camera module in C++ (native/camera, native/recording): camera.mkv playback, the live "
              "GStreamer camera with its tap, and the run's video recording. Stage 5 of the C++ port.";

    py::class_<MkvSource>(m, "MkvSource")
        .def(py::init<const std::string&, int64_t>(), py::arg("path"), py::arg("first_frame"))
        .def("tap_width", &MkvSource::tap_width)
        .def("frame", [](MkvSource& s, int64_t n) { return mat_to_array(s.frame(n)); })
        .def_property_readonly("n_decoded", &MkvSource::n_decoded)
        .def_static("stamps_from_log", &MkvSource::stamps_from_log)
        .def("describe", &MkvSource::describe);

    py::class_<rec::EncodedRing>(m, "EncodedRing")
        .def(py::init<double>())
        .def("add", [](rec::EncodedRing& r, const py::tuple& item) { r.add(frame_of(item)); })
        .def("from_pts",
             [](const rec::EncodedRing& r, int64_t pts) {
                 py::list out;
                 for (const auto& f : r.from_pts(pts)) out.append(frame_tuple(f));
                 return out;
             })
        .def_property_readonly("items",
                               [](const rec::EncodedRing& r) {
                                   py::list out;
                                   for (const auto& f : r.items()) out.append(frame_tuple(f));
                                   return out;
                               })
        .def_property_readonly("bytes", &rec::EncodedRing::bytes);

    py::class_<PyCamera>(m, "Camera")
        .def(py::init<const py::dict&, double, bool, py::object, py::object>(), py::arg("cfg"), py::arg("preroll_s"),
             py::arg("test_source") = false, py::arg("on_frame") = py::none(), py::arg("on_event") = py::none())
        .def("start",
             [](PyCamera& c) {
                 py::gil_scoped_release nogil;
                 c.cam->start();
             })
        .def("stop",
             [](PyCamera& c) {
                 py::gil_scoped_release nogil;
                 c.cam->stop();
             })
        .def("take_tap",
             [](PyCamera& c, double timeout) -> py::object {
                 Image im;
                 bool ok;
                 {
                     py::gil_scoped_release nogil;
                     ok = c.cam->take(im, timeout);
                 }
                 if (!ok) return py::none();
                 return py::make_tuple(im.pts_ns, im.stamp, mat_to_array(im.data));
             },
             py::arg("timeout") = 0.5)
        .def("attach_writer",
             [](PyCamera& c, const std::string& run_dir, double t_from_mono) {
                 int64_t base = c.cam->base_ns();
                 int64_t pts_from = base ? static_cast<int64_t>(t_from_mono * 1e9) - base : 0;
                 py::gil_scoped_release nogil;
                 c.recorder->set_caps(c.cam->encoded_caps());
                 c.recorder->attach(run_dir, pts_from);
             })
        .def("detach_writer",
             [](PyCamera& c) -> py::object {
                 std::optional<rec::WriterStats> s;
                 {
                     py::gil_scoped_release nogil;
                     s = c.recorder->detach();
                 }
                 if (!s) return py::none();
                 py::dict d;
                 d["path"] = s->path;
                 d["frames"] = s->frames;
                 d["preroll_frames"] = s->preroll_frames;
                 d["errors"] = s->errors;
                 d["first_frame"] = s->first_frame ? py::object(py::int_(*s->first_frame)) : py::object(py::none());
                 d["t0_pts"] = s->t0_pts ? py::object(py::int_(*s->t0_pts)) : py::object(py::none());
                 d["bytes"] = s->size_bytes;
                 return std::move(d);
             })
        .def("t_mono_of_pts",
             [](PyCamera& c, int64_t pts) -> py::object {
                 auto t = c.cam->t_mono_of_pts(pts);
                 if (!t) return py::none();
                 return py::float_(*t);
             })
        .def("poll_bus", [](PyCamera& c) { return c.cam->poll_bus(); })
        .def_property_readonly("frames", [](PyCamera& c) { return c.cam->frames(); })
        .def_property_readonly("encoded", [](PyCamera& c) { return c.cam->encoded(); })
        .def_property_readonly("no_pts", [](PyCamera& c) { return c.cam->no_pts(); })
        .def_property_readonly("tapped", [](PyCamera& c) { return c.cam->tapped(); })
        .def_property_readonly("tap_dropped", [](PyCamera& c) { return c.cam->tap_dropped(); })
        .def_property_readonly("tap_stride", [](PyCamera& c) { return c.cam->tap_stride(); })
        .def_property_readonly("base", [](PyCamera& c) { return c.cam->base_ns(); })
        .def_property_readonly("running", [](PyCamera& c) { return c.cam->running(); })
        .def_property_readonly("clock_domain", [](PyCamera& c) { return c.cam->clock_domain(); })
        .def_property_readonly("desc", [](PyCamera& c) { return c.cam->describe(); })
        .def_property_readonly("ring_frames", [](PyCamera& c) { return c.recorder->ring_frames(); });

    m.def("with_tap", &GstCamera::with_tap);
}
