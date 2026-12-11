// gsc_net_py.cpp -- _gsc_net_native: gsc_net.hpp for offline tooling (the accuracy checks and the offline runner).
//   GscNetGpu(engine, onnx="", fp16=True, thr=0.3).run(bgr) -> (dict like gsc_frame.GscNet.decode: seg, cells; the 640 x 360 picture; ms)
//   area_resize(bgr) -> the GPU INTER_AREA 640 x 360 picture
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "gsc_net.hpp"

namespace py = pybind11;

namespace {

template <class T, class S>
py::array_t<T> arr(const std::vector<S>& v, std::vector<py::ssize_t> shape) {
    py::array_t<T> a(shape);
    T* p = a.mutable_data();
    for (size_t k = 0; k < v.size(); ++k) p[k] = static_cast<T>(v[k]);
    return a;
}

}  // namespace

PYBIND11_MODULE(_gsc_net_native, m) {
    py::class_<gsc::GscNetGpu>(m, "GscNetGpu")
        .def(py::init<const std::string&, const std::string&, bool, float, bool>(), py::arg("engine"), py::arg("onnx") = "", py::arg("fp16") = true,
             py::arg("thr") = 0.3f, py::arg("low_priority") = true)
        .def("info", &gsc::GscNetGpu::info)
        .def("run", [](gsc::GscNetGpu& net, py::array_t<uint8_t, py::array::c_style | py::array::forcecast> img) {
            if (img.ndim() != 3 || img.shape(2) != 3) throw std::invalid_argument("run: an h x w x 3 BGR picture");
            const int h = static_cast<int>(img.shape(0)), w = static_cast<int>(img.shape(1));
            gsc::NetCells c;
            std::vector<uint8_t> pic;
            gsc::NetTiming tm;
            {
                py::gil_scoped_release rel;
                net.run(img.data(), w, h, static_cast<size_t>(w) * 3, c, pic, &tm);
            }
            const py::ssize_t n = c.n;
            py::dict cells;
            cells["j"] = arr<int16_t>(c.j, {n});
            cells["i"] = arr<int16_t>(c.i, {n});
            py::module_ np = py::module_::import("numpy");
            cells["pgate"] = arr<float>(c.pgate, {n}).attr("astype")(np.attr("float16"));
            cells["pside"] = arr<float>(c.pside, {n}).attr("astype")(np.attr("float16"));
            cells["bar"] = arr<uint8_t>(c.bar, {n});
            cells["pbar"] = arr<float>(c.pbar, {n}).attr("astype")(np.attr("float16"));
            cells["pmem"] = arr<float>(c.pmem, {n, 3}).attr("astype")(np.attr("float16"));
            cells["xy"] = arr<float>(c.xy, {n, 2});
            cells["L"] = arr<float>(c.L, {n, 3});
            cells["ctr"] = arr<float>(c.ctr, {n, 3});
            py::dict d;
            d["seg"] = arr<uint8_t>(c.seg, {90, 160});
            d["cells"] = cells;
            d["pv6"] = py::list();
            py::dict t;
            t["stage"] = tm.stage;
            t["gpu"] = tm.gpu;
            t["total"] = tm.total;
            t["h2d"] = tm.h2d; t["prep"] = tm.prep; t["infer"] = tm.infer; t["decode"] = tm.decode; t["d2h"] = tm.d2h;
            return py::make_tuple(d, arr<uint8_t>(pic, {360, 640, 3}), t);
        });
    m.def("area_resize", [](py::array_t<uint8_t, py::array::c_style | py::array::forcecast> img) {
        const int h = static_cast<int>(img.shape(0)), w = static_cast<int>(img.shape(1));
        std::vector<uint8_t> out(640 * 360 * 3);
        gsc::gpu_area_resize(img.data(), w, h, static_cast<size_t>(w) * 3, out.data());
        return arr<uint8_t>(out, {360, 640, 3});
    });
}
