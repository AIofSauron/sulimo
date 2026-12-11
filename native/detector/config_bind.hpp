// config_bind.hpp -- the classical detector's configuration from Python: gate_native.config(gd)'s
// dict -> gn::Config, GateDetector._inst()'s tuple -> gn::Inst. Shared by the _gate_native binding
// (gate_native.cpp) and _gate_v2_native's stage-4 frame (native/detector_v2/gate_v2_native.cpp),
// so the two read the one dict the one way.
#pragma once

#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <opencv2/core.hpp>

#include "gate_core.hpp"
#include "pyacc.hpp"

namespace gn_bind {

namespace py = pybind11;
using namespace gn;
using F64Arr = py::array_t<double, py::array::c_style | py::array::forcecast>;

inline double getd(const py::dict& d, const char* k) { return py::cast<double>(d[k]); }
inline int geti(const py::dict& d, const char* k) { return py::cast<int>(d[k]); }
inline bool getb(const py::dict& d, const char* k) { return py::cast<bool>(d[k]); }
inline std::vector<double> getv(const py::dict& d, const char* k) {
    F64Arr a = py::cast<F64Arr>(d[k]);
    return std::vector<double>(a.data(), a.data() + a.size());
}

inline Config config_from(const py::dict& d) { return gn_load::config_from(PyAcc(d)); }

inline Inst inst_from(const py::tuple& t) {
    Inst i;
    i.min_gate_area = py::cast<double>(t[0]);
    i.min_gate_dim = py::cast<double>(t[1]);
    i.max_gate_aspect = py::cast<double>(t[2]);
    i.max_range_m = py::cast<double>(t[3]);
    i.max_reproj_err_px = py::cast<double>(t[4]);
    i.reliable_range_m = py::cast<double>(t[5]);
    i.range_trusted_min_px = py::cast<double>(t[6]);
    i.near_clip_min_area_px = py::cast<double>(t[7]);
    i.max_area_frac = py::cast<double>(t[8]);
    return i;
}

}  // namespace gn_bind
