// pyacc.hpp -- the configuration accessor over a py::dict (config_load.hpp says what an
// accessor is). The bindings' side of the loaders.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "config_load.hpp"

namespace gn_bind {

namespace py = pybind11;

struct PyAcc {
    py::dict d;
    explicit PyAcc(py::dict dict) : d(std::move(dict)) {}
    double num(const char* k) const { return py::cast<double>(d[k]); }
    int integer(const char* k) const { return py::cast<int>(d[k]); }
    long lng(const char* k) const { return py::cast<long>(d[k]); }
    bool flag(const char* k) const { return py::cast<bool>(d[k]); }
    std::vector<double> vec(const char* k) const {
        auto a = py::cast<py::array_t<double, py::array::c_style | py::array::forcecast>>(d[k]);
        return std::vector<double>(a.data(), a.data() + a.size());
    }
    std::vector<std::vector<int>> ivecs(const char* k) const {
        std::vector<std::vector<int>> out;
        for (py::handle r : py::cast<py::list>(d[k])) out.push_back(py::cast<std::vector<int>>(r));
        return out;
    }
    gn_load::U8Mat u8mat(const char* k) const {
        auto a = py::cast<py::array_t<uint8_t, py::array::c_style | py::array::forcecast>>(d[k]);
        gn_load::U8Mat m;
        m.rows = static_cast<int>(a.shape(0));
        m.cols = static_cast<int>(a.shape(1));
        m.data.assign(a.data(), a.data() + a.size());
        return m;
    }
    bool has(const char* k) const { return d.contains(k) && !d[k].is_none(); }
    PyAcc sub(const char* k) const { return PyAcc(py::cast<py::dict>(d[k])); }
};

}  // namespace gn_bind
