// estimator_bind.cpp -- _eskf15_native.EstimatorCore (estimator.hpp) for Python: stage 2c.
// The Python face is onboard/seqlib/native_est.py.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "estimator.hpp"

namespace py = pybind11;
using namespace eskf;
using namespace eskf::est;

namespace {

py::array a3(const V3& v) {
    py::array_t<double> a(3);
    std::memcpy(a.mutable_data(), v.data(), 3 * sizeof(double));
    return std::move(a);
}

std::array<double, 3> triple(py::handle o) {
    py::sequence s = py::reinterpret_borrow<py::sequence>(o);
    return {py::float_(s[0]).cast<double>(), py::float_(s[1]).cast<double>(), py::float_(s[2]).cast<double>()};
}

V3 v3(py::handle o) {
    auto t = triple(o);
    return V3(t[0], t[1], t[2]);
}

// the `est` topic's values, typed as start_sequence.Estimator publishes them (at_rest, armed: int)
py::tuple est_tuple(const EstRecord& r) {
    py::list l;
    for (int i = 0; i < 19; ++i) {
        if (i == 10 || i == 11)
            l.append(py::int_(static_cast<int>(r.v[i])));
        else
            l.append(py::float_(r.v[i]));
    }
    return py::tuple(l);
}

struct Holder {                        // the core, and the Python filter it lives in (kept alive)
    py::object filt;
    std::unique_ptr<EstimatorCore> c;
};

}  // namespace

void bind_estimator(py::module_& m) {
    py::class_<Holder>(m, "EstimatorCore")
        .def(py::init([](py::object filt, py::handle axes, py::dict consts) {
                 if (!py::bool_(py::getattr(filt, "FULL", py::bool_(false))))
                     throw py::type_error("EstimatorCore needs the filter's orchestration in C++ too "
                                          "(eskf15_native.make_full_class, ESKF15_NATIVE_FULL)");
                 auto A = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(axes);
                 if (!A || A.ndim() != 2 || A.shape(0) != 3 || A.shape(1) != 3)
                     throw py::value_error("axes: expected the 3x3 ImuAxes.m");
                 M3 M;
                 std::memcpy(M.data(), A.data(), 9 * sizeof(double));
                 Consts c;
                 c.g = consts["G"].cast<double>();
                 c.acc_1g = consts["ACC_1G"].cast<double>();
                 c.gyro_per_dps = consts["GYRO_PER_DPS"].cast<double>();
                 c.pad_update_min_dt = consts["PAD_UPDATE_MIN_DT"].cast<double>();
                 if (consts.contains("IMU_LAG_S")) c.imu_lag_s = consts["IMU_LAG_S"].cast<double>();
                 if (consts.contains("ACC_LAG_S")) c.acc_lag_s = consts["ACC_LAG_S"].cast<double>();
                 Holder h;
                 h.filt = filt;
                 h.c.reset(new EstimatorCore(filt.cast<Core&>(), M, c));
                 return h;
             }),
             py::arg("filt"), py::arg("axes"), py::arg("consts"))
        .def("on_imu", [](Holder& h, double t, py::handle acc, py::handle gyr) {
            bool predicted = false;
            h.c->e.recs.clear();
            auto r = h.c->on_imu(t, triple(acc), triple(gyr), predicted);
            h.c->e.recs.clear();
            return py::make_tuple(predicted, r ? py::object(est_tuple(*r)) : py::object(py::none()));
        }, "(predicted, the `est` record or None)")
        .def("on_attitude", [](Holder& h, double t, double r, double p) {
            h.c->e.recs.clear();
            h.c->on_attitude(t, r, p);
            h.c->e.recs.clear();
        })
        .def("convert", [](Holder& h, py::handle acc, py::handle gyr) {
            V3 a, w;
            h.c->convert(triple(acc), triple(gyr), a, w);
            return py::make_tuple(a3(a), a3(w));
        })
        .def("motion", [](Holder& h, double now, double window_s) -> py::object {
            auto r = h.c->motion(now, window_s);
            if (!r) return py::none();
            return py::make_tuple(r->first, r->second);
        })
        .def("pose", [](Holder& h) {
            auto [p, v, eu, sig] = h.c->pose();
            return py::make_tuple(a3(p), a3(v), a3(eu), sig);
        })
        .def("rest_begin", [](Holder& h) { h.c->rest_begin(); })
        .def("rest_end", [](Holder& h) {
            RestStats s = h.c->rest_end();
            py::dict d;
            d["n"] = s.n;
            if (s.n == 0) return d;
            d["a_mean"] = a3(s.a_mean);
            d["a_norm"] = s.a_norm;
            d["a_std"] = s.a_std;
            d["w_mean"] = a3(s.w_mean);
            d["w_std"] = s.w_std;
            py::array_t<double> W({static_cast<py::ssize_t>(s.w_samples.rows()), static_cast<py::ssize_t>(3)});
            std::memcpy(W.mutable_data(), s.w_samples.data(), s.w_samples.size() * sizeof(double));
            d["w_samples"] = W;
            return d;
        })
        .def("seed", [](Holder& h, py::handle a_mean, py::object w, double yaw) {
            MatX W;
            const MatX* wp = nullptr;
            if (!w.is_none()) {
                auto arr = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(w);
                if (arr.size() > 0) {
                    W.resize(arr.shape(0), 3);
                    std::memcpy(W.data(), arr.data(), W.size() * sizeof(double));
                    wp = &W;
                }
            }
            h.c->e.recs.clear();
            const double r = h.c->seed(v3(a_mean), wp, yaw);
            h.c->e.recs.clear();
            return r;
        })
        .def("set_armed", [](Holder& h) { h.c->set_armed(); })
        .def_property("on_pad", [](Holder& h) { return h.c->on_pad; }, [](Holder& h, bool v) { h.c->on_pad = v; })
        .def_property("predict_enabled", [](Holder& h) { return h.c->predict_enabled; },
                      [](Holder& h, bool v) { h.c->predict_enabled = v; })
        .def_property_readonly("n_pad_zupt", [](Holder& h) { return h.c->n_pad_zupt; })
        .def_property_readonly("n", [](Holder& h) { return h.c->n; })
        .def_property_readonly("collect_rest", [](Holder& h) { return h.c->collect_rest; })
        .def_property_readonly("t_prev", [](Holder& h) {
            return h.c->has_t_prev ? py::object(py::float_(h.c->t_prev)) : py::object(py::none());
        })
        .def_property_readonly("t_pad_update", [](Holder& h) { return h.c->t_pad_update; });
}
