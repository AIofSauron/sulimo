// eskf15_native.cpp -- the pybind11 module _eskf15_native: eskf::Core as a Python base
// class. flight_client/eskf15_native.py subclasses it into the drop-in eskf15.ESKF15.
//
// Arrays the reference keeps as attributes (p, v, q, ab, wb, P, accel_scale, gyro_scale,
// g_ned, w_body, a_body, last_a_world) are returned as numpy VIEWS of the filter's own
// buffers, copy-on-write (eskf15_core.hpp, class Cow): `e.P[0:3, :] = 0` writes the
// filter, as it does on the reference's array; an array a caller keeps across an update
// keeps the values it had, as the reference's does when the update rebinds `self.P`.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "eskf15_core.hpp"

namespace py = pybind11;
using namespace eskf;

namespace {

using Arr = py::array_t<double, py::array::c_style | py::array::forcecast>;

Arr as_arr(py::handle o) {
    Arr a = Arr::ensure(o);
    if (!a) throw py::error_already_set();
    return a;
}

V3 to3(py::handle o, const char* what) {
    Arr a = as_arr(o);
    if (a.size() != 3) throw py::value_error(std::string(what) + ": expected 3 values");
    const double* d = a.data();
    return V3(d[0], d[1], d[2]);
}

V4 to4(py::handle o, const char* what) {
    Arr a = as_arr(o);
    if (a.size() != 4) throw py::value_error(std::string(what) + ": expected 4 values");
    const double* d = a.data();
    return V4(d[0], d[1], d[2], d[3]);
}

M3 to33(py::handle o, const char* what) {
    Arr a = as_arr(o);
    if (a.ndim() != 2 || a.shape(0) != 3 || a.shape(1) != 3) throw py::value_error(std::string(what) + ": expected 3x3");
    M3 m;
    std::memcpy(m.data(), a.data(), 9 * sizeof(double));
    return m;
}

M15 to1515(py::handle o, const char* what) {
    Arr a = as_arr(o);
    if (a.ndim() != 2 || a.shape(0) != 15 || a.shape(1) != 15) throw py::value_error(std::string(what) + ": expected 15x15");
    M15 m;
    std::memcpy(m.data(), a.data(), 225 * sizeof(double));
    return m;
}

MatX to_mat(py::handle o) {                      // 2-D (the caller did np.atleast_2d)
    Arr a = as_arr(o);
    if (a.ndim() != 2) throw py::value_error("expected a 2-D array");
    MatX m(a.shape(0), a.shape(1));
    if (m.size()) std::memcpy(m.data(), a.data(), m.size() * sizeof(double));
    return m;
}

VecX to_vec(py::handle o) {
    Arr a = as_arr(o);
    VecX v(a.size());
    if (v.size()) std::memcpy(v.data(), a.data(), v.size() * sizeof(double));
    return v;
}

py::array out_vec(const double* d, ssize_t n) {
    py::array_t<double> a(n);
    std::memcpy(a.mutable_data(), d, n * sizeof(double));
    return std::move(a);
}

py::array out_mat(const double* d, ssize_t r, ssize_t c) {   // d row-major
    py::array_t<double> a({r, c});
    std::memcpy(a.mutable_data(), d, r * c * sizeof(double));
    return std::move(a);
}

py::array out_matx(const MatX& m) { return out_mat(m.data(), m.rows(), m.cols()); }

// A numpy view of a copy-on-write buffer; the capsule holds a reference to it.
py::array view(const Cow& c, std::vector<ssize_t> shape) {
    auto* h = new std::shared_ptr<double>(c.share());
    py::capsule cap(h, [](void* p) { delete static_cast<std::shared_ptr<double>*>(p); });
    std::vector<ssize_t> strides(shape.size());
    ssize_t s = sizeof(double);
    for (size_t i = shape.size(); i-- > 0;) {
        strides[i] = s;
        s *= shape[i];
    }
    return py::array(py::dtype::of<double>(), shape, strides, h->get(), cap);
}

void assign(Cow& c, py::handle o, const char* what) {
    Arr a = as_arr(o);
    if (static_cast<size_t>(a.size()) != c.size())
        throw py::value_error(std::string(what) + ": expected " + std::to_string(c.size()) + " values");
    const double* src = a.data();          // `a` keeps the source alive (it may be a view of c)
    std::memmove(c.fresh(), src, c.size() * sizeof(double));
}

TUs tus_from(py::handle o) {
    if (o.is_none()) return TUs::none();
    if (PyFloat_Check(o.ptr())) return TUs::of_float(PyFloat_AsDouble(o.ptr()));
    if (PyLong_Check(o.ptr()) || PyIndex_Check(o.ptr())) {
        py::object i = py::reinterpret_steal<py::object>(PyNumber_Index(o.ptr()));
        if (!i) throw py::error_already_set();
        return TUs::of_int(i.cast<int64_t>());
    }
    return TUs::of_float(py::float_(py::reinterpret_borrow<py::object>(o)).cast<double>());
}

py::object tus_to(const TUs& t) {
    if (t.k == TUs::INT) return py::int_(t.i);
    if (t.k == TUs::FLT) return py::float_(t.f);
    return py::none();
}

py::tuple rec_tuple(const Rec& r) {
    py::object nis = r.has_nis ? py::object(py::float_(r.nis)) : py::object(py::none());
    py::object innov = r.has_innov ? py::object(out_vec(r.innov.data(), r.innov.size())) : py::object(py::none());
    // eskf15.UpdateResult's positional order: name, accepted, nis, dof, inflated, dp_norm,
    // dv_norm, dtheta_norm, rewound_ms, innov
    return py::make_tuple(r.name, r.accepted, nis, r.dof, r.inflated, r.dp, r.dv, r.dth, 0.0, innov);
}

py::list take_records(Core& c) {
    py::list out;
    for (const Rec& r : c.recs) out.append(rec_tuple(r));
    c.recs.clear();
    return out;
}

py::tuple take_one(Core& c) {
    if (c.recs.size() != 1) {
        c.recs.clear();
        throw std::logic_error("expected exactly one UpdateResult");
    }
    py::tuple t = rec_tuple(c.recs.front());
    c.recs.clear();
    return t;
}

py::object opt3(bool has, const V3& x) { return has ? py::object(out_vec(x.data(), 3)) : py::object(py::none()); }

void set_opt3(bool& has, V3& x, py::handle o, const char* what) {
    if (o.is_none()) {
        has = false;
        return;
    }
    x = to3(o, what);
    has = true;
}

Pad pad_from(py::handle o) {
    Pad p;
    py::sequence s = py::reinterpret_borrow<py::sequence>(o);
    const std::string k = py::str(s[0]).cast<std::string>();
    if (k == "rest") {
        p.kind = 1;
        p.a = to3(s[1], "pad a");
        p.w = to3(s[2], "pad w");
    } else if (k == "zupt") {
        p.kind = 2;
        p.s = py::float_(s[1]).cast<double>();
    } else {
        p.kind = 3;
        p.a = to3(s[1], "level_fc y");
        p.s = py::float_(s[2]).cast<double>();
    }
    return p;
}

py::object pad_to(const Pad& p) {
    if (p.kind == 1) return py::make_tuple("rest", out_vec(p.a.data(), 3), out_vec(p.w.data(), 3));
    if (p.kind == 2) return py::make_tuple("zupt", p.s);
    return py::make_tuple("level_fc", out_vec(p.a.data(), 3), p.s);
}

py::object pads_to(const std::vector<Pad>& v) {     // the reference's None or [rec, ...]
    if (v.empty()) return py::none();
    py::list l;
    for (const Pad& p : v) l.append(pad_to(p));
    return l;
}

py::dict snap_dict(const Snap& e) {
    py::dict d;
    d["t_us"] = py::int_(e.t_us);
    d["dt"] = e.dt;
    d["a"] = out_vec(e.a.data(), 3);
    d["w"] = out_vec(e.w.data(), 3);
    d["a_rest"] = out_vec(e.a_rest.data(), 3);
    d["p"] = out_vec(e.p.data(), 3);
    d["v"] = out_vec(e.v.data(), 3);
    d["q"] = out_vec(e.q.data(), 4);
    d["ab"] = out_vec(e.ab.data(), 3);
    d["wb"] = out_vec(e.wb.data(), 3);
    d["P"] = out_mat(e.P.data(), 15, 15);
    d["pa"] = opt3(e.has_pa, e.pa);
    d["pw"] = opt3(e.has_pw, e.pw);
    d["rs"] = e.has_rs ? py::object(py::float_(e.rs)) : py::object(py::none());
    d["ar"] = e.ar;
    d["pad"] = pads_to(e.pads);
    return d;
}

// stage 2a (the full class): an UpdateResult tuple with the Rec's own rewound_ms
py::tuple full_rec(const Rec& r) {
    py::object nis = r.has_nis ? py::object(py::float_(r.nis)) : py::object(py::none());
    py::object innov = r.has_innov ? py::object(out_vec(r.innov.data(), r.innov.size())) : py::object(py::none());
    return py::make_tuple(r.name, r.accepted, nis, r.dof, r.inflated, r.dp, r.dv, r.dth, r.rewound_ms, innov);
}

// an optional float argument: nullptr for None, else the value (kept in `store`)
const double* full_opt(py::handle o, double& store) {
    if (o.is_none()) return nullptr;
    store = py::float_(py::reinterpret_borrow<py::object>(o)).cast<double>();
    return &store;
}

struct Tail {                   // the replay tail _rewind_begin hands to _rewind_end
    std::vector<Snap> v;
};

template <class Cls>
void cow_prop(Cls& cls, const char* name, Cow Core::*member, std::vector<ssize_t> shape, bool invalidates_dsa = false) {
    cls.def_property(
        name, [member, shape](Core& c) { return view(c.*member, shape); },
        [member, name, invalidates_dsa](Core& c, py::handle o) {
            assign(c.*member, o, name);
            if (invalidates_dsa) c.dsa_valid = false;
        });
}

}  // namespace

void bind_map_fusion(py::module_& m);   // map_fusion_bind.cpp (stage 2b)
void bind_estimator(py::module_& m);    // estimator_bind.cpp (stage 2c)

PYBIND11_MODULE(_eskf15_native, m) {
    m.doc() = "eskf15.ESKF15 numerics in C++ (see native/eskf/eskf15_core.hpp)";

    py::class_<Tail>(m, "_Tail").def("__len__", [](const Tail& t) { return t.v.size(); });

    py::class_<Core> cls(m, "Core");
    cls.def(py::init<>());

    // ---------------------------------------------------------------- arrays --
    cow_prop(cls, "p", &Core::p, {3});
    cow_prop(cls, "v", &Core::v, {3});
    cow_prop(cls, "q", &Core::q, {4});
    cow_prop(cls, "ab", &Core::ab, {3});
    cow_prop(cls, "wb", &Core::wb, {3});
    cow_prop(cls, "P", &Core::P, {15, 15});
    cow_prop(cls, "accel_scale", &Core::accel_scale, {3}, true);   // the reference rebuilds diag(s_a) on a rebind
    cow_prop(cls, "gyro_scale", &Core::gyro_scale, {3});
    cow_prop(cls, "g_ned", &Core::g_ned, {3});
    cow_prop(cls, "w_body", &Core::w_body, {3});
    cow_prop(cls, "a_body", &Core::a_body, {3});
    cow_prop(cls, "last_a_world", &Core::last_a_world, {3});
    cls.def_property_readonly("R", [](const Core& c) {
        const M3 R = quat_to_rot(c.getq());
        return out_mat(R.data(), 3, 3);
    });

    // --------------------------------------------------------------- scalars --
#define DPROP(pyname, field) \
    cls.def_property(pyname, [](const Core& c) { return c.field; }, [](Core& c, double x) { c.field = x; })
    DPROP("sigma_a", sigma_a);
    DPROP("sigma_w", sigma_w);
    DPROP("sigma_aw", sigma_aw);
    DPROP("sigma_ww", sigma_ww);
    DPROP("sigma_prw", sigma_prw);
    DPROP("sigma_prw_z_scale", sigma_prw_z_scale);
    DPROP("sigma_aw_z_scale", sigma_aw_z_scale);
    DPROP("sigma_ab0_z_scale", sigma_ab0_z_scale);
#undef DPROP
#define BPROP(pyname, field) \
    cls.def_property(pyname, [](const Core& c) { return c.field; }, [](Core& c, bool x) { c.field = x; })
    BPROP("armed", armed);
    BPROP("at_rest", at_rest);
    BPROP("second_order_pos_jacobian", second_order);
#undef BPROP
#define IPROP(pyname, field) \
    cls.def_property(pyname, [](const Core& c) { return c.field; }, [](Core& c, long x) { c.field = x; })
    IPROP("n_predict", n_predict);
    IPROP("n_dt_reject", n_dt_reject);
    IPROP("ab_sanity_hits", ab_sanity_hits);
#undef IPROP
#define TPROP(pyname, field) \
    cls.def_property(pyname, [](const Core& c) { return tus_to(c.field); }, [](Core& c, py::handle o) { c.field = tus_from(o); })
    TPROP("t_us", t_us);
    TPROP("_abz_inflate_us", abz_inflate_us);
    TPROP("_arm_us", arm_us);
#undef TPROP
    cls.def_property("_arm_p", [](const Core& c) { return opt3(c.has_arm_p, c.arm_p); },
                     [](Core& c, py::handle o) { set_opt3(c.has_arm_p, c.arm_p, o, "_arm_p"); });
    cls.def_property("_prev_a", [](const Core& c) { return opt3(c.has_prev_a, c.prev_a); },
                     [](Core& c, py::handle o) { set_opt3(c.has_prev_a, c.prev_a, o, "_prev_a"); });
    cls.def_property("_prev_w", [](const Core& c) { return opt3(c.has_prev_w, c.prev_w); },
                     [](Core& c, py::handle o) { set_opt3(c.has_prev_w, c.prev_w, o, "_prev_w"); });
    cls.def_property(
        "_rest_since", [](const Core& c) { return c.has_rest_since ? py::object(py::float_(c.rest_since)) : py::object(py::none()); },
        [](Core& c, py::handle o) {
            if (o.is_none()) {
                c.has_rest_since = false;
            } else {
                c.rest_since = py::float_(py::reinterpret_borrow<py::object>(o)).cast<double>();
                c.has_rest_since = true;
            }
        });
    cls.def_property(
        "_launch_relief_done",
        [](const Core& c) -> py::object {
            if (c.launch_relief_done < 0) throw py::attribute_error("_launch_relief_done");
            return py::bool_(c.launch_relief_done == 1);
        },
        [](Core& c, py::handle o) { c.launch_relief_done = py::bool_(py::reinterpret_borrow<py::object>(o)) ? 1 : 0; });
    cls.def_property_readonly("_last_F", [](const Core& c) {
        if (!c.has_last_F) throw py::attribute_error("_last_F");
        return out_mat(c.last_F.data(), 15, 15);
    });
    cls.def_property_readonly("_last_k", [](const Core& c) { return out_vec(c.last_k.data(), 3); });

    // --------------------------------------------------------- configuration --
    cls.def("_set_config", [](Core& c, py::dict d) {
        Config& g = c.cfg;
        g.dt_max = d["DT_MAX"].cast<double>();
        g.ab_sanity = d["AB_SANITY"].cast<double>();
        g.rest_w = d["REST_W"].cast<double>();
        g.rest_a = d["REST_A"].cast<double>();
        g.rest_hold_s = d["REST_HOLD_S"].cast<double>();
        g.rewind_buf_s = d["REWIND_BUF_S"].cast<double>();
        g.sigma_zupt = d["SIGMA_ZUPT"].cast<double>();
        g.sigma_lvl = d["SIGMA_LVL"].cast<double>();
        g.sigma_gb = d["SIGMA_GB"].cast<double>();
        g.sigma_ab0 = d["SIGMA_AB0"].cast<double>();
        g.chi2_95 = d["CHI2_95"].cast<std::map<long, double>>();
        g.chi2_999 = d["CHI2_999"].cast<std::map<long, double>>();
    });
    cls.def("_set_hooks", [](Core& c, py::object envf, py::object print) {
        c.envf = [envf](const std::string& k, double dflt) { return envf(k, dflt).cast<double>(); };
        c.print = [print](const std::string& s) { print(s); };
    });
    cls.def("_set_gyro_map", [](Core& c, py::handle M, bool is_eye) {
        c.gyro_map = to33(M, "gyro_map");
        c.gyro_map_is_eye = is_eye;
    });
    cls.def("_set_euler", [](Core& c, bool e) { c.euler_integration = e; });
    cls.def("_reset_core", [](Core& c, py::handle p, py::handle v, py::handle q, py::handle P) {
        c.reset_core(to3(p, "p"), to3(v, "v"), to4(q, "q"), to1515(P, "P"));
    });

    // ------------------------------------------------------------ propagation --
    cls.def(
        "predict",
        [](Core& c, py::handle a, py::handle w, double dt, py::handle t_us, py::handle a_rest) {
            V3 ar;
            if (!a_rest.is_none()) ar = to3(a_rest, "a_rest");
            return c.predict(to3(a, "a_m"), to3(w, "w_m"), dt, tus_from(t_us), a_rest.is_none() ? nullptr : &ar);
        },
        py::arg("a_m"), py::arg("w_m"), py::arg("dt"), py::arg("t_us") = py::none(), py::arg("a_rest") = py::none());
    cls.def(
        "transition_matrix",
        [](Core& c, py::handle R, py::handle a, py::handle th, double dt, bool half, py::handle k) {
            V3 kk;
            if (!k.is_none()) kk = to3(k, "k");
            const M15 F = c.transition_matrix(to33(R, "R_eff"), to3(a, "a_eff"), to3(th, "dtheta"), dt, half,
                                              k.is_none() ? nullptr : &kk);
            return out_mat(F.data(), 15, 15);
        },
        py::arg("R_eff"), py::arg("a_eff"), py::arg("dtheta"), py::arg("dt"), py::arg("half_step"),
        py::arg("k") = py::none());
    cls.def(
        "_propagate_cov",
        [](Core& c, py::handle R, py::handle a, py::handle th, double dt, bool half, py::handle k) {
            V3 kk;
            if (!k.is_none()) kk = to3(k, "k");
            c.propagate_cov(to33(R, "R_eff"), to3(a, "a_eff"), to3(th, "dtheta"), dt, half, k.is_none() ? nullptr : &kk);
        },
        py::arg("R_eff"), py::arg("a_eff"), py::arg("dtheta"), py::arg("dt"), py::arg("half_step") = false,
        py::arg("k") = py::none());
    cls.def("_inflate_for_gap", [](Core& c, double g) { c.inflate_for_gap(g); });
    cls.def("_update_rest_state",
            [](Core& c, py::handle a, py::handle w, double dt) { c.update_rest_state(to3(a, "a_m"), to3(w, "w_m"), dt); });
    cls.def("_push_snapshot", [](Core& c, py::handle t, double dt, py::handle a, py::handle w, py::handle a_rest) {
        V3 ar;
        if (!a_rest.is_none()) ar = to3(a_rest, "a_rest");
        c.push_snapshot(tus_from(t), dt, to3(a, "a_m"), to3(w, "w_m"), a_rest.is_none() ? nullptr : &ar);
    }, py::arg("t_us"), py::arg("dt"), py::arg("a_m"), py::arg("w_m"), py::arg("a_rest") = py::none());

    // ------------------------------------------------------- rewind & replay --
    cls.def("_buf_len", [](const Core& c) { return c.buf.size(); });
    cls.def("_buf_entry", [](const Core& c, size_t i) {
        if (i >= c.buf.size()) throw py::index_error("rewind buffer index");
        return snap_dict(c.buf[i]);
    });
    cls.def("_buf_clear", [](Core& c) { c.buf.clear(); });
    cls.def("_rewind_begin_c", [](Core& c, int64_t cap) -> py::object {
        if (c.buf.size() < 2) return py::none();
        Tail t;
        double ms = 0.0;
        if (!c.rewind_begin(cap, t.v, ms)) return py::none();
        return py::make_tuple(py::cast(std::move(t)), ms);
    });
    cls.def("_rewind_end_c", [](Core& c, Tail& t) {
        c.recs.clear();
        c.rewind_end(t.v);
        return take_records(c);
    });
    cls.def("_mark_pad", [](Core& c, py::handle rec) { c.mark_pad(pad_from(rec)); });
    cls.def("_inflate_abz", [](Core& c) { c.inflate_abz(); });

    // -------------------------------------------------------------- updates --
    cls.def("_apply_rest_c", [](Core& c, py::handle a, py::handle w) {
        c.recs.clear();
        c.apply_rest(to3(a, "a_m"), to3(w, "w_m"));
        return take_records(c);
    });
    cls.def("_apply_zupt_c", [](Core& c, double s) {
        c.recs.clear();
        c.apply_zupt(s);
        return take_records(c);
    });
    cls.def("_correct_c", [](Core& c, py::handle H, py::handle r, py::handle V, const std::string& name, long dof,
                             bool gate, double ags, double bgs) {
        c.recs.clear();
        c.correct(to_mat(H), to_vec(r), to_mat(V), name, dof, gate, ags, bgs);
        return take_one(c);
    });
    cls.def("_inject", [](Core& c, py::handle dx) {
        Arr a = as_arr(dx);
        if (a.size() != 15) throw py::value_error("dx: expected 15 values");
        c.inject(Eigen::Map<const V15>(a.data()));
    });
    cls.def("landmark_H", [](const Core& c, py::handle pL) {
        MatX H;
        V3 h0;
        c.landmark_H(to3(pL, "p_L"), H, h0);
        return py::make_tuple(out_matx(H), out_vec(h0.data(), 3));
    });
    cls.def("_along_gate_V_c", [](const Core& c, py::handle H, py::handle r, py::handle V, py::handle pb, double chi2) {
        return out_matx(c.along_gate_V(to_mat(H), to_vec(r), to_mat(V), to3(pb, "pos_body"), chi2));
    });
    cls.def("_landmark_do_c", [](Core& c, py::handle pb, py::handle pL, py::handle V, double ags, bool honest,
                                 double chi2) {
        c.recs.clear();
        c.landmark_do(to3(pb, "pos_body"), to3(pL, "p_L"), to_mat(V), ags, honest, chi2);
        return take_one(c);
    });
    cls.def("_landmark_do_hu_c", [](Core& c, py::handle pb, py::handle pL, py::handle V, py::handle Hu, double ags,
                                    bool honest, double chi2) {      // gsc-fbgate map states (slots admitted by the caller)
        c.recs.clear();
        c.landmark_do_hu(to3(pb, "pos_body"), to3(pL, "p_L"), to_mat(V), to_mat(Hu), ags, honest, chi2);
        return take_one(c);
    });
    cls.def("_normal_do_c", [](Core& c, py::handle nb, py::handle nL, double sigma) {
        c.recs.clear();
        c.normal_do(to3(nb, "n_b"), to3(nL, "n_L"), sigma);
        return take_one(c);
    });
    cls.def("_joint_nis_c", [](const Core& c, py::list pbs, py::list pLs, py::list Vs) {
        std::vector<V3> a, b;
        std::vector<MatX> vs;
        for (auto o : pbs) a.push_back(to3(o, "pos_body"));
        for (auto o : pLs) b.push_back(to3(o, "p_L"));
        for (auto o : Vs) vs.push_back(to_mat(o));
        const auto r = c.joint_landmark_nis(a, b, vs);
        return py::make_tuple(r.first, r.second);
    });
    cls.def("_copy_from", [](Core& self, const Core& other) {   // copy.copy / copy.deepcopy
        self = other;
        // own buffers: a write through a numpy view must reach one filter, not both
        for (Cow* c : {&self.p, &self.v, &self.q, &self.ab, &self.wb, &self.P, &self.accel_scale, &self.gyro_scale,
                       &self.g_ned, &self.w_body, &self.a_body, &self.last_a_world})
            c->w();
    });
    // ColoredBias (gsc-corrfus): the augmented states' numerics live here; eskf15_native.py's _NativeCB keeps the slot
    // bookkeeping in Python on top of these (its track keys mapped to these integer ids)
    cls.def("_cb_enable_c", [](Core& c, double tau, long max_slots, double drop_tau, bool consider) {
        c.cb.on = true;
        c.cb.tau = tau;
        c.cb.max_slots = max_slots;
        c.cb.drop_tau = drop_tau;
        c.cb.consider = consider;
        c.cb.clear();
    });
    cls.def("_cb_clear_c", [](Core& c) { c.cb.clear(); });
    cls.def("_cb_state_c", [](const Core& c) -> py::object {
        if (!c.cb.on) return py::none();
        py::list keys, last;
        for (int i = 0; i < c.cb.m(); ++i) {
            keys.append(py::int_(c.cb.keys[i]));
            if (!c.cb.has_last[i]) {
                last.append(py::none());
            } else {
                const double x = c.cb.last[i];
                if (std::floor(x) == x && std::fabs(x) < 9007199254740992.0)
                    last.append(py::int_(static_cast<int64_t>(x)));
                else
                    last.append(py::float_(x));
            }
        }
        const ssize_t n3 = 3 * c.cb.m();
        py::array_t<double> X(std::vector<ssize_t>{15, n3});
        if (n3) std::memcpy(X.mutable_data(), c.cb.X.data(), 15 * n3 * sizeof(double));
        py::array_t<double> B(std::vector<ssize_t>{n3, n3});
        if (n3) std::memcpy(B.mutable_data(), c.cb.B.data(), n3 * n3 * sizeof(double));
        py::list konst;
        for (int i = 0; i < c.cb.m(); ++i) konst.append(py::bool_(c.cb.konst[i] != 0));
        return py::make_tuple(c.cb.tau, c.cb.max_slots, c.cb.drop_tau, c.cb.consider, keys, last,
                              out_vec(c.cb.u.data(), n3), X, B, konst);
    });
    cls.def("_cb_set_c", [](Core& c, py::list keys, py::list last, py::handle u, py::handle X, py::handle B, py::list konst) {
        if (!c.cb.on) throw py::value_error("_cb_set_c: colored-bias states not enabled");
        const int m = static_cast<int>(keys.size());
        if (static_cast<int>(last.size()) != m) throw py::value_error("_cb_set_c: keys / last");
        if (static_cast<int>(konst.size()) != m) throw py::value_error("_cb_set_c: keys / konst");
        c.cb.clear();
        if (m == 0) return;
        for (int i = 0; i < m; ++i) {
            c.cb.keys.push_back(keys[i].cast<int64_t>());
            c.cb.konst.push_back(konst[i].cast<bool>() ? 1 : 0);
            if (last[i].is_none()) {
                c.cb.has_last.push_back(0);
                c.cb.last.push_back(0.0);
            } else {
                c.cb.has_last.push_back(1);
                c.cb.last.push_back(last[i].cast<double>());
            }
        }
        VecX uu = to_vec(u);
        MatX XX = to_mat(X), BB = to_mat(B);
        if (uu.size() != 3 * m || XX.rows() != 15 || XX.cols() != 3 * m || BB.rows() != 3 * m || BB.cols() != 3 * m)
            throw py::value_error("_cb_set_c: shapes (u 3m, X 15 x 3m, B 3m x 3m)");
        c.cb.u = uu;
        c.cb.X = XX;
        c.cb.B = BB;
    });
    cls.def("_cb_zero_rows_c", [](Core& c, std::vector<int> rows) {
        for (int r : rows) c.cb_zero_row(r);
    });
    cls.def("_correct_hu_c", [](Core& c, py::handle H, py::handle r, py::handle V, py::handle Hu, const std::string& name,
                                long dof, bool gate, double ags, double bgs) {
        c.recs.clear();
        if (Hu.is_none()) {
            c.correct(to_mat(H), to_vec(r), to_mat(V), name, dof, gate, ags, bgs);
        } else {
            const MatX hu = to_mat(Hu);
            c.correct(to_mat(H), to_vec(r), to_mat(V), name, dof, gate, ags, bgs, &hu);
        }
        return take_one(c);
    });
    cls.def("_inject_collision_burst_c",
            [](Core& c, double sv, double sth, double swb) { c.inject_collision_burst(sv, sth, swb); });

    // ------------------------------------------ stage 2a: the orchestration in C++ --
    // eskf15_orch.cpp; eskf15_native.make_full_class binds these (ESKF15_NATIVE_FULL).
    // Every one returns its record as an eskf15.UpdateResult tuple, rewound_ms included,
    // and clears the C++ record list (the flown class's update log is not kept: nothing
    // in flight reads it).
    m.def("py_hypot", &py_hypot, "CPython 3.10's math.hypot(x, y), in C++ (for the tests)");
    m.def("quat_to_euler", [](py::handle q) {
        const V3 e = quat_to_euler(to4(q, "q"));
        return py::make_tuple(e(0), e(1), e(2));
    });
    m.def("euler_to_quat", [](double r, double p, double y) {
        const V4 q = euler_to_quat(r, p, y);
        return out_vec(q.data(), 4);
    });
    cls.def("_f_set_orch_config", [](Core& c, py::dict d) {
        OrchConfig& o = c.ocfg;
        o.capts_batch = py::bool_(d["CAPTS_BATCH"]);
        o.g_from_seed = py::bool_(d["G_FROM_SEED"]);
        o.g_seed_tol = d["G_SEED_TOL"].cast<double>();
        o.level_fc_min_dt = d["LEVEL_FC_MIN_DT"].cast<double>();
        o.level_fc_sigma_deg = d["LEVEL_FC_SIGMA_DEG"].cast<double>();
        if (d.contains("LEVEL_FC_IN_FLIGHT")) o.level_fc_in_flight = py::bool_(d["LEVEL_FC_IN_FLIGHT"]);
        o.lm_att_couple = d["LM_ATT_COUPLE"].cast<double>();
        o.r5_honest = py::bool_(d["R5_HONEST_ALONG_GATE"]);
        o.r5_chi2 = d["R5_ALONG_GATE_CHI2"].cast<double>();
        o.g_ned0 = to3(d["G_NED"], "G_NED");
    });
    cls.def_property("_f_t_reset_us", [](const Core& c) { return tus_to(c.t_reset_us); },
                     [](Core& c, py::handle o) { c.t_reset_us = tus_from(o); });
    cls.def_property("_f_last_lvl_us", [](const Core& c) { return tus_to(c.last_lvl_us); },
                     [](Core& c, py::handle o) { c.last_lvl_us = tus_from(o); });
    cls.def_property("_f_n_stale", [](const Core& c) { return c.n_stale; }, [](Core& c, long n) { c.n_stale = n; });
    cls.def_property("_f_g_seed",
                     [](const Core& c) { return c.has_g_seed ? py::object(py::float_(c.g_seed)) : py::object(py::none()); },
                     [](Core& c, py::handle o) {
                         c.has_g_seed = !o.is_none();
                         if (c.has_g_seed) c.g_seed = py::float_(py::reinterpret_borrow<py::object>(o)).cast<double>();
                     });
    cls.def_property("_f_spawn_yaw", [](const Core& c) { return c.spawn_yaw; }, [](Core& c, double y) { c.spawn_yaw = y; });
    cls.def("_f_scope_open", [](const Core& c) { return c.scope.open; });
    cls.def("_f_scope_close", [](Core& c) { c.scope = Core::Scope(); });   // reset(): _rw_scope = None
    cls.def("_f_is_stale", [](const Core& c, py::handle cap) { return c.is_stale(tus_from(cap)); });
    cls.def("_f_scope_begin", [](Core& c, py::handle cap) { return c.scope_begin(tus_from(cap)); });
    cls.def("_f_scope_end", [](Core& c) {
        c.recs.clear();
        c.scope_end();
        c.recs.clear();
    });
    cls.def("_f_apply_begin", [](Core& c, py::handle cap) { return c.apply_begin(tus_from(cap)); });
    cls.def("_f_apply_scope_ms", [](Core& c, py::handle cap) { return c.apply_scope_ms(tus_from(cap)); });
    cls.def("_f_apply_end", [](Core& c) {
        c.recs.clear();
        const double ms = c.apply_end();
        c.recs.clear();
        return ms;
    });
    cls.def("_f_mark_reset", [](Core& c) { c.mark_reset(); });
    cls.def("_f_reanchor", [](Core& c, py::handle p, py::handle v, py::handle q, py::handle sp, py::handle sv,
                              py::handle sy) {
        V3 pp, vv;
        V4 qq;
        double a = 0, b = 0, d = 0;
        if (!p.is_none()) pp = to3(p, "p");
        if (!v.is_none()) vv = to3(v, "v");
        if (!q.is_none()) qq = to4(q, "q");
        c.reanchor(p.is_none() ? nullptr : &pp, v.is_none() ? nullptr : &vv, q.is_none() ? nullptr : &qq,
                   full_opt(sp, a), full_opt(sv, b), full_opt(sy, d));
    });
    cls.def("_f_euler", [](const Core& c) {
        const V3 e = quat_to_euler(c.getq());
        return py::make_tuple(e(0), e(1), e(2));
    });
    cls.def("_f_yaw_H", [](const Core& c) -> py::object {
        V3 j;
        if (!c.yaw_H(j)) return py::none();
        return out_vec(j.data(), 3);
    });
    cls.def("_f_update_yaw", [](Core& c, double psi, double sigma, py::handle cap) {
        c.recs.clear();
        const Rec r = c.update_yaw(psi, sigma, tus_from(cap));
        c.recs.clear();
        return full_rec(r);
    });
    cls.def("_f_update_level_fc", [](Core& c, double roll, double pitch, py::handle sigma, py::handle cap) -> py::object {
        double s = 0;
        Rec r;
        c.recs.clear();
        const bool ran = c.update_level_fc(roll, pitch, full_opt(sigma, s), tus_from(cap), r);
        c.recs.clear();
        if (!ran) return py::none();
        return full_rec(r);
    });
    cls.def("_f_update_at_rest", [](Core& c, py::handle a, py::handle w, py::handle thr) {
        double t = 0;
        c.recs.clear();
        const bool r = c.update_at_rest(to3(a, "a_m"), to3(w, "w_m"), full_opt(thr, t));
        c.recs.clear();
        return r;
    });
    cls.def("_f_update_zupt", [](Core& c, py::handle sigma) {
        double s = 0;
        c.recs.clear();
        const bool r = c.update_zupt(full_opt(sigma, s));
        c.recs.clear();
        return r;
    });
    cls.def("_f_set_armed", [](Core& c, bool a) { c.set_armed(a); });
    cls.def("_f_seed_from_rest", [](Core& c, py::handle a, py::handle w, py::handle yaw) {
        MatX W;
        bool have_w = false;
        if (!w.is_none()) {
            Arr arr = as_arr(w);
            if (arr.size() > 0) {
                if (arr.ndim() != 2 || arr.shape(1) != 3) throw py::value_error("w_samples: expected N x 3");
                W.resize(arr.shape(0), 3);
                std::memcpy(W.data(), arr.data(), W.size() * sizeof(double));
                have_w = true;
            }
        }
        double y = 0.0;
        if (!yaw.is_none()) y = py::float_(py::reinterpret_borrow<py::object>(yaw)).cast<double>();
        c.seed_from_rest(to3(a, "a_m"), have_w ? &W : nullptr, yaw.is_none() ? nullptr : &y);
    });
    cls.def("_f_at_rest_residual", [](const Core& c, py::handle a) { return c.at_rest_residual(to3(a, "a_m")); });
    cls.def("_f_update_landmark_body", [](Core& c, py::handle pb, py::handle pL, py::handle V, py::handle cap,
                                          py::handle ags) {
        double g = 0;
        const MatX Vm = to_mat(V);
        if (Vm.rows() != 3 || Vm.cols() != 3) throw py::value_error("V: expected 3x3");
        c.recs.clear();
        const Rec r = c.update_landmark_body(to3(pb, "pos_body"), to3(pL, "p_L"), Vm, tus_from(cap), full_opt(ags, g));
        c.recs.clear();
        return full_rec(r);
    });
    // gsc-fbgate map states: update_landmark_body(bias=...) with the slot bookkeeping in the core (the full class)
    cls.def("_f_update_landmark_body_bias", [](Core& c, py::handle pb, py::handle pL, py::handle V, py::handle cap,
                                               py::handle ags, std::vector<int64_t> keys, std::vector<bool> konst,
                                               py::list Hbs) {
        double g = 0;
        const MatX Vm = to_mat(V);
        if (Vm.rows() != 3 || Vm.cols() != 3) throw py::value_error("V: expected 3x3");
        std::vector<uint8_t> k8;
        for (bool b : konst) k8.push_back(b ? 1 : 0);
        std::vector<MatX> hb;
        for (py::handle h : Hbs) {
            MatX x = to_mat(h);
            if (x.rows() != 3 || x.cols() != 3) throw py::value_error("Hb: expected 3x3");
            hb.push_back(x);
        }
        c.recs.clear();
        const Rec r = c.update_landmark_body_bias(to3(pb, "pos_body"), to3(pL, "p_L"), Vm, tus_from(cap), full_opt(ags, g),
                                                  keys, k8, hb);
        c.recs.clear();
        return full_rec(r);
    });
    // update_landmark_body_partial / landmark_partial in C++ (the C++ map fusion's; held to the reference by
    // test_map_fusion_native.py). bias: None, (key, Hb) or [(key, Hb, const), ...] with integer keys
    auto pbias = [](py::handle b, PBiasMode& mode) {
        std::vector<PBias> out;
        mode = PB_NONE;
        if (b.is_none()) return out;
        if (py::isinstance<py::list>(b)) {
            mode = PB_LIST;
            for (py::handle it : b) {
                py::tuple t = py::reinterpret_borrow<py::tuple>(it);
                PBias x;
                x.key = t[0].cast<int64_t>();
                x.Hb = to_mat(t[1]);
                x.konst = py::bool_(t[2]);
                out.push_back(x);
            }
            return out;
        }
        py::tuple t = py::reinterpret_borrow<py::tuple>(b);
        PBias x;
        x.key = t[0].cast<int64_t>();
        x.Hb = to_mat(t[1]);
        mode = PB_TUPLE;
        out.push_back(x);
        return out;
    };
    auto alias_of = [](py::handle a, std::vector<V3>& out) -> const std::vector<V3>* {
        if (a.is_none()) return nullptr;
        const MatX A = to_mat(a);
        for (Eigen::Index i = 0; i < A.rows(); ++i) out.push_back(V3(A(i, 0), A(i, 1), A(i, 2)));
        return &out;
    };
    cls.def("_landmark_partial_c", [pbias, alias_of](const Core& c, py::handle pb, py::handle U, py::handle R, py::handle pL,
                                                     py::handle alias, py::handle bias) {
        PBiasMode mode;
        const std::vector<PBias> bs = pbias(bias, mode);
        std::vector<V3> al;
        const std::vector<V3>* ap = alias_of(alias, al);
        const LmPartial lp = c.landmark_partial(to3(pb, "pos_body"), to_mat(U), to_mat(R), ap ? V3::Zero() : to3(pL, "p_L"), ap,
                                                mode, bs);
        return py::make_tuple(out_matx(lp.Hk), out_vec(lp.r.data(), lp.r.size()), out_matx(lp.S), out_matx(lp.V),
                              lp.has_hu ? py::object(out_matx(lp.Hu)) : py::object(py::none()));
    });
    cls.def("_f_update_landmark_body_partial", [pbias, alias_of](Core& c, py::handle pb, py::handle U, py::handle R,
                                                                 py::handle pL, py::handle alias, py::handle cap, py::handle ags,
                                                                 py::handle consider_axis, py::handle bias) {
        PBiasMode mode;
        const std::vector<PBias> bs = pbias(bias, mode);
        std::vector<V3> al;
        const std::vector<V3>* ap = alias_of(alias, al);
        double g = 0;
        V3 ax = V3::Zero();
        if (!consider_axis.is_none()) ax = to3(consider_axis, "consider_axis");
        c.recs.clear();
        const Rec r = c.update_landmark_body_partial(to3(pb, "pos_body"), to_mat(U), to_mat(R), ap ? V3::Zero() : to3(pL, "p_L"),
                                                     ap, tus_from(cap), full_opt(ags, g),
                                                     consider_axis.is_none() ? nullptr : &ax, mode, bs);
        c.recs.clear();
        return full_rec(r);
    });
    cls.def("_f_update_normal_body", [](Core& c, py::handle nb, py::handle nL, double sigma, py::handle cap) {
        c.recs.clear();
        const Rec r = c.update_normal_body(to3(nb, "n_b"), to3(nL, "n_L"), sigma, tus_from(cap));
        c.recs.clear();
        return full_rec(r);
    });

    bind_map_fusion(m);
    bind_estimator(m);
}

