// map_fusion_bind.cpp -- _eskf15_native.MapFusion: map_fusion.hpp's class for Python, in the
// filter's own module so offer() works on the filter's C++ core directly. The Python face is
// flight_client/map_fusion_native.py; the records come back as map_fusion.py's dicts, key for key.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <pybind11/functional.h>

#include "fusion_host.hpp"
#include "map_fusion.hpp"

namespace py = pybind11;
using namespace eskf;
using namespace eskf::mf;

namespace {

using Arr = py::array_t<double, py::array::c_style | py::array::forcecast>;

V3 v3(py::handle o, const char* what) {
    Arr a = Arr::ensure(o);
    if (!a) throw py::error_already_set();
    if (a.size() != 3) throw py::value_error(std::string(what) + ": expected 3 values");
    return V3(a.data()[0], a.data()[1], a.data()[2]);
}

py::array arr3(const V3& v) {
    py::array_t<double> a(3);
    std::memcpy(a.mutable_data(), v.data(), 3 * sizeof(double));
    return std::move(a);
}

double fget(py::handle o, const char* k) { return py::float_(o.attr(k)).cast<double>(); }

// Noise's measured-covariance keys, optional: a dict without them is the fixed model
void read_pose_cov(NoiseCfg& n, const py::dict& d) {
    if (!d.contains("pose_cov")) return;
    n.pose_cov = d["pose_cov"].cast<bool>();
    n.cov_scale = d["cov_scale"].cast<double>();
    n.cov_floor_m = d["cov_floor_m"].cast<double>();
    n.cov_map_sigma = d["cov_map_sigma"].cast<double>();
    n.cov_normal_floor_deg = d["cov_normal_floor_deg"].cast<double>();
}

// a 3 x 3 array-like as an M3, and back, element by element (no layout assumption)
M3 m3_from_py(py::handle o) {
    const auto a = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(o);
    if (!a || a.ndim() != 2 || a.shape(0) != 3 || a.shape(1) != 3) throw std::invalid_argument("a 3 x 3 matrix");
    M3 m;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) m(i, j) = a.at(i, j);
    return m;
}

py::array_t<double> m3_to_py(const M3& m) {
    py::array_t<double> a({3, 3});
    auto w = a.mutable_unchecked<2>();
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) w(i, j) = m(i, j);
    return a;
}

// Noise.map_hv, optional: absent or None is the isotropic map term
void read_map_hv(NoiseCfg& n, const py::dict& d) {
    if (!d.contains("map_hv") || d["map_hv"].is_none()) return;
    const py::tuple hv = py::tuple(d["map_hv"]);
    n.has_map_hv = true;
    n.map_h = hv[0].cast<double>();
    n.map_v = hv[1].cast<double>();
}

// Noise.bearing_t_floor (det-closemodes3): absent or None keeps the bearing row on t_floor
void read_bearing_floor(NoiseCfg& n, const py::dict& d) {
    if (d.contains("bearing_t_floor") && !d["bearing_t_floor"].is_none()) n.bearing_t_floor = d["bearing_t_floor"].cast<double>();
}

// an array-like as a rows x cols MatX (row-major source)
MatX matx_from(py::handle o, long rows, long cols, const char* what) {
    Arr a = Arr::ensure(o);
    if (!a || a.size() != rows * cols) throw py::value_error(std::string(what) + ": wrong shape");
    MatX m(rows, cols);
    for (long i = 0; i < rows; ++i)
        for (long j = 0; j < cols; ++j) m(i, j) = a.data()[i * cols + j];
    return m;
}

// Noise's floors and row covariance (optional keys; absent or None: off)
void read_floors(NoiseCfg& n, const py::dict& d) {
    if (d.contains("floors_by_method") && !d["floors_by_method"].is_none())
        for (auto kv : d["floors_by_method"].cast<py::dict>()) {
            py::sequence v = py::reinterpret_borrow<py::sequence>(kv.second);
            n.floors_by_method[py::str(kv.first).cast<std::string>()] = {py::float_(v[0]).cast<double>(),
                                                                         py::float_(v[1]).cast<double>()};
        }
    if (d.contains("floors_by_prefix") && !d["floors_by_prefix"].is_none())
        for (auto it : d["floors_by_prefix"]) {            // (prefix, (r, t)) pairs in the Noise's own (longest-first) order
            py::sequence kv = py::reinterpret_borrow<py::sequence>(it);
            py::sequence v = kv[1].cast<py::sequence>();
            n.floors_by_prefix.push_back({py::str(kv[0]).cast<std::string>(),
                                          {py::float_(v[0]).cast<double>(), py::float_(v[1]).cast<double>()}});
        }
    if (d.contains("row_cov")) n.row_cov = d["row_cov"].cast<bool>();
}

// a map_fusion.Sighting (or anything with its attributes) as the C++ struct
Sighting from_py(py::handle o) {
    Sighting s;
    s.t_cap = fget(o, "t_cap");
    s.frame = py::int_(o.attr("frame")).cast<long>();
    s.det = py::int_(o.attr("det")).cast<long>();
    s.pos_body = v3(o.attr("pos_body"), "pos_body");
    py::object nb = o.attr("normal_body");
    s.has_normal = !nb.is_none();
    if (s.has_normal) s.normal_body = v3(nb, "normal_body");
    s.range_trusted = py::bool_(o.attr("range_trusted"));
    py::object rs = o.attr("range_sigma_m");
    s.has_range_sigma = !rs.is_none();
    if (s.has_range_sigma) s.range_sigma_m = py::float_(rs).cast<double>();
    s.reproj_px = fget(o, "reproj_px");
    s.area_px = fget(o, "area_px");
    s.method = py::str(o.attr("method")).cast<std::string>();
    s.opening_center = py::bool_(o.attr("opening_center"));
    // the measured covariance, when the Python sighting has one (older callers' objects do not)
    if (py::hasattr(o, "pos_cov_body")) {
        py::object pc = o.attr("pos_cov_body");
        s.has_cov = !pc.is_none();
        if (s.has_cov) {
            Arr a = Arr::ensure(pc);
            if (!a || a.size() != 9) throw py::value_error("pos_cov_body: expected 3 x 3");
            for (int i = 0; i < 9; ++i) s.cov[i] = a.data()[i];
        }
        py::object ns = o.attr("normal_sigma");
        s.has_normal_sigma = !ns.is_none();
        if (s.has_normal_sigma) s.normal_sigma = py::float_(ns).cast<double>();
    }
    // the point it measures (map_fusion.Sighting.point; an object without one: from its method, map_fusion.point_of)
    // a rank-k partial (map_fusion.Partial: U 3 x k, R k x k, alias, member)
    py::object part = py::getattr(o, "partial", py::none());
    if (!part.is_none()) {
        Arr U = Arr::ensure(part.attr("U"));
        if (!U || U.ndim() != 2 || U.shape(0) != 3 || U.shape(1) < 1 || U.shape(1) > 3)
            throw py::value_error("partial.U: expected 3 x k, k 1..3");
        const long k = static_cast<long>(U.shape(1));
        s.has_partial = true;
        s.part_U = matx_from(U, 3, k, "partial.U");
        s.part_R = matx_from(part.attr("R"), k, k, "partial.R");
        s.part_alias = py::bool_(part.attr("alias"));
        py::object mem = part.attr("member");
        s.part_member = (mem.is_none() || s.part_alias) ? std::string() : py::str(mem).cast<std::string>();
    }
    py::object pt = py::getattr(o, "point", py::none());
    s.mid = pt.is_none() ? solves_mid_plane(s.method, s.has_partial) : (py::str(pt).cast<std::string>() == "mid");
    return s;
}

std::vector<Sighting> from_list(py::handle lst) {
    std::vector<Sighting> v;
    for (auto o : lst) v.push_back(from_py(o));
    return v;
}

py::dict rec_dict(const Record& r) {
    py::dict d;
    d["t_cap"] = r.t_cap;
    d["frame"] = r.frame;
    d["det"] = r.det;
    d["method"] = r.method;
    d["range_m"] = r.range_m;
    d["reproj_px"] = r.reproj_px;
    d["bearing"] = r.bearing;
    d["gate"] = r.gate;
    d["gate_id"] = r.gate_id;
    d["nis"] = r.nis;
    d["nis2"] = r.nis2;
    d["nis_normal"] = r.nis_normal;
    d["nis_joint"] = r.nis_joint;
    d["nis_f"] = r.nis_f;
    d["status"] = r.status;
    d["accepted"] = r.accepted;
    d["inflate"] = r.inflate;
    d["deweight"] = r.deweight;
    d["dp"] = r.dp;
    d["dth_deg"] = r.dth_deg;
    d["r_n"] = r.r_n;
    d["r_e"] = r.r_e;
    d["r_d"] = r.r_d;
    d["normal_ok"] = r.normal_ok < 0 ? py::object(py::none()) : py::object(py::bool_(r.normal_ok == 1));
    d["sig_h"] = r.sig_h;
    d["lost"] = r.lost;
    d["n_hyp"] = r.n_hyp;
    d["reloc"] = r.reloc;
    d["v_nn"] = r.v_nn;
    d["v_ne"] = r.v_ne;
    d["v_nd"] = r.v_nd;
    d["v_ee"] = r.v_ee;
    d["v_ed"] = r.v_ed;
    d["v_dd"] = r.v_dd;
    if (r.has_mo) {                    // map_states only (map_fusion.py _map_rec)
        d["mo_n"] = r.mo_n;
        d["mo_e"] = r.mo_e;
        d["mo_d"] = r.mo_d;
    }
    return d;
}

py::object snap_dict(const std::optional<mf::Snap>& s) {
    if (!s) return py::none();
    py::dict d;
    d["p"] = arr3(s->p);
    d["gates"] = s->gates;
    d["yaw"] = s->yaw;
    d["n"] = s->n;
    return d;
}

// the Python sightings get the normals offer() normalised, as map_fusion.py assigns them
void write_back(py::handle lst, const std::vector<Sighting>& ss) {
    size_t i = 0;
    for (auto o : lst) {
        if (ss[i].normal_written) o.attr("normal_body") = arr3(ss[i].normal_body);
        if (ss[i].pos_written) {                     // to_mid_plane moved it, as map_fusion.py does in place
            o.attr("pos_body") = arr3(ss[i].pos_body);
            if (py::hasattr(o, "point")) o.attr("point") = py::str("mid");
        }
        ++i;
    }
}

Core& core_of(py::handle eskf) {
    if (!py::bool_(py::getattr(eskf, "FULL", py::bool_(false))))
        throw py::type_error("NativeMapFusion needs the filter's orchestration in C++ too "
                             "(eskf15_native.make_full_class, ESKF15_NATIVE_FULL)");
    return eskf.cast<Core&>();
}

}  // namespace

void bind_map_fusion(py::module_& m) {
    py::register_exception<ValueError>(m, "MapFusionValueError", PyExc_ValueError);

    m.def("mf_wrap", &wrap);
    m.attr("MF_GATE_DEPTH_HALF_M") = GATE_DEPTH_HALF_M;
    m.def("mf_solves_mid_plane", &solves_mid_plane, py::arg("method"), py::arg("partial") = false);
    // to_mid_plane on one sighting: (pos_body, point) as the C++ moves it (the Python object is not touched)
    m.def("mf_to_mid_plane", [](py::handle s, py::handle cam_offset) {
        Sighting x = from_py(s);
        to_mid_plane(x, v3(cam_offset, "cam_offset"));
        return py::make_tuple(arr3(x.pos_body), std::string(x.mid ? "mid" : "face"));
    });
    // retilt_sighting on one sighting: (pos_body, normal, cov, U, R), None where it has none (the Python object is not touched)
    m.def("mf_retilt_sighting", [](py::handle s, double d, py::handle cam_offset) {
        Sighting x = from_py(s);
        retilt_sighting(x, d, v3(cam_offset, "cam_offset"));
        auto mat = [](long r, long c, auto f) {
            py::array_t<double> a({r, c});
            auto w = a.mutable_unchecked<2>();
            for (long i = 0; i < r; ++i)
                for (long j = 0; j < c; ++j) w(i, j) = f(i, j);
            return py::object(a);
        };
        const long k = x.part_k();
        return py::make_tuple(arr3(x.pos_body), x.has_normal ? py::object(arr3(x.normal_body)) : py::object(py::none()),
                              x.has_cov ? mat(3, 3, [&](long i, long j) { return x.cov[3 * i + j]; }) : py::object(py::none()),
                              k ? mat(3, k, [&](long i, long j) { return x.part_U(i, j); }) : py::object(py::none()),
                              k ? mat(k, k, [&](long i, long j) { return x.part_R(i, j); }) : py::object(py::none()));
    });
    m.def("mf_implied_pose", [](py::handle pb, py::handle nb, py::dict g, int side, double roll, double pitch,
                                py::object yaw_filter) {
        Gate gg;
        gg.p = v3(g["p"], "p");
        gg.axis = v3(g["axis"], "axis");
        V3 p;
        double yaw;
        double yf = 0.0;
        if (!yaw_filter.is_none()) yf = yaw_filter.cast<double>();
        implied_pose(v3(pb, "pos_body"), v3(nb, "normal_body"), gg, side, roll, pitch,
                     yaw_filter.is_none() ? nullptr : &yf, p, yaw);
        return py::make_tuple(arr3(p), yaw);
    });
    // map_cov_hv(R, h, v) and V with an optional body-frame map term: the pieces of Noise.map_hv, for the bitwise tests
    // the pieces of the partial update and the row covariance, for the bitwise tests
    m.def("mf_eigh", [](py::handle A, bool want_q) -> py::object {
        Arr a = Arr::ensure(A);
        if (!a || a.ndim() != 2 || a.shape(0) != a.shape(1)) throw py::value_error("mf_eigh: a square matrix");
        const long n = static_cast<long>(a.shape(0));
        const MatX M = matx_from(A, n, n, "A");
        VecX w;
        MatX Q;
        if (!np_eigh(M, w, want_q ? &Q : nullptr)) throw std::runtime_error("eigh did not converge");
        py::array_t<double> wo(n);
        for (long i = 0; i < n; ++i) wo.mutable_data()[i] = w(i);
        if (!want_q) return std::move(wo);
        py::array_t<double> qo({n, n});
        for (long i = 0; i < n; ++i)
            for (long j = 0; j < n; ++j) qo.mutable_data()[i * n + j] = Q(i, j);
        return py::make_tuple(wo, qo);
    });
    m.def("mf_row_cov_sigmas", [](py::handle C, py::handle u) -> py::object {
        const MatX c = matx_from(C, 3, 3, "C");
        double cc[9];
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) cc[3 * i + j] = c(i, j);
        double a, t;
        if (!row_cov_sigmas(cc, v3(u, "u"), a, t)) return py::none();
        return py::make_tuple(a, t);
    });
    m.def("mf_map_cov_hv", [](py::handle R, double h, double v) { return m3_to_py(map_cov_hv(m3_from_py(R), h, v)); });
    m.def("mf_map_sqrt_hv", [](py::handle R, double h, double v) { return m3_to_py(map_sqrt_hv(m3_from_py(R), h, v)); });
    m.def("mf_noise_V", [](py::dict cfg, py::handle s, double r, py::handle u, py::object map_cov_body) {
        NoiseCfg n;
        n.k_r = cfg["k_r"].cast<double>();
        n.r_floor = cfg["r_floor"].cast<double>();
        n.k_t = cfg["k_t"].cast<double>();
        n.t_floor = cfg["t_floor"].cast<double>();
        n.map_sigma = cfg["map_sigma"].cast<double>();
        n.bearing_sigma_r = cfg["bearing_sigma_r"].cast<double>();
        n.bearing_t_scale = cfg["bearing_t_scale"].cast<double>();
        n.normal_sigma_deg = cfg["normal_sigma_deg"].cast<double>();
        n.fit_sigma = cfg["fit_sigma"].cast<bool>();
        n.px_safety = cfg["px_safety"].cast<double>();
        read_pose_cov(n, cfg);
        read_map_hv(n, cfg);
        read_bearing_floor(n, cfg);
        read_floors(n, cfg);
        M3 mcb;
        if (!map_cov_body.is_none()) mcb = m3_from_py(map_cov_body);
        const M3 V = n.V(from_py(s), r, v3(u, "u"), map_cov_body.is_none() ? nullptr : &mcb);
        py::array_t<double> a({3, 3});
        std::memcpy(a.mutable_data(), V.data(), 9 * sizeof(double));
        return a;
    }, py::arg("cfg"), py::arg("s"), py::arg("r"), py::arg("u"), py::arg("map_cov_body") = py::none());

    py::class_<MapFusion>(m, "MapFusion")
        .def(py::init([](py::list gates, py::dict noise, py::dict reloc, py::dict st, py::handle cam_offset) {
                 std::vector<Gate> gs;
                 for (auto g : gates) {
                     Gate x;
                     x.gate_id = py::int_(g["gate_id"]).cast<int>();
                     x.label = py::str(g["label"]).cast<std::string>();
                     x.p = v3(g["p"], "p");
                     x.axis = v3(g["axis"], "axis");
                     gs.push_back(x);
                 }
                 NoiseCfg n;
                 n.k_r = noise["k_r"].cast<double>();
                 n.r_floor = noise["r_floor"].cast<double>();
                 n.k_t = noise["k_t"].cast<double>();
                 n.t_floor = noise["t_floor"].cast<double>();
                 n.map_sigma = noise["map_sigma"].cast<double>();
                 n.bearing_sigma_r = noise["bearing_sigma_r"].cast<double>();
                 n.bearing_t_scale = noise["bearing_t_scale"].cast<double>();
                 n.normal_sigma_deg = noise["normal_sigma_deg"].cast<double>();
                 n.fit_sigma = noise["fit_sigma"].cast<bool>();
                 n.px_safety = noise["px_safety"].cast<double>();
                 read_pose_cov(n, noise);
                 read_map_hv(n, noise);
                 read_bearing_floor(n, noise);
                 read_floors(n, noise);
                 RelocCfg rc;
                 rc.tol_m = reloc["tol_m"].cast<double>();
                 rc.heading = reloc["heading"].cast<double>();
                 rc.window_s = reloc["window_s"].cast<double>();
                 rc.drift_mps = reloc["drift_mps"].cast<double>();
                 rc.n_snap = reloc["n_snap"].cast<long>();
                 rc.prior_k = reloc["prior_k"].cast<double>();
                 rc.yaw_from_filter = reloc["yaw_from_filter"].cast<bool>();
                 Settings s;
                 s.att_couple = st["att_couple"].cast<double>();
                 s.tau_c = st["tau_c"].cast<double>();
                 if (st.contains("view_corr")) s.view_corr = st["view_corr"].cast<bool>();
                 if (st.contains("view_rho_peak")) s.view_rho_peak = st["view_rho_peak"].cast<double>();
                 if (st.contains("view_rho_deg")) s.view_rho_deg = st["view_rho_deg"].cast<double>();
                 if (st.contains("view_rho_lnr")) s.view_rho_lnr = st["view_rho_lnr"].cast<double>();
                 if (st.contains("view_rho_floor")) s.view_rho_floor = st["view_rho_floor"].cast<double>();
                 if (st.contains("view_rho_cross")) s.view_rho_cross = st["view_rho_cross"].cast<double>();
                 if (st.contains("view_rho_pp")) s.view_rho_pp = st["view_rho_pp"].cast<double>();
                 if (st.contains("view_rho_partial")) s.view_rho_partial = st["view_rho_partial"].cast<double>();
                 s.assoc_conf = st["assoc_conf"].cast<double>();
                 s.assoc_margin = st["assoc_margin"].cast<double>();
                 s.assoc_normal_deg = st["assoc_normal_deg"].cast<double>();
                 s.bearing_margin = st["bearing_margin"].cast<double>();
                 s.normal_tilt_max_deg = st["normal_tilt_max_deg"].cast<double>();
                 s.lost_sigma_m = st["lost_sigma_m"].cast<double>();
                 s.joint = st["joint"].cast<bool>();
                 s.bearing_only = st["bearing_only"].cast<bool>();
                 s.snap = st["snap"].cast<bool>();
                 s.sigma_p0 = st["sigma_p0"].cast<double>();
                 s.sigma_v0 = st["sigma_v0"].cast<double>();
                 s.max_cands = st["max_cands"].cast<long>();
                 s.max_joint = st["max_joint"].cast<long>();
                 s.normal_max_range_m = st["normal_max_range_m"].cast<double>();
                 s.sigma_y0 = st["sigma_y0"].cast<double>();
                 s.near_field_m = st["near_field_m"].cast<double>();
                 if (st.contains("bearing_range_ratio")) s.bearing_range_ratio = st["bearing_range_ratio"].cast<double>();
                 if (st.contains("point")) {
                     const std::string p = st["point"].cast<std::string>();
                     if (p != "as_is" && p != "mid") throw py::value_error("point '" + p + "': as_is or mid");
                     s.point_mid = p == "mid";
                 }
                 if (st.contains("map_states")) s.map_states = st["map_states"].cast<bool>();
                 if (st.contains("capture_epochs")) s.capture_epochs = st["capture_epochs"].cast<bool>();
                 if (st.contains("oosm_s")) s.oosm_s = st["oosm_s"].cast<double>();
                 if (s.oosm_s < 0.0) throw py::value_error("oosm_s: 0 (off) or a window in s");
                 if (s.oosm_s > 0.0 && !s.capture_epochs) throw py::value_error("oosm_s needs capture_epochs");
                 // the partial rows (map_fusion.py MapFusion partial=True and its switches); absent: off
                 if (st.contains("partial")) s.partial = st["partial"].cast<bool>();
                 if (st.contains("partial_floor_m")) s.partial_floor_m = st["partial_floor_m"].cast<double>();
                 if (st.contains("partial_map_sigma")) s.partial_map_sigma = st["partial_map_sigma"].cast<double>();
                 if (st.contains("stack_margin")) s.stack_margin = st["stack_margin"].cast<double>();
                 if (st.contains("alias_consider")) s.alias_consider = st["alias_consider"].cast<bool>();
                 if (st.contains("stack_kind_assoc")) s.stack_kind_assoc = st["stack_kind_assoc"].cast<bool>();
                 if (st.contains("partial_tau_s")) s.partial_tau_s = st["partial_tau_s"].cast<double>();
                 if (st.contains("partial_corr_tau_s")) s.partial_corr_tau_s = st["partial_corr_tau_s"].cast<double>();
                 if (st.contains("partial_corr_eta")) s.partial_corr_eta = st["partial_corr_eta"].cast<double>();
                 if (st.contains("partial_corr_consider")) s.partial_corr_consider = st["partial_corr_consider"].cast<bool>();
                 if (st.contains("map_sigma_hv") && !st["map_sigma_hv"].is_none()) {
                     py::sequence hv = st["map_sigma_hv"].cast<py::sequence>();
                     s.has_map_sigma_hv = true;
                     s.map_sigma_h = py::float_(hv[0]).cast<double>();
                     s.map_sigma_v = py::float_(hv[1]).cast<double>();
                 }
                 // the lost exit (map_fusion.py lost_exit_frames / lost_exit_margin); absent: off
                 if (st.contains("lost_exit_frames")) s.lost_exit_frames = st["lost_exit_frames"].cast<long>();
                 if (st.contains("lost_exit_margin")) s.lost_exit_margin = st["lost_exit_margin"].cast<double>();
                 if (s.lost_exit_frames < 0 || !(s.lost_exit_margin > 0.0))
                     throw py::value_error("lost_exit_frames >= 0 (0: off) and lost_exit_margin > 0");
                 if (st.contains("partial_corr_map")) {
                     const std::string cm = st["partial_corr_map"].cast<std::string>();
                     if (cm == "iso") s.partial_corr_map = 0;
                     else if (cm == "white") s.partial_corr_map = 1;
                     else if (cm == "bias") s.partial_corr_map = 2;
                     else throw py::value_error("partial_corr_map '" + cm + "': one of ('iso', 'white', 'bias')");
                 }
                 return MapFusion(std::move(gs), n, rc, s, v3(cam_offset, "cam_offset"));
             }),
             py::arg("gates"), py::arg("noise"), py::arg("reloc"), py::arg("settings"), py::arg("cam_offset"))
        .def("reset", &MapFusion::reset)
        .def("lost_s", &MapFusion::lost_s)
        .def("offer", [](MapFusion& mf, py::list sightings, py::handle eskf, py::object level_rp) {
            Core& e = core_of(eskf);
            std::vector<Sighting> ss = from_list(sightings);
            double rp[2];
            const double* lrp = nullptr;
            if (!level_rp.is_none()) {
                py::sequence sq = level_rp.cast<py::sequence>();
                rp[0] = py::float_(sq[0]).cast<double>();
                rp[1] = py::float_(sq[1]).cast<double>();
                lrp = rp;
            }
            e.recs.clear();
            FrameResult r = mf.offer(ss, e, lrp);
            e.recs.clear();
            write_back(sightings, ss);
            py::list recs;
            for (const Record& x : r.records) recs.append(rec_dict(x));
            py::list redo;                       // oosm: [(sighting dicts, record dicts)]
            for (const auto& g : r.redo) {
                py::list sl, rl;
                for (const Sighting& s : g.first) {
                    py::dict d;
                    d["t_cap"] = s.t_cap;
                    d["pos_body"] = arr3(s.pos_body);
                    d["normal_body"] = s.has_normal ? py::object(arr3(s.normal_body)) : py::object(py::none());
                    d["range_trusted"] = s.range_trusted;
                    d["reproj_px"] = s.reproj_px;
                    d["area_px"] = s.area_px;
                    d["method"] = s.method;
                    d["frame"] = s.frame;
                    d["det"] = s.det;
                    sl.append(d);
                }
                for (const Record& x : g.second) rl.append(rec_dict(x));
                redo.append(py::make_tuple(sl, rl));
            }
            return py::make_tuple(recs, r.lost, snap_dict(r.reloc),
                                  r.has_cap ? py::object(py::int_(r.cap_us)) : py::object(py::none()), redo);
        })
        .def("init_from_gate", [](MapFusion& mf, py::list sightings, py::handle eskf, py::object label, double roll,
                                  double pitch, double max_range_m, double max_reproj_px) -> py::object {
            Core& e = core_of(eskf);
            std::vector<Sighting> ss = from_list(sightings);
            mf.map_points(ss);                   // in place, as map_fusion.py's init_from_gate converts the frame's sightings
            write_back(sightings, ss);
            auto r = mf.init_from_gate(ss, e, py::str(label).cast<std::string>(), roll, pitch, max_range_m,
                                       max_reproj_px);
            if (!r) return py::none();
            py::dict d;
            d["t"] = r->t;
            d["frame"] = r->frame;
            d["gate"] = r->gate;
            d["p0"] = arr3(r->p0);
            d["yaw0_deg"] = r->yaw0_deg;
            d["range_m"] = r->range_m;
            return d;
        })
        .def("start_lost", [](MapFusion& mf, py::handle eskf) { mf.start_lost(core_of(eskf)); })
        .def("reset_pose", [](MapFusion& mf, py::handle eskf, py::handle p) { mf.reset_pose(core_of(eskf), v3(p, "p")); })
        .def_readonly("n_offered", &MapFusion::n_offered)
        .def_readonly("n_accepted", &MapFusion::n_accepted)
        .def_readonly("n_bearing", &MapFusion::n_bearing)
        .def_readonly("n_reloc", &MapFusion::n_reloc)
        .def_readonly("n_frames", &MapFusion::n_frames)
        .def_readonly("n_late", &MapFusion::n_late)
        .def_readonly("n_oosm", &MapFusion::n_oosm)
        .def_readonly("n_redo", &MapFusion::n_redo)
        .def_readonly("n_partial", &MapFusion::n_partial)
        .def_readonly("n_partial_accepted", &MapFusion::n_partial_accepted)
        .def_readonly("n_lost_exit", &MapFusion::n_lost_exit)
        .def_property_readonly("lost_exits", [](const MapFusion& mf) {
            py::list out;
            for (const LostExit& x : mf.lost_exits) {
                py::dict d;
                d["t"] = x.t;
                d["gate"] = x.gate;
                d["sig_h_before"] = x.sig_h_before;
                out.append(d);
            }
            return out;
        })
        .def_property_readonly("t_fused_us", [](const MapFusion& mf) {
            return mf.has_fused ? py::object(py::int_(mf.t_fused_us)) : py::object(py::none());
        })
        .def_property_readonly("point", [](const MapFusion& mf) { return std::string(mf.st.point_mid ? "mid" : "as_is"); })
        .def_property_readonly("t_last_accepted", [](const MapFusion& mf) {
            return mf.has_last_accepted ? py::object(py::float_(mf.t_last_accepted)) : py::object(py::none());
        })
        .def_property("reloc_heading", [](const MapFusion& mf) { return mf.reloc.cfg.heading; },
                      [](MapFusion& mf, double h) { mf.reloc.cfg.heading = h; })
        .def("reloc_reset", [](MapFusion& mf) { mf.reloc.reset(); })
        .def_property_readonly("reloc_hyps", [](const MapFusion& mf) {
            py::list out;
            for (const Hyp& h : mf.reloc.hyps) {
                py::dict d;
                d["gate"] = h.gate;
                d["side"] = h.side;
                d["yaw"] = h.yaw;
                d["p"] = arr3(h.p);
                d["p_f"] = arr3(h.p_f);
                d["t"] = h.t;
                d["n"] = h.n;
                py::set gs;
                for (const auto& g : h.gates) gs.add(py::str(g));
                d["gates"] = gs;
                d["strikes"] = h.strikes;
                out.append(d);
            }
            return out;
        })
        .def_property_readonly("n_hyps", [](const MapFusion& mf) { return mf.reloc.hyps.size(); })
        .def_property_readonly("relocs", [](const MapFusion& mf) {
            py::list out;
            for (const RelocEvent& r : mf.relocs) {
                py::dict d;
                d["t"] = r.t;
                d["gates"] = r.gates;
                d["p"] = arr3(r.p);
                d["jump"] = r.jump;
                d["sig_h_before"] = r.sig_h_before;
                out.append(d);
            }
            return out;
        })
        .def_property_readonly("hist", [](const MapFusion& mf) {
            py::dict d;
            for (const auto& kv : mf.hist) {
                py::list l;
                for (double t : kv.second) l.append(t);
                d[py::int_(kv.first)] = l;
            }
            return d;
        });

    // ---- FusionHost (fusion_host.hpp): the fusion's glue, as the estimator node will hold it ----
    struct PyHost {                    // the host, and the Python fusion and filter it works on (kept alive)
        py::object fusion, filter;
        std::unique_ptr<FusionHost> h;
    };
    auto value = [](const aigplog::Value& v) -> py::object {
        switch (v.index()) {
            case 2: return py::int_(std::get<int64_t>(v));
            case 3: return py::float_(std::get<double>(v));
            case 4: return py::str(std::get<std::string>(v));
            default: return py::none();
        }
    };
    py::class_<PyHost>(m, "FusionHost")
        .def(py::init([](const py::dict& d, py::object fusion, py::object filter) {
            HostCfg c;
            c.init_gate = d["init_gate"].cast<std::string>();
            c.camera_pitch_pad = d["camera_pitch_pad"].cast<bool>();
            c.no_start_pose_check = d["no_start_pose_check"].cast<bool>();
            c.reloc_snap = d["reloc_snap"].cast<bool>();
            c.pad_pitch_frames = d["pad_pitch_frames"].cast<long>();
            c.gate_latch_k = d["gate_latch_k"].cast<long>();
            c.pad_pitch_max_deg = d["pad_pitch_max_deg"].cast<double>();
            c.pad_pitch_iqr_deg = d["pad_pitch_iqr_deg"].cast<double>();
            if (d.contains("pad_pitch_mount_deg")) c.pad_pitch_mount_deg = d["pad_pitch_mount_deg"].cast<double>();
            if (d.contains("pad_tilt_planned_deg")) {
                c.has_planned_tilt = true;
                c.pad_tilt_planned_deg = d["pad_tilt_planned_deg"].cast<double>();
                c.pad_tilt_tol_deg = d["pad_tilt_tol_deg"].cast<double>();
                c.pad_tilt_step_deg = d["pad_tilt_step_deg"].cast<double>();
                c.pad_tilt_lo_deg = d["pad_tilt_lo_deg"].cast<double>();
                c.pad_tilt_hi_deg = d["pad_tilt_hi_deg"].cast<double>();
                c.pad_tilt_pattern = d["pad_tilt_pattern"].cast<std::string>();
            }
            c.pad_camera_height = d["pad_camera_height"].cast<double>();
            c.camera_tilt_rad = d["camera_tilt_rad"].cast<double>();
            c.start_max_back_m = d["start_max_back_m"].cast<double>();
            c.start_max_ne_m = d["start_max_ne_m"].cast<double>();
            c.start_max_d_m = d["start_max_d_m"].cast<double>();
            c.start_max_heading_deg = d["start_max_heading_deg"].cast<double>();
            c.gate_lost_s = d["gate_lost_s"].cast<double>();
            c.pad_max_range_m = d["pad_max_range_m"].cast<double>();
            PyHost ph;
            ph.h = std::make_unique<FusionHost>(c, &fusion.cast<MapFusion&>(), &core_of(filter));
            ph.fusion = std::move(fusion);
            ph.filter = std::move(filter);
            return ph;
        }))
        .def("set_clock", [](PyHost& ph, std::function<double()> f) { ph.h->clock = std::move(f); })
        .def("start", [](PyHost& ph, double now) { ph.h->start(now); })
        .def("start_lost", [](PyHost& ph) -> py::object {
            auto e = ph.h->start_lost();
            if (!e) return py::none();
            return py::make_tuple(e->first, e->second);
        })
        .def("pitch_from_file", [](PyHost& ph) { ph.h->pitch_from_file(); })
        // frames: [(t_cap, [sighting, ...], det_ms, (roll, pitch) or None)]
        .def("poll", [value](PyHost& ph, py::list frames, double now, const std::string& phase, long loop_n,
                             long det_frames, double det_ms_last) {
            std::vector<Frame> fs;
            for (py::handle fo : frames) {
                py::tuple t = py::reinterpret_borrow<py::tuple>(fo);
                Frame f;
                f.t_cap = py::float_(t[0]).cast<double>();
                f.ss = from_list(t[1]);
                f.det_ms = py::float_(t[2]).cast<double>();
                if (!t[3].is_none()) {
                    py::sequence sq = t[3].cast<py::sequence>();
                    f.level_rp = std::array<double, 2>{py::float_(sq[0]).cast<double>(), py::float_(sq[1]).cast<double>()};
                }
                fs.push_back(std::move(f));
            }
            PollOut o = ph.h->poll(fs, now, phase, loop_n, det_frames, det_ms_last);
            py::dict out;
            py::list recs, evs, fixes;
            for (const LogRecord& r : o.records) {
                py::tuple vals(r.values.size());
                for (size_t k = 0; k < r.values.size(); ++k) vals[k] = value(r.values[k]);
                recs.append(py::make_tuple(r.topic, vals));
            }
            for (const Event& e : o.events) evs.append(py::make_tuple(e.first, e.second));
            for (const Fix& f : o.fixes) fixes.append(py::make_tuple(f.gate, f.range_m));
            out["records"] = recs;
            out["events"] = evs;
            out["fixes"] = fixes;
            out["land"] = o.land ? py::object(py::str(*o.land)) : py::object(py::none());
            return out;
        })
        .def("state", [](PyHost& ph) {
            const FusionHost& h = *ph.h;
            py::dict d;
            d["pitch"] = h.pitch ? py::object(py::float_(*h.pitch)) : py::object(py::none());
            d["n_pitch_frames"] = h.pitch_ds.size();
            d["pitch_t0"] = h.pitch_t0;
            d["pitch_gate"] = h.pitch_gate;
            d["start_refused"] = h.start_refused;
            d["map_init_set"] = h.map_init_set;
            d["map_t0"] = h.map_t0;
            d["land_asked"] = h.land_asked;
            if (h.pad_pitch_rec) {
                const PadPitch& p = *h.pad_pitch_rec;
                py::dict pp;
                pp["delta_deg"] = p.delta_deg;
                pp["tilt_deg"] = p.tilt_deg;
                pp["file_deg"] = p.file_deg;
                pp["iqr_deg"] = p.iqr_deg;
                pp["n"] = p.n;
                pp["range_m"] = p.range_m;
                pp["gate"] = p.gate;
                pp["ok"] = p.ok;
                d["pad_pitch"] = pp;
            } else {
                d["pad_pitch"] = py::none();
            }
            return d;
        });
}
