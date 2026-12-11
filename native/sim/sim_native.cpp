// sim_native.cpp -- _sim_native: the simulator's quadcopter (quad_plant.hpp) and its perfect-corner
// camera (corner_sensor.hpp) for Python, so the flight stack can be flown against the SAME plant and
// camera the ROS graph's sim_node flies, on the replay harness's virtual clock (tools/sim_racing/
// robust_bench.py, 2026-10-14, branch robustness-to-mismodelled-dynamics). SIMULATOR ONLY: nothing on
// a board imports it, and `native/build.sh all` does not build it (`native/build.sh sim` does).
//
//   P = _sim_native.QuadPlant(airframe, fc, gates, frame)   # dicts keyed by the C++ field names
//   P.reset([n, e, d], yaw, motors_at_hover)
//   P.run(n_steps, dt, roll, pitch, yaw, throttle, armed)   # the sticks held over n steps
//   C = _sim_native.CornerSensor(cfg, gates, frame, seed)   # cfg: CornerSensorCfg fields; cam / truth_cam dicts
//   sightings, views = C.measure(p_ned, q_wxyz)
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <initializer_list>
#include <memory>
#include <string>
#include <random>

#include "sim/corner_sensor.hpp"
#include "sim/quad_plant.hpp"

namespace py = pybind11;
using aigp::sim::Vec3;

namespace {

template <class T>
void get(const py::dict& d, const char* k, T& x) {
    if (d.contains(k)) x = d[k].cast<T>();
}

Vec3 v3(py::handle o) {
    py::sequence s = py::reinterpret_borrow<py::sequence>(o);
    if (py::len(s) != 3) throw py::value_error("expected 3 numbers");
    return Vec3(s[0].cast<double>(), s[1].cast<double>(), s[2].cast<double>());
}

py::tuple tup(const Vec3& v) { return py::make_tuple(v.x(), v.y(), v.z()); }

// a key the plant does not read is an error, not a silent default: a field added to the bundle and not here
// would otherwise fly the C++ default (f0c989f's throttle curve, TPA, AIRMODE and dynamic idle were exactly that)
void only(const py::dict& d, std::initializer_list<const char*> known, const char* what) {
    for (auto kv : d) {
        const std::string k = kv.first.cast<std::string>();
        bool ok = false;
        for (const char* n : known) ok = ok || k == n;
        if (!ok) throw py::key_error(std::string(what) + ": unknown key '" + k + "'");
    }
}

aigp::sim::Airframe airframe_of(const py::dict& a) {
    only(a, {"mass_kg", "arm_m", "ixx", "iyy", "izz", "yaw_torque_m", "rot_damping", "twr", "radius_m", "hover_throttle", "thrust_exp", "v_ref", "v_exp", "motor_tau_s", "drag_kl", "drag_kq", "drag_dz", "cells", "cell_v_rest", "cell_v_empty", "r_int", "i_hover", "i_idle", "capacity_ah", "rpm_hover", "motor_gain", "com_x", "com_y", "r_slow", "tau_slow_s"}, "airframe");
    aigp::sim::Airframe af;
    get(a, "mass_kg", af.mass_kg); get(a, "arm_m", af.arm_m); get(a, "ixx", af.ixx); get(a, "iyy", af.iyy);
    get(a, "izz", af.izz); get(a, "yaw_torque_m", af.yaw_torque_m); get(a, "rot_damping", af.rot_damping);
    get(a, "twr", af.twr); get(a, "radius_m", af.radius_m); get(a, "hover_throttle", af.hover_throttle);
    get(a, "thrust_exp", af.thrust_exp); get(a, "v_ref", af.v_ref); get(a, "v_exp", af.v_exp);
    get(a, "motor_tau_s", af.motor_tau_s); get(a, "drag_kl", af.drag_kl); get(a, "drag_kq", af.drag_kq);
    get(a, "drag_dz", af.drag_dz); get(a, "cells", af.cells); get(a, "cell_v_rest", af.cell_v_rest);
    get(a, "cell_v_empty", af.cell_v_empty); get(a, "r_int", af.r_int); get(a, "i_hover", af.i_hover);
    get(a, "i_idle", af.i_idle); get(a, "capacity_ah", af.capacity_ah);
    get(a, "rpm_hover", af.rpm_hover);
    get(a, "motor_gain", af.motor_gain); get(a, "com_x", af.com_x); get(a, "com_y", af.com_y);
    get(a, "r_slow", af.r_slow); get(a, "tau_slow_s", af.tau_slow_s);
    return af;
}

aigp::sim::Betaflight betaflight_of(const py::dict& f) {
    only(f, {"level_limit_deg", "level_strength", "p", "i", "d", "pidsum_limit", "pidsum_limit_yaw", "iterm_limit", "min_check", "idle", "yaw_rc_rate", "yaw_srate", "yaw_expo", "att_bias_deg", "throttle_curve", "thr_mid", "thr_expo", "thrust_linear", "tpa_rate", "tpa_breakpoint", "tpa_pd", "airmode", "airmode_start_pct", "dyn_idle_min_rpm", "dyn_idle_p", "dyn_idle_i", "dyn_idle_d", "dyn_idle_max_increase"}, "fc");
    aigp::sim::Betaflight fc;
    get(f, "level_limit_deg", fc.level_limit_deg); get(f, "level_strength", fc.level_strength);
    get(f, "p", fc.p); get(f, "i", fc.i); get(f, "d", fc.d);
    get(f, "pidsum_limit", fc.pidsum_limit); get(f, "pidsum_limit_yaw", fc.pidsum_limit_yaw);
    get(f, "iterm_limit", fc.iterm_limit); get(f, "min_check", fc.min_check); get(f, "idle", fc.idle);
    get(f, "yaw_rc_rate", fc.yaw_rc_rate); get(f, "yaw_srate", fc.yaw_srate); get(f, "yaw_expo", fc.yaw_expo);
    get(f, "att_bias_deg", fc.att_bias_deg);
    // Betaflight 4.4.3's throttle path and mixer (f0c989f), as sim_node reads them: each off unless the bundle says
    get(f, "throttle_curve", fc.throttle_curve); get(f, "thr_mid", fc.thr_mid); get(f, "thr_expo", fc.thr_expo);
    get(f, "thrust_linear", fc.thrust_linear);
    get(f, "tpa_rate", fc.tpa_rate); get(f, "tpa_breakpoint", fc.tpa_breakpoint); get(f, "tpa_pd", fc.tpa_pd);
    get(f, "airmode", fc.airmode); get(f, "airmode_start_pct", fc.airmode_start_pct);
    get(f, "dyn_idle_min_rpm", fc.dyn_idle_min_rpm); get(f, "dyn_idle_p", fc.dyn_idle_p);
    get(f, "dyn_idle_i", fc.dyn_idle_i); get(f, "dyn_idle_d", fc.dyn_idle_d);
    get(f, "dyn_idle_max_increase", fc.dyn_idle_max_increase);
    return fc;
}

aigp::sim::Realism realism_of(const py::dict& r) {
    only(r, {"rotor_drag", "rotor_drag_exp", "rotor_height_m", "inflow", "prop_radius_m", "air_density", "blade_solidity",
             "lift_slope", "inflow_gain", "vortex_ring_depth", "inflow_min", "inflow_max", "ground_effect", "ground_gain",
             "spool", "spool_down_ratio", "rotor_inertia", "rotor_inertia_kgm2", "rc_smoothing", "rc_setpoint_hz",
             "rc_throttle_hz", "fc_filters", "gyro_lpf1_hz", "gyro_lpf2_hz", "dterm_lpf1_min_hz", "dterm_lpf1_max_hz",
             "dterm_lpf1_expo", "dterm_lpf2_hz", "iterm_relax", "iterm_relax_cutoff_hz", "iterm_relax_threshold_dps",
             "throttle_boost", "boost_gain", "boost_cutoff_hz"}, "realism");
    aigp::sim::Realism x;
    get(r, "rotor_drag", x.rotor_drag); get(r, "rotor_drag_exp", x.rotor_drag_exp); get(r, "rotor_height_m", x.rotor_height_m);
    get(r, "inflow", x.inflow); get(r, "prop_radius_m", x.prop_radius_m); get(r, "air_density", x.air_density);
    get(r, "blade_solidity", x.blade_solidity); get(r, "lift_slope", x.lift_slope); get(r, "inflow_gain", x.inflow_gain);
    get(r, "vortex_ring_depth", x.vortex_ring_depth); get(r, "inflow_min", x.inflow_min); get(r, "inflow_max", x.inflow_max);
    get(r, "ground_effect", x.ground_effect); get(r, "ground_gain", x.ground_gain);
    get(r, "spool", x.spool); get(r, "spool_down_ratio", x.spool_down_ratio);
    get(r, "rotor_inertia", x.rotor_inertia); get(r, "rotor_inertia_kgm2", x.rotor_inertia_kgm2);
    get(r, "rc_smoothing", x.rc_smoothing); get(r, "rc_setpoint_hz", x.rc_setpoint_hz); get(r, "rc_throttle_hz", x.rc_throttle_hz);
    get(r, "fc_filters", x.fc_filters); get(r, "gyro_lpf1_hz", x.gyro_lpf1_hz); get(r, "gyro_lpf2_hz", x.gyro_lpf2_hz);
    get(r, "dterm_lpf1_min_hz", x.dterm_lpf1_min_hz); get(r, "dterm_lpf1_max_hz", x.dterm_lpf1_max_hz);
    get(r, "dterm_lpf1_expo", x.dterm_lpf1_expo); get(r, "dterm_lpf2_hz", x.dterm_lpf2_hz);
    get(r, "iterm_relax", x.iterm_relax); get(r, "iterm_relax_cutoff_hz", x.iterm_relax_cutoff_hz);
    get(r, "iterm_relax_threshold_dps", x.iterm_relax_threshold_dps);
    get(r, "throttle_boost", x.throttle_boost); get(r, "boost_gain", x.boost_gain); get(r, "boost_cutoff_hz", x.boost_cutoff_hz);
    return x;
}

std::vector<aigp::sim::Gate> gates_of(const py::list& gs) {
    std::vector<aigp::sim::Gate> out;
    for (py::handle h : gs) {
        py::dict g = py::reinterpret_borrow<py::dict>(h);
        out.push_back({g["label"].cast<std::string>(), v3(g["p"]), v3(g["axis"])});
    }
    return out;
}

aigp::sim::GateFrame frame_of(const py::dict& f) {
    aigp::sim::GateFrame fr;
    get(f, "outer", fr.outer); get(f, "inner", fr.inner); get(f, "depth", fr.depth);
    return fr;
}

aigp::sim::CornerCamera camera_of(const py::dict& c) {
    only(c, {"fx", "fy", "cx", "cy", "width", "height", "dist", "tilt_deg", "offset_body"}, "camera");
    aigp::sim::CornerCamera cam;
    get(c, "fx", cam.fx); get(c, "fy", cam.fy); get(c, "cx", cam.cx); get(c, "cy", cam.cy);
    get(c, "width", cam.width); get(c, "height", cam.height); get(c, "dist", cam.dist); get(c, "tilt_deg", cam.tilt_deg);
    if (c.contains("offset_body")) cam.offset_body = v3(c["offset_body"]);
    return cam;
}

struct Sensor {
    std::unique_ptr<aigp::sim::CornerSensor> s;
    std::mt19937 rng;
};

aigp::sim::Sticks sticks(double r, double p, double y, double thr, bool armed) {
    aigp::sim::Sticks s;
    s.roll = r; s.pitch = p; s.yaw = y; s.throttle = thr; s.armed = armed;
    return s;
}

}  // namespace

PYBIND11_MODULE(_sim_native, m) {
    m.doc() = "the simulator's quadcopter and corner camera (native/sim), for the virtual-clock bench";
    using aigp::sim::QuadPlant;
    py::class_<QuadPlant>(m, "QuadPlant")
        .def(py::init([](py::dict af, py::dict fc, py::list gates, py::dict frame, py::dict realism) {
                 return new QuadPlant(airframe_of(af), betaflight_of(fc), gates_of(gates), frame_of(frame), realism_of(realism));
             }),
             py::arg("airframe"), py::arg("fc"), py::arg("gates") = py::list(), py::arg("frame") = py::dict(),
             py::arg("realism") = py::dict())
        .def("reset", [](QuadPlant& P, py::handle p, double yaw, bool hover) { P.reset(v3(p), yaw, hover); },
             py::arg("p"), py::arg("yaw"), py::arg("motors_at_hover") = false)
        .def("step", [](QuadPlant& P, double dt, double r, double p, double y, double thr, bool armed) {
            P.step(dt, sticks(r, p, y, thr, armed));
        })
        .def("run", [](QuadPlant& P, int n, double dt, double r, double p, double y, double thr, bool armed) {
            const aigp::sim::Sticks s = sticks(r, p, y, thr, armed);
            for (int k = 0; k < n; ++k) P.step(dt, s);
        }, "n steps of dt with the sticks held")
        .def("set_push", [](QuadPlant& P, py::handle a) { P.set_push(v3(a)); })
        .def("set_att_bias", &QuadPlant::set_att_bias)
        .def_property_readonly("p", [](const QuadPlant& P) { return tup(P.p()); })
        .def_property_readonly("v", [](const QuadPlant& P) { return tup(P.v()); })
        .def_property_readonly("w", [](const QuadPlant& P) { return tup(P.w()); })
        .def_property_readonly("q", [](const QuadPlant& P) {
            const Eigen::Quaterniond q = P.q();
            return py::make_tuple(q.w(), q.x(), q.y(), q.z());
        })
        .def_property_readonly("rpy", [](const QuadPlant& P) { return tup(P.rpy()); })
        .def_property_readonly("specific_force_body", [](const QuadPlant& P) { return tup(P.specific_force_body()); })
        .def_property_readonly("voltage", &QuadPlant::voltage)
        .def_property_readonly("current", &QuadPlant::current)
        .def_property_readonly("thrust", [](const QuadPlant& P) {
            const auto& t = P.thrust();
            return py::make_tuple(t[0], t[1], t[2], t[3]);
        })
        .def_property_readonly("inflow_factor", &QuadPlant::inflow_factor)
        .def_property_readonly("ground_factor", &QuadPlant::ground_factor)
        .def_property_readonly("rotor_speed_ratio", &QuadPlant::rotor_speed_ratio)
        .def_property_readonly("ceiling", &QuadPlant::motor_ceiling_n)
        .def_property_readonly("on_ground", &QuadPlant::on_ground)
        .def_property_readonly("struck", &QuadPlant::struck)
        .def_property_readonly("strike", [](const QuadPlant& P) { return P.strike(); });

    m.def("induced_velocity", &aigp::sim::induced_velocity, py::arg("v0"), py::arg("vc"), py::arg("vh"));

    py::class_<Sensor>(m, "CornerSensor")
        .def(py::init([](py::dict cfg, py::list gates, py::dict frame, unsigned seed) {
                 only(cfg, {"cam", "truth_cam", "noise_px", "margin_px", "occlusion", "max_range_m", "max_normal_tilt_z",
                            "far_publish_max_range_m", "upright_level"}, "corner sensor");
                 aigp::sim::CornerSensorCfg c;
                 c.cam = camera_of(cfg["cam"].cast<py::dict>());
                 if (cfg.contains("truth_cam") && !cfg["truth_cam"].is_none()) {
                     c.has_truth_cam = true;
                     c.truth_cam = camera_of(cfg["truth_cam"].cast<py::dict>());
                 }
                 get(cfg, "noise_px", c.noise_px); get(cfg, "margin_px", c.margin_px); get(cfg, "occlusion", c.occlusion);
                 get(cfg, "max_range_m", c.max_range_m); get(cfg, "max_normal_tilt_z", c.max_normal_tilt_z);
                 get(cfg, "upright_level", c.upright_level);
                 get(cfg, "far_publish_max_range_m", c.far_publish_max_range_m);
                 auto* s = new Sensor();
                 s->s = std::make_unique<aigp::sim::CornerSensor>(c, gates_of(gates), frame_of(frame));
                 s->rng.seed(seed);
                 return s;
             }),
             py::arg("cfg"), py::arg("gates"), py::arg("frame") = py::dict(), py::arg("seed") = 0u)
        .def("measure", [](Sensor& S, py::handle p, py::handle qwxyz) {
            py::sequence q = py::reinterpret_borrow<py::sequence>(qwxyz);
            const Eigen::Quaterniond qq(q[0].cast<double>(), q[1].cast<double>(), q[2].cast<double>(), q[3].cast<double>());
            const aigp::sim::CornerFrame f = S.s->measure(v3(p), qq, S.rng);
            py::list ss, vs;
            for (const auto& c : f.sightings) {
                py::dict d;
                d["gate"] = c.gate; d["pos_body"] = tup(c.pos_body); d["normal_body"] = tup(c.normal_body);
                d["has_normal"] = c.has_normal; d["range_trusted"] = c.range_trusted;
                d["opening_center"] = c.opening_center; d["range_sigma_m"] = c.range_sigma_m;
                d["reproj_px"] = c.reproj_px; d["area_px"] = c.area_px; d["method"] = c.method;
                ss.append(d);
            }
            for (const auto& v : f.views) {
                py::dict d;
                d["gate"] = v.gate; d["range_m"] = v.range_m; d["centre_in_image"] = v.centre_in_image;
                d["n_outer"] = v.n_outer; d["n_inner"] = v.n_inner; d["n_hidden"] = v.n_hidden;
                d["used"] = v.used; d["published"] = v.published;
                vs.append(d);
            }
            return py::make_tuple(ss, vs);
        });
}
