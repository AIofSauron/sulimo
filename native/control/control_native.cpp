// control_native.cpp -- _control_native: the stage-3 control laws (control_core.hpp) for
// Python. onboard/seqlib/native_ctl.py puts the flown classes' faces on them; the differential
// tests (flight_client/test_control_native.py) call these directly beside the flown Python.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "control_core.hpp"
#include "pynum.hpp"

namespace py = pybind11;
using namespace ctl;

void bind_guidance(py::module_& m);      // guidance_bind.cpp: the laws' glue (Guidance)

namespace {

V2 v2_of(py::handle o) {
    auto a = py::array_t<double, py::array::forcecast>::ensure(o);      // a_ne[0], a_ne[1] of any 1-d
    if (!a || a.ndim() != 1 || a.size() < 2) throw py::value_error("expected at least 2 numbers");
    auto r = a.unchecked<1>();
    return {r(0), r(1)};
}

V3 v3_of(py::handle o) {
    auto a = py::array_t<double, py::array::forcecast>::ensure(o);
    if (!a || a.ndim() != 1 || a.size() != 3) throw py::value_error("expected 3 numbers");
    auto r = a.unchecked<1>();
    return {r(0), r(1), r(2)};
}

py::array_t<double> arr(const double* p, size_t n) {
    py::array_t<double> a(static_cast<py::ssize_t>(n));
    auto w = a.mutable_unchecked<1>();
    for (size_t i = 0; i < n; ++i) w(static_cast<py::ssize_t>(i)) = p[i];
    return a;
}
py::array_t<double> arr3(const V3& v) { return arr(v.data(), 3); }

std::vector<V3> rows3(py::handle o) {
    auto a = py::array_t<double, py::array::forcecast>::ensure(o);
    if (!a || a.ndim() != 2 || a.shape(1) != 3) throw py::value_error("expected an (n, 3) array");
    auto r = a.unchecked<2>();
    std::vector<V3> out(static_cast<size_t>(a.shape(0)));
    for (py::ssize_t i = 0; i < a.shape(0); ++i) out[static_cast<size_t>(i)] = {r(i, 0), r(i, 1), r(i, 2)};
    return out;
}

std::vector<double> vec_of(py::handle o) {
    auto a = py::array_t<double, py::array::forcecast>::ensure(o);
    if (!a || a.ndim() != 1) throw py::value_error("expected a 1-d array");
    auto r = a.unchecked<1>();
    std::vector<double> out(static_cast<size_t>(a.shape(0)));
    for (py::ssize_t i = 0; i < a.shape(0); ++i) out[static_cast<size_t>(i)] = r(i);
    return out;
}

// CourseProgress.record's dict, `kk` in place of lap_gate (the facade has the labels)
py::dict record_tuple(const ProgressRecord& r) {
    py::dict d;
    d["s_m"] = r.s_m;
    d["crossing"] = r.crossing;
    d["opening"] = r.opening;
    d["lap"] = r.lap;
    d["kk"] = r.kk;
    d["s_next_gate_m"] = r.s_next_gate_m;
    d["d_next_gate_m"] = r.d_next_gate_m;
    d["overshoot_m"] = r.overshoot_m;
    d["finished"] = r.finished;
    d["crossed_t"] = r.crossed_t ? py::object(py::float_(*r.crossed_t)) : py::object(py::none());
    d["finish_t"] = r.finish_t ? py::object(py::float_(*r.finish_t)) : py::object(py::none());
    d["blind_s"] = r.blind_s;
    d["confidence"] = r.confidence;
    return d;
}

// --course-law: the names are aigp.registry.COURSE_LAW_NAMES, "geometric" an alias of "pq1"; an unknown
// one raises (ValueError)
const char* course_law_name(CourseLaw m) {
    return m == CourseLaw::OHIO ? "ohio" : m == CourseLaw::TIMED_LINE ? "timed_line" : "pq1";
}
CourseLaw course_law_of(const std::string& n) {
    if (n == "pq1" || n == "geometric") return CourseLaw::PQ1;
    if (n == "ohio") return CourseLaw::OHIO;
    if (n == "timed_line") return CourseLaw::TIMED_LINE;
    throw py::value_error("unknown course law '" + n + "'; known: ohio, pq1, timed_line (aliases: geometric = pq1)");
}

// --course-ohio-terms: aigp.registry.OHIO_TERM_NAMES, in that order
py::list ohio_terms_list(const OhioTerms& t) {
    py::list out;
    if (t.thrust_vector) out.append("thrust_vector");
    if (t.rotor_drag) out.append("rotor_drag");
    if (t.throttle_curve) out.append("throttle_curve");
    if (t.dead_time_lead) out.append("dead_time_lead");
    if (t.angle_lag_lead) out.append("angle_lag_lead");
    if (t.body_yaw_rate) out.append("body_yaw_rate");
    if (t.command_drag) out.append("command_drag");
    if (t.vector_collective) out.append("vector_collective");
    if (t.no_yaw_damping) out.append("no_yaw_damping");
    if (t.yaw_reference_first) out.append("yaw_reference_first");
    if (t.clamp_feedback_only) out.append("clamp_feedback_only");
    return out;
}
OhioTerms ohio_terms_of(py::handle seq) {
    OhioTerms t;
    for (py::handle h : seq) {
        const std::string n = py::str(h);
        if (n == "thrust_vector") t.thrust_vector = true;
        else if (n == "rotor_drag") t.rotor_drag = true;
        else if (n == "throttle_curve") t.throttle_curve = true;
        else if (n == "dead_time_lead") t.dead_time_lead = true;
        else if (n == "angle_lag_lead") t.angle_lag_lead = true;
        else if (n == "body_yaw_rate") t.body_yaw_rate = true;
        else if (n == "command_drag") t.command_drag = true;
        else if (n == "vector_collective") t.vector_collective = true;
        else if (n == "no_yaw_damping") t.no_yaw_damping = true;
        else if (n == "yaw_reference_first") t.yaw_reference_first = true;
        else if (n == "clamp_feedback_only") t.clamp_feedback_only = true;
        else throw py::value_error("unknown ohio term '" + n + "'; known: thrust_vector, rotor_drag, throttle_curve, "
                                   "dead_time_lead, angle_lag_lead, body_yaw_rate, command_drag, vector_collective, "
                                   "no_yaw_damping, yaw_reference_first, clamp_feedback_only");
    }
    return t;
}

const char* yaw_mode_name(YawMode m) {
    switch (m) {
    case YawMode::TANGENT: return "tangent";
    case YawMode::NEXT_GATE: return "next_gate";
    case YawMode::HANDOFF: return "handoff";
    case YawMode::PLAN: return "plan";
    case YawMode::PLAN_OCCL: return "plan_occl";
    case YawMode::PLAN_LOCALIZE: return "plan_localize";
    case YawMode::PLAN_STACK: return "plan_stack";
    case YawMode::PLAN_STACK_BACK9T: return "plan_stack_back9t";
    case YawMode::PLAN_STACK_BACK_ALL: return "plan_stack_back_all";
    }
    return "?";
}

YawMode yaw_mode_of(const std::string& n) {
    if (n == "tangent") return YawMode::TANGENT;
    if (n == "next_gate") return YawMode::NEXT_GATE;
    if (n == "handoff") return YawMode::HANDOFF;
    if (n == "plan") return YawMode::PLAN;
    if (n == "plan_occl") return YawMode::PLAN_OCCL;
    if (n == "plan_localize") return YawMode::PLAN_LOCALIZE;
    if (n == "plan_stack") return YawMode::PLAN_STACK;
    if (n == "plan_stack_back9t") return YawMode::PLAN_STACK_BACK9T;
    if (n == "plan_stack_back_all") return YawMode::PLAN_STACK_BACK_ALL;
    throw py::value_error("unknown yaw source " + n);
}

// HoverController.hold: "position", "velocity", anything else (the level hold) no position term
Hold hold_of(const std::string& n) {
    if (n == "position") return Hold::POSITION;
    if (n == "velocity") return Hold::VELOCITY;
    if (n == "level") return Hold::LEVEL;
    return Hold::OTHER;
}

CircleYaw circle_yaw_of(const std::string& n) {
    if (n == "fixed") return CircleYaw::FIXED;
    if (n == "tangent") return CircleYaw::TANGENT;
    if (n == "centre") return CircleYaw::CENTRE;
    throw py::value_error("yaw_mode '" + n + "'");
}

const char* gh_phase_name(GHPhase p) {
    switch (p) {
    case GHPhase::ACQUIRE: return "ACQUIRE";
    case GHPhase::APPROACH: return "APPROACH";
    case GHPhase::HOLD: return "HOLD";
    case GHPhase::TRANSIT: return "TRANSIT";
    case GHPhase::TURN: return "TURN";
    case GHPhase::REHOVER: return "REHOVER";
    }
    return "?";
}

// GateHold.plan_transit's dict, key for key
py::dict transit_dict(const TransitPlan& p) {
    py::dict d;
    d["p_exit"] = arr3(p.p_exit);
    d["p_rehover"] = arr3(p.p_rehover);
    d["yaw_transit"] = p.yaw_transit;
    d["yaw_rehover"] = p.yaw_rehover;
    d["t_transit"] = p.t_transit;
    d["t_turn"] = p.t_turn;
    d["t_rehover"] = p.t_rehover;
    d["s_turn"] = p.s_turn;
    d["blind_s"] = p.blind_s;
    return d;
}

// CircleReference.at's dict (follower: False) or CircleFollower.update's (True), key for key
py::dict circle_sample(const CircleSample& s, bool follower) {
    py::dict d;
    d["p_ref"] = arr(s.p_ref.data(), 2);
    d["v_ref"] = arr(s.v_ref.data(), 2);
    d["a_ff"] = arr(s.a_ff.data(), 2);
    d["yaw_ref"] = s.yaw_ref;
    d["theta"] = s.theta;
    if (follower) {
        d["cross_track"] = s.cross_track;
        d["progress"] = s.progress;
        d["speed"] = s.speed;
    } else {
        d["speed"] = s.speed;
        d["progress"] = s.progress;
    }
    d["done"] = s.done;
    return d;
}

}  // namespace

PYBIND11_MODULE(_control_native, m) {
    m.doc() = "Stage 3 of the C++ port: the guidance and control laws (native/control)";
    bind_guidance(m);
    m.attr("G") = G;
    // Python's ZeroDivisionError itself (a float division by zero in a law raises what the flown
    // code raised; ValueError and OverflowError come from std::domain_error / overflow_error)
    py::register_exception_translator([](std::exception_ptr p) {
        try {
            if (p) std::rethrow_exception(p);
        } catch (const ctl::pyn::ZeroDivisionError& e) {
            PyErr_SetString(PyExc_ZeroDivisionError, e.what());
        }
    });

    // ---- aigp.control.kernels
    m.def("tilt_from_accel", [](py::handle a_ne, double yaw, double tilt_max) {
        const V2 a = v2_of(a_ne);
        const auto r = tilt_from_accel(a[0], a[1], yaw, tilt_max);
        return py::make_tuple(r.first, r.second);
    });
    m.def("rate_shape", [](py::handle w_cmd, py::handle w_raw, double dt, py::handle lim,
                           double ang_accel_max, double rate_tau) {
        const auto r = rate_shape(v3_of(w_cmd), v3_of(w_raw), dt, v3_of(lim), ang_accel_max, rate_tau);
        return py::make_tuple(arr3(r.first), arr3(r.second));
    });

    // ---- hover_controller's plant layer
    py::class_<RateCurve>(m, "RateCurve")
        .def(py::init<double, double, double, double>(), py::arg("rc_rate") = 55.0, py::arg("srate") = 75.0,
             py::arg("expo") = 0.0, py::arg("rate_limit") = SETPOINT_RATE_LIMIT)
        .def_readonly("rc_rate", &RateCurve::rc_rate)
        .def_readonly("srate", &RateCurve::srate)
        .def_readonly("expo", &RateCurve::expo)
        .def_readonly("rate_limit", &RateCurve::rate_limit)
        .def("rate_dps", &RateCurve::rate_dps)
        .def("max_rate_dps", &RateCurve::max_rate_dps)
        .def("stick_for_rate", &RateCurve::stick_for_rate);
    py::class_<RateSticks>(m, "RateSticks")
        .def(py::init([](const std::vector<RateCurve>& curves, py::handle signs) {
            if (curves.size() != 3) throw py::value_error("three rate curves: roll, pitch, yaw");
            RateSticks s;
            for (int i = 0; i < 3; ++i) s.curves[i] = curves[i];
            s.stick_signs = v3_of(signs);
            return s;
        }))
        .def("sticks", [](const RateSticks& s, py::handle w) {
            const V3 r = s.sticks(v3_of(w));
            return py::make_tuple(r[0], r[1], r[2]);
        });
    m.def("thrust_to_throttle", &thrust_to_throttle, py::arg("thrust_mps2"), py::arg("hover_throttle"),
          py::arg("idle") = 0.06, py::arg("max_throttle") = 0.6, py::arg("exp") = 1.0);
    py::class_<FcThrottlePath>(m, "FcThrottlePath")
        .def(py::init<double, double, bool, double, double, double, double, double, double>(), py::arg("min_check"),
             py::arg("idle"), py::arg("throttle_curve"), py::arg("thr_mid"), py::arg("thr_expo"), py::arg("thrust_linear"),
             py::arg("dyn_idle_min_rpm"), py::arg("motor_exp"), py::arg("hover_throttle"))
        .def("collective", &FcThrottlePath::collective)
        .def("thrust_ratio", &FcThrottlePath::thrust_ratio)
        .def("throttle_for", &FcThrottlePath::throttle_for)
        .def_readonly("table", &FcThrottlePath::table);
    m.def("hover_throttle_at", &hover_throttle_at, py::arg("v_bat"), py::arg("u_ref"), py::arg("v_ref"),
          py::arg("exp") = 1.0, py::arg("lo") = 0.8, py::arg("hi") = 1.25);
    m.def("alt_gains_from", [](double omega, double zeta, double h, double e) {
        const auto r = alt_gains_from(omega, zeta, h, e);
        return py::make_tuple(r[0], r[1], r[2]);
    }, py::arg("omega"), py::arg("zeta"), py::arg("hover_throttle"), py::arg("thrust_map_exp") = 2.0);

    // ---- aigp.traj.yaw.YawReference
    py::class_<YawReference>(m, "YawReference")
        .def(py::init([](double psi) { YawReference y; y.psi = psi; return y; }), py::arg("psi") = 0.0)
        .def_readwrite("psi", &YawReference::psi)
        .def_readwrite("d_yaw", &YawReference::d_yaw)
        .def("reset", &YawReference::reset)
        .def_property_readonly("yaw_ref", &YawReference::yaw_ref)
        .def("step", [](YawReference& y, std::optional<double> target, double rate_max, double dt, bool hold) {
            const auto r = y.step(target, rate_max, dt, hold);
            return py::make_tuple(r.first, r.second);
        }, py::arg("target"), py::arg("rate_max"), py::arg("dt"), py::arg("hold") = false);

    // ---- yaw_plan.Plan's runtime
    py::class_<YawPlan>(m, "YawPlan")
        .def(py::init<double, double, double, std::string, const std::vector<double>&, const std::vector<double>&,
                      std::vector<std::optional<std::string>>>())
        .def_readonly("s_race0", &YawPlan::s_race0)
        .def_readonly("v_ref_mps", &YawPlan::v_ref_mps)
        .def_readonly("rate_dps", &YawPlan::rate_dps)
        .def_readonly("knots", &YawPlan::knots)
        .def_property_readonly("s", [](const YawPlan& p) { return arr(p.s.data(), p.s.size()); })
        .def_property_readonly("yaw", [](const YawPlan& p) { return arr(p.yaw.data(), p.yaw.size()); })
        .def("__call__", [](const YawPlan& p, double s_race) { return p(s_race); })
        .def("primary", [](const YawPlan& p, double s_race) { return p.primary_at(s_race); });
    // yaw_plan.Plan's own tables (_s already less s_race0, _yaw in radians), as the flown object holds them
    m.def("plan_from_tables", [](double s_race0, double v_ref_mps, double rate_dps, std::string knots, py::handle s,
                                 py::handle yaw, std::vector<std::optional<std::string>> primary) {
        YawPlan p;
        p.s_race0 = s_race0;
        p.v_ref_mps = v_ref_mps;
        p.rate_dps = rate_dps;
        p.knots = std::move(knots);
        p.s = vec_of(s);
        p.yaw = vec_of(yaw);
        p.primary = std::move(primary);
        if (p.s.size() != p.yaw.size() || p.s.size() != p.primary.size() || p.s.empty())
            throw py::value_error("yaw plan: s, yaw and primary must be non-empty and of one length");
        return p;
    });

    // ---- start_sequence.FlightLaw
    py::class_<FlightLawCfg>(m, "FlightLawCfg")
        .def(py::init<>())
        .def_readwrite("angle", &FlightLawCfg::angle)
        .def_readwrite("att_kp", &FlightLawCfg::att_kp)
        .def_readwrite("max_rate_dps", &FlightLawCfg::max_rate_dps)
        .def_property("stick_signs", [](const FlightLawCfg& c) { return arr3(c.stick_signs); },
                      [](FlightLawCfg& c, py::handle v) { c.stick_signs = v3_of(v); })
        .def_readwrite("max_throttle", &FlightLawCfg::max_throttle)
        .def_readwrite("hover_throttle", &FlightLawCfg::hover_throttle)
        .def_readwrite("thr_band", &FlightLawCfg::thr_band)
        .def_readwrite("idle_throttle", &FlightLawCfg::idle_throttle)
        .def_readwrite("liftoff_m", &FlightLawCfg::liftoff_m)
        .def_readwrite("alt_kp", &FlightLawCfg::alt_kp)
        .def_readwrite("alt_kd", &FlightLawCfg::alt_kd)
        .def_readwrite("alt_i_band_m", &FlightLawCfg::alt_i_band_m)
        .def_readwrite("alt_ki_level", &FlightLawCfg::alt_ki_level)
        .def_readwrite("alt_i_max", &FlightLawCfg::alt_i_max)
        .def_readwrite("thr_slew", &FlightLawCfg::thr_slew)
        .def_readwrite("rc_rate", &FlightLawCfg::rc_rate)
        .def_readwrite("srate", &FlightLawCfg::srate);
    py::class_<FlightLaw>(m, "FlightLaw")
        .def(py::init<FlightLawCfg>())
        .def_readwrite("thr_prev", &FlightLaw::thr_prev)
        .def_readwrite("alt_i", &FlightLaw::alt_i)
        .def_readwrite("lifted", &FlightLaw::lifted)
        .def_readwrite("i_active", &FlightLaw::i_active)
        .def("reset", &FlightLaw::reset)
        .def("sticks_level", [](const FlightLaw& f, double r, double p) {
            const auto s = f.sticks_level(r, p);
            return py::make_tuple(s.first, s.second);
        })
        .def("stick_for_rate", &FlightLaw::stick_for_rate)
        .def("limits", [](const FlightLaw& f) {
            const auto l = f.limits();
            return py::make_tuple(l.first, l.second);
        })
        .def("throttle", &FlightLaw::throttle, py::arg("z_ref_up"), py::arg("vz_ref_up"), py::arg("z_up"),
             py::arg("vz_up"), py::arg("dt"), py::arg("integrate") = true)
        .def("step", [](FlightLaw& f, double dt, double r, double p, double z_ref_up, double vz_ref_up,
                        double z_up, double vz_up, bool integrate) {
            const FlightLawOut o = f.step(dt, r, p, z_ref_up, vz_ref_up, z_up, vz_up, integrate);
            return py::make_tuple(o.sr, o.sp, o.throttle, o.u_min, o.u_max, o.alt_i, o.i_active, o.lifted);
        }, py::arg("dt"), py::arg("roll_deg"), py::arg("pitch_deg"), py::arg("z_ref_up"), py::arg("vz_ref_up"),
           py::arg("z_up"), py::arg("vz_up"), py::arg("integrate") = true);

    // ================================================================ 3b: the course ==
    py::class_<CoursePath>(m, "CoursePath")
        .def(py::init([](py::handle pts, py::handle T, py::handle dT, py::handle s, py::handle kappa, double length,
                         double s_end, double s_race0) {
            CoursePath c;
            c.pts = rows3(pts);
            c.T = rows3(T);
            c.dT = rows3(dT);
            c.s = vec_of(s);
            c.kappa = vec_of(kappa);
            if (c.pts.size() != c.s.size() || c.T.size() != c.s.size() || c.dT.size() != c.s.size() ||
                c.kappa.size() != c.s.size() || c.s.empty())
                throw py::value_error("CoursePath: the tables must be non-empty and of one length");
            c.length = length;
            c.s_end = s_end;
            c.s_race0 = s_race0;
            return c;
        }), py::arg("pts"), py::arg("T"), py::arg("dT"), py::arg("s"), py::arg("kappa"), py::arg("length"),
            py::arg("s_end"), py::arg("s_race0"))
        .def_readwrite("s_end", &CoursePath::s_end)
        .def_readonly("length", &CoursePath::length)
        .def_readonly("s_race0", &CoursePath::s_race0)
        .def("at", [](const CoursePath& c, double s) {
            const size_t i = c.index_at(s);
            return py::make_tuple(arr3(c.pts[i]), arr3(c.T[i]), arr3(c.dT[i]));
        })
        .def("project", [](const CoursePath& c, py::handle p, double hint, double back, double fwd) {
            return c.project(v3_of(p), hint, back, fwd);
        }, py::arg("p"), py::arg("hint"), py::arg("back") = 1.0, py::arg("fwd") = 2.0)
        .def("kappa_max", &CoursePath::kappa_max);

    py::class_<CourseProgress>(m, "CourseProgress")
        .def(py::init([](const std::vector<double>& s_cross, const std::vector<long>& lap_of,
                         const std::vector<long>& opening_of, const std::vector<std::string>& label_of,
                         py::handle pos_of_open, py::handle axis_of_open) {
            CourseProgress p;
            p.s_cross = s_cross;
            p.lap_of = lap_of;
            p.opening_of = opening_of;
            p.label_of = label_of;
            p.pos_of_open = rows3(pos_of_open);
            p.axis_of_open = rows3(axis_of_open);
            if (lap_of.size() != s_cross.size() || opening_of.size() != s_cross.size() ||
                label_of.size() != s_cross.size() || p.axis_of_open.size() != p.pos_of_open.size() || s_cross.empty())
                throw py::value_error("CourseProgress: inconsistent tables");
            p.init();
            return p;
        }))
        .def_readwrite("s", &CourseProgress::s)
        .def_readwrite("k", &CourseProgress::k)
        .def_readonly("n_cross", &CourseProgress::n_cross)
        .def_readonly("n_open", &CourseProgress::n_open)
        .def_readwrite("t_sight", &CourseProgress::t_sight)
        .def_readwrite("r_sight", &CourseProgress::r_sight)
        .def_readwrite("t_cross", &CourseProgress::t_cross)
        .def_readwrite("t_finish", &CourseProgress::t_finish)
        .def_readwrite("resync", &CourseProgress::resync)
        .def_readwrite("pass_time_s", &CourseProgress::pass_time_s)
        .def_readonly("n_missed", &CourseProgress::n_missed)
        .def("note_sighting", &CourseProgress::note_sighting)
        .def("record", [](const CourseProgress& p, double t, bool flying) { return record_tuple(p.record(t, flying)); })
        .def("opening_of_label", &CourseProgress::opening_of_label);

    py::class_<GeoGains>(m, "GeoGains")
        .def(py::init<>())
#define V3_FIELD(f) .def_property(#f, [](const GeoGains& g) { return arr3(g.f); }, \
                                  [](GeoGains& g, py::handle v) { g.f = v3_of(v); })
        V3_FIELD(kx) V3_FIELD(kv) V3_FIELD(ki) V3_FIELD(a_int_max)
#undef V3_FIELD
#define F(f) .def_readwrite(#f, &GeoGains::f)
        F(tilt_max) F(att_slew) F(catchup_v) F(e_x_max) F(e_v_max) F(a_z_lim) F(a_z_min) F(a_z_max) F(cruise) F(v_min)
        F(speed_rate) F(a_lat_max) F(a_stop) F(curv_preview_m) F(max_lead) F(lead_ramp_s) F(ff_acc_max)
        F(yaw_horizon_m) F(kyaw) F(yaw_rate_max) F(k_yaw_ff) F(yaw_gate_release_m) F(yaw_handoff_s)
        F(yaw_handoff_rate) F(yaw_handoff_within_m) F(k_att) F(k_ff) F(ff_tau) F(k_damp) F(rate_max)
        F(ang_accel_max) F(rate_tau) F(cos_tilt_floor) F(thrust_min) F(thrust_max) F(state_predict_s) F(tilt_vector)
        F(ff_lead_s) F(ff_lead_thr_s) F(att_lead_s) F(drag_dx) F(drag_dy) F(drag_kq) F(drag_dz) F(yaw_flat)
        F(yaw_accel_max)
#undef F
        .def_property("ohio_terms", [](const GeoGains& g) { return ohio_terms_list(g.ohio); },
                      [](GeoGains& g, py::handle v) {
                          if (py::isinstance<py::str>(v)) throw py::type_error("ohio_terms: a list of names, not a string");
                          g.ohio = ohio_terms_of(v);
                      })
        .def_property("law", [](const GeoGains& g) { return course_law_name(g.law); },
                      [](GeoGains& g, const std::string& n) { g.law = course_law_of(n); })
        .def_property("yaw_mode", [](const GeoGains& g) { return yaw_mode_name(g.yaw_mode); },
                      [](GeoGains& g, const std::string& n) { g.yaw_mode = yaw_mode_of(n); });

    py::class_<GeometricTracker>(m, "GeometricTracker")
        .def(py::init([](const CoursePath& path, const GeoGains& g, std::optional<CourseProgress> progress) {
            GeometricTracker t;
            t.path = path;
            t.g = g;
            t.has_progress = progress.has_value();
            if (progress) t.progress = *progress;
            if (t.g.law == CourseLaw::OHIO) t.check_ohio();      // OhioTracker.__init__'s refusals, at construction
            t.make_yaw_source();
            t.reset(t.path.at_p(0.0), 0.0, 0.0);
            return t;
        }), py::arg("path"), py::arg("gains"), py::arg("progress") = py::none())
        .def("set_plan", &GeometricTracker::set_plan)
        .def("set_speed_table", &GeometricTracker::set_speed_table)
        .def("reset", [](GeometricTracker& t, py::handle p, double yaw, double s) { t.reset(v3_of(p), yaw, s); },
             py::arg("p"), py::arg("yaw"), py::arg("s") = 0.0)
        .def("seed_integral", &GeometricTracker::seed_integral)
        .def("progress_advance", [](GeometricTracker& t, py::handle p, py::handle v, double dt, double time) {
            t.progress.advance(t.path, v3_of(p), v3_of(v), dt, time);
        })
        .def("note_fix", &GeometricTracker::note_fix)
        .def("note_sighting", &GeometricTracker::note_sighting)
        .def_property_readonly("has_progress", [](const GeometricTracker& t) { return t.has_progress; })
        .def_property_readonly("progress", [](GeometricTracker& t) -> CourseProgress& { return t.progress; },
                               py::return_value_policy::reference_internal)
        .def_property_readonly("path", [](GeometricTracker& t) -> CoursePath& { return t.path; },
                               py::return_value_policy::reference_internal)
        .def_readwrite("s", &GeometricTracker::s)
        .def_readwrite("s_prev", &GeometricTracker::s_prev)
        .def_readwrite("v_cmd", &GeometricTracker::v_cmd)
        .def_readwrite("t", &GeometricTracker::t)
        .def_readwrite("yaw_hold", &GeometricTracker::yaw_hold)
        .def_readwrite("lead_scale", &GeometricTracker::lead_scale)
        .def_readwrite("done", &GeometricTracker::done)
        .def_property_readonly("att_ref_prev", [](const GeometricTracker& t) -> py::object {
            if (!t.att_ref_prev) return py::none();
            return arr(t.att_ref_prev->data(), 2);
        })
        .def_property_readonly("att_des", [](const GeometricTracker& t) { return arr(t.att_des.data(), 2); })
        .def_property_readonly("ff", [](const GeometricTracker& t) { return arr(t.ff.data(), 2); })
        .def_property_readonly("w_cmd", [](const GeometricTracker& t) { return arr3(t.w_cmd); })
        .def_property_readonly("a_int", [](const GeometricTracker& t) { return arr3(t.a_int); })
        .def_property_readonly("p_engage", [](const GeometricTracker& t) { return arr3(t.p_engage); })
        .def_property_readonly("sat", [](const GeometricTracker& t) {
            return py::make_tuple(t.sat[0], t.sat[1], t.sat[2]);
        })
        .def_property_readonly("fix_t", [](const GeometricTracker& t) {
            py::dict d;
            for (const auto& f : t.fix_t) d[py::str(f.first)] = f.second;
            return d;
        })
        .def_readonly("yaw_gate", &GeometricTracker::yaw_gate)
        .def_readonly("yaw_target", &GeometricTracker::yaw_target)
        .def_property_readonly("yaw_psi", [](const GeometricTracker& t) { return t.yaw_ref.psi; })
        .def_property_readonly("yaw_ref_wrapped", [](const GeometricTracker& t) { return t.yaw_ref.yaw_ref(); })
        .def_property_readonly("source_rate_max", [](const GeometricTracker& t) { return t.yaw_source.rate_max; })
        .def_property_readonly("handed_at", [](const GeometricTracker& t) {
            py::dict d;
            for (const auto& h : t.yaw_source.handed_at) d[py::int_(h.first)] = h.second;
            return d;
        })
        .def("step", [](GeometricTracker& t, double dt, py::handle p, py::handle v, double roll, double pitch,
                        double yaw, py::handle w, bool advance_progress) {
            const TrackerOut o = t.step(dt, v3_of(p), v3_of(v), roll, pitch, yaw, v3_of(w), advance_progress);
            py::dict d;
            d["rates"] = arr3(o.rates);
            d["thrust"] = o.thrust;
            d["rates_raw"] = arr3(o.rates_raw);
            d["ref_yaw"] = o.ref_yaw;
            d["ref_yaw_rate"] = o.ref_yaw_rate;
            d["s"] = o.s;
            d["closest"] = o.closest;
            d["v_cmd"] = o.v_cmd;
            d["x_d"] = arr3(o.x_d);
            d["v_d"] = arr3(o.v_d);
            d["a_d"] = arr3(o.a_d);
            d["a_cmd"] = arr3(o.a_cmd);
            d["a_int"] = arr3(o.a_int);
            d["att_des"] = arr(o.att_des.data(), 2);
            d["yaw_ref"] = o.yaw_ref;
            d["e_x"] = arr3(o.e_x);
            d["cross_track"] = o.cross_track;
            d["done"] = o.done;
            d["remaining"] = o.remaining;
            d["yaw_gate"] = o.yaw_gate ? py::object(py::int_(*o.yaw_gate)) : py::object(py::none());
            d["yaw_target"] = o.yaw_target ? py::object(py::str(*o.yaw_target)) : py::object(py::none());
            d["rec"] = o.has_rec ? record_tuple(o.rec) : py::object(py::none());
            return d;
        }, py::arg("dt"), py::arg("p"), py::arg("v"), py::arg("roll"), py::arg("pitch"), py::arg("yaw"),
           py::arg("w_body"), py::arg("advance_progress") = true);

    // ============================================================= 3c: the hover law ==
    py::class_<HoverGains>(m, "HoverGains")
        .def(py::init<>())
#define F(f) .def_readwrite(#f, &HoverGains::f)
        F(pos_kp) F(pos_kd) F(pos_ki) F(pos_err_max) F(pos_int_max) F(tilt_max) F(tilt_slew) F(att_kp) F(att_kd)
        F(yaw_kp) F(rate_max) F(yaw_rate_max) F(ang_accel_max) F(rate_tau) F(hover_throttle) F(idle_throttle)
        F(max_throttle) F(alt_kp) F(alt_kd) F(alt_ki) F(alt_int_max) F(thr_slew) F(thr_floor_frac) F(tilt_comp_max)
#undef F
        ;

    py::class_<HoverController>(m, "HoverController")
        .def(py::init([](const HoverGains& g, const RateSticks& plant, const std::string& hold) {
            HoverController h;
            h.g = g;
            h.plant = plant;
            h.hold = hold_of(hold);
            h.reset(g.hover_throttle);
            return h;
        }))
        .def_property("gains", [](const HoverController& h) { return h.g; },
                      [](HoverController& h, const HoverGains& g) { h.g = g; })
        .def_property("hold", [](const HoverController& h) { return static_cast<int>(h.hold); },
                      [](HoverController& h, const std::string& n) { h.hold = hold_of(n); })
        .def_property("p_ref", [](const HoverController& h) { return arr(h.p_ref.data(), 2); },
                      [](HoverController& h, py::handle v) { h.p_ref = v2_of(v); })
        .def_readwrite("yaw_ref", &HoverController::yaw_ref)
        .def_property("pos_int", [](const HoverController& h) { return arr(h.pos_int.data(), 2); },
                      [](HoverController& h, py::handle v) { h.pos_int = v2_of(v); })
        .def_readwrite("alt_int", &HoverController::alt_int)
        .def_property("att_ref", [](const HoverController& h) { return arr(h.att_ref.data(), 2); },
                      [](HoverController& h, py::handle v) { h.att_ref = v2_of(v); })
        .def_property("w_cmd", [](const HoverController& h) { return arr3(h.w_cmd); },
                      [](HoverController& h, py::handle v) { h.w_cmd = v3_of(v); })
        .def_readwrite("thr_prev", &HoverController::thr_prev)
        .def("reset", &HoverController::reset)
        .def("set_reference", [](HoverController& h, py::handle p_ne, double yaw) { h.set_reference(v2_of(p_ne), yaw); })
        .def("step", [](HoverController& h, double dt, py::handle p, py::handle v, double roll, double pitch, double yaw,
                        py::handle w, double z_up, double vz_up, double z_ref_up, double vz_ref_up, py::handle v_ref_ne,
                        py::handle a_ff_ne, std::optional<std::string> hold, std::optional<double> hover_throttle) {
            std::optional<Hold> hn;
            if (hold) hn = hold_of(*hold);
            const HoverOut o = h.step(dt, v3_of(p), v3_of(v), roll, pitch, yaw, v3_of(w), z_up, vz_up, z_ref_up,
                                      vz_ref_up, v2_of(v_ref_ne), v2_of(a_ff_ne), hn, hover_throttle);
            py::dict d;
            d["sticks"] = py::make_tuple(o.sticks[0], o.sticks[1], o.sticks[2]);
            d["throttle"] = o.throttle;
            d["w_cmd"] = arr3(o.w_cmd);
            d["w_raw"] = arr3(o.w_raw);
            d["att_ref"] = arr(o.att_ref.data(), 2);
            d["e_att"] = arr3(o.e_att);
            d["a_ne"] = arr(o.a_ne.data(), 2);
            d["pos_err"] = arr(o.pos_err.data(), 2);
            d["pos_int"] = arr(o.pos_int.data(), 2);
            d["alt_int"] = o.alt_int;
            d["tilt"] = o.tilt;
            return d;
        });

    m.def("circle_centre", [](py::handle p0, double yaw0, double radius, double direction,
                              std::optional<double> centre_bearing) {
        const V2 c = circle_centre(v2_of(p0), yaw0, radius, direction, centre_bearing);
        return arr(c.data(), 2);
    }, py::arg("p0"), py::arg("yaw0"), py::arg("radius"), py::arg("direction"), py::arg("centre_bearing") = py::none());

    py::class_<CircleReference>(m, "CircleReference")
        .def(py::init([](py::handle p0, double yaw0, double radius, double speed, double laps, double direction,
                         double ramp_s, const std::string& yaw_mode, std::optional<double> centre_bearing) {
            return CircleReference(v2_of(p0), yaw0, radius, speed, laps, direction, ramp_s, circle_yaw_of(yaw_mode),
                                   centre_bearing);
        }))
        .def_property_readonly("centre", [](const CircleReference& c) { return arr(c.centre.data(), 2); })
        .def_property_readonly("p0", [](const CircleReference& c) { return arr(c.p0.data(), 2); })
#define F(f) .def_readonly(#f, &CircleReference::f)
        F(yaw0) F(R) F(dir) F(theta0) F(w_max) F(alpha) F(t_ramp) F(phi_ramp) F(phi_cruise) F(t_cruise) F(duration)
        F(total)
#undef F
        .def("profile", [](const CircleReference& c, double t) {
            const auto p = c.profile(t);
            return py::make_tuple(p[0], p[1], p[2]);
        })
        .def("at", [](const CircleReference& c, double t) { return circle_sample(c.at(t), false); });

    py::class_<CircleFollower>(m, "CircleFollower")
        .def(py::init([](py::handle p0, double yaw0, double radius, double speed, double laps, double direction,
                         double ramp_s, const std::string& yaw_mode, std::optional<double> centre_bearing,
                         double speed_ki, double speed_int_max, double speed_int_band) {
            return CircleFollower(v2_of(p0), yaw0, radius, speed, laps, direction, ramp_s, circle_yaw_of(yaw_mode),
                                  centre_bearing, speed_ki, speed_int_max, speed_int_band);
        }))
        .def_property_readonly("centre", [](const CircleFollower& c) { return arr(c.centre.data(), 2); })
        .def_property_readonly("p0", [](const CircleFollower& c) { return arr(c.p0.data(), 2); })
#define F(f) .def_readonly(#f, &CircleFollower::f)
        F(yaw0) F(R) F(speed) F(dir) F(accel) F(total) F(speed_ki) F(speed_int_max) F(speed_int_band) F(theta0)
        F(duration)
#undef F
#define S(f) .def_readwrite(#f, &CircleFollower::f)
        S(theta_prev) S(phi_raw) S(progress) S(v_cmd) S(i_speed) S(done)
#undef S
        .def("reset", &CircleFollower::reset)
        .def("update", [](CircleFollower& c, double dt, py::handle p, py::handle v) {
            return circle_sample(c.update(dt, v2_of(p), v2_of(v)), true);
        });

    py::class_<StepReference>(m, "StepReference")
        .def(py::init([](py::handle p0, double yaw0, double step_m, double bearing, double hold_s, long reps) {
            return StepReference(v2_of(p0), yaw0, step_m, bearing, hold_s, reps);
        }))
        .def_property_readonly("p0", [](const StepReference& s) { return arr(s.p0.data(), 2); })
        .def_property_readonly("p_out", [](const StepReference& s) { return arr(s.p_out.data(), 2); })
        .def_readonly("yaw0", &StepReference::yaw0)
        .def_readonly("step_m", &StepReference::step_m)
        .def_readonly("hold_s", &StepReference::hold_s)
        .def_readonly("reps", &StepReference::reps)
        .def_readonly("n_segments", &StepReference::n_segments)
        .def_readonly("duration", &StepReference::duration)
        .def("at", [](const StepReference& s, double t) {
            const auto r = s.at(t);
            return py::make_tuple(arr(std::get<0>(r).data(), 2), std::get<1>(r), std::get<2>(r), std::get<3>(r));
        });

    // ============================================================ 3d: the gate hold ==
    py::class_<LineSlew>(m, "LineSlew")
        .def(py::init([](py::handle p0, py::handle p1, double v_max, double accel) {
            return LineSlew(v3_of(p0), v3_of(p1), v_max, accel);
        }), py::arg("p0"), py::arg("p1"), py::arg("v_max") = 0.3, py::arg("accel") = 0.15)
        .def_property_readonly("p0", [](const LineSlew& l) { return arr3(l.p0); })
        .def_property_readonly("p1", [](const LineSlew& l) { return arr3(l.p1); })
        .def_property_readonly("u", [](const LineSlew& l) { return arr3(l.u); })
        .def_readonly("L", &LineSlew::L)
        .def_readonly("v_max", &LineSlew::v_max)
        .def_readonly("accel", &LineSlew::accel)
        .def_readonly("s", &LineSlew::s)
        .def_readonly("v", &LineSlew::v)
        .def_readonly("done", &LineSlew::done)
        .def("update", [](LineSlew& l, double dt) {
            const auto r = l.update(dt);
            return py::make_tuple(arr3(std::get<0>(r)), arr3(std::get<1>(r)), arr3(std::get<2>(r)), std::get<3>(r));
        })
        .def_static("duration_of", &LineSlew::duration_of);

    py::class_<YawSlew>(m, "YawSlew")
        .def(py::init<double, double, double>())
        .def_readonly("yaw0", &YawSlew::yaw0)
        .def_readonly("turn", &YawSlew::turn)
        .def_readonly("rate", &YawSlew::rate)
        .def_readonly("duration", &YawSlew::duration)
        .def_readonly("s", &YawSlew::s)
        .def_readonly("done", &YawSlew::done)
        .def("update", [](YawSlew& y, double dt) {
            const auto r = y.update(dt);
            return py::make_tuple(r.first, r.second);
        });

    py::class_<AnchorView>(m, "AnchorView")
        .def(py::init([](bool latched, py::handle p_L, py::handle n_L, double hold_m, double above_m) {
            AnchorView a;
            a.latched = latched;
            if (latched) {
                a.p_L = v3_of(p_L);
                a.n_L = v3_of(n_L);
            }
            a.hold_m = hold_m;
            a.above_m = above_m;
            return a;
        }));

    py::class_<GateHold>(m, "GateHold")
        .def(py::init<double, double, double, double, double, double, double, double, double, double, double, double,
                      std::optional<double>, std::optional<double>, double, double>())
#define F(f) .def_readonly(#f, &GateHold::f)
        F(approach_mps) F(approach_accel) F(arrive_m) F(settle_m) F(settle_mps) F(settle_cos) F(settle_s)
        F(transit_m) F(transit_mps) F(transit_accel) F(turn) F(turn_rate) F(turn_start_m) F(rehover_behind_m)
        F(rehover_right_m) F(blind_margin_s) F(yaw_ref) F(z_ref_up) F(settled) F(arrived) F(s_turn) F(t_still)
#undef F
        .def_property_readonly("phase", [](const GateHold& g) { return gh_phase_name(g.phase); })
        .def_property_readonly("p_ref", [](const GateHold& g) -> py::object {
            if (!g.has_p_ref) return py::none();
            return arr3(g.p_ref);
        })
        .def_property_readonly("has_slew", [](const GateHold& g) { return g.slew.has_value(); })
        .def_property_readonly("slew_p1", [](const GateHold& g) { return arr3(g.slew->p1); })
        .def_property_readonly("slew_L", [](const GateHold& g) { return g.slew->L; })
        .def_property_readonly("slew_s", [](const GateHold& g) { return g.slew->s; })
        .def_property_readonly("has_yaw_slew", [](const GateHold& g) { return g.yaw_slew.has_value(); })
        .def("engage", [](GateHold& g, py::handle p, double yaw, double z_up) { g.engage(v3_of(p), yaw, z_up); })
        .def("plan_approach", [](GateHold& g, py::handle p_hold, double yaw) { g.plan_approach(v3_of(p_hold), yaw); })
        .def("plan_transit", [](const GateHold& g, const AnchorView& an) -> py::object {
            const auto p = g.plan_transit(an);
            return p ? transit_dict(*p) : py::object(py::none());
        })
        .def("begin_transit", [](GateHold& g, const AnchorView& an) -> py::object {
            const auto p = g.begin_transit(an);
            return p ? transit_dict(*p) : py::object(py::none());
        })
        .def("step", [](GateHold& g, double dt, double t_now, py::handle p, py::handle v, double yaw) {
            auto a = py::array_t<double, py::array::forcecast>::ensure(p);
            if (!a || a.ndim() != 1 || a.size() < 2) throw py::value_error("p: expected 2 or 3 numbers");
            auto r = a.unchecked<1>();
            const size_t n = static_cast<size_t>(a.size());
            const V3 pv{r(0), r(1), n >= 3 ? r(2) : 0.0};
            const GateHoldOut o = g.step(dt, t_now, pv, n, v3_of(v), yaw);
            return py::make_tuple(o.set_reference, arr3(o.v_ref), arr3(o.a_ff), o.err);
        });
}
