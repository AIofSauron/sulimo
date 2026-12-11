// guidance_bind.cpp -- _control_native.Guidance (guidance.hpp) for Python: the laws' glue, as
// the guidance node will hold it. onboard/test_guidance_native.py flies it beside the Python.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "course_build.hpp"
#include "guidance.hpp"

namespace py = pybind11;
using namespace ctl;

namespace {

V3 v3(py::handle o) {
    py::sequence s = py::reinterpret_borrow<py::sequence>(o);
    return V3{py::float_(s[0]).cast<double>(), py::float_(s[1]).cast<double>(), py::float_(s[2]).cast<double>()};
}

std::optional<FcAtt> fc_of(py::handle o) {
    if (o.is_none()) return std::nullopt;
    py::sequence s = py::reinterpret_borrow<py::sequence>(o);
    return FcAtt{py::float_(s[0]).cast<double>(), py::float_(s[1]).cast<double>(), py::float_(s[2]).cast<double>()};
}

std::optional<double> optd(py::handle o) {
    if (o.is_none()) return std::nullopt;
    return py::float_(py::reinterpret_borrow<py::object>(o)).cast<double>();
}

py::object value(const aigplog::Value& v) {
    switch (v.index()) {
        case 1: return py::bool_(std::get<bool>(v));
        case 2: return py::int_(std::get<int64_t>(v));
        case 3: return py::float_(std::get<double>(v));
        case 4: return py::str(std::get<std::string>(v));
        default: return py::none();
    }
}

py::list events(const std::vector<Event>& ev) {
    py::list l;
    for (const Event& e : ev) l.append(py::make_tuple(e.first, e.second));
    return l;
}

template <typename A>
py::tuple tup(const A& a) {
    py::tuple t(a.size());
    for (size_t k = 0; k < a.size(); ++k) t[k] = py::float_(a[k]);
    return t;
}

}  // namespace

namespace {

std::vector<V3> rows(py::handle o) {
    std::vector<V3> out;
    for (py::handle r : py::iter(o)) out.push_back(v3(r));
    return out;
}

py::list rows_list(const std::vector<V3>& v) {
    py::list l;
    for (const V3& r : v) l.append(py::make_tuple(r[0], r[1], r[2]));
    return l;
}

}  // namespace

void bind_guidance(py::module_& m) {
    // course_build.hpp: the course path built at COURSE entry, as the guidance node builds it.
    // race: {pts, T, dT, s, s_knot, length, knots: [{name, gate_id, pos_ned}]}; gates: the map's
    // crossings [{gate_id, lap, lap_gate, opening_centre_ned, through_axis_ned}]
    m.def("build_course", [](const py::dict& race, py::handle hover, double stop_past_m, const std::string& stop_after_gate,
                             const py::list& gates) {
        RaceTables rt;
        rt.pts = rows(race["pts"]);
        rt.T = rows(race["T"]);
        rt.dT = rows(race["dT"]);
        rt.s = race["s"].cast<std::vector<double>>();
        rt.s_knot = race["s_knot"].cast<std::vector<double>>();
        rt.length = race["length"].cast<double>();
        for (py::handle k : py::iter(race["knots"])) {
            py::dict d = py::reinterpret_borrow<py::dict>(k);
            rt.knots.push_back(RaceKnot{d["name"].cast<std::string>(), d["gate_id"].cast<long>(), v3(d["pos_ned"])});
        }
        std::vector<MapCrossing> mc;
        for (py::handle gh : gates) {
            py::dict d = py::reinterpret_borrow<py::dict>(gh);
            mc.push_back(MapCrossing{d["gate_id"].cast<long>(), d["lap"].cast<long>(), py::str(d["lap_gate"]).cast<std::string>(),
                                     v3(d["opening_centre_ned"]), v3(d["through_axis_ned"])});
        }
        BuiltCourse bc = build_course(rt, v3(hover), stop_past_m, stop_after_gate);
        CourseProgress pr = build_progress(bc, mc);
        py::dict out;
        out["pts"] = rows_list(bc.path.pts);
        out["T"] = rows_list(bc.path.T);
        out["dT"] = rows_list(bc.path.dT);
        out["s"] = bc.path.s;
        out["kappa"] = bc.path.kappa;
        out["length"] = bc.path.length;
        out["s_end"] = bc.path.s_end;
        out["s_race0"] = bc.path.s_race0;
        out["s_cross"] = pr.s_cross;
        out["lap_of"] = pr.lap_of;
        out["opening_of"] = pr.opening_of;
        out["label_of"] = pr.label_of;
        out["pos_of_open"] = rows_list(pr.pos_of_open);
        out["axis_of_open"] = rows_list(pr.axis_of_open);
        return out;
    });

    py::class_<Guidance>(m, "Guidance")
        .def(py::init([](const py::dict& d, const FlightLawCfg& law) {
                 GuidanceCfg c;
                 c.angle = d["angle"].cast<bool>();
                 c.att_source_fc = d["att_source_fc"].cast<bool>();
                 c.level_limit_deg = d["level_limit_deg"].cast<double>();
                 c.stick_signs = v3(d["stick_signs"]);
                 c.idle_throttle = d["idle_throttle"].cast<double>();
                 c.max_throttle = d["max_throttle"].cast<double>();
                 c.thr_slew = d["thr_slew"].cast<double>();
                 if (d.contains("course_se3_thr_slew")) c.course_se3_thr_slew = d["course_se3_thr_slew"].cast<double>();
                 c.fake_course_raise_s = d["fake_course_raise_s"].cast<double>();
                 c.course_lost_yaw_span_deg = d["course_lost_yaw_span_deg"].cast<double>();
                 c.course_lost_yaw_dps = d["course_lost_yaw_dps"].cast<double>();
                 c.course_lost_max_s = d["course_lost_max_s"].cast<double>();
                 c.course_lost_resume_k = d["course_lost_resume_k"].cast<long>();
                 c.course_ki_xy = d["course_ki_xy"].cast<double>();
                 c.course_ki_z = d["course_ki_z"].cast<double>();
                 if (d.contains("course_thrust_exp")) c.course_thrust_exp = d["course_thrust_exp"].cast<double>();
                 if (d.contains("fc_throttle") && !d["fc_throttle"].is_none()) {
                     const py::dict f = d["fc_throttle"].cast<py::dict>();
                     c.fc_throttle = FcThrottlePath(f["min_check"].cast<double>(), f["idle"].cast<double>(),
                                                    f["throttle_curve"].cast<bool>(), f["thr_mid"].cast<double>(),
                                                    f["thr_expo"].cast<double>(), f["thrust_linear"].cast<double>(),
                                                    f["dyn_idle_min_rpm"].cast<double>(), f["motor_exp"].cast<double>(),
                                                    f["hover_throttle"].cast<double>());
                 }
                 return new Guidance(c, law);
             }))
        .def("begin_flight", &Guidance::begin_flight)
        .def("set_hover", [](Guidance& g, const HoverController& h) { g.set_hover(h.g, h.plant, h.hold); })
        .def("has_hover", [](Guidance& g) { return static_cast<bool>(g.hover); })
        .def("has_tracker", [](Guidance& g) { return static_cast<bool>(g.tracker); })
        .def("attitude", [](Guidance& g, py::handle eul, py::handle fc) { return tup(g.attitude(v3(eul), fc_of(fc))); })
        .def("enter_takeoff", [](Guidance& g, double thr, py::handle p, py::handle eul,
                                 py::handle fc) { g.enter_takeoff(thr, v3(p), v3(eul), fc_of(fc)); })
        .def("hover_here", [](Guidance& g, double thr, py::handle p, py::handle eul,
                              py::handle fc) { g.hover_here(thr, v3(p), v3(eul), fc_of(fc)); })
        .def("ff_zero", &Guidance::ff_zero)
        .def("level_throttle", &Guidance::level_throttle)
        .def("command",
             [](Guidance& g, const py::dict& d) {
                 TickIn in;
                 in.phase = d["phase"].cast<std::string>();
                 in.now = d["now"].cast<double>();
                 in.dt = d["dt"].cast<double>();
                 in.t_phase = d["t_phase"].cast<double>();
                 in.roll_deg = d["roll_deg"].cast<double>();
                 in.pitch_deg = d["pitch_deg"].cast<double>();
                 in.z_up = d["z_up"].cast<double>();
                 in.vz_up = d["vz_up"].cast<double>();
                 in.z_ref_up = d["z_ref_up"].cast<double>();
                 in.vz_ref = d["vz_ref"].cast<double>();
                 in.u_hover = d["u_hover"].cast<double>();
                 in.thr = d["thr"].cast<double>();
                 in.p = v3(d["p"]);
                 in.v = v3(d["v"]);
                 in.eul = v3(d["eul"]);
                 in.w_body = v3(d["w_body"]);
                 in.fc_att = fc_of(d["fc_att"]);
                 in.baro_alt_m = optd(d["baro_alt_m"]);
                 in.alt0 = optd(d["alt0"]);
                 TickOut o = g.command(in);
                 py::dict out;
                 out["sticks"] = tup(o.sticks);
                 out["thr"] = o.thr;
                 py::list recs;
                 for (const Record& r : o.records) {
                     py::tuple vals(r.values.size());
                     for (size_t k = 0; k < r.values.size(); ++k) vals[k] = value(r.values[k]);
                     recs.append(py::make_tuple(r.topic, vals));
                 }
                 out["records"] = recs;
                 out["events"] = events(o.events);
                 return out;
             })
        .def("drop_tracker", &Guidance::drop_tracker)
        .def("cascade_sticks", [](Guidance& g, py::handle sticks, py::handle att_ref, py::handle w_cmd) {
            py::sequence a = py::reinterpret_borrow<py::sequence>(att_ref);
            return tup(g.cascade_sticks(v3(sticks), V2{py::float_(a[0]).cast<double>(), py::float_(a[1]).cast<double>()},
                                        v3(w_cmd)));
        })
        // the tracker as the caller configured it (its path, progress and plan), copied in
        .def("enter_course",
             [](Guidance& g, const GeometricTracker& trk, py::handle p, py::handle eul, py::handle fc, double u_hover) {
                 auto r = g.enter_course(std::make_unique<GeometricTracker>(trk), v3(p), v3(eul), fc_of(fc), u_hover);
                 return py::make_tuple(r.first, r.second);
             })
        .def("enter_hold",
             [](Guidance& g, double now, py::handle p, double z_up, py::handle eul, py::handle fc, double lost, double sig_h,
                double thr, double u_hover) {
                 Event e = g.enter_hold(now, v3(p), z_up, v3(eul), fc_of(fc), lost, sig_h, thr, u_hover);
                 return py::make_tuple(e.first, e.second);
             })
        .def("hold_yaw", &Guidance::hold_yaw)
        .def("leave_hold",
             [](Guidance& g, double now, py::handle p, py::handle eul, py::handle fc, long n) {
                 Event e = g.leave_hold(now, v3(p), v3(eul), fc_of(fc), n);
                 return py::make_tuple(e.first, e.second);
             })
        .def("note_fix", [](Guidance& g, const std::string& label, py::handle range_m,
                            double now) { g.note_fix(label, optd(range_m), now); })
        .def("set_circle", [](Guidance& g, const CircleFollower& c) {
            g.circle_follow = std::make_unique<CircleFollower>(c);
            g.circle_track.reset();
        })
        .def("set_circle", [](Guidance& g, const CircleReference& c) {
            g.circle_track = std::make_unique<CircleReference>(c);
            g.circle_follow.reset();
        })
        .def("circle_step", [](Guidance& g, double dt, py::handle p, py::handle v, double in_phase) {
            auto r = g.circle_step(dt, v3(p), v3(v), in_phase);
            return py::make_tuple(r.first, r.second);
        })
        .def("set_sysid", [](Guidance& g, const StepReference& s) { g.sysid = std::make_unique<StepReference>(s); })
        .def("sysid_step",
             [](Guidance& g, double in_phase) {
                 auto r = g.sysid_step(in_phase);
                 py::dict d;
                 d["segment"] = r.segment;
                 d["n_segments"] = r.n_segments;
                 d["done"] = r.done;
                 d["out"] = r.out;
                 d["p_ref"] = tup(r.p_ref);
                 d["duration"] = r.duration;
                 return d;
             })
        // the state, for the twin's comparison
        .def("state", [](Guidance& g) {
            py::dict d;
            d["law"] = py::make_tuple(g.law.thr_prev ? py::object(py::float_(*g.law.thr_prev)) : py::object(py::none()),
                                      g.law.alt_i, g.law.lifted, g.law.i_active);
            if (g.hover)
                d["hover"] = py::make_tuple(tup(g.hover->p_ref), g.hover->yaw_ref, tup(g.hover->pos_int), g.hover->alt_int,
                                            tup(g.hover->att_ref), tup(g.hover->w_cmd), g.hover->thr_prev);
            if (g.tracker)
                d["tracker"] = py::make_tuple(g.tracker->s, g.tracker->v_cmd, g.tracker->t, tup(g.tracker->a_int),
                                              tup(g.tracker->w_cmd), g.tracker->done, g.tracker->progress.s,
                                              g.tracker->progress.k);
            d["ff"] = py::make_tuple(tup(g.ff_v), tup(g.ff_a));
            if (g.hold)
                d["hold"] = py::make_tuple(g.hold->t0, g.hold->s, g.hold->yaw0, g.hold->dir, g.hold->fix_t);
            return d;
        });
}
