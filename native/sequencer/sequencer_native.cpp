// sequencer_native.cpp -- _sequencer_native: the sequencer (sequencer_core.hpp) for Python.
// Stage 6 of the C++ port. The Python face is onboard/seqlib/native_seq.py: start_sequence's
// StartSequence stays the host (the FC link's records, the estimator, the fusion, the laws, the
// run's files) and answers the core through the `_h_*` methods PyHost calls.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "sequencer_core.hpp"

namespace py = pybind11;
using namespace seq;

namespace {

V3 v3(py::handle o) {
    py::sequence s = py::reinterpret_borrow<py::sequence>(o);
    return V3{py::float_(s[0]).cast<double>(), py::float_(s[1]).cast<double>(), py::float_(s[2]).cast<double>()};
}

py::tuple tup(const V3& v) { return py::make_tuple(v[0], v[1], v[2]); }

template <typename T>
std::optional<T> opt(py::object o) {
    if (o.is_none()) return std::nullopt;
    return o.cast<T>();
}

std::optional<bool> opt_bool(py::object o) {
    if (o.is_none()) return std::nullopt;
    return static_cast<bool>(py::bool_(o));       // truthiness, as the Python's `if armed:` reads it
}

py::object from_value(const aigplog::Value& v) {
    switch (v.index()) {
        case 1: return py::bool_(std::get<bool>(v));
        case 2: return py::int_(std::get<int64_t>(v));
        case 3: return py::float_(std::get<double>(v));
        case 4: return py::str(std::get<std::string>(v));
        default: return py::none();
    }
}

template <typename T>
T get(const py::dict& d, const char* key) {
    return d[key].cast<T>();
}

// The host: the Python object's `_h_<name>` methods.
class PyHost : public Host {
   public:
    explicit PyHost(py::object self) : self_(std::move(self)) {}
    py::object call(const char* name) { return self_.attr(name)(); }
    template <typename... A>
    py::object call(const char* name, A&&... a) { return self_.attr(name)(std::forward<A>(a)...); }
    // a call made inside a PREFLIGHT check: a Python Exception there is the check's failure
    // (StartSequence.check's `except Exception`), anything else (KeyboardInterrupt) goes on up
    template <typename... A>
    py::object checked(const char* name, A&&... a) {
        try {
            return self_.attr(name)(std::forward<A>(a)...);
        } catch (py::error_already_set& e) {
            if (!e.matches(PyExc_Exception)) throw;
            std::string type = py::str(e.type().attr("__name__"));
            std::string what = py::str(e.value());
            throw HostError(type, what);
        }
    }

    double mono() override { return call("_h_mono").cast<double>(); }
    void event(const std::string& kind, const std::string& detail) override { call("_h_event", kind, detail); }
    void publish(const std::string& topic, const std::vector<std::string>& fields, std::vector<aigplog::Value> values,
                 double t) override {
        py::tuple f(fields.size()), v(values.size());
        for (size_t k = 0; k < fields.size(); ++k) f[k] = py::str(fields[k]);
        for (size_t k = 0; k < values.size(); ++k) v[k] = from_value(values[k]);
        call("_h_publish", topic, f, v, t);
    }
    bool stop_requested() override { return static_cast<bool>(py::bool_(call("_h_stop_requested"))); }
    std::optional<std::string> key() override { return opt<std::string>(call("_h_key")); }
    void phase_changed(const std::string& phase) override { call("_h_phase_changed", phase); }
    void open_run(const std::string& name) override { call("_h_open_run", name); }
    void close_run() override { call("_h_close_run"); }
    void camera_poll_bus() override { call("_h_camera_poll_bus"); }
    void sleep(double seconds) override { call("_h_sleep", seconds); }
    void begin_flight() override { call("_h_begin_flight"); }
    void control_begin() override { call("_h_control_begin"); }
    void control_end() override { call("_h_control_end"); }
    void beat(double now) override { call("_h_beat", now); }

    std::optional<StatusRec> status() override {
        py::object o = call("_h_status");
        if (o.is_none()) return std::nullopt;
        py::dict d = o;
        StatusRec s;
        s.armed = get<bool>(d, "armed");
        s.baro = get<bool>(d, "baro");
        s.pid_profile = get<long>(d, "pid_profile");
        s.arming_disable_reasons = get<std::vector<std::string>>(d, "reasons");
        return s;
    }
    LinkStats link_stats() override {
        py::dict d = checked("_h_link_stats");
        LinkStats s;
        s.has_error = get<bool>(d, "has_error");
        s.error_text = get<std::string>(d, "error_text");
        s.ticks = get<long>(d, "ticks");
        s.timeouts = get<long>(d, "timeouts");
        s.status_age = opt<double>(d["status_age"]);
        return s;
    }
    bool angle_with_override() override { return static_cast<bool>(py::bool_(checked("_h_angle_with_override"))); }
    long n_boxes() override { return checked("_h_n_boxes").cast<long>(); }
    std::optional<std::pair<bool, std::string>> override_cfg() override {
        py::object o = checked("_h_override_cfg");
        if (o.is_none()) return std::nullopt;
        py::tuple t = o;
        return std::make_pair(static_cast<bool>(py::bool_(t[0])), py::str(t[1]).cast<std::string>());
    }
    std::optional<double> last_pub_age() override { return opt<double>(checked("_h_last_pub_age")); }
    double disk_free_gb() override { return checked("_h_disk_free_gb").cast<double>(); }
    std::string log_base_dir() override { return py::str(checked("_h_log_base_dir")).cast<std::string>(); }
    bool camera_running() override { return static_cast<bool>(py::bool_(checked("_h_camera_running"))); }
    long camera_frames() override { return checked("_h_camera_frames").cast<long>(); }
    double camera_fps() override { return checked("_h_camera_fps").cast<double>(); }
    void check_sleep(double seconds) override { checked("_h_sleep", seconds); }
    void new_estimator() override { call("_h_new_estimator"); }
    RestStats rest_window(double seconds) override {
        py::dict d = call("_h_rest_window", seconds);
        RestStats r;
        r.n = get<long>(d, "n");
        if (r.n > 0) {
            r.a_norm = get<double>(d, "a_norm");
            r.a_std = get<double>(d, "a_std");
            r.w_mean = v3(d["w_mean"]);
        }
        return r;
    }
    double imu_hz() override { return checked("_h_imu_hz").cast<double>(); }
    SeedResult seed() override {
        py::tuple t = call("_h_seed");
        return SeedResult{py::float_(t[0]).cast<double>(), opt<double>(t[1])};
    }
    std::pair<bool, std::string> native_status() override {
        py::tuple t = checked("_h_native_status");
        return {static_cast<bool>(py::bool_(t[0])), py::str(t[1]).cast<std::string>()};
    }
    std::pair<bool, std::string> cuda_status() override {
        py::tuple t = checked("_h_cuda_status");
        return {static_cast<bool>(py::bool_(t[0])), py::str(t[1]).cast<std::string>()};
    }

    std::optional<bool> armed() override { return opt_bool(call("_h_armed")); }
    std::optional<bool> override_on() override { return opt_bool(call("_h_override_on")); }
    std::optional<std::vector<std::string>> modes_active() override {
        return opt<std::vector<std::string>>(call("_h_modes_active"));
    }
    std::optional<std::pair<double, double>> attitude() override {
        return opt<std::pair<double, double>>(call("_h_attitude"));
    }
    std::optional<double> att_age(double now) override { return opt<double>(call("_h_att_age", now)); }
    std::optional<double> imu_age(double now) override { return opt<double>(call("_h_imu_age", now)); }
    std::optional<Battery> battery() override {
        py::object o = call("_h_battery");
        if (o.is_none()) return std::nullopt;
        auto p = o.cast<std::pair<double, double>>();
        return Battery{p.first, p.second};
    }
    std::optional<double> fc_throttle() override { return opt<double>(call("_h_fc_throttle")); }
    std::optional<std::string> poller_error() override { return opt<std::string>(call("_h_poller_error")); }
    std::pair<bool, std::string> rc_echo() override {
        py::tuple t = call("_h_rc_echo");
        return {static_cast<bool>(py::bool_(t[0])), py::str(t[1]).cast<std::string>()};
    }
    double alt_now() override { return call("_h_alt_now").cast<double>(); }
    void baro_reset() override { call("_h_baro_reset"); }
    bool tx_present() override { return static_cast<bool>(py::bool_(call("_h_tx_present"))); }
    std::optional<std::string> set_control(double r, double p, double y, double thr) override {
        return opt<std::string>(call("_h_set_control", r, p, y, thr));
    }
    void start_stall_guard() override { call("_h_start_stall_guard"); }

    Pose pose() override {
        py::tuple t = call("_h_pose");
        Pose ps;
        ps.p = v3(t[0]);
        ps.v = v3(t[1]);
        ps.eul = v3(t[2]);
        ps.sig_p = py::float_(t[3]).cast<double>();
        return ps;
    }
    std::pair<double, double> z_up() override {
        py::tuple t = call("_h_z_up");
        return {py::float_(t[0]).cast<double>(), py::float_(t[1]).cast<double>()};
    }
    std::optional<std::pair<double, double>> motion(double w) override {
        py::object o = call("_h_motion", w);
        if (o.is_none()) return std::nullopt;
        py::tuple t = o;
        return std::make_pair(py::float_(t[0]).cast<double>(), py::float_(t[1]).cast<double>());
    }
    void set_on_pad(bool on) override { call("_h_set_on_pad", on); }
    void set_throttle_cmd(double thr) override { call("_h_set_throttle_cmd", thr); }
    bool est_armed() override { return static_cast<bool>(py::bool_(call("_h_est_armed"))); }
    void est_set_armed() override { call("_h_est_set_armed"); }

    void poll_gate(double now) override { call("_h_poll_gate", now); }
    void start_gate(double now) override { call("_h_start_gate", now); }
    FusionState fusion(double now) override {
        py::dict d = call("_h_fusion", now);
        FusionState f;
        f.has_map = get<bool>(d, "has_map");
        f.has_anchor = get<bool>(d, "has_anchor");
        f.pitch_pending = get<bool>(d, "pitch_pending");
        f.pitch_t0 = get<double>(d, "pitch_t0");
        f.n_pitch_frames = get<long>(d, "n_pitch_frames");
        f.pitch_gate = get<std::string>(d, "pitch_gate");
        f.start_refused = get<std::string>(d, "start_refused");
        f.map_init_set = get<bool>(d, "map_init_set");
        f.map_t0 = get<double>(d, "map_t0");
        if (f.has_map) {
            f.map_lost_s = get<double>(d, "map_lost_s");
            f.map_n_accepted = get<long>(d, "map_n_accepted");
            f.map_n_offered = get<long>(d, "map_n_offered");
        }
        if (f.has_anchor) {
            f.anchor_latched = get<bool>(d, "anchor_latched");
            f.anchor_hold_mode = get<std::string>(d, "anchor_hold_mode");
            f.anchor_n_offered = get<long>(d, "anchor_n_offered");
            if (f.anchor_latched) f.anchor_p_L = v3(d["anchor_p_L"]);
        }
        return f;
    }
    void pitch_from_file() override { call("_h_pitch_from_file"); }
    void map_start_lost() override { call("_h_map_start_lost"); }

    std::array<double, 3> command(double now, double dt, double roll_deg, double pitch_deg, double z_up,
                                  double vz_up) override {
        py::tuple t = call("_h_command", now, dt, roll_deg, pitch_deg, z_up, vz_up);
        return {py::float_(t[0]).cast<double>(), py::float_(t[1]).cast<double>(), py::float_(t[2]).cast<double>()};
    }
    double level_throttle(double z_ref_up, double vz_ref_up, double z_up, double vz_up, double dt) override {
        return call("_h_level_throttle", z_ref_up, vz_ref_up, z_up, vz_up, dt).cast<double>();
    }
    bool has_hover() override { return static_cast<bool>(py::bool_(call("_h_has_hover"))); }
    bool has_tracker() override { return static_cast<bool>(py::bool_(call("_h_has_tracker"))); }
    void hover_here(const V3& p, const V3& eul) override { call("_h_hover_here", tup(p), tup(eul)); }
    void ff_zero() override { call("_h_ff_zero"); }
    void enter_takeoff(double now, double z_up) override { call("_h_enter_takeoff", now, z_up); }
    void enter_course() override { call("_h_enter_course"); }
    void enter_gate_hold(double now) override { call("_h_enter_gate_hold", now); }
    void enter_circle() override { call("_h_enter_circle"); }
    void enter_sysid() override { call("_h_enter_sysid"); }
    std::optional<CourseState> course_state() override {
        py::object o = call("_h_course_state");
        if (o.is_none()) return std::nullopt;
        py::dict d = o;
        CourseState c;
        c.done = get<bool>(d, "done");
        c.s = get<double>(d, "s");
        c.cross_track = get<double>(d, "cross_track");
        c.ref_z_up = get<double>(d, "ref_z_up");
        c.crossing = get<std::string>(d, "crossing");
        c.confidence = get<std::string>(d, "confidence");
        return c;
    }
    std::optional<HoldState> hold_state() override {
        py::object o = call("_h_hold_state");
        if (o.is_none()) return std::nullopt;
        py::tuple t = o;
        HoldState hs;
        hs.t0 = t[0].cast<double>();
        hs.s = t[1].cast<double>();
        hs.fix_t = t[2].cast<std::vector<double>>();
        return hs;
    }
    void enter_hold(double now, const V3& p, double z_up, const V3& eul, double lost) override {
        call("_h_enter_hold", now, tup(p), z_up, tup(eul), lost);
    }
    void leave_hold(double now, const V3& p, const V3& eul, long n_fixes) override {
        call("_h_leave_hold", now, tup(p), tup(eul), n_fixes);
    }
    std::optional<GateHoldState> gate_state() override {
        py::object o = call("_h_gate_state");
        if (o.is_none()) return std::nullopt;
        py::dict d = o;
        GateHoldState g;
        g.phase = get<std::string>(d, "phase");
        g.arrived = get<bool>(d, "arrived");
        g.settled = get<bool>(d, "settled");
        g.hold_err = get<double>(d, "hold_err");
        g.age = get<double>(d, "age");
        return g;
    }
    std::optional<TransitPlan> gate_begin_transit(double now) override {
        py::object o = call("_h_gate_begin_transit", now);
        if (o.is_none()) return std::nullopt;
        py::dict d = o;
        TransitPlan pl;
        auto pe = get<std::pair<double, double>>(d, "p_exit");
        auto pr = get<std::pair<double, double>>(d, "p_rehover");
        pl.p_exit = {pe.first, pe.second};
        pl.p_rehover = {pr.first, pr.second};
        pl.t_transit = get<double>(d, "t_transit");
        pl.t_turn = get<double>(d, "t_turn");
        pl.t_rehover = get<double>(d, "t_rehover");
        pl.yaw_rehover = get<double>(d, "yaw_rehover");
        pl.blind_s = get<double>(d, "blind_s");
        return pl;
    }
    CircleStep circle_step(double dt, const V3& p, const V3& v, double in_phase) override {
        py::tuple t = call("_h_circle_step", dt, tup(p), tup(v), in_phase);
        return CircleStep{static_cast<bool>(py::bool_(t[0])), py::float_(t[1]).cast<double>()};
    }
    SysidStep sysid_step(double in_phase) override {
        py::dict d = call("_h_sysid_step", in_phase);
        SysidStep s;
        s.segment = get<long>(d, "segment");
        s.n_segments = get<long>(d, "n_segments");
        s.done = get<bool>(d, "done");
        s.out = get<bool>(d, "out");
        auto pr = get<std::pair<double, double>>(d, "p_ref");
        s.p_ref = {pr.first, pr.second};
        s.duration = get<double>(d, "duration");
        return s;
    }

   private:
    py::object self_;
};

Config config(const py::dict& d) {
    Config c;
#define B(name) c.name = static_cast<bool>(py::bool_(d[#name]))
#define D(name) c.name = d[#name].cast<double>()
#define L(name) c.name = d[#name].cast<long>()
#define S(name) c.name = d[#name].cast<std::string>()
    B(dry_run); B(bench); B(no_override_check); B(no_start_pose_check); B(fake);
    S(law); S(fc_mode); S(gate_source); S(course_lost); S(circle_mode);
    B(gate_map_init_gate); B(sysid_arm);
    D(watch); D(loop_hz); D(preflight_every_s);
    S(mask_check); S(camera); S(native); S(native_cuda);
    L(pid_profile); L(cells_pinned);
    D(min_free_gb); D(min_imu_hz);
    B(hover_throttle_is_guess); B(pad_camera_height_check); B(pad_camera_height_ok);
    D(fence_margin_m); D(fence_back_m); D(fence_up_margin_m);
    D(idle_throttle); D(liftoff_throttle); D(hover_throttle); D(ramp_s); D(settle_rate);
    D(hover_v_ref); D(hover_v_tau_s); D(hover_v_exp);
    D(moved_dps); D(moved_mps2); D(level_tol_deg); D(engage_hold_s); D(pad_tol_m); D(gate_acquire_s);
    L(pad_pitch_frames); L(gate_latch_k);
    D(liftoff_m); D(liftoff_mps); D(hover_alt); D(climb_mps); D(descent_mps);
    D(takeoff_timeout_s); D(touchdown_m); D(hover_s); D(hover_timeout_s); D(land_timeout_s);
    c.hover_alt_steps = d["hover_alt_steps"].cast<std::vector<double>>();
    D(hover_step_s); D(stop_delay_s);
    D(gate_hold_m); D(gate_hold_s); D(gate_transit_m); D(gate_transit_mps); D(gate_turn_deg);
    D(gate_rehover_s); D(gate_settle_timeout_s); D(gate_timeout_s);
    D(circle_radius); D(circle_timeout_x);
    D(course_lost_after_s); D(course_lost_max_s); D(course_lost_land_s); D(course_timeout_s);
    L(course_lost_resume_k);
    D(max_tilt_deg); D(max_tilt_persist_s); D(stall_s); D(max_flight_s); D(min_cell_v);
    D(fence_up); D(fence_xy); D(ceiling_margin_m); D(sigma_p_max); D(course_corridor_m);
    D(v_cap); D(v_cap_factor); D(course_cruise); D(v_cap_s);
#undef B
#undef D
#undef L
#undef S
    if (!d["fence_box"].is_none()) {
        auto v = d["fence_box"].cast<std::vector<double>>();
        if (v.size() != 5) throw py::value_error("fence_box: five numbers (n0, n1, e0, e1, up)");
        c.fence_box = std::array<double, 5>{v[0], v[1], v[2], v[3], v[4]};
    }
    c.text = d["text"].cast<std::map<std::string, std::string>>();
    return c;
}

struct Holder {                        // the core with its host, which holds the Python object
    std::unique_ptr<PyHost> host;
    std::unique_ptr<SequencerCore> core;
};

}  // namespace

PYBIND11_MODULE(_sequencer_native, m) {
    m.doc() = "The sequencer in C++ (native/sequencer): the control tick, the phase machine, the watchdogs. "
              "Stage 6 of the C++ port.";

#define RW(name) def_property(#name, [](Holder& h) { return h.core->name; }, \
                              [](Holder& h, decltype(SequencerCore::name) v) { h.core->name = std::move(v); })
    py::class_<Holder>(m, "SequencerCore")
        .def(py::init([](const py::dict& cfg, py::object host) {
                 Holder h;
                 h.host = std::make_unique<PyHost>(std::move(host));
                 h.core = std::make_unique<SequencerCore>(config(cfg), h.host.get());
                 return h;
             }),
             py::arg("cfg"), py::arg("host"))
        .RW(phase).RW(t_phase).RW(killed).RW(engaged).RW(handback).RW(land_reason).RW(end_reason).RW(thr)
        .RW(warned).RW(cells).RW(have_baro).RW(alt0).RW(ramp_hold).RW(v_over_since).RW(tilt_over_since).RW(u_hover).RW(v_bat_f)
        .RW(v_bat_t).RW(loaded_t).RW(z_ref_up).RW(step_i).RW(step_t).RW(hover_vz).RW(t_flying).RW(t_armed)
        .RW(t_disarmed).RW(touch_t).RW(lowthr_t).RW(still_t).RW(engage_t).RW(override_seen_off).RW(loop_n)
        .RW(circle_done).RW(sysid_done).RW(gate_done).RW(sysid_seg).RW(t_gate_hold).RW(t_gate_rehover)
        .def("reset_flight", [](Holder& h) { h.core->reset_flight(); })
        // the ready verdict: (name, hard, ok, detail, the Python's ok was a numpy bool)
        .def_property(
            "verdict",
            [](Holder& h) {
                py::list out;
                for (const Verdict& v : h.core->verdict) out.append(py::make_tuple(v.name, v.hard, v.ok, v.detail, v.ok_numpy));
                return out;
            },
            [](Holder& h, const py::list& l) {
                h.core->verdict.clear();
                for (py::handle it : l) {
                    py::tuple t = py::reinterpret_borrow<py::tuple>(it);
                    h.core->verdict.push_back(Verdict{py::str(t[0]).cast<std::string>(), static_cast<bool>(py::bool_(t[1])),
                                                      static_cast<bool>(py::bool_(t[2])), py::str(t[3]).cast<std::string>(),
                                                      false});
                }
            })
        .def("preflight_pass", [](Holder& h, bool armed) { return h.core->preflight_pass(armed); }, py::arg("armed") = false)
        .def("flight", [](Holder& h) { return h.core->flight(); })
        .def("control", [](Holder& h) { return h.core->control(); })
        .def("manual", [](Holder& h) { h.core->manual(); })
        .def("set_phase", [](Holder& h, const std::string& phase, const std::string& reason) { h.core->set_phase(phase, reason); },
             py::arg("phase"), py::arg("reason") = "")
        .def("warn_once", [](Holder& h, const std::string& key, const std::string& msg) { h.core->warn_once(key, msg); })
        .def("kill", [](Holder& h, const std::string& reason) { h.core->kill(reason); })
        .def("request_land", [](Holder& h, const std::string& reason) { h.core->request_land(reason); })
        .def("cut", [](Holder& h, const std::string& reason) { h.core->cut(reason); })
        .def("banner", [](Holder& h, const std::string& kind, const std::vector<std::string>& lines) { h.core->banner(kind, lines); })
        .def("hover_throttle_now", [](Holder& h, double now) { return h.core->hover_throttle_now(now); })
        .def("vz_ref", [](Holder& h) { return h.core->vz_ref(); })
        .def("hover_ref", [](Holder& h, double now, double dt) { return h.core->hover_ref(now, dt); })
        .def("v_cap", [](Holder& h) { return h.core->v_cap(); })
        .def("v_cap_exceeded",
             [](Holder& h, double speed, double now) -> py::object {
                 auto o = h.core->v_cap_exceeded(speed, now);
                 if (!o) return py::none();
                 return py::make_tuple(o->speed, o->cap, o->held);
             })
        .def("tilt_exceeded",
             [](Holder& h, std::optional<double> tilt, double now, bool stale) -> py::object {
                 auto o = h.core->tilt_exceeded(tilt, now, stale);
                 if (!o) return py::none();
                 return py::make_tuple(o->speed, o->held);
             }, py::arg("tilt"), py::arg("now"), py::arg("stale") = false)
        // one pass of the control loop's body; True: back to PREFLIGHT
        .def("tick", [](Holder& h, double now, double dt) { return h.core->tick(now, dt) == SequencerCore::Tick::PREFLIGHT; });
#undef RW

    auto names = [](const char* const* set) {
        py::list l;
        for (; *set != nullptr; ++set) l.append(*set);
        return py::tuple(l);
    };
    m.attr("ENGAGED") = names(ENGAGED);
    m.attr("AIRBORNE") = names(AIRBORNE);
    m.attr("STREAMING") = names(STREAMING);
}
