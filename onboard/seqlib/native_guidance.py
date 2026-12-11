"""The laws' glue in C++ (native/control/guidance.cpp, _control_native.Guidance): what
StartSequence did around the control laws each tick -- which law flies, its throttle and sticks
for the FC's mode, its record, the lost-track hold, the entries into COURSE, CIRCLE and SYSID --
as the one class the ROS guidance node owns (docs/architecture/cpp-port-and-ros2.md, R1).

The flight in this process still runs StartSequence's own glue (the host of the C++ sequencer,
seqlib.native_seq). This module is how the C++ glue is HELD to it: `shadow(Base)` returns a
sequence class that flies as `Base` does and, beside it, drives a `Guidance` with a second set
of laws through the same calls, comparing after every one -- the sticks, the throttle, each
record's values, each event's text, the laws' state -- bit for bit. A difference raises
AssertionError and ends the flight. onboard/test_guidance_native.py flies the fake scenarios and
the recorded 0185 that way.

`config(a)` is the glue's typed configuration from the resolved options.
"""
import math

import numpy as np

import _control_native as _n

from seqlib import native_ctl
from seqlib.core_cfg import guidance as config

TICKS = [0]            # ticks the twin has been compared on, this process


def _same(a, b):
    if isinstance(a, (float, np.floating)) and isinstance(b, (float, np.floating)):
        return a == b or (a != a and b != b)
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray) or isinstance(a, (tuple, list)) or isinstance(b, (tuple, list)):
        a, b = list(a), list(b)
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


class _Tee:
    """The flying tracker with the fixes the fusion hands it copied to the twin."""

    def __init__(self, real, seq):
        object.__setattr__(self, "_real", real)
        object.__setattr__(self, "_seq", seq)
        object.__setattr__(self, "_label", None)

    def __getattr__(self, k):
        return getattr(self._real, k)

    def __setattr__(self, k, v):
        setattr(self._real, k, v)

    def note_fix(self, label):
        self._real.note_fix(label)

    def note_sighting(self, label, range_m):
        self._real.note_sighting(label, range_m)
        # _poll_map: note_fix, the hold's fix time, note_sighting -- one accepted ranged fix
        self._seq._g.note_fix(str(label), None if range_m is None else float(range_m), self._seq._tick_t)
        self._seq._twin_check("note_fix")


def shadow(Base):
    """`Base` (the C++ sequencer's host class, seqlib.native_seq.make_class(StartSequence)) flying
    as it does, with a C++ Guidance and its own laws driven beside it and compared."""

    class Shadow(Base):
        _g = None

        # ---- what the twin is told -----------------------------------------------------
        def _fc(self):
            att = self.poller.last.get("attitude")
            return None if att is None else (att[1]["roll_deg"], att[1]["pitch_deg"], att[1]["yaw_deg"])

        def _begin_flight(self):
            super()._begin_flight()
            a = self.a
            if self._g is None:
                self._g = _n.Guidance(config(a), native_ctl.flight_law_cfg(a, self.rates))
            self._g.begin_flight()
            if self.hover is not None and not self._g.has_hover():
                import hover_controller as hc
                twin = native_ctl.NativeHoverController(hc.HoverGains.from_args(a), self.hover.plant.curves, a.stick_signs, a.hold)
                self._g.set_hover(twin._c)
            self._twin_check("begin_flight")

        def enter_takeoff(self, now, z_up):
            thr = self.thr
            p, _v, eul, _ = self.est.pose()
            super().enter_takeoff(now, z_up)
            self._g.enter_takeoff(thr, p, eul, self._fc())
            self._twin_check("enter_takeoff")

        def _h_hover_here(self, p, eul):
            thr = self.thr
            super()._h_hover_here(p, eul)
            self._g.hover_here(thr, p, eul, self._fc())
            self._twin_check("hover_here")

        def _h_ff_zero(self):
            super()._h_ff_zero()
            self._g.ff_zero()

        def _h_level_throttle(self, z_ref_up, vz_ref_up, z_up, vz_up, dt):
            thr = super()._h_level_throttle(z_ref_up, vz_ref_up, z_up, vz_up, dt)
            twin = self._g.level_throttle(z_ref_up, vz_ref_up, z_up, vz_up, dt)
            assert _same(float(thr), twin), ("level_throttle", thr, twin)
            self._twin_check("level_throttle")
            return thr

        def enter_course(self):
            p, _v, eul, _ = self.est.pose()
            super().enter_course()
            twin = native_ctl.NativeGeometricTracker(
                self.course, self.tracker.g,
                progress=self.course.progress(rule=self.a.course_progress, pass_time_s=self.a.course_progress_pass_time_s))
            if self.yaw_plan is not None:
                twin.set_yaw_plan(self.yaw_plan)
            self._g.enter_course(twin._c, p, eul, self._fc(), self.u_hover)
            self.tracker = _Tee(self.tracker, self)
            self._twin_check("enter_course")

        def _enter_hold(self, now, p, z_up, eul, st, lost):
            thr = self.thr
            with self.est.lock:
                sig_h = math.hypot(*np.sqrt(np.diag(self.est.e.P)[:2]))
            self._events.clear()
            n0 = 0
            super()._enter_hold(now, p, z_up, eul, st, lost)
            ev = self._g.enter_hold(now, p, z_up, eul, self._fc(), lost, sig_h, thr, self.u_hover)
            assert [tuple(ev)] == self._events[n0:], (ev, self._events[n0:])
            self._twin_check("enter_hold")

        def _leave_hold(self, now, p, eul, n_fixes):
            self._events.clear()
            n0 = 0
            super()._leave_hold(now, p, eul, n_fixes)
            ev = self._g.leave_hold(now, p, eul, self._fc(), int(n_fixes))
            assert [tuple(ev)] == self._events[n0:], (ev, self._events[n0:])
            self._twin_check("leave_hold")

        def enter_circle(self):
            super().enter_circle()
            if self.phase == "CIRCLE":
                self._g.set_circle(native_ctl.make_circle(self.a, self._g_hover()[0], self._g_hover()[1])._c)

        def _h_circle_step(self, dt, p, v, in_phase):
            res = super()._h_circle_step(dt, p, v, in_phase)
            twin = self._g.circle_step(dt, p, v, in_phase)
            assert _same(res, twin), ("circle_step", res, twin)
            self._twin_check("circle_step")
            return res

        def enter_sysid(self):
            super().enter_sysid()
            a = self.a
            hp, hy = self._g_hover()
            self._g.set_sysid(native_ctl.NativeStepReference(hp, hy, a.sysid_step_m, a.sysid_arm, a.sysid_hold_s,
                                                             a.sysid_reps)._c)

        def _h_sysid_step(self, in_phase):
            res = super()._h_sysid_step(in_phase)
            twin = self._g.sysid_step(in_phase)
            assert all(_same(res[k], twin[k]) for k in res), ("sysid_step", res, twin)
            self._twin_check("sysid_step")
            return res

        def _g_hover(self):
            st = self._g.state()["hover"]
            return np.array(st[0]), st[1]

        # ---- the tick ---------------------------------------------------------------------
        def command(self, now, dt, roll_deg, pitch_deg, z_up, vz_up):
            if self.phase == "GATE_HOLD" and self.gate is not None:
                raise AssertionError("the twin does not fly GATE_HOLD (the anchor is Python)")
            p, v, eul, _ = self.est.pose()
            with self.est.lock:
                w = self.est.e.w_body.copy()
            raw = self.poller.last.get("altitude")
            tin = dict(phase=self.phase, now=now, dt=dt, t_phase=self.t_phase, roll_deg=roll_deg, pitch_deg=pitch_deg,
                       z_up=z_up, vz_up=vz_up, z_ref_up=self.z_ref_up, vz_ref=self.vz_ref(), u_hover=self.u_hover,
                       thr=self.thr, p=p, v=v, eul=eul, w_body=w, fc_att=self._fc(),
                       baro_alt_m=None if raw is None else raw[1]["alt_m"], alt0=self.alt0)
            self._records.clear()
            self._events.clear()
            n_rec = n_ev = 0
            had_tracker = self.tracker is not None
            sticks = super().command(now, dt, roll_deg, pitch_deg, z_up, vz_up)
            recs = [r for r in self._records[n_rec:] if r[0] in ("alt", "hover", "course")]
            evs = [e for e in self._events[n_ev:] if e[0] == "yaw_gate"]
            try:
                out = self._g.command(tin)
            except RuntimeError as exc:
                # the course law raised: the Python's net has logged it, asked for the landing
                # (hover_here above) and dropped its tracker; the twin does the same and flies on
                assert had_tracker and self.tracker is None, f"only the twin raised: {exc!r}"
                self._g.drop_tracker()
                tin.update(phase=self.phase, vz_ref=self.vz_ref(), z_ref_up=self.z_ref_up)
                out = self._g.command(tin)
            assert _same(tuple(sticks), out["sticks"]), ("sticks", self.phase, now, tuple(sticks), out["sticks"])
            assert _same(float(self.thr), out["thr"]), ("thr", self.phase, now, self.thr, out["thr"])
            assert len(recs) == len(out["records"]), ("records", self.phase, now, [r[0] for r in recs], out["records"])
            for (topic, vals), (t2, v2) in zip(recs, out["records"]):
                assert topic == t2, (topic, t2)
                for k, (x, y) in enumerate(zip(vals, v2)):
                    assert type(x) is type(y) or (isinstance(x, float) and isinstance(y, float)), (topic, k, x, y)
                    assert _same(x, y), (topic, k, self.phase, now, x, y)
                assert len(vals) == len(v2), (topic, len(vals), len(v2))
            assert evs == [tuple(e) for e in out["events"]], (evs, out["events"])
            self._twin_check("command")
            TICKS[0] += 1
            return sticks

        # ---- the laws' state, compared after every call -------------------------------------
        def _twin_check(self, where):
            st = self._g.state()
            law = self.law
            mine = (law.thr_prev, law.alt_i, law.lifted, law.i_active)
            assert _same(mine, st["law"]), (where, "law", mine, st["law"])
            if self.hover is not None:
                h = self.hover
                mine = (h.p_ref, h.yaw_ref, h.pos_int, h.alt_int, h.att_ref, h.w_cmd, h.thr_prev)
                assert _same(mine, st["hover"]), (where, "hover", mine, st["hover"])
            assert ("tracker" in st) == (self.tracker is not None), (where, "tracker", self.tracker)
            if self.tracker is not None:
                t = self.tracker
                pr = t.progress
                mine = (t.s, t.v_cmd, t.t, t.a_int, t.w_cmd, t.done, pr.s, pr.k)
                assert _same(mine, st["tracker"]), (where, "tracker", mine, st["tracker"])
            assert _same((self.ff[0], self.ff[1]), st["ff"]), (where, "ff", self.ff, st["ff"])
            assert ("hold" in st) == (self._hold is not None), (where, "hold")
            if self._hold is not None:
                h = self._hold
                mine = (h["t0"], h["s"], h["yaw0"], h["dir"], h["fix_t"])
                assert _same(mine, st["hold"]), (where, "hold", mine, st["hold"])

        # ---- every record and event the flight logs, kept for the comparison ------------------
        def open_session(self):
            self._records, self._events = [], []
            res = super().open_session()
            log = self.log
            pub, event = log.pub, log.event

            def tap_pub(topic, fields, values, t=None):
                self._records.append((topic, tuple(values)))
                return pub(topic, fields, values, t)

            def tap_event(kind, detail=""):
                self._events.append((str(kind), str(detail)))
                return event(kind, detail)
            log.pub, log.event = tap_pub, tap_event
            return res

    Shadow.__qualname__ = "Shadow"
    return Shadow
