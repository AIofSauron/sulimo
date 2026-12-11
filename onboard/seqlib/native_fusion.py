"""The vision fusion's glue in C++ (native/eskf/fusion_host.cpp, _eskf15_native.FusionHost): what
StartSequence did around the map fusion each control tick -- the pad's camera-pitch measurement,
the start pose from gate 1 and its check, the offer, the `mapgate` and `assoc` records, the
`reloc` and `map_fixes` events, the lost-fix landing rule -- as the one class the ROS estimator
node owns (docs/architecture/cpp-port-and-ros2.md, R1).

The flight in this process still runs StartSequence's own glue. This module is how the C++ glue
is HELD to it: `shadow(Base)` returns a sequence class that flies as `Base` does and, beside it,
keeps a second estimator and map fusion (the C++ ones, fed the same IMU samples, FC attitudes
and frames of sightings) driven through a `FusionHost`. After every tick's fusion the two are
compared bit for bit: every record's values, every event's text, the landing asked for, the
pad's state, and the two filters' whole state (p, v, q, the biases, P).
onboard/test_fusion_native.py flies the fake scenarios and the recorded 0185 that way.

`config(a)` is the glue's typed configuration from the resolved options.
"""
import copy
import math
import sys

import numpy as np

import _eskf15_native as _n

from seqlib.clock import mono
from seqlib.core_cfg import fusion as config
from seqlib.map_noise import map_gates, map_kwargs, map_noise

TICKS = [0]            # ticks the twin has been compared on, this process
FRAMES = [0]           # frames of sightings it fused

EVENT_KINDS = ("map_init", "start_pose", "camera_pitch", "WARN", "FAIL", "reloc", "map_fixes")


def _same(a, b):
    if isinstance(a, (float, np.floating)) and isinstance(b, (float, np.floating)):
        return a == b or (a != a and b != b)
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray) or isinstance(a, (tuple, list)) or isinstance(b, (tuple, list)):
        a, b = list(a), list(b)
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


class _NullLog:
    def pub(self, *a, **k):
        pass

    def event(self, *a, **k):
        pass


def shadow(Base):
    """`Base` (the C++ sequencer's host class) flying as it does, with a second C++ estimator and
    map fusion behind a FusionHost driven beside it and compared."""

    class Shadow(Base):
        _est2 = None
        _fh = None
        _mf2 = None
        _stats2 = None
        _twin_frames = None
        _in_poll = False
        _land = None

        # ---- the twin estimator: the same samples, the same calls ----------------------------
        def _make_est2(self):
            a = self.a
            if getattr(a, "native_est", "off") != "on":
                raise SystemExit("the fusion's twin needs the C++ estimator: --native eskf --native-est on")
            if self._est2 is not None:
                self._est2.close()
            # start_sequence's own module (it may be __main__): ImuAxes lives beside StartSequence
            mod = sys.modules[next(c for c in type(self).__mro__ if c.__name__ == "StartSequence").__module__]
            self._est2 = self._estimator_class()(mod.ImuAxes(a.imu_axes), math.radians(a.spawn_yaw_deg), _NullLog(),
                                                 accel_scale=a.accel_scale, sigma_wb0=a.sigma_wb0)
            self._fh = None

        def _begin_flight(self):
            super()._begin_flight()
            self._make_est2()

        def _h_new_estimator(self):
            super()._h_new_estimator()
            self._make_est2()

        def _on_imu(self, t, acc, gyr):
            super()._on_imu(t, acc, gyr)
            if self._est2 is not None and self.est is not None:
                self._est2.on_imu(t, acc, gyr)

        def _on_att(self, t, roll_deg, pitch_deg):
            super()._on_att(t, roll_deg, pitch_deg)
            if self._est2 is not None and self.est is not None:
                self._est2.on_attitude(t, roll_deg, pitch_deg)

        def _h_rest_window(self, seconds):
            with self._est2.lock:
                self._est2._c.rest_begin()
            res = super()._h_rest_window(seconds)
            with self._est2.lock:
                self._stats2 = self._est2._c.rest_end()
            assert self._stats2["n"] == self._rest_stats["n"], ("rest window", self._stats2["n"], self._rest_stats["n"])
            return res

        def _h_seed(self):
            res = super()._h_seed()
            r2 = self._est2.seed(self._stats2, math.radians(self.a.spawn_yaw_deg))
            assert _same(float(res[0]), float(r2)), ("seed", res, r2)
            self._filters_equal("seed")
            return res

        def _h_set_on_pad(self, on):
            super()._h_set_on_pad(on)
            self._est2.on_pad = on

        def _h_est_set_armed(self):
            super()._h_est_set_armed()
            self._est2.set_armed()

        def enter_takeoff(self, now, z_up):
            super().enter_takeoff(now, z_up)
            if self._est2.n_pad_zupt:
                self._est2.on_pad = False

        def _filters_equal(self, where):
            with self.est.lock:
                a = [np.array(getattr(self.est.e, k), float) for k in ("p", "v", "q", "ab", "wb", "P")]
            with self._est2.lock:
                b = [np.array(getattr(self._est2.e, k), float) for k in ("p", "v", "q", "ab", "wb", "P")]
            for k, x, y in zip(("p", "v", "q", "ab", "wb", "P"), a, b):
                assert np.array_equal(x, y), (where, "the filters differ in", k, float(np.abs(x - y).max()))

        # ---- the fusion ------------------------------------------------------------------------
        def start_map(self, now):
            super().start_map(now)
            a = self.a
            self._mf2 = type(self.mapfuse)(map_gates(a), noise=map_noise(a), lost_sigma_m=a.gate_map_lost_sigma, tau_c=a.gate_map_tau_c,
                                           snap=(a.gate_map_reloc == "snap"), sigma_p0=0.5, normal_max_range_m=6.0,
                                           bearing_range_ratio=a.gate_map_bearing_range_ratio, **map_kwargs(a))
            self._fh = _n.FusionHost(config(a), self._mf2._c, self._est2.e)
            self._fh.set_clock(mono)
            self._fh.start(now)
            src = self.gate_source
            if src is not None and not getattr(src, "_twin_tee", False):
                poll = src.poll

                def tee(now_, est_):
                    frames = poll(now_, est_)
                    self._twin_frames = copy.deepcopy(frames)      # before the flight's own fusion touches them
                    return frames
                src.poll = tee
                src._twin_tee = True
            self._state_equal("start_map")

        def request_land(self, reason):
            if self._in_poll:
                self._land = reason
            super().request_land(reason)

        def _poll_map(self, now):
            if self._fh is None:
                return super()._poll_map(now)
            phase0 = self.phase
            self._records.clear()
            self._events.clear()
            self._twin_frames, self._land, self._in_poll = None, None, True
            try:
                super()._poll_map(now)
            finally:
                self._in_poll = False
            recs = [r for r in self._records if r[0] in ("mapgate", "mapstate", "assoc")]
            evs = [e for e in self._events if e[0] in EVENT_KINDS]
            frames = self._twin_frames or []
            src = self.gate_source
            with self._est2.lock:
                out = self._fh.poll(list(frames), now, phase0, self._loop_n, getattr(src, "n_frames", -1),
                                    getattr(src, "ms_last", float("nan")))
            assert len(recs) == len(out["records"]), ("records", now, len(recs), len(out["records"]))
            for (topic, vals), (t2, v2) in zip(recs, out["records"]):
                assert topic == t2, (topic, t2)
                assert len(vals) == len(v2), (topic, len(vals), len(v2))
                for k, (x, y) in enumerate(zip(vals, v2)):
                    assert type(x) is type(y) or (isinstance(x, float) and isinstance(y, float)), (topic, k, x, y)
                    assert _same(x, y), (topic, k, now, x, y)
            assert evs == [tuple(e) for e in out["events"]], (now, evs, out["events"])
            assert self._land == out["land"], (now, self._land, out["land"])
            fixes = [(v[2], v[6]) for t, v in recs if t == "mapgate" and v[3] == 1 and v[4] == 0]
            assert _same(fixes, [tuple(f) for f in out["fixes"]]), (now, fixes, out["fixes"])
            self._state_equal("poll")
            self._filters_equal("poll")
            TICKS[0] += 1
            FRAMES[0] += len(frames)

        def _h_map_start_lost(self):
            self._events.clear()
            super()._h_map_start_lost()
            evs = [e for e in self._events if e[0] == "map_init"]
            with self._est2.lock:
                ev = self._fh.start_lost() if self._fh is not None else None
            assert evs == ([tuple(ev)] if ev else []), (evs, ev)
            self._state_equal("start_lost")
            self._filters_equal("start_lost")

        def _h_pitch_from_file(self):
            super()._h_pitch_from_file()
            self._fh.pitch_from_file()

        def _state_equal(self, where):
            st = self._fh.state()
            mine = dict(pitch=self._pitch, n_pitch_frames=len(self._pitch_ds), pitch_t0=self._pitch_t0,
                        pitch_gate=self._pitch_gate, start_refused=self._start_refused or "",
                        map_init_set=self._map_init is not None, map_t0=self._map_t0, land_asked=self._gate_land_asked,
                        pad_pitch=self.pad_pitch)
            for k in mine:
                a, b = mine[k], st[k]
                if k == "pad_pitch" and a is not None and b is not None:
                    assert list(a) == list(b) and all(_same(a[j], b[j]) for j in a), (where, k, a, b)
                else:
                    assert _same(a, b), (where, k, a, b)

        def close_session(self):
            super().close_session()
            if self._est2 is not None:
                self._est2.close()

        # ---- every record and event the flight logs, kept for the comparison ------------------
        def open_session(self):
            self._records, self._events = [], []
            _session = super().open_session

            # the log exists only once open_session has made it: tap it at its first use
            def tap():
                log = self.log
                pub, event = log.pub, log.event

                def tap_pub(topic, fields, values, t=None):
                    self._records.append((topic, tuple(values)))
                    if len(self._records) > 4096:
                        del self._records[:2048]
                    return pub(topic, fields, values, t)

                def tap_event(kind, detail=""):
                    self._events.append((str(kind), str(detail)))
                    if len(self._events) > 4096:
                        del self._events[:2048]
                    return event(kind, detail)
                log.pub, log.event = tap_pub, tap_event
            res = _session()
            tap()
            return res

    Shadow.__qualname__ = "Shadow"
    return Shadow
