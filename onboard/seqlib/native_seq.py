"""The sequencer in C++ (native/sequencer, _sequencer_native.SequencerCore): stage 6 of the C++
port (docs/architecture/cpp-port-and-ros2.md). start_sequence --native-seq on flies it.

StartSequence was the god object (hard spot 4 of the design): one class held the sequencer's
state and the FC link's, the estimator's, the fusion's and the laws' glue. Stage 6 takes the
sequencer out of it:

  * in C++: the control tick (the inputs, the keyboard, the session and the pilot, the watchdogs,
    the phase logic of every phase, the output and the `cmd` record), set_phase, kill,
    request_land, cut, warn_once, the altitude profile (hover_ref, vz_ref), the hover throttle at
    the battery's voltage, the speed cap, the dry run's fence report, and the state all of that
    owns (phase, thr, z_ref_up, the timers and latches of _reset_flight); and, since step 6b,
    PREFLIGHT's verdict, the flight loop (flight), the manual flight and the control loop with
    its timing (control);
  * here: StartSequence as the HOST. The C++ asks it the questions the sequencer asks of the other
    modules -- the `_h_*` methods below, each one a few lines over what the flown class already
    has -- and tells it what to enter (takeoff, course, the gate hold, the circle, the run).

`make_class(StartSequence)` returns the subclass start_sequence.main builds. The sequencer's
fields are properties onto the core, so the host's own methods (command, _poll_map, enter_course,
close_run, ...) read and write `self.phase`, `self.thr`, `self.z_ref_up` as before and reach the
C++ state; nothing of theirs is changed.

Every event's text is written by the C++ as the Python wrote it. Options the Python interpolated
without a format (`{a.max_tilt_deg}`) are handed over as text (`config`'s "text"), since their
text depends on the option's Python type.

Held to StartSequence by onboard/test_seq_native.py and, with everything else, to the regression
baseline by tools/replay/run.py check --native-seq.
"""
import math
import os
import sys
import time

import numpy as np

import _sequencer_native as _n

from seqlib.clock import mono
from seqlib.consts import SENSOR_BARO, STATE_FILE
from seqlib.core_cfg import sequencer as config
from seqlib.link import angle_with_override

# the sequencer's fields: the Python name -> the core's
FIELDS = {
    "phase": "phase", "t_phase": "t_phase", "killed": "killed", "engaged": "engaged", "handback": "handback",
    "land_reason": "land_reason", "end_reason": "end_reason", "thr": "thr", "warned": "warned", "cells": "cells",
    "have_baro": "have_baro", "alt0": "alt0", "_ramp_hold": "ramp_hold", "_v_over_since": "v_over_since",
    "_tilt_over_since": "tilt_over_since",
    "u_hover": "u_hover", "v_bat_f": "v_bat_f", "_v_bat_t": "v_bat_t", "_loaded_t": "loaded_t",
    "z_ref_up": "z_ref_up", "_step_i": "step_i", "_step_t": "step_t", "_hover_vz": "hover_vz",
    "t_flying": "t_flying", "t_armed": "t_armed", "t_disarmed": "t_disarmed", "_touch_t": "touch_t",
    "_lowthr_t": "lowthr_t", "_still_t": "still_t", "_engage_t": "engage_t",
    "_override_seen_off": "override_seen_off", "_loop_n": "loop_n", "circle_done": "circle_done",
    "sysid_done": "sysid_done", "gate_done": "gate_done", "_sysid_seg": "sysid_seg",
    "t_gate_hold": "t_gate_hold", "t_gate_rehover": "t_gate_rehover",
}


def _field(core_name):
    return property(lambda self: getattr(self.core, core_name),
                    lambda self, v: setattr(self.core, core_name, v))


def _arr(x):
    return np.array(x, float)


def make_class(Base):
    """`Base` (start_sequence.StartSequence) with the sequencer in C++."""

    class NativeStartSequence(Base):

        def __init__(self, a):
            # the core first: Base.__init__ writes the sequencer's fields (through the properties)
            self._keys = self._keys_cm = None
            self._rest_stats = None
            self.core = _n.SequencerCore(config(a), self)
            super().__init__(a)

        # ---- the phase machine and the references: the core's ---------------------------
        def set_phase(self, phase, reason=""):
            self.core.set_phase(phase, reason)

        def warn_once(self, key, msg):
            self.core.warn_once(key, msg)

        def kill(self, reason):
            self.core.kill(reason)

        def request_land(self, reason):
            self.core.request_land(reason)

        def cut(self, reason):
            self.core.cut(reason)

        def hover_throttle_now(self, now):
            return self.core.hover_throttle_now(now)

        def vz_ref(self):
            return self.core.vz_ref()

        def hover_ref(self, now, dt):
            return self.core.hover_ref(now, dt)

        def v_cap(self):
            return self.core.v_cap()

        def v_cap_exceeded(self, speed, now):
            return self.core.v_cap_exceeded(float(speed), now)

        def tilt_exceeded(self, tilt, now, stale=False):
            return self.core.tilt_exceeded(None if tilt is None else float(tilt), now, bool(stale))

        # ---- the flight: PREFLIGHT's verdict, the loop and the manual flight are the core's ----
        @property
        def verdict(self):
            # a check the Python decided with a numpy comparison keeps numpy's bool: meta.json
            # writes that one as text
            return [(n, hard, np.bool_(ok) if npb else ok, d) for n, hard, ok, d, npb in self.core.verdict]

        @verdict.setter
        def verdict(self, v):
            self.core.verdict = [tuple(x) for x in v]

        def preflight_pass(self, armed=False):
            return self.core.preflight_pass(bool(armed))

        def flight(self):
            return self.core.flight()

        def control(self):
            return self.core.control()

        def manual(self):
            self.core.manual()

        # ---- the host: what the core asks of the other modules -----------------------------
        # the session
        def _h_mono(self):
            return mono()

        def _h_event(self, kind, detail):
            self.log.event(kind, detail)

        def _h_publish(self, topic, fields, values, t):
            self.log.pub(topic, fields, values, t)

        def _h_stop_requested(self):
            return self.stop_requested

        def _h_key(self):
            return self._keys.poll() if self._keys is not None else None

        def _h_phase_changed(self, phase):
            self._guard_sync()
            if self.a.fake:
                return
            try:
                os.makedirs(os.path.dirname(STATE_FILE), exist_ok=True)
                with open(STATE_FILE, "w", encoding="utf-8") as f:
                    f.write(f"{phase} {self.log.run_dir or '-'}\n")
            except OSError:
                pass

        def _h_open_run(self, name):
            self.open_run(name)

        def _h_close_run(self):
            self.close_run()

        def _h_camera_poll_bus(self):
            if self.camera is not None:
                self.camera.poll_bus()

        def _h_sleep(self, seconds):
            time.sleep(seconds)

        def _h_begin_flight(self):
            self._begin_flight()

        def _h_control_begin(self):
            # the module's KeyPoller, as StartSequence.control names it (the replay puts its own there)
            self._keys_cm = sys.modules[Base.__module__].KeyPoller()
            self._keys = self._keys_cm.__enter__()

        def _h_control_end(self):
            cm, self._keys_cm, self._keys = self._keys_cm, None, None
            if cm is not None:
                cm.__exit__(None, None, None)

        def _h_beat(self, now):
            self._tick_t = now
            if self._fc_native and self.tx is not None:
                self.tx.beat(now)

        # PREFLIGHT's facts
        def _h_status(self):
            rec = self.poller.last.get("status")
            if not rec:
                return None
            st = rec[1]
            return dict(armed=bool(st["armed"]), baro=bool(st["sensor_flags"] & SENSOR_BARO),
                        pid_profile=int(st["pid_profile"]), reasons=[str(r) for r in st["arming_disable_reasons"]])

        def _h_link_stats(self):
            p = self.poller
            return dict(has_error=p.link_error is not None, error_text=f"{p.link_error}", ticks=int(p.ticks),
                        timeouts=int(p.timeouts), status_age=p.age("status"))

        def _h_angle_with_override(self):
            return bool(angle_with_override(self.aux_ranges))

        def _h_n_boxes(self):
            return len(self.boxes)

        def _h_override_cfg(self):
            return self.override_cfg

        def _h_last_pub_age(self):
            t = self.log.last_pub_t
            return None if t is None else mono() - t

        def _h_disk_free_gb(self):
            return self.log.disk_free_gb()

        def _h_log_base_dir(self):
            return self.log.base_dir

        def _h_camera_running(self):
            return self.camera is not None

        def _h_camera_frames(self):
            return int(self.camera.frames)

        def _h_camera_fps(self):
            return float(self.camera_fps)

        def _h_new_estimator(self):
            a = self.a
            mod = sys.modules[Base.__module__]
            self.est = self._estimator_class()(mod.ImuAxes(a.imu_axes), math.radians(a.spawn_yaw_deg), self.log,
                                               accel_scale=a.accel_scale, sigma_wb0=a.sigma_wb0)

        def _h_rest_window(self, seconds):
            self._rest_stats = stats = self.est.rest_window(seconds)
            if not stats["n"]:
                return dict(n=0)
            return dict(n=int(stats["n"]), a_norm=float(stats["a_norm"]), a_std=float(stats["a_std"]),
                        w_mean=[float(x) for x in stats["w_mean"]])

        def _h_imu_hz(self):
            return float(self.poller.imu_hz())

        def _h_seed(self):
            resid = self.est.seed(self._rest_stats, math.radians(self.a.spawn_yaw_deg))
            g_seed = self.est.e.g_seed
            return float(resid), (None if g_seed is None else float(g_seed))

        def _h_native_status(self):
            return self.native_status()

        def _h_cuda_status(self):
            return self._cuda_status()

        # the FC link
        def _h_armed(self):
            return self.armed()

        def _h_override_on(self):
            return self.override_on()

        def _h_modes_active(self):
            return self.modes_active()

        def _h_attitude(self):
            att = self.poller.last.get("attitude")
            return None if att is None else (att[1]["roll_deg"], att[1]["pitch_deg"])

        def _h_att_age(self, now):
            return self.poller.age("attitude", now)

        def _h_imu_age(self, now):
            return self.poller.age("imu", now)

        def _h_battery(self):
            bat = self.poller.last.get("battery") if self.poller is not None else None
            return None if bat is None else (bat[0], bat[1]["voltage_v"] or 0.0)

        def _h_fc_throttle(self):
            return self.fc_throttle()

        def _h_poller_error(self):
            e = self.poller.link_error
            return None if e is None else repr(e)

        def _h_rc_echo(self):
            return self.rc_echo()

        def _h_alt_now(self):
            return self._alt_now()

        def _h_baro_reset(self):
            self.baro.reset(0.0)

        def _h_tx_present(self):
            return self.tx is not None

        def _h_set_control(self, roll, pitch, yaw, throttle):
            try:       # a non-finite stick is replaced by its last valid value, never dropped
                getattr(self.tx, "set_control_sane", self.tx.set_control)(roll, pitch, yaw, throttle)
            except Exception as e:      # noqa: BLE001  the core counts and warns, as control() does (2026-11-18: no kill)
                return repr(e)
            return None

        def _h_start_stall_guard(self):
            self._start_stall_guard()

        # the estimator
        def _h_pose(self):
            return self.est.pose()

        def _h_z_up(self):
            return self.z_up()

        def _h_motion(self, window_s):
            return self.est.motion(window_s)

        def _h_set_on_pad(self, on):
            self.est.on_pad = on

        def _h_set_throttle_cmd(self, thr):
            self.est.throttle_cmd = thr

        def _h_est_armed(self):
            return bool(self.est.e.armed)

        def _h_est_set_armed(self):
            self.est.set_armed()

        # the vision fusion
        def _h_poll_gate(self, now):
            self._poll_gate(now)

        def _h_start_gate(self, now):
            self.start_gate(now)

        def _h_fusion(self, now):
            an, mf = self.anchor, self.mapfuse
            d = dict(has_map=mf is not None, has_anchor=an is not None, pitch_pending=self._pitch is None,
                     pitch_t0=float(self._pitch_t0 or 0.0), n_pitch_frames=len(self._pitch_ds),
                     pitch_gate=str(self._pitch_gate), start_refused=str(self._start_refused or ""),
                     map_init_set=self._map_init is not None, map_t0=float(self._map_t0 or 0.0))
            if mf is not None:
                d.update(map_lost_s=mf.lost_s(now), map_n_accepted=int(mf.n_accepted), map_n_offered=int(mf.n_offered))
            if an is not None:
                d.update(anchor_latched=bool(an.latched), anchor_hold_mode=an.hold_mode(now),
                         anchor_n_offered=int(an.n_offered))
                if an.latched:
                    d["anchor_p_L"] = [float(x) for x in an.p_L]
            return d

        def _h_pitch_from_file(self):
            self._pitch = 0.0

        def _h_map_start_lost(self):
            a = self.a
            if self.mapfuse is not None and self._map_init is None and a.gate_map_init_gate:
                with self.est.lock:
                    self.mapfuse.start_lost(self.est.e)
                self._map_init = dict(gate="lost")
                self.log.event("map_init", f"no clean sighting of gate {a.gate_map_init_gate} on the pad: "
                                           "started LOST, the relocaliser places it")

        # the laws
        def _h_command(self, now, dt, roll_deg, pitch_deg, z_up, vz_up):
            return self.command(now, dt, roll_deg, pitch_deg, z_up, vz_up)

        def _h_level_throttle(self, z_ref_up, vz_ref_up, z_up, vz_up, dt):
            return self.law.throttle(z_ref_up, vz_ref_up, z_up, vz_up, dt, integrate=False)

        def _h_has_hover(self):
            return self.hover is not None

        def _h_has_tracker(self):
            return self.tracker is not None

        def _h_hover_here(self, p, eul):
            self.hover.reset(self.thr)
            self.hover.set_reference(_arr(p)[:2], self.attitude(_arr(eul))[2])
            self.ff = (np.zeros(2), np.zeros(2))

        def _h_ff_zero(self):
            self.ff = (np.zeros(2), np.zeros(2))

        def _h_enter_takeoff(self, now, z_up):
            self.enter_takeoff(now, z_up)

        def _h_enter_course(self):
            self.enter_course()

        def _h_enter_gate_hold(self, now):
            self.enter_gate_hold(now)

        def _h_enter_circle(self):
            self.enter_circle()

        def _h_enter_sysid(self):
            self.enter_sysid()

        def _h_course_state(self):
            st = self.course_state
            if st is None:
                return None
            return dict(done=bool(st["done"]), s=float(st["s"]), cross_track=float(st["cross_track"]),
                        ref_z_up=float(st["ref"].z_up), crossing=f"{st['crossing']}", confidence=f"{st['confidence']}")

        def _h_hold_state(self):
            h = self._hold
            return None if h is None else (float(h["t0"]), float(h["s"]), [float(t) for t in h["fix_t"]])

        def _h_enter_hold(self, now, p, z_up, eul, lost):
            self._enter_hold(now, _arr(p), z_up, _arr(eul), self.course_state, lost)

        def _h_leave_hold(self, now, p, eul, n_fixes):
            self._leave_hold(now, _arr(p), _arr(eul), n_fixes)

        def _h_gate_state(self):
            st = self.gate_state
            if st is None:
                return None
            return dict(phase=str(st["phase"]), arrived=bool(st.get("arrived", False)), settled=bool(st["settled"]),
                        hold_err=float(st["hold_err"]), age=float(st["age"]))

        def _h_gate_begin_transit(self, now):
            plan = self.gate.begin_transit(now)
            if plan is None:
                return None
            return dict(p_exit=(float(plan["p_exit"][0]), float(plan["p_exit"][1])),
                        p_rehover=(float(plan["p_rehover"][0]), float(plan["p_rehover"][1])),
                        t_transit=float(plan["t_transit"]), t_turn=float(plan["t_turn"]),
                        t_rehover=float(plan["t_rehover"]), yaw_rehover=float(plan["yaw_rehover"]),
                        blind_s=float(plan["blind_s"]))

        def _h_circle_step(self, dt, p, v, in_phase):
            p, v = _arr(p), _arr(v)
            if self.a.circle_mode == "follow":
                r = self.circle.update(dt, p[:2], v[:2])
            else:
                r = self.circle.at(in_phase)
                r["cross_track"] = float(np.linalg.norm(p[:2] - self.circle.centre)) - self.circle.R
            self.circle_state = r
            self.hover.set_reference(r["p_ref"], r["yaw_ref"])
            self.ff = (r["v_ref"], r["a_ff"])
            return bool(r["done"]), float(self.circle.duration)

        def _h_sysid_step(self, in_phase):
            r = self.sysid.at(in_phase)
            self.hover.set_reference(r["p_ref"], r["yaw_ref"])
            self.ff = (np.zeros(2), np.zeros(2))
            return dict(segment=int(r["segment"]), n_segments=int(self.sysid.n_segments), done=bool(r["done"]),
                        out=bool(r["out"]), p_ref=(float(r["p_ref"][0]), float(r["p_ref"][1])),
                        duration=float(self.sysid.duration))

    for py_name, core_name in FIELDS.items():
        setattr(NativeStartSequence, py_name, _field(core_name))
    NativeStartSequence.__qualname__ = "NativeStartSequence"
    return NativeStartSequence
