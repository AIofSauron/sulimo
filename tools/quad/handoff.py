"""The stack's `handoff` yaw law, the flown --course-yaw, run along a timed trajectory.

    heading = handoff.Heading(path)                 # path: course_path.CoursePath
    tr = fit.sample(1000.0, heading=heading)        # timing.Fit: the attitude takes this heading

What the stack does in flight, with what this tool has in place of the camera and the map fusion:

    the law    aigp/traj/yaw.py's HandoffYaw itself (the gate ahead until its fixes stop for
               --course-yaw-handoff-s within yaw_handoff_within_m of its plane, then the next),
               with the flown settings (0.5 s, 1.0 m, 45 deg/s, horizon 3 m), stepped at the
               control loop's 50 Hz, its target slewed by YawReference at 45 deg/s as
               geo_tracker.GeometricTracker does. Its CourseProgress is the path's own
               (path.progress(): the map's 23 crossings); the drone's station is the
               trajectory's, and the reference station leads it by the tracker's max_lead 0.5 m
    fixes      the stack's own fake vision (seqlib.fakes.FakeMapGateSource; sim_node vision:=map):
               every opening within 25 m and 35 deg of the nose (the body frame's azimuth), at
               least 0.3 m ahead, 30 times a second, from the true pose; each an accepted fix on
               its gate (GeometricTracker.note_fix). No latency, no noise, no occlusion, no
               detector: where the real one loses a gate is not modelled. Or, given a camera
               (camera.py; fly.py fit --vision camera), the openings whose centre is in its
               picture within 25 m: the cone has no height, so a drone pitched down at speed
               "sees" a gate above its picture, and the camera's tilt decides that
    the body   z along the trajectory's thrust, x the heading the law has set so far: what is seen
               depends on where the nose has been put, so the law runs forward in time, once

The heading then reaches the attitude (timing._attitude) low-passed both ways at `lowpass_hz`
with its rate fed forward: YawReference's output turns at 45 deg/s or not at all, and a step in
the yaw rate is a step in the yaw torque.
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if os.path.join(REPO, "flight_client") not in sys.path:
    sys.path.insert(0, os.path.join(REPO, "flight_client"))


class Heading:
    """A heading source for timing.Fit.sample: called with the trajectory's clock, positions,
    stations and thrust directions, returns the heading target and what it logged."""

    def __init__(self, path, loop_hz=50.0, cam_hz=30.0, max_range_m=25.0, half_fov_deg=35.0, min_ahead_m=0.3,
                 handoff_s=0.5, within_m=1.0, rate_dps=45.0, horizon_m=3.0, max_lead_m=0.5, lowpass_hz=1.5,
                 camera=None):
        import map_fusion
        self.path, self.gates = path, map_fusion.load_map()
        self.loop_hz, self.cam_hz = float(loop_hz), float(cam_hz)
        self.max_range, self.half_fov, self.min_ahead = float(max_range_m), math.radians(half_fov_deg), float(min_ahead_m)
        self.law = dict(horizon_m=horizon_m, handoff_s=handoff_s, within_m=within_m, rate_dps=rate_dps)
        self.max_lead, self.lowpass_hz = float(max_lead_m), float(lowpass_hz)
        self.camera = camera
        self.vision = f"the {camera.name} camera's picture" if camera is not None else "the cone"
        self._gp = np.array([g["p"] for g in self.gates], float)

    def seen(self, p, R):
        """The labels of the openings the fake vision sees from p with body attitude R."""
        if self.camera is not None:
            n = len(self._gp)
            ok = self.camera.in_picture(np.tile(p, (n, 1)), np.broadcast_to(R, (n, 3, 3)), self._gp)
            ok &= np.linalg.norm(self._gp - p, axis=1) <= self.max_range
            return [g["label"] for g, k in zip(self.gates, ok) if k]
        out = []
        for g in self.gates:
            rel = R.T @ (g["p"] - p)
            r = float(np.linalg.norm(rel))
            if rel[0] > self.min_ahead and r <= self.max_range and abs(math.atan2(rel[1], rel[0])) <= self.half_fov:
                out.append(g["label"])
        return out

    def __call__(self, t, p, s, zb, dt):
        from aigp.traj import yaw as yawmod
        law = yawmod.HandoffYaw(**self.law)
        prog = self.path.progress()
        n = len(t)
        # the start: the nose on the path's own heading, as the tracker's reset from the hover
        e0 = self.path.at(float(s[0]) + 0.5)[1]
        ref = yawmod.YawReference(math.atan2(e0[1], e0[0]))
        fix_t, gate_k = {}, None
        step_loop = max(int(round(1.0 / (self.loop_hz * dt))), 1)
        step_cam = max(int(round(1.0 / (self.cam_hz * dt))), 1)
        ticks, psi_tick, gate_tick = [], [], []
        n_fix, handoffs, last_gate = 0, [], None
        for k in range(n):
            psi = ref.psi
            if k % step_cam == 0:                        # a camera frame: the fixes it gives
                xc = np.array([math.cos(psi), math.sin(psi), 0.0])
                y = np.cross(zb[k], xc)
                y /= np.linalg.norm(y)
                R = np.column_stack([np.cross(y, zb[k]), y, zb[k]])
                for label in self.seen(p[k], R):
                    fix_t[str(label)] = float(t[k])
                    n_fix += 1
            if k % step_loop == 0:                       # a control tick: the law and the slew
                s_ref = min(float(s[k]) + self.max_lead, float(self.path.s_end))
                ctx = yawmod.YawCtx(path=self.path, s=s_ref, closest=float(s[k]), p=p[k], progress=prog,
                                    rec=None, t=float(t[k]), fix_t=fix_t)
                target = law.target(ctx)
                ref.step(target, law.rate_max, step_loop * dt)
                gate_k = law.yaw_gate
                label = str(prog.lap_gate_of[gate_k]) if gate_k is not None else ""
                if gate_k is not None and gate_k != last_gate:
                    handoffs.append((float(t[k]), gate_k, label))
                    last_gate = gate_k
                ticks.append(k)
                psi_tick.append(ref.psi)
                gate_tick.append(label)
        ticks = np.asarray(ticks)
        yaw = np.interp(np.arange(n), ticks, np.asarray(psi_tick))
        if self.lowpass_hz > 0.0:
            from scipy.signal import butter, filtfilt
            b, a = butter(2, self.lowpass_hz, fs=1.0 / dt)
            yaw = filtfilt(b, a, yaw, padtype="constant")
        idx = np.clip(np.searchsorted(ticks, np.arange(n), side="right") - 1, 0, len(ticks) - 1)
        gate = np.asarray(gate_tick)[idx]
        # how well the nose is on the gate it is on: the bearing from the nose to that opening
        pos_of = {str(g["label"]): g["p"] for g in self.gates}
        off = np.full(n, np.nan)
        for lab in np.unique(gate):
            if lab:
                m = gate == lab
                d = pos_of[lab][None, :2] - p[m, :2]
                off[m] = np.degrees(np.abs((np.arctan2(d[:, 1], d[:, 0]) - yaw[m] + np.pi) % (2 * np.pi) - np.pi))
        law = ("handoff (aigp/traj/yaw.py HandoffYaw; the stack's fake vision)" if self.camera is None else
               f"handoff (aigp/traj/yaw.py HandoffYaw; the fixes from {self.vision})")
        return yaw, dict(yaw_gate=gate, nose_off_gate_deg=off, n_fixes=n_fix, handoffs=handoffs, heading_law=law)
