"""Which frame the detector's "the gate stands upright" test reads a PnP normal in (--gate-upright).

A race gate stands vertical, so the normal of its plane is horizontal IN THE WORLD. Every detector
path has used that to refuse a fit whose normal comes out tilted -- a merged blob, a sign, a bad
corner -- by demoting it to bearing-only (or not trusting its pose):

    classical regime 1 and the inner fit   |normal_body.z|   <= 0.45   gate_detector._observe_impl,
                                                                       native/detector/observe.cpp
    v2's published row                     |normal_body.z|   <= 0.45   GateDetector._v2_observation,
                                                                       native/detector_v2/publish_v2.cpp
    v2's corner stage (pose_trusted)       |normal_cv.y|     <= 0.45   gate_corners_v2.extract_corners,
                                                                       corners_extract.cpp pose_stage
    v2's acceptance filter                 |normal_cv.y|     <= 0.45   gate_localize_filter_v2, filter_v2.cpp
    V3's colour-reference fallback         |normal_cv.y|  vs cref_tilt  pipeline_v2.cpp cref_stage
    the simulator's corner camera          |normal_body.z|   <= 0.45   native/sim/corner_sensor.cpp

Each reads the normal in the BODY (or the camera's own) frame, which is the world only while the
drone is level. Past ~27 deg of pitch or roll (asin 0.45) a perfectly upright gate fails it: on the
50 deg racing line every fix of the first lap was demoted (diagnostics/2026-10-14_sim_racing_line_rungs,
rung 2 (1)). The rule's intent is the world's vertical, so the `level` test reads the normal against
the world's down direction at the frame's capture, from the attitude the frame already carries to the
detector (the FC's roll/pitch at t_cap, onboard/seqlib/sources.py, the same pair map_fusion levels its
own `normal_tilted` test with).

    body    the test that flew, bit for bit: |n_body.z| and |n_cv.y| (the frame's attitude is ignored)
    level   |n . down|, down = the world's down in the frame the normal is in, at the frame's capture

The caller computes the frame's `Upright` once (`UprightTest.upright(roll, pitch, camera_tilt_rad)`)
and passes it to the detector as an ARGUMENT, down to every site; None means the flown test. Nothing
here keeps per-frame state. The C++ takes the same six numbers (`Upright.as_tuple`) and computes the
same expression in the same order (native/common/upright.hpp), so the two agree to the bit.

At the attitudes 0185 flew (tilt under ~10 deg) the two tests differ only near the 0.45 bound; the
camera-frame tests also lose the mount's own tilt (Gollum -2.2 deg), which the `body` test silently
included. `body` stays the default; `level` is opt-in until a replay says what it changes.
"""
import math
from abc import ABC, abstractmethod

from aigp.registry import GATE_UPRIGHT_NAMES, Registry

GATE_UPRIGHT = Registry("gate upright test")
GATE_UPRIGHT.__init_declared__(GATE_UPRIGHT_NAMES)


class Upright:
    """The world's down direction at one frame's capture: in the body frame (fwd, right, down) and
    in the OpenCV camera frame (right, down, forward) through the mount's tilt (up positive, the
    detector's CAMERA_TILT). Plain floats, so it pickles to the vision worker and to the C++."""

    __slots__ = ("down_body", "down_cv")

    def __init__(self, down_body, camera_tilt_rad):
        b0, b1, b2 = (float(v) for v in down_body)
        self.down_body = (b0, b1, b2)
        ct, st = math.cos(camera_tilt_rad), math.sin(camera_tilt_rad)
        # body -> this module's camera (x fwd, y right, z down): the inverse of
        # gate_detector._camera_to_body; then (fwd, right, down) -> OpenCV (right, down, fwd)
        cx = ct * b0 - st * b2
        cz = st * b0 + ct * b2
        self.down_cv = (b1, cz, cx)

    @classmethod
    def from_rp(cls, roll, pitch, camera_tilt_rad):
        """World down in the body for roll, pitch (rad, FRD/NED, the frame message's pair): the third
        row of map_fusion.rot_level(roll, pitch) = Ry(pitch) Rx(roll)."""
        cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
        return cls((-sp, sr * cp, cr * cp), camera_tilt_rad)

    def as_tuple(self):
        """(down_body x3, down_cv x3): what the C++ bindings take."""
        return self.down_body + self.down_cv

    def __repr__(self):
        return "<Upright down_body=(%.3f, %.3f, %.3f)>" % self.down_body


def tilt_body(n, up):
    """The upright test's statistic for a BODY-frame unit normal: |n_z| (flown) or |n . down_body|."""
    if up is None:
        return abs(float(n[2]))
    d = up.down_body
    return abs(float(n[0]) * d[0] + float(n[1]) * d[1] + float(n[2]) * d[2])


def tilt_cv(n, up):
    """The same for an OpenCV-camera-frame normal (+y down): |n_y| (flown) or |n . down_cv|."""
    if up is None:
        return abs(float(n[1]))
    d = up.down_cv
    return abs(float(n[0]) * d[0] + float(n[1]) * d[1] + float(n[2]) * d[2])


class UprightTest(ABC):
    """One --gate-upright mode: the frame's Upright from its attitude at capture, or None."""

    def __init__(self):
        self.n_frames = self.n_unlevelled = 0

    @abstractmethod
    def upright(self, roll, pitch, camera_tilt_rad):
        """The frame's Upright, or None for the flown body-frame test."""


@GATE_UPRIGHT.register("body", "the flown test: the normal against the body's z and the camera's y")
class BodyAxes(UprightTest):
    def upright(self, roll, pitch, camera_tilt_rad):
        self.n_frames += 1
        return None


@GATE_UPRIGHT.register("level", "the normal against the world's vertical, levelled with the attitude at capture")
class Levelled(UprightTest):
    def upright(self, roll, pitch, camera_tilt_rad):
        self.n_frames += 1
        if roll is None or pitch is None or not (math.isfinite(roll) and math.isfinite(pitch)):
            # no attitude for this frame: the body test, counted (vision_proc says so once)
            self.n_unlevelled += 1
            return None
        return Upright.from_rp(float(roll), float(pitch), float(camera_tilt_rad))


def build(name):
    """The --gate-upright mode `name`; an unknown name raises ValueError here (PREFLIGHT, the worker's start)."""
    return GATE_UPRIGHT.build(str(name))
