"""The three hierarchies: that they exist, and that they are enforced.

    python3 -m pytest flight_client/test_hierarchy.py -q

The point of an ABC here is failing at CONSTRUCTION -- which on the board is
PREFLIGHT, on the pad -- rather than with an AttributeError in a phase nobody
reaches until the drone is at 1.5 m.
"""
import math
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "onboard"))

import course_path                                  # noqa: E402
import eskf15                                       # noqa: E402
import geo_tracker                                  # noqa: E402
from aigp.control import Controller                 # noqa: E402
from aigp.estimate import Estimator                 # noqa: E402
from aigp.traj import Trajectory                    # noqa: E402
from aigp.traj.yaw import YawSource                 # noqa: E402
from aigp.types import Command, Reference, RefMode, State  # noqa: E402


# ------------------------------------------------------------ controllers ---
def test_the_laws_are_controllers():
    import hover_controller
    assert issubclass(geo_tracker.GeometricTracker, Controller)
    assert issubclass(hover_controller.HoverController, Controller)


def test_a_controller_missing_a_method_cannot_be_built():
    class Half(Controller):
        def reset(self):
            pass
        # no step()

    with pytest.raises(TypeError) as e:
        Half()
    assert "step" in str(e.value)


def test_a_trajectory_missing_a_method_cannot_be_built():
    class Half(Trajectory):
        def reset(self):
            pass

        def step(self):
            pass
        # no done

    with pytest.raises(TypeError):
        Half()


def test_an_estimator_missing_a_method_cannot_be_built():
    class Half(Estimator):
        def on_imu(self, t, acc, gyr):
            pass

    with pytest.raises(TypeError):
        Half()


def test_the_boards_estimator_implements_the_abc():
    """It owns the filter rather than inheriting it: the C++ sibling's metaclass
    is pybind11_type, which cannot share an MRO with ABCMeta."""
    import start_sequence
    assert issubclass(start_sequence.Estimator, Estimator)
    assert not issubclass(eskf15.ESKF15Base, Estimator)


# ------------------------------------------------------------ estimators ----
def test_the_filters_are_siblings_of_one_base():
    assert issubclass(eskf15.PythonESKF15, eskf15.ESKF15Base)
    assert eskf15.PythonESKF15.BACKEND == "python"
    assert eskf15.make_estimator("python") is eskf15.PythonESKF15
    with pytest.raises(ValueError):
        eskf15.make_estimator("nonsense")


# ------------------------------------------------------------ yaw sources ---
def test_every_yaw_source_is_one():
    from aigp.registry import YAW_SOURCES
    for name in YAW_SOURCES.names():
        assert issubclass(YAW_SOURCES.get(name), YawSource), name


# ----------------------------------------------------------- value objects --
def test_the_reference_carries_four_degrees_of_freedom():
    r = Reference(p=np.array([1.0, 2.0, -3.0]), v=np.zeros(3), a=np.zeros(3),
                  yaw=0.5, yaw_rate=0.1, s=12.0)
    assert r.z_up == 3.0 and r.vz_up == 0.0        # never carried up-positive
    assert r.mode is RefMode.FULL and not r.done
    with pytest.raises(Exception):
        r.yaw = 1.0                                 # frozen: a reference is a value


def test_a_command_returns_its_throttle():
    """It used to be set as a side effect on the caller (self.thr) and read back."""
    c = Command(sticks=(0.1, -0.2, 0.0), throttle=0.24,
                att_ref=np.zeros(2), w_cmd=np.zeros(3))
    assert c.throttle == 0.24 and len(c.sticks) == 3


def test_the_level_law_returns_a_command():
    """FlightLaw had no step() at all -- the phase machine assembled its output by
    hand and set self.thr as a side effect."""
    import start_sequence
    assert issubclass(start_sequence.FlightLaw, Controller)
    assert hasattr(start_sequence.FlightLaw, "step")


def test_state_holds_the_attitude_the_law_must_use():
    """rpy, not a quaternion: under --att-source fc the board mixes the FC's roll
    and pitch with the ESKF's yaw, and that mixing is load-bearing."""
    s = State(t=1.0, p=np.zeros(3), v=np.zeros(3),
              rpy=np.array([0.01, -0.02, 0.5]), w=np.zeros(3), u_hover=0.236)
    assert s.rpy[2] == 0.5 and s.u_hover == 0.236


# ------------------------------------------------------ the course object ---
def test_the_tracker_validates_its_path_and_yaw_together():
    """A spline and a heading that can be chosen independently is what flew gate 6
    backwards. An unknown yaw name raises where the pair is built."""
    path = course_path.CoursePath((0.0, 0.0, -1.35), course_path.race_path())
    trk = geo_tracker.GeometricTracker(path, geo_tracker.GeoGains(yaw_mode="tangent"))
    assert isinstance(trk.yaw_source, YawSource)
    with pytest.raises(ValueError):
        geo_tracker.GeometricTracker(path, geo_tracker.GeoGains(yaw_mode="sideways"))


def test_the_per_tick_arguments_actually_reach_the_arithmetic():
    """I11's POSITIVE half. The source check below proves the per-tick WRITE is gone;
    this proves the ARGUMENT that replaced it does something. Delete the write, forget
    the argument, and the hover loop silently falls back to the construction-time
    constant -- battery compensation off, with a green suite."""
    import hover_controller as hc
    curves = (hc.RateCurve(), hc.RateCurve(), hc.RateCurve())
    g = hc.HoverGains(hover_throttle=0.30)

    def one(hover_throttle=None, hold=None, ticks=60):
        c = hc.HoverController(g, curves, hold="position")
        c.reset(0.30)
        c.set_reference(np.array([2.0, 0.0]), 0.0)          # 2 m of position error
        out = None
        for _ in range(ticks):    # the throttle is slew-limited, so let it converge
            out = c.step(0.02, np.zeros(3), np.zeros(3), 0.0, 0.0, 0.0, np.zeros(3),
                         1.0, 0.0, 1.0, hover_throttle=hover_throttle, hold=hold)
        return out

    base = one()["throttle"]
    scaled = one(hover_throttle=0.40)["throttle"]
    assert abs(scaled - base) > 0.05, (
        f"hover_throttle= changed nothing: {base:.4f} -> {scaled:.4f}. The per-tick "
        f"battery compensation is not reaching the altitude term")
    # hold= must switch the position term off, which is what the gate anchor needs
    pos = np.linalg.norm(one(hold="position")["a_ne"])
    vel = np.linalg.norm(one(hold="velocity")["a_ne"])
    assert pos > vel + 0.1, f"hold= did nothing: |a_ne| position {pos:.3f} velocity {vel:.3f}"


def test_the_course_reference_is_built_from_the_position_not_the_velocity():
    """Reference is on the flight path now -- start_sequence reads the COURSE altitude
    out of st["ref"].z_up. Build it from v_d by mistake and the altitude reference is
    wrong in flight, with every other test still green."""
    path = course_path.CoursePath((0.0, 0.0, -1.35), course_path.race_path())
    trk = geo_tracker.GeometricTracker(path, geo_tracker.GeoGains())
    p0, _, _ = path.at(0.0)
    trk.reset(p0, 0.0)
    out = trk.step(0.02, np.asarray(p0, float), np.zeros(3), 0.0, 0.0, 0.0, np.zeros(3))
    ref = out["ref"]
    assert np.allclose(ref.p, out["x_d"]), "the Reference's position is not x_d"
    assert np.allclose(ref.v, out["v_d"]), "the Reference's velocity is not v_d"
    assert np.allclose(ref.a, out["a_d"]), "the Reference's feed-forward is not a_d"
    assert ref.yaw == out["yaw_ref"] and ref.s == out["s"]
    # what start_sequence actually reads
    assert abs(ref.z_up - (-float(out["x_d"][2]))) < 1e-12, (
        "st['ref'].z_up is not -x_d[2]: the COURSE altitude reference would be wrong")


def test_nothing_writes_the_hover_controllers_state_per_tick():
    """The two remaining 'action at a distance' sites. GateHold reassigned
    HoverController.hold every tick because the ANCHOR knew its landmark had gone
    stale; start_sequence wrote hover.g.hover_throttle every tick because the
    SEQUENCE knew the pack had sagged. Both are step() arguments now."""
    import inspect
    import gate_hold
    import hover_controller
    import start_sequence

    sig = inspect.signature(hover_controller.HoverController.step)
    assert "hold" in sig.parameters and "hover_throttle" in sig.parameters
    assert "hover_throttle" in inspect.signature(gate_hold.GateHold.step).parameters

    for mod in (gate_hold, start_sequence):
        src = inspect.getsource(mod)
        body = "\n".join(l for l in src.splitlines() if not l.strip().startswith("#"))
        assert "hover.g.hover_throttle =" not in body, mod.__name__
        # the engage-time set is construction, not a per-tick write
        assert body.count("self.hover.hold =") <= 1, mod.__name__
